"""Unit tests for multi-agent parallel-wave quota & cache-hit efficiency profiler."""

from __future__ import annotations

import json
import unittest

from agent_tracer import (
    QuotaEfficiencyReport,
    Span,
    compute_gini_coefficient,
    extract_cache_creation_tokens,
    extract_cached_prompt_tokens,
    get_sample_spans,
    profile_quota_efficiency,
)


def _span(
    span_id: str,
    *,
    trace_id: str = "t-qe-1",
    parent_span_id: str | None = "root",
    name: str = "worker.chat",
    kind: str = "llm",
    start_ms: float = 0.0,
    end_ms: float = 100.0,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    cost_usd: float = 0.0,
    status: str = "ok",
    error_type: str | None = None,
    error_message: str | None = None,
    agent_id: str | None = "worker-a",
    attributes: dict | None = None,
) -> Span:
    return Span(
        trace_id=trace_id,
        span_id=span_id,
        parent_span_id=parent_span_id,
        name=name,
        kind=kind,
        start_time_ms=start_ms,
        end_time_ms=end_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cost_usd=cost_usd,
        status=status,
        error_type=error_type,
        error_message=error_message,
        agent_id=agent_id,
        attributes=attributes or {},
    )


class TestQuotaEfficiencyProfiler(unittest.TestCase):
    def test_empty_and_missing_trace_id_raise(self) -> None:
        with self.assertRaises(ValueError):
            profile_quota_efficiency([])
        spans = [_span("root", parent_span_id=None, kind="subagent")]
        with self.assertRaises(ValueError):
            profile_quota_efficiency(spans, trace_id="non-existent")

    def test_cache_extraction_variants_and_clamping(self) -> None:
        s1 = _span(
            "s1",
            prompt_tokens=1000,
            attributes={"gen_ai.usage.cache_read_input_tokens": 750, "cache_creation_input_tokens": 250},
        )
        s2 = _span(
            "s2",
            prompt_tokens=500,
            attributes={"prompt_tokens_details": {"cached_tokens": 900}},
        )
        s3 = _span(
            "s3",
            prompt_tokens=400,
            attributes={"cached_tokens": True},
        )
        self.assertEqual(extract_cached_prompt_tokens(s1), 750)
        self.assertEqual(extract_cache_creation_tokens(s1), 250)
        self.assertEqual(extract_cached_prompt_tokens(s2), 500)
        self.assertEqual(extract_cached_prompt_tokens(s3), 0)

    def test_prompt_cache_hit_rate_and_context_resend_amplification(self) -> None:
        spans = [
            _span("root", parent_span_id=None, kind="subagent", start_ms=0, end_ms=300, agent_id="coord"),
            _span(
                "turn-1",
                start_ms=10,
                end_ms=90,
                prompt_tokens=1000,
                completion_tokens=200,
                agent_id="coord",
                attributes={"gen_ai.usage.cache_read_input_tokens": 0},
            ),
            _span(
                "turn-2",
                start_ms=100,
                end_ms=190,
                prompt_tokens=1500,
                completion_tokens=250,
                agent_id="coord",
                attributes={"gen_ai.usage.cache_read_input_tokens": 1000},
            ),
            _span(
                "turn-3",
                start_ms=200,
                end_ms=290,
                prompt_tokens=2000,
                completion_tokens=300,
                agent_id="coord",
                attributes={"gen_ai.usage.cache_read_input_tokens": 1500},
            ),
        ]
        report = profile_quota_efficiency(spans)
        self.assertIsInstance(report, QuotaEfficiencyReport)
        self.assertEqual(report.total_prompt_tokens, 4500)
        self.assertEqual(report.total_cached_tokens, 2500)
        self.assertAlmostEqual(report.prompt_cache_hit_rate, 2500 / 4500, places=4)
        self.assertEqual(report.unique_context_tokens, 2000)
        self.assertAlmostEqual(report.context_resend_amplification, 4500 / 2000, places=4)
        self.assertAlmostEqual(report.uncached_resend_amplification, 2000 / 2000, places=4)
        self.assertEqual(report.resend_overhead_tokens, 2500)
        self.assertEqual(report.wave_count, 3)

    def test_parallel_waves_and_makespan_speedup(self) -> None:
        # Wave 1: two parallel workers [10, 110] and [20, 120] -> concurrent!
        # Wave 2: sequential synthesizer [120, 220] (touching at 120 starts new wave)
        spans = [
            _span("root", parent_span_id=None, kind="subagent", start_ms=0, end_ms=220, agent_id="coord"),
            _span("w1-a", start_ms=10, end_ms=110, prompt_tokens=1000, completion_tokens=100, agent_id="worker-a"),
            _span("w1-b", start_ms=20, end_ms=120, prompt_tokens=1000, completion_tokens=100, agent_id="worker-b"),
            _span("w2-s", start_ms=120, end_ms=220, prompt_tokens=1000, completion_tokens=100, agent_id="coord"),
        ]
        report = profile_quota_efficiency(spans)
        self.assertEqual(report.wave_count, 2)
        self.assertEqual(report.max_wave_concurrency, 2)
        self.assertEqual(report.waves[0].max_concurrency, 2)
        self.assertEqual(report.waves[0].span_ids, ["w1-a", "w1-b"])
        self.assertEqual(report.waves[1].max_concurrency, 1)
        self.assertEqual(report.waves[1].span_ids, ["w2-s"])
        # Sequential work = 100 + 100 + 100 + 10 (root gap [0, 10]) = 310ms, makespan = 220ms
        self.assertAlmostEqual(report.makespan_ms, 220.0, places=3)
        self.assertGreater(report.makespan_speedup, 1.35)
        self.assertGreater(report.critical_path_speedup, 1.35)

    def test_retry_429_and_tool_error_waste_breakdown(self) -> None:
        spans = [
            _span("root", parent_span_id=None, kind="subagent", start_ms=0, end_ms=400, agent_id="coord"),
            _span(
                "err-429",
                start_ms=10,
                end_ms=100,
                prompt_tokens=800,
                completion_tokens=0,
                cost_usd=0.002,
                status="error",
                error_type="RateLimitError",
                error_message="HTTP 429 Too Many Requests",
                agent_id="worker-a",
            ),
            _span(
                "err-tool",
                kind="tool",
                start_ms=110,
                end_ms=160,
                prompt_tokens=200,
                completion_tokens=0,
                cost_usd=0.001,
                status="error",
                error_type="ToolError",
                error_message="exit code 1",
                agent_id="worker-a",
            ),
            _span(
                "ok-final",
                start_ms=170,
                end_ms=390,
                prompt_tokens=800,
                completion_tokens=200,
                cost_usd=0.007,
                status="ok",
                agent_id="worker-a",
            ),
        ]
        report = profile_quota_efficiency(spans)
        self.assertEqual(report.waste_span_count, 2)
        self.assertEqual(report.rate_limit_waste_tokens, 800)
        self.assertEqual(report.tool_error_waste_tokens, 200)
        self.assertEqual(report.other_error_waste_tokens, 0)
        self.assertEqual(report.waste_tokens, 1000)
        self.assertAlmostEqual(report.waste_token_pct, 50.0, places=2)
        self.assertAlmostEqual(report.waste_cost_pct, 30.0, places=2)
        rec_codes = {r.code for r in report.recommendations}
        self.assertIn("STAGGER_WAVE_CONCURRENCY", rec_codes)
        self.assertIn("PREVALIDATE_TOOL_BATCHES", rec_codes)

    def test_gini_coefficient_and_worker_imbalance(self) -> None:
        self.assertAlmostEqual(compute_gini_coefficient([100, 100, 100]), 0.0, places=6)
        self.assertAlmostEqual(compute_gini_coefficient([0, 0, 100]), 2 / 3, places=6)
        self.assertEqual(compute_gini_coefficient([500]), 0.0)
        self.assertEqual(compute_gini_coefficient([0, 0, 0]), 0.0)
        with self.assertRaises(ValueError):
            compute_gini_coefficient([-1, 10])
        with self.assertRaises(ValueError):
            compute_gini_coefficient([True, 10])

        spans = [
            _span("root", parent_span_id=None, kind="subagent", start_ms=0, end_ms=200, agent_id="w1"),
            _span("a1", start_ms=10, end_ms=190, prompt_tokens=9000, completion_tokens=1000, agent_id="w1"),
            _span("a2", start_ms=10, end_ms=100, prompt_tokens=100, completion_tokens=50, agent_id="w2"),
            _span("a3", start_ms=10, end_ms=100, prompt_tokens=100, completion_tokens=50, agent_id="w3"),
        ]
        report = profile_quota_efficiency(spans)
        self.assertGreater(report.worker_token_gini, 0.55)
        rec_codes = {r.code for r in report.recommendations}
        self.assertIn("REBALANCE_WORKER_SHARDS", rec_codes)

    def test_batching_recommendations_for_small_sequential_calls(self) -> None:
        spans = [
            _span("root", parent_span_id=None, kind="subagent", start_ms=0, end_ms=500, agent_id="coord"),
            _span("c1", start_ms=10, end_ms=100, prompt_tokens=500, completion_tokens=50, agent_id="coord"),
            _span("c2", start_ms=110, end_ms=200, prompt_tokens=500, completion_tokens=50, agent_id="coord"),
            _span("c3", start_ms=210, end_ms=300, prompt_tokens=500, completion_tokens=50, agent_id="coord"),
            _span("c4", start_ms=310, end_ms=400, prompt_tokens=500, completion_tokens=50, agent_id="coord"),
        ]
        report = profile_quota_efficiency(spans)
        rec_codes = {r.code for r in report.recommendations}
        self.assertIn("ENABLE_PREFIX_CACHING", rec_codes)
        self.assertIn("BATCH_SMALL_PROMPTS", rec_codes)
        self.assertIn("PARALLELIZE_INDEPENDENT_WAVES", rec_codes)

    def test_sample_fixtures_and_json_roundtrip(self) -> None:
        healthy = profile_quota_efficiency(get_sample_spans("healthy"))
        loop_storm = profile_quota_efficiency(get_sample_spans("loop_storm"))
        self.assertGreater(healthy.makespan_speedup, 1.0)
        self.assertGreaterEqual(loop_storm.waste_span_count, 4)
        self.assertGreater(loop_storm.waste_duration_pct, 0.0)
        serialized = json.dumps(loop_storm.to_dict())
        parsed = json.loads(serialized)
        self.assertEqual(parsed["trace_id"], loop_storm.trace_id)
        self.assertEqual(parsed["wave_count"], loop_storm.wave_count)


if __name__ == "__main__":
    unittest.main()
