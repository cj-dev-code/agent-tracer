"""Tests for critical-path DAG, attribution, taxonomy, anomalies, and samples."""

from __future__ import annotations

import unittest

from agent_tracer.analyzer import (
    analyze_trace,
    classify_failure,
    summarize_session_costs,
)
from agent_tracer.anomalies import (
    AnomalyThresholds,
    detect_anomalies,
    summarize_anomalies,
)
from agent_tracer.samples import get_sample_jsonl, get_sample_names, get_sample_spans
from agent_tracer.schema import Span


class TestAnalyzerAndAnomalies(unittest.TestCase):
    def test_sample_names_present(self) -> None:
        self.assertEqual(set(get_sample_names()), {"healthy", "loop_storm", "timeout_cascade"})

    def test_unknown_sample_raises(self) -> None:
        with self.assertRaises(ValueError):
            get_sample_spans("nonexistent")

    def test_sample_jsonl_nonempty(self) -> None:
        self.assertIn("trace-healthy-001", get_sample_jsonl("healthy"))

    def test_healthy_trace_analysis(self) -> None:
        spans = get_sample_spans("healthy")
        analysis = analyze_trace(spans)
        self.assertEqual(analysis.trace_id, "trace-healthy-001")
        self.assertEqual(analysis.span_count, 7)
        self.assertEqual(analysis.error_count, 0)
        self.assertEqual(analysis.orphan_span_ids, [])
        self.assertAlmostEqual(analysis.total_wall_time_ms, 3200.0)
        self.assertAlmostEqual(analysis.critical_path.critical_path_ms, 3200.0)
        self.assertIn("sp-root", analysis.critical_path.critical_path_span_ids)
        self.assertIn("sp-synth-llm", analysis.critical_path.critical_path_span_ids)
        # Parallel retrieval span sp-rag finishes before sp-research-sub, so not on critical path
        self.assertNotIn("sp-rag", analysis.critical_path.critical_path_span_ids)
        self.assertGreater(analysis.total_cost_usd, 0.02)
        self.assertEqual(analysis.by_kind["llm"].span_count, 3)

    def test_parallel_children_critical_path_and_self_time(self) -> None:
        spans = [
            Span("t", "root", None, "root", "subagent", 0, 1000),
            Span("t", "fast", "root", "fast", "tool", 100, 300),
            Span("t", "slow", "root", "slow", "llm", 100, 900),
        ]
        res = analyze_trace(spans)
        self.assertIn("slow", res.critical_path.critical_path_span_ids)
        self.assertNotIn("fast", res.critical_path.critical_path_span_ids)
        root_step = next(s for s in res.steps if s.span_id == "root")
        self.assertAlmostEqual(root_step.self_time_ms, 200.0)

    def test_failure_taxonomy_categories(self) -> None:
        cases = [
            ("HTTP429", "429 Too Many Requests", "rate_limit"),
            ("TimeoutError", "Deadline exceeded", "timeout"),
            ("BadRequest", "context_length exceeded max_tokens", "context_overflow"),
            ("AuthError", "401 Unauthorized invalid api key", "auth_error"),
            ("NetErr", "503 Service Unavailable connection refused", "network_error"),
            ("SubprocessErr", "exit code 1 command failed", "tool_error"),
            ("ModelErr", "content_filter triggered", "model_error"),
            ("WeirdErr", "something unexpected", "unknown_error"),
        ]
        for err_type, err_msg, expected in cases:
            sp = Span(
                "t", "s", None, "op", "llm", 0, 10,
                status="error", error_type=err_type, error_message=err_msg,
            )
            self.assertEqual(classify_failure(sp), expected)

    def test_healthy_has_no_anomalies(self) -> None:
        anomalies = detect_anomalies(get_sample_spans("healthy"))
        self.assertEqual(anomalies, [])

    def test_loop_storm_detects_loop_retry_and_spike(self) -> None:
        spans = get_sample_spans("loop_storm")
        anomalies = detect_anomalies(spans)
        kinds = {a.kind for a in anomalies}
        self.assertIn("infinite_tool_loop", kinds)
        self.assertIn("retry_storm", kinds)
        self.assertIn("context_token_spike", kinds)

        summary = summarize_anomalies(anomalies)
        self.assertGreaterEqual(summary["anomaly_count"], 3)

    def test_timeout_cascade_detects_orphan_and_timeouts(self) -> None:
        spans = get_sample_spans("timeout_cascade")
        analysis = analyze_trace(spans)
        self.assertEqual(analysis.orphan_span_ids, ["tc-orphan"])
        self.assertIn("timeout", analysis.failure_taxonomy)
        self.assertIn("network_error", analysis.failure_taxonomy)

        anomalies = detect_anomalies(spans)
        self.assertTrue(any(a.kind == "orphan_span" for a in anomalies))

    def test_custom_anomaly_thresholds(self) -> None:
        spans = [
            Span("t", "r", None, "r", "subagent", 0, 500),
            Span("t", "a1", "r", "ping", "tool", 10, 20),
            Span("t", "a2", "r", "ping", "tool", 30, 40),
        ]
        self.assertEqual(detect_anomalies(spans), [])
        strict = AnomalyThresholds(loop_repeat_threshold=2)
        found = detect_anomalies(spans, thresholds=strict)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].kind, "infinite_tool_loop")

    def test_summarize_session_costs_multi_trace(self) -> None:
        spans = get_sample_spans("healthy") + get_sample_spans("loop_storm")
        summary = summarize_session_costs(spans)
        self.assertEqual(summary["trace_count"], 2)
        self.assertGreater(summary["total_tokens"], 25_000)
        self.assertGreater(summary["total_cost_usd"], 0.05)
        self.assertEqual(len(summary["top_expensive_spans"]), 5)

    def test_analyze_empty_raises(self) -> None:
        with self.assertRaises(ValueError):
            analyze_trace([])

    def test_analyze_missing_trace_id_raises(self) -> None:
        with self.assertRaises(ValueError):
            analyze_trace(get_sample_spans("healthy"), trace_id="does-not-exist")

    def test_summarize_costs_empty_raises(self) -> None:
        with self.assertRaises(ValueError):
            summarize_session_costs([])


if __name__ == "__main__":
    unittest.main()
