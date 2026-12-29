"""Staff-level audit regression and edge-case tests for agent-tracer."""

from __future__ import annotations

import json
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from agent_tracer.analyzer import analyze_trace, classify_failure, summarize_session_costs
from agent_tracer.anomalies import AnomalyThresholds, detect_anomalies
from agent_tracer.cli import main as cli_main
from agent_tracer.integrity import (
    GENESIS_HASH,
    PREV_HASH_ATTR,
    SPAN_HASH_ATTR,
    chain_spans,
    verify_span_chain,
)
from agent_tracer.mcp_server import handle_request
from agent_tracer.schema import Span, load_spans_from_jsonl, parse_span, parse_timestamp_ms, spans_to_jsonl
from agent_tracer.waterfall import render_waterfall_html


class TestSchemaAndIntegrityHardening(unittest.TestCase):
    def test_parse_timestamp_rejects_non_finite_and_handles_negative_units(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf"), "nan", "inf", "-inf"):
            with self.assertRaises(ValueError, msg=f"Accepted {bad!r}"):
                parse_timestamp_ms(bad)
        self.assertAlmostEqual(parse_timestamp_ms(-1_760_000_000_000_000_000), -1_760_000_000_000.0)
        self.assertAlmostEqual(parse_timestamp_ms(0), 0.0)

    def test_parse_span_handles_epoch_zero_and_rejects_bool_fields(self) -> None:
        for start_key, end_key in (
            ("start_time", "end_time"),
            ("startTimeUnixNano", "endTimeUnixNano"),
            ("start_timestamp", "end_timestamp"),
        ):
            sp = parse_span(
                {
                    "trace_id": "t0",
                    "span_id": "s0",
                    "kind": "tool",
                    start_key: 0,
                    end_key: 50,
                }
            )
            self.assertEqual(sp.start_time_ms, 0.0)
            self.assertGreater(sp.end_time_ms, 0.0)

        with self.assertRaises(ValueError):
            parse_span(
                {
                    "trace_id": "t",
                    "span_id": "s",
                    "kind": "tool",
                    "start_time_ms": False,
                    "start_time": 100,
                    "end_time_ms": 200,
                }
            )
        for bad_field, bad_val in (
            ("prompt_tokens", True),
            ("completion_tokens", False),
            ("cost_usd", True),
            ("cost_usd", -0.01),
            ("prompt_tokens", -1),
        ):
            rec = {
                "trace_id": "t",
                "span_id": "s",
                "kind": "llm",
                "start_time_ms": 0,
                "end_time_ms": 10,
                bad_field: bad_val,
            }
            with self.assertRaises(ValueError, msg=f"Accepted {bad_field}={bad_val!r}"):
                parse_span(rec)

    def test_span_post_init_rejects_whitespace_ids_and_non_finite_values(self) -> None:
        with self.assertRaises(ValueError):
            Span("   ", "s", None, "op", "tool", 0, 10)
        with self.assertRaises(ValueError):
            Span("t", "  ", None, "op", "tool", 0, 10)
        with self.assertRaises(ValueError):
            Span("t", "s", None, "op", "tool", float("nan"), 10)
        with self.assertRaises(ValueError):
            Span("t", "s", None, "op", "tool", 0, float("inf"))
        with self.assertRaises(ValueError):
            Span("t", "s", None, "op", "tool", 0, 10, cost_usd=float("nan"))

    def test_jsonl_rejects_nan_constants_and_normalizes_empty_error_strings(self) -> None:
        bad_jsonl = json.dumps(
            {"trace_id": "t", "span_id": "s", "kind": "tool", "start_time_ms": 0, "end_time_ms": 1}
        ).replace("1}", "1, \"attributes\": {\"x\": NaN}}")
        with self.assertRaises(ValueError):
            load_spans_from_jsonl(bad_jsonl)

        sp = parse_span(
            {
                "trace_id": "t",
                "span_id": "s",
                "kind": "tool",
                "start_time_ms": 0,
                "end_time_ms": 10,
                "status": {"code": "STATUS_CODE_ERROR", "message": "   "},
                "error": {"type": "", "message": "  "},
            }
        )
        self.assertIsNone(sp.error_type)
        self.assertIsNone(sp.error_message)
        self.assertNotIn("error_type", sp.to_dict())

    def test_spans_to_jsonl_preserves_sub_microdollar_worm_chain(self) -> None:
        spans = [
            Span("t1", "s1", None, "root", "llm", 0, 100, prompt_tokens=10, cost_usd=0.0000004),
            Span("t1", "s2", "s1", "step", "llm", 10, 90, prompt_tokens=20, cost_usd=0.0000017),
        ]
        chained = chain_spans(spans)
        reloaded = load_spans_from_jsonl(spans_to_jsonl(chained))
        res = verify_span_chain(reloaded)
        self.assertTrue(res.valid, res.errors)
        self.assertAlmostEqual(reloaded[0].cost_usd, 4e-7, places=12)

    def test_integrity_rejects_trailing_newline_in_hashes(self) -> None:
        with self.assertRaises(ValueError):
            chain_spans([], genesis_hash=GENESIS_HASH + "\n")
        with self.assertRaises(ValueError):
            verify_span_chain([], genesis_hash=GENESIS_HASH + "\n")

        chained = chain_spans([Span("t", "s1", None, "op", "tool", 0, 10)])
        chained[0].attributes[PREV_HASH_ATTR] = GENESIS_HASH + "\n"
        self.assertFalse(verify_span_chain(chained).valid)

        chained2 = chain_spans([Span("t", "s1", None, "op", "tool", 0, 10)])
        chained2[0].attributes[SPAN_HASH_ATTR] += "\n"
        self.assertFalse(verify_span_chain(chained2).valid)


class TestLoopStormAndThresholdEdgeCases(unittest.TestCase):
    def test_loop_threshold_boundaries_and_severity_escalation(self) -> None:
        def make_calls(count: int, parent: str = "r") -> list[Span]:
            spans = [Span("t", "r", None, "root", "subagent", 0, 1000)]
            for i in range(count):
                spans.append(Span("t", f"c{i}", parent, "fetch", "tool", i * 10, i * 10 + 5))
            return spans

        self.assertEqual(detect_anomalies(make_calls(3)), [])
        at_thresh = detect_anomalies(make_calls(4))
        self.assertEqual(len(at_thresh), 1)
        self.assertEqual(at_thresh[0].severity, "high")

        critical = detect_anomalies(make_calls(6))
        self.assertEqual(len(critical), 1)
        self.assertEqual(critical[0].severity, "critical")

    def test_consecutive_cross_parent_loop_and_severity_and_evidence(self) -> None:
        spans = [
            Span("t", "p1", None, "sub1", "subagent", 0, 1000),
            Span("t", "p2", None, "sub2", "subagent", 0, 1000),
            Span("t", "f1", "p1", "search", "tool", 10, 20),
            Span("t", "f2", "p1", "search", "tool", 30, 40),
            Span("t", "f3", "p1", "search", "tool", 50, 60),
            Span("t", "f4", "p2", "search", "tool", 70, 80),
            Span("t", "f5", "p2", "search", "tool", 90, 100),
            Span("t", "f6", "p2", "search", "tool", 110, 120),
        ]
        found = [a for a in detect_anomalies(spans) if a.kind == "infinite_tool_loop"]
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].severity, "critical")
        self.assertTrue(found[0].evidence["consecutive"])
        self.assertEqual(found[0].evidence["span_kind"], "tool")
        self.assertEqual(found[0].evidence["threshold"], 4)

    def test_interleaved_span_breaks_consecutive_run_and_ignores_subagent_repeats(self) -> None:
        spans = [
            Span("t", "p1", None, "sub", "subagent", 0, 500),
            Span("t", "p2", None, "sub", "subagent", 0, 500),
            Span("t", "p3", None, "sub", "subagent", 0, 500),
            Span("t", "p4", None, "sub", "subagent", 0, 500),
            Span("t", "t1", "p1", "read", "tool", 10, 20),
            Span("t", "t2", "p2", "read", "tool", 30, 40),
            Span("t", "mid", "p2", "other", "tool", 50, 60),
            Span("t", "t3", "p3", "read", "tool", 70, 80),
            Span("t", "t4", "p4", "read", "tool", 90, 100),
        ]
        self.assertEqual(detect_anomalies(spans), [])

    def test_retry_storm_window_boundaries_zero_window_and_trace_isolation(self) -> None:
        def err_span(trace_id: str, sid: str, t_ms: float) -> Span:
            return Span(trace_id, sid, None, "ext_api", "tool", t_ms, t_ms + 1, status="error", error_type="HTTP503")

        # Exactly at boundary (60,000 ms span): detected
        at_bound = [err_span("t1", "e1", 0), err_span("t1", "e2", 30_000), err_span("t1", "e3", 60_000)]
        self.assertEqual(len([a for a in detect_anomalies(at_bound) if a.kind == "retry_storm"]), 1)

        # 1 ms outside window: not detected
        outside = [err_span("t1", "e1", 0), err_span("t1", "e2", 30_000), err_span("t1", "e3", 60_001)]
        self.assertEqual([a for a in detect_anomalies(outside) if a.kind == "retry_storm"], [])

        # Zero-width window simultaneous burst: detected
        burst = [err_span("t1", "e1", 100), err_span("t1", "e2", 100), err_span("t1", "e3", 100)]
        zero_cfg = AnomalyThresholds(retry_window_ms=0.0)
        self.assertEqual(len([a for a in detect_anomalies(burst, zero_cfg) if a.kind == "retry_storm"]), 1)

        # Cross-trace errors with same span name must NOT combine into a retry storm
        split_traces = [
            err_span("trace-a", "a1", 0),
            err_span("trace-a", "a2", 100),
            err_span("trace-b", "b1", 200),
            err_span("trace-b", "b2", 300),
        ]
        self.assertEqual([a for a in detect_anomalies(split_traces) if a.kind == "retry_storm"], [])

    def test_anomaly_thresholds_validation(self) -> None:
        bad_kwargs = [
            {"loop_repeat_threshold": 1},
            {"loop_repeat_threshold": True},
            {"retry_storm_threshold": 0},
            {"retry_storm_threshold": False},
            {"retry_window_ms": -1.0},
            {"retry_window_ms": float("nan")},
            {"token_spike_multiplier": 1.0},
            {"token_spike_multiplier": float("inf")},
            {"min_spike_tokens": 0},
            {"min_spike_tokens": True},
        ]
        for kwargs in bad_kwargs:
            with self.assertRaises(ValueError, msg=f"Accepted {kwargs!r}"):
                AnomalyThresholds(**kwargs)  # type: ignore[arg-type]


class TestOrphanTreesCyclesAndCriticalPath(unittest.TestCase):
    def test_multi_level_orphan_subtree_and_cross_trace_isolation(self) -> None:
        spans = [
            Span("t1", "o-root", "missing-p", "orphan.root", "subagent", 0, 1000),
            Span("t1", "o-child", "o-root", "orphan.child", "subagent", 100, 900),
            Span("t1", "o-grand", "o-child", "orphan.grand", "tool", 200, 800),
        ]
        analysis = analyze_trace(spans)
        self.assertEqual(analysis.root_span_ids, [])
        self.assertEqual(analysis.orphan_span_ids, ["o-root"])
        self.assertAlmostEqual(analysis.critical_path.critical_path_ms, 1000.0)
        self.assertEqual(
            analysis.critical_path.critical_path_span_ids,
            ["o-root", "o-child", "o-grand"],
        )

        # Cross-trace orphan masking regression: trace-b references missing "sp-1" present in trace-a
        mixed = [
            Span("trace-a", "sp-1", None, "a.root", "subagent", 0, 100),
            Span("trace-b", "sp-2", "sp-1", "b.orphan", "tool", 10, 50),
        ]
        orphans = [a for a in detect_anomalies(mixed) if a.kind == "orphan_span"]
        self.assertEqual(len(orphans), 1)
        self.assertEqual(orphans[0].span_ids, ["sp-2"])
        self.assertEqual(orphans[0].evidence["missing_parent_ids"], ["sp-1"])

    def test_pure_cycle_preserves_critical_path_and_renders_waterfall(self) -> None:
        spans = [
            Span("t", "a", "b", "op_a", "subagent", 0, 100),
            Span("t", "b", "a", "op_b", "subagent", 10, 90),
        ]
        analysis = analyze_trace(spans)
        self.assertAlmostEqual(analysis.critical_path.critical_path_ms, 100.0)
        self.assertAlmostEqual(analysis.critical_path.critical_path_ratio, 1.0)

        html_doc = render_waterfall_html(spans, title="Pure Cycle")
        self.assertIn("op_a", html_doc)
        self.assertIn("op_b", html_doc)

    def test_self_parent_and_disconnected_cycle_component(self) -> None:
        spans = [
            Span("t", "root", None, "root", "subagent", 0, 100),
            Span("t", "self", "self", "self.op", "tool", 10, 50),
            Span("t", "c1", "c2", "cycle.1", "subagent", 200, 900),
            Span("t", "c2", "c1", "cycle.2", "subagent", 250, 850),
        ]
        analysis = analyze_trace(spans)
        self.assertAlmostEqual(analysis.critical_path.critical_path_ms, 700.0)
        self_step = next(s for s in analysis.steps if s.span_id == "self")
        self.assertAlmostEqual(self_step.self_time_ms, 40.0)

        html_doc = render_waterfall_html(spans, title="Detached Cycle")
        for label in ("root", "self.op", "cycle.1", "cycle.2"):
            self.assertIn(label, html_doc)

    def test_clock_skewed_child_is_clamped_to_parent_bounds(self) -> None:
        spans = [
            Span("t", "root", None, "root", "subagent", 100, 1000),
            Span("t", "skewed", "root", "skewed", "tool", 0, 900),
        ]
        analysis = analyze_trace(spans)
        self.assertLessEqual(analysis.critical_path.critical_path_ms, 900.0)
        self.assertLessEqual(analysis.critical_path.critical_path_ratio, 1.0)

    def test_classify_failure_avoids_numeric_and_author_false_positives(self) -> None:
        self.assertEqual(
            classify_failure(
                Span("t", "s", None, "op", "tool", 0, 10, status="error", error_type="HTTP429")
            ),
            "rate_limit",
        )
        self.assertEqual(
            classify_failure(
                Span("t", "s", None, "op", "tool", 0, 10, status="error", error_message="item 5042 not found")
            ),
            "tool_error",
        )
        self.assertEqual(
            classify_failure(
                Span("t", "s", None, "op", "tool", 0, 10, status="error", error_message="id=42912 failed")
            ),
            "tool_error",
        )
        self.assertEqual(
            classify_failure(
                Span("t", "s", None, "op", "tool", 0, 10, status="error", error_message="author not found")
            ),
            "tool_error",
        )
        self.assertEqual(
            classify_failure(
                Span("t", "s", None, "op", "llm", 0, 10, status="error", error_type="AuthenticationError")
            ),
            "auth_error",
        )


class TestCostAndTokenAnomalyEdgeCases(unittest.TestCase):
    def test_token_spike_detects_two_span_and_dual_spike_traces(self) -> None:
        two_span = [
            Span("t", "l1", None, "router", "llm", 0, 100, prompt_tokens=1_000),
            Span("t", "l2", None, "synth", "llm", 100, 200, prompt_tokens=10_000),
        ]
        found_two = [a for a in detect_anomalies(two_span) if a.kind == "context_token_spike"]
        self.assertEqual(len(found_two), 1)
        self.assertEqual(found_two[0].span_ids, ["l2"])
        self.assertEqual(found_two[0].severity, "high")

        dual_spike = [
            Span("t", "l1", None, "c", "llm", 0, 10, prompt_tokens=1_000),
            Span("t", "l2", None, "c", "llm", 10, 20, prompt_tokens=1_000),
            Span("t", "l3", None, "c", "llm", 20, 30, prompt_tokens=20_000),
            Span("t", "l4", None, "c", "llm", 30, 40, prompt_tokens=20_000),
        ]
        found_dual = [a for a in detect_anomalies(dual_spike) if a.kind == "context_token_spike"]
        self.assertEqual({a.span_ids[0] for a in found_dual}, {"l3", "l4"})

    def test_token_spike_ignores_uniform_below_min_and_isolates_traces(self) -> None:
        uniform = [
            Span("t", f"l{i}", None, "c", "llm", i * 10, i * 10 + 5, prompt_tokens=10_000)
            for i in range(3)
        ]
        self.assertEqual(detect_anomalies(uniform), [])

        below_min = [
            Span("t", "l1", None, "c", "llm", 0, 10, prompt_tokens=100),
            Span("t", "l2", None, "c", "llm", 10, 20, prompt_tokens=3_000),
        ]
        self.assertEqual(detect_anomalies(below_min), [])

        multi_trace = [
            Span("ta", "a1", None, "c", "llm", 0, 10, prompt_tokens=1_000),
            Span("ta", "a2", None, "c", "llm", 10, 20, prompt_tokens=1_000),
            Span("ta", "a3", None, "c", "llm", 20, 30, prompt_tokens=1_000),
            Span("tb", "b1", None, "c", "llm", 30, 40, prompt_tokens=12_000),
            Span("tb", "b2", None, "c", "llm", 40, 50, prompt_tokens=12_000),
        ]
        self.assertEqual(detect_anomalies(multi_trace), [])

    def test_sub_microdollar_and_sub_ms_accumulation_without_rounding_drift(self) -> None:
        spans = [
            Span(
                "t-micro",
                f"s{i}",
                None,
                "tiny",
                "llm",
                i * 0.001,
                i * 0.001 + 0.0004,
                prompt_tokens=1,
                cost_usd=4e-7,
                model="mini",
                agent_id="worker",
            )
            for i in range(1_000)
        ]
        analysis = analyze_trace(spans)
        self.assertAlmostEqual(analysis.total_cost_usd, 0.0004, places=6)
        self.assertAlmostEqual(analysis.by_agent["worker"]["cost_usd"], 0.0004, places=6)
        self.assertAlmostEqual(analysis.by_agent["worker"]["total_duration_ms"], 0.4, places=3)

        costs = summarize_session_costs(spans)
        self.assertAlmostEqual(costs["total_cost_usd"], 0.0004, places=6)
        self.assertAlmostEqual(costs["by_trace"]["t-micro"]["cost_usd"], 0.0004, places=6)
        self.assertAlmostEqual(costs["by_kind"]["llm"]["cost_usd"], 0.0004, places=6)
        self.assertAlmostEqual(costs["by_model"]["mini"]["cost_usd"], 0.0004, places=6)
        self.assertAlmostEqual(costs["by_agent"]["worker"]["cost_usd"], 0.0004, places=6)
        self.assertEqual(len(costs["top_expensive_spans"]), 5)


class TestWaterfallCliAndMcpHardening(unittest.TestCase):
    def test_waterfall_escapes_script_breakout_and_clamps_end_edge_span(self) -> None:
        spans = [
            Span("t", "r", None, "</script><!--<script>alert('x')</script>", "subagent", 0, 100),
            Span("t", "end", "r", "instant_end", "tool", 100, 100),
        ]
        doc = render_waterfall_html(spans, title="XSS <Test>")
        self.assertIn("XSS &lt;Test&gt;", doc)
        self.assertNotIn("</script><!--<script>", doc)
        self.assertIn("<\\/script>", doc)
        self.assertIn("<\\!--", doc)
        self.assertIn('"left_pct": 99.2', doc)

    def test_cli_honors_trace_id_for_anomalies_and_costs(self) -> None:
        spans = [
            Span("ta", "a1", None, "op", "tool", 0, 10, cost_usd=0.01),
            Span("tb", "b1", "missing", "orphan", "tool", 0, 10, cost_usd=0.05),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "multi.jsonl"
            p.write_text(spans_to_jsonl(spans), encoding="utf-8")

            buf = StringIO()
            with patch("sys.stdout", buf):
                rc = cli_main(["anomalies", "--input", str(p), "--trace-id", "ta"])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(buf.getvalue())["anomaly_count"], 0)

            buf2 = StringIO()
            with patch("sys.stdout", buf2):
                rc2 = cli_main(["costs", "--input", str(p), "--trace-id", "tb"])
            self.assertEqual(rc2, 0)
            cost_json = json.loads(buf2.getvalue())
            self.assertEqual(cost_json["trace_count"], 1)
            self.assertAlmostEqual(cost_json["total_cost_usd"], 0.05, places=6)

            with self.assertRaises(ValueError):
                cli_main(["costs", "--input", str(p), "--trace-id", "nonexistent"])

    def test_mcp_rejects_bool_and_invalid_thresholds(self) -> None:
        for bad_args in (
            {"sample": "loop_storm", "loop_repeat_threshold": True},
            {"sample": "loop_storm", "retry_storm_threshold": 1},
            {"sample": "loop_storm", "token_spike_multiplier": 0.5},
            {"sample": "loop_storm", "min_spike_tokens": False},
        ):
            resp = handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 77,
                    "method": "tools/call",
                    "params": {"name": "detect_anomalies", "arguments": bad_args},
                }
            )
            assert resp is not None
            self.assertTrue(resp["result"].get("isError", False), f"Accepted {bad_args!r}")


if __name__ == "__main__":
    unittest.main()
