"""Additional edge-case tests for schema, analyzer, anomalies, and MCP error handling."""

from __future__ import annotations

import json
import unittest
from io import StringIO
from unittest.mock import patch

from agent_tracer.analyzer import analyze_trace, summarize_session_costs
from agent_tracer.anomalies import detect_anomalies
from agent_tracer.mcp_server import handle_request
from agent_tracer.schema import Span, parse_span, parse_timestamp_ms


class TestEdgeCases(unittest.TestCase):
    def test_parse_timestamp_iso_with_offset(self) -> None:
        ms = parse_timestamp_ms("2026-05-01T12:00:00+02:00")
        self.assertGreater(ms, 1_700_000_000_000.0)

    def test_parse_timestamp_numeric_string(self) -> None:
        self.assertAlmostEqual(parse_timestamp_ms("1760000000000"), 1760000000000.0)

    def test_parse_span_non_dict_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_span(["not", "a", "dict"])  # type: ignore[arg-type]

    def test_parse_span_missing_timestamps_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_span({"trace_id": "t", "span_id": "s", "kind": "llm"})

    def test_parse_span_error_fields_promote_status_to_error(self) -> None:
        sp = parse_span(
            {
                "trace_id": "t",
                "span_id": "s",
                "kind": "tool",
                "start_time_ms": 100,
                "end_time_ms": 200,
                "error": {"type": "ToolCrash", "message": "exit code 1"},
            }
        )
        self.assertEqual(sp.status, "error")
        self.assertEqual(sp.error_type, "ToolCrash")
        self.assertEqual(sp.error_message, "exit code 1")

    def test_analyze_trace_cycle_does_not_infinite_loop(self) -> None:
        s1 = Span("t", "a", "b", "op_a", "subagent", 0, 100)
        s2 = Span("t", "b", "a", "op_b", "subagent", 10, 90)
        res = analyze_trace([s1, s2])
        self.assertEqual(res.span_count, 2)
        self.assertGreaterEqual(res.critical_path.critical_path_ms, 0.0)

    def test_analyze_trace_zero_duration_spans(self) -> None:
        s1 = Span("t", "z1", None, "instant", "tool", 500, 500)
        res = analyze_trace([s1])
        self.assertEqual(res.total_wall_time_ms, 0.0)
        self.assertEqual(res.critical_path.critical_path_ratio, 0.0)

    def test_detect_anomalies_empty_returns_empty(self) -> None:
        self.assertEqual(detect_anomalies([]), [])

    def test_detect_anomalies_ignores_single_llm_for_token_spike(self) -> None:
        sp = Span("t", "s1", None, "big.chat", "llm", 0, 100, prompt_tokens=50_000)
        self.assertEqual(detect_anomalies([sp]), [])

    def test_summarize_session_costs_by_model_and_agent(self) -> None:
        spans = [
            Span("t1", "s1", None, "c1", "llm", 0, 10, prompt_tokens=100, completion_tokens=50, cost_usd=0.01, model="m1", agent_id="a1"),
            Span("t1", "s2", "s1", "c2", "tool", 10, 20, cost_usd=0.0, agent_id="a2"),
        ]
        summary = summarize_session_costs(spans)
        self.assertIn("m1", summary["by_model"])
        self.assertIn("a1", summary["by_agent"])
        self.assertIn("a2", summary["by_agent"])

    def test_mcp_unknown_tool_returns_method_not_found(self) -> None:
        resp = handle_request(
            {
                "jsonrpc": "2.0",
                "id": 99,
                "method": "tools/call",
                "params": {"name": "nonexistent_tool", "arguments": {}},
            }
        )
        assert resp is not None
        self.assertEqual(resp["error"]["code"], -32601)

    def test_mcp_tool_validation_error_returns_is_error_true(self) -> None:
        resp = handle_request(
            {
                "jsonrpc": "2.0",
                "id": 100,
                "method": "tools/call",
                "params": {"name": "analyze_trace", "arguments": {}},
            }
        )
        assert resp is not None
        self.assertTrue(resp["result"]["isError"])
        self.assertIn("Provide one of", resp["result"]["content"][0]["text"])


if __name__ == "__main__":
    unittest.main()
