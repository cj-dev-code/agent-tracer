"""Tests for schema ingestion and normalization."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent_tracer.schema import (
    Span,
    load_spans_from_file,
    load_spans_from_jsonl,
    parse_span,
    parse_timestamp_ms,
    spans_to_jsonl,
)


class TestSchema(unittest.TestCase):
    def test_parse_timestamp_ms_iso_z(self) -> None:
        ms = parse_timestamp_ms("2026-01-01T00:00:01Z")
        self.assertGreater(ms, 1_700_000_000_000.0)

    def test_parse_timestamp_ms_units(self) -> None:
        self.assertAlmostEqual(parse_timestamp_ms(1760000000), 1760000000000.0)
        self.assertAlmostEqual(parse_timestamp_ms(1760000000000), 1760000000000.0)
        self.assertAlmostEqual(parse_timestamp_ms(1760000000000000), 1760000000000.0)
        self.assertAlmostEqual(parse_timestamp_ms(1760000000000000000), 1760000000000.0)

    def test_parse_timestamp_rejects_bool_and_empty(self) -> None:
        with self.assertRaises(ValueError):
            parse_timestamp_ms(True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            parse_timestamp_ms("   ")

    def test_parse_flat_span(self) -> None:
        span = parse_span(
            {
                "trace_id": "t1",
                "span_id": "s1",
                "parent_span_id": None,
                "name": "planner.chat",
                "kind": "llm",
                "start_time_ms": 1000.0,
                "end_time_ms": 1500.0,
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "cost_usd": 0.002,
                "status": "ok",
                "model": "gemini-2.5-pro",
            }
        )
        self.assertEqual(span.duration_ms, 500.0)
        self.assertEqual(span.total_tokens, 150)
        self.assertEqual(span.model, "gemini-2.5-pro")

    def test_parse_otel_nested_span(self) -> None:
        span = parse_span(
            {
                "traceId": "t-otel",
                "spanId": "s-otel",
                "parentSpanId": "p-otel",
                "operation_name": "rag.query",
                "kind": "retriever",
                "startTimeUnixNano": 1_760_000_000_000_000_000,
                "endTimeUnixNano": 1_760_000_000_250_000_000,
                "status": {"code": "STATUS_CODE_ERROR", "message": "504 timeout"},
                "attributes": {
                    "gen_ai.usage.input_tokens": 300,
                    "gen_ai.usage.output_tokens": 20,
                    "gen_ai.usage.cost_usd": 0.001,
                    "agent.id": "rag_agent",
                },
            }
        )
        self.assertEqual(span.kind, "retrieval")
        self.assertEqual(span.status, "error")
        self.assertEqual(span.error_message, "504 timeout")
        self.assertEqual(span.prompt_tokens, 300)
        self.assertEqual(span.agent_id, "rag_agent")
        self.assertAlmostEqual(span.duration_ms, 250.0, places=2)

    def test_invalid_kind_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_span(
                {
                    "trace_id": "t1",
                    "span_id": "s1",
                    "kind": "database_unknown",
                    "start_time_ms": 100,
                    "end_time_ms": 200,
                }
            )

    def test_end_before_start_raises(self) -> None:
        with self.assertRaises(ValueError):
            Span(
                trace_id="t1",
                span_id="s1",
                parent_span_id=None,
                name="bad",
                kind="tool",
                start_time_ms=500,
                end_time_ms=100,
            )

    def test_jsonl_roundtrip_and_blank_lines(self) -> None:
        s1 = Span("t1", "s1", None, "root", "subagent", 1000, 2000)
        s2 = Span("t1", "s2", "s1", "call", "tool", 1100, 1400)
        jsonl = "\n" + spans_to_jsonl([s1, s2]) + "\n"
        loaded = load_spans_from_jsonl(jsonl)
        self.assertEqual(len(loaded), 2)
        self.assertEqual(loaded[1].parent_span_id, "s1")

    def test_malformed_jsonl_reports_line_number(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            load_spans_from_jsonl('{"trace_id":"t1"}\n{not valid json}')
        self.assertIn("line 1", str(ctx.exception))

    def test_load_spans_from_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "trace.jsonl"
            p.write_text(
                json.dumps(
                    {
                        "trace_id": "tf",
                        "span_id": "sf",
                        "parent_span_id": None,
                        "name": "llm",
                        "kind": "llm",
                        "start_time_ms": 10,
                        "end_time_ms": 20,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            spans = load_spans_from_file(p)
            self.assertEqual(len(spans), 1)
            self.assertEqual(spans[0].trace_id, "tf")


if __name__ == "__main__":
    unittest.main()
