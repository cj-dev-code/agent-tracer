"""Deterministic regression tests for Staff-level hardening fixes."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from agent_tracer.analyzer import analyze_trace, classify_failure
from agent_tracer.integrity import chain_spans, verify_span_chain
from agent_tracer.mcp_server import ALLOWED_ROOTS_ENV, handle_request
from agent_tracer.schema import Span, load_spans_from_jsonl, parse_span, parse_timestamp_ms
from agent_tracer.waterfall import render_waterfall_html, write_waterfall_html

SERVER_SCRIPT = (
    Path(__file__).resolve().parents[1] / "src" / "agent_tracer" / "mcp_server.py"
)


class TestSchemaHardeningRegressions(unittest.TestCase):
    def test_jsonl_preserves_unicode_line_and_paragraph_separators(self) -> None:
        raw_line = (
            '{"trace_id":"t1","span_id":"s1","kind":"tool","name":"line\u2028sep\u2029ok",'
            '"start_time_ms":0,"end_time_ms":10}'
        )
        spans = load_spans_from_jsonl(raw_line + "\r\n\n")
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0].name, "line\u2028sep\u2029ok")

    def test_overflow_and_bad_field_types_raise_value_error_with_line_number(self) -> None:
        with self.assertRaises(ValueError):
            parse_timestamp_ms(10**400)

        for bad_record in (
            {"trace_id": "t", "span_id": "s", "kind": "tool", "start_time_ms": 10**400, "end_time_ms": 10**400},
            {"trace_id": "t", "span_id": "s", "kind": "llm", "start_time_ms": 0, "end_time_ms": 10, "prompt_tokens": 12.9},
            {"trace_id": "t", "span_id": "s", "kind": "llm", "start_time_ms": 0, "end_time_ms": 10, "prompt_tokens": ["bad"]},
            {"trace_id": "t", "span_id": "s", "kind": "llm", "start_time_ms": 0, "end_time_ms": 10, "cost_usd": {"bad": 1}},
            {"trace_id": "t", "span_id": "s", "kind": "llm", "start_time_ms": 0, "end_time_ms": 10, "cost_usd": 10**400},
            {"trace_id": "t", "span_id": "s", "kind": "tool", "start_time_ms": 0, "end_time_ms": 10, "attributes": ["not", "dict"]},
        ):
            with self.assertRaises(ValueError, msg=f"Accepted {bad_record!r}"):
                parse_span(bad_record)

        bad_jsonl = (
            '{"trace_id":"t","span_id":"ok","kind":"tool","start_time_ms":0,"end_time_ms":1}\n'
            '{"trace_id":"t","span_id":"bad","kind":"llm","start_time_ms":0,"end_time_ms":1,"prompt_tokens":2.5}\n'
        )
        with self.assertRaises(ValueError) as ctx:
            load_spans_from_jsonl(bad_jsonl)
        self.assertIn("line 2", str(ctx.exception))

    def test_span_post_init_validates_parent_id_types_and_duration_overflow(self) -> None:
        for bad_parent in ("", "   ", 123):
            with self.assertRaises(ValueError, msg=f"Accepted parent_span_id={bad_parent!r}"):
                Span("t", "s", bad_parent, "op", "tool", 0, 10)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            Span("t", "s", None, "op", "tool", -1e308, 1e308)
        with self.assertRaises(ValueError):
            Span("t", "s", None, "op", "llm", 0, 10, prompt_tokens=1.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Span("t", "s", None, "op", "tool", "0", 10)  # type: ignore[arg-type]


class TestAnalyzerHardeningRegressions(unittest.TestCase):
    def test_clock_skewed_child_before_parent_does_not_inflate_critical_path(self) -> None:
        spans = [
            Span("t", "root", None, "root", "subagent", 100.0, 500.0),
            Span("t", "early", "root", "early", "tool", 0.0, 50.0),
            Span("t", "late", "root", "late", "tool", 600.0, 900.0),
            Span("t", "zero", "root", "zero", "tool", 300.0, 300.0),
        ]
        analysis = analyze_trace(spans)
        self.assertAlmostEqual(analysis.critical_path.critical_path_ms, 400.0)
        self.assertEqual(analysis.critical_path.critical_path_span_ids, ["root"])
        self.assertLessEqual(analysis.critical_path.critical_path_ratio, 1.0)

    def test_analyze_trace_isolates_first_trace_when_trace_id_omitted(self) -> None:
        spans = [
            Span("trace-a", "sp-1", None, "a.root", "subagent", 0, 100, cost_usd=0.01),
            Span("trace-b", "sp-1", None, "b.root", "subagent", 500, 900, cost_usd=0.09),
            Span("trace-b", "sp-2", "sp-1", "b.child", "tool", 600, 800, status="error", error_type="TimeoutError"),
        ]
        analysis = analyze_trace(spans)
        self.assertEqual(analysis.trace_id, "trace-a")
        self.assertEqual(analysis.span_count, 1)
        self.assertAlmostEqual(analysis.total_wall_time_ms, 100.0)
        self.assertAlmostEqual(analysis.total_cost_usd, 0.01, places=6)
        self.assertEqual(analysis.error_count, 0)

    def test_disconnected_cycle_picks_longest_span_as_root(self) -> None:
        spans = [
            Span("t", "short", "long", "short", "subagent", 0, 50),
            Span("t", "long", "short", "long", "subagent", 0, 100),
        ]
        analysis = analyze_trace(spans)
        self.assertAlmostEqual(analysis.critical_path.critical_path_ms, 100.0)
        self.assertAlmostEqual(analysis.critical_path.critical_path_ratio, 1.0)
        self.assertEqual(analysis.critical_path.critical_path_span_ids[0], "long")

    def test_deep_span_chain_avoids_recursion_error_in_analyzer_and_waterfall(self) -> None:
        depth = 1_500
        spans = [
            Span(
                "t-deep",
                f"s{i}",
                None if i == 0 else f"s{i - 1}",
                f"op-{i}",
                "subagent",
                float(i),
                float(depth * 2 - i),
            )
            for i in range(depth)
        ]
        analysis = analyze_trace(spans)
        self.assertEqual(analysis.span_count, depth)
        self.assertAlmostEqual(analysis.critical_path.critical_path_ms, float(depth * 2))
        self.assertEqual(len(analysis.critical_path.critical_path_span_ids), depth)

        html_doc = render_waterfall_html(spans, title="Deep Trace")
        self.assertIn("op-1499", html_doc)

    def test_classify_failure_ignores_none_and_bool_http_status_code(self) -> None:
        s_none = Span(
            "t", "s1", None, "op", "llm", 0, 10, status="error", error_message="boom",
            attributes={"http.status_code": None},
        )
        s_bool = Span(
            "t", "s2", None, "op", "llm", 0, 10, status="error", error_message="boom",
            attributes={"http.status_code": True},
        )
        self.assertEqual(classify_failure(s_none), "unknown_error")
        self.assertEqual(classify_failure(s_bool), "unknown_error")


class TestWaterfallIntegrityAndMcpRegressions(unittest.TestCase):
    def test_waterfall_includes_valid_sha256_csp_and_scopes_single_trace(self) -> None:
        spans = [
            Span("t-main", "r1", None, "main.op", "subagent", 0, 0.5),
            Span("t-other", "r1", None, "other.leak", "tool", 0, 500.0),
        ]
        doc = render_waterfall_html(spans, title="CSP Check")
        csp_match = re.search(
            r'<meta http-equiv="Content-Security-Policy" content="([^"]+)" />', doc
        )
        self.assertIsNotNone(csp_match, "Missing CSP meta tag")
        csp = csp_match.group(1)  # type: ignore[union-attr]
        self.assertIn("default-src 'none'", csp)
        self.assertIn("base-uri 'none'", csp)
        self.assertIn("object-src 'none'", csp)
        self.assertIn("form-action 'none'", csp)

        hash_match = re.search(r"script-src 'sha256-([^']+)'", csp)
        self.assertIsNotNone(hash_match, "Missing script-src SHA-256 hash")
        script_match = re.search(r"<script>(.*)</script>", doc, re.DOTALL)
        self.assertIsNotNone(script_match, "Missing inline script tag")
        expected_hash = base64.b64encode(
            hashlib.sha256(script_match.group(1).encode("utf-8")).digest()  # type: ignore[union-attr]
        ).decode("ascii")
        self.assertEqual(hash_match.group(1), expected_hash)  # type: ignore[union-attr]

        self.assertIn("main.op", doc)
        self.assertNotIn("other.leak", doc)
        # Sub-millisecond trace fills 100% of bar width instead of clamping wall_ms to 1.0.
        self.assertIn('"width_pct": 100.0', doc)

    def test_write_waterfall_html_does_not_create_dir_on_empty_spans(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            nested = Path(tmp) / "should_not_exist" / "out.html"
            with self.assertRaises(ValueError):
                write_waterfall_html([], nested)
            self.assertFalse(nested.parent.exists())

    def test_integrity_rejects_bool_mutation_on_numeric_fields(self) -> None:
        base = chain_spans([Span("t", "s1", None, "op", "llm", 0.0, 1.0, prompt_tokens=1, cost_usd=1.0)])
        for field_name in ("prompt_tokens", "cost_usd", "start_time_ms", "end_time_ms"):
            tampered = chain_spans([Span("t", "s1", None, "op", "llm", 0.0, 1.0, prompt_tokens=1, cost_usd=1.0)])
            setattr(tampered[0], field_name, True)
            res = verify_span_chain(tampered)
            self.assertFalse(res.valid, f"Bool mutation on {field_name} passed verification")
        self.assertTrue(verify_span_chain(base).valid)

    def test_mcp_strict_params_types_and_empty_jsonl_waterfall(self) -> None:
        bad_params = handle_request({"jsonrpc": "2.0", "id": 1, "method": "ping", "params": []})
        assert bad_params is not None
        self.assertEqual(bad_params["error"]["code"], -32602)

        bad_args = handle_request(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "analyze_trace", "arguments": "nope"},
            }
        )
        assert bad_args is not None
        self.assertEqual(bad_args["error"]["code"], -32602)

        for tool_name, arguments in (
            ("analyze_trace", {"sample": "healthy", "trace_id": 123}),
            ("render_waterfall_html", {"sample": "healthy", "output_path": 123}),
            ("render_waterfall_html", {"sample": "healthy", "title": ["bad"]}),
        ):
            resp = handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": tool_name, "arguments": arguments},
                }
            )
            assert resp is not None
            self.assertTrue(resp["result"].get("isError", False), f"Accepted {arguments!r}")

        with tempfile.TemporaryDirectory() as tmp:
            empty_file = Path(tmp) / "empty.jsonl"
            empty_file.write_text("\n", encoding="utf-8")
            nan_req = '{"jsonrpc":"2.0","id":4,"method":"ping","x":NaN}\n'
            empty_req = json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {
                        "name": "render_waterfall_html",
                        "arguments": {"file_path": str(empty_file)},
                    },
                }
            ) + "\n"
            multi_jsonl = (
                '{"trace_id":"t1","span_id":"s1","kind":"tool","start_time_ms":0,"end_time_ms":10}\n'
                '{"trace_id":"t2","span_id":"s2","kind":"tool","start_time_ms":0,"end_time_ms":20}\n'
            )
            multi_req = json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "tools/call",
                    "params": {
                        "name": "render_waterfall_html",
                        "arguments": {"jsonl": multi_jsonl},
                    },
                }
            ) + "\n"
            env = {**os.environ, ALLOWED_ROOTS_ENV: tmp}
            proc = subprocess.run(
                [sys.executable, str(SERVER_SCRIPT)],
                input=nan_req + empty_req + multi_req,
                text=True,
                capture_output=True,
                check=True,
                env=env,
            )
            responses = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
            self.assertEqual(len(responses), 3)
            self.assertEqual(responses[0]["error"]["code"], -32700)
            self.assertTrue(responses[1]["result"]["isError"])
            self.assertIn("empty", responses[1]["result"]["content"][0]["text"].lower())
            self.assertEqual(responses[2]["result"]["structuredContent"]["span_count"], 1)


if __name__ == "__main__":
    unittest.main()
