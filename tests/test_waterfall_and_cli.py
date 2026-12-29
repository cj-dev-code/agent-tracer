"""Tests for HTML waterfall generation and CLI."""

from __future__ import annotations

import json
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from agent_tracer.cli import main as cli_main
from agent_tracer.samples import get_sample_spans
from agent_tracer.waterfall import render_waterfall_html, write_waterfall_html


class TestWaterfallAndCli(unittest.TestCase):
    def test_render_waterfall_html_contains_trace_and_controls(self) -> None:
        html_doc = render_waterfall_html(
            get_sample_spans("loop_storm"), title="Loop Storm Inspection"
        )
        self.assertIn("<!DOCTYPE html>", html_doc)
        self.assertIn("Loop Storm Inspection", html_doc)
        self.assertIn("trace-loop-storm-002", html_doc)
        self.assertIn("infinite_tool_loop", html_doc)
        self.assertIn("Span Inspector", html_doc)

    def test_render_waterfall_empty_raises(self) -> None:
        with self.assertRaises(ValueError):
            render_waterfall_html([])

    def test_write_waterfall_html_creates_parent_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "nested" / "out.html"
            written = write_waterfall_html(get_sample_spans("healthy"), dest)
            self.assertTrue(written.exists())
            self.assertIn("trace-healthy-001", written.read_text(encoding="utf-8"))

    def test_cli_analyze_and_anomalies_and_costs(self) -> None:
        for cmd in ("analyze", "anomalies", "costs"):
            buf = StringIO()
            with patch("sys.stdout", buf):
                rc = cli_main([cmd, "--sample", "loop_storm"])
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertIsInstance(parsed, dict)

    def test_cli_demo_writes_html(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "demo.html"
            buf = StringIO()
            with patch("sys.stdout", buf):
                rc = cli_main(["demo", "--sample", "timeout_cascade", "--output", str(out)])
            self.assertEqual(rc, 0)
            self.assertTrue(out.exists())
            meta = json.loads(buf.getvalue())
            self.assertEqual(meta["spans"], 5)


if __name__ == "__main__":
    unittest.main()
