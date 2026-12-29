"""Edge-case, determinism, schema, and HTML waterfall safety tests for agent-tracer."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from agent_tracer.schema import Span, parse_timestamp_ms
from agent_tracer.waterfall import render_waterfall_html, write_waterfall_html


def _make_span(
    span_id: str,
    *,
    parent_span_id: str | None = None,
    start: float = 1_700_000_000_000.0,
    end: float = 1_700_000_000_100.0,
    kind: str = "llm",
    status: str = "ok",
    name: str = "step",
) -> Span:
    return Span(
        trace_id="trace-hardening-1",
        span_id=span_id,
        parent_span_id=parent_span_id,
        name=name,
        kind=kind,
        start_time_ms=start,
        end_time_ms=end,
        status=status,
        prompt_tokens=10,
        completion_tokens=5,
        cost_usd=0.001,
    )


class HardeningEdgeCaseTests(unittest.TestCase):
    def test_parse_timestamp_ms_boundaries_and_errors(self) -> None:
        # Seconds -> ms, ms -> ms, us -> ms, ns -> ms
        self.assertAlmostEqual(parse_timestamp_ms(1_700_000_000), 1_700_000_000_000.0)
        self.assertAlmostEqual(parse_timestamp_ms(1_700_000_000_000), 1_700_000_000_000.0)
        self.assertAlmostEqual(parse_timestamp_ms(1_700_000_000_000_000), 1_700_000_000_000.0)
        self.assertAlmostEqual(parse_timestamp_ms(1_700_000_000_000_000_000), 1_700_000_000_000.0)
        self.assertGreater(parse_timestamp_ms("2026-01-01T00:00:00Z"), 0)

        for bad in (True, "", "   ", math.nan, math.inf):
            with self.assertRaises(ValueError):
                parse_timestamp_ms(bad)  # type: ignore[arg-type]

    def test_waterfall_rejects_empty_and_non_string_title(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty"):
            render_waterfall_html([])
        span = _make_span("s1")
        with self.assertRaisesRegex(ValueError, "title"):
            render_waterfall_html([span], title=123)  # type: ignore[arg-type]

    def test_waterfall_handles_cycles_and_is_deterministic(self) -> None:
        s1 = _make_span("a", parent_span_id="b", name="node-a <script>alert(1)</script>")
        s2 = _make_span("b", parent_span_id="a", start=1_700_000_000_010.0, end=1_700_000_000_080.0)
        html1 = render_waterfall_html([s1, s2], title="Cycle Test")
        html2 = render_waterfall_html([s1, s2], title="Cycle Test")
        self.assertEqual(html1, html2)

    def test_waterfall_html_light_paper_safe_dom_and_shortcuts(self) -> None:
        s1 = _make_span("root", name="root-llm <img src=x onerror=alert(1)>")
        s2 = _make_span("child", parent_span_id="root", kind="tool", status="error", name="tool-call")
        with tempfile.TemporaryDirectory() as tmp_dir:
            out = Path(tmp_dir) / "wf.html"
            write_waterfall_html([s1, s2], out, title="Hardening Waterfall")
            content = out.read_text(encoding="utf-8")

        # Light-paper palette and >=44px touch targets
        self.assertIn("#FFFCF0", content)
        self.assertIn("#F6F4EA", content)
        self.assertIn("min-height: 44px", content)
        # Keyboard shortcuts (/ and Escape)
        self.assertIn('e.key === "/"', content)
        self.assertIn('e.key === "Escape"', content)
        # Zero untrusted innerHTML assignment
        self.assertNotIn(".innerHTML =", content)
        self.assertNotIn(".innerHTML=", content)


if __name__ == "__main__":
    unittest.main()
