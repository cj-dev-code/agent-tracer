"""Command-line interface for agent-tracer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from agent_tracer.analyzer import analyze_trace, summarize_session_costs
from agent_tracer.anomalies import detect_anomalies, summarize_anomalies
from agent_tracer.samples import get_sample_names, get_sample_spans
from agent_tracer.schema import Span, load_spans_from_file
from agent_tracer.waterfall import write_waterfall_html


def _load_input_spans(input_path: str | None, sample: str | None) -> list[Span]:
    if input_path:
        return load_spans_from_file(input_path)
    if sample:
        return get_sample_spans(sample)
    return get_sample_spans("healthy")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-tracer",
        description="OpenTelemetry-compatible Agent Trace Visualizer & Diagnostics Engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd in ("analyze", "anomalies", "costs"):
        p = sub.add_parser(cmd)
        p.add_argument("--input", "-i", help="Path to JSONL trace file")
        p.add_argument(
            "--sample",
            "-s",
            choices=get_sample_names(),
            default="healthy",
            help="Bundled sample fixture name",
        )
        p.add_argument("--trace-id", help="Filter to a specific trace_id")
        p.add_argument("--json", action="store_true", help="Output JSON")

    wf = sub.add_parser("waterfall", help="Generate standalone HTML waterfall report")
    wf.add_argument("--input", "-i", help="Path to JSONL trace file")
    wf.add_argument(
        "--sample",
        "-s",
        choices=get_sample_names(),
        default="loop_storm",
        help="Bundled sample fixture name",
    )
    wf.add_argument(
        "--output",
        "-o",
        default="reports/waterfall_demo.html",
        help="Output HTML file path",
    )
    wf.add_argument("--title", help="Custom report title")

    demo = sub.add_parser("demo", help="Generate demo HTML waterfall report")
    demo.add_argument(
        "--sample",
        "-s",
        choices=get_sample_names(),
        default="loop_storm",
        help="Sample fixture to render",
    )
    demo.add_argument(
        "--output",
        "-o",
        default="reports/waterfall_demo.html",
        help="Output HTML file path",
    )
    return parser


def _filter_trace_spans(spans: list[Span], trace_id: str | None) -> list[Span]:
    if trace_id is None:
        return spans
    filtered = [s for s in spans if s.trace_id == trace_id]
    if not filtered:
        raise ValueError(f"No spans found for trace_id={trace_id!r}")
    return filtered


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "analyze":
        spans = _load_input_spans(args.input, args.sample)
        result = analyze_trace(spans, trace_id=args.trace_id).to_dict()
        print(json.dumps(result, indent=2))
        return 0

    if args.command == "anomalies":
        spans = _filter_trace_spans(_load_input_spans(args.input, args.sample), args.trace_id)
        found = detect_anomalies(spans)
        print(json.dumps(summarize_anomalies(found), indent=2))
        return 0

    if args.command == "costs":
        spans = _filter_trace_spans(_load_input_spans(args.input, args.sample), args.trace_id)
        print(json.dumps(summarize_session_costs(spans), indent=2))
        return 0

    if args.command in ("waterfall", "demo"):
        spans = _load_input_spans(getattr(args, "input", None), args.sample)
        title = getattr(args, "title", None) or f"Agent Trace Demo ({args.sample})"
        out_path = write_waterfall_html(spans, Path(args.output), title=title)
        print(json.dumps({"output_path": str(out_path.resolve()), "spans": len(spans)}))
        return 0

    parser.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
