"""Zero-dependency stdio MCP server for agent-tracer (JSON-RPC 2.0)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

# Ensure `src/` is on sys.path when invoked directly as a script.
_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from agent_tracer.analyzer import analyze_trace, summarize_session_costs
from agent_tracer.anomalies import AnomalyThresholds, detect_anomalies, summarize_anomalies
from agent_tracer.samples import get_sample_names, get_sample_spans
from agent_tracer.schema import Span, load_spans_from_file, load_spans_from_jsonl
from agent_tracer.waterfall import render_waterfall_html, write_waterfall_html

SERVER_INFO = {"name": "agent-tracer", "version": "1.0.0"}
SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
ALLOWED_ROOTS_ENV = "AGENT_TRACER_ALLOWED_ROOTS"
_PACKAGE_ROOT = Path(__file__).resolve().parents[2]


def _log(msg: str) -> None:
    print(f"[agent-tracer-mcp] {msg}", file=sys.stderr, flush=True)


def get_allowed_roots(allowed_roots: Sequence[str | Path] | None = None) -> tuple[Path, ...]:
    """Return resolved workspace roots permitted for MCP file reads and writes."""
    if allowed_roots is not None:
        raw_entries = [str(item) for item in allowed_roots]
    else:
        env_val = os.environ.get(ALLOWED_ROOTS_ENV, "")
        raw_entries = env_val.split(os.pathsep) if env_val else []

    resolved: list[Path] = []
    seen: set[Path] = set()
    for entry in raw_entries:
        cleaned = entry.strip()
        if not cleaned:
            continue
        root = Path(cleaned).expanduser().resolve(strict=False)
        if root not in seen:
            seen.add(root)
            resolved.append(root)

    if resolved:
        return tuple(resolved)
    if allowed_roots is not None:
        raise ValueError("At least one allowed root directory must be configured")

    defaults: list[Path] = []
    for default_root in (Path.cwd().resolve(strict=False), _PACKAGE_ROOT):
        if default_root not in seen:
            seen.add(default_root)
            defaults.append(default_root)
    return tuple(defaults)


def validate_sandboxed_path(
    raw_path: str | Path,
    *,
    arg_name: str = "path",
    allowed_roots: Sequence[str | Path] | None = None,
    allow_directory: bool = False,
) -> Path:
    """Resolve and verify a path remains strictly within allowed workspace roots."""
    if not isinstance(raw_path, (str, Path)):
        raise ValueError(f"{arg_name} must be a string path")
    text = str(raw_path)
    if not text.strip():
        raise ValueError(f"{arg_name} must be a non-empty path")
    if "\x00" in text:
        raise ValueError(f"{arg_name} contains null byte")

    candidate = Path(text).expanduser()
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    # Resolve symlinks and '..' before containment checking (strict=False handles
    # non-existent output files and dangling symlink escapes without leaking host paths).
    resolved = candidate.resolve(strict=False)
    roots = get_allowed_roots(allowed_roots)
    if not any(resolved.is_relative_to(root) for root in roots):
        raise ValueError(f"{arg_name} escapes allowed workspace roots: {text!r}")
    if not allow_directory and (
        any(resolved == root for root in roots) or (resolved.exists() and resolved.is_dir())
    ):
        raise ValueError(f"{arg_name} must be a file path, not a directory: {text!r}")
    return resolved


def _resolve_spans(args: dict[str, Any]) -> list[Span]:
    jsonl = args.get("jsonl")
    file_path = args.get("file_path")
    sample = args.get("sample")
    samples = args.get("samples")

    if isinstance(jsonl, str) and jsonl.strip():
        return load_spans_from_jsonl(jsonl)
    if isinstance(file_path, str) and file_path.strip():
        safe_path = validate_sandboxed_path(file_path, arg_name="file_path")
        if not safe_path.is_file():
            raise FileNotFoundError(f"Trace file not found: {safe_path}")
        return load_spans_from_file(safe_path)
    if isinstance(samples, list) and samples:
        combined: list[Span] = []
        for name in samples:
            combined.extend(get_sample_spans(str(name)))
        return combined
    if isinstance(sample, str) and sample.strip():
        return get_sample_spans(sample)
    raise ValueError(
        "Provide one of 'jsonl', 'file_path', 'sample', or 'samples' "
        f"(available samples: {get_sample_names()})"
    )


TOOLS: list[dict[str, Any]] = [
    {
        "name": "analyze_trace",
        "description": (
            "Run critical-path DAG latency analysis, per-step and per-kind token/cost "
            "attribution, and failure taxonomy classification on an OTel-style JSONL trace."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "jsonl": {"type": "string", "description": "Raw JSONL span lines."},
                "file_path": {"type": "string", "description": "Path to a JSONL trace file."},
                "sample": {
                    "type": "string",
                    "enum": get_sample_names(),
                    "description": "Bundled sample fixture name.",
                },
                "trace_id": {"type": "string", "description": "Optional trace_id filter."},
            },
        },
    },
    {
        "name": "detect_anomalies",
        "description": (
            "Detect infinite tool loops, retry storms, context token spikes, and orphan "
            "spans in an agent execution trace."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "jsonl": {"type": "string", "description": "Raw JSONL span lines."},
                "file_path": {"type": "string", "description": "Path to a JSONL trace file."},
                "sample": {
                    "type": "string",
                    "enum": get_sample_names(),
                    "description": "Bundled sample fixture name.",
                },
                "loop_repeat_threshold": {"type": "integer", "minimum": 2, "default": 4},
                "retry_storm_threshold": {"type": "integer", "minimum": 2, "default": 3},
                "token_spike_multiplier": {"type": "number", "minimum": 1.1, "default": 3.0},
                "min_spike_tokens": {"type": "integer", "minimum": 100, "default": 4000},
            },
        },
    },
    {
        "name": "summarize_session_costs",
        "description": (
            "Summarize token usage and USD cost across one or more traces, broken down "
            "by trace, span kind, model, and agent."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "jsonl": {"type": "string", "description": "Raw JSONL span lines."},
                "file_path": {"type": "string", "description": "Path to a JSONL trace file."},
                "sample": {
                    "type": "string",
                    "enum": get_sample_names(),
                    "description": "Single bundled sample fixture name.",
                },
                "samples": {
                    "type": "array",
                    "items": {"type": "string", "enum": get_sample_names()},
                    "description": "Multiple bundled sample fixture names to aggregate.",
                },
            },
        },
    },
    {
        "name": "render_waterfall_html",
        "description": (
            "Generate a standalone interactive HTML waterfall timeline for a trace, "
            "optionally writing it to output_path."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "jsonl": {"type": "string", "description": "Raw JSONL span lines."},
                "file_path": {"type": "string", "description": "Path to a JSONL trace file."},
                "sample": {
                    "type": "string",
                    "enum": get_sample_names(),
                    "description": "Bundled sample fixture name.",
                },
                "output_path": {
                    "type": "string",
                    "description": "Optional file path to write the rendered HTML.",
                },
                "title": {"type": "string", "description": "Optional report title."},
            },
        },
    },
]


def _parse_int_arg(arguments: dict[str, Any], key: str, default: int) -> int:
    if key not in arguments:
        return default
    val = arguments[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{key} must be an integer, got {val!r}")
    return val


def _parse_float_arg(arguments: dict[str, Any], key: str, default: float) -> float:
    if key not in arguments:
        return default
    val = arguments[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{key} must be a number, got {val!r}")
    return float(val)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {token!r} is not allowed")


def _call_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if name == "analyze_trace":
        spans = _resolve_spans(arguments)
        trace_id = arguments.get("trace_id")
        if trace_id is not None and not isinstance(trace_id, str):
            raise ValueError(f"trace_id must be a string, got {trace_id!r}")
        result = analyze_trace(spans, trace_id=trace_id).to_dict()
        return {
            "content": [{"type": "text", "text": json.dumps(result, indent=2)}],
            "structuredContent": result,
        }

    if name == "detect_anomalies":
        spans = _resolve_spans(arguments)
        thresholds = AnomalyThresholds(
            loop_repeat_threshold=_parse_int_arg(arguments, "loop_repeat_threshold", 4),
            retry_storm_threshold=_parse_int_arg(arguments, "retry_storm_threshold", 3),
            token_spike_multiplier=_parse_float_arg(arguments, "token_spike_multiplier", 3.0),
            min_spike_tokens=_parse_int_arg(arguments, "min_spike_tokens", 4000),
        )
        found = detect_anomalies(spans, thresholds=thresholds)
        summary = summarize_anomalies(found)
        return {
            "content": [{"type": "text", "text": json.dumps(summary, indent=2)}],
            "structuredContent": summary,
        }

    if name == "summarize_session_costs":
        spans = _resolve_spans(arguments)
        summary = summarize_session_costs(spans)
        return {
            "content": [{"type": "text", "text": json.dumps(summary, indent=2)}],
            "structuredContent": summary,
        }

    if name == "render_waterfall_html":
        spans = _resolve_spans(arguments)
        if not spans:
            raise ValueError("Cannot render waterfall for an empty span list")
        title = arguments.get("title")
        if title is not None and not isinstance(title, str):
            raise ValueError(f"title must be a string, got {title!r}")
        output_path = arguments.get("output_path")
        if output_path is not None and not isinstance(output_path, str):
            raise ValueError(f"output_path must be a string, got {output_path!r}")
        target_trace_id = spans[0].trace_id
        rendered_count = sum(1 for s in spans if s.trace_id == target_trace_id)
        if isinstance(output_path, str) and output_path.strip():
            safe_dest = validate_sandboxed_path(output_path, arg_name="output_path")
            dest = write_waterfall_html(spans, safe_dest, title=title)
            payload = {"output_path": str(dest.resolve()), "span_count": rendered_count}
            return {
                "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                "structuredContent": payload,
            }
        html_doc = render_waterfall_html(spans, title=title)
        payload = {"span_count": rendered_count, "html_length": len(html_doc), "html": html_doc}
        return {
            "content": [{"type": "text", "text": html_doc}],
            "structuredContent": payload,
        }

    raise KeyError(f"Unknown tool: {name}")


def handle_request(req: dict[str, Any]) -> dict[str, Any] | None:
    """Handle a single JSON-RPC 2.0 request; return None for notifications."""
    has_id = "id" in req
    req_id = req.get("id")
    method = req.get("method")
    raw_params = req.get("params")

    # Ignore JSON-RPC notifications (no 'id' field).
    if not has_id:
        return None

    if raw_params is not None and not isinstance(raw_params, dict):
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32602, "message": "Invalid params: expected object"},
        }
    params = raw_params if isinstance(raw_params, dict) else {}

    if method == "initialize":
        requested = params.get("protocolVersion")
        negotiated = (
            requested
            if requested in SUPPORTED_PROTOCOL_VERSIONS
            else SUPPORTED_PROTOCOL_VERSIONS[0]
        )
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": negotiated,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

    if method == "tools/call":
        tool_name = params.get("name", "")
        raw_args = params.get("arguments")
        if raw_args is not None and not isinstance(raw_args, dict):
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: arguments must be an object"},
            }
        arguments = raw_args if isinstance(raw_args, dict) else {}
        try:
            result = _call_tool(str(tool_name), arguments)
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except KeyError as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": str(exc)},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method!r}"},
    }


def main() -> int:
    """Run newline-delimited JSON-RPC 2.0 loop over stdin/stdout."""
    _log("Starting agent-tracer stdio MCP server")
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line, parse_constant=_reject_json_constant)
        except (json.JSONDecodeError, ValueError) as exc:
            err = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            sys.stdout.write(json.dumps(err) + "\n")
            sys.stdout.flush()
            continue

        if not isinstance(req, dict):
            err = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request"},
            }
            sys.stdout.write(json.dumps(err) + "\n")
            sys.stdout.flush()
            continue

        resp = handle_request(req)
        if resp is not None:
            try:
                encoded = json.dumps(resp, allow_nan=False)
            except ValueError as exc:
                err = {
                    "jsonrpc": "2.0",
                    "id": req.get("id"),
                    "error": {"code": -32603, "message": f"Internal error: {exc}"},
                }
                encoded = json.dumps(err)
            sys.stdout.write(encoded + "\n")
            sys.stdout.flush()

    _log("EOF on stdin; shutting down")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
