"""OpenTelemetry-compatible JSONL span schema and ingestion."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

VALID_KINDS: frozenset[str] = frozenset({"llm", "tool", "subagent", "retrieval"})
VALID_STATUSES: frozenset[str] = frozenset({"ok", "error", "unset"})


def parse_timestamp_ms(value: int | float | str) -> float:
    """Parse an ISO-8601 string or numeric epoch timestamp into milliseconds."""
    if isinstance(value, bool):
        raise ValueError(f"Invalid timestamp boolean: {value!r}")
    if isinstance(value, (int, float)):
        try:
            num = float(value)
        except OverflowError as exc:
            raise ValueError(f"Timestamp out of float range: {value!r}") from exc
        if not math.isfinite(num):
            raise ValueError(f"Non-finite timestamp: {value!r}")
        mag = abs(num)
        if mag >= 1e17:
            return num / 1_000_000.0  # nanoseconds -> ms
        if mag >= 1e14:
            return num / 1_000.0  # microseconds -> ms
        if mag >= 1e11:
            return num  # milliseconds
        return num * 1_000.0  # seconds -> ms
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("Empty timestamp string")
        try:
            return parse_timestamp_ms(float(text))
        except ValueError:
            pass
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp() * 1_000.0
    raise ValueError(f"Unsupported timestamp type: {type(value).__name__}")


def _normalize_kind(raw_kind: Any, attributes: dict[str, Any]) -> str:
    candidate = raw_kind or attributes.get("agent.span.kind") or attributes.get("span.kind")
    if not isinstance(candidate, str):
        raise ValueError(f"Missing or invalid span kind: {candidate!r}")
    normalized = candidate.strip().lower()
    aliases = {
        "chat": "llm",
        "completion": "llm",
        "model": "llm",
        "function": "tool",
        "agent": "subagent",
        "retriever": "retrieval",
        "rag": "retrieval",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in VALID_KINDS:
        raise ValueError(
            f"Unsupported span kind {candidate!r}; expected one of {sorted(VALID_KINDS)}"
        )
    return normalized


def _normalize_status(raw_status: Any) -> tuple[str, str | None]:
    if raw_status is None:
        return "ok", None
    if isinstance(raw_status, dict):
        code = str(raw_status.get("code", "ok")).strip().lower()
        raw_msg = raw_status.get("message")
        msg = str(raw_msg) if raw_msg is not None and str(raw_msg).strip() != "" else None
        if code in {"status_code_ok", "ok"}:
            return "ok", msg
        if code in {"status_code_error", "error"}:
            return "error", msg
        if code in {"status_code_unset", "unset"}:
            return "unset", msg
        raise ValueError(f"Unsupported status code: {code!r}")
    if isinstance(raw_status, str):
        code = raw_status.strip().lower()
        if code in VALID_STATUSES:
            return code, None
        raise ValueError(
            f"Unsupported status {raw_status!r}; expected one of {sorted(VALID_STATUSES)}"
        )
    raise ValueError(f"Unsupported status type: {type(raw_status).__name__}")


def _extract_int(record: dict[str, Any], attributes: dict[str, Any], *keys: str) -> int:
    for key in keys:
        val = record.get(key)
        if val is None:
            val = attributes.get(key)
        if val is not None:
            if isinstance(val, bool):
                raise ValueError(f"Field {key!r} must be an integer, got bool")
            if isinstance(val, float):
                if not math.isfinite(val) or not val.is_integer():
                    raise ValueError(f"Field {key!r} must be an integer, got {val!r}")
                return int(val)
            try:
                return int(val)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Field {key!r} must be an integer, got {val!r}") from exc
    return 0


def _extract_float(record: dict[str, Any], attributes: dict[str, Any], *keys: str) -> float:
    for key in keys:
        val = record.get(key)
        if val is None:
            val = attributes.get(key)
        if val is not None:
            if isinstance(val, bool):
                raise ValueError(f"Field {key!r} must be a number, got bool")
            try:
                return float(val)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Field {key!r} must be a number, got {val!r}") from exc
    return 0.0


def _extract_str(
    record: dict[str, Any], attributes: dict[str, Any], *keys: str
) -> str | None:
    for key in keys:
        val = record.get(key)
        if val is None:
            val = attributes.get(key)
        if val is not None and str(val).strip() != "":
            return str(val)
    return None


@dataclass(slots=True)
class Span:
    """Normalized OpenTelemetry-compatible agent execution span."""

    trace_id: str
    span_id: str
    parent_span_id: str | None
    name: str
    kind: str
    start_time_ms: float
    end_time_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    status: str = "ok"
    error_type: str | None = None
    error_message: str | None = None
    agent_id: str | None = None
    model: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.trace_id, str) or not self.trace_id.strip():
            raise ValueError("trace_id must be non-empty")
        if not isinstance(self.span_id, str) or not self.span_id.strip():
            raise ValueError("span_id must be non-empty")
        if self.parent_span_id is not None and (
            not isinstance(self.parent_span_id, str) or not self.parent_span_id.strip()
        ):
            raise ValueError("parent_span_id must be None or a non-empty string")
        if self.kind not in VALID_KINDS:
            raise ValueError(f"Invalid span kind: {self.kind!r}")
        if self.status not in VALID_STATUSES:
            raise ValueError(f"Invalid span status: {self.status!r}")
        if (
            isinstance(self.start_time_ms, bool)
            or not isinstance(self.start_time_ms, (int, float))
            or not math.isfinite(self.start_time_ms)
        ):
            raise ValueError(f"Span {self.span_id} start_time_ms must be finite")
        if (
            isinstance(self.end_time_ms, bool)
            or not isinstance(self.end_time_ms, (int, float))
            or not math.isfinite(self.end_time_ms)
        ):
            raise ValueError(f"Span {self.span_id} end_time_ms must be finite")
        if self.end_time_ms < self.start_time_ms:
            raise ValueError(
                f"Span {self.span_id} end_time_ms ({self.end_time_ms}) < start_time_ms ({self.start_time_ms})"
            )
        if not math.isfinite(self.end_time_ms - self.start_time_ms):
            raise ValueError(f"Span {self.span_id} duration_ms overflows float range")
        if (
            isinstance(self.prompt_tokens, bool)
            or not isinstance(self.prompt_tokens, int)
            or self.prompt_tokens < 0
        ):
            raise ValueError(f"Span {self.span_id} prompt_tokens must be a non-negative int")
        if (
            isinstance(self.completion_tokens, bool)
            or not isinstance(self.completion_tokens, int)
            or self.completion_tokens < 0
        ):
            raise ValueError(f"Span {self.span_id} completion_tokens must be a non-negative int")
        if (
            isinstance(self.cost_usd, bool)
            or not isinstance(self.cost_usd, (int, float))
            or not math.isfinite(self.cost_usd)
            or self.cost_usd < 0.0
        ):
            raise ValueError(f"Span {self.span_id} cost_usd must be a finite non-negative number")

    @property
    def duration_ms(self) -> float:
        return max(0.0, self.end_time_ms - self.start_time_ms)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "name": self.name,
            "kind": self.kind,
            "start_time_ms": self.start_time_ms,
            "end_time_ms": self.end_time_ms,
            "duration_ms": round(self.duration_ms, 3),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "status": self.status,
        }
        if self.error_type is not None:
            data["error_type"] = self.error_type
        if self.error_message is not None:
            data["error_message"] = self.error_message
        if self.agent_id is not None:
            data["agent_id"] = self.agent_id
        if self.model is not None:
            data["model"] = self.model
        if self.attributes:
            data["attributes"] = dict(self.attributes)
        return data


@dataclass(slots=True)
class Trace:
    """Collection of spans sharing a trace_id."""

    trace_id: str
    spans: list[Span] = field(default_factory=list)


def _first_present(record: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        val = record.get(key)
        if val is not None:
            return val
    return None


def _clean_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if text.strip() != "" else None


def parse_span(record: dict[str, Any]) -> Span:
    """Parse a flat or OTel-structured span dictionary into a normalized Span."""
    if not isinstance(record, dict):
        raise ValueError(f"Span record must be a dict, got {type(record).__name__}")

    raw_attrs = record.get("attributes")
    if raw_attrs is not None and not isinstance(raw_attrs, dict):
        raise ValueError(f"Span attributes must be a dict, got {type(raw_attrs).__name__}")
    attributes: dict[str, Any] = dict(raw_attrs) if raw_attrs is not None else {}

    trace_id = _extract_str(record, attributes, "trace_id", "traceId")
    span_id = _extract_str(record, attributes, "span_id", "spanId")
    parent_span_id = _extract_str(record, attributes, "parent_span_id", "parentSpanId")
    name = _extract_str(record, attributes, "name", "operation_name") or span_id

    if not trace_id:
        raise ValueError("Span missing trace_id")
    if not span_id:
        raise ValueError("Span missing span_id")
    assert name is not None

    kind = _normalize_kind(record.get("kind"), attributes)

    raw_start_ms = record.get("start_time_ms")
    if isinstance(raw_start_ms, (int, float)) and not isinstance(raw_start_ms, bool):
        try:
            start_time_ms = float(raw_start_ms)
        except OverflowError as exc:
            raise ValueError(f"Span {span_id} start_time_ms out of float range") from exc
    else:
        raw_start = _first_present(
            record, "start_time_ms", "start_time", "startTimeUnixNano", "start_timestamp"
        )
        if raw_start is None:
            raise ValueError(f"Span {span_id} missing start timestamp")
        start_time_ms = parse_timestamp_ms(raw_start)

    raw_end_ms = record.get("end_time_ms")
    if isinstance(raw_end_ms, (int, float)) and not isinstance(raw_end_ms, bool):
        try:
            end_time_ms = float(raw_end_ms)
        except OverflowError as exc:
            raise ValueError(f"Span {span_id} end_time_ms out of float range") from exc
    else:
        raw_end = _first_present(
            record, "end_time_ms", "end_time", "endTimeUnixNano", "end_timestamp"
        )
        if raw_end is None:
            raise ValueError(f"Span {span_id} missing end timestamp")
        end_time_ms = parse_timestamp_ms(raw_end)

    prompt_tokens = _extract_int(
        record, attributes, "prompt_tokens", "gen_ai.usage.input_tokens", "input_tokens"
    )
    completion_tokens = _extract_int(
        record,
        attributes,
        "completion_tokens",
        "gen_ai.usage.output_tokens",
        "output_tokens",
    )
    cost_usd = _extract_float(record, attributes, "cost_usd", "gen_ai.usage.cost_usd")

    status, status_msg = _normalize_status(record.get("status"))
    error_obj = record.get("error") if isinstance(record.get("error"), dict) else {}
    error_type = _extract_str(
        record, attributes, "error_type", "exception.type"
    ) or _clean_optional_str(error_obj.get("type"))
    error_message = (
        _extract_str(record, attributes, "error_message", "exception.message")
        or _clean_optional_str(error_obj.get("message"))
        or status_msg
    )
    if (error_type or error_message) and status == "ok":
        status = "error"

    agent_id = _extract_str(record, attributes, "agent_id", "agent.id")
    model = _extract_str(record, attributes, "model", "gen_ai.request.model")

    return Span(
        trace_id=trace_id,
        span_id=span_id,
        parent_span_id=parent_span_id,
        name=name,
        kind=kind,
        start_time_ms=start_time_ms,
        end_time_ms=end_time_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cost_usd=cost_usd,
        status=status,
        error_type=error_type,
        error_message=error_message,
        agent_id=agent_id,
        model=model,
        attributes=attributes,
    )


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {token!r} is not allowed")


def load_spans_from_jsonl(text: str) -> list[Span]:
    """Parse newline-delimited JSON (JSONL) text into a list of Spans."""
    spans: list[Span] = []
    # Split strictly on '\n' so valid raw U+2028/U+2029 inside JSON strings stay intact.
    for line_no, raw_line in enumerate(text.split("\n"), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line, parse_constant=_reject_json_constant)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON on line {line_no}: {exc}") from exc
        except ValueError as exc:
            raise ValueError(f"Malformed JSON on line {line_no}: {exc}") from exc
        try:
            spans.append(parse_span(obj))
        except ValueError as exc:
            raise ValueError(f"Invalid span on line {line_no}: {exc}") from exc
    return spans


def load_spans_from_file(path: str | Path) -> list[Span]:
    """Load and parse spans from a JSONL file."""
    content = Path(path).read_text(encoding="utf-8")
    return load_spans_from_jsonl(content)


def spans_to_jsonl(spans: Sequence[Span]) -> str:
    """Serialize a sequence of Spans to JSONL text preserving exact numeric precision."""
    lines: list[str] = []
    for span in spans:
        data = span.to_dict()
        data["cost_usd"] = float(span.cost_usd)
        lines.append(json.dumps(data, sort_keys=False, allow_nan=False))
    return "\n".join(lines) + ("\n" if lines else "")
