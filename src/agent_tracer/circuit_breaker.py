"""Token, cost, retry-storm, and loop runaway circuit-breaker analyzer."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from enum import StrEnum
from statistics import median
from typing import Any, Sequence

from agent_tracer.analyzer import classify_failure
from agent_tracer.schema import Span

_TOOL_ARGS_KEYS: tuple[str, ...] = (
    "tool.arguments",
    "tool.args",
    "arguments",
    "args",
    "tool.input",
    "input",
    "params",
)

_VOLATILE_ATTR_KEYS: frozenset[str] = frozenset(
    {
        "attempt",
        "retry",
        "retry_count",
        "timestamp",
        "span_id",
        "agent_tracer.seq",
        "agent_tracer.span_hash",
        "agent_tracer.prev_hash",
    }
)


class BreakerState(StrEnum):
    """Deterministic circuit-breaker lifecycle states."""

    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


def _require_int(value: Any, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _require_float(
    value: Any, name: str, *, minimum: float, exclusive_min: bool = False
) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    num = float(value)
    if exclusive_min and num <= minimum:
        raise ValueError(f"{name} must be > {minimum}, got {value!r}")
    if not exclusive_min and num < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    return num


@dataclass(slots=True)
class CircuitBreakerPolicy:
    """Configurable thresholds and cooldown policy for runaway circuit breaking."""

    loop_repeat_threshold: int = 4
    oscillation_cycle_threshold: int = 2
    max_trace_tokens: int = 100_000
    max_trace_cost_usd: float = 1.0
    max_step_tokens: int = 25_000
    max_step_cost_usd: float = 0.25
    max_token_burn_rate_per_sec: float = 10_000.0
    min_burn_rate_tokens: int = 5_000
    token_spike_multiplier: float = 3.0
    min_spike_tokens: int = 4_000
    retry_storm_threshold: int = 3
    rate_limit_storm_threshold: int = 3
    retry_window_ms: float = 60_000.0
    max_recursion_depth: int = 8
    max_fanout: int = 16
    cooldown_ms: float = 30_000.0
    recovery_success_threshold: int = 1
    projection_horizon_steps: int = 2

    def __post_init__(self) -> None:
        self.loop_repeat_threshold = _require_int(
            self.loop_repeat_threshold, "loop_repeat_threshold", minimum=2
        )
        self.oscillation_cycle_threshold = _require_int(
            self.oscillation_cycle_threshold, "oscillation_cycle_threshold", minimum=2
        )
        self.max_trace_tokens = _require_int(
            self.max_trace_tokens, "max_trace_tokens", minimum=1
        )
        self.max_trace_cost_usd = _require_float(
            self.max_trace_cost_usd, "max_trace_cost_usd", minimum=0.0, exclusive_min=True
        )
        self.max_step_tokens = _require_int(
            self.max_step_tokens, "max_step_tokens", minimum=1
        )
        self.max_step_cost_usd = _require_float(
            self.max_step_cost_usd, "max_step_cost_usd", minimum=0.0, exclusive_min=True
        )
        self.max_token_burn_rate_per_sec = _require_float(
            self.max_token_burn_rate_per_sec,
            "max_token_burn_rate_per_sec",
            minimum=0.0,
            exclusive_min=True,
        )
        self.min_burn_rate_tokens = _require_int(
            self.min_burn_rate_tokens, "min_burn_rate_tokens", minimum=1
        )
        self.token_spike_multiplier = _require_float(
            self.token_spike_multiplier,
            "token_spike_multiplier",
            minimum=1.0,
            exclusive_min=True,
        )
        self.min_spike_tokens = _require_int(
            self.min_spike_tokens, "min_spike_tokens", minimum=1
        )
        self.retry_storm_threshold = _require_int(
            self.retry_storm_threshold, "retry_storm_threshold", minimum=2
        )
        self.rate_limit_storm_threshold = _require_int(
            self.rate_limit_storm_threshold, "rate_limit_storm_threshold", minimum=2
        )
        self.retry_window_ms = _require_float(
            self.retry_window_ms, "retry_window_ms", minimum=0.0
        )
        self.max_recursion_depth = _require_int(
            self.max_recursion_depth, "max_recursion_depth", minimum=1
        )
        self.max_fanout = _require_int(self.max_fanout, "max_fanout", minimum=1)
        self.cooldown_ms = _require_float(self.cooldown_ms, "cooldown_ms", minimum=0.0)
        self.recovery_success_threshold = _require_int(
            self.recovery_success_threshold, "recovery_success_threshold", minimum=1
        )
        self.projection_horizon_steps = _require_int(
            self.projection_horizon_steps, "projection_horizon_steps", minimum=0
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "loop_repeat_threshold": self.loop_repeat_threshold,
            "oscillation_cycle_threshold": self.oscillation_cycle_threshold,
            "max_trace_tokens": self.max_trace_tokens,
            "max_trace_cost_usd": self.max_trace_cost_usd,
            "max_step_tokens": self.max_step_tokens,
            "max_step_cost_usd": self.max_step_cost_usd,
            "max_token_burn_rate_per_sec": self.max_token_burn_rate_per_sec,
            "min_burn_rate_tokens": self.min_burn_rate_tokens,
            "token_spike_multiplier": self.token_spike_multiplier,
            "min_spike_tokens": self.min_spike_tokens,
            "retry_storm_threshold": self.retry_storm_threshold,
            "rate_limit_storm_threshold": self.rate_limit_storm_threshold,
            "retry_window_ms": self.retry_window_ms,
            "max_recursion_depth": self.max_recursion_depth,
            "max_fanout": self.max_fanout,
            "cooldown_ms": self.cooldown_ms,
            "recovery_success_threshold": self.recovery_success_threshold,
            "projection_horizon_steps": self.projection_horizon_steps,
        }


@dataclass(slots=True)
class StateTransition:
    """Recorded transition in the circuit-breaker state machine."""

    from_state: BreakerState
    to_state: BreakerState
    timestamp_ms: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "from_state": str(self.from_state),
            "to_state": str(self.to_state),
            "timestamp_ms": round(self.timestamp_ms, 3),
            "reason": self.reason,
        }


@dataclass(slots=True)
class RunawayFinding:
    """Structured runaway or cost-anomaly finding detected in a trace."""

    rule: str
    category: str
    severity: str
    message: str
    span_ids: list[str] = field(default_factory=list)
    trip_index: int | None = None
    wasted_tokens: int = 0
    wasted_cost_usd: float = 0.0
    evidence: dict[str, Any] = field(default_factory=dict)
    recommended_action: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "category": self.category,
            "severity": self.severity,
            "message": self.message,
            "span_ids": list(self.span_ids),
            "trip_index": self.trip_index,
            "wasted_tokens": self.wasted_tokens,
            "wasted_cost_usd": round(self.wasted_cost_usd, 6),
            "evidence": dict(self.evidence),
            "recommended_action": self.recommended_action,
        }


@dataclass(slots=True)
class CircuitBreakerReport:
    """Full runaway diagnostic and circuit-breaker evaluation result."""

    trace_id: str
    state: BreakerState
    tripped: bool
    trip_reason: str | None
    recommended_action: str
    recommended_actions: list[str]
    estimated_saved_tokens: int
    estimated_saved_cost_usd: float
    post_trip_tokens: int
    post_trip_cost_usd: float
    wasted_tokens: int
    wasted_cost_usd: float
    savings_basis: str
    cooldown_until_ms: float | None = None
    findings: list[RunawayFinding] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    transitions: list[StateTransition] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "state": str(self.state),
            "tripped": self.tripped,
            "trip_reason": self.trip_reason,
            "recommended_action": self.recommended_action,
            "recommended_actions": list(self.recommended_actions),
            "estimated_saved_tokens": self.estimated_saved_tokens,
            "estimated_saved_cost_usd": round(self.estimated_saved_cost_usd, 6),
            "post_trip_tokens": self.post_trip_tokens,
            "post_trip_cost_usd": round(self.post_trip_cost_usd, 6),
            "wasted_tokens": self.wasted_tokens,
            "wasted_cost_usd": round(self.wasted_cost_usd, 6),
            "savings_basis": self.savings_basis,
            "cooldown_until_ms": (
                round(self.cooldown_until_ms, 3)
                if self.cooldown_until_ms is not None
                else None
            ),
            "findings": [f.to_dict() for f in self.findings],
            "metrics": dict(self.metrics),
            "transitions": [t.to_dict() for t in self.transitions],
        }


def _canonicalize_value(value: Any) -> Any:
    """Convert arbitrary nested values into a JSON-safe canonical structure."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return str(value)
    if isinstance(value, dict):
        return [
            [str(k), _canonicalize_value(v)]
            for k, v in sorted(value.items(), key=lambda item: str(item[0]))
        ]
    if isinstance(value, (list, tuple)):
        return [_canonicalize_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        items = [_canonicalize_value(item) for item in value]
        return sorted(items, key=lambda item: json.dumps(item, sort_keys=True))
    return repr(value)


def _extract_args_payload(span: Span) -> Any:
    for key in _TOOL_ARGS_KEYS:
        if key in span.attributes and span.attributes[key] is not None:
            return span.attributes[key]
    return {
        k: v
        for k, v in span.attributes.items()
        if k not in _VOLATILE_ATTR_KEYS
    }


def _span_signature(span: Span) -> tuple[str, str, str]:
    """Return deterministic (kind, name, canonical_args_hash) signature for loop detection."""
    payload = _extract_args_payload(span)
    if payload == {} or payload is None:
        args_sig = ""
    else:
        canonical = json.dumps(
            _canonicalize_value(payload),
            sort_keys=True,
            separators=(",", ":"),
        )
        args_sig = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return (span.kind, span.name, args_sig)


def _validate_and_filter_spans(
    spans: Sequence[Span], trace_id: str | None
) -> tuple[str, list[Span]]:
    if isinstance(spans, (str, bytes)) or not isinstance(spans, Sequence):
        raise ValueError(f"spans must be a sequence of Span objects, got {type(spans).__name__}")
    if len(spans) == 0:
        raise ValueError("Cannot analyze an empty span list")
    for idx, item in enumerate(spans):
        if not isinstance(item, Span):
            raise ValueError(
                f"spans[{idx}] must be a Span instance, got {type(item).__name__}"
            )

    if trace_id is not None:
        if not isinstance(trace_id, str) or not trace_id.strip():
            raise ValueError("trace_id must be a non-empty string when provided")
        filtered = [s for s in spans if s.trace_id == trace_id]
        if not filtered:
            raise ValueError(f"No spans found for trace_id={trace_id!r}")
        resolved_trace_id = trace_id
    else:
        resolved_trace_id = spans[0].trace_id
        filtered = [s for s in spans if s.trace_id == resolved_trace_id]

    ordered = sorted(filtered, key=lambda s: (s.start_time_ms, s.end_time_ms, s.span_id))
    return resolved_trace_id, ordered


def _detect_loops_and_oscillations(
    ordered: Sequence[Span], policy: CircuitBreakerPolicy
) -> list[RunawayFinding]:
    findings: list[RunawayFinding] = []
    index_by_obj = {id(s): idx for idx, s in enumerate(ordered)}

    tool_stream = [s for s in ordered if s.kind in {"tool", "retrieval"}]
    by_sig: dict[tuple[str, str, str], list[Span]] = defaultdict(list)
    for s in tool_stream:
        by_sig[_span_signature(s)].append(s)

    for (kind, name, args_sig), group in by_sig.items():
        if len(group) >= policy.loop_repeat_threshold:
            trip_span = group[policy.loop_repeat_threshold - 1]
            redundant = group[policy.loop_repeat_threshold - 1 :]
            findings.append(
                RunawayFinding(
                    rule="tool_loop",
                    category="loop",
                    severity=(
                        "critical"
                        if len(group) >= policy.loop_repeat_threshold + 2
                        else "high"
                    ),
                    message=(
                        f"{kind} '{name}' repeated {len(group)} times with identical "
                        "arguments signature"
                    ),
                    span_ids=[s.span_id for s in group],
                    trip_index=index_by_obj[id(trip_span)],
                    wasted_tokens=sum(s.total_tokens for s in redundant),
                    wasted_cost_usd=sum(s.cost_usd for s in redundant),
                    evidence={
                        "name": name,
                        "kind": kind,
                        "args_signature": args_sig or "<empty>",
                        "repeat_count": len(group),
                        "threshold": policy.loop_repeat_threshold,
                    },
                    recommended_action=(
                        f"HALT_TRACE: Break repetitive {kind} loop on '{name}' and "
                        "enforce tool-call deduplication / loop guardrail."
                    ),
                )
            )

    streams: tuple[tuple[str, list[Span]], ...] = (
        ("tool_stream", tool_stream),
        ("subagent_stream", [s for s in ordered if s.kind == "subagent"]),
        ("llm_stream", [s for s in ordered if s.kind == "llm"]),
    )
    min_osc_len = 2 * policy.oscillation_cycle_threshold
    for stream_name, stream in streams:
        if len(stream) < min_osc_len:
            continue
        sigs = [_span_signature(s) for s in stream]
        i = 0
        while i + min_osc_len <= len(stream):
            sig_a = sigs[i]
            sig_b = sigs[i + 1]
            if sig_a == sig_b:
                i += 1
                continue
            j = i + 2
            while j < len(stream):
                expected = sig_a if (j - i) % 2 == 0 else sig_b
                if sigs[j] != expected:
                    break
                j += 1
            run_len = j - i
            if run_len >= min_osc_len:
                cycle_spans = stream[i:j]
                trip_span = cycle_spans[min_osc_len - 1]
                redundant = cycle_spans[2:]
                cycles = run_len // 2
                findings.append(
                    RunawayFinding(
                        rule="oscillation_cycle",
                        category="loop",
                        severity=(
                            "critical"
                            if cycles >= policy.oscillation_cycle_threshold + 1
                            else "high"
                        ),
                        message=(
                            f"Oscillating A->B cycle between '{sig_a[1]}' and '{sig_b[1]}' "
                            f"for {cycles} cycles ({run_len} calls) in {stream_name}"
                        ),
                        span_ids=[s.span_id for s in cycle_spans],
                        trip_index=index_by_obj[id(trip_span)],
                        wasted_tokens=sum(s.total_tokens for s in redundant),
                        wasted_cost_usd=sum(s.cost_usd for s in redundant),
                        evidence={
                            "stream": stream_name,
                            "op_a": sig_a[1],
                            "op_b": sig_b[1],
                            "cycles": cycles,
                            "call_count": run_len,
                            "threshold_cycles": policy.oscillation_cycle_threshold,
                        },
                        recommended_action=(
                            f"HALT_TRACE: Break A->B oscillation between '{sig_a[1]}' and "
                            f"'{sig_b[1]}' and reset planner state."
                        ),
                    )
                )
                i = j
            else:
                i += 1

    return findings


def _detect_token_and_cost_runaway(
    ordered: Sequence[Span], policy: CircuitBreakerPolicy
) -> tuple[list[RunawayFinding], float]:
    findings: list[RunawayFinding] = []
    cum_tokens = 0
    cum_cost = 0.0
    token_budget_tripped = False
    cost_budget_tripped = False
    first_token_start_ms: float | None = None
    peak_burn_rate = 0.0
    burn_rate_tripped = False

    step_spike_indices: set[int] = set()

    for idx, s in enumerate(ordered):
        tokens = s.total_tokens
        cum_tokens += tokens
        cum_cost += s.cost_usd

        if tokens > 0 and first_token_start_ms is None:
            first_token_start_ms = s.start_time_ms

        if s.duration_ms > 0.0 and tokens >= policy.min_burn_rate_tokens:
            span_rate = tokens / (s.duration_ms / 1000.0)
            peak_burn_rate = max(peak_burn_rate, span_rate)
            if span_rate > policy.max_token_burn_rate_per_sec and not burn_rate_tripped:
                burn_rate_tripped = True
                findings.append(
                    RunawayFinding(
                        rule="token_burn_velocity",
                        category="token_cost",
                        severity="high",
                        message=(
                            f"Token burn velocity spike on '{s.name}': {span_rate:.1f} tokens/s "
                            f"exceeds {policy.max_token_burn_rate_per_sec:.1f} tokens/s"
                        ),
                        span_ids=[s.span_id],
                        trip_index=idx,
                        wasted_tokens=tokens,
                        wasted_cost_usd=s.cost_usd,
                        evidence={
                            "tokens_per_sec": round(span_rate, 2),
                            "threshold_tokens_per_sec": policy.max_token_burn_rate_per_sec,
                            "span_tokens": tokens,
                            "duration_ms": round(s.duration_ms, 3),
                        },
                        recommended_action=(
                            "THROTTLE_OR_HALT: Enforce token burn-rate cap and downgrade or "
                            "compact context window."
                        ),
                    )
                )

        if first_token_start_ms is not None and cum_tokens >= policy.min_burn_rate_tokens:
            elapsed_s = max((s.end_time_ms - first_token_start_ms) / 1000.0, 0.001)
            cum_rate = cum_tokens / elapsed_s
            peak_burn_rate = max(peak_burn_rate, cum_rate)
            if cum_rate > policy.max_token_burn_rate_per_sec and not burn_rate_tripped:
                burn_rate_tripped = True
                findings.append(
                    RunawayFinding(
                        rule="token_burn_velocity",
                        category="token_cost",
                        severity="high",
                        message=(
                            f"Cumulative token burn velocity {cum_rate:.1f} tokens/s "
                            f"exceeds {policy.max_token_burn_rate_per_sec:.1f} tokens/s"
                        ),
                        span_ids=[sp.span_id for sp in ordered[: idx + 1] if sp.total_tokens > 0],
                        trip_index=idx,
                        wasted_tokens=tokens,
                        wasted_cost_usd=s.cost_usd,
                        evidence={
                            "tokens_per_sec": round(cum_rate, 2),
                            "threshold_tokens_per_sec": policy.max_token_burn_rate_per_sec,
                            "cumulative_tokens": cum_tokens,
                            "elapsed_ms": round(elapsed_s * 1000.0, 3),
                        },
                        recommended_action=(
                            "THROTTLE_OR_HALT: Enforce token burn-rate cap and compact "
                            "prompt history."
                        ),
                    )
                )

        if tokens > policy.max_step_tokens:
            step_spike_indices.add(idx)
            findings.append(
                RunawayFinding(
                    rule="step_token_spike",
                    category="token_cost",
                    severity="critical",
                    message=(
                        f"Step '{s.name}' consumed {tokens} tokens, exceeding "
                        f"per-step limit {policy.max_step_tokens}"
                    ),
                    span_ids=[s.span_id],
                    trip_index=idx,
                    wasted_tokens=max(0, tokens - policy.max_step_tokens),
                    wasted_cost_usd=s.cost_usd,
                    evidence={
                        "step_tokens": tokens,
                        "max_step_tokens": policy.max_step_tokens,
                    },
                    recommended_action=(
                        f"HALT_TRACE: Truncate or summarize oversized context on '{s.name}'."
                    ),
                )
            )

        if s.cost_usd > policy.max_step_cost_usd:
            findings.append(
                RunawayFinding(
                    rule="step_cost_spike",
                    category="token_cost",
                    severity="critical",
                    message=(
                        f"Step '{s.name}' cost ${s.cost_usd:.4f}, exceeding "
                        f"per-step limit ${policy.max_step_cost_usd:.4f}"
                    ),
                    span_ids=[s.span_id],
                    trip_index=idx,
                    wasted_tokens=tokens,
                    wasted_cost_usd=max(0.0, s.cost_usd - policy.max_step_cost_usd),
                    evidence={
                        "step_cost_usd": round(s.cost_usd, 6),
                        "max_step_cost_usd": policy.max_step_cost_usd,
                    },
                    recommended_action=(
                        f"HALT_TRACE: Enforce per-step USD budget cap before invoking '{s.name}'."
                    ),
                )
            )

        if not token_budget_tripped and cum_tokens > policy.max_trace_tokens:
            token_budget_tripped = True
            over_spans = ordered[idx:]
            findings.append(
                RunawayFinding(
                    rule="token_budget_exceeded",
                    category="token_cost",
                    severity="critical",
                    message=(
                        f"Cumulative trace tokens ({cum_tokens}) exceeded "
                        f"max_trace_tokens ({policy.max_trace_tokens})"
                    ),
                    span_ids=[sp.span_id for sp in over_spans],
                    trip_index=idx,
                    wasted_tokens=sum(sp.total_tokens for sp in over_spans),
                    wasted_cost_usd=sum(sp.cost_usd for sp in over_spans),
                    evidence={
                        "cumulative_tokens_at_trip": cum_tokens,
                        "max_trace_tokens": policy.max_trace_tokens,
                    },
                    recommended_action=(
                        "HALT_TRACE: Abort trace on token budget exhaustion and return partial checkpoint."
                    ),
                )
            )

        if not cost_budget_tripped and cum_cost > policy.max_trace_cost_usd:
            cost_budget_tripped = True
            over_spans = ordered[idx:]
            findings.append(
                RunawayFinding(
                    rule="cost_budget_exceeded",
                    category="token_cost",
                    severity="critical",
                    message=(
                        f"Cumulative trace cost (${cum_cost:.4f}) exceeded "
                        f"max_trace_cost_usd (${policy.max_trace_cost_usd:.4f})"
                    ),
                    span_ids=[sp.span_id for sp in over_spans],
                    trip_index=idx,
                    wasted_tokens=sum(sp.total_tokens for sp in over_spans),
                    wasted_cost_usd=sum(sp.cost_usd for sp in over_spans),
                    evidence={
                        "cumulative_cost_at_trip_usd": round(cum_cost, 6),
                        "max_trace_cost_usd": policy.max_trace_cost_usd,
                    },
                    recommended_action=(
                        "HALT_TRACE: Abort trace on USD cost budget exhaustion."
                    ),
                )
            )

    llm_indexed = [
        (idx, s)
        for idx, s in enumerate(ordered)
        if s.kind == "llm" and s.total_tokens > 0
    ]
    if len(llm_indexed) >= 2:
        for pos, (idx, s) in enumerate(llm_indexed):
            if idx in step_spike_indices:
                continue
            peers = [other.total_tokens for j, (_, other) in enumerate(llm_indexed) if j != pos]
            med = float(median(peers))
            cutoff = max(med * policy.token_spike_multiplier, float(policy.min_spike_tokens))
            if s.total_tokens >= cutoff and s.total_tokens >= policy.min_spike_tokens:
                ratio = (s.total_tokens / med) if med > 0 else 0.0
                findings.append(
                    RunawayFinding(
                        rule="step_token_spike",
                        category="token_cost",
                        severity="high" if ratio >= 5.0 else "medium",
                        message=(
                            f"Relative token spike on '{s.name}': {s.total_tokens} tokens "
                            f"({ratio:.1f}x peer median {med:.0f})"
                        ),
                        span_ids=[s.span_id],
                        trip_index=idx,
                        wasted_tokens=max(0, int(s.total_tokens - med)),
                        wasted_cost_usd=s.cost_usd,
                        evidence={
                            "step_tokens": s.total_tokens,
                            "median_peer_tokens": med,
                            "spike_ratio": round(ratio, 2),
                            "threshold_multiplier": policy.token_spike_multiplier,
                        },
                        recommended_action=(
                            f"HALT_TRACE: Inspect sudden context expansion on '{s.name}' "
                            "and apply sliding-window / summary pruning."
                        ),
                    )
                )

    return findings, peak_burn_rate


def _best_sliding_window(
    spans: Sequence[Span], window_ms: float, threshold: int
) -> list[Span]:
    if len(spans) < threshold:
        return []
    left = 0
    best_window: list[Span] = []
    for right in range(len(spans)):
        while (
            left < right
            and spans[right].start_time_ms - spans[left].start_time_ms > window_ms
        ):
            left += 1
        window = list(spans[left : right + 1])
        if len(window) > len(best_window):
            best_window = window
    return best_window if len(best_window) >= threshold else []


def _detect_retry_storms(
    ordered: Sequence[Span], policy: CircuitBreakerPolicy
) -> tuple[list[RunawayFinding], int, int]:
    findings: list[RunawayFinding] = []
    index_by_obj = {id(s): idx for idx, s in enumerate(ordered)}

    error_spans = [s for s in ordered if s.status == "error"]
    rate_limit_spans = [s for s in error_spans if classify_failure(s) == "rate_limit"]

    rate_limit_window = _best_sliding_window(
        rate_limit_spans, policy.retry_window_ms, policy.rate_limit_storm_threshold
    )
    rate_limit_covered_ids: set[str] = set()
    if rate_limit_window:
        trip_span = rate_limit_window[policy.rate_limit_storm_threshold - 1]
        rate_limit_covered_ids.update(s.span_id for s in rate_limit_window)
        findings.append(
            RunawayFinding(
                rule="rate_limit_retry_storm",
                category="retry_storm",
                severity="critical",
                message=(
                    f"HTTP 429 / rate-limit retry storm: {len(rate_limit_window)} rate-limit "
                    f"failures within {policy.retry_window_ms:.0f} ms"
                ),
                span_ids=[s.span_id for s in rate_limit_window],
                trip_index=index_by_obj[id(trip_span)],
                wasted_tokens=sum(s.total_tokens for s in rate_limit_window),
                wasted_cost_usd=sum(s.cost_usd for s in rate_limit_window),
                evidence={
                    "rate_limit_error_count": len(rate_limit_window),
                    "window_ms": policy.retry_window_ms,
                    "threshold": policy.rate_limit_storm_threshold,
                    "operations": sorted({s.name for s in rate_limit_window}),
                },
                recommended_action=(
                    "OPEN_BREAKER_BACKOFF: Halt retries immediately, enter cooldown, and "
                    "honor Retry-After / exponential jitter backoff."
                ),
            )
        )

    errors_by_name: dict[str, list[Span]] = defaultdict(list)
    for s in error_spans:
        errors_by_name[s.name].append(s)

    for op_name, op_errors in errors_by_name.items():
        window = _best_sliding_window(
            op_errors, policy.retry_window_ms, policy.retry_storm_threshold
        )
        if not window:
            continue
        window_ids = {s.span_id for s in window}
        if window_ids.issubset(rate_limit_covered_ids):
            continue
        trip_span = window[policy.retry_storm_threshold - 1]
        findings.append(
            RunawayFinding(
                rule="error_retry_storm",
                category="retry_storm",
                severity="high",
                message=(
                    f"Error retry storm on '{op_name}': {len(window)} failed calls "
                    f"within {policy.retry_window_ms:.0f} ms"
                ),
                span_ids=[s.span_id for s in window],
                trip_index=index_by_obj[id(trip_span)],
                wasted_tokens=sum(s.total_tokens for s in window),
                wasted_cost_usd=sum(s.cost_usd for s in window),
                evidence={
                    "name": op_name,
                    "error_count": len(window),
                    "window_ms": policy.retry_window_ms,
                    "threshold": policy.retry_storm_threshold,
                    "error_types": sorted({s.error_type for s in window if s.error_type}),
                },
                recommended_action=(
                    f"OPEN_BREAKER_BACKOFF: Stop retrying failing operation '{op_name}' "
                    "and surface failure to fallback handler."
                ),
            )
        )

    return findings, len(error_spans), len(rate_limit_spans)


def _detect_fanout_and_depth(
    ordered: Sequence[Span], policy: CircuitBreakerPolicy
) -> tuple[list[RunawayFinding], int, int]:
    findings: list[RunawayFinding] = []
    index_by_obj = {id(s): idx for idx, s in enumerate(ordered)}

    first_span_by_id: dict[str, Span] = {}
    for s in ordered:
        if s.span_id not in first_span_by_id:
            first_span_by_id[s.span_id] = s

    children_by_parent: dict[str, list[Span]] = defaultdict(list)
    roots: list[Span] = []
    cycle_spans: list[Span] = []

    for s in ordered:
        if s.parent_span_id is None or s.parent_span_id not in first_span_by_id:
            roots.append(s)
        elif s.parent_span_id == s.span_id:
            cycle_spans.append(s)
            roots.append(s)
        else:
            children_by_parent[s.parent_span_id].append(s)

    state_map: dict[str, int] = {}
    for s in ordered:
        if state_map.get(s.span_id, 0) != 0:
            continue
        path: list[Span] = []
        path_ids: set[str] = set()
        cur: Span | None = s
        while cur is not None and state_map.get(cur.span_id, 0) == 0:
            state_map[cur.span_id] = 1
            path.append(cur)
            path_ids.add(cur.span_id)
            pid = cur.parent_span_id
            if pid is None or pid not in first_span_by_id or pid == cur.span_id:
                cur = None
            elif pid in path_ids:
                cycle_start = next(i for i, node in enumerate(path) if node.span_id == pid)
                cycle_spans.extend(path[cycle_start:])
                cur = None
            else:
                cur = first_span_by_id[pid]
        for node in path:
            state_map[node.span_id] = 2

    if cycle_spans:
        seen_cycle_ids: list[str] = []
        seen_set: set[str] = set()
        min_idx: int | None = None
        for s in cycle_spans:
            if s.span_id not in seen_set:
                seen_set.add(s.span_id)
                seen_cycle_ids.append(s.span_id)
            idx = index_by_obj[id(s)]
            min_idx = idx if min_idx is None else min(min_idx, idx)
        findings.append(
            RunawayFinding(
                rule="parent_cycle",
                category="structure",
                severity="critical",
                message=(
                    f"Cyclic parent_span_id recursion detected across {len(seen_cycle_ids)} span(s)"
                ),
                span_ids=seen_cycle_ids,
                trip_index=min_idx,
                wasted_tokens=sum(first_span_by_id[sid].total_tokens for sid in seen_cycle_ids),
                wasted_cost_usd=sum(first_span_by_id[sid].cost_usd for sid in seen_cycle_ids),
                evidence={"cycle_span_ids": seen_cycle_ids},
                recommended_action=(
                    "HALT_TRACE: Break cyclic parent-child span recursion immediately."
                ),
            )
        )

    max_fanout_seen = 0
    for parent_id, children in children_by_parent.items():
        max_fanout_seen = max(max_fanout_seen, len(children))
        if len(children) > policy.max_fanout:
            trip_span = children[policy.max_fanout]
            excess = children[policy.max_fanout :]
            findings.append(
                RunawayFinding(
                    rule="excessive_fanout",
                    category="structure",
                    severity="high",
                    message=(
                        f"Excessive fan-out under parent '{parent_id}': {len(children)} direct "
                        f"children exceed max_fanout ({policy.max_fanout})"
                    ),
                    span_ids=[s.span_id for s in children],
                    trip_index=index_by_obj[id(trip_span)],
                    wasted_tokens=sum(s.total_tokens for s in excess),
                    wasted_cost_usd=sum(s.cost_usd for s in excess),
                    evidence={
                        "parent_span_id": parent_id,
                        "fanout_count": len(children),
                        "max_fanout": policy.max_fanout,
                    },
                    recommended_action=(
                        f"CAP_FANOUT: Limit concurrent child dispatch under '{parent_id}' "
                        f"to <= {policy.max_fanout}."
                    ),
                )
            )

    max_depth_seen = 0
    deep_spans: list[tuple[int, Span]] = []
    visited_depth: set[str] = set()
    stack: list[tuple[Span, int, set[str]]] = [(r, 0, {r.span_id}) for r in roots]
    while stack:
        node, depth, path_seen = stack.pop()
        visited_depth.add(node.span_id)
        max_depth_seen = max(max_depth_seen, depth)
        if depth > policy.max_recursion_depth:
            deep_spans.append((depth, node))
        for child in children_by_parent.get(node.span_id, ()):
            if child.span_id not in path_seen:
                stack.append((child, depth + 1, path_seen | {child.span_id}))

    for s in ordered:
        if s.span_id not in visited_depth:
            stack = [(s, 0, {s.span_id})]
            while stack:
                node, depth, path_seen = stack.pop()
                visited_depth.add(node.span_id)
                max_depth_seen = max(max_depth_seen, depth)
                if depth > policy.max_recursion_depth:
                    deep_spans.append((depth, node))
                for child in children_by_parent.get(node.span_id, ()):
                    if child.span_id not in path_seen:
                        stack.append((child, depth + 1, path_seen | {child.span_id}))

    if deep_spans:
        deep_spans.sort(key=lambda item: index_by_obj[id(item[1])])
        trip_span = deep_spans[0][1]
        findings.append(
            RunawayFinding(
                rule="excessive_recursion_depth",
                category="structure",
                severity="critical" if max_depth_seen > policy.max_recursion_depth + 2 else "high",
                message=(
                    f"Recursion depth {max_depth_seen} exceeds max_recursion_depth "
                    f"({policy.max_recursion_depth})"
                ),
                span_ids=[sp.span_id for _, sp in deep_spans],
                trip_index=index_by_obj[id(trip_span)],
                wasted_tokens=sum(sp.total_tokens for _, sp in deep_spans),
                wasted_cost_usd=sum(sp.cost_usd for _, sp in deep_spans),
                evidence={
                    "max_depth": max_depth_seen,
                    "max_recursion_depth": policy.max_recursion_depth,
                    "deep_span_count": len(deep_spans),
                },
                recommended_action=(
                    f"HALT_TRACE: Enforce recursion depth cap ({policy.max_recursion_depth}) "
                    "on nested subagent delegation."
                ),
            )
        )

    return findings, max_depth_seen, max_fanout_seen


def _compute_savings_and_waste(
    ordered: Sequence[Span],
    findings: Sequence[RunawayFinding],
    policy: CircuitBreakerPolicy,
) -> tuple[int, float, int, float, int, float, str, int | None]:
    if not findings:
        return 0, 0.0, 0, 0.0, 0, 0.0, "none", None

    trip_indices = [f.trip_index for f in findings if f.trip_index is not None]
    earliest_trip_idx = min(trip_indices) if trip_indices else 0

    post_spans = ordered[earliest_trip_idx + 1 :]
    post_trip_tokens = sum(s.total_tokens for s in post_spans)
    post_trip_cost = sum(s.cost_usd for s in post_spans)

    flagged_ids: set[str] = set()
    for f in findings:
        flagged_ids.update(f.span_ids)
    flagged_spans = [s for s in ordered if s.span_id in flagged_ids]
    wasted_tokens = sum(s.total_tokens for s in flagged_spans)
    wasted_cost = sum(s.cost_usd for s in flagged_spans)

    if post_trip_tokens > 0 or post_trip_cost > 0.0:
        return (
            post_trip_tokens,
            post_trip_cost,
            post_trip_tokens,
            post_trip_cost,
            wasted_tokens,
            wasted_cost,
            "observed_post_trip",
            earliest_trip_idx,
        )

    if policy.projection_horizon_steps > 0 and flagged_spans:
        basis_spans = (
            flagged_spans
            if any(s.total_tokens > 0 or s.cost_usd > 0.0 for s in flagged_spans)
            else list(ordered)
        )
        mean_tokens = sum(s.total_tokens for s in basis_spans) / len(basis_spans)
        mean_cost = sum(s.cost_usd for s in basis_spans) / len(basis_spans)
        proj_tokens = int(round(mean_tokens * policy.projection_horizon_steps))
        proj_cost = mean_cost * policy.projection_horizon_steps
        if proj_tokens > 0 or proj_cost > 0.0:
            return (
                proj_tokens,
                proj_cost,
                0,
                0.0,
                wasted_tokens,
                wasted_cost,
                "projected_continuation",
                earliest_trip_idx,
            )

    return (
        0,
        0.0,
        0,
        0.0,
        wasted_tokens,
        wasted_cost,
        "none",
        earliest_trip_idx,
    )


def _evaluate_spans_core(
    ordered: Sequence[Span],
    policy: CircuitBreakerPolicy,
) -> tuple[
    list[RunawayFinding],
    dict[str, Any],
    int,
    float,
    int,
    float,
    int,
    float,
    str,
    int | None,
]:
    findings: list[RunawayFinding] = []
    findings.extend(_detect_loops_and_oscillations(ordered, policy))
    token_findings, peak_burn_rate = _detect_token_and_cost_runaway(ordered, policy)
    findings.extend(token_findings)
    retry_findings, error_count, rate_limit_error_count = _detect_retry_storms(
        ordered, policy
    )
    findings.extend(retry_findings)
    structure_findings, max_depth, max_fanout = _detect_fanout_and_depth(ordered, policy)
    findings.extend(structure_findings)

    findings.sort(
        key=lambda f: (
            f.trip_index if f.trip_index is not None else len(ordered),
            0 if f.severity == "critical" else (1 if f.severity == "high" else 2),
            f.rule,
        )
    )

    (
        saved_tokens,
        saved_cost,
        post_tokens,
        post_cost,
        wasted_tokens,
        wasted_cost,
        savings_basis,
        earliest_trip_idx,
    ) = _compute_savings_and_waste(ordered, findings, policy)

    total_tokens = sum(s.total_tokens for s in ordered)
    total_cost = sum(s.cost_usd for s in ordered)
    metrics: dict[str, Any] = {
        "span_count": len(ordered),
        "total_tokens": total_tokens,
        "total_cost_usd": round(total_cost, 6),
        "max_depth": max_depth,
        "max_fanout": max_fanout,
        "peak_burn_rate_tokens_per_sec": round(peak_burn_rate, 2),
        "error_count": error_count,
        "rate_limit_error_count": rate_limit_error_count,
        "earliest_trip_index": earliest_trip_idx,
        "earliest_trip_span_id": (
            ordered[earliest_trip_idx].span_id
            if earliest_trip_idx is not None and 0 <= earliest_trip_idx < len(ordered)
            else None
        ),
    }
    return (
        findings,
        metrics,
        saved_tokens,
        saved_cost,
        post_tokens,
        post_cost,
        wasted_tokens,
        wasted_cost,
        savings_basis,
        earliest_trip_idx,
    )


class CircuitBreakerStateMachine:
    """Deterministic CLOSED -> OPEN -> HALF_OPEN circuit breaker with cooldown recovery."""

    def __init__(self, policy: CircuitBreakerPolicy | None = None) -> None:
        self.policy = policy or CircuitBreakerPolicy()
        self.state: BreakerState = BreakerState.CLOSED
        self.opened_at_ms: float | None = None
        self.cooldown_until_ms: float | None = None
        self.trip_reason: str | None = None
        self.consecutive_probe_successes: int = 0
        self.transition_history: list[StateTransition] = []

    def _record_transition(
        self, to_state: BreakerState, timestamp_ms: float, reason: str
    ) -> None:
        prev = self.state
        if prev != to_state:
            self.transition_history.append(
                StateTransition(
                    from_state=prev,
                    to_state=to_state,
                    timestamp_ms=timestamp_ms,
                    reason=reason,
                )
            )
            self.state = to_state

    def advance_time(self, now_ms: float) -> BreakerState:
        """Advance deterministic clock, moving OPEN -> HALF_OPEN once cooldown elapses."""
        ts = _require_float(now_ms, "now_ms", minimum=-1e18)
        if (
            self.state == BreakerState.OPEN
            and self.cooldown_until_ms is not None
            and ts >= self.cooldown_until_ms
        ):
            self.consecutive_probe_successes = 0
            self._record_transition(
                BreakerState.HALF_OPEN,
                ts,
                f"Cooldown elapsed at {ts:.3f} ms",
            )
        return self.state

    def can_execute(self, now_ms: float) -> bool:
        """Return True if execution (normal or half-open probe) is permitted at now_ms."""
        current = self.advance_time(now_ms)
        return current != BreakerState.OPEN

    def trip(self, reason: str, *, now_ms: float) -> BreakerState:
        """Trip the circuit breaker to OPEN and arm the cooldown window."""
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("trip reason must be a non-empty string")
        ts = _require_float(now_ms, "now_ms", minimum=-1e18)
        self.opened_at_ms = ts
        self.cooldown_until_ms = ts + self.policy.cooldown_ms
        self.trip_reason = reason.strip()
        self.consecutive_probe_successes = 0
        self._record_transition(BreakerState.OPEN, ts, self.trip_reason)
        return self.state

    def record_probe_outcome(
        self, success: bool, *, now_ms: float, reason: str | None = None
    ) -> BreakerState:
        """Record a probe outcome during HALF_OPEN (or execution outcome in CLOSED)."""
        if not isinstance(success, bool):
            raise ValueError(f"success must be a bool, got {success!r}")
        ts = _require_float(now_ms, "now_ms", minimum=-1e18)
        self.advance_time(ts)

        if self.state == BreakerState.OPEN:
            return self.state

        if self.state == BreakerState.HALF_OPEN:
            if success:
                self.consecutive_probe_successes += 1
                if self.consecutive_probe_successes >= self.policy.recovery_success_threshold:
                    self.opened_at_ms = None
                    self.cooldown_until_ms = None
                    self.trip_reason = None
                    self.consecutive_probe_successes = 0
                    self._record_transition(
                        BreakerState.CLOSED,
                        ts,
                        reason or "Probe succeeded; circuit recovered to CLOSED",
                    )
            else:
                self.trip(reason or "Probe failed during HALF_OPEN", now_ms=ts)
            return self.state

        if not success:
            self.trip(reason or "Execution failed", now_ms=ts)
        return self.state

    def reset(self, *, now_ms: float = 0.0) -> None:
        """Reset breaker state back to CLOSED."""
        ts = _require_float(now_ms, "now_ms", minimum=-1e18)
        self.opened_at_ms = None
        self.cooldown_until_ms = None
        self.trip_reason = None
        self.consecutive_probe_successes = 0
        self._record_transition(BreakerState.CLOSED, ts, "Manual reset")

    def evaluate(
        self,
        spans: Sequence[Span],
        *,
        now_ms: float | None = None,
        trace_id: str | None = None,
    ) -> CircuitBreakerReport:
        """Evaluate trace spans against policy and advance circuit-breaker state."""
        resolved_trace_id, ordered = _validate_and_filter_spans(spans, trace_id)
        effective_now = (
            _require_float(now_ms, "now_ms", minimum=-1e18)
            if now_ms is not None
            else max(s.end_time_ms for s in ordered)
        )

        self.advance_time(effective_now)
        (
            findings,
            metrics,
            saved_tokens,
            saved_cost,
            post_tokens,
            post_cost,
            wasted_tokens,
            wasted_cost,
            savings_basis,
            _earliest_trip_idx,
        ) = _evaluate_spans_core(ordered, self.policy)

        actions: list[str] = []
        seen_actions: set[str] = set()
        for f in findings:
            if f.recommended_action and f.recommended_action not in seen_actions:
                seen_actions.add(f.recommended_action)
                actions.append(f.recommended_action)

        if self.state == BreakerState.OPEN:
            reason = self.trip_reason or (
                f"{findings[0].rule}: {findings[0].message}" if findings else "Circuit is OPEN"
            )
            primary_action = (
                actions[0]
                if actions
                else (
                    f"BLOCKED_OPEN: Reject execution until cooldown expires at {self.cooldown_until_ms:.3f} ms"
                    if self.cooldown_until_ms is not None
                    else "BLOCKED_OPEN: Reject execution until cooldown expires"
                )
            )
            return CircuitBreakerReport(
                trace_id=resolved_trace_id,
                state=self.state,
                tripped=True,
                trip_reason=reason,
                recommended_action=primary_action,
                recommended_actions=actions or [primary_action],
                estimated_saved_tokens=saved_tokens,
                estimated_saved_cost_usd=saved_cost,
                post_trip_tokens=post_tokens,
                post_trip_cost_usd=post_cost,
                wasted_tokens=wasted_tokens,
                wasted_cost_usd=wasted_cost,
                savings_basis=savings_basis,
                cooldown_until_ms=self.cooldown_until_ms,
                findings=findings,
                metrics=metrics,
                transitions=list(self.transition_history),
            )

        if findings:
            primary = findings[0]
            trip_reason = f"{primary.rule}: {primary.message}"
            self.trip(trip_reason, now_ms=effective_now)
            return CircuitBreakerReport(
                trace_id=resolved_trace_id,
                state=self.state,
                tripped=True,
                trip_reason=self.trip_reason,
                recommended_action=actions[0],
                recommended_actions=actions,
                estimated_saved_tokens=saved_tokens,
                estimated_saved_cost_usd=saved_cost,
                post_trip_tokens=post_tokens,
                post_trip_cost_usd=post_cost,
                wasted_tokens=wasted_tokens,
                wasted_cost_usd=wasted_cost,
                savings_basis=savings_basis,
                cooldown_until_ms=self.cooldown_until_ms,
                findings=findings,
                metrics=metrics,
                transitions=list(self.transition_history),
            )

        if self.state == BreakerState.HALF_OPEN:
            self.record_probe_outcome(
                True,
                now_ms=effective_now,
                reason=f"Healthy probe trace {resolved_trace_id!r} passed",
            )
            if self.state == BreakerState.HALF_OPEN:
                action = (
                    f"PROBE_CONTINUE: {self.consecutive_probe_successes}/"
                    f"{self.policy.recovery_success_threshold} recovery probes passed"
                )
            else:
                action = "ALLOW: Probe succeeded; circuit recovered to CLOSED"
        else:
            action = "ALLOW: Trace healthy; circuit remains CLOSED"

        return CircuitBreakerReport(
            trace_id=resolved_trace_id,
            state=self.state,
            tripped=False,
            trip_reason=None,
            recommended_action=action,
            recommended_actions=[action],
            estimated_saved_tokens=0,
            estimated_saved_cost_usd=0.0,
            post_trip_tokens=0,
            post_trip_cost_usd=0.0,
            wasted_tokens=0,
            wasted_cost_usd=0.0,
            savings_basis="none",
            cooldown_until_ms=self.cooldown_until_ms,
            findings=[],
            metrics=metrics,
            transitions=list(self.transition_history),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": str(self.state),
            "opened_at_ms": (
                round(self.opened_at_ms, 3) if self.opened_at_ms is not None else None
            ),
            "cooldown_until_ms": (
                round(self.cooldown_until_ms, 3)
                if self.cooldown_until_ms is not None
                else None
            ),
            "trip_reason": self.trip_reason,
            "consecutive_probe_successes": self.consecutive_probe_successes,
            "policy": self.policy.to_dict(),
            "transitions": [t.to_dict() for t in self.transition_history],
        }


def analyze_trace_runaway(
    spans: Sequence[Span],
    policy: CircuitBreakerPolicy | None = None,
    *,
    trace_id: str | None = None,
    breaker: CircuitBreakerStateMachine | None = None,
    now_ms: float | None = None,
) -> CircuitBreakerReport:
    """Analyze a trace for runaway loops, token/cost spikes, 429 storms, and fan-out/depth."""
    if breaker is not None:
        if not isinstance(breaker, CircuitBreakerStateMachine):
            raise ValueError(
                f"breaker must be a CircuitBreakerStateMachine, got {type(breaker).__name__}"
            )
        if policy is not None:
            if not isinstance(policy, CircuitBreakerPolicy):
                raise ValueError(
                    f"policy must be a CircuitBreakerPolicy, got {type(policy).__name__}"
                )
            prev_policy = breaker.policy
            breaker.policy = policy
            try:
                return breaker.evaluate(spans, now_ms=now_ms, trace_id=trace_id)
            finally:
                breaker.policy = prev_policy
        return breaker.evaluate(spans, now_ms=now_ms, trace_id=trace_id)
    if policy is not None and not isinstance(policy, CircuitBreakerPolicy):
        raise ValueError(
            f"policy must be a CircuitBreakerPolicy, got {type(policy).__name__}"
        )
    machine = CircuitBreakerStateMachine(policy=policy)
    return machine.evaluate(spans, now_ms=now_ms, trace_id=trace_id)


__all__ = [
    "BreakerState",
    "CircuitBreakerPolicy",
    "CircuitBreakerReport",
    "CircuitBreakerStateMachine",
    "RunawayFinding",
    "StateTransition",
    "analyze_trace_runaway",
]
