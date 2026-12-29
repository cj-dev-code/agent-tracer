"""Anomaly detection for agent execution traces."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
from statistics import median
from typing import Any, Sequence

from agent_tracer.schema import Span


@dataclass(slots=True)
class AnomalyThresholds:
    """Configurable thresholds for trace anomaly detection."""

    loop_repeat_threshold: int = 4
    retry_storm_threshold: int = 3
    retry_window_ms: float = 60_000.0
    token_spike_multiplier: float = 3.0
    min_spike_tokens: int = 4_000

    def __post_init__(self) -> None:
        if isinstance(self.loop_repeat_threshold, bool) or not isinstance(
            self.loop_repeat_threshold, int
        ) or self.loop_repeat_threshold < 2:
            raise ValueError("loop_repeat_threshold must be an integer >= 2")
        if isinstance(self.retry_storm_threshold, bool) or not isinstance(
            self.retry_storm_threshold, int
        ) or self.retry_storm_threshold < 2:
            raise ValueError("retry_storm_threshold must be an integer >= 2")
        if isinstance(self.retry_window_ms, bool) or not math.isfinite(
            self.retry_window_ms
        ) or self.retry_window_ms < 0.0:
            raise ValueError("retry_window_ms must be a finite number >= 0")
        if isinstance(self.token_spike_multiplier, bool) or not math.isfinite(
            self.token_spike_multiplier
        ) or self.token_spike_multiplier <= 1.0:
            raise ValueError("token_spike_multiplier must be a finite number > 1.0")
        if isinstance(self.min_spike_tokens, bool) or not isinstance(
            self.min_spike_tokens, int
        ) or self.min_spike_tokens < 1:
            raise ValueError("min_spike_tokens must be an integer >= 1")


@dataclass(slots=True)
class Anomaly:
    """Detected behavioral or structural anomaly in a trace."""

    kind: str
    severity: str
    message: str
    span_ids: list[str] = field(default_factory=list)
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "severity": self.severity,
            "message": self.message,
            "span_ids": list(self.span_ids),
            "evidence": dict(self.evidence),
        }


def _loop_severity(count: int, threshold: int) -> str:
    return "critical" if count >= threshold + 2 else "high"


def _detect_infinite_tool_loops(
    ordered: Sequence[Span], thresholds: AnomalyThresholds
) -> list[Anomaly]:
    anomalies: list[Anomaly] = []
    # Group non-subagent spans by (trace_id, parent_span_id, name, kind) to catch repeated calls.
    by_group: dict[tuple[str, str | None, str, str], list[Span]] = defaultdict(list)
    for s in ordered:
        if s.kind in {"tool", "retrieval", "llm"}:
            by_group[(s.trace_id, s.parent_span_id, s.name, s.kind)].append(s)

    seen_spans: set[tuple[str, str]] = set()
    for (_trace_id, parent_id, name, kind), group in by_group.items():
        if len(group) >= thresholds.loop_repeat_threshold:
            ids = [s.span_id for s in group]
            seen_spans.update((s.trace_id, s.span_id) for s in group)
            anomalies.append(
                Anomaly(
                    kind="infinite_tool_loop",
                    severity=_loop_severity(len(group), thresholds.loop_repeat_threshold),
                    message=(
                        f"{kind} span '{name}' repeated {len(group)} times under parent "
                        f"{parent_id or '<root>'}"
                    ),
                    span_ids=ids,
                    evidence={
                        "name": name,
                        "span_kind": kind,
                        "parent_span_id": parent_id,
                        "repeat_count": len(group),
                        "threshold": thresholds.loop_repeat_threshold,
                    },
                )
            )

    # Also detect consecutive runs of the same tool/retrieval name within a trace regardless of parent.
    by_trace: dict[str, list[Span]] = defaultdict(list)
    for s in ordered:
        by_trace[s.trace_id].append(s)

    for trace_spans in by_trace.values():
        run: list[Span] = [trace_spans[0]]
        for s in trace_spans[1:]:
            if s.name == run[-1].name and s.kind == run[-1].kind and s.kind in {"tool", "retrieval"}:
                run.append(s)
            else:
                if (
                    run[0].kind in {"tool", "retrieval"}
                    and len(run) >= thresholds.loop_repeat_threshold
                    and not all((x.trace_id, x.span_id) in seen_spans for x in run)
                ):
                    anomalies.append(
                        Anomaly(
                            kind="infinite_tool_loop",
                            severity=_loop_severity(len(run), thresholds.loop_repeat_threshold),
                            message=f"Consecutive loop of {len(run)} '{run[0].name}' calls",
                            span_ids=[x.span_id for x in run],
                            evidence={
                                "name": run[0].name,
                                "span_kind": run[0].kind,
                                "repeat_count": len(run),
                                "threshold": thresholds.loop_repeat_threshold,
                                "consecutive": True,
                            },
                        )
                    )
                run = [s]
        if (
            run[0].kind in {"tool", "retrieval"}
            and len(run) >= thresholds.loop_repeat_threshold
            and not all((x.trace_id, x.span_id) in seen_spans for x in run)
        ):
            anomalies.append(
                Anomaly(
                    kind="infinite_tool_loop",
                    severity=_loop_severity(len(run), thresholds.loop_repeat_threshold),
                    message=f"Consecutive loop of {len(run)} '{run[0].name}' calls",
                    span_ids=[x.span_id for x in run],
                    evidence={
                        "name": run[0].name,
                        "span_kind": run[0].kind,
                        "repeat_count": len(run),
                        "threshold": thresholds.loop_repeat_threshold,
                        "consecutive": True,
                    },
                )
            )

    return anomalies


def _detect_retry_storms(
    ordered: Sequence[Span], thresholds: AnomalyThresholds
) -> list[Anomaly]:
    anomalies: list[Anomaly] = []
    errors_by_name: dict[tuple[str, str], list[Span]] = defaultdict(list)
    for s in ordered:
        if s.status == "error":
            errors_by_name[(s.trace_id, s.name)].append(s)

    for (_trace_id, name), err_spans in errors_by_name.items():
        if len(err_spans) < thresholds.retry_storm_threshold:
            continue
        # Sliding window over error timestamps
        left = 0
        best_window: list[Span] = []
        for right in range(len(err_spans)):
            while (
                left < right
                and err_spans[right].start_time_ms - err_spans[left].start_time_ms
                > thresholds.retry_window_ms
            ):
                left += 1
            window = err_spans[left : right + 1]
            if len(window) > len(best_window):
                best_window = list(window)
        if len(best_window) >= thresholds.retry_storm_threshold:
            anomalies.append(
                Anomaly(
                    kind="retry_storm",
                    severity="high",
                    message=(
                        f"Retry storm: {len(best_window)} failed '{name}' spans within "
                        f"{thresholds.retry_window_ms:.0f} ms"
                    ),
                    span_ids=[s.span_id for s in best_window],
                    evidence={
                        "name": name,
                        "error_count": len(best_window),
                        "error_types": sorted(
                            {s.error_type for s in best_window if s.error_type}
                        ),
                    },
                )
            )
    return anomalies


def _detect_context_token_spikes(
    ordered: Sequence[Span], thresholds: AnomalyThresholds
) -> list[Anomaly]:
    by_trace: dict[str, list[Span]] = defaultdict(list)
    for s in ordered:
        if s.kind == "llm" and s.prompt_tokens > 0:
            by_trace[s.trace_id].append(s)

    anomalies: list[Anomaly] = []
    for llm_spans in by_trace.values():
        if len(llm_spans) < 2:
            continue
        for idx, s in enumerate(llm_spans):
            # Leave-one-out peer median prevents 2-span traces and dual spikes from
            # masking themselves in their own baseline.
            peer_tokens = [
                other.prompt_tokens for j, other in enumerate(llm_spans) if j != idx
            ]
            med = float(median(peer_tokens))
            cutoff = max(med * thresholds.token_spike_multiplier, float(thresholds.min_spike_tokens))
            if s.prompt_tokens >= cutoff and s.prompt_tokens >= thresholds.min_spike_tokens:
                ratio = (s.prompt_tokens / med) if med > 0 else 0.0
                anomalies.append(
                    Anomaly(
                        kind="context_token_spike",
                        severity="medium" if ratio < 5.0 else "high",
                        message=(
                            f"Context token spike on '{s.name}': {s.prompt_tokens} prompt tokens "
                            f"({ratio:.1f}x median {med:.0f})"
                        ),
                        span_ids=[s.span_id],
                        evidence={
                            "prompt_tokens": s.prompt_tokens,
                            "median_prompt_tokens": med,
                            "spike_ratio": round(ratio, 2),
                        },
                    )
                )
    return anomalies


def _detect_orphan_spans(ordered: Sequence[Span]) -> list[Anomaly]:
    known_ids = {(s.trace_id, s.span_id) for s in ordered}
    orphans = [
        s
        for s in ordered
        if s.parent_span_id and (s.trace_id, s.parent_span_id) not in known_ids
    ]
    if not orphans:
        return []
    return [
        Anomaly(
            kind="orphan_span",
            severity="medium",
            message=f"Found {len(orphans)} orphan span(s) referencing missing parent_span_id",
            span_ids=[s.span_id for s in orphans],
            evidence={
                "missing_parent_ids": sorted({s.parent_span_id for s in orphans if s.parent_span_id})
            },
        )
    ]


def detect_anomalies(
    spans: Sequence[Span], thresholds: AnomalyThresholds | None = None
) -> list[Anomaly]:
    """Detect infinite tool loops, retry storms, context token spikes, and orphan spans."""
    if not spans:
        return []
    cfg = thresholds or AnomalyThresholds()
    ordered = sorted(spans, key=lambda s: (s.start_time_ms, s.end_time_ms, s.span_id))
    anomalies: list[Anomaly] = []
    anomalies.extend(_detect_infinite_tool_loops(ordered, cfg))
    anomalies.extend(_detect_retry_storms(ordered, cfg))
    anomalies.extend(_detect_context_token_spikes(ordered, cfg))
    anomalies.extend(_detect_orphan_spans(ordered))
    return anomalies


def summarize_anomalies(anomalies: Sequence[Anomaly]) -> dict[str, Any]:
    """Return a structured summary of detected anomalies."""
    by_kind: dict[str, int] = defaultdict(int)
    by_severity: dict[str, int] = defaultdict(int)
    for a in anomalies:
        by_kind[a.kind] += 1
        by_severity[a.severity] += 1
    return {
        "anomaly_count": len(anomalies),
        "by_kind": dict(sorted(by_kind.items())),
        "by_severity": dict(sorted(by_severity.items())),
        "anomalies": [a.to_dict() for a in anomalies],
    }
