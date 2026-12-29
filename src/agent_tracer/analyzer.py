"""Critical-path DAG latency analysis, token/cost attribution, and failure taxonomy."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Sequence

from agent_tracer.schema import VALID_KINDS, Span

FAILURE_TAXONOMY_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "rate_limit",
        re.compile(r"((?<!\d)429(?!\d)|rate[_ ]?limit|too many requests|quota|throttl)", re.IGNORECASE),
    ),
    (
        "timeout",
        re.compile(r"(timeout|timed[_ ]?out|deadline[_ ]?exceeded|(?<!\d)504(?!\d))", re.IGNORECASE),
    ),
    (
        "context_overflow",
        re.compile(
            r"(context[_ ]?length|context[_ ]?window|token[_ ]?limit|max[_ ]?tokens|too many tokens)",
            re.IGNORECASE,
        ),
    ),
    (
        "auth_error",
        re.compile(
            r"((?<!\d)(?:401|403)(?!\d)|unauthori[sz]ed|forbidden|invalid[_ ]?api[_ ]?key|\bo?auth(?:enticat\w*|oriz\w*|error|[_ -]|\b))",
            re.IGNORECASE,
        ),
    ),
    (
        "network_error",
        re.compile(
            r"(connection[_ ]?(refused|reset|error)|\bdns\b|socket|(?<!\d)(?:502|503)(?!\d)|bad gateway|unavailable)",
            re.IGNORECASE,
        ),
    ),
    (
        "tool_error",
        re.compile(
            r"(tool[_ ]?error|exit[_ ]?code|subprocess|command failed|validation|schema|not found|permission denied)",
            re.IGNORECASE,
        ),
    ),
    (
        "model_error",
        re.compile(
            r"(content[_ ]?filter|refusal|invalid[_ ]?json|hallucinat|model[_ ]?error)",
            re.IGNORECASE,
        ),
    ),
)


def classify_failure(span: Span) -> str | None:
    """Classify an error span into a canonical failure taxonomy category."""
    if span.status != "error" and not span.error_type and not span.error_message:
        return None
    raw_status_code = span.attributes.get("http.status_code")
    status_code_str = (
        ""
        if raw_status_code is None or isinstance(raw_status_code, bool)
        else str(raw_status_code)
    )
    haystack = " ".join(
        part
        for part in (
            span.error_type or "",
            span.error_message or "",
            status_code_str,
        )
        if part
    )
    for category, pattern in FAILURE_TAXONOMY_RULES:
        if pattern.search(haystack):
            return category
    if span.kind == "tool":
        return "tool_error"
    return "unknown_error"


@dataclass(slots=True)
class CriticalPathResult:
    """Critical-path latency summary for a trace DAG."""

    total_wall_time_ms: float
    critical_path_ms: float
    critical_path_span_ids: list[str]
    critical_path_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_wall_time_ms": round(self.total_wall_time_ms, 3),
            "critical_path_ms": round(self.critical_path_ms, 3),
            "critical_path_span_ids": list(self.critical_path_span_ids),
            "critical_path_ratio": round(self.critical_path_ratio, 4),
        }


@dataclass(slots=True)
class KindAttribution:
    """Aggregated latency, token, and cost metrics for a single span kind."""

    kind: str
    span_count: int = 0
    total_duration_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    error_count: int = 0

    @property
    def avg_duration_ms(self) -> float:
        return self.total_duration_ms / self.span_count if self.span_count else 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "span_count": self.span_count,
            "total_duration_ms": round(self.total_duration_ms, 3),
            "avg_duration_ms": round(self.avg_duration_ms, 3),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "error_count": self.error_count,
        }


@dataclass(slots=True)
class StepAttribution:
    """Per-span attribution record."""

    span_id: str
    parent_span_id: str | None
    name: str
    kind: str
    agent_id: str | None
    duration_ms: float
    self_time_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    status: str
    failure_category: str | None
    is_critical_path: bool

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "name": self.name,
            "kind": self.kind,
            "agent_id": self.agent_id,
            "duration_ms": round(self.duration_ms, 3),
            "self_time_ms": round(self.self_time_ms, 3),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "status": self.status,
            "failure_category": self.failure_category,
            "is_critical_path": self.is_critical_path,
        }


@dataclass(slots=True)
class TraceAnalysis:
    """Full diagnostics report for a single trace."""

    trace_id: str
    span_count: int
    root_span_ids: list[str]
    orphan_span_ids: list[str]
    total_wall_time_ms: float
    critical_path: CriticalPathResult
    total_prompt_tokens: int
    total_completion_tokens: int
    total_cost_usd: float
    error_count: int
    error_rate: float
    failure_taxonomy: dict[str, int]
    by_kind: dict[str, KindAttribution]
    by_agent: dict[str, dict[str, Any]]
    steps: list[StepAttribution] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.total_prompt_tokens + self.total_completion_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "span_count": self.span_count,
            "root_span_ids": list(self.root_span_ids),
            "orphan_span_ids": list(self.orphan_span_ids),
            "total_wall_time_ms": round(self.total_wall_time_ms, 3),
            "critical_path": self.critical_path.to_dict(),
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_tokens,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "error_count": self.error_count,
            "error_rate": round(self.error_rate, 4),
            "failure_taxonomy": dict(self.failure_taxonomy),
            "by_kind": {k: v.to_dict() for k, v in self.by_kind.items()},
            "by_agent": {k: dict(v) for k, v in self.by_agent.items()},
            "steps": [s.to_dict() for s in self.steps],
        }


def _compute_self_time_ms(span: Span, children: Sequence[Span]) -> float:
    """Compute span duration not covered by any direct child intervals."""
    if not children:
        return span.duration_ms
    intervals: list[tuple[float, float]] = []
    for child in children:
        start = max(span.start_time_ms, child.start_time_ms)
        end = min(span.end_time_ms, child.end_time_ms)
        if end > start:
            intervals.append((start, end))
    if not intervals:
        return span.duration_ms
    intervals.sort()
    merged: list[tuple[float, float]] = [intervals[0]]
    for start, end in intervals[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    covered = sum(end - start for start, end in merged)
    return max(0.0, span.duration_ms - covered)


def _critical_path_for_span(
    root_span: Span,
    children_by_parent: dict[str, list[Span]],
) -> tuple[float, list[str]]:
    """Iteratively compute critical path duration and span IDs within a span subtree."""
    # Each frame: [span, ordered_children, next_idx, cursor, total_ms, critical_ids, pending_child_info]
    # pending_child_info: (gap, eff_span_ms) while awaiting the child's result.
    active_path: set[str] = {root_span.span_id}

    def _init_frame(span: Span) -> list[Any]:
        children = sorted(
            children_by_parent.get(span.span_id, ()),
            key=lambda c: (c.end_time_ms, c.start_time_ms),
            reverse=True,
        )
        return [span, children, 0, span.end_time_ms, 0.0, [span.span_id], None]

    stack: list[list[Any]] = [_init_frame(root_span)]
    last_result: tuple[float, list[str]] = (0.0, [])

    while stack:
        frame = stack[-1]
        span, children, next_idx, cursor, total_ms, critical_ids, pending = frame

        if pending is not None:
            gap, eff_start, eff_span_ms = pending
            child_ms, child_ids = last_result
            frame[4] = total_ms + gap + min(child_ms, eff_span_ms)
            critical_ids.extend(child_ids)
            frame[3] = eff_start
            frame[6] = None
            cursor = frame[3]
            total_ms = frame[4]

        pushed_child = False
        if cursor > span.start_time_ms:
            while next_idx < len(children):
                child = children[next_idx]
                next_idx += 1
                if child.span_id in active_path:
                    continue
                # Require positive overlap with [span.start_time_ms, cursor] so clock-skewed
                # children outside the parent's interval never inflate critical_path_ms.
                eff_start = max(span.start_time_ms, child.start_time_ms)
                eff_end = min(cursor, child.end_time_ms)
                if eff_end <= eff_start:
                    continue
                gap = max(0.0, cursor - eff_end)
                eff_span_ms = eff_end - eff_start
                frame[2] = next_idx
                frame[6] = (gap, eff_start, eff_span_ms)
                active_path.add(child.span_id)
                stack.append(_init_frame(child))
                pushed_child = True
                break

        if not pushed_child:
            frame[2] = next_idx
            final_total = total_ms + max(0.0, cursor - span.start_time_ms)
            last_result = (final_total, critical_ids)
            active_path.discard(span.span_id)
            stack.pop()

    return last_result


def analyze_trace(spans: Sequence[Span], trace_id: str | None = None) -> TraceAnalysis:
    """Run critical-path DAG, token/cost attribution, and failure taxonomy analysis."""
    if not spans:
        raise ValueError("Cannot analyze an empty span list")

    if trace_id is not None:
        filtered = [s for s in spans if s.trace_id == trace_id]
        if not filtered:
            raise ValueError(f"No spans found for trace_id={trace_id!r}")
    else:
        trace_id = spans[0].trace_id
        filtered = [s for s in spans if s.trace_id == trace_id]

    ordered = sorted(filtered, key=lambda s: (s.start_time_ms, s.end_time_ms, s.span_id))
    span_by_id: dict[str, Span] = {s.span_id: s for s in ordered}
    children_by_parent: dict[str, list[Span]] = defaultdict(list)
    root_spans: list[Span] = []
    orphan_span_ids: list[str] = []

    for s in ordered:
        if s.parent_span_id is None:
            root_spans.append(s)
        elif s.parent_span_id not in span_by_id:
            orphan_span_ids.append(s.span_id)
            root_spans.append(s)
        elif s.parent_span_id == s.span_id:
            # Self-parenting cycle is detached; treat as fallback root without self-edge.
            continue
        else:
            children_by_parent[s.parent_span_id].append(s)

    # Include any disconnected cycle components (including self-parented spans)
    # as fallback traversal roots so critical-path analysis covers every span.
    reachable: set[str] = set()

    def _mark_reachable(start: Span) -> list[Span]:
        stack = [start]
        component: list[Span] = []
        while stack:
            cur = stack.pop()
            if cur.span_id in reachable:
                continue
            reachable.add(cur.span_id)
            component.append(cur)
            stack.extend(children_by_parent.get(cur.span_id, []))
        return component

    traversal_roots: list[Span] = list(root_spans)
    for r in root_spans:
        _mark_reachable(r)
    for s in ordered:
        if s.span_id not in reachable:
            component = _mark_reachable(s)
            # Start disconnected cycles at their longest-duration span for max critical path.
            best_root = max(
                component,
                key=lambda node: (node.duration_ms, -node.start_time_ms, node.end_time_ms, node.span_id),
            )
            traversal_roots.append(best_root)

    min_start = min(s.start_time_ms for s in ordered)
    max_end = max(s.end_time_ms for s in ordered)
    total_wall_time_ms = max(0.0, max_end - min_start)

    best_cp_ms = -1.0
    best_cp_ids: list[str] = []
    for root in traversal_roots:
        cp_ms, cp_ids = _critical_path_for_span(root, children_by_parent)
        if cp_ms > best_cp_ms:
            best_cp_ms = cp_ms
            best_cp_ids = cp_ids

    cp_ms = max(0.0, best_cp_ms)
    cp_ratio = (cp_ms / total_wall_time_ms) if total_wall_time_ms > 0 else 0.0
    critical_set = set(best_cp_ids)

    by_kind: dict[str, KindAttribution] = {k: KindAttribution(kind=k) for k in sorted(VALID_KINDS)}
    by_agent: dict[str, dict[str, Any]] = {}
    failure_taxonomy: dict[str, int] = defaultdict(int)
    steps: list[StepAttribution] = []

    total_prompt = 0
    total_completion = 0
    total_cost = 0.0
    error_count = 0

    for s in ordered:
        failure_cat = classify_failure(s)
        if failure_cat is not None:
            failure_taxonomy[failure_cat] += 1
        if s.status == "error":
            error_count += 1

        total_prompt += s.prompt_tokens
        total_completion += s.completion_tokens
        total_cost += s.cost_usd

        ka = by_kind[s.kind]
        ka.span_count += 1
        ka.total_duration_ms += s.duration_ms
        ka.prompt_tokens += s.prompt_tokens
        ka.completion_tokens += s.completion_tokens
        ka.cost_usd += s.cost_usd
        if s.status == "error":
            ka.error_count += 1

        agent_key = s.agent_id or "unassigned"
        if agent_key not in by_agent:
            by_agent[agent_key] = {
                "agent_id": agent_key,
                "span_count": 0,
                "total_duration_ms": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "cost_usd": 0.0,
                "error_count": 0,
            }
        ag = by_agent[agent_key]
        ag["span_count"] += 1
        ag["total_duration_ms"] += s.duration_ms
        ag["prompt_tokens"] += s.prompt_tokens
        ag["completion_tokens"] += s.completion_tokens
        ag["total_tokens"] += s.total_tokens
        ag["cost_usd"] += s.cost_usd
        if s.status == "error":
            ag["error_count"] += 1

        self_time = _compute_self_time_ms(s, children_by_parent.get(s.span_id, []))
        steps.append(
            StepAttribution(
                span_id=s.span_id,
                parent_span_id=s.parent_span_id,
                name=s.name,
                kind=s.kind,
                agent_id=s.agent_id,
                duration_ms=s.duration_ms,
                self_time_ms=self_time,
                prompt_tokens=s.prompt_tokens,
                completion_tokens=s.completion_tokens,
                cost_usd=s.cost_usd,
                status=s.status,
                failure_category=failure_cat,
                is_critical_path=s.span_id in critical_set,
            )
        )

    for ag in by_agent.values():
        ag["total_duration_ms"] = round(ag["total_duration_ms"], 3)
        ag["cost_usd"] = round(ag["cost_usd"], 6)

    return TraceAnalysis(
        trace_id=trace_id,
        span_count=len(ordered),
        root_span_ids=[r.span_id for r in root_spans if r.span_id not in orphan_span_ids],
        orphan_span_ids=orphan_span_ids,
        total_wall_time_ms=total_wall_time_ms,
        critical_path=CriticalPathResult(
            total_wall_time_ms=total_wall_time_ms,
            critical_path_ms=cp_ms,
            critical_path_span_ids=best_cp_ids,
            critical_path_ratio=cp_ratio,
        ),
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_completion,
        total_cost_usd=total_cost,
        error_count=error_count,
        error_rate=(error_count / len(ordered)) if ordered else 0.0,
        failure_taxonomy=dict(sorted(failure_taxonomy.items())),
        by_kind=by_kind,
        by_agent=by_agent,
        steps=steps,
    )


def summarize_session_costs(spans: Sequence[Span]) -> dict[str, Any]:
    """Summarize token usage and USD cost across one or more traces."""
    if not spans:
        raise ValueError("Cannot summarize costs for an empty span list")

    by_trace: dict[str, dict[str, Any]] = {}
    by_kind: dict[str, dict[str, Any]] = {}
    by_model: dict[str, dict[str, Any]] = {}
    by_agent: dict[str, dict[str, Any]] = {}

    total_prompt = 0
    total_completion = 0
    total_cost = 0.0

    for s in spans:
        total_prompt += s.prompt_tokens
        total_completion += s.completion_tokens
        total_cost += s.cost_usd

        for bucket_map, key in (
            (by_trace, s.trace_id),
            (by_kind, s.kind),
            (by_model, s.model or "unspecified"),
            (by_agent, s.agent_id or "unassigned"),
        ):
            if key not in bucket_map:
                bucket_map[key] = {
                    "span_count": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "cost_usd": 0.0,
                }
            b = bucket_map[key]
            b["span_count"] += 1
            b["prompt_tokens"] += s.prompt_tokens
            b["completion_tokens"] += s.completion_tokens
            b["total_tokens"] += s.total_tokens
            b["cost_usd"] += s.cost_usd

    for bucket_map in (by_trace, by_kind, by_model, by_agent):
        for b in bucket_map.values():
            b["cost_usd"] = round(b["cost_usd"], 6)

    top_expensive = sorted(spans, key=lambda x: (x.cost_usd, x.total_tokens), reverse=True)[:5]

    return {
        "total_spans": len(spans),
        "trace_count": len(by_trace),
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_completion,
        "total_tokens": total_prompt + total_completion,
        "total_cost_usd": round(total_cost, 6),
        "by_trace": by_trace,
        "by_kind": by_kind,
        "by_model": by_model,
        "by_agent": by_agent,
        "top_expensive_spans": [
            {
                "trace_id": s.trace_id,
                "span_id": s.span_id,
                "name": s.name,
                "kind": s.kind,
                "model": s.model,
                "total_tokens": s.total_tokens,
                "cost_usd": round(s.cost_usd, 6),
            }
            for s in top_expensive
        ],
    }
