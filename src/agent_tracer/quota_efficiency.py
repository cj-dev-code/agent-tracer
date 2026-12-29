"""Multi-agent parallel-wave token & cache-hit quota efficiency profiler."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Sequence

from agent_tracer.analyzer import analyze_trace, classify_failure
from agent_tracer.schema import Span

_CACHE_READ_ATTR_KEYS: tuple[str, ...] = (
    "gen_ai.usage.cache_read_input_tokens",
    "gen_ai.usage.cached_tokens",
    "cache_read_input_tokens",
    "cached_tokens",
    "llm.usage.cache_read_tokens",
)

_CACHE_WRITE_ATTR_KEYS: tuple[str, ...] = (
    "gen_ai.usage.cache_creation_input_tokens",
    "cache_creation_input_tokens",
    "llm.usage.cache_write_tokens",
)


def _extract_non_negative_int_attr(attributes: dict[str, Any], *keys: str) -> int:
    """Extract a non-negative integer attribute, ignoring invalid/bool values."""
    for key in keys:
        val = attributes.get(key)
        if val is None or isinstance(val, bool):
            continue
        if isinstance(val, int):
            return max(0, val)
        if isinstance(val, float) and math.isfinite(val) and val.is_integer():
            return max(0, int(val))
    return 0


def extract_cached_prompt_tokens(span: Span) -> int:
    """Return cached prompt token count from span attributes, clamped to prompt_tokens."""
    cached = _extract_non_negative_int_attr(span.attributes, *_CACHE_READ_ATTR_KEYS)
    if cached == 0:
        details = span.attributes.get("prompt_tokens_details")
        if isinstance(details, dict):
            cached = _extract_non_negative_int_attr(details, "cached_tokens")
    if span.prompt_tokens > 0:
        return min(cached, span.prompt_tokens)
    return cached


def extract_cache_creation_tokens(span: Span) -> int:
    """Return cache-creation token count from span attributes."""
    return _extract_non_negative_int_attr(span.attributes, *_CACHE_WRITE_ATTR_KEYS)


def compute_gini_coefficient(values: Sequence[int | float]) -> float:
    """Compute the Gini coefficient in [0.0, 1.0) for non-negative values."""
    cleaned: list[float] = []
    for val in values:
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ValueError(f"Gini values must be finite numbers, got {val!r}")
        if val < 0:
            raise ValueError(f"Gini values must be non-negative, got {val!r}")
        cleaned.append(float(val))

    n = len(cleaned)
    if n <= 1:
        return 0.0
    total = sum(cleaned)
    if total <= 0.0:
        return 0.0

    ordered = sorted(cleaned)
    weighted_sum = sum((2 * (idx + 1) - n - 1) * val for idx, val in enumerate(ordered))
    return max(0.0, weighted_sum / (n * total))


@dataclass(slots=True)
class ParallelWaveSummary:
    """Metrics for a single concurrent execution wave of leaf work spans."""

    wave_index: int
    start_time_ms: float
    end_time_ms: float
    duration_ms: float
    max_concurrency: int
    span_count: int
    span_ids: list[str]
    agent_ids: list[str]
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    waste_tokens: int
    cost_usd: float

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def cache_hit_rate(self) -> float:
        return self.cached_tokens / self.prompt_tokens if self.prompt_tokens > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "wave_index": self.wave_index,
            "start_time_ms": round(self.start_time_ms, 3),
            "end_time_ms": round(self.end_time_ms, 3),
            "duration_ms": round(self.duration_ms, 3),
            "max_concurrency": self.max_concurrency,
            "span_count": self.span_count,
            "span_ids": list(self.span_ids),
            "agent_ids": list(self.agent_ids),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cached_tokens": self.cached_tokens,
            "cache_hit_rate": round(self.cache_hit_rate, 4),
            "waste_tokens": self.waste_tokens,
            "cost_usd": round(self.cost_usd, 6),
        }


@dataclass(slots=True)
class BatchingRecommendation:
    """Actionable optimization recommendation derived from trace efficiency metrics."""

    code: str
    priority: str
    title: str
    detail: str
    estimated_token_savings: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "priority": self.priority,
            "title": self.title,
            "detail": self.detail,
            "estimated_token_savings": self.estimated_token_savings,
        }


@dataclass(slots=True)
class QuotaEfficiencyReport:
    """Full quota, cache-hit, parallel-wave, and imbalance efficiency report."""

    trace_id: str
    span_count: int
    llm_span_count: int
    wave_count: int
    max_wave_concurrency: int
    total_prompt_tokens: int
    total_completion_tokens: int
    total_cached_tokens: int
    total_cache_creation_tokens: int
    prompt_cache_hit_rate: float
    unique_context_tokens: int
    context_resend_amplification: float
    uncached_resend_amplification: float
    resend_overhead_tokens: int
    waste_span_count: int
    waste_tokens: int
    waste_token_pct: float
    waste_cost_usd: float
    waste_cost_pct: float
    waste_duration_ms: float
    waste_duration_pct: float
    rate_limit_waste_tokens: int
    tool_error_waste_tokens: int
    other_error_waste_tokens: int
    total_cost_usd: float
    makespan_ms: float
    critical_path_ms: float
    sequential_work_ms: float
    makespan_speedup: float
    critical_path_speedup: float
    parallel_efficiency: float
    worker_token_gini: float
    worker_tokens: dict[str, int] = field(default_factory=dict)
    waves: list[ParallelWaveSummary] = field(default_factory=list)
    recommendations: list[BatchingRecommendation] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.total_prompt_tokens + self.total_completion_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "span_count": self.span_count,
            "llm_span_count": self.llm_span_count,
            "wave_count": self.wave_count,
            "max_wave_concurrency": self.max_wave_concurrency,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_tokens,
            "total_cached_tokens": self.total_cached_tokens,
            "total_cache_creation_tokens": self.total_cache_creation_tokens,
            "prompt_cache_hit_rate": round(self.prompt_cache_hit_rate, 4),
            "unique_context_tokens": self.unique_context_tokens,
            "context_resend_amplification": round(self.context_resend_amplification, 4),
            "uncached_resend_amplification": round(self.uncached_resend_amplification, 4),
            "resend_overhead_tokens": self.resend_overhead_tokens,
            "waste_span_count": self.waste_span_count,
            "waste_tokens": self.waste_tokens,
            "waste_token_pct": round(self.waste_token_pct, 2),
            "waste_cost_usd": round(self.waste_cost_usd, 6),
            "waste_cost_pct": round(self.waste_cost_pct, 2),
            "waste_duration_ms": round(self.waste_duration_ms, 3),
            "waste_duration_pct": round(self.waste_duration_pct, 2),
            "rate_limit_waste_tokens": self.rate_limit_waste_tokens,
            "tool_error_waste_tokens": self.tool_error_waste_tokens,
            "other_error_waste_tokens": self.other_error_waste_tokens,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "makespan_ms": round(self.makespan_ms, 3),
            "critical_path_ms": round(self.critical_path_ms, 3),
            "sequential_work_ms": round(self.sequential_work_ms, 3),
            "makespan_speedup": round(self.makespan_speedup, 4),
            "critical_path_speedup": round(self.critical_path_speedup, 4),
            "parallel_efficiency": round(self.parallel_efficiency, 4),
            "worker_token_gini": round(self.worker_token_gini, 4),
            "worker_tokens": dict(self.worker_tokens),
            "waves": [w.to_dict() for w in self.waves],
            "recommendations": [r.to_dict() for r in self.recommendations],
        }


def _is_wasted_span(span: Span) -> tuple[bool, str | None]:
    category = classify_failure(span)
    if span.status == "error" or category is not None:
        return True, category or "unknown_error"
    return False, None


def _max_concurrency(spans: Sequence[Span]) -> int:
    if not spans:
        return 0
    events: list[tuple[float, int]] = []
    for s in spans:
        if s.end_time_ms > s.start_time_ms:
            events.append((s.start_time_ms, 1))
            events.append((s.end_time_ms, -1))
    if not events:
        return 1
    # Process end events (-1) before start events (+1) at identical timestamps
    # so back-to-back sequential spans do not count as concurrent.
    events.sort(key=lambda item: (item[0], item[1]))
    active = 0
    peak = 0
    for _, delta in events:
        active += delta
        if active > peak:
            peak = active
    return max(1, peak)


def _build_parallel_waves(
    spans: Sequence[Span],
    wasted_span_ids: set[str],
) -> list[ParallelWaveSummary]:
    """Group leaf execution spans into non-overlapping parallel waves."""
    parent_ids = {s.parent_span_id for s in spans if s.parent_span_id is not None}
    leaf_spans = [s for s in spans if s.span_id not in parent_ids]
    if not leaf_spans:
        leaf_spans = list(spans)

    ordered = sorted(leaf_spans, key=lambda s: (s.start_time_ms, s.end_time_ms, s.span_id))
    groups: list[tuple[float, float, list[Span]]] = []

    for span in ordered:
        if not groups:
            groups.append((span.start_time_ms, span.end_time_ms, [span]))
            continue
        cur_start, cur_end, cur_spans = groups[-1]
        # Touching endpoints (span.start_time_ms == cur_end) start a new sequential wave
        # unless the span is zero-duration at the exact boundary.
        overlaps = (
            span.start_time_ms < cur_end
            or (span.start_time_ms == cur_end and span.end_time_ms == cur_end)
        )
        if overlaps:
            groups[-1] = (cur_start, max(cur_end, span.end_time_ms), [*cur_spans, span])
        else:
            groups.append((span.start_time_ms, span.end_time_ms, [span]))

    waves: list[ParallelWaveSummary] = []
    for idx, (start_ms, end_ms, wave_spans) in enumerate(groups, start=1):
        agents = sorted({s.agent_id for s in wave_spans if s.agent_id})
        waves.append(
            ParallelWaveSummary(
                wave_index=idx,
                start_time_ms=start_ms,
                end_time_ms=end_ms,
                duration_ms=max(0.0, end_ms - start_ms),
                max_concurrency=_max_concurrency(wave_spans),
                span_count=len(wave_spans),
                span_ids=[s.span_id for s in wave_spans],
                agent_ids=agents,
                prompt_tokens=sum(s.prompt_tokens for s in wave_spans),
                completion_tokens=sum(s.completion_tokens for s in wave_spans),
                cached_tokens=sum(extract_cached_prompt_tokens(s) for s in wave_spans),
                waste_tokens=sum(
                    s.total_tokens for s in wave_spans if s.span_id in wasted_span_ids
                ),
                cost_usd=sum(s.cost_usd for s in wave_spans),
            )
        )
    return waves


def _compute_unique_context_tokens(spans: Sequence[Span]) -> int:
    """Estimate non-amplified unique prompt tokens across per-agent LLM turn sequences."""
    llm_by_agent: dict[str, list[Span]] = defaultdict(list)
    for span in sorted(spans, key=lambda s: (s.start_time_ms, s.end_time_ms, s.span_id)):
        if span.kind == "llm" or span.prompt_tokens > 0:
            llm_by_agent[span.agent_id or "__default__"].append(span)

    unique_total = 0
    for agent_spans in llm_by_agent.values():
        prev_prompt = 0
        for idx, span in enumerate(agent_spans):
            if idx == 0:
                unique_total += span.prompt_tokens
            else:
                unique_total += max(0, span.prompt_tokens - prev_prompt)
            prev_prompt = span.prompt_tokens
    return unique_total


def _build_recommendations(
    *,
    llm_span_count: int,
    total_prompt_tokens: int,
    total_cached_tokens: int,
    prompt_cache_hit_rate: float,
    context_resend_amplification: float,
    resend_overhead_tokens: int,
    waste_token_pct: float,
    rate_limit_waste_tokens: int,
    tool_error_waste_tokens: int,
    makespan_speedup: float,
    waves: Sequence[ParallelWaveSummary],
    worker_token_gini: float,
    worker_tokens: dict[str, int],
    spans: Sequence[Span],
) -> list[BatchingRecommendation]:
    recs: list[BatchingRecommendation] = []

    if llm_span_count >= 2 and total_prompt_tokens >= 2_000 and prompt_cache_hit_rate < 0.30:
        target_cached = int(total_prompt_tokens * 0.60)
        savings = max(0, target_cached - total_cached_tokens)
        recs.append(
            BatchingRecommendation(
                code="ENABLE_PREFIX_CACHING",
                priority="high" if prompt_cache_hit_rate < 0.10 else "medium",
                title="Stabilize shared prompt prefixes for cache hits",
                detail=(
                    f"Prompt-cache hit rate is {prompt_cache_hit_rate:.1%} across {llm_span_count} "
                    "LLM calls. Pin static system/tool definitions at the prefix before variable "
                    "per-turn context."
                ),
                estimated_token_savings=savings,
            )
        )

    if context_resend_amplification >= 2.0 and resend_overhead_tokens > 0:
        recs.append(
            BatchingRecommendation(
                code="COMPACT_TURN_CONTEXT",
                priority="high" if context_resend_amplification >= 3.0 else "medium",
                title="Compact multi-turn context to cut re-send amplification",
                detail=(
                    f"Context re-send amplification is {context_resend_amplification:.2f}x "
                    f"({resend_overhead_tokens:,} re-sent prompt tokens). Summarize old tool outputs "
                    "or batch adjacent tool calls into fewer LLM turns."
                ),
                estimated_token_savings=resend_overhead_tokens // 2,
            )
        )

    if rate_limit_waste_tokens > 0:
        recs.append(
            BatchingRecommendation(
                code="STAGGER_WAVE_CONCURRENCY",
                priority="high",
                title="Pace parallel wave dispatch to eliminate 429 retry waste",
                detail=(
                    f"{rate_limit_waste_tokens:,} tokens were wasted on rate-limit (429) retries. "
                    "Cap per-wave concurrency or stagger burst launches with jittered backoff."
                ),
                estimated_token_savings=rate_limit_waste_tokens,
            )
        )

    if tool_error_waste_tokens > 0 or (waste_token_pct >= 10.0 and rate_limit_waste_tokens == 0):
        recs.append(
            BatchingRecommendation(
                code="PREVALIDATE_TOOL_BATCHES",
                priority="high" if waste_token_pct >= 20.0 else "medium",
                title="Pre-validate tool inputs before LLM retry loops",
                detail=(
                    f"Error/retry waste is {waste_token_pct:.1f}% of trace tokens "
                    f"({tool_error_waste_tokens:,} tool-error tokens). Validate schemas and "
                    "batch read-only checks deterministically before invoking LLM retries."
                ),
                estimated_token_savings=tool_error_waste_tokens,
            )
        )

    small_llm_spans = [s for s in spans if s.kind == "llm" and 0 < s.prompt_tokens < 600]
    if len(small_llm_spans) >= 4:
        recs.append(
            BatchingRecommendation(
                code="BATCH_SMALL_PROMPTS",
                priority="medium",
                title="Batch small independent LLM calls into composite waves",
                detail=(
                    f"Found {len(small_llm_spans)} small LLM calls (<600 prompt tokens each). "
                    "Coalescing independent items per prompt reduces per-turn prefix overhead."
                ),
                estimated_token_savings=sum(s.prompt_tokens for s in small_llm_spans) // 3,
            )
        )

    if len(waves) >= 3 and makespan_speedup < 1.25:
        recs.append(
            BatchingRecommendation(
                code="PARALLELIZE_INDEPENDENT_WAVES",
                priority="medium",
                title="Fan out independent sequential waves concurrently",
                detail=(
                    f"Trace ran across {len(waves)} sequential waves with only "
                    f"{makespan_speedup:.2f}x makespan speedup. Merge independent tool/subagent "
                    "steps into parallel waves."
                ),
                estimated_token_savings=0,
            )
        )

    if len(worker_tokens) >= 2 and worker_token_gini >= 0.45:
        top_worker, top_tokens = max(worker_tokens.items(), key=lambda kv: kv[1])
        recs.append(
            BatchingRecommendation(
                code="REBALANCE_WORKER_SHARDS",
                priority="medium",
                title="Rebalance token load across parallel workers",
                detail=(
                    f"Worker token Gini imbalance is {worker_token_gini:.2f}; "
                    f"worker {top_worker!r} consumed {top_tokens:,} tokens. Split large contexts "
                    "across evenly sized worker shards."
                ),
                estimated_token_savings=0,
            )
        )

    return recs


def profile_quota_efficiency(
    spans: Sequence[Span],
    trace_id: str | None = None,
) -> QuotaEfficiencyReport:
    """Profile multi-agent parallel-wave token, cache-hit, waste, and imbalance efficiency."""
    if not spans:
        raise ValueError("Cannot profile quota efficiency for an empty span list")

    target_trace_id = trace_id if trace_id is not None else spans[0].trace_id
    filtered = [s for s in spans if s.trace_id == target_trace_id]
    if not filtered:
        raise ValueError(f"No spans found for trace_id={target_trace_id!r}")

    analysis = analyze_trace(filtered, trace_id=target_trace_id)

    total_prompt = 0
    total_completion = 0
    total_cached = 0
    total_cache_create = 0
    total_cost = 0.0
    llm_span_count = 0

    wasted_span_ids: set[str] = set()
    waste_tokens = 0
    waste_cost = 0.0
    rate_limit_waste_tokens = 0
    tool_error_waste_tokens = 0
    other_error_waste_tokens = 0

    worker_tokens: dict[str, int] = defaultdict(int)
    has_named_agents = any(s.agent_id is not None for s in filtered)

    for span in filtered:
        total_prompt += span.prompt_tokens
        total_completion += span.completion_tokens
        total_cached += extract_cached_prompt_tokens(span)
        total_cache_create += extract_cache_creation_tokens(span)
        total_cost += span.cost_usd
        if span.kind == "llm":
            llm_span_count += 1

        if has_named_agents:
            if span.agent_id is not None:
                worker_tokens[span.agent_id] += span.total_tokens
        else:
            worker_tokens["unassigned"] += span.total_tokens

        is_waste, category = _is_wasted_span(span)
        if is_waste:
            wasted_span_ids.add(span.span_id)
            waste_tokens += span.total_tokens
            waste_cost += span.cost_usd
            if category == "rate_limit":
                rate_limit_waste_tokens += span.total_tokens
            elif category == "tool_error":
                tool_error_waste_tokens += span.total_tokens
            else:
                other_error_waste_tokens += span.total_tokens

    total_tokens = total_prompt + total_completion
    cache_hit_rate = total_cached / total_prompt if total_prompt > 0 else 0.0

    unique_context = _compute_unique_context_tokens(filtered)
    if unique_context > 0:
        resend_amp = total_prompt / unique_context
        uncached_prompt = max(0, total_prompt - total_cached)
        uncached_amp = uncached_prompt / unique_context
    else:
        resend_amp = 0.0
        uncached_amp = 0.0
    resend_overhead = max(0, total_prompt - unique_context)

    waste_token_pct = (waste_tokens / total_tokens * 100.0) if total_tokens > 0 else 0.0
    waste_cost_pct = (waste_cost / total_cost * 100.0) if total_cost > 0.0 else 0.0

    waves = _build_parallel_waves(filtered, wasted_span_ids)
    max_wave_concurrency = max((w.max_concurrency for w in waves), default=0)

    makespan_ms = analysis.total_wall_time_ms
    critical_path_ms = analysis.critical_path.critical_path_ms
    sequential_work_ms = sum(step.self_time_ms for step in analysis.steps)
    waste_duration_ms = sum(
        step.self_time_ms for step in analysis.steps if step.span_id in wasted_span_ids
    )
    waste_duration_pct = (
        (waste_duration_ms / sequential_work_ms * 100.0) if sequential_work_ms > 0.0 else 0.0
    )
    makespan_speedup = sequential_work_ms / makespan_ms if makespan_ms > 0.0 else 1.0
    critical_path_speedup = (
        sequential_work_ms / critical_path_ms if critical_path_ms > 0.0 else 1.0
    )
    parallel_efficiency = (
        makespan_speedup / max_wave_concurrency if max_wave_concurrency > 0 else 1.0
    )

    worker_tokens_dict = dict(sorted(worker_tokens.items()))
    worker_gini = compute_gini_coefficient(list(worker_tokens_dict.values()))

    recommendations = _build_recommendations(
        llm_span_count=llm_span_count,
        total_prompt_tokens=total_prompt,
        total_cached_tokens=total_cached,
        prompt_cache_hit_rate=cache_hit_rate,
        context_resend_amplification=resend_amp,
        resend_overhead_tokens=resend_overhead,
        waste_token_pct=waste_token_pct,
        rate_limit_waste_tokens=rate_limit_waste_tokens,
        tool_error_waste_tokens=tool_error_waste_tokens,
        makespan_speedup=makespan_speedup,
        waves=waves,
        worker_token_gini=worker_gini,
        worker_tokens=worker_tokens_dict,
        spans=filtered,
    )

    return QuotaEfficiencyReport(
        trace_id=target_trace_id,
        span_count=len(filtered),
        llm_span_count=llm_span_count,
        wave_count=len(waves),
        max_wave_concurrency=max_wave_concurrency,
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_completion,
        total_cached_tokens=total_cached,
        total_cache_creation_tokens=total_cache_create,
        prompt_cache_hit_rate=cache_hit_rate,
        unique_context_tokens=unique_context,
        context_resend_amplification=resend_amp,
        uncached_resend_amplification=uncached_amp,
        resend_overhead_tokens=resend_overhead,
        waste_span_count=len(wasted_span_ids),
        waste_tokens=waste_tokens,
        waste_token_pct=waste_token_pct,
        waste_cost_usd=waste_cost,
        waste_cost_pct=waste_cost_pct,
        waste_duration_ms=waste_duration_ms,
        waste_duration_pct=waste_duration_pct,
        rate_limit_waste_tokens=rate_limit_waste_tokens,
        tool_error_waste_tokens=tool_error_waste_tokens,
        other_error_waste_tokens=other_error_waste_tokens,
        total_cost_usd=total_cost,
        makespan_ms=makespan_ms,
        critical_path_ms=critical_path_ms,
        sequential_work_ms=sequential_work_ms,
        makespan_speedup=makespan_speedup,
        critical_path_speedup=critical_path_speedup,
        parallel_efficiency=parallel_efficiency,
        worker_token_gini=worker_gini,
        worker_tokens=worker_tokens_dict,
        waves=waves,
        recommendations=recommendations,
    )


__all__ = [
    "BatchingRecommendation",
    "ParallelWaveSummary",
    "QuotaEfficiencyReport",
    "compute_gini_coefficient",
    "extract_cache_creation_tokens",
    "extract_cached_prompt_tokens",
    "profile_quota_efficiency",
]
