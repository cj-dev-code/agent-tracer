"""Bundled multi-agent OpenTelemetry-style trace fixtures."""

from __future__ import annotations

from agent_tracer.schema import Span, spans_to_jsonl

_BASE_MS = 1_760_000_000_000.0


def _healthy_spans() -> list[Span]:
    t = "trace-healthy-001"
    b = _BASE_MS
    return [
        Span(
            trace_id=t,
            span_id="sp-root",
            parent_span_id=None,
            name="coordinator.run",
            kind="subagent",
            start_time_ms=b + 0,
            end_time_ms=b + 3_200,
            agent_id="coordinator",
            status="ok",
        ),
        Span(
            trace_id=t,
            span_id="sp-plan-llm",
            parent_span_id="sp-root",
            name="planner.chat",
            kind="llm",
            start_time_ms=b + 40,
            end_time_ms=b + 780,
            prompt_tokens=1_250,
            completion_tokens=220,
            cost_usd=0.0042,
            agent_id="coordinator",
            model="gemini-2.5-pro",
        ),
        Span(
            trace_id=t,
            span_id="sp-rag",
            parent_span_id="sp-root",
            name="vector_kb.retrieve",
            kind="retrieval",
            start_time_ms=b + 840,
            end_time_ms=b + 1_150,
            agent_id="retriever",
        ),
        Span(
            trace_id=t,
            span_id="sp-research-sub",
            parent_span_id="sp-root",
            name="code_analyst.run",
            kind="subagent",
            start_time_ms=b + 820,
            end_time_ms=b + 2_300,
            agent_id="code_analyst",
        ),
        Span(
            trace_id=t,
            span_id="sp-tool-read",
            parent_span_id="sp-research-sub",
            name="read_file",
            kind="tool",
            start_time_ms=b + 850,
            end_time_ms=b + 1_120,
            agent_id="code_analyst",
        ),
        Span(
            trace_id=t,
            span_id="sp-analyst-llm",
            parent_span_id="sp-research-sub",
            name="code_analyst.chat",
            kind="llm",
            start_time_ms=b + 1_140,
            end_time_ms=b + 2_260,
            prompt_tokens=2_100,
            completion_tokens=480,
            cost_usd=0.0081,
            agent_id="code_analyst",
            model="gemini-2.5-flash",
        ),
        Span(
            trace_id=t,
            span_id="sp-synth-llm",
            parent_span_id="sp-root",
            name="synthesizer.chat",
            kind="llm",
            start_time_ms=b + 2_330,
            end_time_ms=b + 3_160,
            prompt_tokens=2_600,
            completion_tokens=640,
            cost_usd=0.0105,
            agent_id="coordinator",
            model="gemini-2.5-pro",
        ),
    ]


def _loop_storm_spans() -> list[Span]:
    t = "trace-loop-storm-002"
    b = _BASE_MS + 10_000.0
    spans: list[Span] = [
        Span(
            trace_id=t,
            span_id="ls-root",
            parent_span_id=None,
            name="research_agent.run",
            kind="subagent",
            start_time_ms=b + 0,
            end_time_ms=b + 8_900,
            agent_id="research_agent",
            status="error",
            error_type="LoopExceededError",
            error_message="Aborted after repeated tool calls and 429 retries",
        ),
        Span(
            trace_id=t,
            span_id="ls-llm-1",
            parent_span_id="ls-root",
            name="planner.chat",
            kind="llm",
            start_time_ms=b + 50,
            end_time_ms=b + 520,
            prompt_tokens=1_400,
            completion_tokens=180,
            cost_usd=0.0044,
            agent_id="research_agent",
            model="gemini-2.5-pro",
        ),
    ]
    # 5 consecutive infinite tool loop calls to fetch_docs
    for idx in range(5):
        start = b + 550 + idx * 420
        spans.append(
            Span(
                trace_id=t,
                span_id=f"ls-loop-{idx+1}",
                parent_span_id="ls-root",
                name="fetch_docs",
                kind="tool",
                start_time_ms=start,
                end_time_ms=start + 380,
                agent_id="research_agent",
                attributes={"url": "https://docs.example.invalid/api", "attempt": idx + 1},
            )
        )
    # 4 rate-limit retry storm errors on external_api_call
    for idx in range(4):
        start = b + 2_800 + idx * 650
        spans.append(
            Span(
                trace_id=t,
                span_id=f"ls-retry-{idx+1}",
                parent_span_id="ls-root",
                name="external_api_call",
                kind="tool",
                start_time_ms=start,
                end_time_ms=start + 510,
                status="error",
                error_type="HTTP429",
                error_message="429 Too Many Requests: rate limit exceeded",
                agent_id="research_agent",
            )
        )
    # Normal LLM turn + huge context token spike LLM turn
    spans.append(
        Span(
            trace_id=t,
            span_id="ls-llm-2",
            parent_span_id="ls-root",
            name="planner.chat",
            kind="llm",
            start_time_ms=b + 5_600,
            end_time_ms=b + 6_250,
            prompt_tokens=1_850,
            completion_tokens=210,
            cost_usd=0.0056,
            agent_id="research_agent",
            model="gemini-2.5-pro",
        )
    )
    spans.append(
        Span(
            trace_id=t,
            span_id="ls-llm-spike",
            parent_span_id="ls-root",
            name="planner.chat",
            kind="llm",
            start_time_ms=b + 6_300,
            end_time_ms=b + 8_820,
            prompt_tokens=19_200,
            completion_tokens=920,
            cost_usd=0.0540,
            agent_id="research_agent",
            model="gemini-2.5-pro",
        )
    )
    return spans


def _timeout_cascade_spans() -> list[Span]:
    t = "trace-timeout-cascade-003"
    b = _BASE_MS + 25_000.0
    return [
        Span(
            trace_id=t,
            span_id="tc-root",
            parent_span_id=None,
            name="orchestrator.run",
            kind="subagent",
            start_time_ms=b + 0,
            end_time_ms=b + 6_400,
            status="error",
            error_type="TimeoutError",
            error_message="Subagent workflow timed out waiting for downstream DB",
            agent_id="orchestrator",
        ),
        Span(
            trace_id=t,
            span_id="tc-plan",
            parent_span_id="tc-root",
            name="orchestrator.chat",
            kind="llm",
            start_time_ms=b + 30,
            end_time_ms=b + 690,
            prompt_tokens=1_600,
            completion_tokens=260,
            cost_usd=0.0052,
            agent_id="orchestrator",
            model="gemini-2.5-flash",
        ),
        Span(
            trace_id=t,
            span_id="tc-sub-db",
            parent_span_id="tc-root",
            name="sql_worker.run",
            kind="subagent",
            start_time_ms=b + 720,
            end_time_ms=b + 5_850,
            status="error",
            error_type="DeadlineExceeded",
            error_message="504 Gateway Timeout during query execution",
            agent_id="sql_worker",
        ),
        Span(
            trace_id=t,
            span_id="tc-tool-sql",
            parent_span_id="tc-sub-db",
            name="execute_sql",
            kind="tool",
            start_time_ms=b + 780,
            end_time_ms=b + 5_800,
            status="error",
            error_type="TimeoutError",
            error_message="Query timed out after 5000ms",
            agent_id="sql_worker",
        ),
        Span(
            trace_id=t,
            span_id="tc-orphan",
            parent_span_id="missing-parent-999",
            name="telemetry.flush",
            kind="tool",
            start_time_ms=b + 5_900,
            end_time_ms=b + 6_350,
            status="error",
            error_type="ConnectionError",
            error_message="503 Service Unavailable: connection refused",
            agent_id="telemetry",
        ),
    ]


_SAMPLE_BUILDERS = {
    "healthy": _healthy_spans,
    "loop_storm": _loop_storm_spans,
    "timeout_cascade": _timeout_cascade_spans,
}


def get_sample_names() -> list[str]:
    """Return available bundled sample fixture names."""
    return list(_SAMPLE_BUILDERS.keys())


def get_sample_spans(name: str) -> list[Span]:
    """Return a fresh list of Spans for a named bundled fixture."""
    key = name.strip().lower()
    if key not in _SAMPLE_BUILDERS:
        raise ValueError(
            f"Unknown sample {name!r}; expected one of {get_sample_names()}"
        )
    return _SAMPLE_BUILDERS[key]()


def get_sample_jsonl(name: str) -> str:
    """Return JSONL string for a named bundled fixture."""
    return spans_to_jsonl(get_sample_spans(name))
