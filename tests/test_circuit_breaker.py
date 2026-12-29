"""Unit tests for token, cost, retry-storm, and loop circuit-breaker analyzer."""

from __future__ import annotations

import json
import math
import unittest

from agent_tracer import (
    BreakerState,
    CircuitBreakerPolicy,
    CircuitBreakerReport,
    CircuitBreakerStateMachine,
    Span,
    analyze_trace_runaway,
    get_sample_spans,
)


def _span(
    span_id: str,
    *,
    trace_id: str = "t-cb-1",
    parent_span_id: str | None = "root",
    name: str = "worker.op",
    kind: str = "tool",
    start_ms: float = 0.0,
    end_ms: float = 100.0,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    cost_usd: float = 0.0,
    status: str = "ok",
    error_type: str | None = None,
    error_message: str | None = None,
    agent_id: str | None = "agent-1",
    attributes: dict | None = None,
) -> Span:
    return Span(
        trace_id=trace_id,
        span_id=span_id,
        parent_span_id=parent_span_id,
        name=name,
        kind=kind,
        start_time_ms=start_ms,
        end_time_ms=end_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cost_usd=cost_usd,
        status=status,
        error_type=error_type,
        error_message=error_message,
        agent_id=agent_id,
        attributes=attributes or {},
    )


class TestCircuitBreakerAnalyzer(unittest.TestCase):
    def test_healthy_trace_stays_closed(self) -> None:
        spans = get_sample_spans("healthy")
        report = analyze_trace_runaway(spans)
        self.assertIsInstance(report, CircuitBreakerReport)
        self.assertEqual(report.state, BreakerState.CLOSED)
        self.assertFalse(report.tripped)
        self.assertIsNone(report.trip_reason)
        self.assertEqual(report.findings, [])
        self.assertEqual(report.estimated_saved_tokens, 0)
        self.assertEqual(report.estimated_saved_cost_usd, 0.0)
        self.assertTrue(report.recommended_action.startswith("ALLOW"))
        # JSON round-trip succeeds cleanly
        encoded = json.dumps(report.to_dict())
        self.assertIn('"CLOSED"', encoded)

    def test_varied_tool_arguments_do_not_false_positive_as_loop(self) -> None:
        spans = [_span("root", parent_span_id=None, kind="subagent", start_ms=0, end_ms=1000)]
        for i in range(5):
            t0 = 100.0 * i
            spans.append(
                _span(
                    f"llm-{i}",
                    kind="llm",
                    name="planner.chat",
                    start_ms=t0,
                    end_ms=t0 + 40,
                    prompt_tokens=800,
                    completion_tokens=100,
                    cost_usd=0.002,
                )
            )
            spans.append(
                _span(
                    f"tool-{i}",
                    kind="tool",
                    name="search_docs",
                    start_ms=t0 + 45,
                    end_ms=t0 + 90,
                    attributes={"tool.arguments": {"query": f"topic-{i}"}},
                )
            )
        report = analyze_trace_runaway(spans)
        self.assertEqual(report.state, BreakerState.CLOSED)
        self.assertFalse(report.tripped)
        self.assertEqual(report.findings, [])

    def test_repetitive_tool_loop_trips_open_and_estimates_saved_cost(self) -> None:
        spans = [_span("root", parent_span_id=None, kind="subagent", start_ms=0, end_ms=2000)]
        for i in range(5):
            t0 = 100.0 * i
            spans.append(
                _span(
                    f"llm-{i}",
                    kind="llm",
                    name="planner.chat",
                    start_ms=t0,
                    end_ms=t0 + 40,
                    prompt_tokens=500,
                    completion_tokens=100,
                    cost_usd=0.01,
                )
            )
            spans.append(
                _span(
                    f"call-{i}",
                    kind="tool",
                    name="fetch_docs",
                    start_ms=t0 + 45,
                    end_ms=t0 + 90,
                    attributes={"url": "https://example.invalid/doc", "attempt": i + 1},
                )
            )
        # Trailing work after the 4th loop call (index 7: call-3) should be counted as post-trip savings
        report = analyze_trace_runaway(spans, CircuitBreakerPolicy(loop_repeat_threshold=4))
        self.assertEqual(report.state, BreakerState.OPEN)
        self.assertTrue(report.tripped)
        self.assertTrue(any(f.rule == "tool_loop" for f in report.findings))
        self.assertIn("fetch_docs", report.trip_reason or "")
        self.assertGreater(report.post_trip_tokens, 0)
        self.assertGreater(report.post_trip_cost_usd, 0.0)
        self.assertEqual(report.savings_basis, "observed_post_trip")
        self.assertEqual(report.estimated_saved_tokens, report.post_trip_tokens)
        self.assertAlmostEqual(report.estimated_saved_cost_usd, report.post_trip_cost_usd)

    def test_ab_ab_oscillation_trips_open(self) -> None:
        spans = [
            _span("root", parent_span_id=None, kind="subagent", start_ms=0, end_ms=1000),
            _span("l1", kind="llm", name="planner.chat", start_ms=10, end_ms=50, prompt_tokens=400, cost_usd=0.004),
            _span("t1", kind="tool", name="open_file", start_ms=60, end_ms=100, attributes={"args": {"path": "a.py"}}),
            _span("l2", kind="llm", name="planner.chat", start_ms=110, end_ms=150, prompt_tokens=400, cost_usd=0.004),
            _span("t2", kind="tool", name="close_file", start_ms=160, end_ms=200, attributes={"args": {"path": "a.py"}}),
            _span("l3", kind="llm", name="planner.chat", start_ms=210, end_ms=250, prompt_tokens=400, cost_usd=0.004),
            _span("t3", kind="tool", name="open_file", start_ms=260, end_ms=300, attributes={"args": {"path": "a.py"}}),
            _span("l4", kind="llm", name="planner.chat", start_ms=310, end_ms=350, prompt_tokens=400, cost_usd=0.004),
            _span("t4", kind="tool", name="close_file", start_ms=360, end_ms=400, attributes={"args": {"path": "a.py"}}),
        ]
        report = analyze_trace_runaway(spans)
        self.assertEqual(report.state, BreakerState.OPEN)
        self.assertTrue(report.tripped)
        osc = [f for f in report.findings if f.rule == "oscillation_cycle"]
        self.assertEqual(len(osc), 1)
        self.assertEqual(osc[0].evidence["cycles"], 2)
        self.assertEqual(osc[0].span_ids, ["t1", "t2", "t3", "t4"])
        self.assertEqual(report.savings_basis, "projected_continuation")
        self.assertGreater(report.estimated_saved_tokens, 0)

    def test_token_cost_budget_step_spike_and_burn_velocity_trip_open(self) -> None:
        # 1) Per-trace token & cost budget exceeded + step spike
        spans = [
            _span("root", parent_span_id=None, kind="subagent", start_ms=0, end_ms=2000),
            _span(
                "s1",
                kind="llm",
                name="worker.chat",
                start_ms=10,
                end_ms=500,
                prompt_tokens=600,
                completion_tokens=100,
                cost_usd=0.02,
            ),
            _span(
                "s2",
                kind="llm",
                name="worker.chat",
                start_ms=510,
                end_ms=900,
                prompt_tokens=28_000,
                completion_tokens=2_000,
                cost_usd=0.60,
            ),
            _span(
                "s3",
                kind="llm",
                name="worker.chat",
                start_ms=910,
                end_ms=1200,
                prompt_tokens=1_000,
                completion_tokens=200,
                cost_usd=0.03,
            ),
        ]
        policy = CircuitBreakerPolicy(
            max_trace_tokens=20_000,
            max_trace_cost_usd=0.50,
            max_step_tokens=25_000,
            max_step_cost_usd=0.40,
            max_token_burn_rate_per_sec=15_000.0,
        )
        report = analyze_trace_runaway(spans, policy)
        self.assertEqual(report.state, BreakerState.OPEN)
        rules = {f.rule for f in report.findings}
        self.assertIn("step_token_spike", rules)
        self.assertIn("step_cost_spike", rules)
        self.assertIn("token_budget_exceeded", rules)
        self.assertIn("cost_budget_exceeded", rules)
        self.assertIn("token_burn_velocity", rules)
        self.assertEqual(report.post_trip_tokens, 1_200)
        self.assertAlmostEqual(report.post_trip_cost_usd, 0.03)

    def test_loop_storm_sample_trips_open_on_loop_429_and_spike(self) -> None:
        report = analyze_trace_runaway(get_sample_spans("loop_storm"))
        self.assertEqual(report.state, BreakerState.OPEN)
        rules = {f.rule for f in report.findings}
        self.assertIn("tool_loop", rules)
        self.assertIn("rate_limit_retry_storm", rules)
        self.assertIn("step_token_spike", rules)

    def test_429_retry_storm_and_window_boundary(self) -> None:
        storm_spans = [
            _span("r", parent_span_id=None, kind="subagent", start_ms=0, end_ms=5000),
            _span(
                "e1",
                kind="llm",
                name="model_a",
                start_ms=100,
                end_ms=200,
                status="error",
                error_type="RateLimitError",
                error_message="429 Too Many Requests",
                prompt_tokens=1000,
                cost_usd=0.01,
            ),
            _span(
                "e2",
                kind="tool",
                name="api_b",
                start_ms=1000,
                end_ms=1100,
                status="error",
                attributes={"http.status_code": 429},
            ),
            _span(
                "e3",
                kind="llm",
                name="model_c",
                start_ms=2000,
                end_ms=2100,
                status="error",
                error_message="quota exceeded",
                prompt_tokens=1000,
                cost_usd=0.01,
            ),
            _span(
                "after",
                kind="llm",
                name="model_c",
                start_ms=2200,
                end_ms=2500,
                prompt_tokens=500,
                cost_usd=0.005,
            ),
        ]
        report = analyze_trace_runaway(
            storm_spans,
            CircuitBreakerPolicy(rate_limit_storm_threshold=3, retry_window_ms=5_000.0),
        )
        self.assertEqual(report.state, BreakerState.OPEN)
        rl_findings = [f for f in report.findings if f.rule == "rate_limit_retry_storm"]
        self.assertEqual(len(rl_findings), 1)
        self.assertEqual(rl_findings[0].span_ids, ["e1", "e2", "e3"])
        self.assertEqual(report.metrics["rate_limit_error_count"], 3)
        self.assertEqual(report.post_trip_tokens, 500)

        # Spread outside retry_window_ms -> no storm
        spread_spans = [
            _span("r", parent_span_id=None, kind="subagent", start_ms=0, end_ms=100_000),
            _span("e1", start_ms=0, end_ms=50, status="error", error_type="HTTP429"),
            _span("e2", start_ms=10_000, end_ms=10_050, status="error", error_type="HTTP429"),
            _span("e3", start_ms=20_000, end_ms=20_050, status="error", error_type="HTTP429"),
        ]
        spread_report = analyze_trace_runaway(
            spread_spans,
            CircuitBreakerPolicy(retry_window_ms=5_000.0, rate_limit_storm_threshold=3),
        )
        self.assertEqual(spread_report.state, BreakerState.CLOSED)
        self.assertFalse(spread_report.tripped)

    def test_fanout_and_recursion_depth_detection(self) -> None:
        # Excessive fan-out
        fanout_spans = [_span("root", parent_span_id=None, kind="subagent", start_ms=0, end_ms=500)]
        for i in range(6):
            fanout_spans.append(
                _span(
                    f"child-{i}",
                    parent_span_id="root",
                    name=f"worker_{i}",
                    kind="subagent",
                    start_ms=10.0 + i,
                    end_ms=100.0 + i,
                )
            )
        fanout_report = analyze_trace_runaway(
            fanout_spans, CircuitBreakerPolicy(max_fanout=4)
        )
        self.assertEqual(fanout_report.state, BreakerState.OPEN)
        self.assertTrue(any(f.rule == "excessive_fanout" for f in fanout_report.findings))
        self.assertEqual(fanout_report.metrics["max_fanout"], 6)

        # Excessive recursion depth
        depth_spans = [
            _span("n0", parent_span_id=None, kind="subagent", start_ms=0, end_ms=1000)
        ]
        for d in range(1, 6):
            depth_spans.append(
                _span(
                    f"n{d}",
                    parent_span_id=f"n{d - 1}",
                    name=f"sub_{d}",
                    kind="subagent",
                    start_ms=float(d * 10),
                    end_ms=float(1000 - d * 10),
                )
            )
        depth_report = analyze_trace_runaway(
            depth_spans, CircuitBreakerPolicy(max_recursion_depth=3)
        )
        self.assertEqual(depth_report.state, BreakerState.OPEN)
        self.assertTrue(
            any(f.rule == "excessive_recursion_depth" for f in depth_report.findings)
        )
        self.assertEqual(depth_report.metrics["max_depth"], 5)

    def test_state_machine_cooldown_half_open_and_recovery_to_closed(self) -> None:
        policy = CircuitBreakerPolicy(
            loop_repeat_threshold=3,
            cooldown_ms=10_000.0,
            recovery_success_threshold=2,
        )
        breaker = CircuitBreakerStateMachine(policy=policy)
        self.assertEqual(breaker.state, BreakerState.CLOSED)
        self.assertTrue(breaker.can_execute(1000.0))

        # 1) Runaway trace trips CLOSED -> OPEN
        bad_spans = [
            _span("r", parent_span_id=None, kind="subagent", start_ms=1000, end_ms=1500),
            _span("t1", name="loop_tool", start_ms=1100, end_ms=1150),
            _span("t2", name="loop_tool", start_ms=1200, end_ms=1250),
            _span("t3", name="loop_tool", start_ms=1300, end_ms=1350),
        ]
        r1 = breaker.evaluate(bad_spans, now_ms=1500.0)
        self.assertEqual(r1.state, BreakerState.OPEN)
        self.assertEqual(breaker.state, BreakerState.OPEN)
        self.assertAlmostEqual(breaker.cooldown_until_ms or 0.0, 11_500.0)

        # 2) Before cooldown expires, stays OPEN and blocks execution
        self.assertFalse(breaker.can_execute(11_499.0))
        healthy_spans = [
            _span("hr", trace_id="t-probe", parent_span_id=None, kind="subagent", start_ms=5000, end_ms=5200),
            _span("hl", trace_id="t-probe", name="ok.chat", kind="llm", start_ms=5020, end_ms=5180, prompt_tokens=300),
        ]
        r_blocked = breaker.evaluate(healthy_spans, now_ms=6000.0)
        self.assertEqual(r_blocked.state, BreakerState.OPEN)
        self.assertTrue(r_blocked.tripped)

        # 3) At cooldown expiry, transitions OPEN -> HALF_OPEN
        self.assertTrue(breaker.can_execute(11_500.0))
        self.assertEqual(breaker.state, BreakerState.HALF_OPEN)

        # 4) Failed probe during HALF_OPEN re-opens circuit
        r_fail_probe = breaker.evaluate(bad_spans, now_ms=11_600.0)
        self.assertEqual(r_fail_probe.state, BreakerState.OPEN)
        self.assertAlmostEqual(breaker.cooldown_until_ms or 0.0, 21_600.0)

        # 5) Wait out second cooldown -> HALF_OPEN, then 2 healthy probes -> CLOSED
        r_probe_1 = breaker.evaluate(healthy_spans, now_ms=21_600.0)
        self.assertEqual(r_probe_1.state, BreakerState.HALF_OPEN)
        self.assertFalse(r_probe_1.tripped)
        self.assertEqual(breaker.consecutive_probe_successes, 1)

        r_probe_2 = breaker.evaluate(healthy_spans, now_ms=22_000.0)
        self.assertEqual(r_probe_2.state, BreakerState.CLOSED)
        self.assertFalse(r_probe_2.tripped)
        self.assertIsNone(breaker.trip_reason)
        self.assertEqual(
            [t.to_state for t in breaker.transition_history],
            [
                BreakerState.OPEN,
                BreakerState.HALF_OPEN,
                BreakerState.OPEN,
                BreakerState.HALF_OPEN,
                BreakerState.CLOSED,
            ],
        )

    def test_malformed_and_empty_trace_edge_cases(self) -> None:
        # Empty / invalid span inputs
        for bad_input in ([], "not-spans", None, [123], [{"trace_id": "t"}]):
            with self.assertRaises(ValueError):
                analyze_trace_runaway(bad_input)  # type: ignore[arg-type]

        # Missing trace_id or blank trace_id
        healthy = get_sample_spans("healthy")
        with self.assertRaises(ValueError):
            analyze_trace_runaway(healthy, trace_id="nonexistent")
        with self.assertRaises(ValueError):
            analyze_trace_runaway(healthy, trace_id="  ")

        # Invalid policy thresholds (bool, NaN, Inf, out-of-range)
        with self.assertRaises(ValueError):
            CircuitBreakerPolicy(loop_repeat_threshold=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            CircuitBreakerPolicy(loop_repeat_threshold=1)
        with self.assertRaises(ValueError):
            CircuitBreakerPolicy(max_trace_cost_usd=math.nan)
        with self.assertRaises(ValueError):
            CircuitBreakerPolicy(cooldown_ms=-1.0)

        # Invalid breaker clock values
        breaker = CircuitBreakerStateMachine()
        for bad_ts in (True, math.nan, math.inf):
            with self.assertRaises(ValueError):
                breaker.can_execute(bad_ts)  # type: ignore[arg-type]

        # Zero-duration spans + unhashable/custom attrs + parent cycle do not crash
        custom_obj = object()
        cyclic_spans = [
            _span(
                "a",
                parent_span_id="b",
                kind="subagent",
                start_ms=100.0,
                end_ms=100.0,
                attributes={"args": {"tags": {"x", "y"}, "obj": custom_obj}},
            ),
            _span(
                "b",
                parent_span_id="a",
                kind="subagent",
                start_ms=100.0,
                end_ms=100.0,
                prompt_tokens=100,
                cost_usd=0.001,
            ),
        ]
        cyc_report = analyze_trace_runaway(cyclic_spans)
        self.assertEqual(cyc_report.state, BreakerState.OPEN)
        self.assertTrue(any(f.rule == "parent_cycle" for f in cyc_report.findings))


if __name__ == "__main__":
    unittest.main()
