# Agent Tracer

Zero-dependency **Python `>=3.11`** OpenTelemetry-compatible **Agent Trace Visualizer & Diagnostics Engine** + stdio MCP server.

**Live Static Waterfall Preview (Real `τ-bench retail` Live-LLM Traces):** [https://cj-dev-code.github.io/agent-tracer/](https://cj-dev-code.github.io/agent-tracer/)
*(Includes real paired `gemini-3.5-flash-lite` `TASKS_TEST[1]` Baseline failure vs. Guarded `auth_gate` recovery spans in `data/tau_bench_retail_traces.jsonl`.)*

> **Positioning Note:** `agent-tracer` is an **offline / CI OTel JSONL diagnostics and waterfall generator**, not a live OTLP collector daemon replacement. Export traces from CI or production logs as JSONL and inspect critical-path latency, retry storms, and token attribution locally or in GitHub Actions.

## Quickstart (`uvx` / Zero Install)

```bash
# Generate interactive HTML waterfall from bundled or exported JSONL traces
uvx --from git+https://github.com/cj-dev-code/agent-tracer agent-tracer waterfall \
  --input data/customer_agent_traces.jsonl --output reports/waterfall_demo.html

# Print critical-path & failure taxonomy JSON summary
uvx --from git+https://github.com/cj-dev-code/agent-tracer agent-tracer analyze \
  --input data/customer_agent_traces.jsonl --json
```

## Features

- **Zero External Dependencies (`Python >=3.11`):** Pure Python stdlib — runs on standard `3.11–3.14` developer laptops and CI runners.
- **OTel-Compatible JSONL Span Ingestion (`schema.py`):** Parses flat or OTel-nested spans (`trace_id`, `span_id`, `parent_span_id`, `kind`, timestamps, tokens, USD cost, error metadata).
- **Critical-Path DAG & Anomaly Detection (`analyzer.py`, `anomalies.py`):** Computes critical-path latency, token/cost attribution, failure taxonomy (`rate_limit`, `timeout`, `context_overflow`, `tool_error`), infinite tool loops, and retry storms.
- **CSP-Hardened Interactive HTML Waterfall (`waterfall.py`):** Self-contained standalone timeline viewer.
- **GitHub Actions CI Workflow:** See [`.github/workflows/trace-audit-example.yml`](.github/workflows/trace-audit-example.yml).
- **Stdio MCP Server:** `uvx --from git+https://github.com/cj-dev-code/agent-tracer agent-tracer-mcp`.

## Run Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
