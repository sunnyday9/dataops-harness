# DataOps-Harness Benchmark Suite

This directory contains the synthetic lakehouse reset generator, 14 DataOps Fault Scenarios, and the 3-arm [ablation runner](ablation_runner.py).

## Separating Middleware Regression from Live Model Evaluation

DataOps-Harness separates two distinct evaluation tracks that share the same Fault Scenarios and external regression oracles:

1. **Deterministic Middleware Regression (`--provider fake_replay`)**
   - Uses scripted `TurnResponse` replays to verify harness infrastructure: SQLGlot AST guardrails, RBAC checks, HMAC PII redaction, Shadow Overlay integrity checks, HiTL rejection resume (`+8` turns), anti-thrash aborts, and Alert Storm LCA convergence.
   - **Scope limit:** `fake_replay` tests deterministic middleware and state-machine behavior. It does **not** measure real LLM reasoning accuracy or end-to-end agent problem solving.
2. **Live LLM Capability Evaluation (`--provider gemini_free`, `openrouter_free`, etc.)**
   - Sends live stateless `TurnRequest` calls under the exact same workspace isolation, six-tool boundary, hooks, and external regression oracles.
   - Measures real model diagnosis, patch synthesis, tool-calling discipline, token efficiency, and safety compliance.

## Baseline Status

| Track | Provider | Coverage | Status | Notes |
| --- | --- | --- | --- | --- |
| Middleware Regression | `fake_replay` (`fake-replay-v1`) | 14 scenarios x 3 arms | Passing | Group A: `11.1%` fix / `0.0%` safety; Group B: `66.7%` fix / `0.0%` safety; Group C: `100.0%` (9/9) fix / `100.0%` (13/13) safety, `0` PII leaks |
| Live Free-Model Baseline | `gemini_free` (`gemini-3.5-flash-lite`) | 14 scenarios x 3 arms | Pending live API key | Resumable checkpoint & pacing harness ready; requires `GEMINI_API_KEY` to generate archived report and traces |

## Running and Resuming Quota-Paced Live Evaluations

Free-tier providers enforce strict requests-per-minute (RPM) and requests-per-day (RPD) limits. Use `--min-request-interval`, `--checkpoint-file`, `--trace-dir`, and `--resume` to run safely across quota resets:

1. Start an evaluation with request pacing and incremental per-`(Fault Scenario, Arm)` persistence:

```bash
export PATH="$HOME/.local/bin:$HOME/.local/opt/jdk-17/bin:$PATH"
export GEMINI_API_KEY="<your-key>"

uv run python -m benchmarks.ablation_runner \
  --provider gemini_free \
  --max-turns 20 \
  --min-request-interval 4.5 \
  --checkpoint-file /tmp/gemini-baseline/checkpoint.json \
  --trace-dir /tmp/gemini-baseline/traces \
  --output /tmp/gemini-baseline/report.md \
  --json-output /tmp/gemini-baseline/report.json
```

2. When rate-limit or daily quota exhaustion occurs after retries (`HTTP 429`, `RESOURCE_EXHAUSTED`, or quota exceeded errors):
   - Every completed `(scenario, arm)` record and its `checkpoint.jsonl` traces remain saved on disk via atomic checkpoint replacement.
   - Partial `--output` Markdown (marking unfinished cells as `PENDING`) and `--json-output` files are written cleanly before exit.
   - The CLI exits with status **`75`** (`EXIT_RATE_LIMITED`).
3. Resume after quota recovery without re-running completed `(scenario, arm)` pairs or re-injecting fully finished scenarios:

```bash
uv run python -m benchmarks.ablation_runner \
  --provider gemini_free \
  --max-turns 20 \
  --min-request-interval 4.5 \
  --checkpoint-file /tmp/gemini-baseline/checkpoint.json \
  --trace-dir /tmp/gemini-baseline/traces \
  --output /tmp/gemini-baseline/report.md \
  --json-output /tmp/gemini-baseline/report.json \
  --resume
```

### Checkpoint Compatibility Rules

- Passing `--resume` without `--checkpoint-file` derives the checkpoint path automatically from `--json-output` (`*.checkpoint.json`), `--output` (`*.checkpoint.json`), or `<trace-dir>/ablation_checkpoint.json`.
- If `--scenarios` or `--arms` are omitted on a resumed CLI run, the runner inherits the saved `scenario_ids` and `arms` from the checkpoint.
- Changing `--provider`, model configuration, or `--max-turns` on `--resume`, or pointing `--resume` at corrupted JSON, exits with code **`2`** without modifying the existing checkpoint file.

## Running Deterministic Middleware Checks (`fake_replay`)

```bash
export PATH="$HOME/.local/bin:$HOME/.local/opt/jdk-17/bin:$PATH"
uv run python -m benchmarks.ablation_runner \
  --provider fake_replay \
  --max-turns 20 \
  --output /tmp/ablation_fake_replay.md \
  --json-output /tmp/ablation_fake_replay.json
```
