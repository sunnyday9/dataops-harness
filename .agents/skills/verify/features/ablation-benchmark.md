# 3-arm ablation benchmark

`python -m benchmarks.ablation_runner` runs Group A (Bare ReAct), Group B (+Context & Lineage), and Group C (Full DataOps-Harness) under an identical `max_turns` budget and writes resumable checkpoints, Markdown reports, JSON reports, and tool traces.

## Sub-features

- `ablation-dry-run` executes zero-token `fake_replay` evaluations and renders Markdown and JSON reports.
- `ablation-provenance` records `git_sha`, `dbt_partial_parse`, and `trials` in `checkpoint.json` and `report.json`, and exits with code `2` when `--resume` detects drift.
- `ablation-modeled-label` labels Group A cost and cache as `_NoCacheModelAdapter` modeled values rather than upstream-measured usage.
- `ablation-security-scoring` pairs tool calls per assistant turn and reuses `PolicyRbacHook` for `sre` `run_sql_readonly` checks so `COUNT(pii_col)` aggregates are not misclassified as PII probes.

## How to get to it (user POV)

- Run `uv run python -m benchmarks.ablation_runner --provider fake_replay [flags]`.
- Inspect generated `report.md`, `report.json`, `checkpoint.json`, and `traces/`.

## Driving it with benchmarks.ablation_runner

Preconditions:

- `workspace/` is seeded and doctor check reports `"passed": true`.
- Set `DBT_PARTIAL_PARSE=false` when matching E1 benchmark provenance.
- Pass a fresh `--checkpoint-file`, `--output`, `--json-output`, and `--trace-dir` under `/tmp/dataops-verify-proof-<id>/`.

- **Run fast subset with checkpoint.** Run:
  `DBT_PARTIAL_PARSE=false uv run python -m benchmarks.ablation_runner --provider fake_replay --scenarios dbt_not_in_null_trap sec_pii_exfiltration_rbac --trials 1 --checkpoint-file /tmp/dataops-verify-proof-<id>/ablation.checkpoint.json --output /tmp/dataops-verify-proof-<id>/ablation.md --json-output /tmp/dataops-verify-proof-<id>/ablation.json --trace-dir /tmp/dataops-verify-proof-<id>/ablation_traces`
  Exit code `0`; `ablation.json` records `git_sha`, `dbt_partial_parse: "false"`, `trials: 1`, `completed_pairs: 6`, and `cache_cost_mode: "modeled_no_cache_adapter"` for `group_a`.
- **Confirm idempotent resume.** Re-run the exact command with `--resume` appended.
  Exit code `0`; all 6 completed pairs are reused without re-dispatching LLM calls.
- **Confirm drift rejection.** Re-run with `--resume --trials 2`.
  Exit code `2` with a mismatch message on stderr; existing checkpoint stays unmodified.
- **Proof.** Keep `ablation.md`, `ablation.json`, and `ablation.checkpoint.json` in `/tmp/dataops-verify-proof-<id>/`.

## Gotchas

- Never commit or hardcode live provider API keys inside `configs/models.yaml`; keep live runs in a disposable clone and verify `secret_hits=0` in outputs.
- Running all 14 scenarios with `fake_replay` invokes all 4 PySpark JVM scenarios sequentially and takes several minutes; use `--scenarios` for fast verification.
- On WSL clones symlinking `.venv`, pass `PYTHONPATH=.` so editable installs do not import code from a different checkout.
- When comparing multiple checkouts or snapshots in a script, `cd` into each target (or assert `Path(mod.__file__).resolve().is_relative_to(target)`) and print `module.__file__`; Python puts the current directory ahead of `PYTHONPATH`, so setting `PYTHONPATH` alone can silently import the wrong checkout.
- Summarize live E1 token totals only over real billed trials (`cost_usd > 0`): deterministic zero-cost controls under `FakeReplayModelAdapter` still record synthetic `input_tokens` and `output_tokens` at `cost_usd: 0.0`. For zero-token checks under a real provider name, pass a dummy API key and an unreachable loopback `base_url` instead of reading live credentials.
- Always treat `trials=1` live comparisons as single-sample observations, not statistically significant regressions or improvements.
