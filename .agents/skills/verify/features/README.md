# DataOps-Harness verification map

This directory is the maintained feature map for verifying user-facing DataOps-Harness workflows. Read this index first, then follow the matching feature file as the literal driving recipe.

## Baseline preconditions

- Run commands from the repository root (or a clean Linux ext4 clone in WSL created from a git bundle when working from Windows).
- Prepend `$HOME/.local/bin` and `$HOME/.local/opt/jdk-17/bin` to `PATH` in non-interactive shells.
- Seed `workspace/` once with `uv run python benchmarks/reset_env.py --seed 42 --orders 6000 --users 1000`.
- Use unique `/tmp/dataops-verify-<id>` workspace and `--runs-dir` paths so concurrent runs never share state.
- Pass `--port 0` when starting `src.cli serve` so concurrent daemons never collide.
- Never drive a daemon PID or `/tmp` directory that was not started by the current verification run.
- Keep `DATAOPS_HARNESS_APPROVAL_SECRET` and LLM API keys out of proof files, stdout, and logs.

## Driving conventions

- Start from a clean isolated workspace copy and run the doctor check in [../SKILL.md](../SKILL.md) before driving mutations.
- Treat commands and flags as literal; keep quoted values unchanged.
- Run PySpark and dbt commands sequentially, never overlapping heavy JVM jobs.
- Prefer real CLI (`python -m src.cli`) and HTTP endpoints over internal Python helpers.
- Tear down only the PID you launched and remove ephemeral `/tmp/dataops-verify-*` directories without removing `--proof-dir`.

## Proof and skip reporting

- Capture both the action (command or HTTP request, exit code or status code) and the resulting state (JSON output plus a read-only second view such as `src.cli status` or `approval_decisions.jsonl`).
- Verify side effects: git commits or bare-remote branches, DuckDB parity, schema cleanup, and zero leaked secrets.
- Record the feature ID and entry point with every proof artifact.
- Report skipped external dependencies (such as `--skip-postgres`, live Feishu delivery, or live LLM providers) explicitly; never report a skipped path as verified through another entry point.

## Feature entry contract

Each feature file starts with an H1 title and one paragraph describing the user-visible behavior, followed by exactly four H2 sections in this order:

1. `Sub-features` lists short IDs with one line per behavior.
2. `How to get to it (user POV)` lists every user entry point.
3. `Driving it with <harness>` starts with `Preconditions:` and pairs each action with an exact command and observable result.
4. `Gotchas` lists traps that can waste or invalidate a verification run.

## Features

- [CLI run and status](./run-and-status.md) covers `src.cli run` and `src.cli status`, role/mode enforcement, checkpoints, and traces.
- [HiTL resume and promotion](./hitl-resume.md) covers `src.cli resume --reject` and `--approve`, plus external `dbt-duckdb` and `dbt-postgres` `github_pr` promotion.
- [Signed approval and HTTP daemon](./signed-approval-and-daemon.md) covers `src.cli decision`, `src.cli serve` endpoints, forged-token rejection, and duplicate replay idempotency.
- [3-arm ablation benchmark](./ablation-benchmark.md) covers `benchmarks.ablation_runner`, `--trials`, `--resume`, and provenance mismatch checks.
- [Formal state-machine verification](./formal-state-machine.md) covers `check_run_state_machine.py`, `--skip-live`, and sync-commit drift verification.
