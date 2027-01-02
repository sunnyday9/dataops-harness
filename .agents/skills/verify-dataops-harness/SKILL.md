---
name: verify-dataops-harness
description: Run end-to-end verification of DataOps-Harness in an isolated /tmp sandbox by checking prerequisites, driving real CLI status and resume HiTL flows, running formal and ablation checks, capturing durable proof artifacts, and cleaning up ephemeral state without deleting evidence. Use when verifying the repository or a release end-to-end.
---

# Verify DataOps-Harness End-to-End

Launch an isolated temporary sandbox clone of `workspace/`, verify runtime health, drive real CLI `status` and `resume` (`--reject` -> `--approve`) lifecycles, run formal state-machine verification and the 3-arm ablation benchmark, exercise external `dbt-duckdb` and `dbt-postgres` repositories end-to-end, drive `src.cli serve` against a local Feishu emulator (`pause_approve_replay` via `github_pr` and `pause_reject_replay`), exercise `RemoteSparkShadowBackend` fake-transport lifecycle (`success_lifecycle` and `timeout_cancel_teardown`), run optional live `ClickHouseShadowBackend` verification when `DATAOPS_CLICKHOUSE_URL` is set (`cost_guard_precheck` and `shadow_lifecycle_teardown`), persist 9 durable proof artifacts, and remove all ephemeral sandbox files while leaving evidence intact.

## Mapped Features

See [feature-map.md](feature-map.md) for user-POV commands, assertions, and durable proof artifacts across all 11 verified capabilities:
1. Environment & Lakehouse Doctor (`doctor.json`)
2. Fix Mode + StopGate Shadow Overlay + `src.cli status` (`AWAITING_APPROVAL`)
3. `src.cli resume --reject --reason` (`rejection_count=1`, `max_turns=28`; returns `RUNNING` when `loop is None` in legacy/no-execute mode, then in-process `HarnessLoop.resume` re-verifies in `drive_cli_lifecycle`)
4. `src.cli resume --approve` (`RESOLVED`, `promotion_mode="local_replay"`, post-commit dbt & GMV parity -> `cli_lifecycle.json`)
5. Formal Run State Machine Verification (`formal_check.json`)
6. 3-Arm Ablation Benchmark (`ablation_report.md`)
7. External `dbt-duckdb` & `dbt-postgres` CLI `run`/`resume` + `github_pr` (`external_e2e.json`)
8. Approval Daemon (`src.cli serve` + Local Feishu Emulator `pause_approve_replay` / `pause_reject_replay`) (`approval_daemon.json`)
9. Remote Spark (`RemoteSparkShadowBackend` Fake Transport `success_lifecycle` / `timeout_cancel_teardown`) (`remote_spark_e2e.json`)
10. Optional ClickHouse Shadow Backend (`ClickHouseShadowBackend` `cost_guard_precheck` / `shadow_lifecycle_teardown` when `DATAOPS_CLICKHOUSE_URL` is set) (`clickhouse_e2e.json`)
11. Ephemeral `/tmp/dataops-verify-*` Cleanup & Evidence Survival (`verification_summary.md`)

## Runtime Prerequisites

- In non-interactive shells, prepend `$HOME/.local/bin` and `$HOME/.local/opt/jdk-17/bin` to `PATH` before invoking `uv`, `pytest`, or PySpark commands:
  ```bash
  export PATH="$HOME/.local/bin:$HOME/.local/opt/jdk-17/bin:$PATH"
  ```
- When launching WSL verification from a Windows checkout or Windows git worktree, create a clean Linux ext4 clone inside `/tmp` rather than `tar`-copying NTFS CRLF files or running WSL `git` directly on a Windows worktree (linked Windows worktrees have a `.git` file pointing to an `F:/...` path that WSL rejects with exit `128`). Either clone the primary Windows checkout directly or export a bundle (`git -C <checkout-or-worktree> bundle create <space-free-bundle> HEAD <branch>`) and run `git clone <bundle> /tmp/<clone>`. For uncommitted local edits, export a UTF-8 patch via `git diff --output=<patch>` (never PowerShell `>` redirection), apply it inside `/tmp/<clone>` with `git apply`, and seed `workspace/` if absent (`uv run python benchmarks/reset_env.py --seed 42 --orders 6000 --users 1000`).
- Execute PySpark and dbt test suites or ablation runs **sequentially** (never launch overlapping heavy JVM processes in parallel).
- Run `run_verification.py` and `check_run_state_machine.py` on POSIX/WSL with dev dependencies synced (`uv sync --locked`): `src/core/approval_store.py` imports POSIX-only `fcntl`, live `dbt-postgres` verification requires `pgserver`, and the local Feishu emulator and fake Remote Spark helpers imported from `tests/test_feishu_adapter.py` and `tests/test_remote_spark_protocol.py` require `pytest`.
- Live ClickHouse verification runs only when `DATAOPS_CLICKHOUSE_URL` is set and `--skip-clickhouse` is omitted. Install the optional `dbt-clickhouse` extra with `uv sync --locked --extra clickhouse` before running live ClickHouse checks against a reachable ClickHouse HTTP endpoint.
- Use `grep` rather than `rg` when searching repository files in this shell environment.

## Run End-to-End Verification

Run the default fast end-to-end verification suite (cross-category 3-scenario `FAST_VERIFY_SCENARIOS` ablation + full HiTL CLI lifecycle + external dual-engine E2E + approval daemon local Feishu emulator checks + fake-transport Remote Spark checks + formal BFS/conformance checks) and inspect the durable proof directory (script default `--proof-dir` is `/tmp/dataops-harness-proof`):

```bash
uv run python .agents/skills/verify-dataops-harness/scripts/run_verification.py \
  --proof-dir /tmp/dataops-verify-proof
```

Pass `--all-scenarios` to evaluate all 14 registered scenarios (4 Spark + 4 dbt + 6 ops/security) inside `ablation_report.md`.

Pass `--skip-postgres` to omit the live `dbt-postgres` proof when `pgserver` is unavailable. `external_e2e.json` records the explicit skip reason.

Pass `--skip-clickhouse` to skip the optional `ClickHouseShadowBackend` proof even when `DATAOPS_CLICKHOUSE_URL` is set. `clickhouse_e2e.json` records `skipped=true`, `passed=false`, and `skip_code="flag"` (or `"env_unset"` when `DATAOPS_CLICKHOUSE_URL` is empty).

## Completion Criteria

Verification passes when `run_verification.py` exits with code `0` and confirms:
1. Ephemeral `/tmp/dataops-verify-<id>` sandbox workspace and `runs/` directory were completely deleted.
2. Live repository `workspace/` and `runs/` were not mutated (note both directories are in `.gitignore`, so inspect timestamps or run in a fresh clone rather than relying on `git status` alone).
3. All 9 proof artifacts survive non-empty and schema-valid inside `--proof-dir`: `doctor.json`, `cli_lifecycle.json`, `formal_check.json`, `approval_daemon.json`, `remote_spark_e2e.json`, `clickhouse_e2e.json`, `ablation_report.md`, `external_e2e.json`, and `verification_summary.md`.
4. `/tmp/pgs_verify_*` cleanup is attempted best-effort by `stop_pgserver_cluster` (`ignore_errors=True`); verify zero leftover `/tmp/pgs_verify_*` directories externally when PostgreSQL runs.
