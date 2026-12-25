---
name: verify
description: Drive DataOps-Harness end-to-end through its real CLI (run, status, resume, decision), HTTP approval daemon (serve), 3-arm ablation benchmark, and formal state-machine checker in isolated temporary sandboxes, keeping durable proof artifacts after teardown. Use when verifying DataOps-Harness behavior, a PR, or a release from a user's point of view.
---

# Verify DataOps-Harness

Drive the real `dataops-harness` CLI (`python -m src.cli`) and HTTP approval daemon (`src.cli serve`) inside isolated `/tmp` sandboxes, capture action-plus-state evidence, tear down only what the run started, and keep proof artifacts intact. This skill complements [verify-dataops-harness](../verify-dataops-harness/SKILL.md) (preserved for `tests/test_verification_skills.py`) and [verify-run-state-machine](../verify-run-state-machine/SKILL.md) with a per-feature map covering `decision` and `serve`.

## Launch

DataOps-Harness has two runtime shapes: short-lived CLI commands and the optional HTTP approval daemon.

1. **One-time environment and seed data.** Prepend `$HOME/.local/bin` and `$HOME/.local/opt/jdk-17/bin` to `PATH` in non-interactive shells, then sync dependencies and seed `workspace/` (gitignored):
   ```bash
   export PATH="$HOME/.local/bin:$HOME/.local/opt/jdk-17/bin:$PATH"
   uv sync --locked --dev
   uv run python benchmarks/reset_env.py --seed 42 --orders 6000 --users 1000
   ```
   From a Windows checkout or linked worktree, run WSL verification in a clean Linux ext4 clone created from a git bundle (`git bundle create <bundle> HEAD <branch>` then `git clone <bundle> /tmp/<clone>`) so CRLF endings and Windows `.git` file pointers do not break `git` or POSIX `fcntl`.
2. **CLI commands (`run`, `status`, `resume`, `decision`).** No background server is needed. Pass a unique `--runs-dir /tmp/dataops-verify-<id>/runs` and an isolated `--workspace` copy so concurrent runs never share state.
3. **HTTP approval daemon (`serve`).** Generate a disposable secret in memory and bind `--port 0` so parallel instances do not collide:
   ```bash
   export DATAOPS_HARNESS_APPROVAL_SECRET="$(uv run python -c 'import secrets; print(secrets.token_hex(32))')"
   uv run python -m src.cli serve \
     --host 127.0.0.1 \
     --port 0 \
     --workspace /tmp/dataops-verify-<id>/workspace \
     --runs-dir /tmp/dataops-verify-<id>/runs \
     > /tmp/dataops-verify-<id>/daemon.log 2>&1 &
   DAEMON_PID=$!
   ```
   Ready means stdout prints `dataops-harness approval daemon listening on http://127.0.0.1:<port>` AND `GET /healthz` returns HTTP `200` with `{"status": "ok"}`. Teardown stops `$DAEMON_PID` with `SIGTERM` and deletes `/tmp/dataops-verify-<id>`.

## Doctor

Run one read-only check before driving features whenever a run fails or starts fresh:

```bash
uv run python -c '
import json
from pathlib import Path
import importlib.util
spec = importlib.util.spec_from_file_location(
    "rv", Path(".agents/skills/verify-dataops-harness/scripts/run_verification.py")
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
print(json.dumps(mod.run_doctor_checks(), indent=2))
'
```

Confirm `"passed": true`, expected `python`, `uv`, `git`, `java`, `configs/policies.yaml`, `configs/models.yaml`, and populated DuckDB tables (`fct_daily_gmv`, `dim_user_ltv`). When driving `serve`, also verify the daemon you launched responds to `curl -sf http://127.0.0.1:<port>/healthz` with `{"status": "ok"}` and confirm `ps -p "$DAEMON_PID"` matches your started command.

## Drive

Read [features/README.md](features/README.md) first, then follow the matching feature file:

- [CLI run and status](features/run-and-status.md): `python -m src.cli run` and `status`, role/mode clamping, checkpoint and trace outputs.
- [HiTL resume and promotion](features/hitl-resume.md): `python -m src.cli resume --reject --reason` and `--approve`, plus external `dbt-duckdb` and `dbt-postgres` `github_pr` lifecycles.
- [Signed approval and HTTP daemon](features/signed-approval-and-daemon.md): `python -m src.cli decision`, `serve` routes (`GET /healthz`, `POST /approvals/{run_id}/decision`, `POST /feishu/events`, `POST /feishu/card`), bad-token rejection, and duplicate replay idempotency.
- [3-arm ablation benchmark](features/ablation-benchmark.md): `python -m benchmarks.ablation_runner`, `--trials`, `--checkpoint-file`, `--resume`, and provenance mismatch rejection.
- [Formal state-machine verification](features/formal-state-machine.md): `check_run_state_machine.py`, `--skip-live`, `--json-output`, and sync-commit drift enforcement.

Run PySpark and dbt verification commands sequentially, never as overlapping JVM processes.

## Evidence

Save durable proof outside `/tmp/dataops-verify-*`, for example `/tmp/dataops-verify-proof-<id>/`.

- Exercise the real CLI or HTTP path, not internal setters or private test hooks.
- Capture both the action (command, request, exit code, HTTP status) and the resulting state (stdout JSON, response body, and a second read-only view such as `src.cli status` or `approval_decisions.jsonl`).
- Verify side effects: sandbox git commit or bare-remote branch, `warehouse.duckdb` parity, `approval_decisions.jsonl` line count, and zero secret leaks in outputs or logs.
- Use `fake_replay` (zero LLM tokens) only at the model boundary; confirm skipped real services (such as `--skip-postgres`, live Feishu cards, or live LLM providers) are explicitly labeled rather than reported as verified.
- Never print `DATAOPS_HARNESS_APPROVAL_SECRET` or API keys in proof files or logs.

## Cleanup

Stop only the PID your run started and remove only ephemeral directories created by that run. Never kill processes by name (`pkill`, `killall`), and never delete the proof directory.

```bash
if [[ -n "${DAEMON_PID:-}" ]]; then
  kill -TERM "$DAEMON_PID" 2>/dev/null || true
  wait "$DAEMON_PID" 2>/dev/null || true
fi
rm -rf "/tmp/dataops-verify-<id>"
ls -la "/tmp/dataops-verify-proof-<id>"
```

Confirm after cleanup that the live repository `workspace/` and `runs/` are untouched (`git status --short`), the ephemeral `/tmp/dataops-verify-<id>` directory is gone, and every proof file remains non-empty in `/tmp/dataops-verify-proof-<id>`.

## Helpers

- **Approval daemon and signed-decision smoke proof** (executable, ships with this skill):
  ```bash
  uv run python .agents/skills/verify/scripts/verify_approval_surface.py \
    --proof-dir /tmp/dataops-verify-proof-<id>
  ```
  Writes `approval_surface.json` inside `--proof-dir` and tears down its own daemon PID and `/tmp/dataops-verify-approval-<id>` sandbox.
- **Full CLI, external dual-engine, ablation, and formal suite** (existing helper):
  ```bash
  uv run python .agents/skills/verify-dataops-harness/scripts/run_verification.py \
    --proof-dir /tmp/dataops-verify-proof-<id>
  ```
  Pass `--all-scenarios` to include all 4 PySpark JVM scenarios, or `--skip-postgres` when `pgserver` is unavailable.
- **Formal state-machine BFS and live conformance** (existing helper):
  ```bash
  uv run python .agents/skills/verify-run-state-machine/scripts/check_run_state_machine.py \
    --json-output /tmp/dataops-verify-proof-<id>/formal_check.json
  ```
