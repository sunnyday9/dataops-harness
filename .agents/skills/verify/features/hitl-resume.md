# HiTL resume and promotion

`src.cli resume` lets a reviewer reject a paused `AWAITING_APPROVAL` Run with feedback (granting `+8` turns and re-entering shadow verification) or approve it to promote the verified diff via `local_replay` or `github_pr`.

## Sub-features

- `resume-reject` requires `--reason`, increments `rejection_count` by `1`, extends `max_turns` by `8`, and re-runs the repair loop unless `--no-execute` is passed.
- `resume-approve-local` replays the approved patch inside the isolated sandbox git repo and lakehouse and transitions status to `RESOLVED`.
- `resume-approve-pr` pushes `dataops-harness/<incident_id>` to a bare remote and creates a PR without mutating the local production checkout (`dbt-duckdb` and `dbt-postgres`).

## How to get to it (user POV)

- Run `uv run python -m src.cli resume <run_id> --workspace <ws> --runs-dir <runs> --reject --reason "<feedback>"`.
- Run `uv run python -m src.cli resume <run_id> --workspace <ws> --runs-dir <runs> --approve`.
- Confirm end state with `uv run python -m src.cli status <run_id> --runs-dir <runs>`.

## Driving it with run_verification.py and CLI

Preconditions:

- `workspace/` is seeded and doctor check reports `"passed": true`.
- For live `dbt-postgres` verification, run on POSIX/WSL with `pgserver` installed; otherwise pass `--skip-postgres` and record the explicit skip.

- **Run full CLI lifecycle and external E2E.** Run:
  `uv run python .agents/skills/verify-dataops-harness/scripts/run_verification.py --proof-dir /tmp/dataops-verify-proof-<id>`
  Exit code `0`; prints JSON summary with `"passed": true` and `"isolated_removed": true`.
- **Inspect local HiTL rejection and approval proof.** Read `/tmp/dataops-verify-proof-<id>/cli_lifecycle.json`.
  `initial_status.status == "AWAITING_APPROVAL"`, `after_reject.rejection_count == 1`, `after_reject.max_turns == 28`, `after_resumed_reverify.status == "AWAITING_APPROVAL"`, `final_status.status == "RESOLVED"`, and `promoted_gmv_total` matches `baseline_gmv_total` within `0.01`.
- **Inspect external dual-engine proof.** Read `/tmp/dataops-verify-proof-<id>/external_e2e.json`.
  `duckdb.passed == true` with `duckdb.after_approve.pr_action == "created"`; on POSIX/WSL without `--skip-postgres`, `postgres.passed == true`, `postgres.after_approve.pr_action == "created"`, and `postgres.leaked_shadow_schemas == 0`.
- **Verify `--reject` validation.** Invoking `resume <run_id> --reject` with empty `--reason` exits with code `1` and leaves checkpoint counters unchanged.

## Gotchas

- `resume --reject` without `--no-execute` reconstructs the full `HarnessLoop` and expects `--replay-script` (for `fake_replay`) or valid provider credentials; pass `--no-execute` when testing rejection metadata only.
- On Windows, `pgserver` is unavailable; run `external_e2e.json` inside WSL to verify `PostgresShadowBackend` instead of relying on a Windows skip.
- Never point `resume --approve` at the live repository `workspace/`; always run against a cloned `/tmp/dataops-verify-<id>/workspace`.
