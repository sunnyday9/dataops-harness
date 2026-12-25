# CLI run and status

`src.cli run` launches a DataOps-Harness troubleshooting Run from alerts or dbt artifacts, and `src.cli status` returns the latest checkpointed state, turn counters, patched files, and artifact paths.

## Sub-features

- `run-execute` executes a Run against an isolated `--workspace` and `--runs-dir` and prints a summary JSON payload.
- `run-role-clamp` enforces role permissions and `diagnosis_only` ceiling for read-only roles such as `da`.
- `status-read` returns a read-only JSON view of `status`, `turn`, `max_turns`, `rejection_count`, `patched_files`, `has_approval_packet`, `trace_path`, and `rca_report_path`.

## How to get to it (user POV)

- Run `uv run python -m src.cli run ...` (or installed script `dataops-harness run ...`).
- Run `uv run python -m src.cli status <run_id> --runs-dir <runs_dir>`.

## Driving it with dataops-harness CLI

Preconditions:

- `workspace/` is seeded and copied into `/tmp/dataops-verify-<id>/workspace`.
- Doctor check in [../SKILL.md](../SKILL.md) reports `"passed": true`.
- An external `dbt-duckdb` test repository or `fake_replay` script exists (see `drive_external_duckdb_pr_lifecycle` in `run_verification.py`).

- **Start a Run.** Run:
  `uv run python -m src.cli run --workspace <ext_repo> --runs-dir /tmp/dataops-verify-<id>/runs --provider fake_replay --replay-script <script.json> --dbt-run-results <ext_repo>/target/run_results.json --run-id verify-run-1`
  Exit code `0`; stdout JSON includes `"run_id": "verify-run-1"` and `"status": "AWAITING_APPROVAL"` (for Fix Mode) or `"DIAGNOSED"` (for `--mode diagnosis_only` or `--role da`).
- **Read second view via status.** Run:
  `uv run python -m src.cli status verify-run-1 --runs-dir /tmp/dataops-verify-<id>/runs`
  Exit code `0`; stdout JSON matches `status`, `turn`, `max_turns`, `rejection_count`, `has_approval_packet`, and existing `trace_path` and `rca_report_path` files.
- **Check error path.** Run `uv run python -m src.cli status missing-run --runs-dir /tmp/dataops-verify-<id>/runs`.
  Exit code `1` with an error message on stderr (`Error: ...`) and no partial checkpoint created.
- **Proof.** Save stdout JSON from both `run` and `status` under `/tmp/dataops-verify-proof-<id>/`.

## Gotchas

- `run` defaults `--workspace` to `.` and `--runs-dir` to `runs`; always pass isolated `/tmp/dataops-verify-<id>` paths so live checkout state stays untouched.
- Without `dataops-harness.yaml`, Fix Mode refuses to run unless `--allow-manifestless-fix` is explicitly supplied.
- On `fake_replay`, omit `--provider` only when `configs/models.yaml` keeps `default_provider: fake_replay`; passing `--provider fake_replay` explicitly avoids accidental live LLM calls.
