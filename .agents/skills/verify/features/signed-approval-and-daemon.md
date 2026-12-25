# Signed approval and HTTP daemon

`src.cli decision` and `src.cli serve` apply HMAC-signed, expiring approval tokens (`v1.<payload>.<signature>`) to paused `AWAITING_APPROVAL` Runs through an idempotent `approval_decisions.jsonl` store, exposing `/healthz`, `/approvals/{run_id}/decision`, and optional Feishu webhook routes.

## Sub-features

- `daemon-health` serves `GET /healthz` returning HTTP `200` and `{"status": "ok"}` once bound.
- `daemon-decision-auth` rejects missing, malformed, forged, or expired tokens with HTTP `400` or `401` and writes zero decision records.
- `daemon-decision-idempotent` applies a valid signed token once (`"replayed": false`), returns `"replayed": true` on duplicate delivery, and transitions Run status to `RESOLVED` (for `approve`) or `RUNNING` (for `reject`).
- `daemon-feishu-unconfigured` returns HTTP `503` on `POST /feishu/events` and `POST /feishu/card` when Feishu env vars are unset.
- `cli-decision` applies the same signed token path directly from the terminal via `src.cli decision`.

## How to get to it (user POV)

- Run `uv run python -m src.cli serve --host 127.0.0.1 --port 0 --workspace <ws> --runs-dir <runs>` with `DATAOPS_HARNESS_APPROVAL_SECRET` set.
- Send `GET /healthz` or `POST /approvals/{run_id}/decision` with JSON body `{"token": "<signed-token>"}`.
- Run `uv run python -m src.cli decision <run_id> --token "<signed-token>" --workspace <ws> --runs-dir <runs>` with `DATAOPS_HARNESS_APPROVAL_SECRET` set.

## Driving it with verify_approval_surface.py

Preconditions:

- `workspace/` is seeded and doctor check reports `"passed": true`.
- `DATAOPS_HARNESS_APPROVAL_SECRET` is generated ephemerally per run (never printed or saved in proof files).

- **Run end-to-end daemon and decision proof.** Run:
  `uv run python .agents/skills/verify/scripts/verify_approval_surface.py --proof-dir /tmp/dataops-verify-proof-<id>`
  Exit code `0`; stdout prints JSON with `"passed": true`, `"isolated_removed": true`, and `"secret_hits_in_proof": 0`.
- **Inspect proof artifact.** Read `/tmp/dataops-verify-proof-<id>/approval_surface.json`.
  Confirm `healthz_status == 200` (`{"status": "ok"}`), `bad_token_status == 401`, `feishu_unconfigured_status == 503`, `first_decision_status == 200` (`replayed == false`), `duplicate_decision_status == 200` (`replayed == true`), `cli_status_after.status == "RESOLVED"`, `decision_record_count == 1`, `daemon_stopped == true`, and `isolated_removed == true`.
- **Exercise CLI `decision` directly.** On a second paused Run in `/tmp/dataops-verify-<id>`, run:
  `uv run python -m src.cli decision <run_id> --token "$TOKEN" --workspace /tmp/dataops-verify-<id>/workspace --runs-dir /tmp/dataops-verify-<id>/runs`
  Exit code `0`; stdout JSON shows `"replayed": false`, and running the exact command again returns `"replayed": true` without changing `approval_decisions.jsonl` line count.
- **Confirm clean teardown.** Check that the script stopped only its own daemon PID, removed `/tmp/dataops-verify-approval-<id>`, and kept `approval_surface.json` intact.

## Gotchas

- `serve` and `decision` fail immediately if `DATAOPS_HARNESS_APPROVAL_SECRET` is unset or empty.
- Pass `--port 0` during verification and read the bound port from the stdout line `dataops-harness approval daemon listening on http://127.0.0.1:<port>` so parallel runs never collide on `8787`.
- Live Feishu card delivery and signature callbacks are not exercised without Feishu credentials; report Feishu integration as unconfigured (`503`) rather than verified live.
- Never paste or commit a real signing secret or raw signed token into proof artifacts.
- `POST /approvals/{run_id}/decision` for `approve` executes synchronous `local_replay` dbt verification and commit before returning; use a client timeout such as `120s` rather than `10s`.
