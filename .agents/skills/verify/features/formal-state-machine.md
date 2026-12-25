# Formal state-machine verification

`check_run_state_machine.py` exhaustively checks the DataOps-Harness Run lifecycle, bounded HiTL rejections, crash/resume invariants, signed approval callback semantics, and Promotion safety across a finite BFS model, seeded negative controls, and live Python conformance checks.

## Sub-features

- `formal-bfs` checks 554 reachable states and 1468 transitions up to depth 10 against 13 invariants (`TypeOK` plus 12 safety properties).
- `formal-negative-controls` verifies 9 seeded mutations fail with shortest-path counterexamples.
- `formal-live-conformance` runs 12 checks against real `CheckpointStore`, `HarnessLoop`, `AntiThrashHook`, `PromotionService`, `apply_approval_decision`, and `FileApprovalStore`.
- `formal-sync-drift` asserts `Last Verified Sync Commit` in `verify-run-state-machine/SKILL.md` covers every watched module up to `HEAD`.

## How to get to it (user POV)

- Run `uv run python .agents/skills/verify-run-state-machine/scripts/check_run_state_machine.py --json-output <path>`.
- Run `uv run pytest tests/test_verification_skills.py -k "not verify_dataops_harness"`.

## Driving it with check_run_state_machine.py

Preconditions:

- `workspace/` is seeded (`benchmarks/reset_env.py --seed 42 --orders 6000 --users 1000`).
- On WSL clones sharing `.venv`, pass `PYTHONPATH=.` and include `/home/ubuntu/.local/bin` and JDK 17 on `PATH`.

- **Run full formal and live suite.** Run:
  `uv run python .agents/skills/verify-run-state-machine/scripts/check_run_state_machine.py --json-output /tmp/dataops-verify-proof-<id>/formal_check.json`
  Exit code `0`; `formal_check.json` reports `"passed": true`, `reachable_states: 554`, `explored_transitions: 1468`, `invariants_checked: 13`, `seeded_negative_controls: 9`, and `live_conformance_checks: 12`.
- **Run model-only fast check.** Run with `--skip-live --json-output /tmp/dataops-verify-proof-<id>/formal_model_only.json`.
  Exit code `0`; model counts remain identical and `live_conformance_checks` is `0`.
- **Check drift watch and negative control.** Run:
  `uv run pytest tests/test_verification_skills.py -k "not verify_dataops_harness"`
  Exit code `0`; all 5 selected tests pass, including `test_formal_verification_sync_commit_not_stale`.

## Gotchas

- Squash-merging a PR that modifies watched files removes its `Last Verified Sync Commit` SHA from `main` ancestry and breaks `test_formal_verification_sync_commit_not_stale`. Use `--merge` (not `--squash`) on PRs that update the sync marker.
- `check_run_state_machine.py` builds its mini repo from `workspace/`; run `benchmarks/reset_env.py` first on a fresh clone.
- Never rerun an un-updated checker after changing state transition, guard, or callback rules; audit `RunLifecycle.tla` and live checks first.
