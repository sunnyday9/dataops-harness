---
name: verify-run-state-machine
description: Formally verify the DataOps-Harness Run lifecycle state machine, crash/resume checkpoints, bounded HiTL rejections, closed-loop rejection resume, signed approval callback semantics (duplicate, late, and expired callbacks), and Promotion safety invariants (local replay and GitHub PR) using exhaustive BFS model checking and live Python conformance checks. Use whenever modifying src/core/context.py, src/core/loop.py, src/core/promotion.py, src/core/runner.py, src/core/shadow_verifier.py, src/hooks/stop_gate.py, src/hooks/compactor.py, src/hooks/anti_thrash.py, src/adapters/github_pr.py, src/adapters/shadow_backend.py, src/adapters/remote_spark.py, src/adapters/kubernetes_spark.py, src/adapters/kubernetes_spark_runner.py, src/adapters/databricks_spark.py, src/adapters/clickhouse_adapter.py, src/adapters/_http_transport.py, src/adapters/approval_http.py, src/adapters/feishu_approval.py, src/core/approval_decisions.py, src/core/approval_tokens.py, src/core/approval_store.py, or configs/policies.yaml - and audit/update the spec and conformance checks when transition, rollback, guard, or callback rules change (never rely solely on rerunning an un-updated script).
---

# Verify Run State Machine & Promotion Invariants

Formally verify that no `Run` can mutate production git/lakehouse storage without green `ShadowOverlayVerifier` verification and explicit HiTL approval, that `github_pr` Promotion never touches the local production checkout, that crash/resume preserves budget and turn counters, that HiTL rejections remain strictly bounded and force re-verification before any Promotion, and that duplicate, late, or expired signed approval callbacks are idempotent or rejected without changing Run state.

**Last Verified Sync Commit**: `e2f6539`

## What This Skill Covers

| Component | Exact Symbols Covered | Safety Responsibility |
| --- | --- | --- |
| State & Checkpoints | `src/core/context.py::RunStatus`, `RunState`, `CheckpointStore` | Append-only local checkpoint persistence for `turn`, `max_turns`, `rejection_count`, and terminal `status` (`RESOLVED`, `DIAGNOSED`, `ABORTED_THRASH`, `ABORTED_BUDGET`, `FAILED_ERROR`). |
| Single-Loop Execution | `src/core/loop.py::HarnessLoop.run`, `HarnessLoop.resume`, `HarnessLoop._execute_loop`, `HarnessLoop._enforce_role_mode_ceiling`, `HarnessLoop._reconcile_pending_tool_calls` | Role mode clamping, non-tool budget enforcement, HiTL pause clock integration, mid-turn crash tool-call reconciliation, `is_rejection_extension` accounting, and terminal `resume()` guards (`RESOLVED`, `DIAGNOSED`, `ABORTED_THRASH`, `FAILED_ERROR`, and `ABORTED_BUDGET` without `extra_turns > 0`). |
| Runner & Resume Orchestration | `src/core/runner.py::resolve_effective_mode`, `assemble_run_runtime`, `reconstruct_loop_for_resume`, `commit_resume_runtime_overrides` | Resolves the effective role/manifest mode ceiling, rebuilds the real `HarnessLoop` (adapters, hooks, shadow verifier, worktree) for `resume --reject`, and persists the replay offset plus provider/policies overrides for closed-loop resume. |
| Compactor & Budgets | `src/hooks/compactor.py::ContextCompactorHook._active_elapsed_seconds`, `on_run_paused`, `on_run_resumed`, `check_turn_budget` | Active wall-clock calculation excluding `AWAITING_APPROVAL` human review waits, non-tool turn cost/time checks, and `_effective_max_turns` accounting. |
| Stop & Shadow Gate | `src/hooks/stop_gate.py::StopGateHook.on_stop`, `src/core/shadow_verifier.py::ShadowOverlayVerifier.verify`, `DefaultIntegrityOracle.verify` | Enforces `DIAGNOSED` exit in `diagnosis_only` mode, and green shadow execution plus hidden regression/integrity verification and a fresh `ApprovalPacket` before `AWAITING_APPROVAL`. |
| HiTL Promotion & Reject | `src/core/promotion.py::PromotionService.approve`, `PromotionService.reject` | Requires `status == "AWAITING_APPROVAL"` and `shadow_verification.passed == True` before applying production diff (via `local_replay` sandbox replay or ephemeral-worktree `github_pr` Promotion); atomic rollback (including newly created directory cleanup) on failed local post-commit verification; `AWAITING_APPROVAL` preservation and zero local production mutation on PR API failure; serializes `approve()` and `reject()` via `run_hitl_lock` -> `repo_promotion_lock`; enforces `rejection_count < max_rejections` and `is_rejection_extension=True`. |
| Approval Callback Plane | `src/core/approval_tokens.py::ApprovalTokenClaims`, `mint_approval_token`, `verify_approval_token`, `approval_packet_hash`; `src/core/approval_store.py::ApprovalDecisionRecord`, `FileApprovalStore`, `exclusive_file_lock`; `src/core/approval_decisions.py::apply_approval_decision`, `ApprovalDecisionResult`, `DecisionOutcome`; `src/adapters/approval_http.py::ApprovalDaemonApp`; `src/adapters/feishu_approval.py::FeishuApprovalAdapter`, `FeishuApprovalDispatcher`, `FeishuCallbackAuditLog` | Verifies HMAC-signed, expiring, Run/incident/packet-bound approval tokens; serializes decision application per nonce with a durable JSONL `approval_decisions.jsonl` record so duplicate replays are idempotent; rejects expired or late callbacks before any state or promotion mutation; routes generic HTTP and Feishu card callbacks through the same signed decision path. |
| Anti-Thrash Breaker | `src/hooks/anti_thrash.py::AntiThrashHook.on_post_tool_use` | Accumulates cumulative repeat/error/oscillation strikes across clean steps (`ToolStepClean` preserves `thrash_strikes`) and aborts into `ABORTED_THRASH` at `strikes_before_abort`. |
| GitHub PR & Lock Guards | `src/adapters/github_pr.py::run_hitl_lock`, `repo_promotion_lock`, `PullRequestClient` | Serializes `approve()`/`reject()` per Run and per repository promotion, keeps local checkout untouched on `github_pr` Promotion, and delivers diffs idempotently via ephemeral `.promo_worktree`. |
| Shadow Storage & Rollback | `src/adapters/shadow_backend.py::production_write_lock`, `snapshot_production`, `restore_production`, `ShadowBackend` | Serializes production replay under `production_write_lock` and captures/restores pre-commit snapshots for atomic local-replay rollback. |
| HTTP Transport & Redaction | `src/adapters/_http_transport.py::_DeadlineSocket`, `_DeadlineRawIO`, `read_bounded`, `loads_finite_json_object`, `build_redaction_pattern`, `redact_secret` | Shared monotonic HTTP deadlines, bounded body reads, finite JSON object decoding, and multi-encoding credential redaction used by Databricks and ClickHouse adapters. |
| Configuration Bounds | `configs/policies.yaml::limits`, `anti_thrash` | `max_turns=20`, `max_rejections=2`, `rejection_turn_extension=8`, `strikes_before_abort=2`. |

Read [specs/RunLifecycle.tla](specs/RunLifecycle.tla) and [specs/RunLifecycle.cfg](specs/RunLifecycle.cfg) for the full formal specification, or execute [scripts/check_run_state_machine.py](scripts/check_run_state_machine.py) directly.

## Verification Bounds

The finite model checker explores all reachable states exhaustively via BFS over scaled bounds (`InitMaxTurns = 2`, `MaxRejections = 2`, `ExtTurns = 2`, `MaxStrikes = 2`), across 4 initial roots (both `fix` and `diagnosis_only` modes crossed with both `local_replay` and `github_pr` Promotion strategies), up to maximum depth 10. The live Python conformance suite validates exact production policy limits (`max_turns=20`, `max_rejections=2`, `rejection_turn_extension=8`, `strikes_before_abort=2`) and the real signed approval callback path.

Current observed model-check totals: **554 reachable states**, **1468 explored transitions**, **maximum depth 10**, **13 invariants checked** (`TypeOK` plus 12 safety properties), **9 seeded mutation negative controls**, and **12 live Python conformance checks**.

## Remote Spark verification

The drift watch checks for commits that touch the four Remote Spark modules listed in the skill
description. `test_formal_verification_sync_commit_not_stale` resolves the sync marker and checks
Git history from that commit to `HEAD`. The negative control commits a change to a watched file
in a temporary repository and checks that the sync check fails.

Use the dedicated tests for Remote Spark behavior.

- [Kubernetes adapter and runner tests](../../../tests/test_kubernetes_spark.py) check UID-bound
  deletion and preserve same-name replacements. They also check exact `spark_metrics.json` bytes,
  including CRLF, through runner uploads, lifecycle capture, and cleanup retries.
- [Databricks adapter and live gate tests](../../../tests/test_databricks_spark.py) check Jobs API
  2.2 contracts, deadlines, `_is_missing` checks, credential redaction, fail-closed missing-secret
  handling, and sanitized evidence artifacts (500 loopback polls under 5 s).
- [Remote Spark protocol tests](../../../tests/test_remote_spark_protocol.py) check lifecycle
  ordering and evidence collection through the shadow verifier with a fake backend.
- The [`kind-kubernetes-spark` gate](../../../tests/kind_kubernetes_spark_e2e.py) runs real PySpark
  Jobs for success, explicit cancel, and timeout. It compares captured ConfigMap bytes with
  lifecycle evidence and checks that Jobs, Pods, and metrics ConfigMaps are gone after cleanup.

```bash
uv run pytest tests/test_remote_spark_protocol.py tests/test_kubernetes_spark.py tests/test_kubernetes_spark_gate.py tests/test_databricks_spark.py
```

## ClickHouse Shadow Backend verification

The drift watch also tracks `src/adapters/clickhouse_adapter.py` alongside the Shadow Backend and
Remote Spark modules listed in the skill description. Run the contract suite locally or with a
`clickhouse/clickhouse-server:24.8` container (as in the CI `clickhouse-shadow` job) to verify
per-Run `shadow_<run_id>` isolation, cost-guard rejection with zero `QueryFinish` rows,
NULL-safe schema-aware diffing, and bounded teardown (`< 180 s` total, `< 30 s` teardown):

```bash
uv sync --locked --extra clickhouse
uv run --extra clickhouse pytest tests/test_clickhouse_shadow_backend.py -q -rs
```

## Run Verification

Execute after editing state transitions, stop gates, promotion logic, runner resume wiring, approval callback handling, or `.agents/skills/verify-run-state-machine/`:

```bash
uv run ruff check src benchmarks tests .agents/skills
# workspace/ is gitignored; seed it once on a fresh clone before the checker runs.
uv run python benchmarks/reset_env.py --seed 42 --orders 6000 --users 1000
uv run python .agents/skills/verify-run-state-machine/scripts/check_run_state_machine.py
uv run pytest tests/test_verification_skills.py -k "not verify_dataops_harness"
```

The checker builds its temporary mini repository from `workspace/`. Seed it as above on a fresh clone, matching CI and the README quickstart.

Pass `--json-output <path>` on `check_run_state_machine.py` to save the structured model-check and conformance proof artifact. Pass `--skip-live` to run only the finite BFS model and seeded negative controls (the live conformance count becomes `0`). Exit code `0` means:

1. All 554 reachable states and 1468 explored transitions up to depth 10 satisfy all 13 invariants (`TypeOK` plus 12 safety properties), covering every Run status and transitions including `CostOrWallClockBudgetAbort`, `HiTLApproveLocalRollback`, `HiTLApprovePRFailure`, `HiTLReject`, `HiTLDuplicateCallbackReplay`, `HiTLLateCallbackRejected`, and `HiTLExpiredCallbackRejected`.
2. Nine seeded mutation negative controls fail with shortest-path counterexamples:
   - `direct_promote` (`BuggyDirectPromote`)
   - `rollback_leak` (`BuggyApproveRollbackLeak`)
   - `github_pr_prod_mutation` (`BuggyGitHubPRMutatesProd`)
   - `reject_skips_reverify` (`BuggyRejectKeepsStaleGreenShadow`)
   - `unbounded_reject` (`BuggyUnboundedReject`)
   - `duplicate_approve_callback` (`BuggyDuplicateApproveDoubleApply`)
   - `duplicate_reject_callback` (`BuggyDuplicateRejectDoubleApply`)
   - `late_callback` (`BuggyLateCallbackAppliesEffect`)
   - `expired_callback` (`BuggyExpiredCallbackAccepted`)
3. Live Python conformance confirms 12 end-to-end checks against real `CheckpointStore`, `HarnessLoop`, `ContextCompactorHook`, `AntiThrashHook`, `StopGateHook`, `PromotionService`, `assemble_run_runtime`, `reconstruct_loop_for_resume`, `mint_approval_token`, `verify_approval_token`, `apply_approval_decision`, and `FileApprovalStore`:
   - `no_unapproved_promote_from_running`: blocks unapproved RUNNING promotion and verifies failed dbt, Spark+dbt rollback, and GitHub PR Promotion guards and prod-checkout isolation.
   - `diagnosis_only_never_promotes`: clamps `da` role mode ceiling and prevents diagnosis-only promotion.
   - `promotion_requires_green_shadow`: rejects tampered `ApprovalPacket.shadow_verification.passed=False` before promotion.
   - `bounded_rejections_and_turn_extension`: verifies bounded rejections, +8 turn extension, HiTL pause clock exclusion, and `is_rejection_extension`.
   - `terminal_resolved_absorbing`: verifies terminal guards, concurrent `approve()` vs `reject()` mutual exclusion under `run_hitl_lock`, and `HarnessLoop.resume()` terminal status guards across `RESOLVED`, `DIAGNOSED`, `ABORTED_THRASH`, `FAILED_ERROR`, and `ABORTED_BUDGET` without `extra_turns > 0`.
   - `crash_resume_preserves_invariants`: verifies checkpoint resume invariants, including mid-tool-batch crash reconciliation.
   - `closed_loop_reject_to_pr_promote`: exercises reject via `reconstruct_loop_for_resume` (+8 turns with `extra_turns == 0`), refreshed `ApprovalPacket`, and GitHub PR Promotion creating `dataops-harness/<incident>` on the bare remote while the local checkout stays byte-identical under one `trace_id`.
   - `anti_thrash_cumulative_strikes`: proves strikes persist across a clean step and trip `ABORTED_THRASH` on the second strike via real `AntiThrashHook`.
   - `duplicate_approve_callback_replay`: applies one real signed approve token twice to a paused Run; first `replayed=False`, second `replayed=True`, state/outcome unchanged, exactly one production commit for `local_replay` and one PR for `github_pr`, and one `approval_decisions.jsonl` record.
   - `duplicate_reject_callback_replay`: applies one real signed reject token twice; first increments `rejection_count` and `max_turns` once, second replays with unchanged counters, one `hitl_rejected` checkpoint event, and one decision record.
   - `expired_approval_token_rejected`: verifies `now >= expires_at` raises `ApprovalTokenError` at the expiry boundary and after it, leaving state `AWAITING_APPROVAL`, zero decision records, and no production or PR mutation.
   - `late_approval_callback_rejected`: verifies fresh valid signed tokens with new nonces after reject (`RUNNING`) and after approve (`RESOLVED`) are rejected with no state change, no extra decision record, and no additional promotion.

## Verified Invariants & Plain-Language Counterexample Guide

| Invariant Name | Plain-Language Guarantee | What a Counterexample Looks Like & How to Fix |
| --- | --- | --- |
| `TypeOK` | Every reachable state stays within the abstract domain: valid status/mode/strategy, bounded turn/budget/rejection/strike counters, boolean guards, valid callback result (`none`, `applied`, `duplicate`, `late`, `expired`), and effect counts within model bounds (`0..2` so injected double-apply faults can be separated from type violations). | **Failure example**: an action leaves a variable unconstrained or writes an out-of-range status/counter; TLA TLC or Python `_check_type_ok` rejects it. **Fix**: initialize every variable in `Init`, prime or `UNCHANGED` it in each action, and keep `ModelState`/`_check_type_ok` synchronized with `RunLifecycle.tla`. |
| `NoUnapprovedProdMutation` | Production git/lakehouse files never change unless the `Run` finished a `local_replay` `PromotionService.approve` into `RESOLVED` (local replay rolls back atomically on failure). | **Failure example**: `Run` crashes in `RUNNING` but production is already mutated, or a non-`local_replay` strategy mutates production. **Fix**: Enforce the `AWAITING_APPROVAL` guard and atomic local rollback across git/DuckDB/Spark Silver Delta in `src/core/promotion.py`. |
| `GitHubPRNeverMutatesLocalProd` | `github_pr` Promotion only pushes an incident branch and opens/updates a PR; it never mutates the local production checkout `HEAD`, working tree, or storage on failure or success. | **Failure example**: PR Promotion applies the diff to the production checkout or commits there. **Fix**: Keep all PR changes inside the ephemeral `.promo_worktree` under `repo_promotion_lock` and clean it up in a `finally` block. |
| `PromotionRequiresGreenShadow` | A `Run` cannot enter `RESOLVED` (or set `pr_promoted`) unless both `shadow_verification.passed` and an `ApprovalPacket` exist in `fix` mode. | **Failure example**: Reviewer approves a `Run` whose `ApprovalPacket.shadow_verification.passed` is `False` (or missing), or a PR promotion records success without a green shadow. **Fix**: Require `packet.shadow_verification.passed == True` before `git apply`, branch push, or PR creation. |
| `AwaitingApprovalRequiresGreenShadow` | No `Run` may pause in `AWAITING_APPROVAL` with failed tests or a missing `ApprovalPacket`. | **Failure example**: `StopGateHook.on_stop` returns `allow_stop=True` in `fix` mode despite `verification.passed == False`. **Fix**: Ensure `StopGateHook.on_stop` rejects stop whenever shadow verification fails. |
| `RejectionRequiresReverification` | A rejected `Run` returns to `RUNNING` with `shadow_green` and `approval_packet_ready` cleared, so a stale green packet can never be reused. | **Failure example**: `HiTLReject` resumes a `Run` while keeping the old green shadow and packet, allowing promotion without re-running the new patch. **Fix**: Clear the verification state on reject and require `StopFixShadowPass` again before any `HiTLApprove*`. |
| `DiagnosisOnlyNeverPromotes` | Read-only `da` / `diagnosis_only` Runs (even when initialized with `resolution_mode="fix"`) clamp to `diagnosis_only`, end in `DIAGNOSED` (or `ABORTED_*`), and never touch production, set `pr_promoted`, or enter approval. | **Failure example**: A `da` role Run bypasses role mode ceiling, emits an `ApprovalPacket`, mutates production, or pushes a PR branch. **Fix**: Clamp role ceiling in `HarnessLoop._enforce_role_mode_ceiling` and return `DIAGNOSED` in `StopGateHook.on_stop`. |
| `BoundedRejections` | A Run can be rejected at most `max_rejections` (`2`) times without HiTL pause waits tripping the wall-clock ceiling; a 3rd rejection is refused. | **Failure example**: `PromotionService.reject` increments `rejection_count` to `3`, double-counts `extra_turns`, or human wait time triggers `ABORTED_BUDGET`. **Fix**: Enforce `state.rejection_count < limits.max_rejections`, pass `is_rejection_extension=True`, and track active elapsed time via `ContextCompactorHook.on_run_paused`/`on_run_resumed`. |
| `TurnBudgetBounded` | Each `RUNNING` step stays within `max_turns <= 20 + 2 * 8 = 36` turns (unless an explicit operator `resume(..., extra_turns > 0)` overrides `ABORTED_BUDGET`). | **Failure example**: Agent keeps calling tools when `turn >= max_turns` or `reject` grants turns past limit. **Fix**: Check `turn >= state.max_turns`, `check_turn_budget`, and `_effective_max_turns` in `src/core/loop.py` and `src/hooks/compactor.py`. |
| `DuplicateCallbackIdempotent` | A replayed signed callback (same nonce) is idempotent: it never applies a second rejection or promotion, preserves the recorded outcome, and has exactly one callback effect (`callback_effect_count = 1`); after approval, `RESOLVED` requires `approval_effect_count = 1`. | **Failure example**: Applying the same approve token twice commits twice or increments `approval_effect_count` to `2`; replaying reject increments `rejection_count`/`max_turns` again (`callback_effect_count = 2`). **Fix**: Look up `nonce` in `FileApprovalStore` before applying and return `_replay_result(existing)`; persist one record under `exclusive_file_lock`. |
| `LateCallbackRejected` | A fresh callback arriving after a decision or after the Run left `AWAITING_APPROVAL` (for example `RUNNING` after reject or `RESOLVED` after approve) is rejected with zero callback effects; the Run may still progress normally after that rejection. | **Failure example**: A late approve token promotes a `RESOLVED` Run again, or a late reject token changes `RUNNING` counters (`callback_effect_count != 0`). **Fix**: Load the latest Run state in `apply_approval_decision` and raise before mutation when `status != "AWAITING_APPROVAL"`; preserve the `PromotionService.approve`/`reject` status guards. |
| `ExpiredCallbackRejected` | While `AWAITING_APPROVAL`, an expired approval token (`now >= expires_at`) is rejected with zero callback effects, leaving the Run, packet, decision store, production, and PR state unchanged. | **Failure example**: An expired token promotes or rejects the Run, writes `approval_decisions.jsonl`, or mutates `prod_mutated`/`pr_promoted` (`status` leaves `AWAITING_APPROVAL` or `callback_effect_count != 0`). **Fix**: Have `verify_approval_token` reject `reference.timestamp() >= claims.expires_at` before `apply_approval_decision` loads or mutates Run state. |
| `ApprovalDecisionAppliedOnce` | One signed approve/reject callback applies exactly one effect: `callback_result` maps to consistent effect counts (`none`/`late`/`expired` -> `0`; `applied`/`duplicate` -> `1`), effect counters never exceed `1`, and `approval_effect_count = 1` only in `RESOLVED`. | **Failure example**: A single token both approves and rejects, records `callback_effect_count = 2` or `approval_effect_count = 2`, or counts an approval effect outside `RESOLVED`. **Fix**: Serialize approval decisions under the per-Run lock, call exactly one of `PromotionService.approve`/`reject`, and record the outcome once in `approval_decisions.jsonl`. |

`TerminalStutter` keeps `RESOLVED`, `DIAGNOSED`, `ABORTED_THRASH`, `FAILED_ERROR`, and `ABORTED_BUDGET` absorbing in the finite model; live conformance covers terminal guards, including the intentional out-of-band `resume(..., extra_turns > 0)` exception for `ABORTED_BUDGET`.
