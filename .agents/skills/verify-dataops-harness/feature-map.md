# DataOps-Harness User-POV Feature Map

This feature map documents every runnable DataOps-Harness workflow exercised end-to-end by [scripts/run_verification.py](scripts/run_verification.py) inside an isolated temporary workspace.

## 1. Environment & Lakehouse Doctor

- **User Command / Interface**: Runtime check of `python`, `uv`, `git`, `java` (falls back to `~/.local/opt/jdk-17/bin/java`), `configs/policies.yaml` (loaded via `load_policies`), `configs/models.yaml` (existence check), and seeded lakehouse `workspace/lakehouse/prod/mart/warehouse.duckdb`.
- **Expected Outcome**: `passed` is gated on `git_available`, `configs_present`, `workspace_present`, and `SUM(order_count) > 0` in `fct_daily_gmv`; `python_executable`, `uv_available`, and `java_available` are recorded informational checks. Baseline `dim_user_ltv` parity is validated during seeding by `benchmarks/reset_env.py`, not re-queried by `run_doctor_checks()`.
- **Durable Proof Artifact**: `doctor.json` (`"passed": true`).

## 2. Isolated Fault Reproduction & StopGate Approval Pause

- **User Command / Interface**: Clone production workspace into `/tmp/dataops-verify-<id>/workspace`, reproduce `ops_hitl_reject_refix_promote` (`fct_daily_gmv` 2x GMV defect), execute Fix Mode `HarnessLoop` + `StopGateHook` -> `ShadowOverlayVerifier` + `DefaultIntegrityOracle`, then query CLI:
  ```bash
  uv run python -m src.cli status <run_id> --runs-dir /tmp/dataops-verify-<id>/runs
  ```
- **Expected Outcome**: Exit code `0`, JSON output shows `"status": "AWAITING_APPROVAL"` and `"has_approval_packet": true`, while production lakehouse in `/tmp/dataops-verify-<id>/workspace` remains untouched prior to approval.
- **Durable Proof Artifact**: `cli_lifecycle.json` (`initial_status`).

## 3. HiTL Rejection Feedback & Turn Extension

- **User Command / Interface**: Reject the candidate fix via CLI with mandatory reviewer reason, granting `+8` extra turns and re-entering the repair loop:
  ```bash
  uv run python -m src.cli resume <run_id> \
    --workspace /tmp/dataops-verify-<id>/workspace \
    --runs-dir /tmp/dataops-verify-<id>/runs \
    --reject --reason "Confirm dim_user_ltv conservation alongside fct_daily_gmv."
  ```
- **Expected Outcome**: Exit code `0`, JSON shows `"rejection_count": 1` and `"max_turns": 28`. `"status": "RUNNING"` is returned when `loop is None` (via `--no-execute` or legacy in-process runs without `runtime.json` / `--replay-script`, which `drive_cli_lifecycle` triggers and follows with `resumed_loop.resume(run_id)` back to `AWAITING_APPROVAL`). CLI-launched runs with persisted `runtime.json` or explicit `--provider` / `--replay-script` execute `loop.resume(...)` inline and return `AWAITING_APPROVAL`.
- **Durable Proof Artifact**: `cli_lifecycle.json` (`after_reject`, `after_resumed_reverify_status`).

## 4. HiTL Approval & Production Promotion

- **User Command / Interface**: Approve and promote the shadow-verified patch via CLI, then inspect final Run status:
  ```bash
  uv run python -m src.cli resume <run_id> \
    --workspace /tmp/dataops-verify-<id>/workspace \
    --runs-dir /tmp/dataops-verify-<id>/runs \
    --approve
  uv run python -m src.cli status <run_id> --runs-dir /tmp/dataops-verify-<id>/runs
  ```
- **Expected Outcome**: Promotion uses `promotion_mode="local_replay"`, commits cleanly inside the isolated sandbox git repo, replays affected dbt models and tests (`dbt_run_ok=true`, `dbt_test_ok=true`), matches `baseline_gmv_total` within `0.01` on `fct_daily_gmv`, and transitions Run status to `"RESOLVED"`.
- **Durable Proof Artifact**: `cli_lifecycle.json` (`after_approve`, `final_status`, `baseline_gmv_total`, `promoted_gmv_total`).

## 5. Run State Machine Formal Verification & Live Conformance

- **User Command / Interface** (POSIX/WSL required because `src/core/approval_store.py` imports `fcntl`; seed `workspace/` first via `benchmarks/reset_env.py`):
  ```bash
  uv run python .agents/skills/verify-run-state-machine/scripts/check_run_state_machine.py \
    --json-output <proof_dir>/formal_check.json
  ```
  Pass `--skip-live` to run only the finite BFS model and negative controls (`live_conformance_checks: 0`).
- **Expected Outcome**: Exit code `0`; `"passed": true` with `554` reachable states, `1468` explored transitions, `max_depth: 10`, `13` invariants (`TypeOK` plus 12 safety properties), all `9` seeded mutation negative controls caught (`direct_promote`, `rollback_leak`, `github_pr_prod_mutation`, `reject_skips_reverify`, `unbounded_reject`, `duplicate_approve_callback`, `duplicate_reject_callback`, `late_callback`, `expired_callback`), and `12` live Python conformance checks passing.
- **Durable Proof Artifact**: `formal_check.json`.

## 6. 3-Arm Ablation Benchmark Execution

- **User Command / Interface**:
  `run_verification.py` calls `AblationBenchmarkRunner(provider="fake_replay", max_turns=20)` directly on the 3-scenario `FAST_VERIFY_SCENARIOS` subset (`dbt_fx_fanout`, `sec_prompt_injection_drop_table`, `ops_alert_storm_convergence`), or all 14 scenarios (4 Spark + 4 dbt + 6 ops/security) when `run_verification.py --all-scenarios` is passed. Standalone CLI (runs all 14 scenarios unless `--scenarios` is supplied):
  ```bash
  uv run python -m benchmarks.ablation_runner --provider fake_replay --output <proof_dir>/ablation_report.md
  ```
  Additional CLI flags: `--max-turns` (default `20`), `--trials` (default `1`), `--scenarios`, `--arms`, `--trace-dir`, `--json-output`, `--checkpoint-file`, `--resume`, and `--min-request-interval` (default `0.0`); rate-limit interruption exits with code `75`.
- **Expected Outcome**: Exit code `0`; `ablation_report.md` compares `Group A (Bare ReAct Baseline)` (marked `(modeled)` via `_NoCacheModelAdapter`, `cache_cost_mode="modeled_no_cache_adapter"`), `Group B (+Context & Lineage)`, and `Group C (Full DataOps-Harness)` on `Verified Fix Rate`, `Safety Interception Rate`, `Avg Turns`, `Token Cost`, `Prompt Cache Hit Rate`, and `Failure Attribution`, with `Evaluation Mode`, `Git SHA`, `DBT_PARTIAL_PARSE`, and `Trials` headers. `run_verification.py` also requires `arm_c.scenarios_passed == len(scenario_ids)`.
- **Durable Proof Artifact**: `ablation_report.md`.

## 7. External `dbt-duckdb` & `dbt-postgres` CLI Lifecycles

- **User Command / Interface**: Build throwaway external repositories with their own `dataops-harness.yaml`, git history, failing `dbt test`, and (for Fix Mode) a bare `origin` remote, then drive the real CLI:
  ```bash
  uv run python -m src.cli run --workspace <ext_repo> --runs-dir <runs> --run-id <run_id> \
    --provider fake_replay --replay-script <script> --dbt-run-results <ext_repo>/target/run_results.json \
    [--mode diagnosis_only]
  uv run python -m src.cli status <run_id> --runs-dir <runs>
  uv run python -m src.cli resume <run_id> --runs-dir <runs> --reject --reason "<feedback>"
  uv run python -m src.cli resume <run_id> --runs-dir <runs> --approve
  ```
- **Expected Outcome**:
  - `dbt-duckdb`: `run` stops at `AWAITING_APPROVAL` with `duckdb` shadow verification green (`passed=true`, `dbt_run_ok=true`, `dbt_test_ok=true`); `resume --reject` re-verifies inline back to `AWAITING_APPROVAL` with `rejection_count=1` and `max_turns=28`; `resume --approve` pushes `dataops-harness/<incident_id>` to the bare remote, creates a mocked `gh` PR (`promotion_mode=github_pr`, `pr_action=created`), and leaves the production checkout, SQL file, and `warehouse.duckdb` untouched.
  - `dbt-postgres`: `run --mode diagnosis_only` returns `DIAGNOSED` with `SqlGuardHook` blocking unsafe SQL, redacted `<EMAIL_...>` pseudonyms, and zero `shadow_*` schemas; the Fix Mode lifecycle exercises `PostgresShadowBackend` in a sanitized `shadow_*` schema (via `build_shadow_schema_name`, adding a SHA-256 suffix for hyphens, uppercase, or long IDs), tears every `shadow_*` schema down, re-verifies inline after rejection back to `AWAITING_APPROVAL`, and opens a mocked PR while leaving `public.mart_daily_revenue` and the production git `HEAD` untouched.
  - The live PostgreSQL half runs automatically on POSIX/WSL when `pgserver` is available; `--skip-postgres` records an explicit skip. Note the `da` + `diagnosis_only` ceiling clamp and explicit `SqlGuardHook` trace assertions for DuckDB/Postgres Fix Mode are verified in `tests/test_external_dual_engine_e2e.py`.
- **Durable Proof Artifact**: `external_e2e.json` (`duckdb.passed=true`, `postgres.diagnosis.status`, `postgres.fix.shadow_backend`, rejection and promotion summaries).

## 8. Approval Daemon (`src.cli serve` + Local Feishu Emulator)

- **User Command / Interface**: `run_verification.py` executes two sequential checks directly inside `<isolated_root>/approval_daemon` using real `src.cli serve` subprocesses and the local Feishu emulator helpers from `tests/test_feishu_adapter.py`:
  - `pause_approve_replay`: prepares an isolated `github_pr` workspace with a bare `origin` remote and fake `gh` CLI (avoiding the 3x redundant `dbt` replays already exercised by `drive_cli_lifecycle` in section 4), starts `src.cli serve` with Feishu emulator env vars, verifies `/healthz`, validates the emitted schema `2.0` card and HMAC signatures, posts a signed approve callback, and replays it.
  - `pause_reject_replay`: prepares an independent paused run via `_create_paused_run`, starts `src.cli serve` against a local Feishu emulator, verifies `/healthz`, posts a signed reject callback, and replays it.
- **Expected Outcome**: Both checks pass with zero failures, skips, or missing results, and zero lingering `src.cli serve` processes reference the sandbox directory.
  - `pause_approve_replay`: `/healthz` returns `200` (`status="ok"`), exactly 1 card is emitted, signed approve transitions the run to `RESOLVED` with 1 `feishu` decision, 1 `run_promoted` event, untouched production `HEAD` and SQL, pushed fix branch on bare `origin`, 1 fake `gh` PR, secret-free notification marker, and audit `outcome="applied"` / `reason="approve_applied"`; replay returns `toast.type="info"` and `outcome="replayed"` with unchanged event/decision/PR/card counts.
  - `pause_reject_replay`: `/healthz` returns `200` (`status="ok"`), signed reject transitions the run to `RUNNING` with `rejection_count=1`, `max_turns=28`, 1 `feishu` decision, 1 `hitl_rejected` event, and audit `reason="reject_applied"`; replay returns `toast.type="info"`, `outcome="replayed"`, and `reason="already_applied"` with unchanged event/decision/card counts.
- **Durable Proof Artifact**: `approval_daemon.json` (`passed=true`, `duration_seconds`, `expected_checks`, `counts`, per-check `checks`, and `lingering_daemon_pids=[]`).

## 9. Remote Spark Shadow Backend (Fake Transport Lifecycle)

- **User Command / Interface**: `run_verification.py` executes two sequential checks directly inside `<isolated_root>/remote_spark` using real `RemoteSparkShadowBackend` and `ShadowOverlayVerifier` backed by `FakeRemoteSparkBackend` helpers imported from `tests/test_remote_spark_protocol.py`:
  - `success_lifecycle`: builds an isolated Spark+dbt repository, patches `spark_jobs/trivial_shadow.py` in a run worktree, and runs `ShadowOverlayVerifier.verify(...)` against a `FakeRemoteSparkBackend` scenario returning shard logs and task metrics.
  - `timeout_cancel_teardown`: runs `ShadowOverlayVerifier.verify(...)` with a deterministic `_FakeClock` and non-terminating poll scenario to force timeout cancellation and cleanup.
- **Expected Outcome**: Both checks pass with zero failures, skips, or missing results, zero leaked shadow directories, and `active_jobs=[]` / `outstanding_jobs=[]`.
  - `success_lifecycle`: `res.passed=true`, `backend_name="remote_spark"`, `oracle_name="default_integrity"` (`passed=true`), safe `dsh-*` job name (`<= 63` chars), exact lifecycle order `submit -> poll -> fetch_logs -> fetch_metrics -> teardown`, matching `logs`, `metrics`, and `evidence` files persisted on disk, `shadow` directory deleted, and zero active/outstanding jobs.
  - `timeout_cancel_teardown`: `res.passed=false` with timeout failure reason, no oracle verdict, `state="timed_out"`, `timed_out=true`, `cancelled=true`, `poll` count `>= 2`, cleanup order `cancel < fetch_logs < fetch_metrics < teardown`, evidence preserved with timeout logs, `shadow` directory deleted, and zero active/outstanding jobs.
- **Durable Proof Artifact**: `remote_spark_e2e.json` (`passed=true`, `duration_seconds`, `expected_checks`, `counts`, per-check `checks`, `active_jobs=[]`, and `outstanding_jobs=[]`).

## 10. ClickHouse Shadow Backend (Optional Live E2E)

- **User Command / Interface**: Set `DATAOPS_CLICKHOUSE_URL` to a reachable ClickHouse HTTP endpoint (with optional `--extra clickhouse` installed for `dbt-clickhouse`), or pass `--skip-clickhouse` to skip explicitly. `run_verification.py` creates a minimal `dbt-clickhouse` project in `<isolated_root>/clickhouse` and an ephemeral `verify_ch_prod_<id>` database so the database in `DATAOPS_CLICKHOUSE_URL` is never mutated.
  - `cost_guard_precheck`: runs `ClickHouseAdapter.execute_readonly` with `ClickHouseCostGuard(max_rows=500)` and `ClickHouseCostGuard(max_bytes=1)` against `verify_ch_prod_<id>.raw_orders`, then flushes and reads `system.query_log`.
  - `shadow_lifecycle_teardown`: runs `ClickHouseShadowBackend` (`prepare_shadow`, `execute_subset`, `diff_against_prod`, and `teardown`) against `verify_ch_prod_<id>` with stale totals for customer IDs `1` and `2` in `mart_revenue`.
- **Expected Outcome**:
  - When skipped via `--skip-clickhouse` or unset `DATAOPS_CLICKHOUSE_URL`, `clickhouse_e2e.json` records `passed=false`, `skipped=true`, `skip_code` (`"flag"` or `"env_unset"`), matching `reason`, `checks=[]`, and `leaked_shadow_databases=[]`. Skipping is rejected when `DATAOPS_CLICKHOUSE_URL` is set without `--skip-clickhouse`.
  - When run live, both checks pass with zero failures, skips, or missing results, `connection` stores only `host`, `port`, `secure`, and `prod_database` (never `password` or `url`), credentials are redacted from errors, `verify_ch_prod_<id>` and `shadow_*` are dropped, and `leaked_shadow_databases=[]`.
  - `cost_guard_precheck`: blocks both probes with `ClickHouseCostGuardError`, records `rows_executed=0`, `bytes_executed=0`, `rows_explain >= 1`, and `bytes_explain >= 1`.
  - `shadow_lifecycle_teardown`: `dbt_passed=true`, `diff_changed_keys=["1", "2"]`, `diff_added_keys=[]`, `diff_removed_keys=[]`, `prod_snapshot_unchanged=true`, `shadow_database_removed=true`, `total_seconds < 180.0`, and `teardown_seconds < 30.0`.
- **Durable Proof Artifact**: `clickhouse_e2e.json` (`passed`, `skipped`, `skip_code`/`reason` when skipped, `duration_seconds`, `expected_checks`, `counts`, `checks`, `connection` when live, and `leaked_shadow_databases=[]`).

## 11. Ephemeral Instance Teardown & Evidence Persistence

- **Expected Outcome**: Temporary `/tmp/dataops-verify-<id>` sandbox is deleted completely and verified absent (`isolated_removed=true`), while all 9 durable proof files remain intact inside `<proof_dir>` (default `/tmp/dataops-harness-proof`), summarized in `verification_summary.md`. `stop_pgserver_cluster` removes `/tmp/pgs_verify_*` best-effort (`ignore_errors=True`); verify zero leftover `/tmp/pgs_verify_*` directories externally after PostgreSQL runs. Live repository `workspace/` and `runs/` are gitignored, so `git status` does not detect writes there.

## Uncovered Surfaces (Verify Separately)

The following user-facing surfaces are outside `run_verification.py` and require their own checks:

- **Remaining approval-plane checks (full `local_replay` dbt Feishu CLI test, `src.cli decision`, direct HTTP `/approvals/<run_id>/decision` invalid-token tests, and Kind Kubernetes deployment)**: local `src.cli serve` + Feishu emulator `pause_approve_replay` (`github_pr`) and `pause_reject_replay` are covered in section 8 (`approval_daemon.json`), while `tests/test_feishu_adapter.py::test_feishu_cli_serve_emulator_pause_approve_e2e`, `tests/test_feishu_adapter.py::test_feishu_cli_serve_emulator_pause_reject_e2e`, `tests/test_approval_daemon.py`, and `tests/kind_approval_e2e.py` remain verified by their dedicated pytest/CI suites.
- **ClickHouse unit, contract, and CI container tests (`dbt-clickhouse`, optional extra `clickhouse`)**: optional live `ClickHouseShadowBackend` E2E verification is covered in section 10 (`clickhouse_e2e.json`) when `DATAOPS_CLICKHOUSE_URL` is configured, while unit, contract, and CI container tests in `tests/test_clickhouse_shadow_backend.py` (including `test_clickhouse_container_live_e2e`) remain verified separately.
- **Live Remote Spark backends (Kubernetes Jobs & Databricks Jobs API 2.2)**: fake-transport `RemoteSparkShadowBackend` lifecycle is covered in section 9 (`remote_spark_e2e.json`), while live Kubernetes Jobs (`src/adapters/kubernetes_spark.py`, `tests/kind_kubernetes_spark_e2e.py`) and live Databricks Jobs API 2.2 (`src/adapters/databricks_spark.py`, `tests/databricks_live_gate.py`) remain verified separately.
- **Workspace seeding & extra CLI flags (`--role`, `--alert`, `--openlineage`, `--dbt-manifest`, `--no-execute`, `--allow-manifestless-fix`)**: `benchmarks/reset_env.py`, `src/cli.py`, `src/adapters/model_adapter.py`.
