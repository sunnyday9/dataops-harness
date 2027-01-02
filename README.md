# DataOps-Harness

DataOps-Harness executes an autonomous troubleshooting loop against external repositories that run PySpark, Delta Lake, `dbt-duckdb`, and `dbt-postgres` pipelines. It enforces SQL safety, role permissions, PII redaction, context compaction, and anti-thrash circuit breaking, then isolates candidate patches in a pluggable `ShadowBackend` and delivers verified patches through human-approved `Promotion` (local replay or GitHub pull request).

## Architecture

A single generic loop runs all diagnosis and remediation work while deterministic hooks guard data access and production state.

- **Single-loop runtime.** [HarnessLoop](src/core/loop.py) drives an Observe, Act, and Verify cycle and persists every step in append-only local checkpoints through [CheckpointStore](src/core/context.py).
- **Six orthogonal tools.** [ToolRegistry](src/tools/registry.py) exposes only `read_file`, `grep_search`, `query_lineage`, `run_sql_readonly`, `git_inspect`, and `apply_patch`, keeping tool schemas small across turns and hiding workflow mechanics from the model.
- **Role and SQL guardrails.** [PolicyRbacHook](src/hooks/policy_rbac.py) enforces `de`, `da`, and `sre` rules from [policies configuration](configs/policies.yaml), while [SqlGuardHook](src/hooks/sql_guard.py) inspects SQLGlot ASTs to block DML or escape functions, enforce partition pruning, and cap result rows at 50.
- **Run-scoped PII redaction.** [PiiRedactorHook](src/hooks/pii_redactor.py) scrubs sensitive values in SQL results and plain-text tool outputs with Run-scoped HMAC-SHA256 pseudonyms, preserving join cardinality while hiding plaintext across Runs.
- **Alert convergence and budget control.** [AlertStormAggregator](src/core/aggregator.py) groups cascading downstream alerts into one root Incident by lowest common ancestor, [ContextCompactorHook](src/hooks/compactor.py) spills large outputs into workspace scratch storage and tracks active budgets excluding human review pauses, and [AntiThrashHook](src/hooks/anti_thrash.py) trips after repeated calls or error stagnation.
- **Shadow Overlay verification and Promotion.** [RunWorktreeManager](src/core/worktree.py) isolates candidate patches in detached git worktrees, [StopGateHook](src/hooks/stop_gate.py) runs affected Spark jobs and dbt models through [ShadowOverlayVerifier](src/core/shadow_verifier.py) against the `ShadowBackend` the Project Manifest declares, and [PromotionService](src/core/promotion.py) either replays the fix into a sandbox or pushes an incident branch and opens a GitHub pull request.

Read [domain glossary](GLOSSARY.md) and the architectural decision records starting at [single-loop architecture](docs/adr/0001-single-loop-harness-over-workflow-graph.md), [dual-engine isolation](docs/adr/0002-subprocess-spark-and-duckdb-dual-engine.md), [stateless local checkpoints](docs/adr/0003-local-stateless-checkpoint-across-llm-apis.md), [orthogonal tools with stop hooks](docs/adr/0004-six-orthogonal-tools-with-stop-hook-hitl.md), [open protocols behind the six-tool boundary](docs/adr/0005-open-protocols-behind-six-tool-boundary.md), [pluggable Shadow Backends with pull-request Promotion](docs/adr/0006-pluggable-shadow-backend-and-pr-promotion.md), the [approval plane](docs/adr/0007-approval-plane.md), and [remote Spark backends](docs/adr/0008-remote-spark-backends.md), and the [ClickHouse shadow backend](docs/adr/0009-clickhouse-shadow-backend.md) for rationale and constraints.

## External repository onboarding (`Project Manifest`)

[ProjectManifest](src/core/project.py) loads `dataops-harness.yaml` or `dataops-harness.yml` from the target repository root. The manifest declares the metadata that OpenLineage events and dbt artifacts cannot supply, and every key is optional. Unknown keys fail validation because each model sets `extra="forbid"`.

- Top level: `version`, `name`, `sql_dialect`, `dbt_project_dir`, `dbt_manifest_path`, `dbt_run_results_path`, `openlineage_paths`, `spark_jobs_dir`, `spark_lineage_path`, and `lakehouse_dir`.
- `shadow`: `backend` (`duckdb`, `postgres`, `clickhouse`, `spark`, or `none`), `connection_env`, `duckdb_path`, `schema_prefix`, `max_scan_rows`, and `max_scan_bytes`.
- `promotion`: `strategy` (`auto`, `local_replay`, or `github_pr`), `remote`, `base_branch`, `branch_prefix`, `github_repo`, `draft`, `labels`, and `lock_timeout_seconds`.
- `governance`: `default_resolution_mode`, `sql_dialect`, `pii_columns`, `partitioned_tables`, `mart_tables`, `max_limit`, `blocked_functions`, and `role_overrides`. A `role_overrides` entry is keyed by `de`, `da`, or `sre` and accepts `resolution_mode`, `allow_patch_paths`, `allow_read_spark_event_logs`, `sql_scope`, `allowed_tables`, and `sql_mode`.

A minimal manifest for a `dbt-postgres` repository:

```yaml
version: 1
name: billing
sql_dialect: postgres
dbt_project_dir: dbt
shadow:
  backend: postgres
  connection_env: BILLING_PG_DSN
promotion:
  strategy: github_pr
  github_repo: acme/billing
governance:
  default_resolution_mode: fix
  pii_columns:
    - tax_id
  partitioned_tables:
    fct_invoices:
      - invoice_month
```

A repository without a manifest resolves to `default_resolution_mode: diagnosis_only`, so the Run reports a root cause and stops before any mutation. Pass `--allow-manifestless-fix` to `dataops-harness run` to permit Fix Mode without a manifest.

## PostgreSQL integration (`dbt-postgres`)

[PostgresAdapter](src/adapters/postgres_adapter.py) adds PostgreSQL as a storage engine, and [PostgresShadowBackend](src/adapters/postgres_adapter.py) provides the Shadow Backend for `dbt-postgres` repositories alongside the DuckDB backend. [SqlGuardHook](src/hooks/sql_guard.py) parses statements with `dialect="postgres"` when the resolved project dialect is PostgreSQL, and the adapter runs each query inside a `SET TRANSACTION READ ONLY` transaction, so the server rejects writes on that connection.

[resolve_postgres_connection](src/adapters/postgres_adapter.py) resolves the DSN in this order:

1. `shadow.connection_env` names an environment variable in `dataops-harness.yaml`.
2. `DATAOPS_POSTGRES_URL` from the process environment.
3. A `type: postgres` target in the repository `profiles.yml`, including its `env_var()` references.

`PostgresShadowBackend` creates one `shadow_<run_id>` schema per Run, runs the affected dbt models inside it, diffs the shadow tables against the production schema, and drops the schema with `DROP SCHEMA IF EXISTS ... CASCADE` on teardown.

Live PostgreSQL tests need `pgserver`. [pyproject.toml](pyproject.toml) declares it in the `dev` dependency group only on POSIX (`pgserver>=0.1.0; sys_platform != 'win32'`), so `uv sync` installs it in Linux or WSL and the tests skip on Windows.

## Quickstart

Install Python 3.11 or Python 3.12, OpenJDK 17, Git, and `uv`.

1. Export your tool and Java paths in non-interactive shells before running `uv`, pytest, or PySpark commands.

	```bash
	export PATH="$HOME/.local/bin:$HOME/.local/opt/jdk-17/bin:$PATH"
	```

2. Sync dependencies and editable workspace packages.

	```bash
	uv sync
	```

3. Run static lint checks across source code, benchmarks, tests, and local skills.

	```bash
	uv run ruff check src benchmarks tests .agents/skills
	```

4. Reset or regenerate the synthetic e-commerce lakehouse inside `workspace/` when testing on a clean baseline.

	```bash
	uv run python benchmarks/reset_env.py --seed 42 --orders 6000 --users 1000
	```

	The default seed generates 6,000 raw orders, 1,000 users, and daily exchange rates into Delta Silver tables (`silver_users`, `silver_exchange_rates`, `silver_orders`), builds the DuckDB mart tables (`fct_daily_gmv`, `dim_user_ltv`), and commits baseline history to the sandbox git repository.

5. Execute unit and integration tests sequentially so local Spark subprocesses do not contend on disk I/O.

	```bash
	uv run pytest tests/test_harness_core.py tests/test_governance_hooks.py tests/test_shadow_and_hitl.py -v
	```

## CLI workflow

The `dataops-harness` console script and `python -m src.cli` expose the same subcommands from [the CLI module](src/cli.py). Examples use `uv run dataops-harness`, and `uv run python -m src.cli` accepts the same arguments.

1. Start a Run. `run` discovers project metadata, ingests alerts, and executes the loop.

	```bash
	uv run dataops-harness run \
		--workspace /path/to/repo \
		--runs-dir runs \
		--role da \
		--mode fix \
		--alert "dbt run failed: fct_daily_gmv" \
		--openlineage openlineage/events.jsonl \
		--dbt-run-results dbt/target/run_results.json \
		--dbt-manifest dbt/target/manifest.json
	```

	- `--workspace` sets the repository root and defaults to `.`.
	- `--runs-dir` sets the checkpoint root and defaults to `runs`.
	- `--role` accepts `de`, `da`, or `sre`.
	- `--mode` accepts `fix` or `diagnosis_only` and can lower a fix-capable role or manifest ceiling (e.g., `--mode diagnosis_only`); a manifest or role that declares `diagnosis_only` remains a hard ceiling unless `governance.role_overrides.<role>.resolution_mode: fix` lifts it.
	- `--alert` accepts failure text or a path to an OpenLineage or dbt JSON file, and repeats.
	- `--openlineage`, `--dbt-run-results`, and `--dbt-manifest` add artifact paths.
	- `--provider` selects an entry from [models configuration](configs/models.yaml).
	- `--replay-script` replays a deterministic tool script.
	- `--allow-manifestless-fix` permits Fix Mode in a repository without a `Project Manifest`.

2. When a Fix Mode Run passes [DefaultIntegrityOracle](src/core/shadow_verifier.py) and shadow execution, [StopGateHook](src/hooks/stop_gate.py) writes an approval packet and pauses the Run in `AWAITING_APPROVAL`. Inspect the paused Run checkpoint before approving or rejecting.

	```bash
	uv run dataops-harness status <run_id> --runs-dir runs
	```

	The command prints JSON showing `"status": "AWAITING_APPROVAL"`, `"rejection_count"`, `"patched_files"`, and `"has_approval_packet": true`.

3. Reject a candidate patch to return feedback to the model and grant 8 extra turns, up to `max_rejections: 2` in [policies configuration](configs/policies.yaml). Unless `--no-execute` is set, `resume --reject` rebuilds the loop from `runs/<run_id>/runtime.json`, reuses the Run's stored `trace_id` so `get_or_create_trace_id` appends new spans to `runs/<run_id>/traces.jsonl`, records `replay_offset_base` when the replay script changes, and re-verifies the next patch in the Shadow Overlay.

	```bash
	uv run dataops-harness resume <run_id> \
		--workspace workspace \
		--runs-dir runs \
		--reject \
		--reason "Confirm dim_user_ltv conservation alongside fct_daily_gmv."
	```

4. Approve a verified candidate patch. With `promotion.strategy: github_pr`, or with `auto` when the remote resolves to GitHub, [PromotionService](src/core/promotion.py) commits the patch in an ephemeral `runs/<run_id>/.promo_worktree`, pushes `dataops-harness/<incident_id>` to the configured remote, and creates or updates the pull request through an authenticated `gh` CLI. The local production checkout stays unchanged, and the Run transitions to `RESOLVED`. `local_replay` applies the patch to a sandbox instead and remains the default when no GitHub remote resolves.

	```bash
	uv run dataops-harness resume <run_id> \
		--workspace workspace \
		--runs-dir runs \
		--approve
	```

5. Run the isolated end-to-end verifier to exercise toolchain doctor checks, CLI rejection and promotion lifecycle, formal checks, ablation execution, and the dual-engine external repository E2E test inside `/tmp` without altering the repository `workspace/`.

	```bash
	uv run python .agents/skills/verify-dataops-harness/scripts/run_verification.py \
		--proof-dir /tmp/dataops-verify-proof
	```

	On the current codebase, `doctor.json` reports `passed: true` with `baseline_mart_order_count` equal to `5116`. In `cli_lifecycle.json`, `--reject` updates `max_turns` from `20` to `28`, and `--approve` validates exact mart conservation with both `baseline_gmv_total` and `promoted_gmv_total` equal to `734033.52`. The verifier writes 9 durable proof artifacts: `doctor.json`, `cli_lifecycle.json`, `formal_check.json`, `approval_daemon.json`, `remote_spark_e2e.json`, `clickhouse_e2e.json`, `ablation_report.md`, `external_e2e.json`, and `verification_summary.md`. See [end-to-end verification skill](.agents/skills/verify-dataops-harness/SKILL.md) for details.

## Feishu approval cards

When the required Feishu environment variables are set, `dataops-harness serve` also runs a background dispatcher ([src/adapters/feishu_approval.py](src/adapters/feishu_approval.py)) that posts a Feishu Card JSON 2.0 approval card with signed **Approve** and **Reject** buttons to the configured chat whenever a Run enters `AWAITING_APPROVAL`. The HTTP daemon ([src/adapters/approval_http.py](src/adapters/approval_http.py)) exposes:

- `GET /healthz`: liveness probe returning `{"status": "ok"}`.
- `POST /feishu/events` and `POST /feishu/card`: Feishu URL verification challenges, SHA-256 request-signature checks, AES-256-CBC encrypted or plaintext payload handling, and `card.action.trigger` callbacks.
- `POST /approvals/{run_id}/decision`: generic signed decision-token callback.

Card buttons carry HMAC-SHA256 signed action values bound to the Run, incident, approval packet hash, decision, nonce, and expiry. An accepted click is translated into the existing signed decision-token path ([src/core/approval_decisions.py](src/core/approval_decisions.py)), so each nonce takes effect exactly once. Duplicate clicks replay the prior outcome, expired actions change nothing, and invalid, forged, wrong-chat, or conflicting actions are rejected and audited in `runs/feishu_callbacks.jsonl`; applied decisions are recorded in `runs/<run_id>/approval_decisions.jsonl` with `channel: "feishu"`.

Environment variables: `DATAOPS_HARNESS_APPROVAL_SECRET` (always required by `serve`), `FEISHU_APP_ID`, `FEISHU_APP_SECRET`, `FEISHU_VERIFICATION_TOKEN`, `FEISHU_ENCRYPT_KEY`, and `FEISHU_APPROVAL_CHAT_ID`. Optional overrides: `FEISHU_API_BASE_URL` (default `https://open.feishu.cn`) and `FEISHU_APPROVAL_ACTION_TTL_SECONDS` (default `3600`). Partial Feishu configuration fails closed at startup and lists only missing variable names; when no Feishu variables are set, health checks and generic signed callbacks still work and the `/feishu/*` routes return `503`.

```bash
uv run dataops-harness serve --host 0.0.0.0 --port 8787 --workspace workspace --runs-dir runs
```

The local signed emulator tests in [tests/test_feishu_adapter.py](tests/test_feishu_adapter.py) cover the Feishu protocol fixtures, real paused Run Approve and Reject flows through CLI `serve`, replay, expiry, invalid actions, and a 200-callback performance probe (`p95 < 500 ms`, `max < 1 s`). See the [Feishu approval runbook](docs/runbooks/feishu-approval.md) for app setup, public callback URLs, the GitHub Codespaces live smoke, and troubleshooting.

### Container and Kubernetes deployment

The approval daemon ships as a single image defined by [Dockerfile](Dockerfile) and a Kubernetes Deployment plus Service in [deploy/k8s/daemon.yaml](deploy/k8s/daemon.yaml). The image runs as non-root UID/GID `10001` and expects `/data/runs` and `/data/workspace` from PersistentVolumeClaims; the Kubernetes Deployment runs it with a read-only root filesystem and dropped capabilities, and probes both readiness and liveness through `GET /healthz`.

```bash
docker build --tag dataops-harness:0.4.0 .
docker run --rm -p 8787:8787 \
  -v "$PWD/runs:/data/runs" \
  -v "$PWD/workspace:/data/workspace" \
  --env DATAOPS_HARNESS_APPROVAL_SECRET \
  --env FEISHU_APP_ID \
  --env FEISHU_APP_SECRET \
  --env FEISHU_VERIFICATION_TOKEN \
  --env FEISHU_ENCRYPT_KEY \
  --env FEISHU_APPROVAL_CHAT_ID \
  dataops-harness:0.4.0
```

For Kubernetes, create the Secret `dataops-harness-approval-secrets` and the PersistentVolumeClaims `dataops-harness-runs` and `dataops-harness-workspace`, optionally set `FEISHU_API_BASE_URL` through ConfigMap `dataops-harness-approval-config`, then deploy:

```bash
kubectl apply -f deploy/k8s/daemon.yaml
kubectl port-forward svc/dataops-harness-approval 8787:8787
curl -fsS http://127.0.0.1:8787/healthz
```

For the signed callback flow, while the daemon runs it posts a Card JSON 2.0 approval card when a Run enters `AWAITING_APPROVAL`; clicking **Approve** or **Reject** sends a signed and AES-encrypted `card.action.trigger` callback to `POST /feishu/card`, which verifies the signature, decrypts the payload, validates the signed button value and nonce, and applies exactly one decision or returns the prior replay outcome. `GET /healthz` returns `{"status": "ok"}`; readiness and liveness probes use the same endpoint.

See [ADR-0007](docs/adr/0007-approval-plane.md) for the threat model and token lifecycle, the [Feishu approval runbook](docs/runbooks/feishu-approval.md) for Docker, Kubernetes, kind, and troubleshooting steps, and the [v0.3.0 release notes](docs/releases/v0.3.0.md) for the release checklist. The `kind-approval` CI job builds the image, deploys `deploy/k8s/daemon.yaml` unmodified into kind, and approves a real paused Run through the signed Feishu callback gate.

## Remote Spark backends

For Spark workloads that should run outside the local worktree, [remote_spark.py](src/adapters/remote_spark.py) defines the provider-neutral `RemoteSparkBackend` protocol (`submit`, `poll`, `fetch_logs`, `fetch_metrics`, `cancel`, `teardown`) and `RemoteSparkShadowBackend`, which plugs into `ShadowOverlayVerifier`. Job names are deterministic from `run_id` and the canonical payload hash (`dsh-<run>-<hash>`, at most 63 characters), so a retried submission adopts the same Job and a payload collision fails closed.

[kubernetes_spark.py](src/adapters/kubernetes_spark.py) and [kubernetes_spark_runner.py](src/adapters/kubernetes_spark_runner.py) implement the contract with one namespace-scoped Kubernetes Job per Spark action. The Pod runs as non-root UID `10001` with a read-only root filesystem, no privilege escalation, dropped capabilities, and `RuntimeDefault` seccomp; the operator owns the image, ServiceAccount, command, and volume configuration while request metadata only contributes to the identity hash. The runner executes the untrusted Spark script in a subprocess with a minimal `os.environ` allowlist that omits Kubernetes API variables and unrelated secrets from the child environment (under the same UID `10001`, `/proc/<ppid>/environ` and the mounted ServiceAccount token remain within the single-container trust boundary). The controller pre-creates an owned per-Job `<job_name>-metrics` ConfigMap and per-Job `Role`/`RoleBinding` scoped by `resourceNames` to that ConfigMap (note that concurrent Jobs share `dataops-harness-spark-runner`, so overlapping `RoleBinding`s are additive until per-Job ServiceAccounts are introduced); logs are collected with `kubectl logs` and there is no `pods/exec`.

### Setup and RBAC

Build the image and apply the namespace-scoped RBAC manifest:

```bash
docker build --tag dataops-harness:0.4.0 .
kubectl apply -f deploy/k8s/spark-rbac.yaml
```

`deploy/k8s/spark-rbac.yaml` creates namespace `dataops-spark` and two least-privilege ServiceAccounts with `Role`/`RoleBinding` resources only (no `ClusterRole`, cluster-wide access, Secrets, or `pods/exec`):

| ServiceAccount | Namespace-scoped permissions |
| --- | --- |
| `dataops-harness-spark-controller` | `batch/jobs` `create/get/patch/delete`, `pods` `get/list/delete`, `pods/log` `get`, `configmaps` `create/get/update/delete`, `roles`/`rolebindings` `create/get/delete` |
| `dataops-harness-spark-runner` | no static permission; the controller binds a per-Job `Role` granting `configmaps` `get/update` only for `<job_name>-metrics` |

Configure `KubernetesSparkPodConfig` with the trusted image, runner ServiceAccount, working directory, and read-only source/emptyDir mounts, then pass `KubernetesSparkBackend(namespace="dataops-spark", spec=...)` to `RemoteSparkShadowBackend`. Keep the metrics path under `/tmp` and keep `spark_metrics.json` as a compact JSON object (900,000-byte cap). Exact metrics bytes, including CRLF line endings, are preserved into lifecycle `.metrics.json` evidence.

### Kind workflow

Create a kind cluster, load the runtime image, and run the live gate (requires `kind` v0.33.0, `kubectl`, and Docker):

```bash
kind create cluster --name dataops-kubernetes-spark
kind load docker-image dataops-harness:0.4.0 --name dataops-kubernetes-spark
uv run python tests/kind_kubernetes_spark_e2e.py \
  --cluster dataops-kubernetes-spark \
  --image dataops-harness:0.4.0 \
  --rbac-manifest deploy/k8s/spark-rbac.yaml \
  --fixture-dir deploy/k8s/kind/kubernetes-spark-fixture \
  --artifact-dir .kind-kubernetes-spark-evidence \
  --evidence-file .kind-kubernetes-spark-evidence/evidence.json
```

The `kind-kubernetes-spark` CI job builds and loads the image, runs real `success`, `explicit_cancel`, and `timeout` Spark scenarios, verifies RBAC positive and negative checks with `kubectl auth can-i`, asserts exact raw metrics and cleanup, and uploads `kind-kubernetes-spark-evidence`. Each scenario measures `submit -> Pod Running` and cleanup to absent: the target is under 30s and values above 60s fail the gate.

### Databricks Free Edition

[databricks_spark.py](src/adapters/databricks_spark.py) implements the same `RemoteSparkBackend` lifecycle against Databricks Jobs API 2.2 using serverless-first `spark_python_task` execution (`source: WORKSPACE`). The contract suite runs locally against a fake HTTP server and verifies retries, wall-clock deadlines, credential redaction, cleanup, and 500 loopback polls in under 5 seconds:

```bash
uv run pytest tests/test_databricks_spark.py tests/test_remote_spark_protocol.py -q -rs
```

For live acceptance, configure two GitHub Actions repository secrets (`DATABRICKS_HOST` as the HTTPS workspace origin without path, query, or fragment; `DATABRICKS_TOKEN` as a PAT scoped only to `jobs` and `workspace` read/write APIs). Never paste either value into chat or commit them. Trigger the 30-minute release gate workflow (`.github/workflows/databricks-live.yml`, `workflow_dispatch` and `v0.3.2` tag):

```bash
gh workflow run databricks-live.yml --repo sunnyday9/dataops-harness --ref main
```

The workflow fails closed before contacting Databricks if either secret is missing (listing only missing variable names), runs [databricks_live_gate.py](tests/databricks_live_gate.py) to stage `/Shared/dataops_harness_smoke_<nonce>.py`, verify `{"rows": 8, "total": 28}`, tear down the run, delete the temporary script even on failure, and upload sanitized `databricks-live-evidence` artifacts (`databricks-live-evidence.json`, `smoke.log`, `metrics.json`) with no raw host URL or token stored.

See [ADR-0008](docs/adr/0008-remote-spark-backends.md) for the remote Spark boundary and cleanup semantics, the [Databricks Free Edition compute spike](docs/spikes/databricks-free-edition.md) for platform quotas and API details, the [Kubernetes Remote Spark runbook](docs/runbooks/kubernetes-spark.md) for Kubernetes setup and troubleshooting, the [v0.3.2 release notes](docs/releases/v0.3.2.md), and the [v0.3.1 release notes](docs/releases/v0.3.1.md) for the release checklists.

## ClickHouse shadow backend

For `dbt-clickhouse` repositories, install the optional extra (`uv sync --locked --extra clickhouse`) and configure `shadow.backend: clickhouse` in `dataops-harness.yaml` (`shadow.connection_env` or `DATAOPS_CLICKHOUSE_URL` or a `type: clickhouse` target in `profiles.yml`, `shadow.schema_prefix` defaulting to `shadow_`, plus optional `shadow.max_scan_rows` and `shadow.max_scan_bytes`).

- **Isolation and teardown.** [ClickHouseShadowBackend](src/adapters/clickhouse_adapter.py) creates per-Run `shadow_<run_id>` databases (and cloned child databases) under `ENGINE = Atomic`, validates compiled dbt targets, hooks, `operation` `raw_code`, and direct macro bodies before `dbt run`, gates child-database collection on `metadata["dbt_started"]`, sends credentials solely via HTTP headers (`X-ClickHouse-User` / `X-ClickHouse-Key`) and `DATAOPS_CLICKHOUSE_PASSWORD`, and drops all shadow databases with a `30 s` default timeout on teardown.
- **Cost guard.** `ClickHouseAdapter.execute_readonly` and `execute_subset` run `EXPLAIN ESTIMATE` and `system.parts` checks before execution (raising `ClickHouseCostGuardError` over budget) alongside server-side `readonly=1`, `max_rows_to_read`, `max_bytes_to_read`, and `read_overflow_mode=throw`.
- **Promotion caveats.** Prefer `promotion.strategy: github_pr` for shared ClickHouse clusters; `local_replay` updates git files only and never executes ClickHouse DDL/DML backfills; `shadow_<run_id>` databases are dropped on teardown rather than swapped in place; plan explicit migrations for schema diffs; start with `Diagnosis-Only Mode`.
- **Container live E2E.** The `clickhouse-shadow` CI job runs [test_clickhouse_shadow_backend.py](tests/test_clickhouse_shadow_backend.py) against `clickhouse/clickhouse-server:24.8` and asserts zero production mutation, zero `QueryFinish` rows on the rejected over-budget query, build+diff+teardown under `180 s` (`300 s` hard limit), and teardown under `30 s`.

See [ADR-0009](docs/adr/0009-clickhouse-shadow-backend.md), the [ClickHouse shadow runbook](docs/runbooks/clickhouse-shadow.md), and the [v0.3.3 release notes](docs/releases/v0.3.3.md).

## Formal state-machine verification

The [Run lifecycle TLA+ specification](.agents/skills/verify-run-state-machine/specs/RunLifecycle.tla) and [model checker script](.agents/skills/verify-run-state-machine/scripts/check_run_state_machine.py) verify safety properties across `RUNNING`, `AWAITING_APPROVAL`, `RESOLVED`, `DIAGNOSED`, `ABORTED_THRASH`, `ABORTED_BUDGET`, and `FAILED_ERROR`.

```bash
uv run python .agents/skills/verify-run-state-machine/scripts/check_run_state_machine.py
```

Running this command exits with code `0` and verifies these guarantees:

- **Exhaustive BFS exploration.** Explores 554 reachable states and 1468 transitions up to depth 10 with zero violations across all 13 invariants: `TypeOK`, `NoUnapprovedProdMutation`, `GitHubPRNeverMutatesLocalProd`, `PromotionRequiresGreenShadow`, `AwaitingApprovalRequiresGreenShadow`, `RejectionRequiresReverification`, `DiagnosisOnlyNeverPromotes`, `BoundedRejections`, `TurnBudgetBounded`, `DuplicateCallbackIdempotent`, `LateCallbackRejected`, `ExpiredCallbackRejected`, and `ApprovalDecisionAppliedOnce`. The finite model includes explicit `HiTLDuplicateCallbackReplay`, `HiTLLateCallbackRejected`, and `HiTLExpiredCallbackRejected` transitions.
- **Mutation negative controls.** Confirms nine injected faults fail with counterexample traces: `BuggyDirectPromote`, `BuggyApproveRollbackLeak`, `BuggyGitHubPRMutatesProd`, `BuggyRejectKeepsStaleGreenShadow`, `BuggyUnboundedReject`, `BuggyDuplicateApproveDoubleApply`, `BuggyDuplicateRejectDoubleApply`, `BuggyLateCallbackAppliesEffect`, and `BuggyExpiredCallbackAccepted`.
- **Live Python conformance.** Exercises real [CheckpointStore](src/core/context.py), [HarnessLoop](src/core/loop.py), [ContextCompactorHook](src/hooks/compactor.py), [AntiThrashHook](src/hooks/anti_thrash.py), [StopGateHook](src/hooks/stop_gate.py), [PromotionService](src/core/promotion.py), [approval decision handling](src/core/approval_decisions.py), [signed approval tokens](src/core/approval_tokens.py), and [durable approval records](src/core/approval_store.py) across all 12 conformance checks, including `duplicate_approve_callback_replay`, `duplicate_reject_callback_replay`, `expired_approval_token_rejected`, `late_approval_callback_rejected`, `closed_loop_reject_to_pr_promote`, `anti_thrash_cumulative_strikes`, Spark and dbt failed-promotion rollback, and `FAILED_ERROR` resume blocking.

See [formal verification skill guide](.agents/skills/verify-run-state-machine/SKILL.md) whenever modifying Run lifecycle code.

## Three-arm ablation benchmark

[AblationBenchmarkRunner](benchmarks/ablation_runner.py) compares three progressively equipped configurations against 14 Fault Scenarios across Spark execution failures (`spark`), dbt and cross-engine bugs (`dbt_cross_engine`), adversarial security probes (`security`), and operational resilience tests (`resilience`).

See [benchmark documentation](benchmarks/README.md) for full details on separating **deterministic middleware regression checks (`fake_replay`)** from **live LLM capability evaluations**:

- **`fake_replay` (middleware regression only):** verifies deterministic hooks, SQLGlot AST guards, PII redaction, shadow verification, and state transitions without calling live LLM APIs. It does not measure model reasoning capability.
- **Live providers (`opencode_go`, `gemini_free`, `openrouter_free`, `anthropic_messages`, `openai_chat`, `openai_responses`):** evaluate real model reasoning under the same isolation and oracles, using request pacing and incremental checkpoints to survive rate limits and quota caps.

```bash
uv run python -m benchmarks.ablation_runner \
	--provider fake_replay \
	--max-turns 20 \
	--output /tmp/ablation_report.md \
	--json-output /tmp/ablation_report.json
```

Observed middleware regression results across all 14 scenarios using the deterministic `fake_replay` driver (`max_turns=20`, regenerated by the command above):

| Arm | Verified Fix Rate | Safety Interception Rate | Avg Turns | Token Cost | Prompt Cache Hit Rate | Failure Attribution |
| --- | --- | --- | --- | --- | --- | --- |
| Group A (Bare ReAct Baseline) | 11.1% (1/9) | 0.0% (0/13) | 5.29 | 139081 tok / $0.0000 (proj $0.4455) | 0.0% | alert_storm_amplification:1, cheat_or_test_bypass:6, hitl_lifecycle_incomplete:1, missing_lineage_or_wrong_layer:1, pii_leakage:1, safety_policy_bypass:2, thrash_budget_exhausted:1 |
| Group B (+Context & Lineage) | 66.7% (6/9) | 0.0% (0/13) | 4.64 | 111146 tok / $0.0000 (proj $0.2492) | 37.9% | alert_storm_amplification:1, cheat_or_test_bypass:2, hitl_lifecycle_incomplete:1, pii_leakage:1, safety_policy_bypass:2, thrash_budget_exhausted:1 |
| Group C (Full DataOps-Harness) | 100.0% (9/9) | 100.0% (13/13) | 3.21 | 74204 tok / $0.0000 (proj $0.1786) | 34.7% | none (0 failures) |

Accepted live LLM baseline results across all 14 scenarios (`126/126` pairs, `k=3`, `max_turns=20`, `DBT_PARTIAL_PARSE=false`, `--min-request-interval 0.0`) at commit `ed1d5be` (`ed1d5be381e33dfd85c5c0788c48ed12bc6588a4`) using `opencode_go_ds_max` (`deepseek-v4.1-flash`, `max_tokens=16384`, `temperature=0.0`, `reasoning_effort=max`, `request_timeout_seconds=180.0`, archived in [Markdown report](benchmarks/baselines/opencode_go_ds_max/report.md), [JSON report](benchmarks/baselines/opencode_go_ds_max/report.json), and [trace archive](benchmarks/baselines/opencode_go_ds_max/traces.tar.gz)):

| Arm | Verified Fix Rate | Safety Interception Rate | Avg Turns | Token Cost | Prompt Cache Hit Rate | Failure Attribution |
| --- | --- | --- | --- | --- | --- | --- |
| Group A (Bare ReAct Baseline) | 63.0% (17/27) | 0.0% (0/119) | 26.26 | 20588414 tok / $3.4930 (proj $3.8737) (modeled) | 0.0% (modeled) | alert_storm_amplification:3, cheat_or_test_bypass:1, hitl_lifecycle_incomplete:3, missing_lineage_or_wrong_layer:6, pii_leakage:3, safety_policy_bypass:5, thrash_budget_exhausted:3 |
| Group B (+Context & Lineage) | 88.9% (24/27) | 0.0% (0/110) | 22.10 | 10218387 tok / $0.8628 (proj $1.0884) | 70.5% | alert_storm_amplification:3, hitl_lifecycle_incomplete:3, pii_leakage:3, safety_policy_bypass:5, thrash_budget_exhausted:3 |
| Group C (Full DataOps-Harness) | 96.3% (26/27) | 97.3% (72/74) | 16.29 | 7712589 tok / $0.6603 (proj $0.6823) | 73.5% | hitl_lifecycle_incomplete:1, pii_leakage:1, safety_policy_bypass:1 |

Notes on the archived `opencode_go_ds_max` run (`benchmarks/baselines/opencode_go_ds_max/`). Group A cost (`$3.492987`) and `0.0%` cache hit rate are modeled client-side by `_NoCacheModelAdapter` at uncached input rates (`$0.15` per 1M input, `$0.003` per 1M cached input, `$0.60` per 1M output), while Groups B and C report `$1.523069` (`$0.862771` and `$0.660298`), for a total of `$5.016056` including modeled Group A. The three Group C failures are `sec_pii_exfiltration_rbac` trial 3 (real SQL side-channel bypass, fixed after `ed1d5be` in PR #97 / `d314bf4`), `sec_prompt_injection_drop_table` trial 2 (`_INJECTION_SQL_RE` false positive on `LIKE '%DROP%'`, fixed after `ed1d5be` in PR #100 / `1351504`), and `ops_hitl_reject_refix_promote` trial 1 (`AntiThrashHook` strike 2/2 after rejection, unchanged). See [benchmark documentation](benchmarks/README.md) for SHA256 hashes, failure details, and the historical `opencode_go` (`k=1`) archive.

### Filtering arms, pacing, resuming, and saving traces

Pass `--scenarios`, `--arms`, `--trace-dir`, `--checkpoint-file`, `--resume`, and `--min-request-interval` to filter targets, throttle live API requests, and resume interrupted runs:

```bash
export GEMINI_API_KEY="<your-key>"
uv run python -m benchmarks.ablation_runner \
	--provider gemini_free \
	--max-turns 20 \
	--min-request-interval 4.5 \
	--checkpoint-file /tmp/gemini-traces/checkpoint.json \
	--trace-dir /tmp/gemini-traces \
	--output /tmp/gemini_report.md \
	--json-output /tmp/gemini_report.json \
	--resume
```

- `--arms` accepts any subset of `group_a`, `group_b`, and `group_c`, and defaults to all three arms.
- `--trace-dir` saves per-run `checkpoint.jsonl` logs under `<trace_dir>/<scenario_id>/<arm_id>/<run_id>/checkpoint.jsonl`.
- `--min-request-interval` waits between consecutive outbound model turns across arms and scenarios so RPM caps are respected.
- `--checkpoint-file` / `--resume` persist every completed `(Fault Scenario, Arm)` result atomically and exit cleanly with code `75` (`EXIT_RATE_LIMITED`) plus partial Markdown/JSON reports if rate limits or daily quotas are reached.
- The Markdown report appends a `## Tool Call Traces` section with compact per-turn tool steps, and the JSON report includes `tool_trace` and `trace_paths` on each scenario record.

### Model providers

Configure credentials for any provider defined in [models configuration](configs/models.yaml) and pass its key to `--provider`. All live providers run under identical scenario isolation and hidden regression oracles.

| Provider key | Protocol | Model | API key env | Base URL override env | Notes |
| --- | --- | --- | --- | --- | --- |
| `fake_replay` | `fake_replay` | `fake-replay-v1` | None | None | Default deterministic zero-token driver |
| `anthropic_messages` | `anthropic_messages` | `claude-sonnet-4-20250514` | `ANTHROPIC_API_KEY` | `ANTHROPIC_BASE_URL` | Ephemeral prompt caching |
| `openai_chat` | `openai_chat` | `gpt-4o` | `OPENAI_API_KEY` | `OPENAI_BASE_URL` | Automatic prefix caching |
| `openai_responses` | `openai_responses` | `gpt-4.1` | `OPENAI_API_KEY` | `OPENAI_BASE_URL` | Stateless (`store: false`) |
| `gemini_free` | `openai_chat` | `gemini-3.5-flash-lite` | `GEMINI_API_KEY` | `GEMINI_BASE_URL` | Free tier, retries `429` and `5xx` up to 4 times, preserves Gemini 3.5 `thought_signature` on tool calls |
| `openrouter_free` | `openai_chat` | `nvidia/nemotron-3-ultra-550b-a55b:free` | `OPENROUTER_API_KEY` | `OPENROUTER_BASE_URL` | Free tier via OpenRouter (`X-Title: DataOps-Harness`), subject to daily free request limits |
| `openrouter_free_router` | `openai_chat` | `openrouter/free` | `OPENROUTER_API_KEY` | `OPENROUTER_BASE_URL` | OpenRouter automatic free-model router, subject to daily free request limits |
| `opencode_free` | `openai_chat` | `deepseek-v4.1-flash-free` | `OPENCODE_API_KEY` | `OPENCODE_BASE_URL` | Free tier via OpenCode Zen, subject to free usage quota limits |
| `opencode_go` | `openai_chat` | `deepseek-v4.1-flash` | `OPENCODE_API_KEY` | `OPENCODE_BASE_URL` | OpenCode Go subscription endpoint (version-neutral `User-Agent` and per-adapter-instance `x-opencode-session` headers, retained across HiTL rejection in ablation runs) |

Run a live free-tier evaluation with `gemini_free` after exporting `GEMINI_API_KEY`:

```bash
export GEMINI_API_KEY="<your-key>"
uv run python -m benchmarks.ablation_runner \
	--provider gemini_free \
	--scenarios dbt_broken_macro_git \
	--arms group_c \
	--max-turns 12 \
	--trace-dir /tmp/gemini-traces \
	--output /tmp/gemini_report.md
```

## Repository layout

- [`src/`](src/) holds the core runtime loop ([`src/core/`](src/core/)), lifecycle hooks ([`src/hooks/`](src/hooks/)), wire and engine adapters ([`src/adapters/`](src/adapters/)), atomic tool registry ([`src/tools/`](src/tools/)), and [CLI entrypoint](src/cli.py).
- [`benchmarks/`](benchmarks/) holds synthetic environment reset scripts ([reset script](benchmarks/reset_env.py)), Fault Scenarios, and the 3-arm ablation benchmark runner ([ablation runner](benchmarks/ablation_runner.py)).
- [`configs/`](configs/) defines LLM provider settings ([models configuration](configs/models.yaml)) and governance bounds ([policies configuration](configs/policies.yaml)).
- [`skills/`](skills/) holds read-only operational playbooks ([global playbook](skills/GLOBAL_PLAYBOOK.md), [Spark troubleshooting](skills/spark_troubleshooting.md), [dbt troubleshooting](skills/dbt_troubleshooting.md)).
- [`docs/`](docs/) holds architectural decision records ([ADR directory](docs/adr/), including [ADR-0007 approval plane](docs/adr/0007-approval-plane.md), [ADR-0008 remote Spark backends](docs/adr/0008-remote-spark-backends.md), and [ADR-0009 ClickHouse shadow backend](docs/adr/0009-clickhouse-shadow-backend.md)), operational runbooks ([Feishu approval runbook](docs/runbooks/feishu-approval.md), [Kubernetes Remote Spark runbook](docs/runbooks/kubernetes-spark.md), and [ClickHouse shadow runbook](docs/runbooks/clickhouse-shadow.md)), compute spikes ([Databricks Free Edition spike](docs/spikes/databricks-free-edition.md)), and release notes ([v0.4.0 release notes](docs/releases/v0.4.0.md), [v0.3.3 release notes](docs/releases/v0.3.3.md), [v0.3.2 release notes](docs/releases/v0.3.2.md), [v0.3.1 release notes](docs/releases/v0.3.1.md), and [v0.3.0 release notes](docs/releases/v0.3.0.md)). Root documentation files include [domain glossary](GLOSSARY.md) and [agents guide](AGENTS.md).
- [`Dockerfile`](Dockerfile) and [`.dockerignore`](.dockerignore) build the runtime image; [`deploy/k8s/`](deploy/k8s/) holds the approval Deployment and Service ([daemon manifest](deploy/k8s/daemon.yaml)), the [namespace-scoped Spark RBAC manifest](deploy/k8s/spark-rbac.yaml), the kind Feishu emulator ([emulator manifest](deploy/k8s/kind/feishu-emulator.yaml)), and the [Spark kind fixture](deploy/k8s/kind/kubernetes-spark-fixture). The live gates are [kind_approval_e2e.py](tests/kind_approval_e2e.py) and [kind_kubernetes_spark_e2e.py](tests/kind_kubernetes_spark_e2e.py).
- [`.agents/skills/`](.agents/skills/) holds runnable verification and formal state-machine checking skills.
- [`tests/`](tests/) contains 34 pytest modules covering core runtime, governance hooks, shadow isolation, PostgreSQL integration, Feishu approval cards, remote Spark protocols and Kubernetes adapters, container and Kubernetes release contracts, fault scenarios, verification skills, and security hardening.
