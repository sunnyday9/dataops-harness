---
status: accepted
---

# ClickHouse Shadow Backend: Database Isolation, Cost Guard, and Promotion Caveats

DataOps-Harness v0.3.3 adds ClickHouse support behind the existing `ShadowBackend` and `StorageAdapter` seams (`src/adapters/clickhouse_adapter.py`). Each Run isolates `dbt-clickhouse` shadow execution inside a dedicated `shadow_<run_id>` database (plus cloned child databases `shadow_<run_id>_<suffix>` when models span multiple production databases), guards read-only probes and shadow builds with pre-execution scan estimates plus server-side read limits, verifies output equality with NULL-safe schema-aware multiset diffs, and drops all shadow databases on teardown without mutating production.

## Manifest Configuration

`ManifestShadowConfig` (`src/core/project.py`, `extra="forbid"`) configures ClickHouse inside `dataops-harness.yaml` or `dataops-harness.yml`:

| Field | Type | Default | Role |
| --- | --- | --- | --- |
| `sql_dialect` | `str` | discovered | Set to `clickhouse` (or inferred from `shadow.backend: clickhouse` / `profiles.yml`). |
| `shadow.backend` | `Literal["duckdb", "postgres", "clickhouse", "spark", "none"]` | `None` | Selects `ClickHouseShadowBackend` when set to `clickhouse`. |
| `shadow.connection_env` | `str \| None` | `None` | Env var holding the ClickHouse HTTP URL; falls back to `DATAOPS_CLICKHOUSE_URL` or a `type: clickhouse` target in `profiles.yml`. |
| `shadow.schema_prefix` | `str` | `"shadow_"` | Prefix used by `build_shadow_database_name` for per-Run isolated databases. |
| `shadow.max_scan_rows` | `int \| None` (`> 0`) | `None` | Maximum estimated and server-side scanned rows for read-only probes and shadow dbt runs. |
| `shadow.max_scan_bytes` | `int \| None` (`> 0`) | `None` | Maximum estimated and server-side scanned bytes (uncompressed via `system.parts` and `max_bytes_to_read`). |

Optional `dbt-clickhouse>=1.8.0,<1.11.0` ships under the `clickhouse` extra (`uv sync --locked --extra clickhouse`).

## Isolation and Teardown Semantics

`ClickHouseShadowBackend` enforces database-level isolation across the full `ShadowBackend` lifecycle:

- **Per-Run database creation.** `prepare_shadow` creates `shadow_<run_id>` (and child shadow databases `shadow_<run_id>_<suffix>` derived from production relations) with `ENGINE = Atomic`, clones tables from the corresponding production databases, and rolls back created databases if preparation fails.
- **Manifest isolation validation.** Before invoking `dbt run`, `_validate_dbt_manifest_isolation` checks compiled `database` and `schema` targets (allowing only `shadow_<run_id>` or `shadow_<run_id>_*`), pre/post hooks, `operation` nodes' `raw_code` (`on-run-start` / `on-run-end`), direct `{{ macro(...) }}` bodies in `macros[*].macro_sql` (with cycle guard), double-quoted `"db".table` references, comment-separated dots, bare/quoted `DATABASE` DDL, and `prod_*` child database prefixes.
- **Gated child-DB lifecycle.** `prepare_shadow` initializes `metadata["dbt_started"] = False`. `execute_subset` flips it to `True` only after cost-guard and manifest isolation checks pass, immediately before running dbt commands. Manifest child-database collection runs only when `dbt_started` is true, and ignores `operation` and `enabled: false` nodes so failed validation cannot induce teardown to drop unowned databases.
- **Idempotent bounded teardown.** `teardown` runs under a `30.0`-second default timeout (`_DEFAULT_TEARDOWN_TIMEOUT_SECONDS`), drops `shadow_<run_id>` and discovered child databases with `DROP DATABASE IF EXISTS ... SYNC`, catches `(ClickHouseError, ValueError)` per database so one invalid identifier never prevents dropping remaining shadow databases, and preserves `ctx.shadow_root` on partial teardown failure for inspection and retries.

## Pre-Execution Cost Guard and Transport Safety

- **Pre-execution estimation.** `ClickHouseAdapter.execute_readonly(sql)` strips leading comments cleanly, preserves valid `ORDER BY format, csv` clauses when normalizing trailing `FORMAT`, runs `EXPLAIN ESTIMATE`, and consults `system.parts` for `data_uncompressed_bytes` when `max_scan_bytes` is configured. Over-budget queries raise `ClickHouseCostGuardError` before the query executes.
- **Shadow build guard.** `ClickHouseShadowBackend.execute_subset` sums `system.parts` estimates across `shadow_<run_id>` plus all cloned databases recorded in `cloned_schema_pairs` and `child_databases` before launching `dbt run`.
- **Server-side defense in depth.** Read-only probes send `readonly=1`, `max_execution_time`, `max_rows_to_read`, `max_bytes_to_read`, and `read_overflow_mode=throw`. Shadow `profiles.yml` forwards `max_rows_to_read`, `max_bytes_to_read`, and `read_overflow_mode=throw` through `custom_settings`.
- **Credential redaction and HTTP deadlines.** Passwords are transmitted exclusively via `X-ClickHouse-User` / `X-ClickHouse-Key` HTTP headers and the `DATAOPS_CLICKHOUSE_PASSWORD` env var for dbt — never written to checkpoints or generated `profiles.yml`. HTTP transport uses wall-clock deadlines (`_DeadlineSocket`) and rejects non-finite JSON constants (`NaN`, `Infinity`) and exponent overflows (`1e999`, `-1e999`) via `parse_float` and `parse_constant`.
- **Known intentional boundaries.** `EXPLAIN ESTIMATE` reflects ClickHouse metadata optimizations such as `optimize_trivial_count_query=1` (trivial `SELECT count()` on `MergeTree` estimates `0` rows). Per PR #63 triage, mixed MergeTree plus small `numbers()` table-function joins, exotic comment obfuscation inside `EXPLAIN ANALYZE`, and SQL `''` doubled-quote / uppercase UTF-16 surrogate redaction rely on server-side `readonly=1`, `max_rows_to_read`, and `max_bytes_to_read` rather than brittle custom SQL lexers or overly broad redaction regexes.

## Diff Semantics and Tool Schema

`compare_clickhouse_relations` diffs each shared relation between production and shadow (including child database pairs) by checking:

- Schema equality (`prod_desc != shadow_desc`, catching column additions, removals, renames, and type changes).
- Case-sensitive/resolved key matching and exact row counts.
- NULL-safe multiset row comparison via `toJSONString(tuple(...))`.

In `v0.3.3`, `ToolRegistry.definitions()` updates the `run_sql_readonly` `engine` schema `enum` to `["duckdb", "postgres", "clickhouse", "spark"]` so schema-validated tool calls expose every supported adapter while preserving the invariant 6-tool boundary across all backends. Omitted, `None`, or blank `engine` routes to the configured `storage_adapter`; explicit `engine="duckdb"`, `"postgres"`, or `"clickhouse"` requires the matching adapter instance.

## Promotion Caveats

- **Prefer `github_pr` Promotion.** ClickHouse repositories in Fix Mode should use `promotion.strategy: github_pr` (or `auto` resolving to GitHub) so approved dbt SQL patches go through team review and existing CI/CD rather than modifying shared production databases directly.
- **`local_replay` does not mutate ClickHouse.** Replaying an approved patch locally updates only a sandbox git checkout; it never runs ClickHouse DDL/DML backfills or `ALTER TABLE` migrations against a cluster.
- **No in-place shadow database swap.** `shadow_<run_id>` databases are ephemeral verification artifacts dropped during teardown, never promoted via `RENAME TABLE` or `EXCHANGE TABLES`.
- **Schema changes need explicit migration planning.** When shadow verification reports `schema_changed` (`prod_desc != shadow_desc`), operators must plan backward-compatible migrations or `--full-refresh` backfills in deployment automation after merge.
- **Start with `Diagnosis-Only Mode`.** Shared production ClickHouse clusters should roll out in `diagnosis_only` mode before enabling Fix Mode.

## Container Live Gate and Performance

The `clickhouse-shadow` job in `.github/workflows/ci.yml` installs `--extra clickhouse` and runs `tests/test_clickhouse_shadow_backend.py` against a pinned `clickhouse/clickhouse-server:24.8` service container. It verifies:

- Per-Run database creation, `dbt-clickhouse` build/test/diff, and teardown leaving zero `shadow_<run_id>` databases behind.
- Zero mutation to `prod_shop` tables or rows.
- Over-budget `SELECT` rejected before execution with zero matching `QueryFinish` rows in `system.query_log`.
- Build, diff, and teardown under `180 s` (`300 s` hard failure ceiling) and teardown under `30 s`.

## Alternatives Considered

- **Shared staging database with table suffixes.** Rejected because cross-Run collisions and multi-database dbt targets make cleanup error-prone; per-Run `shadow_<run_id>` databases isolate all models and child databases cleanly under `ENGINE = Atomic`.
- **Server-side limits only without `EXPLAIN ESTIMATE`.** Rejected because letting an oversized query start scanning consumes cluster I/O before throwing; pre-execution estimation rejects over-budget queries with zero `QueryFinish` entries.
- **Promoting shadow databases via `EXCHANGE TABLES`.** Rejected because dbt projects span multiple models, views, and materialized views whose promotion belongs in reviewed CI/CD migrations, not inside the harness approval callback.
- **Full SQL parser for manifest hook scanning.** Rejected to avoid brittle lexer bugs (such as truncating `ORDER BY format, csv`) and excessive complexity; targeted lexical checks plus `dbt_started` gating and server-side `readonly=1` limits provide balanced defense in depth.

## Consequences

- ClickHouse support requires the optional `clickhouse` dependency extra (`dbt-clickhouse>=1.8.0,<1.11.0`) and credentials supplied via environment variables or `profiles.yml`.
- `src/adapters/clickhouse_adapter.py` is added to the `verify-run-state-machine` formal drift watch; any future change must update or verify the sync marker.
- `ToolDefinition` `engine` `enum` now lists all four engines (`duckdb`, `postgres`, `clickhouse`, `spark`), keeping `ToolRegistry.definitions()` identical across backends.
- Existing approval plane, Kubernetes Remote Spark, Databricks Free Edition, and formal model counts (554 reachable states, 1468 explored transitions, 13 invariants, 9 seeded negative controls, 12 live conformance checks) remain unchanged in `v0.3.3`.
