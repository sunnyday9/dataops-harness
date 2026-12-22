# ClickHouse Shadow Backend Runbook

`ClickHouseShadowBackend` isolates dbt shadow verification in a per-Run ClickHouse database (`shadow_<run_id>`), runs affected models with `dbt-clickhouse`, diffs outputs against production using read-only SQL, enforces a pre-execution scan cost guard, and drops the shadow database on teardown.

## Prerequisites

- Install the optional ClickHouse extra: `uv sync --locked --extra clickhouse` (provides `dbt-clickhouse>=1.8.0,<1.11.0`).
- Provide connection credentials through an environment variable declared in `dataops-harness.yaml` (`shadow.connection_env`), `DATAOPS_CLICKHOUSE_URL`, or a `type: clickhouse` target in `profiles.yml`. Passwords are sent via the `X-ClickHouse-Key` HTTP header and `DATAOPS_CLICKHOUSE_PASSWORD` env var for dbt — never written to checkpoints or generated `profiles.yml` files.

## Project Manifest Configuration

```yaml
version: 1
sql_dialect: clickhouse
shadow:
  backend: clickhouse
  connection_env: DATAOPS_CLICKHOUSE_URL
  schema_prefix: shadow_
  max_scan_rows: 100000
  max_scan_bytes: 52428800
promotion:
  strategy: github_pr
```

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `sql_dialect` | `str` | discovered | Set to `clickhouse` (also inferred from `shadow.backend: clickhouse` or `profiles.yml`). |
| `shadow.backend` | `str \| None` | `None` | Set to `clickhouse` to enable `ClickHouseShadowBackend`. |
| `shadow.connection_env` | `str \| None` | `None` | Env var holding the ClickHouse HTTP URL; falls back to `DATAOPS_CLICKHOUSE_URL` or `profiles.yml` `type: clickhouse`. |
| `shadow.schema_prefix` | `str` | `"shadow_"` | Database prefix for per-Run isolated shadow databases (`shadow_<run_id>`). |
| `shadow.max_scan_rows` | `int \| None` | `None` | Optional positive cap for estimated and server-side scanned rows. |
| `shadow.max_scan_bytes` | `int \| None` | `None` | Optional positive cap for estimated and server-side scanned uncompressed bytes. |

## Isolation and Teardown

- `prepare_shadow()` creates `shadow_<run_id>` (plus cloned child databases `shadow_<run_id>_<suffix>` for multi-database models) using `ENGINE = Atomic` and rolls back created databases if cloning fails.
- `_validate_dbt_manifest_isolation()` runs before `dbt run` and rejects targets outside `shadow_<run_id>` or `shadow_<run_id>_*`, plus unsafe hooks, `operation` `raw_code` (`on-run-start` / `on-run-end`), direct `{{ macro(...) }}` bodies, double-quoted `"db".t`, comment-separated dots, `DATABASE` DDL, and `prod_*` child database prefixes.
- `metadata["dbt_started"]` stays `False` until cost-guard and manifest isolation checks pass, so failed validation cannot trigger teardown to collect or drop unowned databases.
- `teardown()` runs with a `30 s` default deadline, drops `shadow_<run_id>` and discovered child databases with `DROP DATABASE IF EXISTS ... SYNC`, catches `(ClickHouseError, ValueError)` per database so one bad identifier never blocks dropping the rest, and retains `ctx.shadow_root` if any drop fails.

## Pre-Execution Cost Guard

- `ClickHouseAdapter.execute_readonly(sql)` runs `EXPLAIN ESTIMATE` before executing `SELECT`/`WITH`/`FROM` queries (and queries `system.parts` for `data_uncompressed_bytes` when `max_scan_bytes` is configured). Queries exceeding `max_scan_rows` or `max_scan_bytes` raise `ClickHouseCostGuardError` before the query is sent to ClickHouse.
- `EXPLAIN ESTIMATE` reflects ClickHouse's planned reads, including metadata optimizations such as `optimize_trivial_count_query=1` (a trivial `SELECT count()` on `MergeTree` estimates `0` scanned rows because ClickHouse answers it from part metadata rather than reading row data).
- Server-side `max_rows_to_read`, `max_bytes_to_read`, `read_overflow_mode=throw`, and `readonly=1` settings are also sent on read-only probes as defense in depth.
- `ClickHouseShadowBackend.execute_subset()` checks `system.parts` across `shadow_<run_id>` and all cloned child databases before launching `dbt run`, and passes `max_rows_to_read`, `max_bytes_to_read`, and `read_overflow_mode=throw` via `custom_settings` in the isolated shadow `profiles.yml`.
- **Known boundaries:** trivial `SELECT count()` on `MergeTree` may estimate `0` rows under `optimize_trivial_count_query=1`; mixed MergeTree plus small `numbers()` table-function joins and exotic comment obfuscation rely on server-side `readonly=1`, `max_rows_to_read`, and `max_bytes_to_read` enforcement.

## Promotion Caveats

- **Use `github_pr` for shared ClickHouse clusters.** Configure `promotion.strategy: github_pr` (or `auto` resolving to GitHub) so approved dbt SQL patches flow through code review and CI/CD.
- **`local_replay` updates git files only.** It replays patches inside a local sandbox checkout and never executes ClickHouse DDL/DML backfills or migrations against a cluster.
- **No in-place shadow swap.** `shadow_<run_id>` databases are deleted on teardown and are never promoted via `RENAME TABLE` or `EXCHANGE TABLES`.
- **Handle schema diffs explicitly.** When `compare_clickhouse_relations` reports `schema_changed`, plan explicit migrations or `--full-refresh` backfills outside the harness approval step.
- **Roll out read-only first.** Enable `Diagnosis-Only Mode` before allowing Fix Mode against production ClickHouse clusters.

See [ADR-0009](../adr/0009-clickhouse-shadow-backend.md) for architectural rationale and tradeoffs.

## Container Live E2E

The `clickhouse-shadow` job in `.github/workflows/ci.yml` runs `tests/test_clickhouse_shadow_backend.py` against a pinned `clickhouse/clickhouse-server:24.8` service container.

To run the live test locally against a ClickHouse container in WSL or Docker Desktop:

```bash
docker run -d --name ch-shadow-e2e -p 127.0.0.1:8123:8123 \
  -e CLICKHOUSE_DB=prod_shop \
  -e CLICKHOUSE_USER=default \
  -e CLICKHOUSE_PASSWORD=test-only-password \
  -e CLICKHOUSE_DEFAULT_ACCESS_MANAGEMENT=1 \
  clickhouse/clickhouse-server:24.8

DATAOPS_CLICKHOUSE_URL='http://default:test-only-password@127.0.0.1:8123/prod_shop' \
  uv run --extra clickhouse pytest tests/test_clickhouse_shadow_backend.py -v -rs -s
```

The live E2E asserts:
- Per-Run shadow database creation, `dbt-clickhouse` shadow build/test/diff, and complete teardown (`shadow_<run_id>` absent afterward).
- Zero mutation to `prod_shop` tables/rows.
- Over-budget `SELECT` query rejected before execution with zero matching `QueryFinish` entries in `system.query_log`.
- Build, diff, and teardown complete under `180 s` (`300 s` hard failure ceiling) and teardown under `30 s`.
