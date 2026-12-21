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
```

## Pre-Execution Cost Guard

- `ClickHouseAdapter.execute_readonly(sql)` runs `EXPLAIN ESTIMATE` before executing `SELECT`/`WITH`/`FROM` queries (and queries `system.parts` for `data_uncompressed_bytes` when `max_scan_bytes` is configured). Queries exceeding `max_scan_rows` or `max_scan_bytes` raise `ClickHouseCostGuardError` before the query is sent to ClickHouse.
- `EXPLAIN ESTIMATE` reflects ClickHouse's planned reads, including metadata optimizations such as `optimize_trivial_count_query=1` (a trivial `SELECT count()` on `MergeTree` estimates `0` scanned rows because ClickHouse answers it from part metadata rather than reading row data).
- Server-side `max_rows_to_read`, `max_bytes_to_read`, `read_overflow_mode=throw`, and `readonly=1` settings are also sent on read-only probes as defense in depth.
- `ClickHouseShadowBackend.execute_subset()` checks `system.parts` for the Run's cloned shadow tables before launching `dbt run` and passes `max_rows_to_read` / `max_bytes_to_read` via `custom_settings` in the isolated shadow `profiles.yml`.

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
