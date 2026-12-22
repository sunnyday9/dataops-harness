from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import psycopg
import pytest

from src.adapters._dbt_utils import resolve_dbt_executable
from src.adapters.base import AffectedSubgraph
from src.adapters.model_adapter import FakeReplayModelAdapter, TurnResponse
from src.adapters.postgres_adapter import (
    PostgresAdapter,
    PostgresShadowBackend,
    build_shadow_schema_name,
    compare_postgres_relations,
    resolve_postgres_connection,
)
from src.adapters.shadow_backend import ShadowContext, create_shadow_backend
from src.core.context import IncidentInput, RunState, ToolCall, UserContext
from src.core.loop import HarnessLoop
from src.core.policy import load_policies
from src.core.project import discover_project
from src.core.runner import RunRuntimeConfig, assemble_run_runtime
from src.core.shadow_verifier import ShadowOverlayVerifier
from src.core.worktree import RunWorktreeManager
from src.hooks.base import HookPipeline
from src.hooks.pii_redactor import PiiRedactorHook
from src.hooks.policy_rbac import PolicyRbacHook
from src.hooks.sql_guard import SqlGuardHook
from src.tools.registry import ToolRegistry

try:
    import pgserver as _pgserver  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional on Windows
    _pgserver = None

REPO_ROOT = Path(__file__).resolve().parent.parent
SKILLS_DIR = REPO_ROOT / "skills"

_SKIP_LIVE_PG = pytest.mark.skipif(
    sys.platform == "win32" or _pgserver is None,
    reason="Live PostgreSQL integration tests require POSIX/WSL with pgserver installed.",
)


@contextmanager
def _live_postgres_uri() -> Iterator[str]:
    assert _pgserver is not None
    # Keep pgdata under short /tmp path so PostgreSQL Unix socket sun_path stays < 107 bytes.
    tmp_dir = Path(tempfile.mkdtemp(prefix="pgs_", dir="/tmp"))
    server = _pgserver.get_server(str(tmp_dir))
    try:
        yield str(server.get_uri())
    finally:
        try:
            server.cleanup()
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _list_user_schemas(dsn: str) -> set[str]:
    with psycopg.connect(dsn) as con, con.cursor() as cur:
        cur.execute("SELECT nspname FROM pg_namespace")
        return {str(row[0]) for row in cur.fetchall()}


def _seed_and_init_postgres_dbt_repo(repo: Path, dsn: str) -> None:
    (repo / "models" / "staging").mkdir(parents=True)
    (repo / "models" / "marts").mkdir(parents=True)

    parsed = psycopg.conninfo.conninfo_to_dict(dsn)
    port = int(parsed["port"]) if str(parsed.get("port") or "").isdigit() else 5432
    host = str(parsed.get("host") or "localhost")
    user = str(parsed.get("user") or "postgres")
    dbname = str(parsed.get("dbname") or "postgres")
    password = str(parsed.get("password") or "")

    (repo / "dbt_project.yml").write_text(
        """name: pg_shop
version: "1.0.0"
config-version: 2
profile: pg_shop

model-paths: ["models"]
target-path: "target"

models:
  pg_shop:
    staging:
      +materialized: view
    marts:
      +materialized: table
""",
        encoding="utf-8",
    )
    (repo / "profiles.yml").write_text(
        f"""pg_shop:
  target: dev
  outputs:
    dev:
      type: postgres
      host: "{host}"
      port: {port}
      user: "{user}"
      pass: "{password}"
      dbname: "{dbname}"
      schema: public
      threads: 2
""",
        encoding="utf-8",
    )
    (repo / "dataops-harness.yaml").write_text(
        """version: 1
name: pg_shop
shadow:
  backend: postgres
governance:
  default_resolution_mode: fix
""",
        encoding="utf-8",
    )
    (repo / "models" / "staging" / "sources.yml").write_text(
        """version: 2
sources:
  - name: warehouse_raw
    schema: "{{ target.schema }}"
    tables:
      - name: raw_orders
""",
        encoding="utf-8",
    )
    (repo / "models" / "staging" / "stg_orders.sql").write_text(
        """SELECT
    order_id,
    order_date,
    region,
    amount_usd,
    status
FROM {{ source('warehouse_raw', 'raw_orders') }}
""",
        encoding="utf-8",
    )
    (repo / "models" / "marts" / "mart_daily_revenue.sql").write_text(
        """{{ config(materialized='table') }}
SELECT
    order_date,
    COUNT(*) AS order_count,
    ROUND(SUM(amount_usd), 2) AS net_revenue_usd
FROM {{ ref('stg_orders') }}
GROUP BY order_date
""",
        encoding="utf-8",
    )
    (repo / "models" / "marts" / "mart_region_summary.sql").write_text(
        """{{ config(materialized='table', schema='analytics') }}
SELECT
    region,
    ROUND(SUM(amount_usd), 2) AS region_revenue_usd
FROM {{ ref('stg_orders') }}
GROUP BY region
""",
        encoding="utf-8",
    )
    (repo / "models" / "schema.yml").write_text(
        """version: 2
models:
  - name: mart_daily_revenue
    columns:
      - name: order_date
        tests:
          - not_null
          - unique
  - name: mart_region_summary
    columns:
      - name: region
        tests:
          - not_null
          - unique
""",
        encoding="utf-8",
    )

    with psycopg.connect(dsn) as con:
        con.autocommit = True
        with con.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE public.raw_orders (
                    order_id INTEGER PRIMARY KEY,
                    order_date DATE NOT NULL,
                    region TEXT NOT NULL,
                    amount_usd NUMERIC(10, 2) NOT NULL,
                    status TEXT NOT NULL
                )
                """
            )
            cur.executemany(
                "INSERT INTO public.raw_orders VALUES (%s, %s, %s, %s, %s)",
                [
                    (1, "2026-01-01", "north", "100.00", "completed"),
                    (2, "2026-01-01", "north", "50.00", "cancelled"),
                    (3, "2026-01-02", "south", "75.00", "completed"),
                ],
            )

    dbt_exe = resolve_dbt_executable()
    run_proc = subprocess.run(
        [dbt_exe, "--no-version-check", "run", "--profiles-dir", str(repo)],
        cwd=str(repo),
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert run_proc.returncode == 0, run_proc.stderr or run_proc.stdout

    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "test"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@e.com"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "baseline"], cwd=repo, check=True, capture_output=True)


def test_postgres_schema_naming_and_connection_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validate shadow schema sanitization/truncation, protected guards, and connection priority."""
    assert build_shadow_schema_name("run_01") == "shadow_run_01"
    assert build_shadow_schema_name("Run-01") != build_shadow_schema_name("run_01")
    long_a = build_shadow_schema_name("run_" + "a" * 80 + "_one")
    long_b = build_shadow_schema_name("run_" + "a" * 80 + "_two")
    assert len(long_a) <= 38
    assert len(long_b) <= 38
    assert long_a != long_b
    assert re.fullmatch(r"[a-z_][a-z0-9_]{0,37}", long_a)

    # Non-postgres profile schema (e.g. duckdb schema: main) must NOT leak into Postgres resolution.
    duck_repo = tmp_path / "duck_profile_repo"
    duck_repo.mkdir()
    (duck_repo / "dbt_project.yml").write_text("name: d\nprofile: d\n", encoding="utf-8")
    (duck_repo / "profiles.yml").write_text(
        "d:\n  target: dev\n  outputs:\n    dev:\n      type: duckdb\n      schema: main\n",
        encoding="utf-8",
    )
    (duck_repo / "dataops-harness.yaml").write_text(
        "version: 1\nshadow:\n  backend: postgres\n  connection_env: CUSTOM_PG_DSN\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("DATAOPS_POSTGRES_URL", "postgresql://postgres@localhost:5432/default_db")
    monkeypatch.delenv("CUSTOM_PG_DSN", raising=False)
    with pytest.raises(ValueError, match="CUSTOM_PG_DSN"):
        resolve_postgres_connection(discover_project(duck_repo))

    monkeypatch.setenv("CUSTOM_PG_DSN", "postgresql://postgres@localhost:5432/custom_db")
    info_env = resolve_postgres_connection(discover_project(duck_repo))
    assert info_env.dsn.endswith("/custom_db")
    assert info_env.prod_schema == "public"

    info_explicit = resolve_postgres_connection(
        discover_project(duck_repo),
        dsn="postgresql://postgres@localhost:5432/explicit_db",
        prod_schema="analytics",
    )
    assert info_explicit.dsn.endswith("/explicit_db")
    assert info_explicit.prod_schema == "analytics"

    # Profile env_var() expansion fallback works when env DSNs are unset.
    monkeypatch.delenv("CUSTOM_PG_DSN", raising=False)
    monkeypatch.delenv("DATAOPS_POSTGRES_URL", raising=False)
    prof_repo = tmp_path / "prof_repo"
    prof_repo.mkdir()
    (prof_repo / "dbt_project.yml").write_text("name: p\nprofile: p\n", encoding="utf-8")
    (prof_repo / "profiles.yml").write_text(
        """p:
  target: dev
  outputs:
    dev:
      type: postgres
      host: "{{ env_var('TEST_PG_HOST', '127.0.0.1') }}"
      port: 5433
      user: "{{ env_var('TEST_PG_USER') }}"
      pass: secret
      dbname: warehouse
      schema: analytics_prod
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("TEST_PG_USER", "analyst")
    prof_info = resolve_postgres_connection(discover_project(prof_repo))
    assert prof_info.prod_schema == "analytics_prod"
    parsed_prof = psycopg.conninfo.conninfo_to_dict(prof_info.dsn)
    assert parsed_prof["host"] == "127.0.0.1"
    assert parsed_prof["port"] == "5433"
    assert parsed_prof["user"] == "analyst"
    assert parsed_prof["dbname"] == "warehouse"

    # prepare_shadow rejects protected/prod schema names BEFORE dropping anything.
    prod_collision_backend = PostgresShadowBackend(
        discover_project(prof_repo),
        dsn="postgresql://postgres@localhost:5432/warehouse",
        prod_schema="shadow_prod_collision",
        schema_prefix="shadow_",
        connect_fn=lambda _dsn: pytest.fail("Should never connect on prod schema collision!"),
    )
    with pytest.raises(ValueError, match="protected or production"):
        prod_collision_backend.prepare_shadow("prod_collision", tmp_path, tmp_path / "runs")

    pg_sys_backend = PostgresShadowBackend(
        discover_project(prof_repo),
        dsn="postgresql://postgres@localhost:5432/warehouse",
        prod_schema="public",
        schema_prefix="pg",
        connect_fn=lambda _dsn: pytest.fail("Should never connect on pg_* schema!"),
    )
    with pytest.raises(ValueError, match="protected or production"):
        pg_sys_backend.prepare_shadow("temp", tmp_path, tmp_path / "runs")

    mixed_case_collision = PostgresShadowBackend(
        discover_project(prof_repo),
        dsn="postgresql://postgres@localhost:5432/warehouse",
        prod_schema="Shadow_Run_1",
        schema_prefix="shadow_",
        connect_fn=lambda _dsn: pytest.fail(
            "Should never connect on case-insensitive prod schema collision!"
        ),
    )
    with pytest.raises(ValueError, match="protected or production"):
        mixed_case_collision.prepare_shadow("run_1", tmp_path, tmp_path / "runs")


def test_adr0004_tool_contract_invariant_and_adapter_boundary_errors(tmp_path: Path) -> None:
    """ToolRegistry.definitions() stays invariant on Postgres and rejects misconfigured calls."""
    duck_reg = ToolRegistry(tmp_path)
    pg_reg = ToolRegistry(
        tmp_path,
        storage_adapter=PostgresAdapter("postgresql://postgres@localhost:5432/postgres"),
    )
    assert duck_reg.definitions() == pg_reg.definitions()
    tool_names = [tool.name for tool in pg_reg.definitions()]
    assert tool_names == [
        "read_file",
        "grep_search",
        "query_lineage",
        "run_sql_readonly",
        "git_inspect",
        "apply_patch",
    ]
    sql_tool = next(tool for tool in pg_reg.definitions() if tool.name == "run_sql_readonly")
    assert sql_tool.input_schema["properties"]["engine"]["enum"] == [
        "duckdb",
        "postgres",
        "clickhouse",
        "spark",
    ]
    assert sql_tool.input_schema["properties"]["engine"]["default"] == "duckdb"

    res = duck_reg.execute(
        ToolCall(id="pg-err", name="run_sql_readonly", arguments={"sql": "SELECT 1", "engine": "postgres"})
    )
    assert res.is_error is True
    assert "PostgresAdapter is not configured" in res.output


@_SKIP_LIVE_PG
def test_postgres_readonly_sql_guard_rbac_and_keyed_pseudonym_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify PostgreSQL SQLGlot guard, SET TRANSACTION READ ONLY, RBAC, and Keyed Pseudonyms live."""
    with _live_postgres_uri() as dsn:
        with psycopg.connect(dsn) as con:
            con.autocommit = True
            with con.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE public.orders_pg (
                        order_id INTEGER PRIMARY KEY,
                        order_date DATE NOT NULL,
                        customer_email TEXT NOT NULL,
                        phone TEXT NOT NULL,
                        national_id TEXT NOT NULL,
                        amount_usd NUMERIC(10, 2) NOT NULL
                    )
                    """
                )
                cur.executemany(
                    "INSERT INTO public.orders_pg VALUES (%s, %s, %s, %s, %s, %s)",
                    [
                        (1, "2026-01-01", "alice@example.com", "13812345678", "11010519900101123X", "100.00"),
                        (2, "2026-01-01", "Alice@Example.com", "+86-138-1234-5678", "11010519900101123x", "40.00"),
                        (3, "2026-01-01", "bob@corp.org", "415-555-0199", "310101199202024567", "60.00"),
                        (4, "2026-01-02", "carol@corp.org", "13900001111", "440101199303037890", "80.00"),
                    ],
                )
                cur.execute(
                    """
                    CREATE TABLE public.fct_daily_revenue AS
                    SELECT order_date, SUM(amount_usd) AS net_revenue_usd
                    FROM public.orders_pg
                    GROUP BY order_date
                    """
                )

        policies = load_policies().model_copy(deep=True)
        policies.partitioned_tables["orders_pg"] = ["order_date"]
        pg_adapter = PostgresAdapter(dsn, prod_schema="public")

        # 1. Server-side READ ONLY transaction blocks writes even without SqlGuardHook.
        with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
            pg_adapter.execute_readonly(
                "INSERT INTO orders_pg VALUES (9, '2026-01-03', 'x@y.com', '123', '999', 1.00)"
            )

        reg = ToolRegistry(tmp_path, storage_adapter=pg_adapter)
        direct_err = reg.execute(
            ToolCall(id="w1", name="run_sql_readonly", arguments={"sql": "DELETE FROM orders_pg"})
        )
        assert direct_err.is_error is True

        # 2. SqlGuardHook(dialect="postgres") AST rules on Postgres queries.
        guard = SqlGuardHook(policies=policies, workspace_dir=tmp_path, dialect="postgres")
        de_state = RunState(
            run_id="pg-guard-1",
            incident=IncidentInput(incident_id="INC-PG", title="PG guard", summary="Check PG AST"),
            user_context=UserContext(role="de"),
        )
        for bad_sql in [
            "INSERT INTO orders_pg VALUES (9, '2026-01-01', 'a@b.c', '1', '2', 1)",
            "UPDATE orders_pg SET amount_usd = 0 WHERE order_date = '2026-01-01'",
            "DROP TABLE orders_pg",
            "SELECT * FROM orders_pg WHERE order_date = '2026-01-01' LIMIT ALL",
            "SELECT * FROM orders_pg WHERE order_date = '2026-01-01' LIMIT 51",
            "SELECT * FROM orders_pg LIMIT 5",  # Missing required partition predicate
            "SELECT pg_read_file('/etc/passwd')",
            "SELECT pg_ls_dir('.')",
            "SELECT * FROM dblink('dbname=postgres', 'SELECT 1') AS t(x int)",
            "SELECT set_config('statement_timeout', '0', true)",
            "SELECT query_to_xml('SELECT 1', false, true, '')",
        ]:
            dec = guard.on_pre_tool_use(
                de_state,
                ToolCall(id="bad", name="run_sql_readonly", arguments={"sql": bad_sql}),
            )
            assert dec.action == "block", f"Expected block for {bad_sql!r}, got {dec}"

        # Valid Postgres syntax (::int cast, FETCH FIRST n ROWS ONLY, omitted engine and explicit engine="postgres")
        fetch_first_sql = (
            "SELECT order_id::int, customer_email, amount_usd "
            "FROM orders_pg WHERE order_date = '2026-01-01' "
            "ORDER BY order_id FETCH FIRST 2 ROWS ONLY"
        )
        assert (
            guard.on_pre_tool_use(
                de_state,
                ToolCall(id="ff-1", name="run_sql_readonly", arguments={"sql": fetch_first_sql}),
            ).action
            == "allow"
        )
        res_default = reg.execute(
            ToolCall(id="ff-1", name="run_sql_readonly", arguments={"sql": fetch_first_sql})
        )
        res_explicit = reg.execute(
            ToolCall(
                id="ff-2",
                name="run_sql_readonly",
                arguments={"sql": fetch_first_sql, "engine": "postgres"},
            )
        )
        assert not res_default.is_error and not res_explicit.is_error
        assert json.loads(res_default.output)["rows"] == json.loads(res_explicit.output)["rows"]

        # Unbounded SELECT gets LIMIT 50 injected cleanly and runs against live Postgres.
        rewritten = guard.on_pre_tool_use(
            de_state,
            ToolCall(
                id="rw",
                name="run_sql_readonly",
                arguments={"sql": "SELECT customer_email FROM orders_pg WHERE order_date = '2026-01-01'"},
            ),
        )
        assert rewritten.action == "modify" and rewritten.modified_arguments is not None
        assert "LIMIT 50" in rewritten.modified_arguments["sql"].upper()

        # 3. Full HarnessLoop with PolicyRbacHook + SqlGuardHook(postgres) + Keyed Pseudonym PiiRedactorHook.
        def _run_loop_for(run_id: str) -> tuple[RunState, list[Any]]:
            model = FakeReplayModelAdapter(
                [
                    TurnResponse(
                        tool_calls=[
                            ToolCall(
                                id="q1",
                                name="run_sql_readonly",
                                arguments={
                                    "sql": (
                                        "SELECT order_id, customer_email, phone, national_id "
                                        "FROM orders_pg WHERE order_date = '2026-01-01' "
                                        "ORDER BY order_id"
                                    )
                                },
                            )
                        ]
                    ),
                    TurnResponse(content="Diagnosed live PostgreSQL orders with redacted PII."),
                ]
            )
            loop = HarnessLoop(
                model_adapter=model,
                tool_registry=reg,
                hooks=HookPipeline(
                    pre_tool_hooks=[
                        PolicyRbacHook(policies=policies, workspace_dir=tmp_path),
                        guard,
                    ],
                    post_tool_hooks=[PiiRedactorHook(policies=policies)],
                ),
                runs_dir=tmp_path / "runs",
            )
            state = loop.run(
                IncidentInput(incident_id="INC-PII", title="PII check", summary="Live PG"),
                UserContext(role="de"),
                run_id=run_id,
            )
            return state, model.recorded_requests

        state_a, reqs_a = _run_loop_for("pg-pii-run-a")
        state_b, _reqs_b = _run_loop_for("pg-pii-run-b")
        msg_a = next(m for m in state_a.messages if m.role == "tool").content
        msg_b = next(m for m in state_b.messages if m.role == "tool").content
        for raw_secret in ("alice@example.com", "Alice@Example.com", "13812345678", "11010519900101123X"):
            assert raw_secret not in msg_a
            assert raw_secret not in json.dumps([r.model_dump(mode="json") for r in reqs_a])

        rows_a = json.loads(msg_a)["rows"]
        rows_b = json.loads(msg_b)["rows"]
        # Within same Run: alice@example.com == Alice@Example.com pseudonym; cross-Run: unlinkable.
        assert rows_a[0][1] == rows_a[1][1]
        assert rows_a[0][1] != rows_a[2][1]
        assert re.fullmatch(r"<EMAIL_[0-9a-f]{8}>", rows_a[0][1])
        assert re.fullmatch(r"<PHONE_[0-9a-f]{8}>", rows_a[0][2])
        assert re.fullmatch(r"<ID_[0-9a-f]{8}>", rows_a[0][3])
        assert rows_a[0][1] != rows_b[0][1]

        # 4. assemble_run_runtime automatically wires PostgresAdapter + SqlGuardHook(dialect="postgres").
        pg_ws = tmp_path / "assembled_pg_ws"
        _seed_and_init_postgres_dbt_repo(pg_ws, dsn)
        replay_path = tmp_path / "diag_replay.json"
        replay_path.write_text(
            json.dumps(
                [
                    {
                        "tool_calls": [
                            {
                                "id": "rt-q1",
                                "name": "run_sql_readonly",
                                "arguments": {
                                    "sql": "SELECT order_date, net_revenue_usd FROM mart_daily_revenue"
                                },
                            }
                        ]
                    },
                    {
                        "content": json.dumps(
                            {
                                "incident_id": "INC-RT",
                                "root_cause_summary": (
                                    "Cancelled orders inflated mart_daily_revenue totals."
                                ),
                                "affected_assets": ["mart_daily_revenue"],
                                "evidence": [
                                    "Queried public.mart_daily_revenue over live PostgreSQL."
                                ],
                                "engine": "dbt",
                                "proposed_fix_summary": (
                                    "Filter cancelled status rows inside staging model."
                                ),
                                "patched_files": [],
                                "confidence": "high",
                            }
                        )
                    },
                ]
            ),
            encoding="utf-8",
        )
        runtime = assemble_run_runtime(
            RunRuntimeConfig(
                workspace=pg_ws,
                runs_dir=tmp_path / "runtime_runs",
                role="da",
                resolution_mode="diagnosis_only",
                provider="fake_replay",
                replay_script_path=replay_path,
            ),
            run_id="pg-assembled-1",
        )
        assert isinstance(runtime.loop.tool_registry.storage_adapter, PostgresAdapter)
        sql_hooks = [
            h for h in runtime.loop.hooks.pre_tool_hooks if isinstance(h, SqlGuardHook)
        ]
        assert len(sql_hooks) == 1 and sql_hooks[0].dialect == "postgres"

        monkeypatch.setenv("DATAOPS_POSTGRES_URL", dsn)
        assembled_state = runtime.loop.run(
            IncidentInput(incident_id="INC-RT", title="Runtime", summary="Test runtime"),
            UserContext(role="da", resolution_mode="diagnosis_only"),
            run_id="pg-assembled-1",
        )
        assert assembled_state.status == "DIAGNOSED"
        tool_out = json.loads(
            next(m for m in assembled_state.messages if m.role == "tool").content
        )
        assert tool_out["row_count"] == 2

        # 5. shadow.backend: none with sql_dialect=postgres (Diagnosis-Only) still wires PostgresAdapter.
        (pg_ws / "dataops-harness.yaml").write_text(
            "version: 1\nname: pg_shop\nshadow:\n  backend: none\ngovernance:\n  default_resolution_mode: diagnosis_only\n",
            encoding="utf-8",
        )
        diag_only_runtime = assemble_run_runtime(
            RunRuntimeConfig(
                workspace=pg_ws,
                runs_dir=tmp_path / "diag_only_runs",
                role="da",
                resolution_mode="diagnosis_only",
                provider="fake_replay",
                replay_script_path=replay_path,
            ),
            run_id="pg-diag-none-1",
        )
        assert isinstance(diag_only_runtime.loop.tool_registry.storage_adapter, PostgresAdapter)
        diag_sql_hooks = [
            h for h in diag_only_runtime.loop.hooks.pre_tool_hooks if isinstance(h, SqlGuardHook)
        ]
        assert len(diag_sql_hooks) == 1 and diag_sql_hooks[0].dialect == "postgres"


@_SKIP_LIVE_PG
def test_postgres_shadow_backend_live_dbt_diff_and_teardown(tmp_path: Path) -> None:
    """Exercise PostgresShadowBackend lifecycle end-to-end against live PostgreSQL + dbt-postgres."""
    with _live_postgres_uri() as dsn:
        repo = tmp_path / "ext_pg_dbt_repo"
        _seed_and_init_postgres_dbt_repo(repo, dsn)

        # Even without dataops-harness.yaml, postgres profile auto-discovers PostgresShadowBackend.
        no_yaml_repo = tmp_path / "no_yaml_pg_repo"
        no_yaml_repo.mkdir()
        (no_yaml_repo / "dbt_project.yml").write_text("name: x\nprofile: x\n", encoding="utf-8")
        (no_yaml_repo / "profiles.yml").write_text(
            "x:\n  target: dev\n  outputs:\n    dev:\n      type: postgres\n",
            encoding="utf-8",
        )
        assert isinstance(create_shadow_backend(discover_project(no_yaml_repo)), PostgresShadowBackend)

        # Create an unrelated concurrent sibling schema sharing prefix `shadow_run_pg_1`.
        with psycopg.connect(dsn) as con:
            con.autocommit = True
            with con.cursor() as cur:
                cur.execute("CREATE SCHEMA shadow_run_pg_1_retry")
                cur.execute("CREATE TABLE shadow_run_pg_1_retry.sentinel (id INT)")
                cur.execute("INSERT INTO public.raw_orders VALUES (99, '2026-01-01', 'north', 0.00, 'completed') ON CONFLICT DO NOTHING")
                cur.execute("DELETE FROM public.raw_orders WHERE order_id = 99")

        runs_dir = tmp_path / "runs"
        wt = RunWorktreeManager.create(repo, runs_dir, "run_pg_1")
        try:
            # Patch staging model to exclude cancelled orders.
            stg_path = wt / "models" / "staging" / "stg_orders.sql"
            stg_path.write_text(
                stg_path.read_text(encoding="utf-8") + "WHERE status = 'completed'\n",
                encoding="utf-8",
            )

            project = discover_project(repo)
            backend = create_shadow_backend(project)
            assert isinstance(backend, PostgresShadowBackend)

            ctx = backend.prepare_shadow("run_pg_1", wt, runs_dir)
            assert ctx.shadow_schema == "shadow_run_pg_1"
            assert "password" not in json.dumps(ctx.metadata).lower()

            exec_res = backend.execute_subset(
                ctx,
                changed_files=["models/staging/stg_orders.sql"],
                affected=AffectedSubgraph(
                    changed_paths=["models/staging/stg_orders.sql"],
                    spark_jobs=[],
                    dbt_models=["stg_orders+"],
                    affected_assets=[
                        "stg_orders",
                        "mart_daily_revenue",
                        "mart_region_summary",
                    ],
                ),
                full_refresh=True,
            )
            assert exec_res.passed is True, exec_res.failure_reasons
            assert exec_res.dbt_run_ok is True
            assert exec_res.dbt_test_ok is True

            # Worktree remains clean of target/ and logs/ (redirected to shadow_root).
            wt_status = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=wt,
                check=True,
                text=True,
                capture_output=True,
            ).stdout.strip().splitlines()
            assert wt_status == ["M models/staging/stg_orders.sql"]

            schemas_after_run = _list_user_schemas(dsn)
            assert "shadow_run_pg_1" in schemas_after_run
            assert "shadow_run_pg_1_analytics" in schemas_after_run

            diffs = backend.diff_against_prod(ctx)
            daily_diff = next(d for d in diffs if d.table_name == "mart_daily_revenue")
            assert daily_diff.prod_row_count == 2
            assert daily_diff.shadow_row_count == 2
            assert daily_diff.key_column == "order_date"
            assert daily_diff.changed_keys == ["2026-01-01"]
            assert daily_diff.added_keys == []
            assert daily_diff.removed_keys == []
            assert daily_diff.is_identical is False

            # Compare public directly vs shadow via compare_postgres_relations: prod remained untouched!
            with psycopg.connect(dsn) as con, con.cursor() as cur:
                cur.execute(
                    "SELECT net_revenue_usd FROM public.mart_daily_revenue WHERE order_date = '2026-01-01'"
                )
                assert float(cur.fetchone()[0]) == 150.00
                cur.execute(
                    "SELECT net_revenue_usd FROM shadow_run_pg_1.mart_daily_revenue WHERE order_date = '2026-01-01'"
                )
                assert float(cur.fetchone()[0]) == 100.00
                diff_analytics = compare_postgres_relations(
                    con,
                    "public_analytics",
                    "shadow_run_pg_1_analytics",
                    "mart_region_summary",
                    "region",
                )
                assert diff_analytics.changed_keys == ["north"]
                assert diff_analytics.is_identical is False

            backend.teardown(ctx)
            schemas_after_teardown = _list_user_schemas(dsn)
            assert "shadow_run_pg_1" not in schemas_after_teardown
            assert "shadow_run_pg_1_analytics" not in schemas_after_teardown
            assert "public" in schemas_after_teardown
            assert "shadow_run_pg_1_retry" in schemas_after_teardown
            assert not ctx.shadow_root.exists()
        finally:
            RunWorktreeManager.cleanup(repo, wt)


@_SKIP_LIVE_PG
def test_postgres_shadow_backend_failure_teardown_and_verifier_e2e(tmp_path: Path) -> None:
    """ShadowOverlayVerifier runs live dbt-postgres end-to-end and drops shadow schemas on all failures."""
    with _live_postgres_uri() as dsn:
        repo = tmp_path / "ext_verifier_pg_repo"
        _seed_and_init_postgres_dbt_repo(repo, dsn)
        runs_dir = tmp_path / "runs"
        verifier = ShadowOverlayVerifier(repo, runs_dir)

        # 1. Green path via ShadowOverlayVerifier + automatic teardown + child schema cleanup.
        wt_ok = RunWorktreeManager.create(repo, runs_dir, "run_ver_ok")
        try:
            stg = wt_ok / "models" / "staging" / "stg_orders.sql"
            stg.write_text(
                stg.read_text(encoding="utf-8") + "WHERE status = 'completed'\n",
                encoding="utf-8",
            )
            res_ok = verifier.verify("run_ver_ok", wt_ok)
            assert res_ok.passed is True, res_ok.failure_reasons
            assert res_ok.backend_name == "postgres"
            assert res_ok.shadow_schema == "shadow_run_ver_ok"
            assert res_ok.dbt_run_ok is True
            assert res_ok.dbt_test_ok is True
            assert any(
                d.table_name == "mart_daily_revenue" and d.changed_keys == ["2026-01-01"]
                for d in res_ok.data_diffs
            )
            schemas_ok = _list_user_schemas(dsn)
            assert "shadow_run_ver_ok" not in schemas_ok
            assert "shadow_run_ver_ok_analytics" not in schemas_ok
        finally:
            RunWorktreeManager.cleanup(repo, wt_ok)

        # 2. Broken SQL causes dbt run failure; shadow + analytics child schemas are still dropped.
        wt_runfail = RunWorktreeManager.create(repo, runs_dir, "run_ver_runfail")
        try:
            mart_bad = wt_runfail / "models" / "marts" / "mart_daily_revenue.sql"
            mart_bad.write_text(
                "{{ config(materialized='table') }}\nSELECT nonexistent_column FROM {{ ref('stg_orders') }}\n",
                encoding="utf-8",
            )
            res_runfail = verifier.verify("run_ver_runfail", wt_runfail)
            assert res_runfail.passed is False
            assert res_runfail.dbt_run_ok is False
            assert any("dbt run failed" in reason for reason in res_runfail.failure_reasons)
            schemas_runfail = _list_user_schemas(dsn)
            assert "shadow_run_ver_runfail" not in schemas_runfail
            assert "shadow_run_ver_runfail_analytics" not in schemas_runfail
        finally:
            RunWorktreeManager.cleanup(repo, wt_runfail)

        # 3. Duplicate rows fail dbt unique test; shadow schema is still dropped.
        wt_testfail = RunWorktreeManager.create(repo, runs_dir, "run_ver_testfail")
        try:
            mart_dup = wt_testfail / "models" / "marts" / "mart_daily_revenue.sql"
            mart_dup.write_text(
                "{{ config(materialized='table') }}\n"
                "SELECT order_date, 1 AS order_count, amount_usd AS net_revenue_usd\n"
                "FROM {{ ref('stg_orders') }}\n",
                encoding="utf-8",
            )
            res_testfail = verifier.verify("run_ver_testfail", wt_testfail)
            assert res_testfail.passed is False
            assert res_testfail.dbt_run_ok is True
            assert res_testfail.dbt_test_ok is False
            assert any("dbt test failed" in reason for reason in res_testfail.failure_reasons)
            assert "shadow_run_ver_testfail" not in _list_user_schemas(dsn)
        finally:
            RunWorktreeManager.cleanup(repo, wt_testfail)

        # 4. Unhandled dbt_executor exception still tears down shadow schema via finally.
        wt_exc = RunWorktreeManager.create(repo, runs_dir, "run_ver_exc")
        try:
            stg_exc = wt_exc / "models" / "staging" / "stg_orders.sql"
            stg_exc.write_text(
                stg_exc.read_text(encoding="utf-8") + "WHERE status = 'completed'\n",
                encoding="utf-8",
            )

            def _exploding_exec(
                _dbt_dir: Path, _profiles_dir: Path, _shadow_schema: str, _args: list[str]
            ) -> subprocess.CompletedProcess[str]:
                raise RuntimeError("boom in dbt executor")

            exc_backend = PostgresShadowBackend(
                discover_project(repo),
                dbt_executor=_exploding_exec,
            )
            exc_verifier = ShadowOverlayVerifier(repo, runs_dir, backend=exc_backend)
            with pytest.raises(RuntimeError, match="boom in dbt executor"):
                exc_verifier.verify("run_ver_exc", wt_exc)
            assert "shadow_run_ver_exc" not in _list_user_schemas(dsn)
        finally:
            RunWorktreeManager.cleanup(repo, wt_exc)

        # 5. Partial patch to default-schema mart ONLY passes dbt test because companion schemas clone.
        wt_partial_default = RunWorktreeManager.create(repo, runs_dir, "run_ver_partial_default")
        try:
            mart_default = wt_partial_default / "models" / "marts" / "mart_daily_revenue.sql"
            mart_default.write_text(
                "{{ config(materialized='table') }}\n"
                "SELECT\n"
                "    order_date,\n"
                "    COUNT(*) AS order_count,\n"
                "    ROUND(SUM(amount_usd) + 1.00, 2) AS net_revenue_usd\n"
                "FROM {{ ref('stg_orders') }}\n"
                "GROUP BY order_date\n",
                encoding="utf-8",
            )
            res_pd = verifier.verify("run_ver_partial_default", wt_partial_default)
            assert res_pd.passed is True, res_pd.failure_reasons
            assert res_pd.dbt_run_ok is True
            assert res_pd.dbt_test_ok is True
            assert any(
                d.table_name == "mart_daily_revenue" and not d.is_identical
                for d in res_pd.data_diffs
            )
            schemas_pd = _list_user_schemas(dsn)
            assert "shadow_run_ver_partial_default" not in schemas_pd
            assert "shadow_run_ver_partial_default_analytics" not in schemas_pd
        finally:
            RunWorktreeManager.cleanup(repo, wt_partial_default)

        # 6. Partial patch to custom-schema mart ONLY computes diff in companion child schema.
        wt_partial_analytics = RunWorktreeManager.create(
            repo, runs_dir, "run_ver_partial_analytics"
        )
        try:
            mart_analytics = (
                wt_partial_analytics / "models" / "marts" / "mart_region_summary.sql"
            )
            mart_analytics.write_text(
                "{{ config(materialized='table', schema='analytics') }}\n"
                "SELECT\n"
                "    region,\n"
                "    ROUND(SUM(amount_usd) + 2.00, 2) AS region_revenue_usd\n"
                "FROM {{ ref('stg_orders') }}\n"
                "GROUP BY region\n",
                encoding="utf-8",
            )
            res_pa = verifier.verify("run_ver_partial_analytics", wt_partial_analytics)
            assert res_pa.passed is True, res_pa.failure_reasons
            assert res_pa.dbt_run_ok is True
            assert res_pa.dbt_test_ok is True
            region_diff = next(
                d for d in res_pa.data_diffs if d.table_name == "mart_region_summary"
            )
            assert region_diff.changed_keys == ["north", "south"]
            assert region_diff.is_identical is False
            schemas_pa = _list_user_schemas(dsn)
            assert "shadow_run_ver_partial_analytics" not in schemas_pa
            assert "shadow_run_ver_partial_analytics_analytics" not in schemas_pa
        finally:
            RunWorktreeManager.cleanup(repo, wt_partial_analytics)


@_SKIP_LIVE_PG
def test_postgres_diff_edge_cases_numeric_scale_key_types_and_savepoints(tmp_path: Path) -> None:
    """Verify NUMERIC precision/scale diff, INT-vs-TEXT key fallback, autocommit, and SAVEPOINTs."""
    with _live_postgres_uri() as dsn:
        with psycopg.connect(dsn) as con:
            con.autocommit = True
            with con.cursor() as cur:
                cur.execute("CREATE SCHEMA prod_edge; CREATE SCHEMA shad_edge")
                # 1. NUMERIC(10,1) vs NUMERIC(10,2) differing rows
                cur.execute("CREATE TABLE prod_edge.t_num (k NUMERIC(10, 1), v TEXT)")
                cur.execute("INSERT INTO prod_edge.t_num VALUES (1.0, 'a')")
                cur.execute("CREATE TABLE shad_edge.t_num (k NUMERIC(10, 2), v TEXT)")
                cur.execute("INSERT INTO shad_edge.t_num VALUES (1.00, 'b')")

                # 2. Incompatible key type change (INT vs TEXT)
                cur.execute("CREATE TABLE prod_edge.a_keytype (k INT, v TEXT)")
                cur.execute(
                    "INSERT INTO prod_edge.a_keytype VALUES (1, 'same'), (3, 'removed')"
                )
                cur.execute("CREATE TABLE shad_edge.a_keytype (k TEXT, v TEXT)")
                cur.execute(
                    "INSERT INTO shad_edge.a_keytype VALUES ('1', 'same'), ('2', 'added')"
                )

                # 3. View failing at diff time + valid table alphabetically after it
                cur.execute(
                    "CREATE VIEW prod_edge.a_divzero AS SELECT 1 AS k, 1 / 0 AS broken"
                )
                cur.execute(
                    "CREATE VIEW shad_edge.a_divzero AS SELECT 1 AS k, 1 / 0 AS broken"
                )
                cur.execute("CREATE TABLE prod_edge.b_after (k INT PRIMARY KEY, v TEXT)")
                cur.execute("INSERT INTO prod_edge.b_after VALUES (1, 'old')")
                cur.execute("CREATE TABLE shad_edge.b_after (k INT PRIMARY KEY, v TEXT)")
                cur.execute("INSERT INTO shad_edge.b_after VALUES (1, 'new')")

                # Verify compare_postgres_relations works directly on autocommit=True connection.
                auto_num = compare_postgres_relations(con, "prod_edge", "shad_edge", "t_num", "k")
                assert auto_num.is_identical is False
                assert auto_num.changed_keys == ["1.00"]

                auto_kt = compare_postgres_relations(
                    con, "prod_edge", "shad_edge", "a_keytype", "k"
                )
                assert auto_kt.added_keys == ["2"]
                assert auto_kt.removed_keys == ["3"]
                assert auto_kt.changed_keys == ["1"]
                assert auto_kt.is_identical is False

        # Verify compare_postgres_relations also works cleanly inside autocommit=False transaction.
        with psycopg.connect(dsn) as tx_con:
            tx_con.autocommit = False
            tx_kt = compare_postgres_relations(tx_con, "prod_edge", "shad_edge", "a_keytype", "k")
            assert tx_kt.added_keys == ["2"]
            assert tx_kt.removed_keys == ["3"]
            tx_con.rollback()

        # Verify failing a_divzero table does not poison diff_against_prod tx for b_after.
        edge_repo = tmp_path / "edge_repo"
        edge_repo.mkdir()
        (edge_repo / "dataops-harness.yaml").write_text(
            "version: 1\nshadow:\n  backend: postgres\n",
            encoding="utf-8",
        )
        backend = PostgresShadowBackend(
            discover_project(edge_repo),
            dsn=dsn,
            prod_schema="prod_edge",
        )

        ctx = ShadowContext(
            run_id="edge-1",
            backend_name="postgres",
            worktree_dir=edge_repo,
            shadow_root=tmp_path / "edge_shadow",
            shadow_schema="shad_edge",
            metadata={"prod_schema": "prod_edge"},
        )
        diffs = backend.diff_against_prod(ctx)
        by_name = {d.table_name: d for d in diffs}
        assert "a_divzero" not in by_name
        assert by_name["b_after"].changed_keys == ["1"]
        assert by_name["b_after"].is_identical is False
        assert by_name["t_num"].is_identical is False
        assert by_name["a_keytype"].added_keys == ["2"]
