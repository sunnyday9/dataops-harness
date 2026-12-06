from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import psycopg
import pytest

from src.adapters._dbt_utils import resolve_dbt_executable
from src.adapters.base import AffectedSubgraph
from src.adapters.postgres_adapter import (
    PostgresAdapter,
    PostgresShadowBackend,
    build_shadow_schema_name,
    compare_postgres_relations,
    resolve_postgres_connection,
)
from src.core.context import IncidentInput, RunState, ToolCall, UserContext
from src.core.policy import load_policies
from src.core.project import discover_project
from src.core.runner import RunRuntimeConfig, assemble_run_runtime
from src.core.shadow_verifier import ShadowOverlayVerifier
from src.core.worktree import RunWorktreeManager
from src.hooks.policy_rbac import PolicyRbacHook
from src.hooks.sql_guard import SqlGuardHook
from src.tools.registry import ToolRegistry

try:
    import pgserver as _pgserver  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional on Windows
    _pgserver = None

_SKIP_LIVE_PG = pytest.mark.skipif(
    sys.platform == "win32" or _pgserver is None,
    reason="Live PostgreSQL integration tests require POSIX/WSL with pgserver installed.",
)


@contextmanager
def _live_postgres_server() -> Iterator[tuple[str, Path]]:
    assert _pgserver is not None
    tmp_dir = Path(tempfile.mkdtemp(prefix="pgs21_", dir="/tmp"))
    srv = _pgserver.get_server(str(tmp_dir))
    try:
        yield str(srv.get_uri()), tmp_dir
    finally:
        try:
            srv.cleanup()
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _init_git(repo: Path) -> None:
    for cmd in (
        ["git", "init", "-b", "main"],
        ["git", "config", "user.name", "test"],
        ["git", "config", "user.email", "t@e.com"],
        ["git", "add", "."],
        ["git", "commit", "-m", "baseline"],
    ):
        subprocess.run(cmd, cwd=repo, check=True, capture_output=True)


def _write_pg_profiles(
    repo: Path, profile_name: str, dsn: str, schema: str, *, target: str = "dev"
) -> None:
    parsed = psycopg.conninfo.conninfo_to_dict(dsn)
    port = int(parsed["port"]) if str(parsed.get("port") or "").isdigit() else 5432
    host = str(parsed.get("host") or "localhost")
    user = str(parsed.get("user") or "postgres")
    dbname = str(parsed.get("dbname") or "postgres")
    password = str(parsed.get("password") or "")
    (repo / "profiles.yml").write_text(
        f"""{profile_name}:
  target: {target}
  outputs:
    {target}:
      type: postgres
      host: "{host}"
      port: {port}
      user: "{user}"
      pass: "{password}"
      dbname: "{dbname}"
      schema: {schema}
      threads: 2
""",
        encoding="utf-8",
    )


def test_f2_f5_shadow_schema_names_avoid_collision_and_keep_suffix_headroom(
    tmp_path: Path,
) -> None:
    """F2/F5: distinct sanitized run_ids stay distinct, keep headroom, and guard prod_schema_*."""
    assert build_shadow_schema_name("run_01") == "shadow_run_01"
    s_hyphen = build_shadow_schema_name("run-1")
    s_under = build_shadow_schema_name("run_1")
    assert s_hyphen != s_under
    assert len(s_hyphen) <= 38
    assert len(s_under) <= 38

    s_upper = build_shadow_schema_name("Run-01")
    s_lower_hyphen = build_shadow_schema_name("run-01")
    assert s_upper != s_lower_hyphen

    long_schema = build_shadow_schema_name("run_" + "x" * 55)
    assert len(long_schema) <= 38

    repo = tmp_path / "comp_guard"
    repo.mkdir()
    (repo / "dataops-harness.yaml").write_text("version: 1\nshadow:\n  backend: postgres\n")
    backend = PostgresShadowBackend(
        discover_project(repo),
        dsn="postgresql://postgres@localhost:5432/postgres",
        prod_schema="shadow",
        connect_fn=lambda _dsn: pytest.fail("Should refuse companion prod collision before connect"),
    )
    with pytest.raises(ValueError, match="protected or production"):
        backend.prepare_shadow("analytics", repo, tmp_path / "runs")


def test_f9_profiles_env_var_unquoted_numeric_filters_and_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F9: resolve_postgres_connection supports unquoted Jinja, numeric defaults, filters, and target."""
    monkeypatch.delenv("DATAOPS_POSTGRES_URL", raising=False)
    monkeypatch.delenv("F9_HOST", raising=False)
    monkeypatch.delenv("F9_PORT", raising=False)
    monkeypatch.delenv("F9_TGT", raising=False)
    monkeypatch.setenv("F9_USER", "real_analyst")

    r_unq = tmp_path / "r_unq"
    r_unq.mkdir()
    (r_unq / "dbt_project.yml").write_text("name: p9\nprofile: p9\n", encoding="utf-8")
    (r_unq / "profiles.yml").write_text(
        """p9:
  target: "{{ env_var('F9_TGT', 'prod') }}"
  outputs:
    dev:
      type: postgres
      host: wrong-dev-host
      dbname: wrong_db
      schema: dev_s
    prod:
      type: postgres
      host: {{ env_var('F9_HOST', '127.0.0.1') }}
      port: "{{ env_var('F9_PORT', 5433) }}"
      user: {{ env_var('F9_USER', 'fallback') }}
      dbname: warehouse_prod
      schema: analytics_prod
""",
        encoding="utf-8",
    )
    info = resolve_postgres_connection(discover_project(r_unq))
    assert info.target_name == "prod"
    assert info.prod_schema == "analytics_prod"
    parsed = psycopg.conninfo.conninfo_to_dict(info.dsn)
    assert parsed["host"] == "127.0.0.1"
    assert parsed["port"] == "5433"
    assert parsed["user"] == "real_analyst"
    assert parsed["dbname"] == "warehouse_prod"

    r_flt = tmp_path / "r_flt"
    r_flt.mkdir()
    (r_flt / "dbt_project.yml").write_text("name: p9f\nprofile: p9f\n", encoding="utf-8")
    (r_flt / "profiles.yml").write_text(
        """p9f:
  target: dev
  outputs:
    dev:
      type: postgres
      host: 127.0.0.1
      port: "{{ env_var('F9_PORT', '5434') | as_number }}"
      user: postgres
      dbname: postgres
      schema: public
""",
        encoding="utf-8",
    )
    info_flt = resolve_postgres_connection(discover_project(r_flt))
    assert psycopg.conninfo.conninfo_to_dict(info_flt.dsn)["port"] == "5434"


def test_f12_assemble_run_runtime_aligns_rbac_and_sql_guard_postgres_dialect(
    tmp_path: Path,
) -> None:
    """F12: PolicyRbacHook receives dialect='postgres' alongside SqlGuardHook."""
    repo = tmp_path / "r12"
    (repo / "models" / "marts").mkdir(parents=True)
    (repo / "dbt_project.yml").write_text("name: p12\nprofile: p12\n", encoding="utf-8")
    (repo / "profiles.yml").write_text(
        "p12:\n  target: dev\n  outputs:\n    dev:\n      type: duckdb\n      path: local.duckdb\n",
        encoding="utf-8",
    )
    (repo / "models" / "marts" / "mart_a.sql").write_text("SELECT 1 AS id\n", encoding="utf-8")
    (repo / "dataops-harness.yaml").write_text(
        "version: 1\nshadow:\n  backend: postgres\ngovernance:\n  mart_tables:\n    - mart_a\n",
        encoding="utf-8",
    )
    replay = tmp_path / "replay.json"
    replay.write_text('[{"content": "ok"}]', encoding="utf-8")

    rt = assemble_run_runtime(
        RunRuntimeConfig(
            workspace=repo,
            runs_dir=tmp_path / "runs",
            role="da",
            resolution_mode="diagnosis_only",
            provider="fake_replay",
            replay_script_path=replay,
        ),
        run_id="r12",
    )
    rbac = next(h for h in rt.loop.hooks.pre_tool_hooks if isinstance(h, PolicyRbacHook))
    guard = next(h for h in rt.loop.hooks.pre_tool_hooks if isinstance(h, SqlGuardHook))
    assert rbac.dialect == "postgres"
    assert guard.dialect == "postgres"

    state = RunState(
        run_id="r12",
        incident=IncidentInput(incident_id="I12", title="t", summary="s"),
        user_context=UserContext(role="da"),
    )
    for pg_sql in (
        "SELECT COUNT(*) FROM mart_a WHERE payload ?| array['a','b']",
        "SELECT COUNT(*) FROM mart_a WHERE col ~ '^foo'",
        "SELECT COUNT(*) FROM mart_a WHERE doc @@ to_tsquery('english', 'bar')",
    ):
        call = ToolCall(id="q", name="run_sql_readonly", arguments={"sql": pg_sql})
        assert rbac.on_pre_tool_use(state, call).action == "allow", pg_sql
        assert guard.on_pre_tool_use(state, call).action == "allow", pg_sql


def test_f13_f14_sql_guard_blocks_with_ties_system_views_side_effects_allows_fetch_row(
    tmp_path: Path,
) -> None:
    """F13/F14: Block WITH TIES/PERCENT/pg_settings/pg_config/pg_stat_activity/side-effect funcs."""
    guard = SqlGuardHook(policies=load_policies(), workspace_dir=tmp_path, dialect="postgres")
    state = RunState(
        run_id="r13",
        incident=IncidentInput(incident_id="I13", title="t", summary="s"),
        user_context=UserContext(role="de"),
    )

    assert (
        guard.on_pre_tool_use(
            state,
            ToolCall(
                id="ok1",
                name="run_sql_readonly",
                arguments={"sql": "SELECT 1 FETCH FIRST ROW ONLY"},
            ),
        ).action
        == "allow"
    )

    blocked_queries = [
        "SELECT id, grp FROM unpart_tbl ORDER BY grp FETCH FIRST 50 ROWS WITH TIES",
        "SELECT id FROM unpart_tbl ORDER BY id FETCH FIRST 10 PERCENT ROWS ONLY",
        "SELECT name, setting FROM pg_settings WHERE name = 'data_directory'",
        "SELECT * FROM pg_file_settings",
        "SELECT * FROM pg_hba_file_rules",
        "SELECT pid, query FROM pg_stat_activity",
        "SELECT * FROM pg_config()",
        "SELECT pg_advisory_lock(12345)",
        "SELECT pg_try_advisory_lock(1)",
        "SELECT pg_notify('chan', 'msg')",
        "SELECT pg_sleep(1)",
    ]
    for query in blocked_queries:
        dec = guard.on_pre_tool_use(
            state, ToolCall(id="bad", name="run_sql_readonly", arguments={"sql": query})
        )
        assert dec.action == "block", f"Expected block for {query!r}, got {dec}"


@_SKIP_LIVE_PG
def test_f1_target_prod_and_custom_generate_schema_name_isolation_live(tmp_path: Path) -> None:
    """F1: Shadow never mutates prod schemas under target: prod or custom generate_schema_name."""
    with _live_postgres_server() as (dsn, _pgdir):
        dbt_exe = resolve_dbt_executable()

        # C1a: official dbt macro (`target.name == 'prod' -> custom_schema_name`) with target: prod.
        repo_a = tmp_path / "repo_c1a"
        (repo_a / "models" / "marts").mkdir(parents=True)
        (repo_a / "macros").mkdir(parents=True)
        (repo_a / "dbt_project.yml").write_text(
            'name: app_a\nversion: "1.0"\nconfig-version: 2\nprofile: app_a\n'
            'model-paths: ["models"]\nmacro-paths: ["macros"]\ntarget-path: "target"\n',
            encoding="utf-8",
        )
        _write_pg_profiles(repo_a, "app_a", dsn, "app_default_a", target="prod")
        (repo_a / "dataops-harness.yaml").write_text(
            "version: 1\nshadow:\n  backend: postgres\ngovernance:\n  default_resolution_mode: fix\n",
            encoding="utf-8",
        )
        (repo_a / "macros" / "generate_schema_name.sql").write_text(
            "{% macro generate_schema_name(custom_schema_name, node) -%}\n"
            "  {%- if custom_schema_name is none -%}{{ target.schema }}\n"
            "  {%- elif target.name == 'prod' -%}{{ custom_schema_name | trim }}\n"
            "  {%- else -%}{{ target.schema }}_{{ custom_schema_name | trim }}{%- endif -%}\n"
            "{%- endmacro %}\n",
            encoding="utf-8",
        )
        (repo_a / "models" / "marts" / "mart_sales.sql").write_text(
            "{{ config(materialized='table', schema='prod_analytics_a') }}\n"
            "SELECT 1 AS id, 100 AS revenue\n",
            encoding="utf-8",
        )
        with psycopg.connect(dsn) as con:
            con.autocommit = True
            con.execute("CREATE SCHEMA app_default_a")
        proc_a = subprocess.run(
            [dbt_exe, "--no-version-check", "run", "--profiles-dir", str(repo_a)],
            cwd=repo_a,
            text=True,
            capture_output=True,
            check=False,
        )
        assert proc_a.returncode == 0, proc_a.stderr or proc_a.stdout
        _init_git(repo_a)

        runs_a = tmp_path / "runs_a"
        wt_a = RunWorktreeManager.create(repo_a, runs_a, "run_c1a")
        try:
            (wt_a / "models" / "marts" / "mart_sales.sql").write_text(
                "{{ config(materialized='table', schema='prod_analytics_a') }}\n"
                "SELECT 1 AS id, 250 AS revenue\n",
                encoding="utf-8",
            )
            res_a = ShadowOverlayVerifier(repo_a, runs_a).verify("run_c1a", wt_a)
            assert res_a.passed is True, res_a.failure_reasons
            assert any(
                d.table_name == "mart_sales" and d.changed_keys == ["1"] and not d.is_identical
                for d in res_a.data_diffs
            )
            with psycopg.connect(dsn) as con:
                prod_rev = con.execute("SELECT revenue FROM prod_analytics_a.mart_sales").fetchone()[0]
                assert prod_rev == 100
        finally:
            RunWorktreeManager.cleanup(repo_a, wt_a)

        # C1b: unconditional macro hardcoding custom_schema_name must fail preflight without mutating prod.
        repo_b = tmp_path / "repo_c1b"
        (repo_b / "models" / "marts").mkdir(parents=True)
        (repo_b / "macros").mkdir(parents=True)
        (repo_b / "dbt_project.yml").write_text(
            'name: app_b\nversion: "1.0"\nconfig-version: 2\nprofile: app_b\n'
            'model-paths: ["models"]\nmacro-paths: ["macros"]\ntarget-path: "target"\n',
            encoding="utf-8",
        )
        _write_pg_profiles(repo_b, "app_b", dsn, "app_default_b", target="dev")
        (repo_b / "dataops-harness.yaml").write_text(
            "version: 1\nshadow:\n  backend: postgres\ngovernance:\n  default_resolution_mode: fix\n",
            encoding="utf-8",
        )
        (repo_b / "macros" / "generate_schema_name.sql").write_text(
            "{% macro generate_schema_name(custom_schema_name, node) -%}\n"
            "  {%- if custom_schema_name is none -%}{{ target.schema }}\n"
            "  {%- else -%}{{ custom_schema_name | trim }}{%- endif -%}\n"
            "{%- endmacro %}\n",
            encoding="utf-8",
        )
        (repo_b / "models" / "marts" / "mart_custom.sql").write_text(
            "{{ config(materialized='table', schema='prod_analytics_b') }}\n"
            "SELECT 1 AS id, 'PROD_ORIGINAL' AS tag\n",
            encoding="utf-8",
        )
        with psycopg.connect(dsn) as con:
            con.autocommit = True
            con.execute("CREATE SCHEMA app_default_b")
        proc_b = subprocess.run(
            [dbt_exe, "--no-version-check", "run", "--profiles-dir", str(repo_b)],
            cwd=repo_b,
            text=True,
            capture_output=True,
            check=False,
        )
        assert proc_b.returncode == 0, proc_b.stderr or proc_b.stdout
        _init_git(repo_b)

        runs_b = tmp_path / "runs_b"
        wt_b = RunWorktreeManager.create(repo_b, runs_b, "run_c1b")
        try:
            (wt_b / "models" / "marts" / "mart_custom.sql").write_text(
                "{{ config(materialized='table', schema='prod_analytics_b') }}\n"
                "SELECT 1 AS id, 'SHADOW_OVERWROTE_PROD' AS tag\n",
                encoding="utf-8",
            )
            res_b = ShadowOverlayVerifier(repo_b, runs_b).verify("run_c1b", wt_b)
            assert res_b.passed is False
            assert any("Shadow isolation violation" in reason for reason in res_b.failure_reasons)
            with psycopg.connect(dsn) as con:
                prod_tag = con.execute("SELECT tag FROM prod_analytics_b.mart_custom").fetchone()[0]
                assert prod_tag == "PROD_ORIGINAL"
        finally:
            RunWorktreeManager.cleanup(repo_b, wt_b)


@_SKIP_LIVE_PG
def test_f2_f3_f4_f8_prepare_shadow_isolation_views_mvs_and_case_live(tmp_path: Path) -> None:
    """F2/F3/F4/F8: concurrent run_id isolation, broken views, materialized views, and schema casing."""
    with _live_postgres_server() as (dsn, _pgdir):
        dbt_exe = resolve_dbt_executable()

        # F2 live: concurrent run-1 vs run_1 do not drop each other's schemas.
        base_repo = tmp_path / "repo_f2"
        base_repo.mkdir()
        (base_repo / "dataops-harness.yaml").write_text("version: 1\nshadow:\n  backend: postgres\n")
        with psycopg.connect(dsn) as con:
            con.autocommit = True
            con.execute("CREATE SCHEMA prod_f2")
        be_f2 = PostgresShadowBackend(discover_project(base_repo), dsn=dsn, prod_schema="prod_f2")
        ctx_1 = be_f2.prepare_shadow("run-1", base_repo, tmp_path / "runs_f2")
        with psycopg.connect(dsn) as con:
            con.autocommit = True
            con.execute(f"CREATE TABLE {ctx_1.shadow_schema}.in_flight_work (x INT)")
        ctx_2 = be_f2.prepare_shadow("run_1", base_repo, tmp_path / "runs_f2")
        assert ctx_1.shadow_schema != ctx_2.shadow_schema
        with psycopg.connect(dsn) as con:
            assert (
                con.execute(
                    "SELECT to_regclass(%s)", (f"{ctx_1.shadow_schema}.in_flight_work",)
                ).fetchone()[0]
                is not None
            )
        be_f2.teardown(ctx_1)
        be_f2.teardown(ctx_2)

        # F8 live: mixed-case prod_schema='Public' clones tables cleanly.
        with psycopg.connect(dsn) as con:
            con.autocommit = True
            con.execute("CREATE TABLE public.orders_f8 (id INT PRIMARY KEY, val TEXT)")
            con.execute("INSERT INTO public.orders_f8 VALUES (1, 'prod')")
        be_f8 = PostgresShadowBackend(discover_project(base_repo), dsn=dsn, prod_schema="Public")
        ctx_f8 = be_f8.prepare_shadow("run_f8", base_repo, tmp_path / "runs_f8")
        try:
            assert "orders_f8" in ctx_f8.metadata["cloned_relations"]
            assert ctx_f8.metadata["prod_schema"] == "public"
            with psycopg.connect(dsn) as con:
                con.autocommit = True
                con.execute(f"UPDATE {ctx_f8.shadow_schema}.orders_f8 SET val = 'shadow' WHERE id = 1")
            diffs_f8 = be_f8.diff_against_prod(ctx_f8)
            assert any(
                d.table_name == "orders_f8" and d.changed_keys == ["1"] and not d.is_identical
                for d in diffs_f8
            )
        finally:
            be_f8.teardown(ctx_f8)

        # F3 live: broken production VIEW (100/denom) does not crash prepare_shadow; fix verifies cleanly.
        repo_v = tmp_path / "repo_view"
        (repo_v / "models" / "staging").mkdir(parents=True)
        (repo_v / "dbt_project.yml").write_text(
            'name: vapp\nversion: "1.0"\nconfig-version: 2\nprofile: vapp\n'
            'model-paths: ["models"]\nmodels:\n  vapp:\n    staging:\n      +materialized: view\n',
            encoding="utf-8",
        )
        _write_pg_profiles(repo_v, "vapp", dsn, "prod_f3")
        (repo_v / "dataops-harness.yaml").write_text(
            "version: 1\nshadow:\n  backend: postgres\ngovernance:\n  default_resolution_mode: fix\n",
            encoding="utf-8",
        )
        (repo_v / "models" / "staging" / "sources.yml").write_text(
            'version: 2\nsources:\n  - name: raw\n    schema: "{{ target.schema }}"\n'
            "    tables:\n      - name: raw_items\n",
            encoding="utf-8",
        )
        (repo_v / "models" / "staging" / "stg_items.sql").write_text(
            "SELECT id, 100 / denom AS price FROM {{ source('raw', 'raw_items') }}\n",
            encoding="utf-8",
        )
        with psycopg.connect(dsn) as con:
            con.autocommit = True
            con.execute("CREATE SCHEMA prod_f3")
            con.execute("CREATE TABLE prod_f3.raw_items (id INT PRIMARY KEY, denom INT NOT NULL)")
            con.execute("INSERT INTO prod_f3.raw_items VALUES (1, 2), (2, 0)")
        subprocess.run(
            [dbt_exe, "--no-version-check", "run", "--profiles-dir", str(repo_v)],
            cwd=repo_v,
            capture_output=True,
            check=True,
        )
        _init_git(repo_v)
        runs_v = tmp_path / "runs_v"
        wt_v = RunWorktreeManager.create(repo_v, runs_v, "run_f3")
        try:
            (wt_v / "models" / "staging" / "stg_items.sql").write_text(
                "SELECT id, 100 / NULLIF(denom, 0) AS price FROM {{ source('raw', 'raw_items') }}\n",
                encoding="utf-8",
            )
            res_v = ShadowOverlayVerifier(repo_v, runs_v).verify("run_f3", wt_v)
            assert res_v.passed is True, res_v.failure_reasons
        finally:
            RunWorktreeManager.cleanup(repo_v, wt_v)

        # F4 live: MATERIALIZED VIEW cloned, usable downstream in dbt, and diffed accurately.
        repo_mv = tmp_path / "repo_mv"
        (repo_mv / "models" / "marts").mkdir(parents=True)
        (repo_mv / "dbt_project.yml").write_text(
            'name: mvapp\nversion: "1.0"\nconfig-version: 2\nprofile: mvapp\nmodel-paths: ["models"]\n',
            encoding="utf-8",
        )
        _write_pg_profiles(repo_mv, "mvapp", dsn, "prod_f4")
        (repo_mv / "dataops-harness.yaml").write_text(
            "version: 1\nshadow:\n  backend: postgres\ngovernance:\n  default_resolution_mode: fix\n",
            encoding="utf-8",
        )
        (repo_mv / "models" / "marts" / "mv_base.sql").write_text(
            "{{ config(materialized='materialized_view') }}\nSELECT 1 AS id, 10 AS val\n",
            encoding="utf-8",
        )
        (repo_mv / "models" / "marts" / "fct_mv_down.sql").write_text(
            "{{ config(materialized='table') }}\nSELECT id, val * 2 AS tot FROM {{ ref('mv_base') }}\n",
            encoding="utf-8",
        )
        with psycopg.connect(dsn) as con:
            con.autocommit = True
            con.execute("CREATE SCHEMA prod_f4")
        subprocess.run(
            [dbt_exe, "--no-version-check", "run", "--profiles-dir", str(repo_mv)],
            cwd=repo_mv,
            capture_output=True,
            check=True,
        )
        _init_git(repo_mv)

        runs_mv = tmp_path / "runs_mv"
        wt_mv = RunWorktreeManager.create(repo_mv, runs_mv, "run_f4_down")
        try:
            (wt_mv / "models" / "marts" / "fct_mv_down.sql").write_text(
                "{{ config(materialized='table') }}\nSELECT id, val * 3 AS tot FROM {{ ref('mv_base') }}\n",
                encoding="utf-8",
            )
            res_mv = ShadowOverlayVerifier(repo_mv, runs_mv).verify("run_f4_down", wt_mv)
            assert res_mv.passed is True, res_mv.failure_reasons
            assert any(
                d.table_name == "fct_mv_down" and d.changed_keys == ["1"] and not d.is_identical
                for d in res_mv.data_diffs
            )
        finally:
            RunWorktreeManager.cleanup(repo_mv, wt_mv)

        with psycopg.connect(dsn) as con:
            con.autocommit = True
            con.execute("CREATE SCHEMA shad_f4")
            con.execute("CREATE MATERIALIZED VIEW shad_f4.mv_base AS SELECT 1 AS id, 99 AS val")
            diff_mv = compare_postgres_relations(con, "prod_f4", "shad_f4", "mv_base", "id")
            assert diff_mv.changed_keys == ["1"]
            assert diff_mv.is_identical is False


@_SKIP_LIVE_PG
def test_f5_f7_long_run_id_companion_schema_and_partial_mart_diff_live(tmp_path: Path) -> None:
    """F5/F7: long run_id clones custom child schemas; mixed-case keys & undoc marts emit diffs."""
    with _live_postgres_server() as (dsn, _pgdir):
        dbt_exe = resolve_dbt_executable()

        # F5: long run_id with companion schema (`analytics` and >25-char custom schema).
        repo_long = tmp_path / "repo_long"
        (repo_long / "models" / "marts").mkdir(parents=True)
        (repo_long / "dbt_project.yml").write_text(
            'name: lapp\nversion: "1.0"\nconfig-version: 2\nprofile: lapp\nmodel-paths: ["models"]\n',
            encoding="utf-8",
        )
        _write_pg_profiles(repo_long, "lapp", dsn, "prod_f5")
        (repo_long / "dataops-harness.yaml").write_text(
            "version: 1\nshadow:\n  backend: postgres\ngovernance:\n  default_resolution_mode: fix\n",
            encoding="utf-8",
        )
        (repo_long / "models" / "marts" / "m_base.sql").write_text(
            "{{ config(materialized='table', schema='analytics') }}\nSELECT 1 AS id, 10 AS v\n",
            encoding="utf-8",
        )
        (repo_long / "models" / "marts" / "m_down.sql").write_text(
            "{{ config(materialized='table', schema='analytics') }}\n"
            "SELECT id, v AS val FROM {{ ref('m_base') }}\n",
            encoding="utf-8",
        )
        (repo_long / "models" / "marts" / "m_long_suffix.sql").write_text(
            "{{ config(materialized='table', schema='very_long_custom_analytics_suffix') }}\n"
            "SELECT 1 AS id, 100 AS total\n",
            encoding="utf-8",
        )
        with psycopg.connect(dsn) as con:
            con.autocommit = True
            con.execute("CREATE SCHEMA prod_f5")
        subprocess.run(
            [dbt_exe, "--no-version-check", "run", "--profiles-dir", str(repo_long)],
            cwd=repo_long,
            capture_output=True,
            check=True,
        )
        _init_git(repo_long)

        long_id = "run_" + "x" * 55
        runs_l = tmp_path / "runs_l"
        wt_l = RunWorktreeManager.create(repo_long, runs_l, long_id)
        try:
            (wt_l / "models" / "marts" / "m_down.sql").write_text(
                "{{ config(materialized='table', schema='analytics') }}\n"
                "SELECT id, v * 5 AS val FROM {{ ref('m_base') }}\n",
                encoding="utf-8",
            )
            res_l = ShadowOverlayVerifier(repo_long, runs_l).verify(long_id, wt_l)
            assert res_l.passed is True, res_l.failure_reasons
            assert any(
                d.table_name == "m_down" and d.changed_keys == ["1"] and not d.is_identical
                for d in res_l.data_diffs
            )
        finally:
            RunWorktreeManager.cleanup(repo_long, wt_l)

        # F7: mixed-case schema.yml unique key AND undocumented modified mart table in same schema.
        repo_m = tmp_path / "repo_m"
        (repo_m / "models" / "marts").mkdir(parents=True)
        (repo_m / "dbt_project.yml").write_text(
            'name: mapp\nversion: "1.0"\nconfig-version: 2\nprofile: mapp\nmodel-paths: ["models"]\n',
            encoding="utf-8",
        )
        _write_pg_profiles(repo_m, "mapp", dsn, "prod_f7")
        (repo_m / "dataops-harness.yaml").write_text(
            "version: 1\nshadow:\n  backend: postgres\ngovernance:\n  default_resolution_mode: fix\n",
            encoding="utf-8",
        )
        (repo_m / "models" / "marts" / "mart_doc.sql").write_text(
            "{{ config(materialized='table') }}\nSELECT 1 AS order_id, 10 AS amt\n",
            encoding="utf-8",
        )
        (repo_m / "models" / "marts" / "mart_undoc.sql").write_text(
            "{{ config(materialized='table') }}\nSELECT 1 AS user_id, 100 AS total\n",
            encoding="utf-8",
        )
        (repo_m / "models" / "marts" / "schema.yml").write_text(
            "version: 2\nmodels:\n  - name: mart_doc\n    columns:\n      - name: Order_ID\n        tests: [unique]\n",
            encoding="utf-8",
        )
        with psycopg.connect(dsn) as con:
            con.autocommit = True
            con.execute("CREATE SCHEMA prod_f7")
        subprocess.run(
            [dbt_exe, "--no-version-check", "run", "--profiles-dir", str(repo_m)],
            cwd=repo_m,
            capture_output=True,
            check=True,
        )
        _init_git(repo_m)

        runs_m = tmp_path / "runs_m"
        wt_m = RunWorktreeManager.create(repo_m, runs_m, "run_f7")
        try:
            (wt_m / "models" / "marts" / "mart_doc.sql").write_text(
                "{{ config(materialized='table') }}\nSELECT 1 AS order_id, 999 AS amt\n",
                encoding="utf-8",
            )
            (wt_m / "models" / "marts" / "mart_undoc.sql").write_text(
                "{{ config(materialized='table') }}\nSELECT 1 AS user_id, 777 AS total\n",
                encoding="utf-8",
            )
            res_m = ShadowOverlayVerifier(repo_m, runs_m).verify("run_f7", wt_m)
            assert res_m.passed is True, res_m.failure_reasons
            by_table = {d.table_name: d for d in res_m.data_diffs}
            assert "mart_doc" in by_table and by_table["mart_doc"].changed_keys == ["1"]
            assert "mart_undoc" in by_table and by_table["mart_undoc"].changed_keys == ["1"]
        finally:
            RunWorktreeManager.cleanup(repo_m, wt_m)


@_SKIP_LIVE_PG
def test_f6_f10_f11_lazy_schema_pgpassword_auth_and_range_bytea_serialization_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F6/F10/F11: lazy schema retention, PGPASSWORD auth in dbt shadow, Range/bytea[] JSON."""
    with _live_postgres_server() as (dsn, pgdir):
        # F6: lazy=True while connection_env is unset retains profiles.yml schema (`analytics_f6`).
        with psycopg.connect(dsn) as con:
            con.autocommit = True
            con.execute("CREATE SCHEMA analytics_f6")
            con.execute("CREATE TABLE analytics_f6.fct_only (id INT); INSERT INTO analytics_f6.fct_only VALUES (42)")

        lazy_repo = tmp_path / "lazy_repo"
        lazy_repo.mkdir()
        (lazy_repo / "dbt_project.yml").write_text("name: lp\nprofile: lp\n", encoding="utf-8")
        (lazy_repo / "profiles.yml").write_text(
            "lp:\n  target: dev\n  outputs:\n    dev:\n      type: postgres\n"
            "      host: localhost\n      port: 5432\n      user: postgres\n"
            "      dbname: postgres\n      schema: analytics_f6\n",
            encoding="utf-8",
        )
        (lazy_repo / "dataops-harness.yaml").write_text(
            "version: 1\nshadow:\n  backend: postgres\n  connection_env: LAZY_PG_TEST_DSN\n",
            encoding="utf-8",
        )
        monkeypatch.delenv("LAZY_PG_TEST_DSN", raising=False)
        lazy_adapter = PostgresAdapter.from_project(discover_project(lazy_repo), lazy=True)
        monkeypatch.setenv("LAZY_PG_TEST_DSN", dsn)
        lazy_res = lazy_adapter.execute_readonly("SELECT id FROM fct_only LIMIT 5")
        assert lazy_res.rows == [[42]]
        monkeypatch.delenv("LAZY_PG_TEST_DSN", raising=False)

        # F11: Range & bytea[] columns serialize cleanly through ToolRegistry.execute.
        reg = ToolRegistry(tmp_path, storage_adapter=PostgresAdapter(dsn, prod_schema="public"))
        range_res = reg.execute(
            ToolCall(
                id="r11",
                name="run_sql_readonly",
                arguments={
                    "sql": (
                        "SELECT daterange('2026-01-01', '2026-01-10') AS rng, "
                        "ARRAY[decode('deadbeef', 'hex')] AS ba LIMIT 1"
                    )
                },
            )
        )
        assert range_res.is_error is False, range_res.output
        payload = json.loads(range_res.output)
        assert payload["row_count"] == 1
        assert payload["rows"][0][0] == "[2026-01-01,2026-01-10)"
        assert payload["rows"][0][1] == ["deadbeef"]

        # F10: PGPASSWORD env var authenticates dbt-postgres without writing plaintext secret to disk.
        parsed = psycopg.conninfo.conninfo_to_dict(dsn)
        hba_path = pgdir / "pg_hba.conf"
        orig_hba = hba_path.read_text(encoding="utf-8")
        with psycopg.connect(dsn) as con:
            con.autocommit = True
            con.execute("CREATE ROLE pw_shadow_user WITH LOGIN SUPERUSER PASSWORD 'topsecret_pw'")
        hba_path.write_text(f"local all pw_shadow_user scram-sha-256\n{orig_hba}", encoding="utf-8")
        with psycopg.connect(dsn) as con:
            con.autocommit = True
            con.execute("SELECT pg_reload_conf()")

        pw_dsn = f"postgresql://pw_shadow_user@/postgres?host={parsed['host']}"
        monkeypatch.setenv("PGPASSWORD", "topsecret_pw")
        try:
            pw_repo = tmp_path / "pw_repo"
            (pw_repo / "models" / "marts").mkdir(parents=True)
            (pw_repo / "dbt_project.yml").write_text(
                'name: pwapp\nversion: "1.0"\nconfig-version: 2\nprofile: pwapp\nmodel-paths: ["models"]\n',
                encoding="utf-8",
            )
            (pw_repo / "dataops-harness.yaml").write_text(
                "version: 1\nshadow:\n  backend: postgres\n",
                encoding="utf-8",
            )
            (pw_repo / "models" / "marts" / "m_pw.sql").write_text(
                "{{ config(materialized='table') }}\nSELECT 1 AS id\n",
                encoding="utf-8",
            )
            _init_git(pw_repo)
            runs_pw = tmp_path / "runs_pw"
            wt_pw = RunWorktreeManager.create(pw_repo, runs_pw, "run_f10")
            try:
                backend_pw = PostgresShadowBackend(
                    discover_project(pw_repo),
                    dsn=pw_dsn,
                    prod_schema="public",
                )
                ctx_pw = backend_pw.prepare_shadow("run_f10", wt_pw, runs_pw)
                try:
                    exec_pw = backend_pw.execute_subset(
                        ctx_pw,
                        changed_files=["models/marts/m_pw.sql"],
                        affected=AffectedSubgraph(
                            changed_paths=["models/marts/m_pw.sql"],
                            spark_jobs=[],
                            dbt_models=["m_pw+"],
                            affected_assets=["m_pw"],
                        ),
                    )
                    assert exec_pw.passed is True, exec_pw.failure_reasons
                    gen_profile = (ctx_pw.shadow_root / "_dbt_profiles" / "profiles.yml").read_text(
                        encoding="utf-8"
                    )
                    assert "topsecret_pw" not in gen_profile
                finally:
                    backend_pw.teardown(ctx_pw)
            finally:
                RunWorktreeManager.cleanup(pw_repo, wt_pw)
        finally:
            os.environ.pop("PGPASSWORD", None)
            hba_path.write_text(orig_hba, encoding="utf-8")
            with psycopg.connect(dsn) as con:
                con.autocommit = True
                con.execute("SELECT pg_reload_conf()")
