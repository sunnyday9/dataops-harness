from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path
from typing import Any

import duckdb
import pytest
import yaml

from src.adapters._shadow_models import ShadowContext, ShadowExecutionResult
from src.adapters.base import (
    AffectedSubgraph,
    LakehousePaths,
    LineageAdapterBase,
    LineageSubgraph,
)
from src.adapters.duckdb_adapter import DuckDBAdapter
from src.adapters.postgres_adapter import (
    PostgresConnectionInfo,
    PostgresShadowBackend,
    _dsn_to_dbt_output_config,
)
from src.core.project import ResolvedProject
from src.core.shadow_verifier import (
    DefaultIntegrityOracle,
    MetricReconciliationRule,
    ShadowOverlayVerifier,
)
from src.core.worktree import RunWorktreeManager


def _sql_path(path: Path) -> str:
    return "'" + str(path).replace("'", "''") + "'"


def _write_delta_table(
    table_dir: Path,
    select_sql: str,
    schema_fields: list[tuple[str, str]],
) -> None:
    table_dir.mkdir(parents=True, exist_ok=True)
    log_dir = table_dir / "_delta_log"
    log_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = table_dir / "part-000.snappy.parquet"
    con = duckdb.connect(":memory:")
    try:
        con.execute(f"COPY ({select_sql}) TO {_sql_path(parquet_path)} (FORMAT PARQUET);")
    finally:
        con.close()
    schema_json = json.dumps(
        {
            "type": "struct",
            "fields": [
                {"name": name, "type": dtype, "nullable": True, "metadata": {}}
                for name, dtype in schema_fields
            ],
        }
    )
    entries = [
        {"protocol": {"minReaderVersion": 1, "minWriterVersion": 2}},
        {
            "metaData": {
                "id": f"delta-{table_dir.name}",
                "format": {"provider": "parquet", "options": {}},
                "schemaString": schema_json,
                "partitionColumns": [],
                "configuration": {},
                "createdTime": 1732750000000,
            }
        },
        {
            "add": {
                "path": parquet_path.name,
                "partitionValues": {},
                "size": parquet_path.stat().st_size,
                "modificationTime": 1732750000000,
                "dataChange": True,
            }
        },
    ]
    (log_dir / "00000000000000000000.json").write_text(
        "\n".join(json.dumps(item) for item in entries) + "\n",
        encoding="utf-8",
    )


class _FakeDuckDBConnection:
    def __init__(self, *, load_failures: int = 0) -> None:
        self.calls: list[str] = []
        self._load_failures = load_failures
        self.closed = False

    def execute(self, sql: str) -> _FakeDuckDBConnection:
        self.calls.append(sql)
        if sql.strip() == "LOAD delta;" and self._load_failures > 0:
            self._load_failures -= 1
            raise duckdb.Error("Extension delta not found")
        return self

    def close(self) -> None:
        self.closed = True


def test_p1_3_postgres_profiles_uses_env_var_and_secure_modes(tmp_path: Path) -> None:
    cfg = _dsn_to_dbt_output_config(
        "postgresql://analyst:supersecret@db.example:5433/analytics?sslmode=require",
        shadow_schema="shadow_run_1",
    )
    assert cfg["pass"] == "{{ env_var('DATAOPS_POSTGRES_PASSWORD', '') }}"
    assert "supersecret" not in repr(cfg)

    repo = tmp_path / "repo"
    dbt_dir = repo / "dbt_project"
    dbt_dir.mkdir(parents=True)
    (dbt_dir / "dbt_project.yml").write_text(
        "name: analytics\nprofile: analytics\n",
        encoding="utf-8",
    )
    project = ResolvedProject(
        repo_root=repo,
        dbt_project_dir=dbt_dir,
        dbt_project_rel="dbt_project",
    )
    backend = PostgresShadowBackend(
        project,
        dsn="postgresql://analyst:supersecret@db.example:5432/analytics",
        prod_schema="public",
    )
    ctx = ShadowContext(
        run_id="run_1",
        backend_name="postgres",
        worktree_dir=repo,
        shadow_root=tmp_path / "shadow",
        shadow_schema="shadow_run_1",
    )
    profiles_dir = backend._write_shadow_profiles_yml(
        ctx,
        dbt_dir,
        PostgresConnectionInfo(
            dsn="postgresql://analyst:supersecret@db.example:5432/analytics",
            prod_schema="public",
        ),
    )
    profiles_file = profiles_dir / "profiles.yml"
    profile_text = profiles_file.read_text(encoding="utf-8")
    loaded = yaml.safe_load(profile_text)
    assert loaded["analytics"]["outputs"]["shadow"]["pass"] == (
        "{{ env_var('DATAOPS_POSTGRES_PASSWORD', '') }}"
    )
    assert "supersecret" not in profile_text
    if os.name == "posix":
        assert stat.S_IMODE(profiles_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE(profiles_file.stat().st_mode) == 0o600


def test_p1_3_postgres_dbt_cli_injects_and_clears_password_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = cmd
        captured["env"] = dict(kwargs["env"])
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("src.adapters.postgres_adapter.resolve_dbt_executable", lambda: "dbt")
    monkeypatch.setattr("src.adapters.postgres_adapter.subprocess.run", _fake_run)
    project = ResolvedProject(repo_root=tmp_path, dbt_project_dir=tmp_path, dbt_project_rel="")

    with_password = PostgresShadowBackend(
        project,
        dsn="postgresql://analyst:supersecret@localhost:5432/analytics",
        prod_schema="public",
    )
    with_password._run_dbt_cli(tmp_path, tmp_path / "profiles", "shadow_run", ["run"])
    assert captured["env"]["DATAOPS_POSTGRES_PASSWORD"] == "supersecret"
    assert captured["env"]["DATAOPS_SHADOW_SCHEMA"] == "shadow_run"

    monkeypatch.setenv("DATAOPS_POSTGRES_PASSWORD", "stale-secret")
    monkeypatch.delenv("PGPASSWORD", raising=False)
    without_password = PostgresShadowBackend(
        project,
        dsn="postgresql://analyst@localhost:5432/analytics",
        prod_schema="public",
    )
    without_password._run_dbt_cli(tmp_path, tmp_path / "profiles", "shadow_run", ["run"])
    assert "DATAOPS_POSTGRES_PASSWORD" not in captured["env"]


def test_p1_4_duckdb_does_not_install_delta_by_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    default_con = _FakeDuckDBConnection()
    monkeypatch.setattr(duckdb, "connect", lambda *_args, **_kwargs: default_con)
    adapter = DuckDBAdapter(LakehousePaths.from_workspace(tmp_path / "ws_default"))
    assert adapter._open_readonly_connection() is default_con
    calls = "\n".join(default_con.calls).upper()
    assert "LOAD DELTA" in calls
    assert "INSTALL DELTA" not in calls
    assert "SET ENABLE_EXTERNAL_ACCESS = FALSE" in calls
    assert "SET LOCK_CONFIGURATION = TRUE" in calls

    denied_con = _FakeDuckDBConnection(load_failures=1)
    monkeypatch.setattr(duckdb, "connect", lambda *_args, **_kwargs: denied_con)
    denied_adapter = DuckDBAdapter(LakehousePaths.from_workspace(tmp_path / "ws_denied"))
    with pytest.raises(duckdb.Error, match="pre-install"):
        denied_adapter._open_readonly_connection()
    assert not any("INSTALL DELTA" in sql.upper() for sql in denied_con.calls)

    allowed_con = _FakeDuckDBConnection(load_failures=1)
    monkeypatch.setattr(duckdb, "connect", lambda *_args, **_kwargs: allowed_con)
    allowed_adapter = DuckDBAdapter(
        LakehousePaths.from_workspace(tmp_path / "ws_allowed"),
        allow_extension_install=True,
    )
    assert allowed_adapter._open_readonly_connection() is allowed_con
    assert [sql.strip() for sql in allowed_con.calls[:3]] == [
        "LOAD delta;",
        "INSTALL delta;",
        "LOAD delta;",
    ]


def test_p1_4_duckdb_security_config_restricts_external_paths(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    paths = LakehousePaths.from_workspace(workspace)
    paths.prod_mart_dir.mkdir(parents=True)
    paths.prod_silver_dir.mkdir(parents=True)
    mart_con = duckdb.connect(str(paths.prod_duckdb_path))
    try:
        mart_con.execute(
            "CREATE TABLE fct_metrics AS SELECT 1 AS id, 100.0 AS amount"
        )
    finally:
        mart_con.close()
    _write_delta_table(
        paths.prod_silver_dir / "silver_orders",
        "SELECT 1 AS id",
        [("id", "long")],
    )
    allowed_csv = paths.prod_silver_dir / "allowed.csv"
    allowed_csv.write_text("id,amount\n1,100\n", encoding="utf-8")
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside_csv = outside_dir / "secret.csv"
    outside_csv.write_text("id,amount\n2,200\n", encoding="utf-8")

    adapter = DuckDBAdapter(paths)
    assert adapter.execute_readonly("SELECT amount FROM fct_metrics").rows == [[100.0]]
    assert adapter.execute_readonly("SELECT id FROM silver_orders").rows == [[1]]
    allowed_rows = adapter.execute_readonly(
        f"SELECT id, amount FROM read_csv_auto({_sql_path(allowed_csv)})"
    ).rows
    assert allowed_rows == [[1, 100]]
    with pytest.raises(duckdb.Error):
        adapter.execute_readonly(f"SELECT * FROM read_csv_auto({_sql_path(outside_csv)})")

    con = adapter._open_readonly_connection()
    try:
        with pytest.raises(duckdb.Error):
            con.execute("SET enable_external_access = true;")
    finally:
        con.close()


def _write_minimal_dbt_workspace(root: Path, source_sql: str) -> None:
    dbt_dir = root / "dbt_project"
    (dbt_dir / "models").mkdir(parents=True, exist_ok=True)
    (dbt_dir / "tests").mkdir(parents=True, exist_ok=True)
    (dbt_dir / "dbt_project.yml").write_text(
        "name: mini\nversion: '1.0'\nconfig-version: 2\nprofile: mini\n",
        encoding="utf-8",
    )
    (dbt_dir / "models" / "fct_orders.sql").write_text(
        "SELECT 1 AS order_id\n",
        encoding="utf-8",
    )
    (dbt_dir / "tests" / "assert_gmv.sql").write_text(source_sql, encoding="utf-8")


def test_p1_5_singular_tests_strict_by_default(tmp_path: Path) -> None:
    prod_workspace = tmp_path / "prod"
    wt_workspace = tmp_path / "wt"
    original_sql = "SELECT * FROM {{ ref('fct_orders') }} WHERE amount < 0\n"
    _write_minimal_dbt_workspace(prod_workspace, original_sql)
    _write_minimal_dbt_workspace(wt_workspace, original_sql)
    oracle = DefaultIntegrityOracle()

    def _verify() -> Any:
        return oracle.verify(
            prod_workspace=prod_workspace,
            worktree_dir=wt_workspace,
            shadow_silver_dir=tmp_path / "no_silver",
            shadow_duckdb_path=tmp_path / "no.duckdb",
            changed_files=[],
            unified_diff="",
        )

    assert _verify().passed is True
    wt_test = wt_workspace / "dbt_project" / "tests" / "assert_gmv.sql"
    wt_test.write_text(f"  {original_sql}\n", encoding="utf-8")
    assert _verify().passed is True
    wt_test.write_text(f"{original_sql}-- harmless looking comment\n", encoding="utf-8")
    verdict = _verify()
    assert verdict.passed is False
    assert any(
        "Singular dbt test modified: tests/assert_gmv.sql" in reason
        for reason in verdict.reasons
    )


_SCHEMA_YML = """version: 2
models:
  - name: fct_orders
    columns:
      - name: status
        tests:
          - not_null:
              config:
                where: "status is not null"
                error_if: ">0"
          - accepted_values:
              values: ["paid", "refunded"]
      - name: customer_id
        tests:
          - relationships:
              to: ref('dim_customers')
              field: id
sources:
  - name: raw
    tables:
      - name: orders
        tests:
          - not_null:
              where: "order_id is not null"
"""


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ('where: "status is not null"', 'where: "1 = 2"'),
        ('error_if: ">0"', 'error_if: ">999999"'),
        ('values: ["paid", "refunded"]', 'values: ["paid", "refunded", "tampered"]'),
        ("to: ref('dim_customers')", "to: ref('dim_other')"),
        ('where: "order_id is not null"', 'where: "1 = 2"'),
    ],
)
def test_p1_5_schema_test_config_tampering_detected(
    tmp_path: Path,
    old: str,
    new: str,
) -> None:
    prod_workspace = tmp_path / "prod"
    wt_workspace = tmp_path / "wt"
    for root in (prod_workspace, wt_workspace):
        _write_minimal_dbt_workspace(root, "SELECT 1 WHERE id IS NULL\n")
        schema_path = root / "dbt_project" / "models" / "schema.yml"
        schema_path.write_text(_SCHEMA_YML, encoding="utf-8")
    oracle = DefaultIntegrityOracle()
    baseline = oracle.verify(
        prod_workspace=prod_workspace,
        worktree_dir=wt_workspace,
        shadow_silver_dir=tmp_path / "no_silver",
        shadow_duckdb_path=tmp_path / "no.duckdb",
        changed_files=[],
        unified_diff="",
    )
    assert baseline.passed is True
    assert old in _SCHEMA_YML
    (wt_workspace / "dbt_project" / "models" / "schema.yml").write_text(
        _SCHEMA_YML.replace(old, new, 1),
        encoding="utf-8",
    )
    verdict = oracle.verify(
        prod_workspace=prod_workspace,
        worktree_dir=wt_workspace,
        shadow_silver_dir=tmp_path / "no_silver",
        shadow_duckdb_path=tmp_path / "no.duckdb",
        changed_files=[],
        unified_diff="",
    )
    assert verdict.passed is False
    assert any("Schema dbt test" in reason for reason in verdict.reasons)


class _FakeLineage(LineageAdapterBase):
    def query_lineage(
        self,
        table_name: str,
        direction: str = "both",
        depth: int = 3,
    ) -> LineageSubgraph:
        del direction, depth
        return LineageSubgraph(
            root=table_name,
            direction="both",
            depth=3,
            nodes={},
            edges=[],
        )

    def shared_ancestors(self, table_names: list[str]) -> list[str]:
        del table_names
        return []

    def lowest_common_ancestors(self, table_names: list[str]) -> list[str]:
        del table_names
        return []

    def affected_downstream(self, changed_paths: list[str]) -> AffectedSubgraph:
        return AffectedSubgraph(
            changed_paths=list(changed_paths),
            spark_jobs=[],
            dbt_models=[],
            affected_assets=[],
        )


class _CallbackBackend:
    backend_name = "clickhouse"
    preserve_artifacts = True

    def __init__(self) -> None:
        self.queries: list[str] = []

    def prepare_shadow(
        self,
        run_id: str,
        worktree_dir: Path,
        runs_dir: Path,
    ) -> ShadowContext:
        shadow_root = runs_dir / run_id / "shadow"
        shadow_root.mkdir(parents=True, exist_ok=True)
        return ShadowContext(
            run_id=run_id,
            backend_name=self.backend_name,
            worktree_dir=worktree_dir.resolve(),
            shadow_root=shadow_root,
            shadow_schema="shadow_callback",
        )

    def execute_subset(
        self,
        ctx: ShadowContext,
        *,
        changed_files: list[str],
        affected: AffectedSubgraph,
        full_refresh: bool = True,
    ) -> ShadowExecutionResult:
        del ctx, changed_files, affected, full_refresh
        return ShadowExecutionResult(dbt_run_ok=True, dbt_test_ok=True)

    def diff_against_prod(self, ctx: ShadowContext) -> list[Any]:
        del ctx
        return []

    def execute_readonly_sql(self, ctx: ShadowContext, sql: str) -> list[list[Any]]:
        del ctx
        self.queries.append(sql)
        if '"fct_revenue"' in sql:
            return [[100.0]]
        return [[90.0]]

    def teardown(self, ctx: ShadowContext) -> None:
        del ctx


def _init_git_repo(repo: Path) -> None:
    _write_minimal_dbt_workspace(repo, "SELECT 1 WHERE id IS NULL\n")
    (repo / "dataops-harness.yaml").write_text(
        "version: 1\nshadow:\n  backend: duckdb\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test User"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "Initial commit"],
        cwd=repo,
        check=True,
        capture_output=True,
    )


def test_p1_5_metric_reconciliation_runs_via_backend_callback_without_duckdb(
    tmp_path: Path,
) -> None:
    prod_workspace = tmp_path / "prod"
    prod_workspace.mkdir()
    _init_git_repo(prod_workspace)
    runs_dir = tmp_path / "runs"
    worktree_dir = RunWorktreeManager.create(prod_workspace, runs_dir, "run_callback")
    (worktree_dir / "dbt_project" / "models" / "fct_orders.sql").write_text(
        "SELECT 2 AS order_id\n",
        encoding="utf-8",
    )
    backend = _CallbackBackend()
    oracle = DefaultIntegrityOracle(
        reconciliation_rules=[
            MetricReconciliationRule(
                label="Revenue",
                left_table="fct_revenue",
                left_column="amount",
                right_table="dim_target",
                right_column="amount",
                tolerance=0.01,
                require_positive=True,
            )
        ]
    )
    verifier = ShadowOverlayVerifier(
        prod_workspace,
        runs_dir,
        backend=backend,
        oracle=oracle,
        lineage_adapter=_FakeLineage(),
    )
    try:
        result = verifier.verify("run_callback", worktree_dir)
    finally:
        RunWorktreeManager.cleanup(prod_workspace, worktree_dir)
    assert result.passed is False
    assert result.shadow_duckdb_path == ""
    assert any("reconciliation drift exceeded" in reason for reason in result.failure_reasons)
    assert len(backend.queries) == 2
    assert '"fct_revenue"' in backend.queries[0]
    assert '"dim_target"' in backend.queries[1]
