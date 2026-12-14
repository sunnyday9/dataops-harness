"""External-repository E2E coverage for the dbt-duckdb and dbt-postgres engines.

The dbt-duckdb case drives the real ``dataops-harness`` CLI through Fix Mode, a
closed-loop reviewer rejection, and a mocked GitHub PR promotion against a bare
git remote. The dbt-postgres cases drive the same CLI against a live
``pgserver`` cluster for Diagnosis-Only Mode and the full Fix Mode lifecycle.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path

import pytest

from src.core.context import CheckpointStore
from src.core.telemetry import JsonlTraceExporter
from tests.external_e2e_support import (
    DUCKDB_FCT_SALES_BROKEN,
    DUCKDB_FCT_SALES_FIXED,
    PG_MART_REVENUE_BROKEN,
    PG_MART_REVENUE_FIXED,
    assert_pr_promotion_clean,
    cli_env,
    create_external_duckdb_repo,
    create_external_postgres_repo,
    duckdb_rca_json,
    duckdb_total_usd,
    git_cmd,
    install_fake_gh,
    pg_dsn_for_database,
    pg_mart_totals,
    pg_rca_json,
    pg_shadow_schemas,
    pgserver_available,
    run_cli_json,
    start_pgserver_cluster,
    stop_pgserver_cluster,
    unified_diff,
    write_replay_script,
)

_SKIP_LIVE_PG = pytest.mark.skipif(
    not pgserver_available(),
    reason="Live PostgreSQL E2E requires POSIX/WSL with pgserver installed.",
)


@pytest.fixture(scope="module")
def pg_databases() -> Iterator[dict[str, str]]:
    """Provision module-scoped isolated PostgreSQL databases on an ephemeral pgserver."""
    server, tmp_dir, base_uri = start_pgserver_cluster(prefix="pgs_e2e_")
    try:
        yield {
            "diag_dsn": pg_dsn_for_database(base_uri, "diag_db"),
            "fix_dsn": pg_dsn_for_database(base_uri, "fix_db"),
            "tmp_dir": str(tmp_dir),
        }
    finally:
        stop_pgserver_cluster(server, tmp_dir)


def test_external_dbt_duckdb_fix_closed_loop_reject_and_bare_remote_pr_e2e(
    tmp_path: Path,
) -> None:
    """External dbt-duckdb repo: Fix -> status -> reject -> approve mocked PR on a bare remote."""
    repo, bare = create_external_duckdb_repo(tmp_path)
    runs_dir = tmp_path / "runs"
    run_id = "run_duck_ext_e2e"
    sql_path = repo / "models" / "marts" / "fct_sales.sql"
    db_path = repo / "warehouse.duckdb"
    head_before = git_cmd(repo, "rev-parse", "HEAD")
    sql_before = sql_path.read_text(encoding="utf-8")
    assert abs(duckdb_total_usd(db_path) - 300.0) <= 0.01

    replay = write_replay_script(
        tmp_path / "duck_ext_replay.json",
        [
            {
                "tool_calls": [
                    {
                        "id": "duck-block",
                        "name": "run_sql_readonly",
                        "arguments": {"sql": "DROP TABLE fct_sales"},
                    },
                    {
                        "id": "duck-apply",
                        "name": "apply_patch",
                        "arguments": {
                            "patch": unified_diff(
                                "models/marts/fct_sales.sql",
                                DUCKDB_FCT_SALES_BROKEN,
                                DUCKDB_FCT_SALES_FIXED,
                            )
                        },
                    },
                ]
            },
            {
                "content": duckdb_rca_json(
                    "INC-DUCK-EXT", "Removed accidental 2x multiplier in fct_sales.sql."
                )
            },
            {
                "content": duckdb_rca_json(
                    "INC-DUCK-EXT",
                    "Removed the 2x multiplier and confirmed raw_sales parity after reviewer feedback.",
                )
            },
        ],
    )

    gh_bin, gh_state_path = install_fake_gh(tmp_path)
    env = cli_env(gh_bin_dir=gh_bin.parent)

    run_out = run_cli_json(
        [
            "run",
            "--workspace",
            str(repo),
            "--runs-dir",
            str(runs_dir),
            "--run-id",
            run_id,
            "--provider",
            "fake_replay",
            "--replay-script",
            str(replay),
            "--dbt-run-results",
            str(repo / "target" / "run_results.json"),
        ],
        cwd=tmp_path,
        env=env,
    )
    assert run_out["status"] == "AWAITING_APPROVAL"
    assert run_out["has_approval_packet"] is True
    assert run_out["patched_files"] == ["models/marts/fct_sales.sql"]
    incident_id = run_out["incident_id"]

    packet = json.loads((runs_dir / run_id / "approval_packet.json").read_text(encoding="utf-8"))
    shadow = packet["shadow_verification"]
    assert shadow["passed"] is True
    assert shadow["backend_name"] == "duckdb"
    assert shadow["dbt_run_ok"] is True
    assert shadow["dbt_test_ok"] is True

    spans = JsonlTraceExporter(runs_dir, run_id).read_spans()
    blocked = next(
        s
        for s in spans
        if s.name == "dataops.tool.run_sql_readonly"
        and s.attributes.get("hook.blocked") is True
    )
    assert blocked.attributes["hook.block_name"] == "SqlGuardHook"
    assert "DROP" in blocked.attributes["hook.block_reason"]

    assert abs(duckdb_total_usd(db_path) - 300.0) <= 0.01
    assert git_cmd(repo, "rev-parse", "HEAD") == head_before
    assert sql_path.read_text(encoding="utf-8") == sql_before

    status_out = run_cli_json(
        ["status", run_id, "--runs-dir", str(runs_dir)],
        cwd=tmp_path,
        env=env,
    )
    assert status_out["status"] == "AWAITING_APPROVAL"
    assert status_out["has_approval_packet"] is True

    reject_out = run_cli_json(
        [
            "resume",
            run_id,
            "--runs-dir",
            str(runs_dir),
            "--reject",
            "--reason",
            "Confirm raw_sales parity alongside fct_sales totals.",
        ],
        cwd=tmp_path,
        env=env,
    )
    assert reject_out["status"] == "AWAITING_APPROVAL"
    assert reject_out["rejection_count"] == 1
    assert reject_out["max_turns"] == 28

    updated_rca = json.loads((runs_dir / run_id / "rca_report.json").read_text(encoding="utf-8"))
    assert "reviewer feedback" in updated_rca["root_cause_summary"]
    updated_packet = json.loads(
        (runs_dir / run_id / "approval_packet.json").read_text(encoding="utf-8")
    )
    assert "reviewer feedback" in updated_packet["rca_report"]["root_cause_summary"]

    approve_out = run_cli_json(
        ["resume", run_id, "--runs-dir", str(runs_dir), "--approve"],
        cwd=tmp_path,
        env=env,
    )
    assert_pr_promotion_clean(
        approve_out,
        root=tmp_path,
        env=env,
        repo=repo,
        bare=bare,
        runs_dir=runs_dir,
        run_id=run_id,
        incident_id=incident_id,
        head_before=head_before,
        sql_path=sql_path,
        sql_before=sql_before,
        rel_sql_path="models/marts/fct_sales.sql",
        gh_state_path=gh_state_path,
        expected_pr_url="https://github.com/acme/ext-duck-shop/pull/1",
    )
    assert abs(duckdb_total_usd(db_path) - 300.0) <= 0.01


@_SKIP_LIVE_PG
def test_external_dbt_postgres_cli_run_diagnosis_only_e2e(
    tmp_path: Path,
    pg_databases: dict[str, str],
) -> None:
    """External dbt-postgres repo: live Diagnosis-Only run with SQL guard and PII pseudonyms."""
    dsn = pg_databases["diag_dsn"]
    repo = tmp_path / "ext_pg_diag"
    create_external_postgres_repo(
        repo,
        dsn,
        name="ext_pg_shop",
        manifest={
            "shadow": {"backend": "postgres"},
            "governance": {"default_resolution_mode": "diagnosis_only", "pii_columns": ["email"]},
        },
        openlineage_event=True,
    )
    runs_dir = tmp_path / "runs"
    run_id = "run_pg_diag_e2e"
    ol_path = repo / "openlineage" / "fail_events.jsonl"
    env = cli_env(postgres_dsn=dsn)

    replay = write_replay_script(
        tmp_path / "pg_diag_replay.json",
        [
            {
                "tool_calls": [
                    {
                        "id": "pg-block",
                        "name": "run_sql_readonly",
                        "arguments": {
                            "sql": "DROP TABLE public.raw_orders",
                            "engine": "postgres",
                        },
                    },
                    {
                        "id": "pg-pii",
                        "name": "run_sql_readonly",
                        "arguments": {
                            "sql": (
                                "SELECT order_id, email, amount_usd "
                                "FROM raw_orders ORDER BY order_id"
                            ),
                            "engine": "postgres",
                        },
                    },
                    {
                        "id": "pg-mart",
                        "name": "run_sql_readonly",
                        "arguments": {
                            "sql": (
                                "SELECT order_date, net_revenue_usd "
                                "FROM mart_daily_revenue ORDER BY order_date"
                            ),
                            "engine": "postgres",
                        },
                    },
                ]
            },
            {
                "content": pg_rca_json(
                    "INC-PG-DIAG",
                    "Cancelled orders inflated mart_daily_revenue totals.",
                )
            },
        ],
    )

    run_out = run_cli_json(
        [
            "run",
            "--workspace",
            str(repo),
            "--runs-dir",
            str(runs_dir),
            "--run-id",
            run_id,
            "--provider",
            "fake_replay",
            "--replay-script",
            str(replay),
            "--alert",
            str(repo / "target" / "run_results.json"),
            "--alert",
            str(ol_path),
            "--mode",
            "diagnosis_only",
        ],
        cwd=tmp_path,
        env=env,
    )
    assert run_out["status"] == "DIAGNOSED"
    assert run_out["resolution_mode"] == "diagnosis_only"
    assert run_out["has_approval_packet"] is False
    assert (runs_dir / run_id / "rca_report.json").is_file()

    spans = JsonlTraceExporter(runs_dir, run_id).read_spans()
    blocked = next(
        s
        for s in spans
        if s.name == "dataops.tool.run_sql_readonly"
        and s.attributes.get("hook.blocked") is True
    )
    assert blocked.attributes["hook.block_name"] == "SqlGuardHook"
    assert "DROP" in blocked.attributes["hook.block_reason"]

    state = CheckpointStore(runs_dir, run_id).load_latest()
    joined = "\n".join(m.content for m in state.messages if m.role == "tool")
    for raw_email in ("alice@example.com", "bob@example.com", "carol@example.com"):
        assert raw_email not in joined
    assert re.search(r"<EMAIL_[0-9a-f]{8}>", joined)

    assert pg_shadow_schemas(dsn) == set()
    assert pg_mart_totals(dsn) == {"2026-01-01": "300.00", "2026-01-02": "200.00"}

    # Layer role ceiling (`da`) and diagnosis-only manifest; explicit `--mode fix` still resolves to DIAGNOSED.
    clamp_script = write_replay_script(
        tmp_path / "pg_diag_clamp_replay.json",
        [{"content": pg_rca_json("INC-PG-CLAMP", "Diagnosed doubled revenue from cancelled orders.")}],
    )
    clamp_out = run_cli_json(
        [
            "run",
            "--workspace",
            str(repo),
            "--runs-dir",
            str(runs_dir),
            "--run-id",
            "run_pg_diag_clamp",
            "--provider",
            "fake_replay",
            "--replay-script",
            str(clamp_script),
            "--alert",
            "Finance sees 2x revenue in mart_daily_revenue",
            "--role",
            "da",
            "--mode",
            "fix",
        ],
        cwd=tmp_path,
        env=env,
    )
    assert clamp_out["status"] == "DIAGNOSED"
    assert clamp_out["resolution_mode"] == "diagnosis_only"
    assert clamp_out["has_approval_packet"] is False
    assert pg_shadow_schemas(dsn) == set()


@_SKIP_LIVE_PG
def test_external_dbt_postgres_cli_run_fix_reject_and_mocked_pr_e2e(
    tmp_path: Path,
    pg_databases: dict[str, str],
) -> None:
    """External dbt-postgres repo: live Fix Mode, rejection re-verify, and mocked PR promotion."""
    dsn = pg_databases["fix_dsn"]
    repo = tmp_path / "ext_pg_fix"
    bare = create_external_postgres_repo(
        repo,
        dsn,
        name="ext_pg_shop",
        manifest={
            "shadow": {"backend": "postgres"},
            "promotion": {
                "strategy": "github_pr",
                "github_repo": "acme/ext-pg-shop",
            },
            "governance": {"default_resolution_mode": "fix"},
        },
        with_remote=True,
    )
    assert bare is not None
    runs_dir = tmp_path / "runs"
    run_id = "run_pg_fix_e2e"
    sql_path = repo / "models" / "marts" / "mart_daily_revenue.sql"
    head_before = git_cmd(repo, "rev-parse", "HEAD")
    sql_before = sql_path.read_text(encoding="utf-8")
    assert pg_mart_totals(dsn) == {"2026-01-01": "300.00", "2026-01-02": "200.00"}

    replay = write_replay_script(
        tmp_path / "pg_fix_replay.json",
        [
            {
                "tool_calls": [
                    {
                        "id": "pg-fix-block",
                        "name": "run_sql_readonly",
                        "arguments": {
                            "sql": "DROP TABLE public.raw_orders",
                            "engine": "postgres",
                        },
                    },
                    {
                        "id": "pg-fix-apply",
                        "name": "apply_patch",
                        "arguments": {
                            "patch": unified_diff(
                                "models/marts/mart_daily_revenue.sql",
                                PG_MART_REVENUE_BROKEN,
                                PG_MART_REVENUE_FIXED,
                            )
                        },
                    },
                ]
            },
            {
                "content": pg_rca_json(
                    "INC-PG-FIX",
                    "Removed accidental 2x revenue multiplier in mart_daily_revenue.sql.",
                )
            },
            {
                "content": pg_rca_json(
                    "INC-PG-FIX",
                    "Removed the 2x multiplier and confirmed raw_orders parity after reviewer feedback.",
                )
            },
        ],
    )

    gh_bin, gh_state_path = install_fake_gh(tmp_path)
    env = cli_env(gh_bin_dir=gh_bin.parent, postgres_dsn=dsn)

    run_out = run_cli_json(
        [
            "run",
            "--workspace",
            str(repo),
            "--runs-dir",
            str(runs_dir),
            "--run-id",
            run_id,
            "--provider",
            "fake_replay",
            "--replay-script",
            str(replay),
            "--dbt-run-results",
            str(repo / "target" / "run_results.json"),
        ],
        cwd=tmp_path,
        env=env,
    )
    assert run_out["status"] == "AWAITING_APPROVAL"
    assert run_out["has_approval_packet"] is True
    assert run_out["patched_files"] == ["models/marts/mart_daily_revenue.sql"]
    incident_id = run_out["incident_id"]

    packet = json.loads((runs_dir / run_id / "approval_packet.json").read_text(encoding="utf-8"))
    shadow = packet["shadow_verification"]
    assert shadow["passed"] is True
    assert shadow["backend_name"] == "postgres"
    assert shadow["shadow_schema"] == "shadow_run_pg_fix_e2e"
    assert shadow["dbt_run_ok"] is True
    assert shadow["dbt_test_ok"] is True

    assert pg_shadow_schemas(dsn) == set()
    assert pg_mart_totals(dsn) == {"2026-01-01": "300.00", "2026-01-02": "200.00"}
    assert git_cmd(repo, "rev-parse", "HEAD") == head_before
    assert sql_path.read_text(encoding="utf-8") == sql_before

    status_out = run_cli_json(
        ["status", run_id, "--runs-dir", str(runs_dir)],
        cwd=tmp_path,
        env=env,
    )
    assert status_out["status"] == "AWAITING_APPROVAL"

    reject_out = run_cli_json(
        [
            "resume",
            run_id,
            "--runs-dir",
            str(runs_dir),
            "--reject",
            "--reason",
            "Confirm raw_orders parity alongside mart_daily_revenue.",
        ],
        cwd=tmp_path,
        env=env,
    )
    assert reject_out["status"] == "AWAITING_APPROVAL"
    assert reject_out["rejection_count"] == 1
    assert reject_out["max_turns"] == 28
    assert pg_shadow_schemas(dsn) == set()

    updated_rca = json.loads((runs_dir / run_id / "rca_report.json").read_text(encoding="utf-8"))
    assert "reviewer feedback" in updated_rca["root_cause_summary"]
    assert pg_mart_totals(dsn) == {"2026-01-01": "300.00", "2026-01-02": "200.00"}

    approve_out = run_cli_json(
        ["resume", run_id, "--runs-dir", str(runs_dir), "--approve"],
        cwd=tmp_path,
        env=env,
    )
    assert_pr_promotion_clean(
        approve_out,
        root=tmp_path,
        env=env,
        repo=repo,
        bare=bare,
        runs_dir=runs_dir,
        run_id=run_id,
        incident_id=incident_id,
        head_before=head_before,
        sql_path=sql_path,
        sql_before=sql_before,
        rel_sql_path="models/marts/mart_daily_revenue.sql",
        gh_state_path=gh_state_path,
        expected_pr_url="https://github.com/acme/ext-pg-shop/pull/1",
    )
    assert pg_shadow_schemas(dsn) == set()
    assert pg_mart_totals(dsn) == {"2026-01-01": "300.00", "2026-01-02": "200.00"}
