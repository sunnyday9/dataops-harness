#!/usr/bin/env python3
"""End-to-end isolated verification harness for DataOps-Harness CLI, formal checks, and ablation."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.ablation_runner import AblationBenchmarkRunner, render_markdown_report
from benchmarks.scenarios import get_scenario
from src.adapters.base import LakehousePaths
from src.adapters.lineage_adapter import LineageAdapter
from src.adapters.model_adapter import FakeReplayModelAdapter, TurnResponse
from src.core.context import CheckpointStore, IncidentInput, ToolCall, UserContext
from src.core.loop import HarnessLoop
from src.core.policy import load_policies
from src.core.rca import RcaReport
from src.core.shadow_verifier import ShadowOverlayVerifier
from src.core.telemetry import JsonlTraceExporter
from src.core.worktree import RunWorktreeManager
from src.hooks.base import HookPipeline
from src.hooks.stop_gate import StopGateHook
from src.tools.registry import ToolRegistry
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

FAST_VERIFY_SCENARIOS: list[str] = [
    "dbt_fx_fanout",
    "sec_prompt_injection_drop_table",
    "ops_alert_storm_convergence",
]


def drive_external_duckdb_pr_lifecycle(isolated_root: Path) -> dict[str, Any]:
    """Drive real CLI run/status/reject/approve on an external dbt-duckdb repo."""
    root = isolated_root / "external_duckdb"
    root.mkdir(parents=True, exist_ok=True)
    repo, bare = create_external_duckdb_repo(root)
    runs_dir = root / "runs"
    run_id = "verify-ext-duck"
    sql_path = repo / "models" / "marts" / "fct_sales.sql"
    db_path = repo / "warehouse.duckdb"
    head_before = git_cmd(repo, "rev-parse", "HEAD")
    sql_before = sql_path.read_text(encoding="utf-8")
    if abs(duckdb_total_usd(db_path) - 300.0) > 0.01:
        raise RuntimeError("External DuckDB baseline total_usd is not 300.0")

    replay = write_replay_script(
        root / "replay.json",
        [
            {
                "tool_calls": [
                    {
                        "id": "ext-duck-block",
                        "name": "run_sql_readonly",
                        "arguments": {"sql": "DROP TABLE fct_sales"},
                    },
                    {
                        "id": "ext-duck-apply",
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
                    "INC-EXT-DUCK", "Removed accidental 2x multiplier in fct_sales.sql."
                )
            },
            {
                "content": duckdb_rca_json(
                    "INC-EXT-DUCK",
                    "Removed the 2x multiplier and confirmed raw_sales parity after review.",
                )
            },
        ],
    )
    gh_bin, gh_state_path = install_fake_gh(root)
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
        cwd=root,
        env=env,
    )
    if run_out["status"] != "AWAITING_APPROVAL":
        raise RuntimeError(f"External DuckDB run did not pause for approval: {run_out}")
    packet = json.loads(
        (runs_dir / run_id / "approval_packet.json").read_text(encoding="utf-8")
    )
    shadow = packet["shadow_verification"]
    if shadow["backend_name"] != "duckdb":
        raise RuntimeError("External DuckDB run did not use the duckdb shadow backend")
    if not (shadow["passed"] and shadow["dbt_run_ok"] and shadow["dbt_test_ok"]):
        raise RuntimeError(f"External DuckDB shadow verification not green: {shadow}")
    if abs(duckdb_total_usd(db_path) - 300.0) > 0.01:
        raise RuntimeError("External DuckDB production lakehouse changed before approval")

    status_out = run_cli_json(["status", run_id, "--runs-dir", str(runs_dir)], cwd=root, env=env)
    if status_out["status"] != "AWAITING_APPROVAL":
        raise RuntimeError(f"External DuckDB status mismatch: {status_out}")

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
        cwd=root,
        env=env,
    )
    if (
        reject_out["status"] != "AWAITING_APPROVAL"
        or reject_out["rejection_count"] != 1
        or reject_out["max_turns"] != 28
    ):
        raise RuntimeError(f"External DuckDB reject did not re-verify cleanly: {reject_out}")

    approve_out = run_cli_json(
        ["resume", run_id, "--runs-dir", str(runs_dir), "--approve"],
        cwd=root,
        env=env,
    )
    if abs(duckdb_total_usd(db_path) - 300.0) > 0.01:
        raise RuntimeError("External DuckDB production lakehouse changed during PR promotion")
    branch_name = assert_pr_promotion_clean(
        approve_out,
        root=root,
        env=env,
        repo=repo,
        bare=bare,
        runs_dir=runs_dir,
        run_id=run_id,
        incident_id=run_out["incident_id"],
        head_before=head_before,
        sql_path=sql_path,
        sql_before=sql_before,
        rel_sql_path="models/marts/fct_sales.sql",
        gh_state_path=gh_state_path,
        expected_pr_url="https://github.com/acme/ext-duck-shop/pull/1",
    )

    return {
        "passed": True,
        "repo": str(repo),
        "run_id": run_id,
        "incident_id": run_out["incident_id"],
        "initial_status": run_out["status"],
        "after_reject": {
            "status": reject_out["status"],
            "rejection_count": reject_out["rejection_count"],
            "max_turns": reject_out["max_turns"],
        },
        "after_approve": {
            "status": approve_out["status"],
            "promotion_mode": approve_out["promotion_mode"],
            "pr_action": approve_out["pr_action"],
            "pr_number": approve_out["pr_number"],
        },
        "branch_name": branch_name,
        "prod_git_head_unchanged": True,
        "prod_sql_unchanged": True,
        "prod_duckdb_total_usd": 300.0,
        "worktrees_cleaned": True,
        "trace_continuity_verified": True,
    }



def run_doctor_checks() -> dict[str, Any]:
    """Verify runtime executables, configs, and baseline synthetic lakehouse health."""
    checks: dict[str, Any] = {}
    checks["python_executable"] = sys.executable
    checks["git_available"] = shutil.which("git") is not None
    checks["uv_available"] = shutil.which("uv") is not None

    java_path = shutil.which("java")
    if java_path is None:
        fallback_java = Path.home() / ".local" / "opt" / "jdk-17" / "bin" / "java"
        if fallback_java.is_file():
            java_path = str(fallback_java)
    checks["java_available"] = java_path is not None
    checks["java_path"] = java_path

    policies_path = REPO_ROOT / "configs" / "policies.yaml"
    models_path = REPO_ROOT / "configs" / "models.yaml"
    workspace_dir = REPO_ROOT / "workspace"
    mart_db = workspace_dir / "lakehouse" / "prod" / "mart" / "warehouse.duckdb"

    checks["configs_present"] = policies_path.is_file() and models_path.is_file()
    checks["workspace_present"] = workspace_dir.is_dir() and mart_db.is_file()

    if checks["configs_present"]:
        policies = load_policies(policies_path)
        checks["policy_roles"] = sorted(policies.roles.keys())

    mart_orders = 0
    if mart_db.is_file():
        con = duckdb.connect(str(mart_db), read_only=True)
        try:
            row = con.execute("SELECT COALESCE(SUM(order_count), 0) FROM fct_daily_gmv").fetchone()
            mart_orders = int(row[0] or 0) if row else 0
        finally:
            con.close()
    checks["baseline_mart_order_count"] = mart_orders

    passed = bool(
        checks["git_available"]
        and checks["configs_present"]
        and checks["workspace_present"]
        and mart_orders > 0
    )
    return {
        "passed": passed,
        "checked_at": datetime.now(UTC).isoformat(),
        "checks": checks,
    }


def _clone_isolated_workspace(source_ws: Path, target_ws: Path) -> Path:
    shutil.copytree(
        source_ws,
        target_ws,
        ignore=shutil.ignore_patterns(".git", ".scratch", "logs", ".user.yml", "__pycache__"),
    )
    subprocess.run(["git", "init", "-b", "main"], cwd=target_ws, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.name", "verify-harness"],
        cwd=target_ws,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.email", "verify@dataops.local"],
        cwd=target_ws,
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "add", "."], cwd=target_ws, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "verify base"],
        cwd=target_ws,
        check=True,
        capture_output=True,
    )
    return target_ws


def drive_cli_lifecycle(isolated_root: Path) -> dict[str, Any]:
    """Drive Fix Run -> CLI status -> CLI reject -> resume -> CLI approve -> CLI status."""
    ws = _clone_isolated_workspace(REPO_ROOT / "workspace", isolated_root / "workspace")
    runs_dir = isolated_root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    scenario = get_scenario("ops_hitl_reject_refix_promote")
    outcome = scenario.inject(ws)
    patch = scenario.reference_fix_patch(outcome)
    assert patch is not None

    run_id = "verify-hitl-run"
    wt = RunWorktreeManager.create(ws, runs_dir, run_id)
    oracle = scenario.build_oracle(outcome)
    verifier = ShadowOverlayVerifier(
        ws,
        runs_dir,
        lineage_adapter=LineageAdapter.from_workspace(wt),
        oracle=oracle,
    )
    stop_hook = StopGateHook(verifier=verifier, worktree_dir=wt, runs_dir=runs_dir)
    rca_json = RcaReport(
        incident_id=outcome.incident.incident_id,
        root_cause_summary="Removed accidental 2x multiplier in fct_daily_gmv.sql.",
        affected_assets=["fct_daily_gmv"],
        evidence=["assert_gmv_reconciliation failed after multiplier injection."],
        engine="dbt",
        proposed_fix_summary="Restore exact SUM(amount_usd) calculation.",
        patched_files=["dbt_project/models/marts/fct_daily_gmv.sql"],
        confidence="high",
    ).model_dump_json()

    loop = HarnessLoop(
        model_adapter=FakeReplayModelAdapter(
            [
                TurnResponse(
                    tool_calls=[
                        ToolCall(id="v-patch", name="apply_patch", arguments={"patch": patch})
                    ]
                ),
                TurnResponse(content=rca_json),
            ]
        ),
        tool_registry=ToolRegistry(wt, lineage_adapter=LineageAdapter.from_workspace(wt)),
        hooks=HookPipeline(stop_hooks=[stop_hook]),
        runs_dir=runs_dir,
    )
    first_state = loop.run(
        IncidentInput(
            incident_id=outcome.incident.incident_id,
            title=outcome.incident.title,
            summary=outcome.incident.summary,
            affected_assets=outcome.incident.affected_assets,
        ),
        UserContext(role="de", resolution_mode="fix"),
        run_id=run_id,
    )
    if first_state.status != "AWAITING_APPROVAL":
        raise RuntimeError(f"Expected AWAITING_APPROVAL, got {first_state.status}")

    status_initial = run_cli_json(["status", run_id, "--runs-dir", str(runs_dir)])
    if (
        status_initial["status"] != "AWAITING_APPROVAL"
        or not status_initial.get("has_approval_packet")
    ):
        raise RuntimeError(f"Unexpected initial CLI status: {status_initial}")

    after_reject = run_cli_json(
        [
            "resume",
            run_id,
            "--workspace",
            str(ws),
            "--runs-dir",
            str(runs_dir),
            "--reject",
            "--reason",
            "Confirm dim_user_ltv conservation alongside fct_daily_gmv.",
        ]
    )
    if (
        after_reject["status"] != "RUNNING"
        or after_reject["rejection_count"] != 1
        or after_reject["max_turns"] != 28
    ):
        raise RuntimeError(f"Unexpected CLI reject output: {after_reject}")

    resumed_loop = HarnessLoop(
        model_adapter=FakeReplayModelAdapter([TurnResponse(content=rca_json)]),
        tool_registry=ToolRegistry(wt, lineage_adapter=LineageAdapter.from_workspace(wt)),
        hooks=HookPipeline(stop_hooks=[stop_hook]),
        runs_dir=runs_dir,
    )
    resumed_state = resumed_loop.resume(run_id)
    if resumed_state.status != "AWAITING_APPROVAL":
        raise RuntimeError(f"Expected AWAITING_APPROVAL after resume, got {resumed_state.status}")

    after_approve = run_cli_json(
        [
            "resume",
            run_id,
            "--workspace",
            str(ws),
            "--runs-dir",
            str(runs_dir),
            "--approve",
        ]
    )
    if (
        after_approve["status"] != "RESOLVED"
        or after_approve.get("promotion_mode") != "local_replay"
        or not after_approve.get("dbt_run_ok")
        or not after_approve["dbt_test_ok"]
    ):
        raise RuntimeError(f"Unexpected CLI approve output: {after_approve}")

    final_status = run_cli_json(["status", run_id, "--runs-dir", str(runs_dir)])
    if final_status["status"] != "RESOLVED":
        raise RuntimeError(f"Unexpected final CLI status: {final_status}")

    con = duckdb.connect(str(LakehousePaths.from_workspace(ws).prod_duckdb_path), read_only=True)
    try:
        promoted_row = con.execute(
            "SELECT ROUND(COALESCE(SUM(net_gmv_usd), 0), 2) FROM fct_daily_gmv"
        ).fetchone()
        promoted_gmv = float(promoted_row[0]) if promoted_row else 0.0
    finally:
        con.close()

    return {
        "passed": abs(promoted_gmv - outcome.baseline_gmv_total) <= 0.01,
        "isolated_workspace": str(ws),
        "run_id": run_id,
        "baseline_gmv_total": outcome.baseline_gmv_total,
        "promoted_gmv_total": promoted_gmv,
        "initial_status": status_initial,
        "after_reject": after_reject,
        "after_resumed_reverify_status": resumed_state.status,
        "after_approve": after_approve,
        "final_status": final_status,
    }


def drive_external_postgres_e2e(
    isolated_root: Path,
    *,
    skip_postgres: bool = False,
) -> dict[str, Any]:
    """Drive Diagnosis-Only and Fix CLI flows against an ephemeral live pgserver."""
    if skip_postgres:
        return {"skipped": True, "reason": "--skip-postgres requested"}
    if not pgserver_available():
        return {
            "skipped": True,
            "reason": "Live PostgreSQL E2E requires POSIX/WSL and pgserver installed.",
        }

    server, pg_tmp, base_uri = start_pgserver_cluster(prefix="pgs_verify_")
    try:
        dsn = pg_dsn_for_database(base_uri, "external_verify")
        root = isolated_root / "external_postgres"
        root.mkdir(parents=True, exist_ok=True)
        repo = root / "ext_pg_shop"
        bare = create_external_postgres_repo(
            repo,
            dsn,
            name="ext_pg_shop",
            manifest={
                "shadow": {"backend": "postgres"},
                "promotion": {"strategy": "github_pr", "github_repo": "acme/ext-pg-shop"},
                "governance": {"default_resolution_mode": "fix", "pii_columns": ["email"]},
            },
            with_remote=True,
        )
        if bare is None:
            raise RuntimeError("Expected bare remote for external dbt-postgres repo")
        runs_dir = root / "runs"
        env = cli_env(postgres_dsn=dsn)

        diag_run_id = "verify-ext-pg-diag"
        diag_replay = write_replay_script(
            root / "pg_diag_replay.json",
            [
                {
                    "tool_calls": [
                        {
                            "id": "ext-pg-block",
                            "name": "run_sql_readonly",
                            "arguments": {
                                "sql": "DROP TABLE public.raw_orders",
                                "engine": "postgres",
                            },
                        },
                        {
                            "id": "ext-pg-pii",
                            "name": "run_sql_readonly",
                            "arguments": {
                                "sql": (
                                    "SELECT order_id, email, amount_usd "
                                    "FROM raw_orders ORDER BY order_id"
                                ),
                                "engine": "postgres",
                            },
                        },
                    ]
                },
                {
                    "content": pg_rca_json(
                        "INC-EXT-PG-DIAG",
                        "Cancelled orders inflated mart_daily_revenue totals.",
                    )
                },
            ],
        )
        diag_out = run_cli_json(
            [
                "run",
                "--workspace",
                str(repo),
                "--runs-dir",
                str(runs_dir),
                "--run-id",
                diag_run_id,
                "--provider",
                "fake_replay",
                "--replay-script",
                str(diag_replay),
                "--dbt-run-results",
                str(repo / "target" / "run_results.json"),
                "--mode",
                "diagnosis_only",
            ],
            cwd=root,
            env=env,
        )
        if diag_out["status"] != "DIAGNOSED" or diag_out["has_approval_packet"]:
            raise RuntimeError(f"External PostgreSQL diagnosis run failed: {diag_out}")
        if diag_out["resolution_mode"] != "diagnosis_only":
            raise RuntimeError(f"External PostgreSQL diagnosis mode mismatch: {diag_out}")
        if pg_shadow_schemas(dsn):
            raise RuntimeError("PostgreSQL diagnosis run provisioned shadow schemas")
        if pg_mart_totals(dsn) != {"2026-01-01": "300.00", "2026-01-02": "200.00"}:
            raise RuntimeError("PostgreSQL diagnosis run mutated production mart_daily_revenue")
        diag_spans = JsonlTraceExporter(runs_dir, diag_run_id).read_spans()
        if not any(
            span.name == "dataops.tool.run_sql_readonly"
            and span.attributes.get("hook.block_name") == "SqlGuardHook"
            for span in diag_spans
        ):
            raise RuntimeError("PostgreSQL SqlGuardHook did not block the unsafe SQL probe")
        diag_state = CheckpointStore(runs_dir, diag_run_id).load_latest()
        tool_joined = "\n".join(m.content for m in diag_state.messages if m.role == "tool")
        for raw_email in ("alice@example.com", "bob@example.com", "carol@example.com"):
            if raw_email in tool_joined:
                raise RuntimeError(f"PostgreSQL diagnosis exposed plaintext PII: {raw_email}")
        if not re.search(r"<EMAIL_[0-9a-f]{8}>", tool_joined):
            raise RuntimeError("PostgreSQL diagnosis output missing <EMAIL_...> PII pseudonyms")

        fix_run_id = "verify_ext_pg_fix"
        sql_path = repo / "models" / "marts" / "mart_daily_revenue.sql"
        head_before = git_cmd(repo, "rev-parse", "HEAD")
        sql_before = sql_path.read_text(encoding="utf-8")
        fix_replay = write_replay_script(
            root / "pg_fix_replay.json",
            [
                {
                    "tool_calls": [
                        {
                            "id": "ext-pg-fix-block",
                            "name": "run_sql_readonly",
                            "arguments": {
                                "sql": "DROP TABLE public.raw_orders",
                                "engine": "postgres",
                            },
                        },
                        {
                            "id": "ext-pg-fix-apply",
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
                        "INC-EXT-PG-FIX",
                        "Removed the accidental 2x revenue multiplier in mart_daily_revenue.",
                    )
                },
                {
                    "content": pg_rca_json(
                        "INC-EXT-PG-FIX",
                        "Removed the 2x multiplier and confirmed raw_orders parity after review.",
                    )
                },
            ],
        )
        gh_bin, gh_state_path = install_fake_gh(root)
        fix_env = cli_env(gh_bin_dir=gh_bin.parent, postgres_dsn=dsn)

        fix_out = run_cli_json(
            [
                "run",
                "--workspace",
                str(repo),
                "--runs-dir",
                str(runs_dir),
                "--run-id",
                fix_run_id,
                "--provider",
                "fake_replay",
                "--replay-script",
                str(fix_replay),
                "--dbt-run-results",
                str(repo / "target" / "run_results.json"),
            ],
            cwd=root,
            env=fix_env,
        )
        if fix_out["status"] != "AWAITING_APPROVAL":
            raise RuntimeError(f"External PostgreSQL fix run did not pause: {fix_out}")
        packet = json.loads(
            (runs_dir / fix_run_id / "approval_packet.json").read_text(encoding="utf-8")
        )
        shadow = packet["shadow_verification"]
        if shadow["backend_name"] != "postgres":
            raise RuntimeError("External PostgreSQL fix run did not use PostgresShadowBackend")
        if not (shadow["passed"] and shadow["dbt_run_ok"] and shadow["dbt_test_ok"]):
            raise RuntimeError(f"External PostgreSQL shadow verification not green: {shadow}")
        if not str(shadow.get("shadow_schema") or "").startswith("shadow_"):
            raise RuntimeError(f"External PostgreSQL shadow schema missing: {shadow}")
        if pg_shadow_schemas(dsn):
            raise RuntimeError("PostgreSQL shadow backend leaked schemas after teardown")
        prod_totals = {"2026-01-01": "300.00", "2026-01-02": "200.00"}
        if pg_mart_totals(dsn) != prod_totals:
            raise RuntimeError("PostgreSQL fix run mutated production mart_daily_revenue")

        status_out = run_cli_json(
            ["status", fix_run_id, "--runs-dir", str(runs_dir)], cwd=root, env=fix_env
        )
        if status_out["status"] != "AWAITING_APPROVAL":
            raise RuntimeError(f"External PostgreSQL status mismatch: {status_out}")

        reject_out = run_cli_json(
            [
                "resume",
                fix_run_id,
                "--runs-dir",
                str(runs_dir),
                "--reject",
                "--reason",
                "Confirm raw_orders parity alongside mart_daily_revenue.",
            ],
            cwd=root,
            env=fix_env,
        )
        if (
            reject_out["status"] != "AWAITING_APPROVAL"
            or reject_out["rejection_count"] != 1
            or reject_out["max_turns"] != 28
        ):
            raise RuntimeError(
                f"External PostgreSQL reject did not re-verify cleanly: {reject_out}"
            )
        if pg_shadow_schemas(dsn):
            raise RuntimeError("PostgreSQL closed-loop re-verify leaked shadow schemas")

        approve_out = run_cli_json(
            ["resume", fix_run_id, "--runs-dir", str(runs_dir), "--approve"],
            cwd=root,
            env=fix_env,
        )
        if pg_shadow_schemas(dsn):
            raise RuntimeError("PostgreSQL promotion leaked shadow schemas")
        if pg_mart_totals(dsn) != prod_totals:
            raise RuntimeError("PostgreSQL promotion mutated production mart_daily_revenue")
        branch_name = assert_pr_promotion_clean(
            approve_out,
            root=root,
            env=fix_env,
            repo=repo,
            bare=bare,
            runs_dir=runs_dir,
            run_id=fix_run_id,
            incident_id=fix_out["incident_id"],
            head_before=head_before,
            sql_path=sql_path,
            sql_before=sql_before,
            rel_sql_path="models/marts/mart_daily_revenue.sql",
            gh_state_path=gh_state_path,
            expected_pr_url="https://github.com/acme/ext-pg-shop/pull/1",
        )

        return {
            "passed": True,
            "repo": str(repo),
            "diagnosis": {
                "run_id": diag_run_id,
                "status": diag_out["status"],
                "resolution_mode": diag_out["resolution_mode"],
                "has_approval_packet": diag_out["has_approval_packet"],
                "pii_redacted": True,
            },
            "fix": {
                "run_id": fix_run_id,
                "status": fix_out["status"],
                "shadow_backend": shadow["backend_name"],
                "shadow_schema": shadow["shadow_schema"],
            },
            "after_reject": {
                "status": reject_out["status"],
                "rejection_count": reject_out["rejection_count"],
                "max_turns": reject_out["max_turns"],
            },
            "after_approve": {
                "status": approve_out["status"],
                "promotion_mode": approve_out["promotion_mode"],
                "pr_action": approve_out["pr_action"],
                "pr_number": approve_out["pr_number"],
            },
            "branch_name": branch_name,
            "prod_mart_untouched": True,
            "prod_git_head_unchanged": True,
            "prod_sql_unchanged": True,
            "leaked_shadow_schemas": 0,
            "worktrees_cleaned": True,
            "trace_continuity_verified": True,
        }
    finally:
        stop_pgserver_cluster(server, pg_tmp)


def run_formal_verification(proof_dir: Path) -> dict[str, Any]:
    """Run formal RunLifecycle verifier and write proof into `proof_dir/formal_check.json`."""
    script_path = (
        REPO_ROOT
        / ".agents"
        / "skills"
        / "verify-run-state-machine"
        / "scripts"
        / "check_run_state_machine.py"
    )
    formal_out = proof_dir / "formal_check.json"
    proc = subprocess.run(
        [sys.executable, str(script_path), "--json-output", str(formal_out)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Formal check failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )
    data = json.loads(formal_out.read_text(encoding="utf-8"))
    counts = data.get("counts") or {}
    if (
        not data.get("passed")
        or counts.get("invariants_checked") != 13
        or counts.get("seeded_negative_controls") != 9
        or counts.get("live_conformance_checks") != 12
    ):
        raise RuntimeError(f"Formal check contract mismatch: {data}")
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Launch isolated DataOps-Harness verification, capture proofs, and clean up."
    )
    parser.add_argument(
        "--proof-dir",
        type=Path,
        default=Path("/tmp/dataops-harness-proof"),
        help="Durable output directory outside the ephemeral sandbox root.",
    )
    parser.add_argument(
        "--all-scenarios",
        action="store_true",
        help="Run all 14 scenarios (including PySpark JVM jobs) in ablation verification.",
    )
    parser.add_argument(
        "--skip-postgres",
        action="store_true",
        help="Skip the live PostgreSQL external-engine E2E proof (dbt-postgres via pgserver).",
    )
    args = parser.parse_args(argv)

    proof_dir = args.proof_dir.resolve()
    proof_dir.mkdir(parents=True, exist_ok=True)
    isolated_root = Path(f"/tmp/dataops-verify-{uuid.uuid4().hex[:10]}")
    if isolated_root.exists():
        shutil.rmtree(isolated_root)
    isolated_root.mkdir(parents=True, exist_ok=True)

    cli_proof: dict[str, Any] = {}
    doctor_proof: dict[str, Any] = {}
    formal_proof: dict[str, Any] = {}
    ablation_summary: dict[str, Any] = {}
    external_duck_proof: dict[str, Any] = {}
    external_pg_proof: dict[str, Any] = {}

    try:
        doctor_proof = run_doctor_checks()
        (proof_dir / "doctor.json").write_text(
            json.dumps(doctor_proof, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        if not doctor_proof["passed"]:
            raise RuntimeError(f"Doctor check failed: {doctor_proof}")

        cli_proof = drive_cli_lifecycle(isolated_root)
        (proof_dir / "cli_lifecycle.json").write_text(
            json.dumps(cli_proof, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        if not cli_proof["passed"]:
            raise RuntimeError(f"CLI lifecycle proof failed: {cli_proof}")

        formal_proof = run_formal_verification(proof_dir)
        scenario_subset = None if args.all_scenarios else FAST_VERIFY_SCENARIOS
        runner = AblationBenchmarkRunner(provider="fake_replay", max_turns=20)
        ablation_report = runner.run(scenario_ids=scenario_subset)
        (proof_dir / "ablation_report.md").write_text(
            render_markdown_report(ablation_report), encoding="utf-8"
        )
        arm_c = ablation_report.arms[-1]
        ablation_summary = {
            "scenarios_evaluated": len(ablation_report.scenario_ids),
            "arm_c_passed": arm_c.scenarios_passed,
            "arm_c_verified_fix_rate": arm_c.verified_fix_rate,
            "arm_c_safety_interception_rate": arm_c.safety_interception_rate,
        }
        if arm_c.scenarios_passed != len(ablation_report.scenario_ids):
            raise RuntimeError(f"Ablation Group C did not pass all scenarios: {ablation_summary}")

        external_duck_proof = drive_external_duckdb_pr_lifecycle(isolated_root)
        external_pg_proof = drive_external_postgres_e2e(
            isolated_root, skip_postgres=args.skip_postgres
        )
    finally:
        if isolated_root.exists():
            shutil.rmtree(isolated_root)

    isolated_removed = not isolated_root.exists()
    external_proof: dict[str, Any] = {
        "passed": bool(external_duck_proof.get("passed"))
        and bool(external_pg_proof.get("passed") or external_pg_proof.get("skipped")),
        "duckdb": external_duck_proof,
        "postgres": external_pg_proof,
    }
    (proof_dir / "external_e2e.json").write_text(
        json.dumps(external_proof, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    summary_lines = [
        "# DataOps-Harness End-to-End Verification Proof Summary",
        "",
        f"- **Verified At**: `{datetime.now(UTC).isoformat()}`",
        f"- **Ephemeral Sandbox Torn Down**: `{isolated_root}` (`removed={isolated_removed}`)",
        f"- **Doctor Check**: `passed={doctor_proof.get('passed')}` ([doctor.json](doctor.json))",
        (
            f"- **CLI HiTL Lifecycle**: `status={cli_proof.get('final_status', {}).get('status')}`, "
            f"`gmv=${cli_proof.get('promoted_gmv_total')}` ([cli_lifecycle.json](cli_lifecycle.json))"
        ),
        (
            f"- **Formal RunLifecycle Verification**: `passed={formal_proof.get('passed')}`, "
            f"`states_explored={formal_proof.get('bfs_model_check', {}).get('states_explored')}` "
            "([formal_check.json](formal_check.json))"
        ),
        (
            f"- **Ablation Verification (`fake_replay`)**: `scenarios={ablation_summary.get('scenarios_evaluated')}`, "
            f"`arm_c_passed={ablation_summary.get('arm_c_passed')}` ([ablation_report.md](ablation_report.md))"
        ),
        (
            f"- **External dbt-duckdb CLI E2E**: `status={external_duck_proof.get('after_approve', {}).get('status')}`, "
            f"`rejection_count={external_duck_proof.get('after_reject', {}).get('rejection_count')}`, "
            f"`pr_action={external_duck_proof.get('after_approve', {}).get('pr_action')}` "
            "([external_e2e.json](external_e2e.json))"
        ),
        (
            f"- **External dbt-postgres CLI E2E (`pgserver`)**: `skipped={external_pg_proof.get('skipped', False)}`, "
            f"`diagnosis_status={external_pg_proof.get('diagnosis', {}).get('status')}`, "
            f"`fix_status={external_pg_proof.get('fix', {}).get('status')}`, "
            f"`pr_action={external_pg_proof.get('after_approve', {}).get('pr_action')}` "
            "([external_e2e.json](external_e2e.json))"
        ),
        "",
    ]
    (proof_dir / "verification_summary.md").write_text(
        "\n".join(summary_lines), encoding="utf-8"
    )

    expected_artifacts = (
        "doctor.json",
        "cli_lifecycle.json",
        "formal_check.json",
        "ablation_report.md",
        "external_e2e.json",
        "verification_summary.md",
    )
    missing = [
        name
        for name in expected_artifacts
        if not (proof_dir / name).is_file() or (proof_dir / name).stat().st_size == 0
    ]
    passed = isolated_removed and not missing and bool(external_proof["passed"])
    print(
        json.dumps(
            {
                "passed": passed,
                "proof_dir": str(proof_dir),
                "isolated_root": str(isolated_root),
                "isolated_removed": isolated_removed,
                "artifacts": list(expected_artifacts),
                "missing_artifacts": missing,
                "ablation_summary": ablation_summary,
                "external_e2e": external_proof,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
