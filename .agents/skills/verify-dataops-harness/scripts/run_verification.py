#!/usr/bin/env python3
"""End-to-end isolated verification harness for DataOps-Harness CLI, formal checks, and ablation."""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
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
from src.adapters.github_pr import build_incident_branch_name
from src.adapters.lineage_adapter import LineageAdapter
from src.adapters.model_adapter import FakeReplayModelAdapter, TurnResponse
from src.adapters.remote_spark import (
    FakeRemoteSparkBackend,
    FakeRemoteSparkScenario,
    RemoteSparkShadowBackend,
)
from src.core.context import CheckpointStore, IncidentInput, RunState, ToolCall, UserContext
from src.core.loop import HarnessLoop
from src.core.policy import load_policies
from src.core.project import discover_project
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
from tests.test_feishu_adapter import (
    APP_SECRET,
    APPROVAL_SECRET,
    CHAT_ID,
    ENCRYPT_KEY,
    NOTIFICATION_FILENAME,
    VERIFICATION_TOKEN,
    _audit_records,
    _card_action_event,
    _create_paused_run,
    _decision_records,
    _extract_button_value,
    _feishu_cli_env,
    _http_json,
    _make_packet,
    _post_feishu_http,
    _running_emulator,
    _serve_cli,
    verify_feishu_action_value,
)
from tests.test_remote_spark_protocol import (
    _SAFE_JOB_NAME_RE,
    _create_remote_spark_repo,
    _events_for,
    _FakeClock,
    _worktree_with_patch,
)

FAST_VERIFY_SCENARIOS: list[str] = [
    "dbt_fx_fanout",
    "sec_prompt_injection_drop_table",
    "ops_alert_storm_convergence",
]
APPROVAL_DAEMON_CHECK_NAMES: tuple[str, ...] = (
    "pause_approve_replay",
    "pause_reject_replay",
)
REMOTE_SPARK_CHECK_NAMES: tuple[str, ...] = (
    "success_lifecycle",
    "timeout_cancel_teardown",
)
REMOTE_SPARK_SUCCESS_EVENTS: list[str] = [
    "submit",
    "poll",
    "fetch_logs",
    "fetch_metrics",
    "teardown",
]
EXPECTED_PROOF_ARTIFACTS: tuple[str, ...] = (
    "doctor.json",
    "cli_lifecycle.json",
    "formal_check.json",
    "approval_daemon.json",
    "remote_spark_e2e.json",
    "ablation_report.md",
    "external_e2e.json",
    "verification_summary.md",
)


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


def _find_lingering_serve_pids(sandbox_dir: Path) -> list[int]:
    """Return PIDs of any `src.cli serve` processes still referencing `sandbox_dir`."""
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return []
    targets = {str(sandbox_dir), str(sandbox_dir.resolve())}
    self_pid = os.getpid()
    lingering: list[int] = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == self_pid:
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        args = [part.decode("utf-8", errors="ignore") for part in raw.split(b"\x00") if part]
        if "src.cli" in args and "serve" in args:
            matched = False
            for arg in args:
                candidate = arg.split("=", 1)[1] if "=" in arg else arg
                if any(
                    candidate == target or candidate.startswith(f"{target}{os.sep}")
                    for target in targets
                ):
                    matched = True
                    break
            if matched:
                lingering.append(pid)
    return sorted(lingering)


def _assert_healthz_ok(base_url: str) -> int:
    status, payload, _ = _http_json("GET", f"{base_url}/healthz", timeout=2.0)
    if status != 200 or payload != {"status": "ok"}:
        raise RuntimeError(f"Unexpected /healthz response: status={status} payload={payload!r}")
    return status


def _run_approval_daemon_approve_check(sandbox_dir: Path) -> dict[str, Any]:
    """Drive real `src.cli serve` + Feishu emulator approve/replay via lightweight `github_pr`."""
    started = time.monotonic()
    approve_root = sandbox_dir / "approve"
    approve_root.mkdir(parents=True, exist_ok=True)
    bare = approve_root / "origin.git"
    subprocess.run(["git", "init", "--bare", "-b", "main", str(bare)], check=True, capture_output=True)

    prod_ws = approve_root / "workspace"
    (prod_ws / "models").mkdir(parents=True)
    (prod_ws / "dataops-harness.yaml").write_text(
        "version: 1\npromotion:\n  strategy: github_pr\n  github_repo: acme/verify-approval-daemon\n",
        encoding="utf-8",
    )
    sql_path = prod_ws / "models" / "fct_orders.sql"
    sql_before = "SELECT 1 * 2 AS order_id\n"
    sql_path.write_text(sql_before, encoding="utf-8")

    git_cmd(prod_ws, "init", "-b", "main")
    git_cmd(prod_ws, "config", "user.name", "verify-harness")
    git_cmd(prod_ws, "config", "user.email", "verify@dataops.local")
    git_cmd(prod_ws, "add", ".")
    git_cmd(prod_ws, "commit", "-m", "baseline")
    git_cmd(prod_ws, "remote", "add", "origin", str(bare))
    git_cmd(prod_ws, "push", "-u", "origin", "main")
    head_before = git_cmd(prod_ws, "rev-parse", "HEAD")

    runs_dir = approve_root / "runs"
    run_id = "run-verify-feishu-approve"
    incident_id = "INC-VERIFY-FEISHU-APPROVE"
    wt = RunWorktreeManager.create(prod_ws, runs_dir, run_id)
    (wt / "models" / "fct_orders.sql").write_text("SELECT 1 AS order_id\n", encoding="utf-8")

    packet = _make_packet(run_id, incident_id)
    packet.shadow_verification.worktree_path = str(wt)
    packet_path = runs_dir / run_id / "approval_packet.json"
    packet_path.parent.mkdir(parents=True, exist_ok=True)
    packet_path.write_text(packet.model_dump_json(indent=2), encoding="utf-8")

    checkpoint_store = CheckpointStore(runs_dir, run_id)
    state = RunState(
        run_id=run_id,
        incident=IncidentInput(
            incident_id=incident_id,
            title="GMV doubled",
            summary="fct_orders revenue doubled",
            affected_assets=["fct_orders"],
        ),
        user_context=UserContext(role="de", resolution_mode="fix"),
        status="AWAITING_APPROVAL",
        max_turns=20,
        patched_files=["models/fct_orders.sql"],
        metadata={"approval_packet": packet.model_dump(mode="json")},
    )
    checkpoint_store.append("hitl_requested", state)
    events_before = checkpoint_store.read_events()

    gh_bin, gh_state_path = install_fake_gh(approve_root)
    expected_branch = build_incident_branch_name(incident_id)

    with _running_emulator() as emulator:
        serve_env = {
            **_feishu_cli_env(emulator),
            "PATH": f"{gh_bin.parent}{os.pathsep}{os.environ.get('PATH', '')}",
        }
        with _serve_cli(prod_ws, runs_dir, APPROVAL_SECRET, feishu_env=serve_env) as base_url:
            healthz_status = _assert_healthz_ok(base_url)
            messages = emulator.wait_for_messages(1, timeout=30.0)
            time.sleep(0.2)
            if emulator.message_count() != 1:
                raise RuntimeError(f"Expected 1 Feishu card, got {emulator.message_count()}")
            if messages[0]["receive_id"] != CHAT_ID:
                raise RuntimeError(f"Unexpected Feishu receive_id: {messages[0]['receive_id']!r}")
            card = emulator.latest_card()
            if card.get("schema") != "2.0":
                raise RuntimeError(f"Expected Feishu card schema 2.0, got {card.get('schema')!r}")

            approve_value = _extract_button_value(card, "approve")
            reject_value = _extract_button_value(card, "reject")
            if approve_value.get("run_id") != run_id or reject_value.get("run_id") != run_id:
                raise RuntimeError("Feishu card button payload run_id mismatch")
            verify_feishu_action_value(approve_value, secret=APPROVAL_SECRET)
            verify_feishu_action_value(reject_value, secret=APPROVAL_SECRET)

            status, payload, _ = _post_feishu_http(
                base_url,
                _card_action_event(approve_value, event_id="evt-verify-approve-1"),
                nonce="nonce-verify-approve-1",
            )
            if status != 200 or payload.get("toast", {}).get("type") != "success":
                raise RuntimeError(f"Approve callback failed: status={status} payload={payload!r}")
            if (
                payload.get("card", {}).get("type") != "raw"
                or payload.get("card", {}).get("data", {}).get("schema") != "2.0"
            ):
                raise RuntimeError(f"Unexpected approve card update payload: {payload!r}")

            final_state = checkpoint_store.load_latest()
            if final_state.status != "RESOLVED":
                raise RuntimeError(f"Expected RESOLVED after approve, got {final_state.status!r}")
            events_after = checkpoint_store.read_events()
            if len(events_after) != len(events_before) + 1 or events_after[-1]["event_type"] != "run_promoted":
                raise RuntimeError(f"Unexpected events after approve: {events_after!r}")
            decisions = _decision_records(runs_dir, run_id)
            if len(decisions) != 1 or decisions[0]["channel"] != "feishu" or decisions[0]["decision"] != "approve":
                raise RuntimeError(f"Unexpected decisions after approve: {decisions!r}")
            if git_cmd(prod_ws, "rev-parse", "HEAD") != head_before:
                raise RuntimeError("Production git HEAD changed during github_pr promotion")
            if sql_path.read_text(encoding="utf-8") != sql_before:
                raise RuntimeError("Production SQL mutated during github_pr promotion")
            if wt.exists():
                raise RuntimeError(f"Run worktree was not cleaned up: {wt}")
            pushed_sql = git_cmd(bare, "show", f"refs/heads/{expected_branch}:models/fct_orders.sql")
            if "SELECT 1 AS order_id" not in pushed_sql or "* 2" in pushed_sql:
                raise RuntimeError(f"Unexpected pushed SQL on {expected_branch}: {pushed_sql!r}")
            gh_state = json.loads(gh_state_path.read_text(encoding="utf-8"))
            if len(gh_state["prs"]) != 1:
                raise RuntimeError(f"Expected 1 PR recorded in fake gh state, got {gh_state!r}")

            marker_path = runs_dir / run_id / NOTIFICATION_FILENAME
            if not marker_path.is_file():
                raise RuntimeError(f"Missing notification marker: {marker_path}")
            marker_text = marker_path.read_text(encoding="utf-8")
            marker_data = json.loads(marker_text)
            if marker_data.get("run_id") != run_id:
                raise RuntimeError(f"Unexpected marker run_id: {marker_data!r}")
            for secret in (APP_SECRET, VERIFICATION_TOKEN, ENCRYPT_KEY, APPROVAL_SECRET):
                if secret in marker_text:
                    raise RuntimeError("Secret leaked into Feishu notification marker")

            audit = _audit_records(runs_dir)[-1]
            if (
                audit.get("outcome") != "applied"
                or audit.get("reason") != "approve_applied"
                or audit.get("channel") != "feishu"
            ):
                raise RuntimeError(f"Unexpected approve audit record: {audit!r}")

            replay_status, replay_payload, _ = _post_feishu_http(
                base_url,
                _card_action_event(approve_value, event_id="evt-verify-approve-2"),
                nonce="nonce-verify-approve-2",
            )
            if replay_status != 200 or replay_payload.get("toast", {}).get("type") != "info":
                raise RuntimeError(
                    f"Approve replay failed: status={replay_status} payload={replay_payload!r}"
                )
            if checkpoint_store.read_events() != events_after:
                raise RuntimeError("Approve replay mutated checkpoint events")
            if len(_decision_records(runs_dir, run_id)) != 1:
                raise RuntimeError("Approve replay duplicated decision record")
            if len(json.loads(gh_state_path.read_text(encoding="utf-8"))["prs"]) != 1:
                raise RuntimeError("Approve replay duplicated PR creation")
            if emulator.message_count() != 1:
                raise RuntimeError("Approve replay emitted duplicate Feishu card")
            replay_audit = _audit_records(runs_dir)[-1]
            if replay_audit.get("outcome") != "replayed":
                raise RuntimeError(f"Unexpected approve replay audit record: {replay_audit!r}")

    return {
        "name": "pause_approve_replay",
        "status": "passed",
        "duration_seconds": round(time.monotonic() - started, 3),
        "healthz_status": healthz_status,
        "final_status": final_state.status,
        "promotion_mode": "github_pr",
        "branch_name": expected_branch,
        "pr_count": 1,
        "replay_toast_type": replay_payload["toast"]["type"],
        "replay_audit_outcome": replay_audit["outcome"],
    }


def _run_approval_daemon_reject_check(sandbox_dir: Path) -> dict[str, Any]:
    """Drive real `src.cli serve` + Feishu emulator reject and replay idempotency."""
    started = time.monotonic()
    reject_root = sandbox_dir / "reject"
    run_id = "run-verify-feishu-reject"
    incident_id = "INC-VERIFY-FEISHU-REJECT"
    workspace, runs_dir, _ = _create_paused_run(
        reject_root,
        run_id=run_id,
        incident_id=incident_id,
    )
    checkpoint_store = CheckpointStore(runs_dir, run_id)
    events_before = checkpoint_store.read_events()

    with _running_emulator() as emulator, _serve_cli(
        workspace,
        runs_dir,
        APPROVAL_SECRET,
        feishu_env=_feishu_cli_env(emulator),
    ) as base_url:
        healthz_status = _assert_healthz_ok(base_url)
        emulator.wait_for_messages(1, timeout=30.0)
        card = emulator.latest_card()
        reject_value = _extract_button_value(card, "reject")
        verify_feishu_action_value(reject_value, secret=APPROVAL_SECRET)

        status, payload, _ = _post_feishu_http(
            base_url,
            _card_action_event(
                reject_value,
                actor="ou_cli_reviewer",
                event_id="evt-verify-reject-1",
            ),
            nonce="nonce-verify-reject-1",
        )
        if status != 200 or payload.get("toast", {}).get("type") != "success":
            raise RuntimeError(f"Reject callback failed: status={status} payload={payload!r}")

        state = checkpoint_store.load_latest()
        if state.status != "RUNNING" or state.rejection_count != 1 or state.max_turns != 28:
            raise RuntimeError(
                f"Unexpected state after reject: status={state.status} "
                f"rejection_count={state.rejection_count} max_turns={state.max_turns}"
            )
        events_after = checkpoint_store.read_events()
        if len(events_after) != len(events_before) + 1 or events_after[-1]["event_type"] != "hitl_rejected":
            raise RuntimeError(f"Unexpected events after reject: {events_after!r}")
        decisions = _decision_records(runs_dir, run_id)
        if len(decisions) != 1 or decisions[0]["channel"] != "feishu" or decisions[0]["decision"] != "reject":
            raise RuntimeError(f"Unexpected decisions after reject: {decisions!r}")
        audit = _audit_records(runs_dir)[-1]
        if (
            audit.get("outcome") != "applied"
            or audit.get("reason") != "reject_applied"
            or audit.get("detail") != "status=RUNNING;rejection_count=1;max_turns=28"
        ):
            raise RuntimeError(f"Unexpected reject audit record: {audit!r}")

        replay_status, replay_payload, _ = _post_feishu_http(
            base_url,
            _card_action_event(
                reject_value,
                actor="ou_cli_reviewer",
                event_id="evt-verify-reject-2",
            ),
            nonce="nonce-verify-reject-2",
        )
        if replay_status != 200 or replay_payload.get("toast", {}).get("type") != "info":
            raise RuntimeError(
                f"Reject replay failed: status={replay_status} payload={replay_payload!r}"
            )
        if checkpoint_store.read_events() != events_after:
            raise RuntimeError("Reject replay mutated checkpoint events")
        if len(_decision_records(runs_dir, run_id)) != 1:
            raise RuntimeError("Reject replay duplicated decision record")
        if emulator.message_count() != 1:
            raise RuntimeError("Reject replay emitted duplicate Feishu card")
        replay_audit = _audit_records(runs_dir)[-1]
        if replay_audit.get("outcome") != "replayed" or replay_audit.get("reason") != "already_applied":
            raise RuntimeError(f"Unexpected reject replay audit record: {replay_audit!r}")

    return {
        "name": "pause_reject_replay",
        "status": "passed",
        "duration_seconds": round(time.monotonic() - started, 3),
        "healthz_status": healthz_status,
        "final_status": state.status,
        "rejection_count": state.rejection_count,
        "max_turns": state.max_turns,
        "replay_toast_type": replay_payload["toast"]["type"],
        "replay_audit_reason": replay_audit["reason"],
    }


def drive_approval_daemon_e2e(
    isolated_root: Path,
    *,
    checks: tuple[tuple[str, Callable[[Path], dict[str, Any]]], ...] | None = None,
) -> dict[str, Any]:
    """Run local Feishu emulator `src.cli serve` approve/reject/replay checks sequentially."""
    sandbox_dir = isolated_root / "approval_daemon"
    sandbox_dir.mkdir(parents=True, exist_ok=True)
    selected_checks = (
        checks
        if checks is not None
        else (
            ("pause_approve_replay", _run_approval_daemon_approve_check),
            ("pause_reject_replay", _run_approval_daemon_reject_check),
        )
    )

    started = time.monotonic()
    results: list[dict[str, Any]] = []
    expected_set = set(APPROVAL_DAEMON_CHECK_NAMES)
    seen_expected: set[str] = set()
    passed_expected: set[str] = set()
    failed_count = 0
    skipped_count = 0

    for check_name, check_fn in selected_checks:
        check_started = time.monotonic()
        try:
            raw_entry = check_fn(sandbox_dir)
            if not isinstance(raw_entry, dict):
                raise TypeError(f"Check {check_name!r} must return a dict, got {type(raw_entry).__name__}")
            entry = dict(raw_entry)
            entry["name"] = check_name
            entry.setdefault("duration_seconds", round(time.monotonic() - check_started, 3))
            status = entry.get("status")
        except (
            AssertionError,
            AttributeError,
            http.client.HTTPException,
            KeyError,
            OSError,
            RuntimeError,
            subprocess.SubprocessError,
            TypeError,
            ValueError,
        ) as exc:
            entry = {
                "name": check_name,
                "status": "failed",
                "duration_seconds": round(time.monotonic() - check_started, 3),
                "error": str(exc),
            }
            status = "failed"

        results.append(entry)
        if check_name in expected_set:
            seen_expected.add(check_name)
        if status == "passed" and check_name in expected_set:
            passed_expected.add(check_name)
        elif status == "skipped":
            skipped_count += 1
        elif status != "passed":
            failed_count += 1

    elapsed = time.monotonic() - started
    lingering_pids = _find_lingering_serve_pids(sandbox_dir)
    counts = {
        "expected": len(APPROVAL_DAEMON_CHECK_NAMES),
        "passed": len(passed_expected),
        "failed": failed_count,
        "skipped": skipped_count,
        "missing": len(expected_set - seen_expected),
    }
    passed = (
        counts["passed"] == len(APPROVAL_DAEMON_CHECK_NAMES)
        and counts["failed"] == 0
        and counts["skipped"] == 0
        and counts["missing"] == 0
        and len(results) == len(APPROVAL_DAEMON_CHECK_NAMES)
        and not lingering_pids
    )
    return {
        "passed": passed,
        "duration_seconds": round(elapsed, 3),
        "expected_checks": list(APPROVAL_DAEMON_CHECK_NAMES),
        "counts": counts,
        "checks": results,
        "lingering_daemon_pids": lingering_pids,
    }


def _run_remote_spark_success_check(sandbox_dir: Path) -> dict[str, Any]:
    """Verify RemoteSparkShadowBackend submit->poll->fetch_logs->fetch_metrics->teardown."""
    started = time.monotonic()
    success_root = sandbox_dir / "success"
    repo = _create_remote_spark_repo(success_root, with_dbt_test=True)
    project = discover_project(repo)
    expected_logs = "remote spark shard logs\nstage=1 ok\n"
    expected_metrics = {"num_tasks": 4, "failed_tasks": 0, "duration_ms": 12.5}
    fake = FakeRemoteSparkBackend(
        default_scenario=FakeRemoteSparkScenario(
            polls_until_terminal=1,
            logs=expected_logs,
            metrics=expected_metrics,
        )
    )
    backend = RemoteSparkShadowBackend(project, transport=fake, poll_interval_seconds=0.0)
    runs_dir = success_root / "runs"
    run_id = "run-verify-remote-ok"
    wt = _worktree_with_patch(repo, runs_dir, run_id)
    res = ShadowOverlayVerifier(repo, runs_dir, project=project, backend=backend).verify(run_id, wt)

    if res.passed is not True:
        raise RuntimeError(f"Expected remote Spark success verify to pass: {res.failure_reasons}")
    if res.backend_name != "remote_spark":
        raise RuntimeError(f"Unexpected backend_name: {res.backend_name!r}")
    if (
        res.oracle_verdict is None
        or res.oracle_verdict.passed is not True
        or res.oracle_verdict.oracle_name != "default_integrity"
    ):
        raise RuntimeError(f"Unexpected remote Spark oracle verdict: {res.oracle_verdict!r}")
    if len(res.spark_runs) != 1:
        raise RuntimeError(f"Expected 1 remote Spark run, got {len(res.spark_runs)}")

    run = res.spark_runs[0]
    if (
        run.get("state") != "succeeded"
        or run.get("returncode") != 0
        or run.get("timed_out") is not False
        or run.get("cancelled") is not False
    ):
        raise RuntimeError(f"Unexpected remote Spark run status: {run!r}")
    if (
        run.get("logs") != expected_logs
        or run.get("stdout") != expected_logs
        or run.get("metrics") != expected_metrics
    ):
        raise RuntimeError(f"Unexpected remote Spark logs/metrics: {run!r}")

    job_name = str(run.get("job_name") or "")
    if not job_name.startswith("dsh-") or len(job_name) > 63 or not _SAFE_JOB_NAME_RE.fullmatch(job_name):
        raise RuntimeError(f"Invalid remote Spark job_name: {job_name!r}")

    artifact_paths = run.get("artifact_paths") or {}
    if set(artifact_paths) != {"logs", "metrics", "evidence"}:
        raise RuntimeError(f"Unexpected remote Spark artifact keys: {artifact_paths!r}")
    for path_str in artifact_paths.values():
        if not Path(path_str).is_file():
            raise RuntimeError(f"Missing remote Spark artifact file: {path_str}")
    if Path(artifact_paths["logs"]).read_text(encoding="utf-8") != expected_logs:
        raise RuntimeError("Remote Spark logs artifact content mismatch")
    if json.loads(Path(artifact_paths["metrics"]).read_text(encoding="utf-8")) != expected_metrics:
        raise RuntimeError("Remote Spark metrics artifact content mismatch")
    evidence = json.loads(Path(artifact_paths["evidence"]).read_text(encoding="utf-8"))
    if (
        evidence.get("request", {}).get("job_path") != "spark_jobs/trivial_shadow.py"
        or evidence.get("artifacts", {}).get("logs") != expected_logs
        or evidence.get("artifacts", {}).get("metrics") != expected_metrics
    ):
        raise RuntimeError(f"Unexpected remote Spark evidence payload: {evidence!r}")

    summaries = res.shadow_metadata.get("remote_spark_jobs") or []
    if (
        len(summaries) != 1
        or summaries[0].get("metrics") != expected_metrics
        or summaries[0].get("evidence_path") != artifact_paths["evidence"]
    ):
        raise RuntimeError(f"Unexpected remote Spark metadata summaries: {summaries!r}")
    evidence_dir = res.shadow_metadata.get("remote_spark_evidence_dir")
    if not evidence_dir or not Path(evidence_dir).is_dir():
        raise RuntimeError(f"Missing remote Spark evidence dir: {evidence_dir!r}")
    if (runs_dir / run_id / "shadow").exists():
        raise RuntimeError("Remote Spark shadow dir was not removed on teardown")
    if fake.active_jobs or fake.outstanding_jobs:
        raise RuntimeError(
            f"Remote Spark jobs remained active={fake.active_jobs} outstanding={fake.outstanding_jobs}"
        )
    events = _events_for(fake, job_name)
    if events != REMOTE_SPARK_SUCCESS_EVENTS:
        raise RuntimeError(f"Unexpected remote Spark lifecycle events: {events!r}")

    return {
        "name": "success_lifecycle",
        "status": "passed",
        "duration_seconds": round(time.monotonic() - started, 3),
        "backend_name": res.backend_name,
        "job_name": job_name,
        "state": run["state"],
        "events": events,
        "oracle_name": res.oracle_verdict.oracle_name,
        "oracle_passed": res.oracle_verdict.passed,
        "metrics": expected_metrics,
        "evidence_artifacts": sorted(artifact_paths),
        "shadow_dir_removed": True,
        "active_jobs": list(fake.active_jobs),
        "outstanding_jobs": list(fake.outstanding_jobs),
    }


def _run_remote_spark_timeout_cancel_check(sandbox_dir: Path) -> dict[str, Any]:
    """Verify timeout cancels remote Spark job, preserves evidence, and tears down cleanly."""
    started = time.monotonic()
    timeout_root = sandbox_dir / "timeout"
    repo = _create_remote_spark_repo(timeout_root)
    project = discover_project(repo)
    clock = _FakeClock()
    expected_logs = "partial timeout log\n"
    expected_metrics = {"num_tasks": 1}
    fake = FakeRemoteSparkBackend(
        default_scenario=FakeRemoteSparkScenario(
            polls_until_terminal=None,
            logs=expected_logs,
            metrics=expected_metrics,
        )
    )
    backend = RemoteSparkShadowBackend(
        project,
        transport=fake,
        poll_interval_seconds=0.01,
        job_timeout_seconds=0.03,
        max_polls=100,
        clock=clock,
        sleep=clock.sleep,
    )
    runs_dir = timeout_root / "runs"
    run_id = "run-verify-remote-timeout"
    wt = _worktree_with_patch(repo, runs_dir, run_id)
    res = ShadowOverlayVerifier(repo, runs_dir, project=project, backend=backend).verify(run_id, wt)

    if res.passed is not False:
        raise RuntimeError("Expected timed-out remote Spark verify to fail")
    if not any("timed out" in reason for reason in res.failure_reasons):
        raise RuntimeError(f"Expected timeout failure reason, got {res.failure_reasons!r}")
    if res.oracle_verdict is not None:
        raise RuntimeError(f"Expected no oracle verdict on timeout, got {res.oracle_verdict!r}")
    if len(res.spark_runs) != 1:
        raise RuntimeError(f"Expected 1 timed-out remote Spark run, got {len(res.spark_runs)}")

    run = res.spark_runs[0]
    if (
        run.get("state") != "timed_out"
        or run.get("timed_out") is not True
        or run.get("cancelled") is not True
        or run.get("logs") != expected_logs
        or run.get("metrics") != expected_metrics
        or int(run.get("polls", 0)) < 2
    ):
        raise RuntimeError(f"Unexpected timed-out remote Spark run: {run!r}")

    job_name = str(run.get("job_name") or "")
    events = _events_for(fake, job_name)
    if not events or events[0] != "submit" or events.count("poll") < 2:
        raise RuntimeError(f"Unexpected timeout submit/poll events: {events!r}")
    cancel_idx = events.index("cancel")
    logs_idx = events.index("fetch_logs")
    metrics_idx = events.index("fetch_metrics")
    teardown_idx = events.index("teardown")
    if not (cancel_idx < logs_idx < metrics_idx < teardown_idx):
        raise RuntimeError(f"Unexpected timeout cleanup event order: {events!r}")
    if fake.active_jobs or fake.outstanding_jobs:
        raise RuntimeError(
            f"Timed-out remote Spark jobs leaked active={fake.active_jobs} "
            f"outstanding={fake.outstanding_jobs}"
        )
    if (runs_dir / run_id / "shadow").exists():
        raise RuntimeError("Timed-out remote Spark shadow dir was not removed")
    evidence_path = Path(run["artifact_paths"]["evidence"])
    if not evidence_path.is_file():
        raise RuntimeError(f"Missing timeout evidence file: {evidence_path}")
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    if (
        evidence.get("timed_out") is not True
        or evidence.get("artifacts", {}).get("logs") != expected_logs
    ):
        raise RuntimeError(f"Unexpected timeout evidence payload: {evidence!r}")

    return {
        "name": "timeout_cancel_teardown",
        "status": "passed",
        "duration_seconds": round(time.monotonic() - started, 3),
        "job_name": job_name,
        "state": run["state"],
        "timed_out": True,
        "cancelled": True,
        "events": events,
        "shadow_dir_removed": True,
        "active_jobs": list(fake.active_jobs),
        "outstanding_jobs": list(fake.outstanding_jobs),
    }


def drive_remote_spark_e2e(
    isolated_root: Path,
    *,
    checks: tuple[tuple[str, Callable[[Path], dict[str, Any]]], ...] | None = None,
) -> dict[str, Any]:
    """Run RemoteSparkShadowBackend fake-transport lifecycle checks sequentially."""
    sandbox_dir = isolated_root / "remote_spark"
    sandbox_dir.mkdir(parents=True, exist_ok=True)
    selected_checks = (
        checks
        if checks is not None
        else (
            ("success_lifecycle", _run_remote_spark_success_check),
            ("timeout_cancel_teardown", _run_remote_spark_timeout_cancel_check),
        )
    )

    started = time.monotonic()
    results: list[dict[str, Any]] = []
    expected_set = set(REMOTE_SPARK_CHECK_NAMES)
    seen_expected: set[str] = set()
    passed_expected: set[str] = set()
    failed_count = 0
    skipped_count = 0
    active_jobs: list[str] = []
    outstanding_jobs: list[str] = []

    for check_name, check_fn in selected_checks:
        check_started = time.monotonic()
        try:
            raw_entry = check_fn(sandbox_dir)
            if not isinstance(raw_entry, dict):
                raise TypeError(
                    f"Check {check_name!r} must return a dict, got {type(raw_entry).__name__}"
                )
            entry = dict(raw_entry)
            entry["name"] = check_name
            entry.setdefault("duration_seconds", round(time.monotonic() - check_started, 3))
            for list_field, target in (
                ("active_jobs", active_jobs),
                ("outstanding_jobs", outstanding_jobs),
            ):
                if list_field in entry:
                    raw_jobs = entry[list_field]
                    if not isinstance(raw_jobs, list) or any(
                        not isinstance(item, str) for item in raw_jobs
                    ):
                        raise TypeError(
                            f"Check {check_name!r} field {list_field!r} must be a list of strings"
                        )
                    for item in raw_jobs:
                        if item not in target:
                            target.append(item)
            status = entry.get("status")
        except (
            AssertionError,
            AttributeError,
            IndexError,
            KeyError,
            OSError,
            RuntimeError,
            subprocess.SubprocessError,
            TypeError,
            ValueError,
        ) as exc:
            entry = {
                "name": check_name,
                "status": "failed",
                "duration_seconds": round(time.monotonic() - check_started, 3),
                "error": str(exc),
            }
            status = "failed"

        results.append(entry)
        if check_name in expected_set:
            seen_expected.add(check_name)
        if status == "passed" and check_name in expected_set:
            passed_expected.add(check_name)
        elif status == "skipped":
            skipped_count += 1
        elif status != "passed":
            failed_count += 1

    elapsed = time.monotonic() - started
    active_jobs.sort()
    outstanding_jobs.sort()
    counts = {
        "expected": len(REMOTE_SPARK_CHECK_NAMES),
        "passed": len(passed_expected),
        "failed": failed_count,
        "skipped": skipped_count,
        "missing": len(expected_set - seen_expected),
    }
    passed = (
        counts["passed"] == len(REMOTE_SPARK_CHECK_NAMES)
        and counts["failed"] == 0
        and counts["skipped"] == 0
        and counts["missing"] == 0
        and len(results) == len(REMOTE_SPARK_CHECK_NAMES)
        and not active_jobs
        and not outstanding_jobs
    )
    return {
        "passed": passed,
        "duration_seconds": round(elapsed, 3),
        "expected_checks": list(REMOTE_SPARK_CHECK_NAMES),
        "counts": counts,
        "checks": results,
        "active_jobs": active_jobs,
        "outstanding_jobs": outstanding_jobs,
    }


def _is_non_negative_finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value >= 0
    )


def _validate_check_suite_proof(
    name: str,
    data: dict[str, Any],
    expected_check_names: tuple[str, ...],
    *,
    empty_list_fields: tuple[str, ...],
) -> list[str]:
    errors: list[str] = []
    expected_check_set = set(expected_check_names)
    expected_check_count = len(expected_check_names)

    if data.get("expected_checks") != list(expected_check_names):
        errors.append(f"{name}: expected_checks mismatch")
    if not _is_non_negative_finite_number(data.get("duration_seconds")):
        errors.append(f"{name}: invalid duration_seconds")

    checks = data.get("checks")
    checks_valid = False
    if not isinstance(checks, list) or len(checks) != expected_check_count:
        errors.append(f"{name}: checks list does not match expected checks")
    elif any(
        not isinstance(entry, dict)
        or not isinstance(entry.get("name"), str)
        or entry.get("status") != "passed"
        or not _is_non_negative_finite_number(entry.get("duration_seconds"))
        for entry in checks
    ) or {entry["name"] for entry in checks} != expected_check_set:
        errors.append(f"{name}: not all expected checks passed")
    else:
        checks_valid = True

    expected_counts = {
        "expected": expected_check_count,
        "passed": expected_check_count,
        "failed": 0,
        "skipped": 0,
        "missing": 0,
    }
    counts = data.get("counts")
    if (
        not isinstance(counts, dict)
        or set(counts) != set(expected_counts)
        or any(type(counts[k]) is not int or counts[k] != v for k, v in expected_counts.items())
    ):
        errors.append(f"{name}: counts mismatch")

    for field in empty_list_fields:
        if data.get(field) != []:
            if field == "lingering_daemon_pids":
                errors.append(f"{name}: lingering daemon PIDs present")
            else:
                errors.append(f"{name}: non-empty or invalid {field}")

    if name == "remote_spark_e2e.json" and checks_valid:
        checks_by_name = {entry["name"]: entry for entry in checks}
        if checks_by_name["success_lifecycle"].get("events") != REMOTE_SPARK_SUCCESS_EVENTS:
            errors.append("remote_spark_e2e.json: success_lifecycle events mismatch")
        timeout_entry = checks_by_name["timeout_cancel_teardown"]
        if timeout_entry.get("timed_out") is not True or timeout_entry.get("cancelled") is not True:
            errors.append("remote_spark_e2e.json: timeout_cancel_teardown flags mismatch")

    return errors


def validate_proof_artifacts(
    proof_dir: Path,
    expected_artifacts: tuple[str, ...] = EXPECTED_PROOF_ARTIFACTS,
) -> tuple[list[str], list[str]]:
    """Return `(missing, invalid)` artifact diagnostics for durable proof files."""
    missing: list[str] = []
    invalid: list[str] = []
    for name in expected_artifacts:
        path = proof_dir / name
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(name)
            continue
        if not name.endswith(".json"):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            invalid.append(f"{name}: malformed JSON ({exc})")
            continue
        if not isinstance(data, dict):
            invalid.append(f"{name}: malformed JSON (expected object)")
            continue
        if data.get("passed") is not True:
            invalid.append(f"{name}: passed is not true")
            continue
        if name == "approval_daemon.json":
            invalid.extend(
                _validate_check_suite_proof(
                    name,
                    data,
                    APPROVAL_DAEMON_CHECK_NAMES,
                    empty_list_fields=("lingering_daemon_pids",),
                )
            )
        elif name == "remote_spark_e2e.json":
            invalid.extend(
                _validate_check_suite_proof(
                    name,
                    data,
                    REMOTE_SPARK_CHECK_NAMES,
                    empty_list_fields=("active_jobs", "outstanding_jobs"),
                )
            )

    return missing, invalid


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
    approval_daemon_proof: dict[str, Any] = {}
    remote_spark_proof: dict[str, Any] = {}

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
        approval_proof_path = proof_dir / "approval_daemon.json"
        approval_proof_path.unlink(missing_ok=True)
        approval_daemon_proof = drive_approval_daemon_e2e(isolated_root)
        approval_proof_path.write_text(
            json.dumps(approval_daemon_proof, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        if not approval_daemon_proof["passed"]:
            raise RuntimeError(f"Approval daemon proof failed: {approval_daemon_proof}")

        remote_spark_proof_path = proof_dir / "remote_spark_e2e.json"
        remote_spark_proof_path.unlink(missing_ok=True)
        remote_spark_proof = drive_remote_spark_e2e(isolated_root)
        remote_spark_proof_path.write_text(
            json.dumps(remote_spark_proof, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        if not remote_spark_proof["passed"]:
            raise RuntimeError(f"Remote Spark proof failed: {remote_spark_proof}")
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
        (
            f"- **Approval Daemon (`src.cli serve` + Feishu Emulator)**: "
            f"`passed={approval_daemon_proof.get('passed')}`, "
            f"`checks_passed={approval_daemon_proof.get('counts', {}).get('passed', 0)}"
            f"/{approval_daemon_proof.get('counts', {}).get('expected', 0)}`, "
            f"`duration_seconds={approval_daemon_proof.get('duration_seconds')}` "
            "([approval_daemon.json](approval_daemon.json))"
        ),
        (
            f"- **Remote Spark (`RemoteSparkShadowBackend` Fake Transport)**: "
            f"`passed={remote_spark_proof.get('passed')}`, "
            f"`checks_passed={remote_spark_proof.get('counts', {}).get('passed', 0)}"
            f"/{remote_spark_proof.get('counts', {}).get('expected', 0)}`, "
            f"`duration_seconds={remote_spark_proof.get('duration_seconds')}` "
            "([remote_spark_e2e.json](remote_spark_e2e.json))"
        ),
        "",
    ]
    (proof_dir / "verification_summary.md").write_text(
        "\n".join(summary_lines), encoding="utf-8"
    )

    missing, invalid = validate_proof_artifacts(proof_dir, EXPECTED_PROOF_ARTIFACTS)
    passed = (
        isolated_removed
        and not missing
        and not invalid
        and bool(approval_daemon_proof.get("passed"))
        and bool(remote_spark_proof.get("passed"))
        and bool(external_proof["passed"])
    )
    print(
        json.dumps(
            {
                "passed": passed,
                "proof_dir": str(proof_dir),
                "isolated_root": str(isolated_root),
                "isolated_removed": isolated_removed,
                "artifacts": list(EXPECTED_PROOF_ARTIFACTS),
                "missing_artifacts": missing,
                "invalid_artifacts": invalid,
                "ablation_summary": ablation_summary,
                "external_e2e": external_proof,
                "approval_daemon": approval_daemon_proof,
                "remote_spark": remote_spark_proof,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
