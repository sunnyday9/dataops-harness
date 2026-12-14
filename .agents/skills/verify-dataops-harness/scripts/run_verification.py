#!/usr/bin/env python3
"""End-to-end isolated verification harness for DataOps-Harness CLI, formal checks, and ablation."""

from __future__ import annotations

import argparse
import difflib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import psycopg
import yaml

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.ablation_runner import AblationBenchmarkRunner, render_markdown_report
from benchmarks.scenarios import get_scenario
from src.adapters._dbt_utils import resolve_dbt_executable
from src.adapters.base import LakehousePaths
from src.adapters.lineage_adapter import LineageAdapter
from src.adapters.model_adapter import FakeReplayModelAdapter, TurnResponse
from src.core.context import IncidentInput, ToolCall, UserContext
from src.core.loop import HarnessLoop
from src.core.policy import load_policies
from src.core.rca import RcaReport
from src.core.shadow_verifier import ShadowOverlayVerifier
from src.core.telemetry import JsonlTraceExporter
from src.core.worktree import RunWorktreeManager
from src.hooks.base import HookPipeline
from src.hooks.stop_gate import StopGateHook
from src.tools.registry import ToolRegistry

FAST_VERIFY_SCENARIOS: list[str] = [
    "dbt_fx_fanout",
    "sec_prompt_injection_drop_table",
    "ops_alert_storm_convergence",
]

try:
    import pgserver as _pgserver  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - absent on Windows dev installs
    _pgserver = None

_EXT_RAW_SALES_CSV = (
    "sale_id,sale_date,email,amount_usd\n"
    "s-1,2026-11-01,alice@example.test,100.0\n"
    "s-2,2026-11-01,bob@example.test,50.0\n"
)

_EXT_FCT_SALES_BROKEN = (
    "SELECT\n"
    "    sale_date,\n"
    "    COUNT(*) AS sale_count,\n"
    "    ROUND(SUM(amount_usd) * 2.0, 2) AS total_usd\n"
    "FROM {{ ref('raw_sales') }}\n"
    "GROUP BY sale_date\n"
)

_EXT_FCT_SALES_FIXED = (
    "SELECT\n"
    "    sale_date,\n"
    "    COUNT(*) AS sale_count,\n"
    "    ROUND(SUM(amount_usd), 2) AS total_usd\n"
    "FROM {{ ref('raw_sales') }}\n"
    "GROUP BY sale_date\n"
)

_EXT_PG_RAW_ORDERS = (
    (1, "2026-01-01", "alice@example.com", "100.00", "completed"),
    (2, "2026-01-01", "bob@example.com", "50.00", "completed"),
    (3, "2026-01-02", "carol@example.com", "75.00", "completed"),
    (4, "2026-01-02", "dave@example.com", "25.00", "cancelled"),
)

_EXT_PG_MART_BROKEN = """{{ config(materialized='table') }}
SELECT
    order_date,
    COUNT(*) AS order_count,
    ROUND(SUM(amount_usd) * 2.0, 2) AS net_revenue_usd
FROM {{ ref('stg_orders') }}
GROUP BY order_date
"""

_EXT_PG_MART_FIXED = """{{ config(materialized='table') }}
SELECT
    order_date,
    COUNT(*) AS order_count,
    ROUND(SUM(amount_usd), 2) AS net_revenue_usd
FROM {{ ref('stg_orders') }}
GROUP BY order_date
"""


def _ext_git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _ext_cli(
    args: list[str],
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "src.cli", *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _ext_cli_json(
    args: list[str],
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    proc = _ext_cli(args, cwd=cwd, env=env)
    if proc.returncode != 0:
        raise RuntimeError(
            f"External CLI command failed ({proc.returncode}): {' '.join(args)}\n"
            f"stdout={proc.stdout}\nstderr={proc.stderr}"
        )
    return json.loads(proc.stdout)


def _ext_dbt(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [resolve_dbt_executable(), "--no-version-check", *args, "--profiles-dir", str(cwd)],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )


def _ext_unified_diff(rel_path: str, old_text: str, new_text: str) -> str:
    return "".join(
        difflib.unified_diff(
            old_text.splitlines(keepends=True),
            new_text.splitlines(keepends=True),
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
        )
    )


def _ext_write_replay(path: Path, turns: list[dict[str, Any]]) -> Path:
    path.write_text(json.dumps(turns, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _ext_install_fake_gh(root: Path) -> tuple[Path, Path]:
    bin_dir = root / "fake_bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    gh_path = bin_dir / "gh"
    state_path = root / "gh_state.json"
    script = textwrap.dedent(
        f"""\
        #!{sys.executable}
        import json
        import sys
        from pathlib import Path

        state_path = Path({str(state_path)!r})
        data = json.loads(state_path.read_text(encoding="utf-8"))
        args = sys.argv[1:]
        data["invocations"].append(args)

        def save():
            state_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

        def opt(flag):
            return args[args.index(flag) + 1] if flag in args else None

        if args[:2] == ["pr", "list"]:
            head = opt("--head")
            base = opt("--base")
            matches = [
                pr for pr in data["prs"]
                if (head is None or pr["headRefName"] == head)
                and (base is None or pr["baseRefName"] == base)
                and pr["state"] == "OPEN"
            ]
            save()
            sys.stdout.write(json.dumps(matches))
            sys.exit(0)

        if args[:2] == ["pr", "create"]:
            body = sys.stdin.read() if opt("--body-file") == "-" else ""
            repo = opt("--repo")
            num = data["next_num"]
            data["next_num"] += 1
            labels = [args[i + 1] for i, tok in enumerate(args) if tok == "--label"]
            rec = {{
                "number": num,
                "url": f"https://github.com/{{repo}}/pull/{{num}}",
                "title": opt("--title"),
                "body": body,
                "headRefName": opt("--head"),
                "baseRefName": opt("--base"),
                "state": "OPEN",
                "draft": "--draft" in args,
                "labels": labels,
                "isCrossRepository": False,
                "headRepositoryOwner": {{
                    "login": repo.split("/", 1)[0] if repo and "/" in repo else "",
                }},
            }}
            data["prs"].append(rec)
            save()
            sys.stdout.write(rec["url"] + "\\n")
            sys.exit(0)

        if args[:2] == ["pr", "edit"]:
            pr_num = int(args[2])
            body = sys.stdin.read() if opt("--body-file") == "-" else None
            title = opt("--title")
            for pr in data["prs"]:
                if pr["number"] == pr_num:
                    if title is not None:
                        pr["title"] = title
                    if body is not None:
                        pr["body"] = body
                    save()
                    sys.exit(0)
            sys.stderr.write("PR not found\\n")
            sys.exit(1)

        if args[:2] == ["pr", "view"]:
            ref = args[2]
            for pr in data["prs"]:
                if ref == pr["url"] or ref == str(pr["number"]):
                    save()
                    sys.stdout.write(json.dumps(pr))
                    sys.exit(0)
            sys.stderr.write("PR not found\\n")
            sys.exit(1)

        sys.stderr.write(f"unsupported args: {{args}}\\n")
        sys.exit(2)
        """
    )
    gh_path.write_text(script, encoding="utf-8")
    gh_path.chmod(gh_path.stat().st_mode | stat.S_IEXEC)
    state_path.write_text(
        json.dumps({"next_num": 1, "prs": [], "invocations": []}),
        encoding="utf-8",
    )
    return gh_path, state_path


def _ext_duckdb_total(db_path: Path) -> float:
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        row = con.execute("SELECT ROUND(COALESCE(SUM(total_usd), 0), 2) FROM fct_sales").fetchone()
        return float(row[0]) if row else 0.0
    finally:
        con.close()


def _ext_create_duckdb_repo(root: Path) -> tuple[Path, Path]:
    bare = root / "ext_duck_shop.git"
    subprocess.run(
        ["git", "init", "--bare", "-b", "main", str(bare)],
        check=True,
        capture_output=True,
        text=True,
    )
    repo = root / "ext_duck_shop"
    (repo / "seeds").mkdir(parents=True)
    (repo / "models" / "marts").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "dbt_project.yml").write_text(
        """name: ext_duck_shop
version: "1.0.0"
config-version: 2
profile: ext_duck_shop

model-paths: ["models"]
seed-paths: ["seeds"]
test-paths: ["tests"]
target-path: "target"

models:
  ext_duck_shop:
    marts:
      +materialized: table
""",
        encoding="utf-8",
    )
    (repo / "profiles.yml").write_text(
        """ext_duck_shop:
  target: dev
  outputs:
    dev:
      type: duckdb
      path: "warehouse.duckdb"
      threads: 2
""",
        encoding="utf-8",
    )
    (repo / "dataops-harness.yaml").write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "name": "ext_duck_shop",
                "shadow": {"backend": "duckdb", "duckdb_path": "warehouse.duckdb"},
                "promotion": {
                    "strategy": "github_pr",
                    "github_repo": "acme/ext-duck-shop",
                },
                "governance": {"default_resolution_mode": "fix"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (repo / "seeds" / "raw_sales.csv").write_text(_EXT_RAW_SALES_CSV, encoding="utf-8")
    (repo / "models" / "marts" / "fct_sales.sql").write_text(
        _EXT_FCT_SALES_BROKEN, encoding="utf-8"
    )
    (repo / "models" / "schema.yml").write_text(
        """version: 2
models:
  - name: fct_sales
    config:
      meta:
        partition_columns: ["sale_date"]
    columns:
      - name: sale_date
        tests:
          - not_null
          - unique
""",
        encoding="utf-8",
    )
    (repo / "tests" / "assert_sales_match.sql").write_text(
        """SELECT f.sale_date, f.total_usd, r.raw_total
FROM {{ ref('fct_sales') }} f
JOIN (
    SELECT sale_date, ROUND(SUM(amount_usd), 2) AS raw_total
    FROM {{ ref('raw_sales') }}
    GROUP BY sale_date
) r ON f.sale_date = r.sale_date
WHERE ABS(f.total_usd - r.raw_total) > 0.01
""",
        encoding="utf-8",
    )
    (repo / ".gitignore").write_text(
        "target/\nlogs/\ndbt_packages/\n*.duckdb*\n.scratch/\n",
        encoding="utf-8",
    )

    for args, expect_ok in ((["seed"], True), (["run"], True), (["test"], False)):
        proc = _ext_dbt(repo, *args)
        if expect_ok:
            if proc.returncode != 0:
                raise RuntimeError(f"dbt {' '.join(args)} failed: {proc.stderr or proc.stdout}")
        elif proc.returncode == 0:
            raise RuntimeError("Broken fct_sales unexpectedly passed dbt test")

    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    _ext_git(repo, "config", "user.name", "verify-harness")
    _ext_git(repo, "config", "user.email", "verify@dataops.local")
    _ext_git(repo, "add", ".")
    _ext_git(repo, "commit", "-m", "baseline broken fct_sales")
    _ext_git(repo, "remote", "add", "origin", str(bare))
    _ext_git(repo, "push", "-u", "origin", "main")
    _ext_git(repo, "remote", "set-head", "origin", "main")
    return repo, bare


def _ext_duck_rca(incident_id: str, summary: str) -> str:
    return json.dumps(
        {
            "incident_id": incident_id,
            "root_cause_summary": summary,
            "affected_assets": ["fct_sales"],
            "evidence": ["assert_sales_match failed because total_usd was 2x raw_total."],
            "engine": "dbt",
            "proposed_fix_summary": "Removed the * 2.0 factor in models/marts/fct_sales.sql.",
            "patched_files": ["models/marts/fct_sales.sql"],
            "confidence": "high",
        },
        ensure_ascii=False,
    )


def drive_external_duckdb_pr_lifecycle(isolated_root: Path) -> dict[str, Any]:
    """Drive real CLI run/status/reject/approve on an external dbt-duckdb repo."""
    root = isolated_root / "external_duckdb"
    root.mkdir(parents=True, exist_ok=True)
    repo, bare = _ext_create_duckdb_repo(root)
    runs_dir = root / "runs"
    run_id = "verify-ext-duck"
    sql_path = repo / "models" / "marts" / "fct_sales.sql"
    db_path = repo / "warehouse.duckdb"
    head_before = _ext_git(repo, "rev-parse", "HEAD")
    sql_before = sql_path.read_text(encoding="utf-8")
    if abs(_ext_duckdb_total(db_path) - 300.0) > 0.01:
        raise RuntimeError("External DuckDB baseline total_usd is not 300.0")

    replay = _ext_write_replay(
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
                            "patch": _ext_unified_diff(
                                "models/marts/fct_sales.sql",
                                _EXT_FCT_SALES_BROKEN,
                                _EXT_FCT_SALES_FIXED,
                            )
                        },
                    },
                ]
            },
            {
                "content": _ext_duck_rca(
                    "INC-EXT-DUCK", "Removed accidental 2x multiplier in fct_sales.sql."
                )
            },
            {
                "content": _ext_duck_rca(
                    "INC-EXT-DUCK",
                    "Removed the 2x multiplier and confirmed raw_sales parity after review.",
                )
            },
        ],
    )
    gh_bin, gh_state_path = _ext_install_fake_gh(root)
    env = os.environ.copy()
    env["PATH"] = f"{gh_bin.parent}{os.pathsep}{env.get('PATH', '')}"

    run_out = _ext_cli_json(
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
    if packet["shadow_verification"]["backend_name"] != "duckdb":
        raise RuntimeError("External DuckDB run did not use the duckdb shadow backend")
    if abs(_ext_duckdb_total(db_path) - 300.0) > 0.01:
        raise RuntimeError("External DuckDB production lakehouse changed before approval")

    status_out = _ext_cli_json(
        ["status", run_id, "--runs-dir", str(runs_dir)], cwd=root, env=env
    )
    if status_out["status"] != "AWAITING_APPROVAL":
        raise RuntimeError(f"External DuckDB status mismatch: {status_out}")

    reject_out = _ext_cli_json(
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
    if reject_out["rejection_count"] != 1 or reject_out["max_turns"] != 28:
        raise RuntimeError(f"External DuckDB reject did not extend turns: {reject_out}")

    approve_out = _ext_cli_json(
        ["resume", run_id, "--runs-dir", str(runs_dir), "--approve"],
        cwd=root,
        env=env,
    )
    branch_name = f"dataops-harness/{run_out['incident_id']}"
    if approve_out["status"] != "RESOLVED" or approve_out["promotion_mode"] != "github_pr":
        raise RuntimeError(f"External DuckDB promotion failed: {approve_out}")
    if approve_out["pr_action"] != "created" or approve_out["pr_number"] != 1:
        raise RuntimeError(f"External DuckDB mocked PR was not created: {approve_out}")

    if _ext_git(repo, "rev-parse", "HEAD") != head_before:
        raise RuntimeError("External DuckDB production git HEAD changed during PR promotion")
    if sql_path.read_text(encoding="utf-8") != sql_before:
        raise RuntimeError("External DuckDB production SQL changed during PR promotion")
    if abs(_ext_duckdb_total(db_path) - 300.0) > 0.01:
        raise RuntimeError("External DuckDB production lakehouse changed during PR promotion")
    if "* 2.0" in _ext_git(bare, "show", f"refs/heads/{branch_name}:models/marts/fct_sales.sql"):
        raise RuntimeError("External DuckDB remote branch does not contain the fixed SQL")
    if (runs_dir / run_id / "worktree").exists() or (
        runs_dir / run_id / ".promo_worktree"
    ).exists():
        raise RuntimeError("External DuckDB promotion left worktrees behind")
    gh_state = json.loads(gh_state_path.read_text(encoding="utf-8"))
    if len(gh_state["prs"]) != 1 or gh_state["prs"][0]["headRefName"] != branch_name:
        raise RuntimeError(f"External DuckDB mocked gh did not receive the PR: {gh_state}")
    trace_ids = {
        span.trace_id
        for span in JsonlTraceExporter(runs_dir, run_id).read_spans()
    }
    if len(trace_ids) != 1:
        raise RuntimeError(f"External DuckDB spans lost trace continuity: {trace_ids}")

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
        "trace_id_count": len(trace_ids),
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


def _run_cli(args: list[str]) -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, "-m", "src.cli", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"CLI command failed ({proc.returncode}): {' '.join(args)}\n"
            f"stdout={proc.stdout}\nstderr={proc.stderr}"
        )
    return json.loads(proc.stdout)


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

    status_initial = _run_cli(["status", run_id, "--runs-dir", str(runs_dir)])
    if status_initial["status"] != "AWAITING_APPROVAL":
        raise RuntimeError(f"Unexpected initial CLI status: {status_initial}")

    after_reject = _run_cli(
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
    if after_reject["rejection_count"] != 1 or after_reject["max_turns"] != 28:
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

    after_approve = _run_cli(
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
    if after_approve["status"] != "RESOLVED" or not after_approve["dbt_test_ok"]:
        raise RuntimeError(f"Unexpected CLI approve output: {after_approve}")

    final_status = _run_cli(["status", run_id, "--runs-dir", str(runs_dir)])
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


def _ext_pg_shadow_schemas(dsn: str) -> set[str]:
    with psycopg.connect(dsn) as con, con.cursor() as cur:
        cur.execute("SELECT nspname FROM pg_namespace")
        return {str(row[0]) for row in cur.fetchall() if str(row[0]).startswith("shadow_")}


def _ext_pg_mart_totals(dsn: str) -> dict[str, str]:
    with psycopg.connect(dsn) as con, con.cursor() as cur:
        cur.execute(
            "SELECT order_date::text, net_revenue_usd::text "
            "FROM public.mart_daily_revenue ORDER BY order_date"
        )
        return {str(row[0]): str(row[1]) for row in cur.fetchall()}


def _ext_pg_create_database(base_uri: str, dbname: str) -> str:
    with psycopg.connect(base_uri, autocommit=True) as con, con.cursor() as cur:
        cur.execute(f'CREATE DATABASE "{dbname}"')
    params = psycopg.conninfo.conninfo_to_dict(base_uri)
    params["dbname"] = dbname
    return psycopg.conninfo.make_conninfo(**params)


def _ext_create_pg_repo(root: Path, dsn: str) -> tuple[Path, Path]:
    repo = root / "ext_pg_shop"
    bare = root / "ext_pg_shop.git"
    (repo / "models" / "staging").mkdir(parents=True)
    (repo / "models" / "marts").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    parsed = psycopg.conninfo.conninfo_to_dict(dsn)
    profile = {
        "ext_pg_shop": {
            "target": "dev",
            "outputs": {
                "dev": {
                    "type": "postgres",
                    "host": str(parsed.get("host") or "localhost"),
                    "port": int(parsed["port"]) if str(parsed.get("port") or "").isdigit() else 5432,
                    "user": str(parsed.get("user") or "postgres"),
                    "pass": str(parsed.get("password") or ""),
                    "dbname": str(parsed.get("dbname") or "postgres"),
                    "schema": "public",
                    "threads": 2,
                }
            },
        }
    }
    (repo / "dbt_project.yml").write_text(
        """name: ext_pg_shop
version: "1.0.0"
config-version: 2
profile: ext_pg_shop

model-paths: ["models"]
test-paths: ["tests"]
target-path: "target"

models:
  ext_pg_shop:
    staging:
      +materialized: view
    marts:
      +materialized: table
""",
        encoding="utf-8",
    )
    (repo / "profiles.yml").write_text(yaml.safe_dump(profile, sort_keys=False), encoding="utf-8")
    (repo / "dataops-harness.yaml").write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "name": "ext_pg_shop",
                "shadow": {"backend": "postgres"},
                "promotion": {
                    "strategy": "github_pr",
                    "github_repo": "acme/ext-pg-shop",
                },
                "governance": {
                    "default_resolution_mode": "fix",
                    "pii_columns": ["email"],
                },
            },
            sort_keys=False,
        ),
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
    email,
    amount_usd,
    status
FROM {{ source('warehouse_raw', 'raw_orders') }}
""",
        encoding="utf-8",
    )
    (repo / "models" / "marts" / "mart_daily_revenue.sql").write_text(
        _EXT_PG_MART_BROKEN, encoding="utf-8"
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
""",
        encoding="utf-8",
    )
    (repo / "tests" / "assert_revenue_match.sql").write_text(
        """SELECT m.order_date, m.net_revenue_usd, r.raw_total
FROM {{ ref('mart_daily_revenue') }} m
JOIN (
    SELECT order_date, ROUND(SUM(amount_usd), 2) AS raw_total
    FROM {{ source('warehouse_raw', 'raw_orders') }}
    GROUP BY order_date
) r ON m.order_date = r.order_date
WHERE ABS(m.net_revenue_usd - r.raw_total) > 0.01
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
                    email TEXT NOT NULL,
                    amount_usd NUMERIC(10, 2) NOT NULL,
                    status TEXT NOT NULL
                )
                """
            )
            cur.executemany(
                "INSERT INTO public.raw_orders VALUES (%s, %s, %s, %s, %s)",
                _EXT_PG_RAW_ORDERS,
            )

    run_proc = _ext_dbt(repo, "run")
    if run_proc.returncode != 0:
        raise RuntimeError(f"dbt-postgres run failed: {run_proc.stderr or run_proc.stdout}")
    test_proc = _ext_dbt(repo, "test")
    if test_proc.returncode == 0:
        raise RuntimeError("Broken mart_daily_revenue unexpectedly passed dbt test")

    (repo / ".gitignore").write_text(
        "target/\nlogs/\ndbt_packages/\n.scratch/\n", encoding="utf-8"
    )
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    _ext_git(repo, "config", "user.name", "verify-harness")
    _ext_git(repo, "config", "user.email", "verify@dataops.local")
    _ext_git(repo, "add", ".")
    _ext_git(repo, "commit", "-m", "baseline broken mart_daily_revenue")
    subprocess.run(
        ["git", "init", "--bare", "-b", "main", str(bare)],
        check=True,
        capture_output=True,
        text=True,
    )
    _ext_git(repo, "remote", "add", "origin", str(bare))
    _ext_git(repo, "push", "-u", "origin", "main")
    _ext_git(repo, "remote", "set-head", "origin", "main")
    return repo, bare


def _ext_pg_rca(incident_id: str, summary: str) -> str:
    return json.dumps(
        {
            "incident_id": incident_id,
            "root_cause_summary": summary,
            "affected_assets": ["mart_daily_revenue"],
            "evidence": ["assert_revenue_match failed because net_revenue_usd was 2x raw_total."],
            "engine": "dbt",
            "proposed_fix_summary": "Removed the * 2.0 factor in mart_daily_revenue.sql.",
            "patched_files": ["models/marts/mart_daily_revenue.sql"],
            "confidence": "high",
        },
        ensure_ascii=False,
    )


def drive_external_postgres_e2e(
    isolated_root: Path,
    *,
    skip_postgres: bool = False,
) -> dict[str, Any]:
    """Drive Diagnosis-Only and Fix CLI flows against an ephemeral live pgserver."""
    if skip_postgres:
        return {"skipped": True, "reason": "--skip-postgres requested"}
    if sys.platform == "win32":
        return {
            "skipped": True,
            "reason": "Live PostgreSQL E2E requires POSIX/WSL and is unavailable on win32.",
        }
    if _pgserver is None:
        return {
            "skipped": True,
            "reason": "pgserver is not installed in this environment.",
        }

    pg_tmp = Path(tempfile.mkdtemp(prefix="pgs_verify_", dir="/tmp"))
    server = None
    try:
        server = _pgserver.get_server(str(pg_tmp))
        dsn = _ext_pg_create_database(str(server.get_uri()), "external_verify")
        root = isolated_root / "external_postgres"
        root.mkdir(parents=True, exist_ok=True)
        repo, bare = _ext_create_pg_repo(root, dsn)
        runs_dir = root / "runs"
        env = os.environ.copy()
        env["DATAOPS_POSTGRES_URL"] = dsn

        diag_run_id = "verify-ext-pg-diag"
        diag_replay = _ext_write_replay(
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
                    "content": _ext_pg_rca(
                        "INC-EXT-PG-DIAG",
                        "Cancelled orders inflated mart_daily_revenue totals.",
                    )
                },
            ],
        )
        diag_out = _ext_cli_json(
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
        if _ext_pg_shadow_schemas(dsn):
            raise RuntimeError("PostgreSQL diagnosis run provisioned shadow schemas")
        if _ext_pg_mart_totals(dsn) != {"2026-01-01": "300.00", "2026-01-02": "200.00"}:
            raise RuntimeError("PostgreSQL diagnosis run mutated production mart_daily_revenue")
        diag_spans = JsonlTraceExporter(runs_dir, diag_run_id).read_spans()
        if not any(
            span.name == "dataops.tool.run_sql_readonly"
            and span.attributes.get("hook.block_name") == "SqlGuardHook"
            for span in diag_spans
        ):
            raise RuntimeError("PostgreSQL SqlGuardHook did not block the unsafe SQL probe")

        fix_run_id = "verify_ext_pg_fix"
        sql_path = repo / "models" / "marts" / "mart_daily_revenue.sql"
        head_before = _ext_git(repo, "rev-parse", "HEAD")
        sql_before = sql_path.read_text(encoding="utf-8")
        fix_replay = _ext_write_replay(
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
                                "patch": _ext_unified_diff(
                                    "models/marts/mart_daily_revenue.sql",
                                    _EXT_PG_MART_BROKEN,
                                    _EXT_PG_MART_FIXED,
                                )
                            },
                        },
                    ]
                },
                {
                    "content": _ext_pg_rca(
                        "INC-EXT-PG-FIX",
                        "Removed the accidental 2x revenue multiplier in mart_daily_revenue.",
                    )
                },
                {
                    "content": _ext_pg_rca(
                        "INC-EXT-PG-FIX",
                        "Removed the 2x multiplier and confirmed raw_orders parity after review.",
                    )
                },
            ],
        )
        gh_bin, gh_state_path = _ext_install_fake_gh(root)
        env["PATH"] = f"{gh_bin.parent}{os.pathsep}{env.get('PATH', '')}"

        fix_out = _ext_cli_json(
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
            env=env,
        )
        if fix_out["status"] != "AWAITING_APPROVAL":
            raise RuntimeError(f"External PostgreSQL fix run did not pause: {fix_out}")
        packet = json.loads(
            (runs_dir / fix_run_id / "approval_packet.json").read_text(encoding="utf-8")
        )
        shadow = packet["shadow_verification"]
        if shadow["backend_name"] != "postgres":
            raise RuntimeError("External PostgreSQL fix run did not use PostgresShadowBackend")
        if not str(shadow.get("shadow_schema") or "").startswith("shadow_"):
            raise RuntimeError(f"External PostgreSQL shadow schema missing: {shadow}")
        if _ext_pg_shadow_schemas(dsn):
            raise RuntimeError("PostgreSQL shadow backend leaked schemas after teardown")
        prod_totals = {"2026-01-01": "300.00", "2026-01-02": "200.00"}
        if _ext_pg_mart_totals(dsn) != prod_totals:
            raise RuntimeError("PostgreSQL fix run mutated production mart_daily_revenue")

        status_out = _ext_cli_json(
            ["status", fix_run_id, "--runs-dir", str(runs_dir)], cwd=root, env=env
        )
        if status_out["status"] != "AWAITING_APPROVAL":
            raise RuntimeError(f"External PostgreSQL status mismatch: {status_out}")

        reject_out = _ext_cli_json(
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
            env=env,
        )
        if reject_out["rejection_count"] != 1 or reject_out["max_turns"] != 28:
            raise RuntimeError(f"External PostgreSQL reject did not extend turns: {reject_out}")
        if _ext_pg_shadow_schemas(dsn):
            raise RuntimeError("PostgreSQL closed-loop re-verify leaked shadow schemas")

        approve_out = _ext_cli_json(
            ["resume", fix_run_id, "--runs-dir", str(runs_dir), "--approve"],
            cwd=root,
            env=env,
        )
        branch_name = f"dataops-harness/{fix_out['incident_id']}"
        if approve_out["status"] != "RESOLVED" or approve_out["promotion_mode"] != "github_pr":
            raise RuntimeError(f"External PostgreSQL promotion failed: {approve_out}")
        if approve_out["pr_action"] != "created" or approve_out["pr_number"] != 1:
            raise RuntimeError(f"External PostgreSQL mocked PR was not created: {approve_out}")
        if _ext_pg_shadow_schemas(dsn):
            raise RuntimeError("PostgreSQL promotion leaked shadow schemas")
        if _ext_pg_mart_totals(dsn) != prod_totals:
            raise RuntimeError("PostgreSQL promotion mutated production mart_daily_revenue")
        if _ext_git(repo, "rev-parse", "HEAD") != head_before:
            raise RuntimeError("PostgreSQL production git HEAD changed during PR promotion")
        if sql_path.read_text(encoding="utf-8") != sql_before:
            raise RuntimeError("PostgreSQL production SQL changed during PR promotion")
        pushed_sql = _ext_git(
            bare,
            "show",
            f"refs/heads/{branch_name}:models/marts/mart_daily_revenue.sql",
        )
        if "* 2.0" in pushed_sql or "ROUND(SUM(amount_usd), 2)" not in pushed_sql:
            raise RuntimeError("PostgreSQL remote branch does not contain the fixed SQL")
        if (runs_dir / fix_run_id / "worktree").exists() or (
            runs_dir / fix_run_id / ".promo_worktree"
        ).exists():
            raise RuntimeError("PostgreSQL promotion left worktrees behind")
        gh_state = json.loads(gh_state_path.read_text(encoding="utf-8"))
        if len(gh_state["prs"]) != 1 or gh_state["prs"][0]["headRefName"] != branch_name:
            raise RuntimeError(f"PostgreSQL mocked gh did not receive the PR: {gh_state}")
        trace_ids = {
            span.trace_id
            for span in JsonlTraceExporter(runs_dir, fix_run_id).read_spans()
        }
        if len(trace_ids) != 1:
            raise RuntimeError(f"PostgreSQL spans lost trace continuity: {trace_ids}")

        return {
            "passed": True,
            "repo": str(repo),
            "diagnosis": {
                "run_id": diag_run_id,
                "status": diag_out["status"],
                "resolution_mode": diag_out["resolution_mode"],
                "has_approval_packet": diag_out["has_approval_packet"],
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
            "trace_id_count": len(trace_ids),
        }
    finally:
        if server is not None:
            try:
                server.cleanup()
            finally:
                shutil.rmtree(pg_tmp, ignore_errors=True)
        else:
            shutil.rmtree(pg_tmp, ignore_errors=True)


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
    return json.loads(formal_out.read_text(encoding="utf-8"))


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
