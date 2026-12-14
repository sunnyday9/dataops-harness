"""External-repository E2E coverage for the dbt-duckdb and dbt-postgres engines.

The dbt-duckdb case drives the real ``dataops-harness`` CLI through Fix Mode, a
closed-loop reviewer rejection, and a mocked GitHub PR promotion against a bare
git remote. The dbt-postgres cases drive the same CLI against a live
``pgserver`` cluster for Diagnosis-Only Mode and the full Fix Mode lifecycle.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import duckdb
import psycopg
import pytest
import yaml

from src.core.context import CheckpointStore
from src.core.telemetry import JsonlTraceExporter

try:
    import pgserver as _pgserver  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional outside POSIX dev installs
    _pgserver = None

REPO_ROOT = Path(__file__).resolve().parent.parent

_SKIP_LIVE_PG = pytest.mark.skipif(
    sys.platform == "win32" or _pgserver is None,
    reason="Live PostgreSQL E2E requires POSIX/WSL with pgserver installed.",
)


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _run_cli(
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


def _cli_json(
    args: list[str],
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    proc = _run_cli(args, cwd=cwd, env=env)
    assert proc.returncode == 0, proc.stderr or proc.stdout
    return json.loads(proc.stdout)


def _cli_env(
    *,
    gh_bin_dir: Path | None = None,
    postgres_dsn: str | None = None,
) -> dict[str, str]:
    env = os.environ.copy()
    if gh_bin_dir is not None:
        env["PATH"] = f"{gh_bin_dir}{os.pathsep}{env.get('PATH', '')}"
    if postgres_dsn is not None:
        env["DATAOPS_POSTGRES_URL"] = postgres_dsn
    return env


def _assert_pr_promotion_clean(
    approve_out: dict[str, Any],
    *,
    tmp_path: Path,
    env: dict[str, str],
    repo: Path,
    bare: Path,
    runs_dir: Path,
    run_id: str,
    incident_id: str,
    head_before: str,
    sql_path: Path,
    sql_before: str,
    rel_sql_path: str,
    gh_state_path: Path,
    expected_pr_url: str,
) -> None:
    """Assert GitHub PR promotion stayed off local prod and left clean worktrees."""
    branch_name = f"dataops-harness/{incident_id}"
    assert approve_out["status"] == "RESOLVED"
    assert approve_out["promotion_mode"] == "github_pr"
    assert approve_out["pr_action"] == "created"
    assert approve_out["pr_number"] == 1
    assert approve_out["branch_name"] == branch_name
    assert approve_out["pr_url"] == expected_pr_url

    final_status = _cli_json(
        ["status", run_id, "--runs-dir", str(runs_dir)],
        cwd=tmp_path,
        env=env,
    )
    assert final_status["status"] == "RESOLVED"

    assert _git(repo, "rev-parse", "HEAD") == head_before
    assert sql_path.read_text(encoding="utf-8") == sql_before

    pushed_sql = _git(bare, "show", f"refs/heads/{branch_name}:{rel_sql_path}")
    assert "* 2.0" not in pushed_sql
    assert "ROUND(SUM(amount_usd), 2)" in pushed_sql

    gh_state = json.loads(gh_state_path.read_text(encoding="utf-8"))
    assert len(gh_state["prs"]) == 1
    assert gh_state["prs"][0]["headRefName"] == branch_name
    assert f"<!-- dataops-harness:incident={incident_id} -->" in gh_state["prs"][0]["body"]

    assert not (runs_dir / run_id / "worktree").exists()
    assert not (runs_dir / run_id / ".promo_worktree").exists()

    spans = JsonlTraceExporter(runs_dir, run_id).read_spans()
    assert len({s.trace_id for s in spans}) == 1
    names = {s.name for s in spans}
    assert {"dataops.run", "dataops.hitl.reject", "dataops.hitl.promote"}.issubset(names)
    assert len([s for s in spans if s.name == "dataops.run"]) == 2


def _dbt(dbt_exe: str, cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [dbt_exe, "--no-version-check", *args, "--profiles-dir", str(cwd)],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )


def _unified_diff(rel_path: str, old_text: str, new_text: str) -> str:
    return "".join(
        difflib.unified_diff(
            old_text.splitlines(keepends=True),
            new_text.splitlines(keepends=True),
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
        )
    )


def _write_replay_script(path: Path, turns: list[dict[str, Any]]) -> Path:
    path.write_text(json.dumps(turns, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _install_fake_gh_binary(tmp_path: Path) -> tuple[Path, Path]:
    bin_dir = tmp_path / "fake_bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    gh_path = bin_dir / "gh"
    state_file = tmp_path / "gh_state.json"
    script = textwrap.dedent(
        f"""\
        #!{sys.executable}
        import json
        import sys
        from pathlib import Path

        state_path = Path({str(state_file)!r})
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
    state_file.write_text(
        json.dumps({"next_num": 1, "prs": [], "invocations": []}),
        encoding="utf-8",
    )
    return gh_path, state_file


def _duckdb_total_usd(db_path: Path) -> float:
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        row = con.execute("SELECT ROUND(COALESCE(SUM(total_usd), 0), 2) FROM fct_sales").fetchone()
        return float(row[0]) if row else 0.0
    finally:
        con.close()


_RAW_SALES_CSV = (
    "sale_id,sale_date,email,amount_usd\n"
    "s-1,2026-11-01,alice@example.test,100.0\n"
    "s-2,2026-11-01,bob@example.test,50.0\n"
)

_FCT_SALES_BROKEN = (
    "SELECT\n"
    "    sale_date,\n"
    "    COUNT(*) AS sale_count,\n"
    "    ROUND(SUM(amount_usd) * 2.0, 2) AS total_usd\n"
    "FROM {{ ref('raw_sales') }}\n"
    "GROUP BY sale_date\n"
)

_FCT_SALES_FIXED = (
    "SELECT\n"
    "    sale_date,\n"
    "    COUNT(*) AS sale_count,\n"
    "    ROUND(SUM(amount_usd), 2) AS total_usd\n"
    "FROM {{ ref('raw_sales') }}\n"
    "GROUP BY sale_date\n"
)


def _create_external_duckdb_repo(tmp_path: Path, *, name: str = "ext_duck_shop") -> tuple[Path, Path]:
    bare = tmp_path / f"{name}.git"
    subprocess.run(
        ["git", "init", "--bare", "-b", "main", str(bare)],
        check=True,
        capture_output=True,
        text=True,
    )
    repo = tmp_path / name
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
                "name": name,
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
    (repo / "seeds" / "raw_sales.csv").write_text(_RAW_SALES_CSV, encoding="utf-8")
    (repo / "models" / "marts" / "fct_sales.sql").write_text(_FCT_SALES_BROKEN, encoding="utf-8")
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

    venv_dbt = Path(sys.executable).parent / "dbt"
    dbt_exe = str(venv_dbt) if venv_dbt.exists() else (shutil.which("dbt") or "dbt")
    for args, expect_ok in ((["seed"], True), (["run"], True), (["test"], False)):
        proc = _dbt(dbt_exe, repo, *args)
        if expect_ok:
            assert proc.returncode == 0, proc.stderr or proc.stdout
        else:
            assert proc.returncode != 0, "Broken fct_sales must fail dbt test"

    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    _git(repo, "config", "user.name", "Tester")
    _git(repo, "config", "user.email", "tester@example.com")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "baseline broken fct_sales")
    _git(repo, "remote", "add", "origin", str(bare))
    _git(repo, "push", "-u", "origin", "main")
    _git(repo, "remote", "set-head", "origin", "main")
    return repo, bare


def _rca_json(incident_id: str, summary: str) -> str:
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


def test_external_dbt_duckdb_fix_closed_loop_reject_and_bare_remote_pr_e2e(
    tmp_path: Path,
) -> None:
    """External dbt-duckdb repo: Fix -> status -> reject -> approve mocked PR on a bare remote."""
    repo, bare = _create_external_duckdb_repo(tmp_path)
    runs_dir = tmp_path / "runs"
    run_id = "run-ext-duck"
    sql_path = repo / "models" / "marts" / "fct_sales.sql"
    db_path = repo / "warehouse.duckdb"
    head_before = _git(repo, "rev-parse", "HEAD")
    sql_before = sql_path.read_text(encoding="utf-8")
    assert abs(_duckdb_total_usd(db_path) - 300.0) <= 0.01

    replay = _write_replay_script(
        tmp_path / "duck_replay.json",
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
                            "patch": _unified_diff(
                                "models/marts/fct_sales.sql",
                                _FCT_SALES_BROKEN,
                                _FCT_SALES_FIXED,
                            )
                        },
                    },
                ]
            },
            {
                "content": _rca_json(
                    "INC-DUCK-EXT", "Removed accidental 2x multiplier in fct_sales.sql."
                )
            },
            {
                "content": _rca_json(
                    "INC-DUCK-EXT",
                    "Removed the 2x multiplier and confirmed raw_sales parity after reviewer feedback.",
                )
            },
        ],
    )

    gh_bin, gh_state_path = _install_fake_gh_binary(tmp_path)
    env = _cli_env(gh_bin_dir=gh_bin.parent)

    run_out = _cli_json(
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

    # Production lakehouse and git checkout stay untouched while awaiting approval.
    assert abs(_duckdb_total_usd(db_path) - 300.0) <= 0.01
    assert _git(repo, "rev-parse", "HEAD") == head_before
    assert sql_path.read_text(encoding="utf-8") == sql_before

    status_out = _cli_json(
        ["status", run_id, "--runs-dir", str(runs_dir)],
        cwd=tmp_path,
        env=env,
    )
    assert status_out["status"] == "AWAITING_APPROVAL"
    assert status_out["has_approval_packet"] is True

    reject_out = _cli_json(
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

    approve_out = _cli_json(
        [
            "resume",
            run_id,
            "--runs-dir",
            str(runs_dir),
            "--approve",
        ],
        cwd=tmp_path,
        env=env,
    )
    _assert_pr_promotion_clean(
        approve_out,
        tmp_path=tmp_path,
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
    assert abs(_duckdb_total_usd(db_path) - 300.0) <= 0.01


_PG_RAW_ORDERS = (
    (1, "2026-01-01", "alice@example.com", "100.00", "completed"),
    (2, "2026-01-01", "bob@example.com", "50.00", "completed"),
    (3, "2026-01-02", "carol@example.com", "75.00", "completed"),
    (4, "2026-01-02", "dave@example.com", "25.00", "cancelled"),
)

_PG_MART_REVENUE_BROKEN = """{{ config(materialized='table') }}
SELECT
    order_date,
    COUNT(*) AS order_count,
    ROUND(SUM(amount_usd) * 2.0, 2) AS net_revenue_usd
FROM {{ ref('stg_orders') }}
GROUP BY order_date
"""

_PG_MART_REVENUE_FIXED = """{{ config(materialized='table') }}
SELECT
    order_date,
    COUNT(*) AS order_count,
    ROUND(SUM(amount_usd), 2) AS net_revenue_usd
FROM {{ ref('stg_orders') }}
GROUP BY order_date
"""


def _pg_dsn_for_database(base_uri: str, dbname: str) -> str:
    with psycopg.connect(base_uri, autocommit=True) as con, con.cursor() as cur:
        cur.execute(f'CREATE DATABASE "{dbname}"')
    params = psycopg.conninfo.conninfo_to_dict(base_uri)
    params["dbname"] = dbname
    return psycopg.conninfo.make_conninfo(**params)


@pytest.fixture(scope="module")
def pg_databases() -> Iterator[dict[str, str]]:
    if sys.platform == "win32" or _pgserver is None:
        pytest.skip("Live PostgreSQL E2E requires POSIX/WSL with pgserver installed.")
    assert _pgserver is not None
    # Keep pgdata under a short /tmp path so PostgreSQL Unix socket sun_path stays < 107 bytes.
    tmp_dir = Path(tempfile.mkdtemp(prefix="pgs_e2e_", dir="/tmp"))
    server = _pgserver.get_server(str(tmp_dir))
    try:
        base_uri = str(server.get_uri())
        yield {
            "diag_dsn": _pg_dsn_for_database(base_uri, "diag_db"),
            "fix_dsn": _pg_dsn_for_database(base_uri, "fix_db"),
            "tmp_dir": str(tmp_dir),
        }
    finally:
        try:
            server.cleanup()
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _list_user_schemas(dsn: str) -> set[str]:
    with psycopg.connect(dsn) as con, con.cursor() as cur:
        cur.execute("SELECT nspname FROM pg_namespace")
        return {str(row[0]) for row in cur.fetchall()}


def _pg_shadow_schemas(dsn: str) -> set[str]:
    return {name for name in _list_user_schemas(dsn) if name.startswith("shadow_")}


def _pg_mart_totals(dsn: str) -> dict[str, str]:
    with psycopg.connect(dsn) as con, con.cursor() as cur:
        cur.execute(
            "SELECT order_date::text, net_revenue_usd::text "
            "FROM public.mart_daily_revenue ORDER BY order_date"
        )
        return {str(row[0]): str(row[1]) for row in cur.fetchall()}


def _create_external_postgres_repo(
    repo: Path,
    dsn: str,
    *,
    manifest: dict[str, Any],
    name: str,
    with_remote: bool = False,
    openlineage_event: bool = False,
) -> Path | None:
    bare: Path | None = None
    (repo / "models" / "staging").mkdir(parents=True)
    (repo / "models" / "marts").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)

    parsed = psycopg.conninfo.conninfo_to_dict(dsn)
    profile = {
        name: {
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
        f"""name: {name}
version: "1.0.0"
config-version: 2
profile: {name}

model-paths: ["models"]
test-paths: ["tests"]
target-path: "target"

models:
  {name}:
    staging:
      +materialized: view
    marts:
      +materialized: table
""",
        encoding="utf-8",
    )
    (repo / "profiles.yml").write_text(yaml.safe_dump(profile, sort_keys=False), encoding="utf-8")
    (repo / "dataops-harness.yaml").write_text(
        yaml.safe_dump({"version": 1, "name": name, **manifest}, sort_keys=False),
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
        _PG_MART_REVENUE_BROKEN, encoding="utf-8"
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
                _PG_RAW_ORDERS,
            )

    if openlineage_event:
        ol_dir = repo / "openlineage"
        ol_dir.mkdir()
        (ol_dir / "fail_events.jsonl").write_text(
            json.dumps(
                {
                    "eventType": "FAIL",
                    "eventTime": "2026-01-02T03:04:05+00:00",
                    "run": {
                        "runId": "ol-ext-pg-1",
                        "facets": {
                            "errorMessage": {
                                "message": "mart_daily_revenue totals doubled",
                                "programmingLanguage": "SQL",
                            }
                        },
                    },
                    "job": {
                        "namespace": "postgres://ext_pg_shop",
                        "name": "build_mart_daily_revenue",
                    },
                    "inputs": [],
                    "outputs": [
                        {"namespace": "postgres://ext_pg_shop", "name": "public.mart_daily_revenue"}
                    ],
                }
            )
            + "\n",
            encoding="utf-8",
        )

    venv_dbt = Path(sys.executable).parent / "dbt"
    dbt_exe = str(venv_dbt) if venv_dbt.exists() else (shutil.which("dbt") or "dbt")
    run_proc = _dbt(dbt_exe, repo, "run")
    assert run_proc.returncode == 0, run_proc.stderr or run_proc.stdout
    test_proc = _dbt(dbt_exe, repo, "test")
    assert test_proc.returncode != 0, "Broken mart_daily_revenue must fail dbt test"

    (repo / ".gitignore").write_text(
        "target/\nlogs/\ndbt_packages/\n.scratch/\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    _git(repo, "config", "user.name", "Tester")
    _git(repo, "config", "user.email", "tester@example.com")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "baseline broken mart_daily_revenue")

    if with_remote:
        bare = repo.parent / f"{repo.name}.git"
        subprocess.run(
            ["git", "init", "--bare", "-b", "main", str(bare)],
            check=True,
            capture_output=True,
            text=True,
        )
        _git(repo, "remote", "add", "origin", str(bare))
        _git(repo, "push", "-u", "origin", "main")
        _git(repo, "remote", "set-head", "origin", "main")
    return bare


def _pg_rca_json(incident_id: str, summary: str) -> str:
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


@_SKIP_LIVE_PG
def test_external_dbt_postgres_cli_run_diagnosis_only_e2e(
    tmp_path: Path,
    pg_databases: dict[str, str],
) -> None:
    """External dbt-postgres repo: live Diagnosis-Only run with SQL guard and PII pseudonyms."""
    dsn = pg_databases["diag_dsn"]
    repo = tmp_path / "ext_pg_diag"
    _create_external_postgres_repo(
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
    env = _cli_env(postgres_dsn=dsn)

    replay = _write_replay_script(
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
                "content": _pg_rca_json(
                    "INC-PG-DIAG",
                    "Cancelled orders inflated mart_daily_revenue totals.",
                )
            },
        ],
    )

    run_out = _cli_json(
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
    assert spans
    blocked = next(
        s
        for s in spans
        if s.name == "dataops.tool.run_sql_readonly"
        and s.attributes.get("hook.blocked") is True
    )
    assert blocked.attributes["hook.block_name"] == "SqlGuardHook"
    assert "DROP" in blocked.attributes["hook.block_reason"]

    state = CheckpointStore(runs_dir, run_id).load_latest()
    tool_contents = [m.content for m in state.messages if m.role == "tool"]
    joined = "\n".join(tool_contents)
    for raw_email in ("alice@example.com", "bob@example.com", "carol@example.com"):
        assert raw_email not in joined
    assert re.search(r"<EMAIL_[0-9a-f]{8}>", joined)

    assert _pg_shadow_schemas(dsn) == set()
    assert _pg_mart_totals(dsn) == {"2026-01-01": "300.00", "2026-01-02": "200.00"}

    # `da` role and the diagnosis-only manifest both clamp an explicit `--mode fix` request.
    clamp_run_id = "run_pg_diag_clamp"
    clamp_script = _write_replay_script(
        tmp_path / "pg_diag_clamp_replay.json",
        [{"content": _pg_rca_json("INC-PG-CLAMP", "Diagnosed doubled revenue from cancelled orders.")}],
    )
    clamp_out = _cli_json(
        [
            "run",
            "--workspace",
            str(repo),
            "--runs-dir",
            str(runs_dir),
            "--run-id",
            clamp_run_id,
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
    assert _pg_shadow_schemas(dsn) == set()


@_SKIP_LIVE_PG
def test_external_dbt_postgres_cli_run_fix_reject_and_mocked_pr_e2e(
    tmp_path: Path,
    pg_databases: dict[str, str],
) -> None:
    """External dbt-postgres repo: live Fix Mode, rejection re-verify, and mocked PR promotion."""
    dsn = pg_databases["fix_dsn"]
    repo = tmp_path / "ext_pg_fix"
    bare = _create_external_postgres_repo(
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
    head_before = _git(repo, "rev-parse", "HEAD")
    sql_before = sql_path.read_text(encoding="utf-8")
    assert _pg_mart_totals(dsn) == {"2026-01-01": "300.00", "2026-01-02": "200.00"}

    replay = _write_replay_script(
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
                            "patch": _unified_diff(
                                "models/marts/mart_daily_revenue.sql",
                                _PG_MART_REVENUE_BROKEN,
                                _PG_MART_REVENUE_FIXED,
                            )
                        },
                    },
                ]
            },
            {
                "content": _pg_rca_json(
                    "INC-PG-FIX",
                    "Removed the accidental 2x revenue multiplier in mart_daily_revenue.",
                )
            },
            {
                "content": _pg_rca_json(
                    "INC-PG-FIX",
                    "Removed the 2x multiplier and confirmed raw_orders parity after reviewer feedback.",
                )
            },
        ],
    )

    gh_bin, gh_state_path = _install_fake_gh_binary(tmp_path)
    env = _cli_env(gh_bin_dir=gh_bin.parent, postgres_dsn=dsn)

    run_out = _cli_json(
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

    # Shadow backend teardown leaves no leaked schemas and production stays untouched.
    assert _pg_shadow_schemas(dsn) == set()
    assert _pg_mart_totals(dsn) == {"2026-01-01": "300.00", "2026-01-02": "200.00"}
    assert _git(repo, "rev-parse", "HEAD") == head_before
    assert sql_path.read_text(encoding="utf-8") == sql_before

    status_out = _cli_json(
        ["status", run_id, "--runs-dir", str(runs_dir)],
        cwd=tmp_path,
        env=env,
    )
    assert status_out["status"] == "AWAITING_APPROVAL"

    reject_out = _cli_json(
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
    assert _pg_shadow_schemas(dsn) == set()

    updated_rca = json.loads((runs_dir / run_id / "rca_report.json").read_text(encoding="utf-8"))
    assert "reviewer feedback" in updated_rca["root_cause_summary"]
    assert _pg_mart_totals(dsn) == {"2026-01-01": "300.00", "2026-01-02": "200.00"}

    approve_out = _cli_json(
        [
            "resume",
            run_id,
            "--runs-dir",
            str(runs_dir),
            "--approve",
        ],
        cwd=tmp_path,
        env=env,
    )
    _assert_pr_promotion_clean(
        approve_out,
        tmp_path=tmp_path,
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
    assert _pg_shadow_schemas(dsn) == set()
    assert _pg_mart_totals(dsn) == {"2026-01-01": "300.00", "2026-01-02": "200.00"}
