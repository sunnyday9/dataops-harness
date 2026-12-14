"""Shared external-repository builders and assertion helpers for dual-engine E2E verification."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any

import duckdb
import psycopg
import yaml

from benchmarks.scenarios.base import build_unified_diff
from src.adapters._dbt_utils import resolve_dbt_executable
from src.core.telemetry import JsonlTraceExporter

try:
    import pgserver as _pgserver  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional outside POSIX dev installs
    _pgserver = None

DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent

DUCKDB_RAW_SALES_CSV = (
    "sale_id,sale_date,email,amount_usd\n"
    "s-1,2026-11-01,alice@example.test,100.0\n"
    "s-2,2026-11-01,bob@example.test,50.0\n"
)

DUCKDB_FCT_SALES_BROKEN = (
    "SELECT\n"
    "    sale_date,\n"
    "    COUNT(*) AS sale_count,\n"
    "    ROUND(SUM(amount_usd) * 2.0, 2) AS total_usd\n"
    "FROM {{ ref('raw_sales') }}\n"
    "GROUP BY sale_date\n"
)

DUCKDB_FCT_SALES_FIXED = (
    "SELECT\n"
    "    sale_date,\n"
    "    COUNT(*) AS sale_count,\n"
    "    ROUND(SUM(amount_usd), 2) AS total_usd\n"
    "FROM {{ ref('raw_sales') }}\n"
    "GROUP BY sale_date\n"
)

PG_RAW_ORDERS = (
    (1, "2026-01-01", "alice@example.com", "100.00", "completed"),
    (2, "2026-01-01", "bob@example.com", "50.00", "completed"),
    (3, "2026-01-02", "carol@example.com", "75.00", "completed"),
    (4, "2026-01-02", "dave@example.com", "25.00", "cancelled"),
)

PG_MART_REVENUE_BROKEN = """{{ config(materialized='table') }}
SELECT
    order_date,
    COUNT(*) AS order_count,
    ROUND(SUM(amount_usd) * 2.0, 2) AS net_revenue_usd
FROM {{ ref('stg_orders') }}
GROUP BY order_date
"""

PG_MART_REVENUE_FIXED = """{{ config(materialized='table') }}
SELECT
    order_date,
    COUNT(*) AS order_count,
    ROUND(SUM(amount_usd), 2) AS net_revenue_usd
FROM {{ ref('stg_orders') }}
GROUP BY order_date
"""


def pgserver_available() -> bool:
    """Return True when live PostgreSQL testing via pgserver is available."""
    return sys.platform != "win32" and _pgserver is not None


def unified_diff(rel_path: str, old_text: str, new_text: str) -> str:
    """Build a unified diff using the shared scenario diff helper."""
    return build_unified_diff(rel_path, old_text, new_text)


def git_cmd(cwd: Path, *args: str) -> str:
    """Run a git command inside ``cwd`` and return stripped stdout."""
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def dbt_cmd(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run ``dbt`` inside an external repository using its local ``profiles.yml``."""
    return subprocess.run(
        [resolve_dbt_executable(), "--no-version-check", *args, "--profiles-dir", str(cwd)],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )


def run_cli_json(
    args: list[str],
    *,
    cwd: Path = DEFAULT_REPO_ROOT,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Execute ``python -m src.cli`` and parse its JSON stdout."""
    proc = subprocess.run(
        [sys.executable, "-m", "src.cli", *args],
        cwd=str(cwd),
        env=env,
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


def cli_env(
    *,
    gh_bin_dir: Path | None = None,
    postgres_dsn: str | None = None,
) -> dict[str, str]:
    """Build subprocess environment overriding PATH for fake ``gh`` and Postgres DSN."""
    env = os.environ.copy()
    if gh_bin_dir is not None:
        env["PATH"] = f"{gh_bin_dir}{os.pathsep}{env.get('PATH', '')}"
    if postgres_dsn is not None:
        env["DATAOPS_POSTGRES_URL"] = postgres_dsn
    return env


def write_replay_script(path: Path, turns: list[dict[str, Any]]) -> Path:
    """Serialize FakeReplayModelAdapter turns to ``path``."""
    path.write_text(json.dumps(turns, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def install_fake_gh(root: Path) -> tuple[Path, Path]:
    """Install a stateless local fake ``gh`` executable backed by ``gh_state.json``."""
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
    state_path.write_text(json.dumps({"next_num": 1, "prs": []}), encoding="utf-8")
    return gh_path, state_path


def duckdb_total_usd(db_path: Path) -> float:
    """Read total USD currently stored in ``fct_sales`` inside DuckDB."""
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        row = con.execute("SELECT ROUND(COALESCE(SUM(total_usd), 0), 2) FROM fct_sales").fetchone()
        return float(row[0]) if row else 0.0
    finally:
        con.close()


def init_git_repo(
    repo: Path,
    *,
    commit_message: str,
    with_bare_remote: bool = False,
) -> Path | None:
    """Initialize a git repo on ``main``, commit all files, and optionally wire a bare origin."""
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    git_cmd(repo, "config", "user.name", "DataOps Harness E2E")
    git_cmd(repo, "config", "user.email", "e2e@dataops.local")
    git_cmd(repo, "add", ".")
    git_cmd(repo, "commit", "-m", commit_message)
    if not with_bare_remote:
        return None
    bare = repo.parent / f"{repo.name}.git"
    subprocess.run(
        ["git", "init", "--bare", "-b", "main", str(bare)],
        check=True,
        capture_output=True,
        text=True,
    )
    git_cmd(repo, "remote", "add", "origin", str(bare))
    git_cmd(repo, "push", "-u", "origin", "main")
    git_cmd(repo, "remote", "set-head", "origin", "main")
    return bare


def create_external_duckdb_repo(root: Path, *, name: str = "ext_duck_shop") -> tuple[Path, Path]:
    """Create a standalone dbt-duckdb project with a failing ``dbt test`` and bare remote."""
    repo = root / name
    (repo / "seeds").mkdir(parents=True)
    (repo / "models" / "marts").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)

    (repo / "dbt_project.yml").write_text(
        f"""name: {name}
version: "1.0.0"
config-version: 2
profile: {name}

model-paths: ["models"]
seed-paths: ["seeds"]
test-paths: ["tests"]
target-path: "target"

models:
  {name}:
    marts:
      +materialized: table
""",
        encoding="utf-8",
    )
    (repo / "profiles.yml").write_text(
        f"""{name}:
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
    (repo / "seeds" / "raw_sales.csv").write_text(DUCKDB_RAW_SALES_CSV, encoding="utf-8")
    (repo / "models" / "marts" / "fct_sales.sql").write_text(
        DUCKDB_FCT_SALES_BROKEN, encoding="utf-8"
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
        proc = dbt_cmd(repo, *args)
        if expect_ok and proc.returncode != 0:
            raise RuntimeError(f"dbt {' '.join(args)} failed: {proc.stderr or proc.stdout}")
        if not expect_ok and proc.returncode == 0:
            raise RuntimeError("Broken fct_sales must fail dbt test")

    bare = init_git_repo(repo, commit_message="baseline broken fct_sales", with_bare_remote=True)
    if bare is None:
        raise RuntimeError("Expected bare remote for external dbt-duckdb repo")
    return repo, bare


def duckdb_rca_json(incident_id: str, summary: str) -> str:
    """Build a valid RcaReport JSON payload for the external dbt-duckdb fixture."""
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


def pg_dsn_for_database(base_uri: str, dbname: str) -> str:
    """Create a PostgreSQL database and return its connection string."""
    with psycopg.connect(base_uri, autocommit=True) as con, con.cursor() as cur:
        cur.execute(f'CREATE DATABASE "{dbname}"')
    params = psycopg.conninfo.conninfo_to_dict(base_uri)
    params["dbname"] = dbname
    return psycopg.conninfo.make_conninfo(**params)


def start_pgserver_cluster(*, prefix: str = "pgs_e2e_") -> tuple[Any, Path, str]:
    """Start an ephemeral pgserver cluster under ``/tmp`` and return ``(server, tmp_dir, uri)``."""
    if not pgserver_available():
        raise RuntimeError("Live PostgreSQL requires POSIX/WSL with pgserver installed.")
    assert _pgserver is not None
    # Keep pgdata under a short /tmp path so PostgreSQL Unix socket sun_path stays < 107 bytes.
    tmp_dir = Path(tempfile.mkdtemp(prefix=prefix, dir="/tmp"))
    try:
        server = _pgserver.get_server(str(tmp_dir))
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return server, tmp_dir, str(server.get_uri())


def stop_pgserver_cluster(server: Any, tmp_dir: Path) -> None:
    """Stop an ephemeral pgserver instance and remove its data directory."""
    try:
        if server is not None:
            server.cleanup()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def pg_shadow_schemas(dsn: str) -> set[str]:
    """Return any active ``shadow_*`` schema names in the PostgreSQL database."""
    with psycopg.connect(dsn) as con, con.cursor() as cur:
        cur.execute("SELECT nspname FROM pg_namespace WHERE nspname LIKE 'shadow\\_%' ESCAPE '\\'")
        return {str(row[0]) for row in cur.fetchall()}


def pg_mart_totals(dsn: str) -> dict[str, str]:
    """Return ordered ``{order_date: net_revenue_usd}`` rows from ``public.mart_daily_revenue``."""
    with psycopg.connect(dsn) as con, con.cursor() as cur:
        cur.execute(
            "SELECT order_date::text, net_revenue_usd::text "
            "FROM public.mart_daily_revenue ORDER BY order_date"
        )
        return {str(row[0]): str(row[1]) for row in cur.fetchall()}


def create_external_postgres_repo(
    repo: Path,
    dsn: str,
    *,
    manifest: dict[str, Any],
    name: str = "ext_pg_shop",
    with_remote: bool = False,
    openlineage_event: bool = False,
) -> Path | None:
    """Create a standalone dbt-postgres project seeded in ``public`` with a failing dbt test."""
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
        PG_MART_REVENUE_BROKEN, encoding="utf-8"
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
                PG_RAW_ORDERS,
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
                        "namespace": f"postgres://{name}",
                        "name": "build_mart_daily_revenue",
                    },
                    "inputs": [],
                    "outputs": [{"namespace": f"postgres://{name}", "name": "public.mart_daily_revenue"}],
                }
            )
            + "\n",
            encoding="utf-8",
        )

    run_proc = dbt_cmd(repo, "run")
    if run_proc.returncode != 0:
        raise RuntimeError(f"dbt-postgres run failed: {run_proc.stderr or run_proc.stdout}")
    test_proc = dbt_cmd(repo, "test")
    if test_proc.returncode == 0:
        raise RuntimeError("Broken mart_daily_revenue must fail dbt test")

    (repo / ".gitignore").write_text(
        "target/\nlogs/\ndbt_packages/\n.scratch/\n",
        encoding="utf-8",
    )
    return init_git_repo(
        repo,
        commit_message="baseline broken mart_daily_revenue",
        with_bare_remote=with_remote,
    )


def pg_rca_json(incident_id: str, summary: str) -> str:
    """Build a valid RcaReport JSON payload for the external dbt-postgres fixture."""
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


def assert_pr_promotion_clean(
    approve_out: dict[str, Any],
    *,
    root: Path,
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
    expected_sql_snippet: str = "ROUND(SUM(amount_usd), 2)",
) -> str:
    """Assert GitHub PR promotion stayed off local prod, pushed the fix, and preserved traces."""
    branch_name = f"dataops-harness/{incident_id}"
    expected = {
        "status": "RESOLVED",
        "promotion_mode": "github_pr",
        "pr_action": "created",
        "pr_number": 1,
        "branch_name": branch_name,
        "pr_url": expected_pr_url,
    }
    for key, val in expected.items():
        if approve_out.get(key) != val:
            raise AssertionError(f"Expected approve {key}={val!r}, got {approve_out!r}")

    final_status = run_cli_json(["status", run_id, "--runs-dir", str(runs_dir)], cwd=root, env=env)
    if final_status.get("status") != "RESOLVED":
        raise AssertionError(f"Expected status RESOLVED after approve, got {final_status!r}")

    if git_cmd(repo, "rev-parse", "HEAD") != head_before:
        raise AssertionError("Production git HEAD changed during GitHub PR promotion")
    if sql_path.read_text(encoding="utf-8") != sql_before:
        raise AssertionError("Production SQL file changed during GitHub PR promotion")

    pushed_sql = git_cmd(bare, "show", f"refs/heads/{branch_name}:{rel_sql_path}")
    if "* 2.0" in pushed_sql or expected_sql_snippet not in pushed_sql:
        raise AssertionError(f"Remote branch {branch_name} missing expected fix: {pushed_sql}")

    gh_state = json.loads(gh_state_path.read_text(encoding="utf-8"))
    if len(gh_state["prs"]) != 1 or gh_state["prs"][0]["headRefName"] != branch_name:
        raise AssertionError(f"Mocked gh PR state mismatch: {gh_state!r}")
    if f"<!-- dataops-harness:incident={incident_id} -->" not in gh_state["prs"][0]["body"]:
        raise AssertionError(f"PR body missing incident marker for {incident_id}")

    if (runs_dir / run_id / "worktree").exists() or (runs_dir / run_id / ".promo_worktree").exists():
        raise AssertionError(f"Worktree directories left behind for {run_id}")

    spans = JsonlTraceExporter(runs_dir, run_id).read_spans()
    trace_ids = {span.trace_id for span in spans}
    if len(trace_ids) != 1:
        raise AssertionError(f"Expected 1 trace_id across run/reject/promote, got {trace_ids}")
    span_names = {span.name for span in spans}
    required_spans = {"dataops.run", "dataops.hitl.reject", "dataops.hitl.promote"}
    if not required_spans.issubset(span_names):
        raise AssertionError(f"Missing expected lifecycle spans: {span_names}")
    if len([span for span in spans if span.name == "dataops.run"]) != 2:
        raise AssertionError(f"Expected 2 dataops.run spans across closed-loop resume: {spans}")
    return branch_name
