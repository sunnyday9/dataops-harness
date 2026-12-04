from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import duckdb
import pytest
import yaml

from src.adapters.base import AffectedSubgraph, DataDiffSummary
from src.adapters.model_adapter import TurnResponse
from src.adapters.shadow_backend import (
    ProductionSnapshot,
    ShadowContext,
    ShadowExecutionResult,
)
from src.cli import main as cli_main
from src.core.context import (
    CheckpointStore,
    IncidentInput,
    Message,
    RunState,
    ToolCall,
    UserContext,
)
from src.core.policy import load_policies
from src.core.promotion import PromotionService
from src.core.runner import (
    assemble_run_runtime,
    classify_alert_input,
    load_persisted_runtime_config,
    reconstruct_loop_for_resume,
    resolve_resume_promotion_context,
)
from src.core.telemetry import JsonlTraceExporter
from src.core.worktree import RunWorktreeManager
from src.hooks.compactor import ContextCompactorHook
from src.tools.registry import ToolRegistry

REPO_ROOT = Path(__file__).resolve().parent.parent


def _init_git(repo: Path) -> None:
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@e.com"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "baseline"], cwd=repo, check=True, capture_output=True)


def _dbt_bin() -> str:
    cand = Path(sys.executable).parent / "dbt"
    return str(cand) if cand.is_file() else (shutil.which("dbt") or "dbt")


def _make_mini_dbt_repo(base_dir: Path) -> Path:
    repo = base_dir / "mini_dbt"
    (repo / "seeds").mkdir(parents=True)
    (repo / "models" / "marts").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "dbt_project.yml").write_text(
        'name: mini_shop\nversion: "1.0.0"\nconfig-version: 2\nprofile: mini_shop\n'
        'model-paths: ["models"]\nseed-paths: ["seeds"]\ntest-paths: ["tests"]\n'
        'target-path: "target"\n'
        'models:\n  mini_shop:\n    marts:\n      +materialized: table\n',
        encoding="utf-8",
    )
    (repo / "profiles.yml").write_text(
        'mini_shop:\n  target: dev\n  outputs:\n    dev:\n'
        '      type: duckdb\n      path: "warehouse.duckdb"\n',
        encoding="utf-8",
    )
    (repo / "dataops-harness.yaml").write_text(
        "version: 1\nshadow:\n  backend: duckdb\n  duckdb_path: warehouse.duckdb\n"
        "governance:\n  default_resolution_mode: fix\n",
        encoding="utf-8",
    )
    (repo / "seeds" / "raw_sales.csv").write_text(
        "sale_id,sale_date,amount_usd\ns-1,2026-11-01,100.0\n",
        encoding="utf-8",
    )
    (repo / "models" / "marts" / "fct_sales.sql").write_text(
        "SELECT sale_date, ROUND(SUM(amount_usd) * 2.0, 2) AS total_usd\n"
        "FROM {{ ref('raw_sales') }}\nGROUP BY sale_date\n",
        encoding="utf-8",
    )
    (repo / "models" / "schema.yml").write_text(
        "version: 2\nmodels:\n  - name: fct_sales\n    config:\n      meta:\n"
        "        partition_columns: ['sale_date']\n",
        encoding="utf-8",
    )
    (repo / "tests" / "assert_sales.sql").write_text(
        "SELECT * FROM {{ ref('fct_sales') }} WHERE total_usd > 120.0\n",
        encoding="utf-8",
    )
    dbt = _dbt_bin()
    for args in (["seed"], ["run"], ["test"]):
        subprocess.run(
            [dbt, "--no-version-check", *args, "--profiles-dir", str(repo)],
            cwd=repo,
            capture_output=True,
            text=True,
            check=False,
        )
    (repo / ".gitignore").write_text("target/\nlogs/\n*.duckdb*\n.scratch/\n", encoding="utf-8")
    _init_git(repo)
    return repo


def _sales_fix_patch() -> str:
    return (
        "--- a/models/marts/fct_sales.sql\n"
        "+++ b/models/marts/fct_sales.sql\n"
        "@@ -1,2 +1,2 @@\n"
        "-SELECT sale_date, ROUND(SUM(amount_usd) * 2.0, 2) AS total_usd\n"
        "+SELECT sale_date, ROUND(SUM(amount_usd), 2) AS total_usd\n"
        " FROM {{ ref('raw_sales') }}\n"
    )


def _sales_rca_json(incident_id: str, summary: str = "Removed 2x multiplier.") -> str:
    return json.dumps(
        {
            "incident_id": incident_id,
            "root_cause_summary": summary,
            "affected_assets": ["fct_sales"],
            "evidence": ["assert_sales failed"],
            "engine": "dbt",
            "proposed_fix_summary": "Removed * 2.0.",
            "patched_files": ["models/marts/fct_sales.sql"],
            "confidence": "high",
        }
    )


def _write_script(path: Path, turns: list[TurnResponse | dict[str, Any]]) -> Path:
    payload = [t.model_dump(mode="json") if isinstance(t, TurnResponse) else t for t in turns]
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_f1_non_editable_wheel_bundles_and_runs_default_configs_and_skills(tmp_path: Path) -> None:
    uv_bin = shutil.which("uv")
    assert uv_bin is not None, "uv executable is required in PATH for wheel packaging test."
    dist_dir = tmp_path / "dist"
    build_proc = subprocess.run(
        [uv_bin, "build", "--wheel", "--out-dir", str(dist_dir)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert build_proc.returncode == 0, build_proc.stderr or build_proc.stdout
    wheels = sorted(dist_dir.glob("*.whl"))
    assert len(wheels) == 1
    with zipfile.ZipFile(wheels[0]) as zf:
        names = zf.namelist()
    assert any(n.endswith("configs/policies.yaml") for n in names), names
    assert any(n.endswith("configs/models.yaml") for n in names), names
    assert any(n.endswith("skills/GLOBAL_PLAYBOOK.md") for n in names), names

    venv_dir = tmp_path / "inst_venv"
    env = dict(os.environ)
    env["UV_PROJECT_ENVIRONMENT"] = str(venv_dir)
    env.pop("PYTHONPATH", None)
    sync_proc = subprocess.run(
        [uv_bin, "sync", "--locked", "--no-editable", "--no-dev", "--offline", "--python", "3.12"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert sync_proc.returncode == 0, sync_proc.stderr or sync_proc.stdout

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "README.md").write_text("external repo\n", encoding="utf-8")
    _init_git(ws)
    script = _write_script(
        tmp_path / "diag.json",
        [
            TurnResponse(
                content=json.dumps(
                    {
                        "incident_id": "INC-WHL",
                        "root_cause_summary": "Checked README.",
                        "affected_assets": ["unknown_asset"],
                        "evidence": ["alert"],
                        "engine": "other",
                        "proposed_fix_summary": "None.",
                        "patched_files": [],
                        "confidence": "low",
                    }
                )
            )
        ],
    )
    run_proc = subprocess.run(
        [
            str(venv_dir / "bin" / "dataops-harness"),
            "run",
            "--workspace",
            str(ws),
            "--runs-dir",
            str(tmp_path / "runs"),
            "--run-id",
            "run-wheel",
            "--provider",
            "fake_replay",
            "--replay-script",
            str(script),
            "--alert",
            "External wheel smoke alert",
        ],
        cwd=tmp_path,
        env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_proc.returncode == 0, run_proc.stderr or run_proc.stdout
    out = json.loads(run_proc.stdout)
    assert out["status"] == "DIAGNOSED"


def test_f2_external_dbt_manifest_openlineage_and_ol_alert_wire_policies_and_resume(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "repo"
    (repo / "models").mkdir(parents=True)
    (repo / "lakehouse" / "prod" / "mart").mkdir(parents=True)
    con = duckdb.connect(str(repo / "lakehouse" / "prod" / "mart" / "warehouse.duckdb"))
    con.execute("CREATE TABLE raw_customers (cust_id INT, secret_tax_id VARCHAR, signup_date DATE)")
    con.execute("INSERT INTO raw_customers VALUES (1, 'TAX-999-SECRET', DATE '2026-12-01')")
    con.execute("CREATE TABLE dim_user_ltv (user_id INT)")
    con.execute("INSERT INTO dim_user_ltv VALUES (1)")
    con.close()
    (repo / "models" / "raw_customers.sql").write_text("SELECT 1\n", encoding="utf-8")
    (repo / "dataops-harness.yaml").write_text(
        "version: 1\nname: gov_ext\nshadow:\n  backend: duckdb\n"
        "  duckdb_path: lakehouse/prod/mart/warehouse.duckdb\n"
        "governance:\n  default_resolution_mode: fix\n",
        encoding="utf-8",
    )
    _init_git(repo)

    ext_manifest = tmp_path / "ext_manifest.json"
    ext_manifest.write_text(
        json.dumps(
            {
                "metadata": {"adapter_type": "duckdb"},
                "nodes": {
                    "model.ext.raw_customers": {
                        "resource_type": "model",
                        "name": "raw_customers",
                        "original_file_path": "models/raw_customers.sql",
                        "config": {"meta": {"layer": "mart", "partition_columns": ["signup_date"]}},
                        "columns": {
                            "secret_tax_id": {"name": "secret_tax_id", "tags": ["pii"]},
                            "signup_date": {"name": "signup_date"},
                        },
                    }
                },
                "sources": {},
            }
        ),
        encoding="utf-8",
    )
    ext_rr = tmp_path / "ext_rr.json"
    ext_rr.write_text(
        json.dumps(
            {
                "metadata": {"invocation_id": "i1", "generated_at": "2026-12-03T10:00:00Z"},
                "results": [{"unique_id": "model.ext.raw_customers", "status": "error", "message": "boom"}],
            }
        ),
        encoding="utf-8",
    )
    ol_alert_file = tmp_path / "ext_ol.jsonl"
    ol_alert_file.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "eventType": "FAIL",
                        "eventTime": "2026-12-03T10:00:00Z",
                        "run": {"runId": "r1"},
                        "job": {"namespace": "duckdb", "name": "j1"},
                        "inputs": [],
                        "outputs": [{"namespace": "duckdb", "name": "main.raw_customers"}],
                    }
                ),
                json.dumps(
                    {
                        "eventType": "FAIL",
                        "eventTime": "2026-12-03T10:01:00Z",
                        "run": {"runId": "r2"},
                        "job": {"namespace": "duckdb", "name": "j2"},
                        "inputs": [{"namespace": "duckdb", "name": "main.raw_customers"}],
                        "outputs": [{"namespace": "duckdb", "name": "main.fct_orders"}],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    da_script = _write_script(
        tmp_path / "da_script.json",
        [
            TurnResponse(
                tool_calls=[
                    ToolCall(id="q1", name="query_lineage", arguments={"table_name": "fct_orders"}),
                    ToolCall(
                        id="s-ok",
                        name="run_sql_readonly",
                        arguments={
                            "sql": "SELECT cust_id, secret_tax_id, signup_date FROM raw_customers WHERE signup_date >= DATE '2026-01-01' LIMIT 5"
                        },
                    ),
                    ToolCall(
                        id="s-nopart",
                        name="run_sql_readonly",
                        arguments={"sql": "SELECT cust_id FROM raw_customers LIMIT 5"},
                    ),
                    ToolCall(
                        id="s-demo-blocked",
                        name="run_sql_readonly",
                        arguments={"sql": "SELECT user_id FROM dim_user_ltv LIMIT 5"},
                    ),
                ]
            ),
            TurnResponse(
                content=json.dumps(
                    {
                        "incident_id": "INC-F2",
                        "root_cause_summary": "Checked external manifest and OpenLineage.",
                        "affected_assets": ["raw_customers", "fct_orders"],
                        "evidence": ["lineage + redacted sql"],
                        "engine": "dbt",
                        "proposed_fix_summary": "None.",
                        "patched_files": [],
                        "confidence": "medium",
                    }
                )
            ),
        ],
    )

    runs_dir = tmp_path / "runs"
    ol_nested_dir = tmp_path / "ol_nested" / "2026-12-03"
    ol_nested_dir.mkdir(parents=True)
    ol_dir_file = ol_nested_dir / "nested_ol.jsonl"
    ol_dir_file.write_text(
        json.dumps(
            {
                "eventType": "FAIL",
                "eventTime": "2026-12-03T10:02:00Z",
                "run": {"runId": "r3"},
                "job": {"namespace": "duckdb", "name": "j3"},
                "inputs": [{"namespace": "duckdb", "name": "main.fct_orders"}],
                "outputs": [{"namespace": "duckdb", "name": "main.fct_executive_kpis"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    rc_bad_inline = cli_main(
        [
            "run",
            "--workspace",
            str(repo),
            "--runs-dir",
            str(runs_dir),
            "--run-id",
            "run-f2-inline-fail",
            "--provider",
            "unknown_bad_provider",
            "--alert",
            json.dumps(
                {
                    "eventType": "FAIL",
                    "eventTime": "2026-12-03T10:00:00Z",
                    "run": {"runId": "r-fail"},
                    "job": {"namespace": "duckdb", "name": "j-fail"},
                    "outputs": [{"namespace": "duckdb", "name": "main.raw_customers"}],
                }
            ),
        ]
    )
    assert rc_bad_inline == 1
    capsys.readouterr()
    assert not (runs_dir / "run-f2-inline-fail").exists()

    rc = cli_main(
        [
            "run",
            "--workspace",
            str(repo),
            "--runs-dir",
            str(runs_dir),
            "--run-id",
            "run-f2",
            "--role",
            "da",
            "--provider",
            "fake_replay",
            "--replay-script",
            str(da_script),
            "--dbt-manifest",
            str(ext_manifest),
            "--dbt-run-results",
            str(ext_rr),
            "--openlineage",
            str(tmp_path / "ol_nested"),
            "--alert",
            str(ol_alert_file),
        ]
    )
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert "raw_customers" in summary["shared_ancestors"]

    state = CheckpointStore(runs_dir, "run-f2").load_latest()
    tool_by_id = {m.tool_call_id: m.content for m in state.messages if m.role == "tool"}
    assert "raw_customers" in tool_by_id["q1"]
    assert "fct_executive_kpis" in tool_by_id["q1"]
    assert "BLOCKED by hook" not in tool_by_id["s-ok"]
    assert "TAX-999-SECRET" not in tool_by_id["s-ok"]
    assert "<ID_" in tool_by_id["s-ok"]
    assert "BLOCKED by hook" in tool_by_id["s-nopart"]
    assert "signup_date" in tool_by_id["s-nopart"]
    assert "BLOCKED by hook" in tool_by_id["s-demo-blocked"]
    assert "dim_user_ltv" in tool_by_id["s-demo-blocked"]

    persisted = load_persisted_runtime_config(runs_dir, "run-f2", state=state)
    assert persisted is not None
    assert persisted.dbt_manifest_path == ext_manifest.resolve()
    assert ol_alert_file.resolve() in persisted.openlineage_paths
    assert (tmp_path / "ol_nested").resolve() in persisted.openlineage_paths

    runtime = assemble_run_runtime(persisted, run_id="run-f2")
    assert "secret_tax_id" in [c.lower() for c in runtime.policies.pii_columns]
    assert "dim_user_ltv" not in {t.lower() for t in runtime.policies.roles["da"].allowed_tables}
    assert "raw_customers" in {t.lower() for t in runtime.policies.roles["da"].allowed_tables}

    _, _, resume_project, resume_lineage = resolve_resume_promotion_context(
        None, None, runs_dir, "run-f2"
    )
    assert resume_project is not None and resume_project.dbt_manifest_path == ext_manifest.resolve()
    assert resume_lineage is not None
    assert "fct_executive_kpis" in resume_lineage.all_nodes()


def test_f3_resume_reject_with_new_replay_script_and_exhausted_script(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _make_mini_dbt_repo(tmp_path)
    runs_dir = tmp_path / "runs"
    s1 = _write_script(
        tmp_path / "s1.json",
        [
            TurnResponse(tool_calls=[ToolCall(id="p1", name="apply_patch", arguments={"patch": _sales_fix_patch()})]),
            TurnResponse(content=_sales_rca_json("INC-F3")),
        ],
    )
    assert (
        cli_main(
            [
                "run",
                "--workspace",
                str(repo),
                "--runs-dir",
                str(runs_dir),
                "--run-id",
                "run-f3",
                "--provider",
                "fake_replay",
                "--replay-script",
                str(s1),
                "--dbt-run-results",
                str(repo / "target" / "run_results.json"),
            ]
        )
        == 0
    )
    capsys.readouterr()

    rc_exhausted = cli_main(
        [
            "resume",
            "run-f3",
            "--runs-dir",
            str(runs_dir),
            "--reject",
            "--reason",
            "Exhausted script check",
        ]
    )
    err_out = capsys.readouterr().err
    assert rc_exhausted == 1
    assert "Error:" in err_out
    still_awaiting = CheckpointStore(runs_dir, "run-f3").load_latest()
    assert still_awaiting.status == "AWAITING_APPROVAL"
    assert still_awaiting.rejection_count == 0

    s2 = _write_script(
        tmp_path / "s2.json",
        [
            TurnResponse(content=_sales_rca_json("INC-F3", summary="Revised after new follow-up script.")),
            TurnResponse(content=_sales_rca_json("INC-F3", summary="Second revision advancing replacement script.")),
        ],
    )
    assert (
        cli_main(
            [
                "resume",
                "run-f3",
                "--runs-dir",
                str(runs_dir),
                "--reject",
                "--reason",
                "Revise with fresh follow-up script",
                "--replay-script",
                str(s2),
            ]
        )
        == 0
    )
    resumed = json.loads(capsys.readouterr().out)
    assert resumed["status"] == "AWAITING_APPROVAL"
    assert resumed["rejection_count"] == 1
    assert resumed["turn"] == 3

    assert (
        cli_main(
            [
                "resume",
                "run-f3",
                "--runs-dir",
                str(runs_dir),
                "--reject",
                "--reason",
                "Second rejection using replacement script turn 2",
                "--replay-script",
                str(s2),
            ]
        )
        == 0
    )
    resumed_second = json.loads(capsys.readouterr().out)
    assert resumed_second["status"] == "AWAITING_APPROVAL"
    assert resumed_second["rejection_count"] == 2
    assert resumed_second["turn"] == 4
    second_rca = json.loads((runs_dir / "run-f3" / "rca_report.json").read_text(encoding="utf-8"))
    assert "Second revision" in second_rca["root_cause_summary"]


def test_f4_resume_respects_persisted_policies_config(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _make_mini_dbt_repo(tmp_path)
    runs_dir = tmp_path / "runs"
    pol = yaml.safe_load((REPO_ROOT / "configs" / "policies.yaml").read_text(encoding="utf-8"))
    pol["limits"]["max_rejections"] = 1
    pol["limits"]["rejection_turn_extension"] = 4
    pol_path = tmp_path / "custom_policies.yaml"
    pol_path.write_text(yaml.safe_dump(pol), encoding="utf-8")

    sc = _write_script(
        tmp_path / "sc.json",
        [
            TurnResponse(tool_calls=[ToolCall(id="p1", name="apply_patch", arguments={"patch": _sales_fix_patch()})]),
            TurnResponse(content=_sales_rca_json("INC-F4")),
            TurnResponse(content=_sales_rca_json("INC-F4", summary="Revised root cause summary one.")),
            TurnResponse(content=_sales_rca_json("INC-F4", summary="Revised root cause summary two.")),
        ],
    )
    assert (
        cli_main(
            [
                "run",
                "--workspace",
                str(repo),
                "--runs-dir",
                str(runs_dir),
                "--run-id",
                "run-f4",
                "--provider",
                "fake_replay",
                "--replay-script",
                str(sc),
                "--policies-config",
                str(pol_path),
                "--dbt-run-results",
                str(repo / "target" / "run_results.json"),
            ]
        )
        == 0
    )
    capsys.readouterr()

    assert (
        cli_main(
            [
                "resume",
                "run-f4",
                "--runs-dir",
                str(runs_dir),
                "--reject",
                "--reason",
                "First rejection",
            ]
        )
        == 0
    )
    first_out = json.loads(capsys.readouterr().out)
    assert first_out["max_turns"] == 24
    assert first_out["rejection_count"] == 1

    rc_second = cli_main(
        [
            "resume",
            "run-f4",
            "--runs-dir",
            str(runs_dir),
            "--reject",
            "--reason",
            "Second rejection exceeds max_rejections=1",
        ]
    )
    assert rc_second == 1
    assert "max rejections (1)" in capsys.readouterr().err


def test_f5_classify_alert_handles_long_strings_over_255_bytes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    long_text = "Alert: " + ("x" * 300)
    kind, payload = classify_alert_input(long_text)
    assert kind == "text"
    assert payload == long_text

    long_ol = json.dumps(
        {
            "eventType": "FAIL",
            "eventTime": "2026-12-03T10:00:00Z",
            "run": {"runId": "r-long"},
            "job": {"namespace": "duckdb", "name": "job_" + ("y" * 280)},
            "outputs": [{"namespace": "duckdb", "name": "main.fct_sales"}],
        }
    )
    kind_ol, _payload_ol = classify_alert_input(long_ol)
    assert kind_ol == "openlineage"

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "README.md").write_text("x\n", encoding="utf-8")
    _init_git(repo)
    sc = _write_script(
        tmp_path / "sc.json",
        [
            TurnResponse(
                content=json.dumps(
                    {
                        "incident_id": "INC-F5",
                        "root_cause_summary": "Long alert handled.",
                        "affected_assets": ["unknown_asset"],
                        "evidence": ["alert"],
                        "engine": "other",
                        "proposed_fix_summary": "None.",
                        "patched_files": [],
                        "confidence": "low",
                    }
                )
            )
        ],
    )
    rc = cli_main(
        [
            "run",
            "--workspace",
            str(repo),
            "--runs-dir",
            str(tmp_path / "runs"),
            "--run-id",
            "run-f5",
            "--provider",
            "fake_replay",
            "--replay-script",
            str(sc),
            "--alert",
            long_text,
        ]
    )
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["status"] == "DIAGNOSED"


def test_f6_legacy_manifestless_fix_run_resume_preserves_fix_and_clamps_da(tmp_path: Path) -> None:
    repo = _make_mini_dbt_repo(tmp_path)
    (repo / "dataops-harness.yaml").unlink()
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "drop manifest"], cwd=repo, check=True, capture_output=True)

    runs_dir = tmp_path / "runs"
    wt = RunWorktreeManager.create(repo, runs_dir, "run-f6-de")
    (wt / "models" / "marts" / "fct_sales.sql").write_text(
        "SELECT sale_date, ROUND(SUM(amount_usd), 2) AS total_usd\n"
        "FROM {{ ref('raw_sales') }}\nGROUP BY sale_date\n",
        encoding="utf-8",
    )
    de_state = RunState(
        run_id="run-f6-de",
        status="AWAITING_APPROVAL",
        turn=1,
        max_turns=20,
        incident=IncidentInput(incident_id="INC-F6", title="t", summary="s", affected_assets=["fct_sales"]),
        user_context=UserContext(role="de", resolution_mode="fix"),
        messages=[Message(role="user", content="u"), Message(role="assistant", content="a")],
        patched_files=["models/marts/fct_sales.sql"],
        metadata={
            "worktree_path": str(wt),
            "approval_packet": {
                "run_id": "run-f6-de",
                "incident_id": "INC-F6",
                "rca_report": {
                    "incident_id": "INC-F6",
                    "root_cause_summary": "Old summary.",
                    "affected_assets": ["fct_sales"],
                    "evidence": ["ev"],
                    "engine": "dbt",
                    "proposed_fix_summary": "Removed 2x multiplier.",
                    "patched_files": ["models/marts/fct_sales.sql"],
                    "confidence": "high",
                },
                "unified_diff": RunWorktreeManager.unified_diff(wt),
                "shadow_verification": {
                    "passed": True,
                    "run_id": "run-f6-de",
                    "worktree_path": str(wt),
                    "changed_files": ["models/marts/fct_sales.sql"],
                },
            },
        },
    )
    CheckpointStore(runs_dir, "run-f6-de").append("run_completed", de_state)

    sc = _write_script(
        tmp_path / "sc.json",
        [
            TurnResponse(
                content=_sales_rca_json(
                    "INC-F6",
                    summary="Revised summary after rejection confirming raw_sales parity.",
                )
            ),
        ],
    )
    assert (
        cli_main(
            [
                "resume",
                "run-f6-de",
                "--workspace",
                str(repo),
                "--runs-dir",
                str(runs_dir),
                "--reject",
                "--reason",
                "Clarify root cause",
                "--provider",
                "fake_replay",
                "--replay-script",
                str(sc),
            ]
        )
        == 0
    )
    after_de = CheckpointStore(runs_dir, "run-f6-de").load_latest()
    assert after_de.user_context.resolution_mode == "fix"
    assert after_de.status == "AWAITING_APPROVAL"
    assert "Revised" in after_de.metadata["approval_packet"]["rca_report"]["root_cause_summary"]

    da_state = de_state.model_copy(
        deep=True,
        update={
            "run_id": "run-f6-da",
            "user_context": UserContext(role="da", resolution_mode="diagnosis_only"),
        },
    )
    CheckpointStore(runs_dir, "run-f6-da").append("run_completed", da_state)
    da_loop = reconstruct_loop_for_resume(
        "run-f6-da",
        workspace=repo,
        runs_dir=runs_dir,
        provider="fake_replay",
        replay_script_path=sc,
    )
    assert da_loop is not None
    assert da_loop.policies.roles["da"].resolution_mode == "diagnosis_only"


def test_f7_max_turns_over_20_honored_and_no_double_extension_on_resume(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _make_mini_dbt_repo(tmp_path)
    (repo / "models" / "lines.sql").write_text(
        "\n".join(f"-- line {i}" for i in range(40)) + "\n",
        encoding="utf-8",
    )
    _init_git_extra = subprocess.run(
        ["git", "add", "models/lines.sql"], cwd=repo, check=True, capture_output=True
    )
    subprocess.run(
        ["git", "commit", "-m", "add lines"], cwd=repo, check=True, capture_output=True
    )
    del _init_git_extra

    turns = [
        TurnResponse(
            tool_calls=[
                ToolCall(
                    id=f"r{i}",
                    name="read_file",
                    arguments={"path": "models/lines.sql", "start_line": 1, "end_line": i + 1},
                )
            ]
        )
        for i in range(20)
    ]
    turns.append(TurnResponse(content=_sales_rca_json("INC-F7-DIAG")))
    diag_sc = _write_script(tmp_path / "diag21.json", turns)
    runs_dir = tmp_path / "runs"

    assert (
        cli_main(
            [
                "run",
                "--workspace",
                str(repo),
                "--runs-dir",
                str(runs_dir),
                "--run-id",
                "run-f7-diag",
                "--mode",
                "diagnosis_only",
                "--max-turns",
                "22",
                "--provider",
                "fake_replay",
                "--replay-script",
                str(diag_sc),
                "--alert",
                "Investigate fct_sales",
            ]
        )
        == 0
    )
    diag_out = json.loads(capsys.readouterr().out)
    assert diag_out["status"] == "DIAGNOSED"
    assert diag_out["turn"] == 21
    assert diag_out["max_turns"] == 22

    assert (
        cli_main(
            [
                "run",
                "--workspace",
                str(repo),
                "--runs-dir",
                str(runs_dir),
                "--run-id",
                "run-f7-bad",
                "--max-turns",
                "0",
                "--provider",
                "fake_replay",
                "--replay-script",
                str(diag_sc),
                "--alert",
                "Bad budget",
            ]
        )
        == 1
    )
    capsys.readouterr()

    fix_turns: list[TurnResponse] = [
        TurnResponse(tool_calls=[ToolCall(id="p1", name="apply_patch", arguments={"patch": _sales_fix_patch()})]),
        TurnResponse(content=_sales_rca_json("INC-F7-FIX")),
    ]
    fix_turns.extend(
        TurnResponse(
            tool_calls=[
                ToolCall(
                    id=f"rf{i}",
                    name="read_file",
                    arguments={"path": "models/lines.sql", "start_line": 1, "end_line": i + 1},
                )
            ]
        )
        for i in range(20)
    )
    fix_turns.append(TurnResponse(content=_sales_rca_json("INC-F7-FIX", summary="Revised on turn 23")))
    fix_turns.append(TurnResponse(content=_sales_rca_json("INC-F7-FIX", summary="Extra follow-up turn.")))
    fix_sc = _write_script(tmp_path / "fix23.json", fix_turns)

    assert (
        cli_main(
            [
                "run",
                "--workspace",
                str(repo),
                "--runs-dir",
                str(runs_dir),
                "--run-id",
                "run-f7-fix",
                "--max-turns",
                "22",
                "--provider",
                "fake_replay",
                "--replay-script",
                str(fix_sc),
                "--dbt-run-results",
                str(repo / "target" / "run_results.json"),
            ]
        )
        == 0
    )
    capsys.readouterr()

    assert (
        cli_main(
            [
                "resume",
                "run-f7-fix",
                "--runs-dir",
                str(runs_dir),
                "--reject",
                "--reason",
                "Check all 20 line ranges",
            ]
        )
        == 0
    )
    res_out = json.loads(capsys.readouterr().out)
    assert res_out["status"] == "AWAITING_APPROVAL"
    assert res_out["max_turns"] == 30
    assert res_out["turn"] == 23

    resumed_loop = reconstruct_loop_for_resume("run-f7-fix", runs_dir=runs_dir)
    assert resumed_loop is not None
    assert resumed_loop.policies.limits.max_turns == 22
    compactor = next(
        h for h in resumed_loop.hooks.post_tool_hooks if isinstance(h, ContextCompactorHook)
    )
    resumed_state = CheckpointStore(runs_dir, "run-f7-fix").load_latest()
    assert compactor._effective_max_turns(resumed_state) == 30


def test_f8_empty_json_array_alert_produces_zero_alerts_and_fails_cleanly(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    kind, payload = classify_alert_input("[]")
    assert kind == "openlineage"
    assert payload == []

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "README.md").write_text("x\n", encoding="utf-8")
    _init_git(repo)
    empty_file = tmp_path / "empty.json"
    empty_file.write_text("[]", encoding="utf-8")
    sc = _write_script(tmp_path / "sc.json", [TurnResponse(content="Done")])

    rc = cli_main(
        [
            "run",
            "--workspace",
            str(repo),
            "--runs-dir",
            str(tmp_path / "runs"),
            "--run-id",
            "run-f8",
            "--provider",
            "fake_replay",
            "--replay-script",
            str(sc),
            "--alert",
            str(empty_file),
        ]
    )
    assert rc == 1
    assert "No failure alerts found" in capsys.readouterr().err


class _FlakyOnceShadowBackend:
    backend_name = "flaky"

    def __init__(self) -> None:
        self.calls = 0

    def prepare_shadow(self, run_id: str, worktree_dir: Path, runs_dir: Path) -> ShadowContext:
        return ShadowContext(
            run_id=run_id,
            backend_name=self.backend_name,
            worktree_dir=worktree_dir,
            shadow_root=runs_dir / run_id / "shadow",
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

    def diff_against_prod(self, ctx: ShadowContext) -> list[DataDiffSummary]:
        del ctx
        return []

    def teardown(self, ctx: ShadowContext) -> None:
        del ctx

    def snapshot_production(
        self, run_id: str, runs_dir: Path, *, affected: AffectedSubgraph
    ) -> ProductionSnapshot:
        del affected, runs_dir
        return ProductionSnapshot(run_id=run_id, backend_name=self.backend_name)

    def restore_production(self, snapshot: ProductionSnapshot) -> None:
        del snapshot

    def cleanup_snapshot(self, snapshot: ProductionSnapshot) -> None:
        del snapshot

    def replay_production(
        self,
        *,
        changed_files: list[str],
        affected: AffectedSubgraph,
        full_refresh: bool = True,
        run_id: str,
        runs_dir: Path,
    ) -> ShadowExecutionResult:
        del changed_files, affected, full_refresh, run_id, runs_dir
        self.calls += 1
        if self.calls == 1:
            return ShadowExecutionResult(
                dbt_run_ok=True,
                dbt_test_ok=False,
                failure_reasons=["transient replay failure"],
            )
        return ShadowExecutionResult(dbt_run_ok=True, dbt_test_ok=True)


def test_f9_legacy_promotion_approve_retry_preserves_single_trace_id(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "spark_jobs").mkdir(parents=True)
    (repo / "spark_jobs" / "job.py").write_text("VAL = 1\n", encoding="utf-8")
    _init_git(repo)
    runs_dir = tmp_path / "runs"
    wt = RunWorktreeManager.create(repo, runs_dir, "run-f9")
    (wt / "spark_jobs" / "job.py").write_text("VAL = 2\n", encoding="utf-8")

    legacy_state = RunState(
        run_id="run-f9",
        status="AWAITING_APPROVAL",
        incident=IncidentInput(
            incident_id="INC-F9",
            title="Legacy promote",
            summary="No trace_id in metadata yet",
            affected_assets=["spark_jobs/job.py"],
        ),
        user_context=UserContext(role="de", resolution_mode="fix"),
        patched_files=["spark_jobs/job.py"],
        metadata={
            "worktree_path": str(wt),
            "approval_packet": {
                "run_id": "run-f9",
                "incident_id": "INC-F9",
                "rca_report": {
                    "incident_id": "INC-F9",
                    "root_cause_summary": "Detailed root cause summary.",
                    "affected_assets": ["spark_jobs/job.py"],
                    "evidence": ["ev"],
                    "engine": "spark",
                    "proposed_fix_summary": "Patch.",
                    "patched_files": ["spark_jobs/job.py"],
                    "confidence": "high",
                },
                "unified_diff": RunWorktreeManager.unified_diff(wt),
                "shadow_verification": {
                    "run_id": "run-f9",
                    "worktree_path": str(wt),
                    "changed_files": ["spark_jobs/job.py"],
                    "passed": True,
                    "failure_reasons": [],
                },
            },
        },
    )
    CheckpointStore(runs_dir, "run-f9").append("hitl_requested", legacy_state)

    backend = _FlakyOnceShadowBackend()
    svc = PromotionService(repo, runs_dir, shadow_backend=backend, policies=load_policies())
    with pytest.raises(RuntimeError, match="transient replay failure"):
        svc.approve("run-f9", cleanup_worktree=False)

    res = svc.approve("run-f9")
    assert res.status == "RESOLVED"

    spans = JsonlTraceExporter(runs_dir, "run-f9").read_spans()
    assert len(spans) == 2
    assert spans[0].status.code == "ERROR"
    assert spans[1].status.code == "OK"
    trace_ids = {s.trace_id for s in spans}
    assert len(trace_ids) == 1
    final_state = CheckpointStore(runs_dir, "run-f9").load_latest()
    assert final_state.metadata["trace_id"] == next(iter(trace_ids))


def test_f10_fix_mode_spark_readonly_sql_reads_prod_silver_from_repo_root(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "spark_jobs").mkdir(parents=True)
    (repo / "spark_jobs" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "spark_jobs" / "spark_config.py").write_text(
        "from pathlib import Path\n"
        "class _R(dict):\n"
        "    def __iter__(self):\n"
        "        return iter(self.values())\n"
        "    def asDict(self, recursive=False):\n"
        "        return dict(self)\n"
        "class _DF:\n"
        "    columns = ['ok']\n"
        "    def createOrReplaceTempView(self, v):\n"
        "        pass\n"
        "    def limit(self, n):\n"
        "        return self\n"
        "    def collect(self):\n"
        "        return [_R({'ok': 42})]\n"
        "class _Reader:\n"
        "    def format(self, f):\n"
        "        return self\n"
        "    def load(self, p):\n"
        "        if not Path(p).exists():\n"
        "            raise FileNotFoundError(p)\n"
        "        return _DF()\n"
        "class _Spark:\n"
        "    def __init__(self):\n"
        "        self.read = _Reader()\n"
        "    def sql(self, q):\n"
        "        return _DF()\n"
        "    def stop(self):\n"
        "        pass\n"
        "def build_spark_session(*a, **kw):\n"
        "    return _Spark()\n",
        encoding="utf-8",
    )
    (repo / "spark_jobs" / "job.py").write_text("VAL = 1\n", encoding="utf-8")
    (repo / "lakehouse" / "prod" / "silver" / "silver_orders" / "_delta_log").mkdir(parents=True)
    (repo / "lakehouse" / "prod" / "silver" / "silver_orders" / "_delta_log" / "0000.json").write_text("{}\n", encoding="utf-8")
    (repo / "lakehouse" / "prod" / "silver" / "silver_orders" / "p0.parquet").write_bytes(b"silver")
    (repo / ".gitignore").write_text("lakehouse/\n", encoding="utf-8")
    _init_git(repo)

    patch = (
        "--- a/spark_jobs/job.py\n"
        "+++ b/spark_jobs/job.py\n"
        "@@ -1 +1 @@\n"
        "-VAL = 1\n"
        "+VAL = 2\n"
    )
    rca = json.dumps(
        {
            "incident_id": "INC-F10",
            "root_cause_summary": "Verified silver_orders via Spark SQL.",
            "affected_assets": ["silver_orders"],
            "evidence": ["ok=42"],
            "engine": "spark",
            "proposed_fix_summary": "Updated job.",
            "patched_files": ["spark_jobs/job.py"],
            "confidence": "medium",
        }
    )
    sc = _write_script(
        tmp_path / "sc.json",
        [
            TurnResponse(
                tool_calls=[
                    ToolCall(
                        id="sp1",
                        name="run_sql_readonly",
                        arguments={"sql": "SELECT 42 AS ok FROM silver_orders", "engine": "spark"},
                    ),
                    ToolCall(id="sp2", name="apply_patch", arguments={"patch": patch}),
                ]
            ),
            TurnResponse(content=rca),
        ],
    )
    runs_dir = tmp_path / "runs"
    rc = cli_main(
        [
            "run",
            "--workspace",
            str(repo),
            "--runs-dir",
            str(runs_dir),
            "--run-id",
            "run-f10",
            "--mode",
            "fix",
            "--allow-manifestless-fix",
            "--provider",
            "fake_replay",
            "--replay-script",
            str(sc),
            "--alert",
            "silver_orders issue",
        ]
    )
    assert rc == 0
    state = CheckpointStore(runs_dir, "run-f10").load_latest()
    tool_outputs = {m.tool_call_id: m.content for m in state.messages if m.role == "tool"}
    assert "No such file" not in tool_outputs["sp1"]
    assert "42" in tool_outputs["sp1"]

    defs = ToolRegistry(repo).definitions()
    assert [d.name for d in defs] == [
        "read_file",
        "grep_search",
        "query_lineage",
        "run_sql_readonly",
        "git_inspect",
        "apply_patch",
    ]
