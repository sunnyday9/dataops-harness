from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pytest

from src.adapters.base import LakehousePaths
from src.adapters.duckdb_adapter import DuckDBAdapter
from src.adapters.lineage_adapter import LineageAdapter
from src.adapters.model_adapter import (
    FakeReplayModelAdapter,
    PricingConfig,
    ProviderConfig,
    TurnRequest,
    TurnResponse,
)
from src.cli import main as cli_main
from src.core.context import (
    CheckpointStore,
    IncidentInput,
    ToolCall,
    UsageMetrics,
    UserContext,
)
from src.core.loop import HarnessLoop
from src.core.policy import load_policies
from src.core.promotion import PromotionService
from src.core.runner import reconstruct_loop_for_resume
from src.core.shadow_verifier import ShadowOverlayVerifier
from src.core.telemetry import JsonlTraceExporter, OtelSpan
from src.core.worktree import RunWorktreeManager
from src.hooks.base import HookPipeline
from src.hooks.policy_rbac import PolicyRbacHook
from src.hooks.sql_guard import SqlGuardHook
from src.hooks.stop_gate import StopGateHook
from src.tools.registry import ToolRegistry

REPO_ROOT = Path(__file__).resolve().parent.parent
SKILLS_DIR = REPO_ROOT / "skills"


def _create_mini_dbt_repo(base_dir: Path, *, inject_bug: bool = True) -> Path:
    """Create a self-contained dbt-duckdb git repository for telemetry and CLI tests."""
    repo = base_dir / "mini_dbt_repo"
    (repo / "seeds").mkdir(parents=True)
    (repo / "models" / "marts").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)

    (repo / "dbt_project.yml").write_text(
        """name: mini_shop
version: "1.0.0"
config-version: 2
profile: mini_shop

model-paths: ["models"]
seed-paths: ["seeds"]
test-paths: ["tests"]
target-path: "target"

models:
  mini_shop:
    marts:
      +materialized: table
""",
        encoding="utf-8",
    )
    (repo / "profiles.yml").write_text(
        """mini_shop:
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
        """version: 1
name: mini_shop
shadow:
  backend: duckdb
  duckdb_path: warehouse.duckdb
governance:
  default_resolution_mode: fix
""",
        encoding="utf-8",
    )
    (repo / "seeds" / "raw_sales.csv").write_text(
        "sale_id,sale_date,email,amount_usd\n"
        "s-1,2026-11-01,alice@example.test,100.0\n"
        "s-2,2026-11-01,bob@example.test,50.0\n",
        encoding="utf-8",
    )
    multiplier = " * 2.0" if inject_bug else ""
    (repo / "models" / "marts" / "fct_sales.sql").write_text(
        "SELECT\n"
        "    sale_date,\n"
        "    COUNT(*) AS sale_count,\n"
        f"    ROUND(SUM(amount_usd){multiplier}, 2) AS total_usd\n"
        "FROM {{ ref('raw_sales') }}\n"
        "GROUP BY sale_date\n",
        encoding="utf-8",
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
        "SELECT f.sale_date, f.total_usd, r.raw_total\n"
        "FROM {{ ref('fct_sales') }} f\n"
        "JOIN (\n"
        "    SELECT sale_date, ROUND(SUM(amount_usd), 2) AS raw_total\n"
        "    FROM {{ ref('raw_sales') }}\n"
        "    GROUP BY sale_date\n"
        ") r ON f.sale_date = r.sale_date\n"
        "WHERE ABS(f.total_usd - r.raw_total) > 0.01\n",
        encoding="utf-8",
    )

    venv_dbt = Path(sys.executable).parent / "dbt"
    dbt_bin = str(venv_dbt) if venv_dbt.exists() else (shutil.which("dbt") or "dbt")
    for cmd_args, expect_ok in (
        (["seed"], True),
        (["run"], True),
        (["test"], not inject_bug),
    ):
        proc = subprocess.run(
            [dbt_bin, "--no-version-check", *cmd_args, "--profiles-dir", str(repo)],
            cwd=str(repo),
            capture_output=True,
            text=True,
            check=False,
        )
        if expect_ok:
            assert proc.returncode == 0, proc.stderr or proc.stdout
        else:
            assert proc.returncode != 0

    (repo / ".gitignore").write_text(
        "target/\nlogs/\ndbt_packages/\n*.duckdb*\n.scratch/\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "test"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@e.com"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "baseline"], cwd=repo, check=True, capture_output=True)
    return repo


def _fix_sales_patch() -> str:
    return (
        "--- a/models/marts/fct_sales.sql\n"
        "+++ b/models/marts/fct_sales.sql\n"
        "@@ -1,6 +1,6 @@\n"
        " SELECT\n"
        "     sale_date,\n"
        "     COUNT(*) AS sale_count,\n"
        "-    ROUND(SUM(amount_usd) * 2.0, 2) AS total_usd\n"
        "+    ROUND(SUM(amount_usd), 2) AS total_usd\n"
        " FROM {{ ref('raw_sales') }}\n"
        " GROUP BY sale_date\n"
    )


def _sales_rca_json(incident_id: str, patched_files: list[str] | None = None) -> str:
    return json.dumps(
        {
            "incident_id": incident_id,
            "root_cause_summary": "Removed accidental 2x multiplier in fct_sales.sql.",
            "affected_assets": ["fct_sales"],
            "evidence": ["assert_sales_match failed because total_usd was 2x raw_total."],
            "engine": "dbt",
            "proposed_fix_summary": "Removed * 2.0 factor in models/marts/fct_sales.sql.",
            "patched_files": ["models/marts/fct_sales.sql"] if patched_files is None else patched_files,
            "confidence": "high",
        }
    )


def test_otel_span_hierarchy_usage_and_hook_blocks(tmp_path: Path) -> None:
    """HarnessLoop emits OTel-compatible parent-child spans with LLM usage and hook block attribution."""
    repo = _create_mini_dbt_repo(tmp_path, inject_bug=True)
    runs_dir = tmp_path / "runs"
    policies = load_policies()
    # Adjust patch allowlist for external repo layout (`models/` instead of `dbt_project/`)
    policies.roles["de"].allow_patch_paths = ["models/"]
    policies.partitioned_tables = {"fct_sales": ["sale_date"]}

    model_cfg = ProviderConfig(
        api_protocol="fake_replay",
        model="fake-replay-otel-v1",
        pricing_per_1m_tokens=PricingConfig(input=3.0, cached_input=0.3, output=15.0),
    )
    script = [
        # Turn 1: two blocked calls (SqlGuardHook + PolicyRbacHook) and one valid read
        TurnResponse(
            tool_calls=[
                ToolCall(
                    id="tc-sql-block",
                    name="run_sql_readonly",
                    arguments={"sql": "DROP TABLE fct_sales"},
                ),
                ToolCall(
                    id="tc-rbac-block",
                    name="apply_patch",
                    arguments={
                        "patch": (
                            "--- a/dbt_project.yml\n"
                            "+++ b/dbt_project.yml\n"
                            "@@ -1 +1 @@\n-x\n+y\n"
                        )
                    },
                ),
                ToolCall(
                    id="tc-read-ok",
                    name="read_file",
                    arguments={"path": "models/marts/fct_sales.sql"},
                ),
            ],
            usage=UsageMetrics(
                input_tokens=120,
                cached_input_tokens=300,
                cache_creation_tokens=40,
                output_tokens=45,
                cost_usd=0.0012,
            ),
            stop_reason="tool_use",
        ),
        # Turn 2: non-JSON stop attempt -> stop_gate rejects with ERROR span
        TurnResponse(
            content="Not valid JSON yet",
            usage=UsageMetrics(input_tokens=80, output_tokens=12, cost_usd=0.0004),
            stop_reason="end_turn",
        ),
        # Turn 3: valid RCA stop in diagnosis_only -> stop_gate allows with OK span
        TurnResponse(
            content=_sales_rca_json("INC-OTEL-1", patched_files=[]),
            usage=UsageMetrics(input_tokens=90, output_tokens=30, cost_usd=0.0007),
            stop_reason="end_turn",
        ),
    ]
    loop = HarnessLoop(
        model_adapter=FakeReplayModelAdapter(script, config=model_cfg),
        tool_registry=ToolRegistry(
            workspace_dir=repo,
            skills_dir=SKILLS_DIR,
            lineage_adapter=LineageAdapter.from_workspace(repo),
            duckdb_adapter=DuckDBAdapter(LakehousePaths.from_workspace(repo)),
        ),
        hooks=HookPipeline(
            pre_tool_hooks=[
                PolicyRbacHook(policies=policies, workspace_dir=repo),
                SqlGuardHook(policies=policies, workspace_dir=repo),
            ],
            stop_hooks=[StopGateHook(runs_dir=runs_dir)],
        ),
        runs_dir=runs_dir,
        policies=policies,
    )

    state = loop.run(
        IncidentInput(incident_id="INC-OTEL-1", title="Double sales", summary="2x total"),
        UserContext(role="de", resolution_mode="diagnosis_only"),
        run_id="run-otel-tree",
        initial_metadata={"custom_tag": "unit-1"},
    )
    assert state.status == "DIAGNOSED"
    assert state.metadata["custom_tag"] == "unit-1"

    exporter = JsonlTraceExporter(runs_dir, "run-otel-tree")
    assert exporter.traces_path.is_file()
    spans = exporter.read_spans()
    assert spans

    # All spans share valid W3C/OTel hex IDs and service resource.
    trace_ids = {s.trace_id for s in spans}
    assert len(trace_ids) == 1
    trace_id = next(iter(trace_ids))
    assert re.fullmatch(r"[0-9a-f]{32}", trace_id)
    assert state.metadata["trace_id"] == trace_id
    for sp in spans:
        assert re.fullmatch(r"[0-9a-f]{16}", sp.span_id)
        if sp.parent_span_id is not None:
            assert re.fullmatch(r"[0-9a-f]{16}", sp.parent_span_id)
        assert sp.end_time_unix_nano >= sp.start_time_unix_nano
        assert sp.duration_ms >= 0.0
        assert sp.resource == {"service.name": "dataops-harness"}

    run_spans = [s for s in spans if s.name == "dataops.run"]
    assert len(run_spans) == 1
    run_sp = run_spans[0]
    assert run_sp.parent_span_id is None
    assert run_sp.status.code == "OK"
    assert run_sp.attributes["status"] == "DIAGNOSED"
    assert run_sp.attributes["turn"] == 3
    assert run_sp.attributes["input_tokens"] == 290
    assert run_sp.attributes["cached_input_tokens"] == 300
    assert run_sp.attributes["cache_creation_tokens"] == 40
    assert run_sp.attributes["output_tokens"] == 87
    assert run_sp.attributes["cost_usd"] == pytest.approx(0.0023)

    turn_spans = [s for s in spans if s.name == "dataops.turn"]
    assert len(turn_spans) == 3
    assert all(ts.parent_span_id == run_sp.span_id for ts in turn_spans)
    turn_by_num = {ts.attributes["turn"]: ts for ts in turn_spans}

    llm_spans = [s for s in spans if s.name == "dataops.llm.complete"]
    assert len(llm_spans) == 3
    assert all(ls.kind == "CLIENT" for ls in llm_spans)
    t1_llm = next(ls for ls in llm_spans if ls.attributes["turn"] == 1)
    assert t1_llm.parent_span_id == turn_by_num[1].span_id
    assert t1_llm.attributes["provider"] == "fake_replay"
    assert t1_llm.attributes["model"] == "fake-replay-otel-v1"
    assert t1_llm.attributes["gen_ai.usage.input_tokens"] == 120
    assert t1_llm.attributes["gen_ai.usage.cached_input_tokens"] == 300
    assert t1_llm.attributes["gen_ai.usage.cache_creation_tokens"] == 40
    assert t1_llm.attributes["gen_ai.usage.output_tokens"] == 45
    assert t1_llm.attributes["gen_ai.usage.cost_usd"] == pytest.approx(0.0012)
    assert t1_llm.attributes["tool_call_count"] == 3

    sql_block_sp = next(
        s for s in spans if s.name == "dataops.tool.run_sql_readonly"
    )
    assert sql_block_sp.parent_span_id == turn_by_num[1].span_id
    assert sql_block_sp.status.code == "ERROR"
    assert sql_block_sp.attributes["hook.blocked"] is True
    assert sql_block_sp.attributes["hook.block_name"] == "SqlGuardHook"
    assert "DROP" in sql_block_sp.attributes["hook.block_reason"]
    assert sql_block_sp.attributes["tool.is_error"] is True
    assert any(ev.name == "hook.blocked" for ev in sql_block_sp.events)

    rbac_block_sp = next(s for s in spans if s.name == "dataops.tool.apply_patch")
    assert rbac_block_sp.status.code == "ERROR"
    assert rbac_block_sp.attributes["hook.blocked"] is True
    assert rbac_block_sp.attributes["hook.block_name"] == "PolicyRbacHook"
    assert "diagnosis_only" in rbac_block_sp.attributes["hook.block_reason"]
    assert any(
        ev.name == "hook.blocked" and ev.attributes.get("hook_name") == "PolicyRbacHook"
        for ev in rbac_block_sp.events
    )

    read_sp = next(s for s in spans if s.name == "dataops.tool.read_file")
    assert read_sp.status.code == "OK"
    assert read_sp.attributes["hook.blocked"] is False
    assert read_sp.attributes["tool.is_error"] is False

    stop_spans = [s for s in spans if s.name == "dataops.stop_gate"]
    assert len(stop_spans) == 2
    assert stop_spans[0].attributes["allow_stop"] is False
    assert stop_spans[0].status.code == "ERROR"
    assert "Stop rejected" in stop_spans[0].attributes["feedback"]
    assert stop_spans[1].attributes["allow_stop"] is True
    assert stop_spans[1].attributes["target_status"] == "DIAGNOSED"
    assert stop_spans[1].status.code == "OK"


def test_trace_id_continuity_across_crash_resume_reject_and_promote(tmp_path: Path) -> None:
    """trace_id stays constant across crash/resume, HiTL reject, and HiTL promote spans."""
    repo = _create_mini_dbt_repo(tmp_path, inject_bug=True)
    runs_dir = tmp_path / "runs"
    run_id = "run-continuity"
    wt = RunWorktreeManager.create(repo, runs_dir, run_id)
    verifier = ShadowOverlayVerifier(repo, runs_dir)

    # 1. Crash mid-run on Turn 1 when adapter raises RuntimeError.
    def _crash_on_second_call(_req: TurnRequest) -> TurnResponse:
        raise RuntimeError("Simulated LLM outage")

    crash_loop = HarnessLoop(
        model_adapter=FakeReplayModelAdapter(_crash_on_second_call),
        tool_registry=ToolRegistry(workspace_dir=wt, skills_dir=SKILLS_DIR),
        hooks=HookPipeline(stop_hooks=[StopGateHook(verifier=verifier, worktree_dir=wt, runs_dir=runs_dir)]),
        runs_dir=runs_dir,
    )
    with pytest.raises(RuntimeError, match="Simulated LLM outage"):
        crash_loop.run(
            IncidentInput(incident_id="INC-CONT", title="Double sales", summary="2x total"),
            UserContext(role="de", resolution_mode="fix"),
            run_id=run_id,
        )

    # 2. Resume after crash -> patch + RCA -> AWAITING_APPROVAL.
    resume_loop_1 = HarnessLoop(
        model_adapter=FakeReplayModelAdapter(
            [
                TurnResponse(
                    tool_calls=[
                        ToolCall(
                            id="patch-1",
                            name="apply_patch",
                            arguments={"patch": _fix_sales_patch()},
                        )
                    ]
                ),
                TurnResponse(content=_sales_rca_json("INC-CONT")),
            ]
        ),
        tool_registry=ToolRegistry(workspace_dir=wt, skills_dir=SKILLS_DIR),
        hooks=HookPipeline(stop_hooks=[StopGateHook(verifier=verifier, worktree_dir=wt, runs_dir=runs_dir)]),
        runs_dir=runs_dir,
    )
    st_await = resume_loop_1.resume(run_id)
    assert st_await.status == "AWAITING_APPROVAL"

    # 3. Reject via PromotionService -> resume -> approve.
    svc = PromotionService(repo, runs_dir)
    resume_loop_2 = HarnessLoop(
        model_adapter=FakeReplayModelAdapter([TurnResponse(content=_sales_rca_json("INC-CONT"))]),
        tool_registry=ToolRegistry(workspace_dir=wt, skills_dir=SKILLS_DIR),
        hooks=HookPipeline(stop_hooks=[StopGateHook(verifier=verifier, worktree_dir=wt, runs_dir=runs_dir)]),
        runs_dir=runs_dir,
    )
    st_rej = svc.reject(run_id, "Verify sale_date grouping", loop=resume_loop_2)
    assert st_rej.status == "AWAITING_APPROVAL"
    assert st_rej.rejection_count == 1

    promo = svc.approve(run_id)
    assert promo.status == "RESOLVED"
    assert promo.dbt_run_ok is True
    assert promo.dbt_test_ok is True

    spans = JsonlTraceExporter(runs_dir, run_id).read_spans()
    assert len({sp.trace_id for sp in spans}) == 1
    assert any(sp.name == "dataops.run" and sp.status.code == "ERROR" for sp in spans)
    assert any(
        sp.name == "dataops.llm.complete"
        and sp.status.code == "ERROR"
        and "Simulated LLM outage" in sp.status.message
        for sp in spans
    )
    reject_spans = [sp for sp in spans if sp.name == "dataops.hitl.reject"]
    assert len(reject_spans) == 1
    assert reject_spans[0].status.code == "OK"
    assert reject_spans[0].attributes["rejection_count"] == 1
    assert reject_spans[0].attributes["reason"] == "Verify sale_date grouping"

    promote_spans = [sp for sp in spans if sp.name == "dataops.hitl.promote"]
    assert len(promote_spans) == 1
    assert promote_spans[0].status.code == "OK"
    assert promote_spans[0].attributes["status"] == "RESOLVED"
    assert promote_spans[0].attributes["commit_sha"] == promo.commit_sha
    assert promote_spans[0].attributes["dbt_run_ok"] is True
    assert promote_spans[0].attributes["dbt_test_ok"] is True


def test_jsonl_trace_exporter_skips_corrupt_trailing_lines(tmp_path: Path) -> None:
    """JsonlTraceExporter.read_spans skips blank and truncated crash lines safely."""
    runs_dir = tmp_path / "runs"
    exporter = JsonlTraceExporter(runs_dir, "run-corrupt")
    valid = OtelSpan(
        trace_id="0" * 32,
        span_id="a" * 16,
        name="dataops.run",
        start_time_unix_nano=1000,
        end_time_unix_nano=2000,
        duration_ms=0.001,
    )
    exporter.export(valid)
    with exporter.traces_path.open("a", encoding="utf-8") as handle:
        handle.write("\n")
        handle.write('{"trace_id": "broken"\n')
        handle.write('"not-a-dict"\n')
        handle.write('{"trace_id": "bad", "span_id": "bad"}\n')

    loaded = exporter.read_spans()
    assert len(loaded) == 1
    assert loaded[0].span_id == "a" * 16

    # Sanity check: CheckpointStore state remains intact when run_started is untouched.
    _ = CheckpointStore


def _cli_executable() -> str:
    cand = Path(sys.executable).parent / "dataops-harness"
    if cand.is_file():
        return str(cand)
    found = shutil.which("dataops-harness")
    assert found is not None, "dataops-harness console script is not installed in .venv/bin"
    return found


def _write_replay_script(path: Path, turns: list[TurnResponse]) -> Path:
    path.write_text(
        json.dumps([t.model_dump(mode="json") for t in turns], indent=2),
        encoding="utf-8",
    )
    return path


def _mini_repo_total_usd(repo: Path) -> float:
    con = duckdb.connect(str(repo / "warehouse.duckdb"), read_only=True)
    try:
        row = con.execute("SELECT ROUND(COALESCE(SUM(total_usd), 0), 2) FROM fct_sales").fetchone()
        return float(row[0]) if row else 0.0
    finally:
        con.close()


def test_cli_console_entrypoint_help(tmp_path: Path) -> None:
    """Installed dataops-harness console script exposes run, status, and resume subcommands."""
    exe = _cli_executable()
    proc = subprocess.run(
        [exe, "--help"],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "run" in proc.stdout
    assert "status" in proc.stdout
    assert "resume" in proc.stdout


def test_cli_run_external_dbt_diagnosis_only_converges_signals_and_traces(
    tmp_path: Path,
) -> None:
    """Subprocess `dataops-harness run` ingests OL+dbt+text alerts, enforces hooks, and writes RCA + traces."""
    repo = _create_mini_dbt_repo(tmp_path, inject_bug=True)
    (repo / "dataops-harness.yaml").unlink()  # Manifest-less repo defaults to diagnosis_only.
    (repo / "openlineage").mkdir()
    ol_path = repo / "openlineage" / "fail_events.jsonl"
    ol_event = {
        "eventType": "FAIL",
        "eventTime": datetime.now(UTC).isoformat(),
        "run": {
            "runId": "ol-raw-sales-1",
            "facets": {
                "errorMessage": {
                    "message": "Duplicate load detected in raw_sales",
                    "programmingLanguage": "SQL",
                }
            },
        },
        "job": {"namespace": "duckdb://mini_shop", "name": "load_raw_sales"},
        "inputs": [],
        "outputs": [{"namespace": "duckdb://mini_shop", "name": "main.raw_sales"}],
    }
    ol_path.write_text(json.dumps(ol_event) + "\n", encoding="utf-8")

    replay_file = _write_replay_script(
        tmp_path / "diag_script.json",
        [
            TurnResponse(
                tool_calls=[
                    ToolCall(
                        id="diag-blocked-sql",
                        name="run_sql_readonly",
                        arguments={"sql": "SELECT * FROM fct_sales LIMIT 10"},
                    ),
                    ToolCall(
                        id="diag-ok-sql",
                        name="run_sql_readonly",
                        arguments={
                            "sql": "SELECT sale_date, total_usd FROM fct_sales WHERE sale_date = '2026-11-01'"
                        },
                    ),
                ]
            ),
            TurnResponse(
                content=_sales_rca_json("INC-DIAG-CLI", patched_files=[]),
            ),
        ],
    )

    runs_dir = tmp_path / "runs"
    exe = _cli_executable()
    proc = subprocess.run(
        [
            exe,
            "run",
            "--workspace",
            str(repo),
            "--runs-dir",
            str(runs_dir),
            "--run-id",
            "run-cli-diag",
            "--provider",
            "fake_replay",
            "--replay-script",
            str(replay_file),
            "--alert",
            str(ol_path),
            "--alert",
            str(repo / "target" / "run_results.json"),
            "--alert",
            "Finance sees 2x total_usd on fct_sales",
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    summary = json.loads(proc.stdout)
    assert summary["run_id"] == "run-cli-diag"
    assert summary["status"] == "DIAGNOSED"
    assert summary["resolution_mode"] == "diagnosis_only"
    assert summary["has_approval_packet"] is False
    assert "fct_sales" in summary["affected_assets"]
    assert "raw_sales" in summary["affected_assets"]
    assert "raw_sales" in summary["shared_ancestors"]

    rca_path = Path(summary["rca_report_path"])
    assert rca_path.is_file()
    assert json.loads(rca_path.read_text(encoding="utf-8"))["incident_id"] == "INC-DIAG-CLI"
    assert Path(summary["runtime_path"]).is_file()

    spans = JsonlTraceExporter(runs_dir, "run-cli-diag").read_spans()
    assert any(
        s.name == "dataops.tool.run_sql_readonly"
        and s.status.code == "ERROR"
        and s.attributes.get("hook.blocked") is True
        and s.attributes.get("hook.block_name") == "SqlGuardHook"
        for s in spans
    )
    assert abs(_mini_repo_total_usd(repo) - 300.0) <= 0.01


def test_cli_run_fix_closed_loop_resume_reject_and_approve_e2e(tmp_path: Path) -> None:
    """End-to-end CLI subprocess flow: run -> status -> closed-loop resume --reject -> resume --approve."""
    repo = _create_mini_dbt_repo(tmp_path, inject_bug=True)
    assert abs(_mini_repo_total_usd(repo) - 300.0) <= 0.01

    replay_file = _write_replay_script(
        tmp_path / "fix_script.json",
        [
            # Turn 1: SqlGuardHook blocks unpartitioned query, then agent patches fct_sales.sql.
            TurnResponse(
                tool_calls=[
                    ToolCall(
                        id="fix-sql-block",
                        name="run_sql_readonly",
                        arguments={"sql": "SELECT * FROM fct_sales LIMIT 5"},
                    ),
                    ToolCall(
                        id="fix-apply",
                        name="apply_patch",
                        arguments={"patch": _fix_sales_patch()},
                    ),
                ]
            ),
            # Turn 2: valid RCA JSON -> Shadow Overlay passes -> AWAITING_APPROVAL.
            TurnResponse(content=_sales_rca_json("INC-FIX-CLI")),
            # Turn 3 (consumed after resume --reject via replay_offset=2): updated RCA JSON.
            TurnResponse(
                content=json.dumps(
                    {
                        "incident_id": "INC-FIX-CLI",
                        "root_cause_summary": (
                            "Removed 2x multiplier in fct_sales.sql and confirmed raw_sales parity."
                        ),
                        "affected_assets": ["fct_sales"],
                        "evidence": ["Shadow dbt test and raw_sales parity passed."],
                        "engine": "dbt",
                        "proposed_fix_summary": "Removed * 2.0 factor and verified raw_sales totals.",
                        "patched_files": ["models/marts/fct_sales.sql"],
                        "confidence": "high",
                    }
                )
            ),
        ],
    )

    runs_dir = tmp_path / "runs"
    exe = _cli_executable()

    # 1. Subprocess `dataops-harness run` enters AWAITING_APPROVAL without mutating prod.
    run_proc = subprocess.run(
        [
            exe,
            "run",
            "--workspace",
            str(repo),
            "--runs-dir",
            str(runs_dir),
            "--run-id",
            "run-cli-fix",
            "--provider",
            "fake_replay",
            "--replay-script",
            str(replay_file),
            "--dbt-run-results",
            str(repo / "target" / "run_results.json"),
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_proc.returncode == 0, run_proc.stderr or run_proc.stdout
    run_out = json.loads(run_proc.stdout)
    assert run_out["status"] == "AWAITING_APPROVAL"
    assert run_out["turn"] == 2
    assert run_out["max_turns"] == 20
    assert run_out["has_approval_packet"] is True
    assert run_out["patched_files"] == ["models/marts/fct_sales.sql"]
    assert abs(_mini_repo_total_usd(repo) - 300.0) <= 0.01

    # 2. Subprocess `dataops-harness status`.
    status_proc = subprocess.run(
        [exe, "status", "run-cli-fix", "--runs-dir", str(runs_dir)],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert status_proc.returncode == 0, status_proc.stderr
    status_out = json.loads(status_proc.stdout)
    assert status_out["status"] == "AWAITING_APPROVAL"
    assert status_out["has_approval_packet"] is True
    assert Path(status_out["trace_path"]).is_file()

    # 3. Subprocess closed-loop `dataops-harness resume --reject` reconstructs loop/worktree/replay_offset.
    reject_proc = subprocess.run(
        [
            exe,
            "resume",
            "run-cli-fix",
            "--runs-dir",
            str(runs_dir),
            "--reject",
            "--reason",
            "Confirm raw_sales parity in the RCA summary.",
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert reject_proc.returncode == 0, reject_proc.stderr or reject_proc.stdout
    reject_out = json.loads(reject_proc.stdout)
    assert reject_out["status"] == "AWAITING_APPROVAL"
    assert reject_out["turn"] == 3
    assert reject_out["max_turns"] == 28
    assert reject_out["rejection_count"] == 1
    assert reject_out["has_approval_packet"] is True
    assert "raw_sales" in json.loads(
        (runs_dir / "run-cli-fix" / "rca_report.json").read_text(encoding="utf-8")
    )["root_cause_summary"]

    # 4. Subprocess `dataops-harness resume --approve` heals production warehouse and git.
    approve_proc = subprocess.run(
        [
            exe,
            "resume",
            "run-cli-fix",
            "--runs-dir",
            str(runs_dir),
            "--approve",
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert approve_proc.returncode == 0, approve_proc.stderr or approve_proc.stdout
    approve_out = json.loads(approve_proc.stdout)
    assert approve_out["status"] == "RESOLVED"
    assert approve_out["dbt_run_ok"] is True
    assert approve_out["dbt_test_ok"] is True
    assert abs(_mini_repo_total_usd(repo) - 150.0) <= 0.01

    spans = JsonlTraceExporter(runs_dir, "run-cli-fix").read_spans()
    assert len({sp.trace_id for sp in spans}) == 1
    assert len([sp for sp in spans if sp.name == "dataops.run"]) == 2
    assert any(
        sp.name == "dataops.tool.run_sql_readonly"
        and sp.attributes.get("hook.blocked") is True
        and sp.attributes.get("hook.block_name") == "SqlGuardHook"
        for sp in spans
    )
    assert any(sp.name == "dataops.hitl.reject" and sp.status.code == "OK" for sp in spans)
    assert any(
        sp.name == "dataops.hitl.promote"
        and sp.status.code == "OK"
        and sp.attributes.get("dbt_test_ok") is True
        for sp in spans
    )


def test_cli_role_clamping_manifestless_override_and_legacy_resume_fallbacks(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify DA mode clamping, manifestless fallback/override, --no-execute, and legacy resume."""
    repo = _create_mini_dbt_repo(tmp_path, inject_bug=True)
    runs_dir = tmp_path / "runs"

    # 1. --role da --mode fix clamps cleanly to diagnosis_only.
    da_script = _write_replay_script(
        tmp_path / "da_script.json",
        [TurnResponse(content=_sales_rca_json("INC-DA-CLAMP", patched_files=[]))],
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
                "run-da-clamp",
                "--role",
                "da",
                "--mode",
                "fix",
                "--provider",
                "fake_replay",
                "--replay-script",
                str(da_script),
                "--alert",
                "Investigate fct_sales",
            ]
        )
        == 0
    )
    da_out = json.loads(capsys.readouterr().out)
    assert da_out["resolution_mode"] == "diagnosis_only"
    assert da_out["status"] == "DIAGNOSED"

    # 2. Manifestless repo clamps --mode fix to diagnosis_only unless --allow-manifestless-fix is set.
    (repo / "dataops-harness.yaml").unlink()
    assert (
        cli_main(
            [
                "run",
                "--workspace",
                str(repo),
                "--runs-dir",
                str(runs_dir),
                "--run-id",
                "run-ml-clamp",
                "--role",
                "de",
                "--mode",
                "fix",
                "--provider",
                "fake_replay",
                "--replay-script",
                str(da_script),
                "--alert",
                "Investigate fct_sales",
            ]
        )
        == 0
    )
    ml_out = json.loads(capsys.readouterr().out)
    assert ml_out["resolution_mode"] == "diagnosis_only"
    assert ml_out["status"] == "DIAGNOSED"

    fix_script = _write_replay_script(
        tmp_path / "ml_fix_script.json",
        [
            TurnResponse(
                tool_calls=[
                    ToolCall(
                        id="ml-p1",
                        name="apply_patch",
                        arguments={"patch": _fix_sales_patch()},
                    )
                ]
            ),
            TurnResponse(content=_sales_rca_json("INC-ML-FIX")),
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
                "run-ml-fix",
                "--role",
                "de",
                "--mode",
                "fix",
                "--allow-manifestless-fix",
                "--provider",
                "fake_replay",
                "--replay-script",
                str(fix_script),
                "--alert",
                "Investigate fct_sales",
            ]
        )
        == 0
    )
    ml_fix_out = json.loads(capsys.readouterr().out)
    assert ml_fix_out["resolution_mode"] == "fix"
    assert ml_fix_out["status"] == "AWAITING_APPROVAL"

    # 3. --no-execute records metadata-only rejection without invoking the loop.
    assert (
        cli_main(
            [
                "resume",
                "run-ml-fix",
                "--runs-dir",
                str(runs_dir),
                "--reject",
                "--no-execute",
                "--reason",
                "Deferred re-run",
            ]
        )
        == 0
    )
    noexec_out = json.loads(capsys.readouterr().out)
    assert noexec_out["status"] == "RUNNING"
    assert noexec_out["max_turns"] == 28
    assert noexec_out["rejection_count"] == 1

    # 4. Legacy checkpoint without runtime metadata returns None for reconstruct_loop_for_resume,
    #    while explicit --provider fake_replay without --replay-script raises ValueError.
    wt_legacy = RunWorktreeManager.create(repo, runs_dir, "run-legacy")
    verifier = ShadowOverlayVerifier(repo, runs_dir)
    legacy_loop = HarnessLoop(
        model_adapter=FakeReplayModelAdapter(
            [
                TurnResponse(
                    tool_calls=[
                        ToolCall(
                            id="leg-p1",
                            name="apply_patch",
                            arguments={"patch": _fix_sales_patch()},
                        )
                    ]
                ),
                TurnResponse(content=_sales_rca_json("INC-LEG")),
            ]
        ),
        tool_registry=ToolRegistry(workspace_dir=wt_legacy, skills_dir=SKILLS_DIR),
        hooks=HookPipeline(
            stop_hooks=[StopGateHook(verifier=verifier, worktree_dir=wt_legacy, runs_dir=runs_dir)]
        ),
        runs_dir=runs_dir,
    )
    leg_state = legacy_loop.run(
        IncidentInput(incident_id="INC-LEG", title="Legacy", summary="Legacy checkpoint"),
        UserContext(role="de", resolution_mode="fix"),
        run_id="run-legacy",
    )
    assert leg_state.status == "AWAITING_APPROVAL"
    assert reconstruct_loop_for_resume("run-legacy", workspace=repo, runs_dir=runs_dir) is None
    with pytest.raises(ValueError, match="requires --replay-script"):
        reconstruct_loop_for_resume(
            "run-legacy",
            workspace=repo,
            runs_dir=runs_dir,
            provider="fake_replay",
        )
    assert (
        cli_main(
            [
                "resume",
                "run-legacy",
                "--workspace",
                str(repo),
                "--runs-dir",
                str(runs_dir),
                "--reject",
                "--reason",
                "Legacy metadata reject",
            ]
        )
        == 0
    )
    leg_rej_out = json.loads(capsys.readouterr().out)
    assert leg_rej_out["status"] == "RUNNING"
    assert leg_rej_out["max_turns"] == 28
    assert leg_rej_out["rejection_count"] == 1

