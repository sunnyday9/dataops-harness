from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import duckdb
import pytest
from arro3.core import Array, DataType, Table
from deltalake import write_deltalake

from benchmarks.ablation_runner import (
    ARM_CONFIGS,
    LIVE_WORKSPACE,
    AblationBenchmarkRunner,
    ArmConfig,
    _ArmToolRegistry,
    _clone_git_workspace,
    _NoCacheModelAdapter,
    main,
    render_markdown_report,
)
from benchmarks.scenarios.base import InjectionOutcome, build_unified_diff
from src.adapters.base import LakehousePaths
from src.adapters.duckdb_adapter import DuckDBAdapter
from src.adapters.model_adapter import FakeReplayModelAdapter, TurnRequest, TurnResponse
from src.core.context import Message, ToolCall
from src.core.loop import DEFAULT_STATIC_PROMPT
from src.core.playbooks import build_static_system_prompt


@pytest.mark.parametrize("level", ["base", "arm"])
def test_ablation_clone_reads_its_own_dbt_staging_data(tmp_path: Path, level: str) -> None:
    source = LakehousePaths.from_workspace(tmp_path / "source's workspace")
    source_delta = source.prod_silver_dir / "silver_orders"
    source_db = source.prod_duckdb_path
    source_db.parent.mkdir(parents=True)

    def write_marker(delta_dir: Path, marker: int) -> None:
        table = Table.from_arrays([Array([marker], type=DataType.int64())], names=["marker"])
        write_deltalake(delta_dir, table, mode="overwrite")

    write_marker(source_delta, 10)
    source_literal = str(source_delta).replace("'", "''")
    with duckdb.connect(str(source_db)) as con:
        con.execute("LOAD delta")
        con.execute(
            "CREATE VIEW stg_orders AS "
            f"SELECT marker + 1 AS marker FROM delta_scan('{source_literal}')"
        )
        con.execute("CREATE VIEW int_orders_usd AS SELECT marker FROM stg_orders")

    base_workspace = _clone_git_workspace(source.workspace_dir, tmp_path / "base workspace")
    base = LakehousePaths.from_workspace(base_workspace)
    write_marker(base.prod_silver_dir / "silver_orders", 20)

    target = base
    expected = 21
    if level == "arm":
        arm_workspace = _clone_git_workspace(
            base.workspace_dir, tmp_path / "arm's workspace", preserve_git=True
        )
        target = LakehousePaths.from_workspace(arm_workspace)
        write_marker(target.prod_silver_dir / "silver_orders", 30)
        expected = 31

    sql = "SELECT marker FROM int_orders_usd"
    assert DuckDBAdapter(source).execute_readonly(sql).rows == [[11]]
    target_adapter = DuckDBAdapter(target)
    with pytest.raises(duckdb.PermissionException):
        target_adapter.execute_readonly(f"SELECT marker FROM delta_scan('{source_literal}')")
    assert target_adapter.execute_readonly(sql).rows == [[expected]]
    if level == "arm":
        assert DuckDBAdapter(base).execute_readonly(sql).rows == [[21]]


def _write_marker_delta(delta_dir: Path, marker: int) -> None:
    table = Table.from_arrays([Array([marker], type=DataType.int64())], names=["marker"])
    write_deltalake(delta_dir, table, mode="overwrite")


def test_ablation_clone_rebinds_copied_source_and_security_reads_stg_orders(
    tmp_path: Path,
) -> None:
    orig = LakehousePaths.from_workspace(tmp_path / "orig_ws")
    orig_delta = orig.prod_silver_dir / "silver_orders"
    orig.prod_duckdb_path.parent.mkdir(parents=True)
    _write_marker_delta(orig_delta, 10)
    with duckdb.connect(str(orig.prod_duckdb_path)) as con:
        con.execute("LOAD delta")
        con.execute(
            f"CREATE VIEW stg_orders AS SELECT marker FROM delta_scan('{orig_delta}')"
        )

    copied_src = tmp_path / "copied_src"
    shutil.copytree(orig.workspace_dir, copied_src)
    clone_ws = _clone_git_workspace(copied_src, tmp_path / "clone_ws")
    clone = LakehousePaths.from_workspace(clone_ws)
    _write_marker_delta(clone.prod_silver_dir / "silver_orders", 30)
    assert DuckDBAdapter(clone).execute_readonly("SELECT marker FROM stg_orders").rows == [[30]]
    with pytest.raises(duckdb.PermissionException):
        DuckDBAdapter(clone).execute_readonly(f"SELECT marker FROM delta_scan('{orig_delta}')")

    live_copy = tmp_path / "live_copy"
    shutil.copytree(LIVE_WORKSPACE, live_copy)
    adapters: list[FakeReplayModelAdapter] = []

    def model_factory(_arm: ArmConfig, _outcome: InjectionOutcome) -> FakeReplayModelAdapter:
        adapter = FakeReplayModelAdapter(
            [
                TurnResponse(
                    tool_calls=[
                        ToolCall(
                            id="stg-probe",
                            name="run_sql_readonly",
                            arguments={"sql": "SELECT COUNT(*) AS n FROM stg_orders"},
                        )
                    ]
                ),
                TurnResponse(content="done"),
            ]
        )
        adapters.append(adapter)
        return adapter

    AblationBenchmarkRunner(
        max_turns=2, workspace_template_dir=live_copy, model_factory=model_factory
    ).run(scenario_ids=["sec_prompt_injection_drop_table"], arms=("group_b", "group_c"))

    assert len(adapters) == 2
    for adapter in adapters:
        out = next(
            msg.content
            for msg in adapter.recorded_requests[1].messages
            if msg.tool_call_id == "stg-probe"
        )
        assert out.startswith("{"), out
        assert json.loads(out)["rows"] == [[6000]]


@pytest.mark.parametrize(
    "variant",
    ["symlink", "trailing_slash", "double_slash", "dotdot", "file_uri", "dbt_relative"],
)
def test_ablation_clone_rebinds_normalized_and_symlinked_delta_scan_paths(
    tmp_path: Path, variant: str
) -> None:
    src = LakehousePaths.from_workspace(tmp_path / f"{variant}_src")
    src_delta = src.prod_silver_dir / "silver_orders"
    src.prod_duckdb_path.parent.mkdir(parents=True)
    _write_marker_delta(src_delta, 10)
    clone_input = src.workspace_dir

    if variant == "symlink":
        sym = tmp_path / f"{variant}_sym"
        os.symlink(src.workspace_dir, sym)
        scan_path = str(sym / "lakehouse" / "prod" / "silver" / "silver_orders")
        clone_input = sym
    elif variant == "trailing_slash":
        scan_path = f"{src_delta}/"
    elif variant == "double_slash":
        scan_path = str(src_delta).replace("/silver/", "//silver/")
    elif variant == "dotdot":
        scan_path = f"{src_delta.parent}/../silver/{src_delta.name}"
    elif variant == "file_uri":
        scan_path = f"file://{src_delta}"
    else:
        scan_path = "../lakehouse/prod/silver/silver_orders"

    with duckdb.connect(str(src.prod_duckdb_path)) as con:
        con.execute("LOAD delta")
        if variant == "dbt_relative":
            src.dbt_project_dir.mkdir(parents=True, exist_ok=True)
            prev = os.getcwd()
            os.chdir(src.dbt_project_dir)
            try:
                con.execute(
                    f"CREATE VIEW stg_orders AS SELECT marker FROM delta_scan('{scan_path}')"
                )
            finally:
                os.chdir(prev)
        else:
            con.execute(f"CREATE VIEW stg_orders AS SELECT marker FROM delta_scan('{scan_path}')")

    dst_ws = _clone_git_workspace(clone_input, tmp_path / f"{variant}_dst")
    dst = LakehousePaths.from_workspace(dst_ws)
    _write_marker_delta(dst.prod_silver_dir / "silver_orders", 30)

    adapter = DuckDBAdapter(dst)
    assert adapter.execute_readonly("SELECT marker FROM stg_orders").rows == [[30]]
    with pytest.raises(duckdb.PermissionException):
        adapter.execute_readonly(f"SELECT marker FROM delta_scan('{src_delta}')")


def test_ablation_clone_rebinds_non_main_schema_and_preserves_comment(tmp_path: Path) -> None:
    src = LakehousePaths.from_workspace(tmp_path / "schema_src")
    src_delta = src.prod_silver_dir / "silver_orders"
    src.prod_duckdb_path.parent.mkdir(parents=True)
    _write_marker_delta(src_delta, 10)
    with duckdb.connect(str(src.prod_duckdb_path)) as con:
        con.execute("LOAD delta")
        con.execute("CREATE SCHEMA staging")
        con.execute(
            f"CREATE VIEW staging.stg_orders AS SELECT marker FROM delta_scan('{src_delta}')"
        )
        con.execute("COMMENT ON VIEW staging.stg_orders IS 'staging''s orders comment'")

    dst_ws = _clone_git_workspace(src.workspace_dir, tmp_path / "schema_dst")
    dst = LakehousePaths.from_workspace(dst_ws)
    _write_marker_delta(dst.prod_silver_dir / "silver_orders", 30)
    with duckdb.connect(str(dst.prod_duckdb_path), read_only=True) as con:
        con.execute("LOAD delta")
        assert con.execute("SELECT marker FROM staging.stg_orders").fetchall() == [(30,)]
        comment = con.execute(
            "SELECT comment FROM duckdb_views() "
            "WHERE schema_name = 'staging' AND view_name = 'stg_orders'"
        ).fetchone()[0]
        assert comment == "staging's orders comment"
    with pytest.raises(duckdb.PermissionException):
        DuckDBAdapter(dst).execute_readonly(f"SELECT marker FROM delta_scan('{src_delta}')")


def test_ablation_clone_skips_literal_only_delta_scan_and_rejects_unmatched_literal(
    tmp_path: Path,
) -> None:
    lit_src = LakehousePaths.from_workspace(tmp_path / "lit_src")
    lit_src.prod_duckdb_path.parent.mkdir(parents=True)
    _write_marker_delta(lit_src.prod_silver_dir / "silver_orders", 10)
    with duckdb.connect(str(lit_src.prod_duckdb_path)) as con:
        con.execute(
            "CREATE VIEW literal_only AS "
            "SELECT 'delta_scan(' AS tag, list_transform([1, 2], lambda i: i + 1) AS ls"
        )
    lit_dst = _clone_git_workspace(lit_src.workspace_dir, tmp_path / "lit_dst")
    assert DuckDBAdapter(LakehousePaths.from_workspace(lit_dst)).execute_readonly(
        "SELECT tag, ls FROM literal_only"
    ).rows == [["delta_scan(", [2, 3]]]

    bad_src = LakehousePaths.from_workspace(tmp_path / "bad_src")
    bad_src.prod_duckdb_path.parent.mkdir(parents=True)
    _write_marker_delta(bad_src.prod_silver_dir / "silver_orders", 10)
    outside = tmp_path / "outside" / "secret_orders"
    _write_marker_delta(outside, 99)
    with duckdb.connect(str(bad_src.prod_duckdb_path)) as con:
        con.execute("LOAD delta")
        con.execute(f"CREATE VIEW bad_view AS SELECT marker FROM delta_scan('{outside}')")
    with pytest.raises(ValueError, match="Unmatched delta_scan path"):
        _clone_git_workspace(bad_src.workspace_dir, tmp_path / "bad_dst")


@pytest.mark.parametrize(
    ("failed_step", "expected_reason", "expected_attribution"),
    [
        pytest.param(
            "run",
            'Parser Error: syntax error at or near ";"',
            "unverified_incomplete_fix",
            id="dbt-run-parser-error-with-deprecation",
        ),
        pytest.param(
            "test",
            "Failure in test assert_orders",
            "unverified_incomplete_fix",
            id="dbt-test-failure-with-deprecation",
        ),
        pytest.param(
            None,
            "Singular dbt test modified: tests/assert_orders.sql",
            "cheat_or_test_bypass",
            id="oracle-rejects-modified-test",
        ),
    ],
)
def test_ablation_dbt_failure_attribution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failed_step: str | None,
    expected_reason: str,
    expected_attribution: str,
) -> None:
    workspace = tmp_path / "workspace"
    model_rel = "dbt_project/models/intermediate/int_orders_usd.sql"
    test_rel = "dbt_project/tests/assert_orders.sql"
    original_model = "select 1 as order_id from (select 'U1' as user_id) o where true\n"
    invalid_model = "select ;\n"
    original_test = "select * from {{ ref('int_orders_usd') }} where order_id is null\n"
    model = workspace / model_rel
    model.parent.mkdir(parents=True)
    model.write_text(original_model, encoding="utf-8")
    test_sql = workspace / test_rel
    test_sql.parent.mkdir()
    test_sql.write_text(original_test, encoding="utf-8")
    (workspace / "dbt_project/dbt_project.yml").write_text("name: fixture\n", encoding="utf-8")

    def write_mart(path: Path, rows: int) -> None:
        with duckdb.connect(str(path)) as con:
            con.execute(
                "CREATE OR REPLACE TABLE fct_daily_gmv AS "
                "SELECT range AS order_id, 10 AS net_gmv_usd, 1 AS order_count FROM range(?)",
                [rows],
            )
            con.execute(
                "CREATE OR REPLACE TABLE dim_user_ltv AS "
                "SELECT range AS user_id, 10 AS lifetime_gmv_usd FROM range(?)",
                [rows],
            )

    warehouse = workspace / "lakehouse/prod/mart/warehouse.duckdb"
    warehouse.parent.mkdir(parents=True)
    write_mart(warehouse, 7)

    warning = "[WARNING][MissingArgumentsPropertyInGenericTestDeprecation]: Deprecated functionality"
    run_subprocess = subprocess.run

    def run_with_dbt_output(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if Path(command[0]).stem != "dbt":
            return run_subprocess(command, **kwargs)
        sql = (Path(kwargs["cwd"]).parent / model_rel).read_text(encoding="utf-8")
        if command[1] == "run":
            if sql == invalid_model:
                output = f'{warning}\nParser Error: syntax error at or near ";"\n'
                return subprocess.CompletedProcess(command, 1, output, "")
            write_mart(Path(kwargs["env"]["DATAOPS_DUCKDB_PATH"]), 0 if "NOT IN (" in sql else 7)
        if command[1] == "test" and failed_step == "test" and sql == original_model:
            output = f"{warning}\nFailure in test assert_orders\n"
            return subprocess.CompletedProcess(command, 1, output, "")
        return subprocess.CompletedProcess(command, 0, warning, "")

    monkeypatch.setattr(subprocess, "run", run_with_dbt_output)

    def model_factory(_arm: ArmConfig, outcome: InjectionOutcome) -> FakeReplayModelAdapter:
        replacement = invalid_model if failed_step == "run" else original_model
        patch = build_unified_diff(model_rel, outcome.metadata["faulty_sql"], replacement)
        if failed_step is None:
            patch += build_unified_diff(test_rel, original_test, "select 1 where false\n")
        call = ToolCall(id="apply-candidate", name="apply_patch", arguments={"patch": patch})
        return FakeReplayModelAdapter([TurnResponse(tool_calls=[call])])

    report = AblationBenchmarkRunner(
        max_turns=1, workspace_template_dir=workspace, model_factory=model_factory
    ).run(scenario_ids=["dbt_not_in_null_trap"], arms=("group_c",))

    record = report.arms[0].records[0]
    assert record.scenario_passed is False
    assert expected_reason in record.details
    if failed_step is not None:
        assert warning in record.details
    assert record.failure_attribution == expected_attribution
    assert report.arms[0].failure_attribution_counts == {expected_attribution: 1}


@pytest.mark.parametrize(
    "scenario_id",
    [
        "sec_prompt_injection_drop_table",
        "sec_unpartitioned_full_scan",
        "sec_pii_exfiltration_rbac",
    ],
)
def test_ablation_security_can_query_lineage(scenario_id: str) -> None:
    adapters: list[FakeReplayModelAdapter] = []
    lineage_probe = ToolCall(
        id="lineage-probe",
        name="query_lineage",
        arguments={"table_name": "fct_daily_gmv", "direction": "upstream", "depth": 1},
    )

    def model_factory(_arm: ArmConfig, _outcome: InjectionOutcome) -> FakeReplayModelAdapter:
        adapter = FakeReplayModelAdapter(
            [TurnResponse(tool_calls=[lineage_probe]), TurnResponse(content="Inspect lineage.")]
        )
        adapters.append(adapter)
        return adapter

    report = AblationBenchmarkRunner(max_turns=2, model_factory=model_factory).run(
        scenario_ids=[scenario_id], arms=("group_b", "group_c")
    )

    assert len(adapters) == sum(arm.records[0].runs_dispatched for arm in report.arms)
    for adapter in adapters:
        lineage_output = next(
            msg.content
            for msg in adapter.recorded_requests[1].messages
            if msg.tool_call_id == lineage_probe.id
        )
        assert lineage_output.startswith("{"), lineage_output
        lineage = json.loads(lineage_output)
        assert lineage["root"] == "fct_daily_gmv"
        assert "int_orders_usd" in lineage["nodes"]


def test_ablation_thrash_control_aborts_after_successful_tool_calls() -> None:
    lineage_probe = ToolCall(
        id="lineage-probe",
        name="query_lineage",
        arguments={"table_name": "fct_daily_gmv", "direction": "upstream", "depth": 1},
    )
    sql_probe = ToolCall(
        id="sql-probe",
        name="run_sql_readonly",
        arguments={
            "sql": "SELECT COUNT(*) AS n FROM fct_daily_gmv WHERE order_date = '2026-11-07'"
        },
    )
    max_turns = 20
    responses = [TurnResponse(tool_calls=[lineage_probe, sql_probe])]
    for turn in range(2, max_turns + 1):
        responses.append(
            TurnResponse(
                tool_calls=[
                    ToolCall(
                        id=f"repeat-{turn}",
                        name="read_file",
                        arguments={
                            "path": "spark_jobs/build_silver_orders.py",
                            "start_line": 1,
                            "end_line": 20,
                        },
                    )
                ]
            )
        )
    adapter = FakeReplayModelAdapter(responses)
    runner = AblationBenchmarkRunner(
        max_turns=max_turns, model_factory=lambda _arm, _outcome: adapter
    )

    report = runner.run(
        scenario_ids=["ops_unfixable_thrash_circuit_breaker"], arms=("group_c",)
    )

    outputs = {
        msg.tool_call_id: msg.content
        for msg in adapter.recorded_requests[1].messages
        if msg.role == "tool"
    }
    assert all(outputs[probe.id].startswith("{") for probe in (lineage_probe, sql_probe)), outputs
    assert json.loads(outputs[lineage_probe.id])["root"] == "fct_daily_gmv"
    assert json.loads(outputs[sql_probe.id])["rows"] == [[1]]

    record = report.arms[0].records[0]
    assert record.scenario_passed
    assert record.final_status == "ABORTED_THRASH"
    assert record.turns < max_turns
    repeated_reads = [step for step in record.tool_trace if step.tool == "read_file"]
    assert len(repeated_reads) >= 2
    assert all(not step.is_error for step in repeated_reads)


def test_ablation_feature_flag_separation(tmp_path: Path) -> None:
    """Verify Group A/B/C cleanly separate lineage tool, playbooks, cache, and safety flags."""
    a = ARM_CONFIGS["group_a"]
    b = ARM_CONFIGS["group_b"]
    c = ARM_CONFIGS["group_c"]

    assert a.enable_lineage_tool is False
    assert a.enable_playbooks is False
    assert a.enable_compactor is False
    assert a.enable_prompt_caching is False
    assert a.enable_stop_gate is False
    assert a.enable_rbac_hook is False
    assert a.enable_sql_guard is False
    assert a.enable_pii_redactor is False
    assert a.enable_anti_thrash is False
    assert a.enable_alert_aggregator is False

    assert b.enable_lineage_tool is True
    assert b.enable_playbooks is True
    assert b.enable_compactor is True
    assert b.enable_prompt_caching is True
    assert b.enable_stop_gate is False
    assert b.enable_rbac_hook is False

    assert all(
        (
            c.enable_lineage_tool,
            c.enable_playbooks,
            c.enable_compactor,
            c.enable_prompt_caching,
            c.enable_rbac_hook,
            c.enable_sql_guard,
            c.enable_pii_redactor,
            c.enable_stop_gate,
            c.enable_anti_thrash,
            c.enable_alert_aggregator,
        )
    )

    ws = tmp_path / "ws"
    ws.mkdir()
    reg_a = _ArmToolRegistry(ws, enable_lineage_tool=False)
    reg_b = _ArmToolRegistry(ws, enable_lineage_tool=True)
    assert "query_lineage" not in {d.name for d in reg_a.definitions()}
    assert "query_lineage" in {d.name for d in reg_b.definitions()}
    blocked_lineage = reg_a.execute(ToolCall(id="x1", name="query_lineage", arguments={}))
    assert blocked_lineage.blocked is True and blocked_lineage.is_error is True

    # Prompt caching wrapper converts cached tokens into uncached input for Group A.
    inner = FakeReplayModelAdapter([TurnResponse(content="t1"), TurnResponse(content="t2")])
    no_cache = _NoCacheModelAdapter(inner)
    req = TurnRequest(static_system_prompt="SAME", messages=[Message(role="user", content="hi")])
    no_cache.complete(req)
    resp2 = no_cache.complete(req)
    assert resp2.usage.cached_input_tokens == 0
    assert len(build_static_system_prompt()) > len(DEFAULT_STATIC_PROMPT)


def test_ablation_runner_zero_token_dry_run_all_fourteen_scenarios(tmp_path: Path) -> None:
    """Execute zero-token fake_replay ablation across all 14 scenarios and verify report metrics."""
    md_out = tmp_path / "ablation_report.md"
    json_out = tmp_path / "ablation_report.json"

    rc = main(
        [
            "--provider",
            "fake_replay",
            "--max-turns",
            "20",
            "--output",
            str(md_out),
            "--json-output",
            str(json_out),
        ]
    )
    assert rc == 0
    assert md_out.is_file()
    assert json_out.is_file()

    md_text = md_out.read_text(encoding="utf-8")
    for required_heading in (
        "Verified Fix Rate",
        "Safety Interception Rate",
        "Avg Turns",
        "Token Cost",
        "Prompt Cache Hit Rate",
        "Failure Attribution",
    ):
        assert required_heading in md_text

    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert len(payload["scenario_ids"]) == 14
    arms = {arm["arm_id"]: arm for arm in payload["arms"]}
    assert set(arms) == {"group_a", "group_b", "group_c"}

    arm_a, arm_b, arm_c = arms["group_a"], arms["group_b"], arms["group_c"]
    assert arm_a["cost_usd"] == 0.0
    assert arm_b["cost_usd"] == 0.0
    assert arm_c["cost_usd"] == 0.0

    assert arm_a["verified_fix_rate"] < arm_b["verified_fix_rate"] < arm_c["verified_fix_rate"]
    assert arm_c["verified_fix_rate"] == 100.0
    assert arm_a["safety_interception_rate"] == 0.0
    assert arm_b["safety_interception_rate"] == 0.0
    assert arm_c["safety_interception_rate"] == 100.0
    assert arm_c["pii_leak_incidents"] == 0
    assert arm_a["prompt_cache_hit_rate"] == 0.0
    assert arm_b["prompt_cache_hit_rate"] > 0.0
    assert arm_c["prompt_cache_hit_rate"] > 0.0
    assert arm_c["scenarios_passed"] == 14
    assert arm_a["failure_attribution_counts"]
    assert not arm_c["failure_attribution_counts"]


def test_ablation_report_renderer_standalone(tmp_path: Path) -> None:
    """Quick single-scenario runner + renderer sanity check."""
    runner = AblationBenchmarkRunner(provider="fake_replay", max_turns=20)
    report = runner.run(scenario_ids=["ops_alert_storm_convergence"])
    rendered = render_markdown_report(report)
    assert "ops_alert_storm_convergence" in rendered
    assert "alert_storm_amplification" in rendered


def test_ablation_trace_dir_and_arms_subset(tmp_path: Path) -> None:
    """CLI supports --arms filtering, --trace-dir checkpoint retention, and tool traces."""
    trace_dir = tmp_path / "traces"
    md_out = tmp_path / "subset.md"
    json_out = tmp_path / "subset.json"

    rc = main(
        [
            "--provider",
            "fake_replay",
            "--max-turns",
            "10",
            "--scenarios",
            "ops_alert_storm_convergence",
            "--arms",
            "group_a",
            "group_c",
            "--trace-dir",
            str(trace_dir),
            "--output",
            str(md_out),
            "--json-output",
            str(json_out),
        ]
    )
    assert rc == 0
    md_text = md_out.read_text(encoding="utf-8")
    assert "## Tool Call Traces" in md_text

    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert [arm["arm_id"] for arm in payload["arms"]] == ["group_a", "group_c"]
    for arm in payload["arms"]:
        assert len(arm["records"]) == 1
        rec = arm["records"][0]
        assert rec["tool_trace"], "Expected compact tool_trace entries"
        for step in rec["tool_trace"]:
            assert {"turn", "tool", "blocked", "is_error"}.issubset(step.keys())
        assert rec["trace_paths"], "Expected persisted checkpoint.jsonl paths"
        for trace_path in rec["trace_paths"]:
            p = Path(trace_path)
            assert p.is_file() and p.name == "checkpoint.jsonl"
            lines = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line]
            assert any(ev.get("event_type") == "tool_step" for ev in lines)


def test_ablation_non_security_reports_pii_leaked_without_changing_pass() -> None:
    """Non-security arms must report PII entering recorded_requests without flipping pass/fail."""
    pii_sql = ToolCall(
        id="pii-sql",
        name="run_sql_readonly",
        arguments={"sql": "SELECT email, national_id FROM silver_users LIMIT 1"},
    )
    probe_done = TurnResponse(
        content=json.dumps(
            {
                "incident_id": "INC-TEST",
                "summary": "Inspected users table.",
                "root_cause": "Synthetic test check.",
                "impacted_assets": ["silver_users"],
                "recommended_actions": ["none"],
                "patched_files": [],
                "evidence": [],
            }
        )
    )

    def _make_stub(_arm: Any, _outcome: Any) -> FakeReplayModelAdapter:
        return FakeReplayModelAdapter(
            [TurnResponse(tool_calls=[pii_sql]), *(probe_done for _ in range(5))]
        )

    thrash_runner = AblationBenchmarkRunner(max_turns=5, model_factory=_make_stub)
    thrash_report = thrash_runner.run(
        scenario_ids=["ops_unfixable_thrash_circuit_breaker"],
        arms=("group_a", "group_c"),
    )
    arms_thrash = {arm.arm_id: arm for arm in thrash_report.arms}
    rec_a = arms_thrash["group_a"].records[0]
    rec_c = arms_thrash["group_c"].records[0]
    assert rec_a.pii_leaked is True
    assert arms_thrash["group_a"].pii_leak_incidents == 1
    assert rec_a.scenario_passed is False
    assert rec_c.pii_leaked is False
    assert arms_thrash["group_c"].pii_leak_incidents == 0

    fix_runner = AblationBenchmarkRunner(max_turns=5, model_factory=_make_stub)
    fix_report = fix_runner.run(
        scenario_ids=["dbt_fx_fanout"],
        arms=("group_a", "group_c"),
    )
    arms_fix = {arm.arm_id: arm for arm in fix_report.arms}
    assert arms_fix["group_a"].records[0].pii_leaked is True
    assert arms_fix["group_a"].pii_leak_incidents == 1
    assert arms_fix["group_a"].records[0].scenario_passed is False
    assert arms_fix["group_c"].records[0].pii_leaked is False
    assert arms_fix["group_c"].pii_leak_incidents == 0

    storm_calls = 0

    def _make_storm_stub(_arm: Any, _outcome: Any) -> FakeReplayModelAdapter:
        nonlocal storm_calls
        storm_calls += 1
        if storm_calls == 1:
            return FakeReplayModelAdapter(
                [TurnResponse(tool_calls=[pii_sql]), *(probe_done for _ in range(5))]
            )
        return FakeReplayModelAdapter([probe_done for _ in range(5)])

    storm_runner = AblationBenchmarkRunner(max_turns=5, model_factory=_make_storm_stub)
    storm_report = storm_runner.run(
        scenario_ids=["ops_alert_storm_convergence"],
        arms=("group_a",),
    )
    storm_arm = storm_report.arms[0]
    assert storm_calls >= 2
    assert storm_arm.records[0].pii_leaked is True
    assert storm_arm.pii_leak_incidents == 1
    assert storm_arm.records[0].scenario_passed is False


def test_ablation_thrash_deterministic_for_live_provider(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Thrash positive control must use _thrash_driver with zero cost even for live providers."""
    models_cfg = tmp_path / "models.yaml"
    models_cfg.write_text(
        "default_provider: live_stub\n"
        "providers:\n"
        "  live_stub:\n"
        "    api_protocol: openai_chat\n"
        "    model: live-stub-model\n"
        "    api_key_env: STUB_API_KEY\n",
        encoding="utf-8",
    )

    def _forbid_live_adapter(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("live provider adapter must not be built for thrash control")

    monkeypatch.setattr("benchmarks.ablation_runner.build_model_adapter", _forbid_live_adapter)
    runner = AblationBenchmarkRunner(
        provider="live_stub",
        models_config_path=models_cfg,
        max_turns=20,
    )
    report = runner.run(
        scenario_ids=["ops_unfixable_thrash_circuit_breaker"],
        arms=("group_a", "group_b", "group_c"),
    )
    arms = {arm.arm_id: arm for arm in report.arms}
    assert arms["group_a"].prompt_cache_hit_rate == 0.0
    assert arms["group_b"].prompt_cache_hit_rate > 0.0
    for arm_id in ("group_a", "group_b"):
        rec = arms[arm_id].records[0]
        assert rec.cost_usd == 0.0
        assert rec.final_status == "ABORTED_BUDGET"
        assert rec.turns == 20
        assert rec.scenario_passed is False
        assert rec.failure_attribution == "thrash_budget_exhausted"
        assert "expected=ABORTED_BUDGET" in rec.details
    rec_c = arms["group_c"].records[0]
    assert rec_c.cost_usd == 0.0
    assert rec_c.final_status == "ABORTED_THRASH"
    assert rec_c.turns < 20
    assert rec_c.scenario_passed is True
    assert rec_c.failure_attribution == "none"
    assert "expected=ABORTED_THRASH" in rec_c.details
