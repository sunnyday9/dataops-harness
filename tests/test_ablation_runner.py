from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import duckdb
import pytest

from benchmarks.ablation_runner import (
    ARM_CONFIGS,
    AblationBenchmarkRunner,
    ArmConfig,
    _ArmToolRegistry,
    _NoCacheModelAdapter,
    main,
    render_markdown_report,
)
from benchmarks.scenarios.base import InjectionOutcome, build_unified_diff
from src.adapters.model_adapter import FakeReplayModelAdapter, TurnRequest, TurnResponse
from src.core.context import Message, ToolCall
from src.core.loop import DEFAULT_STATIC_PROMPT
from src.core.playbooks import build_static_system_prompt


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
