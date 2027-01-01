from __future__ import annotations

from pathlib import Path

from src.core.context import IncidentInput, RunState, ToolCall, UserContext
from src.core.policy import load_policies
from src.hooks.policy_rbac import PolicyRbacHook
from src.hooks.sql_guard import SqlGuardHook, extract_referenced_tables
from src.hooks.sql_guard import parse_single_statement

UNNAMED_SUBQUERIES = (
    "SELECT * FROM (SELECT user_id FROM silver_users) "
    "CROSS JOIN (SELECT country FROM silver_users)"
)


def _state(role: str = "de") -> RunState:
    return RunState(
        run_id="run-162",
        incident=IncidentInput(incident_id="INC-162", title="Unnamed subquery", summary="x"),
        user_context=UserContext(role=role),  # type: ignore[arg-type]
    )


def _sql_call(sql: str) -> ToolCall:
    return ToolCall(id="q1", name="run_sql_readonly", arguments={"sql": sql})


def _policies():
    policies = load_policies().model_copy(deep=True)
    policies.sql_guard.sql_dialect = "postgres"
    policies.partitioned_tables = {"silver_users": ["user_id"]}
    return policies


def test_extract_referenced_tables_handles_unnamed_subqueries() -> None:
    stmt = parse_single_statement(UNNAMED_SUBQUERIES, dialect="postgres")
    assert extract_referenced_tables(stmt, dialect="postgres") == [("", "", "silver_users")]


def test_rbac_hook_does_not_crash_on_unnamed_subqueries(tmp_path: Path) -> None:
    policies = _policies()
    policies.pii_columns = ["country"]
    rbac = PolicyRbacHook(policies=policies, workspace_dir=tmp_path, dialect="postgres")
    decision = rbac.on_pre_tool_use(_state("sre"), _sql_call(UNNAMED_SUBQUERIES))
    assert decision.action in {"allow", "block"}


def test_sql_guard_blocks_with_reason_instead_of_raising(tmp_path: Path) -> None:
    guard = SqlGuardHook(policies=_policies(), workspace_dir=tmp_path, dialect="postgres")
    decision = guard.on_pre_tool_use(_state("de"), _sql_call(UNNAMED_SUBQUERIES))
    assert decision.action == "block"
    assert "partition filters" in (decision.reason or "")
