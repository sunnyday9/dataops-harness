from __future__ import annotations

from pathlib import Path

from src.core.context import IncidentInput, RunState, ToolCall, UserContext
from src.hooks.policy_rbac import PolicyRbacHook
from src.tools.registry import ToolRegistry


def _make_state(role: str = "de") -> RunState:
    return RunState(
        run_id="patch-test",
        incident=IncidentInput(incident_id="INC-1", title="Test", summary="Patch test"),
        user_context=UserContext(role=role, resolution_mode="fix"),
    )


def test_apply_patch_schema_and_error_hints_guide_unified_diff(tmp_path: Path) -> None:
    registry = ToolRegistry(workspace_dir=tmp_path)
    schema = next(d for d in registry.definitions() if d.name == "apply_patch")
    assert "--- a/" in schema.description
    assert "@@ -" in schema.description
    assert "*** Begin Patch" in schema.description

    codex_patch = "*** Begin Patch\n*** Update File: spark_jobs/a.py\n@@\n-old\n+new\n"
    res = registry.execute(ToolCall(id="c1", name="apply_patch", arguments={"patch": codex_patch}))
    assert res.is_error and not res.blocked
    assert "Use standard unified diff format" in res.output

    rbac = PolicyRbacHook(workspace_dir=tmp_path)
    dec = rbac.on_pre_tool_use(
        _make_state(), ToolCall(id="c2", name="apply_patch", arguments={"patch": codex_patch})
    )
    assert dec.action == "block"
    assert "Use standard unified diff format" in dec.reason

    bare = "--- a/spark_jobs/a.py\n+++ b/spark_jobs/a.py\n@@\n-old\n+new\n"
    (tmp_path / "spark_jobs").mkdir()
    (tmp_path / "spark_jobs/a.py").write_text("old\n", encoding="utf-8")
    rbac_bare = rbac.on_pre_tool_use(
        _make_state(), ToolCall(id="c3", name="apply_patch", arguments={"patch": bare})
    )
    assert rbac_bare.action == "allow"
    res_bare = registry.execute(ToolCall(id="c4", name="apply_patch", arguments={"patch": bare}))
    assert res_bare.is_error and not res_bare.blocked
    assert "must include line numbers" in res_bare.output
