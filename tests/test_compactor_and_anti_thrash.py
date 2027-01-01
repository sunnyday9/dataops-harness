from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from src.adapters.base import DataDiffSummary, SqlQueryResult, StorageAdapter
from src.adapters.model_adapter import (
    AnthropicMessagesAdapter,
    FakeReplayModelAdapter,
    OpenAIChatAdapter,
    OpenAIResponsesAdapter,
    ProviderConfig,
    TurnResponse,
)
from src.core.context import (
    CheckpointStore,
    IncidentInput,
    Message,
    RunState,
    ToolCall,
    ToolResult,
    UsageMetrics,
    UserContext,
)
from src.core.loop import HarnessLoop
from src.core.policy import AntiThrashPolicy, LimitsPolicy, load_policies
from src.hooks.anti_thrash import ANTI_THRASH_METADATA_KEY, AntiThrashHook
from src.hooks.base import HookPipeline, PreToolDecision, PreToolUseHook
from src.hooks.compactor import FOLDED_MARKER, ContextCompactorHook, _json_preview
from src.hooks.pii_redactor import PiiRedactorHook
from src.hooks.policy_rbac import PolicyRbacHook
from src.hooks.sql_guard import SqlGuardHook
from src.tools.registry import ToolRegistry


def _make_state(
    *,
    run_id: str = "run-test-1",
    turn: int = 1,
    max_turns: int = 20,
    cost_usd: float = 0.0,
    rejection_count: int = 0,
    messages: list[Message] | None = None,
) -> RunState:
    return RunState(
        run_id=run_id,
        incident=IncidentInput(
            incident_id="INC-100",
            title="GMV mismatch",
            summary="fct_daily_gmv doubled after backfill",
        ),
        user_context=UserContext(role="de"),
        turn=turn,
        max_turns=max_turns,
        rejection_count=rejection_count,
        usage=UsageMetrics(cost_usd=cost_usd),
        messages=messages or [Message(role="user", content="Investigate INC-100")],
    )


def test_compactor_spills_large_output_by_lines_and_chars(tmp_path: Path) -> None:
    """Outputs exceeding 120 lines or 4000 chars spill untruncated to .scratch/."""
    ws = tmp_path / "workspace"
    ws.mkdir()
    compactor = ContextCompactorHook(workspace_root=ws)
    state = _make_state(run_id="run-spill-1", turn=1)

    # 1. Normal output stays untouched.
    small = ToolResult(tool_call_id="c0", name="read_file", output="line1\nline2\n")
    small_decision = compactor.on_post_tool_use(
        state, ToolCall(id="c0", name="read_file", arguments={"path": "a.py"}), small
    )
    assert small_decision.action == "allow"
    assert small_decision.modified_output is None

    # 2. >120 lines triggers spill with full file content preserved.
    many_lines = "\n".join(f"row_{idx:03d}: value={idx * 10}" for idx in range(1, 151))
    res_lines = ToolResult(tool_call_id="call_lines", name="grep_search", output=many_lines)
    dec_lines = compactor.on_post_tool_use(
        state, ToolCall(id="call_lines", name="grep_search", arguments={"pattern": "row_"}), res_lines
    )
    assert dec_lines.action == "modify"
    assert dec_lines.modified_output is not None

    expected_spill = ws / ".scratch" / "run-spill-1" / "call_lines.txt"
    assert expected_spill.is_file()
    assert expected_spill.read_text(encoding="utf-8") == many_lines
    assert "150 lines" in dec_lines.modified_output
    assert f"{len(many_lines)} chars" in dec_lines.modified_output
    assert ".scratch/run-spill-1/call_lines.txt" in dec_lines.modified_output
    assert "read_file(path=" in dec_lines.modified_output
    assert "row_001" in dec_lines.modified_output
    assert "row_150" in dec_lines.modified_output
    assert len(dec_lines.modified_output.splitlines()) <= compactor.limits.compactor_max_lines
    assert len(dec_lines.modified_output) <= compactor.limits.compactor_max_chars

    # 3. Single >4000-char line also spills and stays bounded.
    huge_line = ("A" * 2500) + ("M" * 1500) + ("Z" * 2500)
    res_chars = ToolResult(tool_call_id="call_chars", name="run_sql_readonly", output=huge_line)
    dec_chars = compactor.on_post_tool_use(
        state,
        ToolCall(id="call_chars", name="run_sql_readonly", arguments={"sql": "SELECT 1"}),
        res_chars,
    )
    assert dec_chars.action == "modify"
    assert dec_chars.modified_output is not None
    chars_spill = ws / ".scratch" / "run-spill-1" / "call_chars.txt"
    assert chars_spill.read_text(encoding="utf-8") == huge_line
    assert "1 lines" in dec_chars.modified_output
    assert f"{len(huge_line)} chars" in dec_chars.modified_output
    assert "AAA" in dec_chars.modified_output
    assert "ZZZ" in dec_chars.modified_output
    assert len(dec_chars.modified_output) <= compactor.limits.compactor_max_chars


def test_compactor_sanitizes_spill_paths_against_traversal(tmp_path: Path) -> None:
    """Adversarial run_id / tool_call.id values cannot escape workspace/.scratch/."""
    ws = tmp_path / "workspace"
    ws.mkdir()
    compactor = ContextCompactorHook(workspace_root=ws)
    state = _make_state(run_id="../../etc/evil", turn=1)
    big_output = "x" * 5000

    decision = compactor.on_post_tool_use(
        state,
        ToolCall(id="../../../passwd", name="read_file", arguments={"path": "a.py"}),
        ToolResult(tool_call_id="../../../passwd", name="read_file", output=big_output),
    )
    assert decision.action == "modify"
    assert decision.modified_output is not None

    scratch_root = (ws / ".scratch").resolve()
    spilled_files = list(scratch_root.rglob("*.txt"))
    assert len(spilled_files) == 1
    assert spilled_files[0].resolve().is_relative_to(scratch_root)
    assert spilled_files[0].read_text(encoding="utf-8") == big_output


def test_compactor_folds_older_tool_messages_preserving_prefix_and_idempotency(
    tmp_path: Path,
) -> None:
    """Older tool outputs fold while static prefix and recent turns stay byte-identical."""
    ws = tmp_path / "workspace"
    ws.mkdir()
    compactor = ContextCompactorHook(
        workspace_root=ws,
        limits=LimitsPolicy(compactor_pin_max_files=0),
        recent_turns_to_keep=2,
    )

    messages: list[Message] = [
        Message(role="system", content="STATIC_SYSTEM_PROMPT"),
        Message(role="user", content="INCIDENT_INITIAL_PROMPT"),
    ]
    for idx in range(1, 12):
        tc = ToolCall(id=f"c{idx}", name="read_file", arguments={"path": f"f{idx}.py"})
        messages.append(Message(role="assistant", content=f"step {idx}", tool_calls=[tc]))
        if idx == 2:
            body = (
                "[Output spilled: 200 lines, 9000 chars -> .scratch/run-fold/c2.txt]\n"
                "Hint: read_file\n--- HEAD ---\n" + ("H" * 300)
            )
        else:
            body = f"turn {idx} detailed diagnostic output " + ("D" * 350)
        messages.append(
            Message(role="tool", tool_call_id=f"c{idx}", tool_name="read_file", content=body)
        )

    prefix_snapshot = [m.model_copy(deep=True) for m in messages[:2]]
    recent_snapshot = [m.model_copy(deep=True) for m in messages[-4:]]
    cost_messages = [m.model_copy(deep=True) for m in messages[:10]]  # system, user, 4 turns

    # At turn=10 (<= compactor_fold_after_turns=10 and ratio 0.5 < 0.65), no folding occurs.
    pre_state = _make_state(turn=10, messages=[m.model_copy(deep=True) for m in messages])
    compactor.on_post_tool_use(
        pre_state,
        ToolCall(id="c10", name="read_file", arguments={"path": "f10.py"}),
        ToolResult(tool_call_id="c10", name="read_file", output="ok"),
    )
    assert all(
        not m.content.startswith(FOLDED_MARKER) for m in pre_state.messages if m.role == "tool"
    )

    # At turn=11 (> 10), older tool messages fold while prefix & last 2 turns stay identical.
    state = _make_state(turn=11, messages=[m.model_copy(deep=True) for m in messages])
    compactor.on_post_tool_use(
        state,
        ToolCall(id="c11", name="read_file", arguments={"path": "f11.py"}),
        ToolResult(tool_call_id="c11", name="read_file", output="ok"),
    )
    assert state.messages[:2] == prefix_snapshot
    assert state.messages[-4:] == recent_snapshot

    older_tools = [m for m in state.messages[2:-4] if m.role == "tool"]
    assert len(older_tools) == 9
    assert all(m.content.startswith(FOLDED_MARKER) for m in older_tools)
    assert ".scratch/run-fold/c2.txt" in older_tools[1].content
    assert state.metadata["compaction"]["compacted_messages"] == 9
    assert state.metadata["compaction"]["fold_runs"] == 1
    assert state.metadata["compaction"]["chars_saved"] > 2000

    # Idempotency: re-running compaction on the same state makes zero further edits.
    folded_snapshot = [m.model_copy(deep=True) for m in state.messages]
    compactor.on_post_tool_use(
        state,
        ToolCall(id="c11", name="read_file", arguments={"path": "f11.py"}),
        ToolResult(tool_call_id="c11", name="read_file", output="ok"),
    )
    assert state.messages == folded_snapshot
    assert state.metadata["compaction"]["compacted_messages"] == 9
    assert state.metadata["compaction"]["fold_runs"] == 1

    # Budget ratio trigger (>= 0.65 of max_cost_usd) also folds even on early turns.
    cost_state = _make_state(turn=4, cost_usd=1.30, messages=cost_messages)
    compactor.on_post_tool_use(
        cost_state,
        ToolCall(id="c4", name="read_file", arguments={"path": "f4.py"}),
        ToolResult(tool_call_id="c4", name="read_file", output="ok"),
    )
    cost_tool_msgs = [m for m in cost_state.messages if m.role == "tool"]
    assert cost_tool_msgs[0].content.startswith(FOLDED_MARKER)
    assert cost_tool_msgs[1].content.startswith(FOLDED_MARKER)
    assert not cost_tool_msgs[2].content.startswith(FOLDED_MARKER)
    assert not cost_tool_msgs[3].content.startswith(FOLDED_MARKER)


def test_compactor_hard_ceilings_abort_budget(tmp_path: Path) -> None:
    """Turn (with HiTL rejection extension), cost, and wall-clock ceilings abort cleanly."""
    ws = tmp_path / "workspace"
    ws.mkdir()
    limits = LimitsPolicy(
        max_turns=5,
        max_wall_clock_seconds=100,
        max_cost_usd=1.0,
        rejection_turn_extension=3,
        max_rejections=2,
    )
    tc = ToolCall(id="c1", name="read_file", arguments={"path": "a.py"})
    res = ToolResult(tool_call_id="c1", name="read_file", output="ok")

    # 1. Turn ceiling without rejections (turn 5 >= 5)
    compactor = ContextCompactorHook(workspace_root=ws, limits=limits)
    turn_state = _make_state(turn=5, max_turns=5)
    turn_dec = compactor.on_post_tool_use(turn_state, tc, res)
    assert turn_dec.abort_status == "ABORTED_BUDGET"
    assert "Turn ceiling reached" in turn_dec.abort_reason

    # 2. HiTL rejection extends effective_max_turns (5 + 1*3 = 8); capped at max_rejections=2 (11).
    extended_state = _make_state(turn=6, max_turns=5, rejection_count=1)
    assert compactor.on_post_tool_use(extended_state, tc, res).abort_status is None
    extended_state.turn = 8
    assert compactor.on_post_tool_use(extended_state, tc, res).abort_status == "ABORTED_BUDGET"

    capped_state = _make_state(turn=10, max_turns=5, rejection_count=5)
    assert compactor.on_post_tool_use(capped_state, tc, res).abort_status is None
    capped_state.turn = 11
    assert compactor.on_post_tool_use(capped_state, tc, res).abort_status == "ABORTED_BUDGET"

    # 3. Cost ceiling exceeded
    cost_state = _make_state(turn=1, max_turns=5, cost_usd=1.0)
    cost_dec = compactor.on_post_tool_use(cost_state, tc, res)
    assert cost_dec.abort_status == "ABORTED_BUDGET"
    assert "Cost ceiling" in cost_dec.abort_reason

    # 4. Wall-clock ceiling exceeded via advancing clock
    clock = [datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)]
    timed_compactor = ContextCompactorHook(
        workspace_root=ws, limits=limits, now_fn=lambda: clock[0]
    )
    wall_state = _make_state(turn=1, max_turns=5)
    assert timed_compactor.on_post_tool_use(wall_state, tc, res).abort_status is None
    clock[0] = clock[0] + timedelta(seconds=101)
    wall_dec = timed_compactor.on_post_tool_use(wall_state, tc, res)
    assert wall_dec.abort_status == "ABORTED_BUDGET"
    assert "Wall-clock budget exceeded" in wall_dec.abort_reason


def test_anti_thrash_repeated_identical_calls_two_strikes() -> None:
    """Identical (tool, normalized_args) fires Strike 1 nudge then Strike 2 ABORTED_THRASH."""
    hook = AntiThrashHook(policy=AntiThrashPolicy())
    state = _make_state()

    call_a = ToolCall(id="1", name="read_file", arguments={"path": "x.py", "start_line": 1})
    call_a_reordered = ToolCall(
        id="2", name="read_file", arguments={"start_line": 1, "path": "x.py"}
    )
    call_a_third = ToolCall(id="3", name="read_file", arguments={"path": "x.py", "start_line": 1})
    ok = ToolResult(tool_call_id="1", name="read_file", output="1: code")

    d1 = hook.on_post_tool_use(state, call_a, ok)
    assert d1.abort_status is None and not d1.injected_messages

    d2 = hook.on_post_tool_use(state, call_a_reordered, ok)
    assert d2.abort_status is None
    assert len(d2.injected_messages) == 1
    assert "Strike 1/2" in d2.injected_messages[0].content
    assert "Repeated identical tool call" in d2.injected_messages[0].content
    assert state.metadata[ANTI_THRASH_METADATA_KEY]["strikes"] == 1

    d3 = hook.on_post_tool_use(state, call_a_third, ok)
    assert d3.abort_status == "ABORTED_THRASH"
    assert "strike 2/2" in d3.abort_reason.lower()


def test_anti_thrash_error_stagnation_and_recovery() -> None:
    """Consecutive errors trigger Strike 1; success resets streak; subsequent streak aborts."""
    hook = AntiThrashHook(policy=AntiThrashPolicy())
    state = _make_state()

    def run_sql(idx: int, sql: str, *, is_error: bool, output: str) -> object:
        tc = ToolCall(id=f"c{idx}", name="run_sql_readonly", arguments={"sql": sql})
        res = ToolResult(tool_call_id=f"c{idx}", name="run_sql_readonly", output=output, is_error=is_error)
        return hook.on_post_tool_use(state, tc, res)

    d1 = run_sql(1, "SELECT bad1", is_error=True, output="err 1")
    assert d1.abort_status is None and not d1.injected_messages

    # 2nd consecutive error -> Strike 1 nudge
    d2 = run_sql(2, "SELECT bad2", is_error=True, output="err 2")
    assert d2.abort_status is None
    assert len(d2.injected_messages) == 1
    assert "Error stagnation" in d2.injected_messages[0].content

    # Intervening success resets consecutive error streak, so 1 later error does NOT trip Strike 2.
    d3 = run_sql(3, "SELECT 1", is_error=False, output="[[1]]")
    assert d3.abort_status is None and not d3.injected_messages
    d4 = run_sql(4, "SELECT bad3", is_error=True, output="err 3")
    assert d4.abort_status is None and not d4.injected_messages

    # 2nd consecutive error in new streak -> Strike 2 -> ABORTED_THRASH
    d5 = run_sql(5, "SELECT bad4", is_error=True, output="err 4")
    assert d5.abort_status == "ABORTED_THRASH"
    assert "Error stagnation" in d5.abort_reason


def test_anti_thrash_file_oscillation_on_apply_patch() -> None:
    """Ping-ponging distinct patches on the same file trips Strike 1 then ABORTED_THRASH."""
    hook = AntiThrashHook(policy=AntiThrashPolicy())
    state = _make_state()

    for idx in range(1, 5):
        patch_text = (
            "--- a/spark_jobs/job.py\n"
            "+++ b/spark_jobs/job.py\n"
            f"@@ -1 +1 @@\n-v{idx - 1}\n+v{idx}\n"
        )
        tc = ToolCall(id=f"p{idx}", name="apply_patch", arguments={"patch": patch_text})
        res = ToolResult(
            tool_call_id=f"p{idx}",
            name="apply_patch",
            output=f"Applied patch to: spark_jobs/job.py (v{idx})",
            metadata={"patched_files": ["spark_jobs/job.py"]},
        )
        dec = hook.on_post_tool_use(state, tc, res)
        if idx < 3:
            assert dec.abort_status is None and not dec.injected_messages
        elif idx == 3:
            assert dec.abort_status is None
            assert len(dec.injected_messages) == 1
            assert "File edit oscillation" in dec.injected_messages[0].content
            assert "spark_jobs/job.py" in dec.injected_messages[0].content
        else:
            assert dec.abort_status == "ABORTED_THRASH"
            assert "File edit oscillation" in dec.abort_reason


def test_anti_thrash_healthy_varied_investigation_no_false_positives() -> None:
    """A normal varied investigation (including post-patch file re-read) never trips strikes."""
    hook = AntiThrashHook(policy=AntiThrashPolicy())
    state = _make_state()

    steps = [
        (
            ToolCall(id="1", name="read_file", arguments={"path": "spark_jobs/job.py", "start_line": 1, "end_line": 50}),
            ToolResult(tool_call_id="1", name="read_file", output="lines 1-50"),
        ),
        (
            ToolCall(id="2", name="read_file", arguments={"path": "spark_jobs/job.py", "start_line": 51, "end_line": 100}),
            ToolResult(tool_call_id="2", name="read_file", output="lines 51-100"),
        ),
        (
            ToolCall(id="3", name="grep_search", arguments={"pattern": "join"}),
            ToolResult(tool_call_id="3", name="grep_search", output="spark_jobs/job.py:12: join"),
        ),
        (
            ToolCall(id="4", name="run_sql_readonly", arguments={"sql": "SELECT COUNT(*) FROM fct_daily_gmv"}),
            ToolResult(tool_call_id="4", name="run_sql_readonly", output="[[7]]"),
        ),
        (
            ToolCall(id="5", name="apply_patch", arguments={"patch": "--- a/spark_jobs/job.py\n+++ b/spark_jobs/job.py\n"}),
            ToolResult(tool_call_id="5", name="apply_patch", output="Applied", metadata={"patched_files": ["spark_jobs/job.py"]}),
        ),
        (
            ToolCall(id="6", name="read_file", arguments={"path": "spark_jobs/job.py", "start_line": 1, "end_line": 50}),
            ToolResult(tool_call_id="6", name="read_file", output="updated lines 1-50"),
        ),
    ]

    for tc, res in steps:
        dec = hook.on_post_tool_use(state, tc, res)
        assert dec.abort_status is None
        assert not dec.injected_messages
    assert state.metadata[ANTI_THRASH_METADATA_KEY]["strikes"] == 0


def test_anti_thrash_allows_reread_after_failed_apply_patch() -> None:
    """Re-reading a target file after a failed (non-blocked) apply_patch resets its read signature."""
    hook = AntiThrashHook(policy=AntiThrashPolicy())
    state = _make_state()

    read_tc = ToolCall(id="r1", name="read_file", arguments={"path": "dbt_project/m.sql"})
    read_ok = ToolResult(tool_call_id="r1", name="read_file", output="SELECT 1")
    assert hook.on_post_tool_use(state, read_tc, read_ok).abort_status is None

    failed_patch_tc = ToolCall(
        id="p1",
        name="apply_patch",
        arguments={
            "patch": "--- dbt_project/m.sql\n+++ dbt_project/m.sql\n@@ -1 +1 @@\n-bad\n+good\n"
        },
    )
    failed_patch_res = ToolResult(
        tool_call_id="p1",
        name="apply_patch",
        output="git apply --check failed",
        is_error=True,
        blocked=False,
    )
    patch_dec = hook.on_post_tool_use(state, failed_patch_tc, failed_patch_res)
    assert patch_dec.abort_status is None and not patch_dec.injected_messages

    reread_tc = ToolCall(id="r2", name="read_file", arguments={"path": "dbt_project/m.sql"})
    reread_dec = hook.on_post_tool_use(state, reread_tc, read_ok)
    assert reread_dec.abort_status is None
    assert not reread_dec.injected_messages
    assert state.metadata[ANTI_THRASH_METADATA_KEY]["strikes"] == 0


def test_anti_thrash_failed_apply_patch_does_not_count_toward_file_oscillation() -> None:
    hook = AntiThrashHook(policy=AntiThrashPolicy())
    state = _make_state()
    target = "dbt_project/models/staging/stg_exchange_rates.sql"

    for idx in (1, 2, 3):
        tc = ToolCall(
            id=f"fail-{idx}",
            name="apply_patch",
            arguments={
                "patch": f"--- a/{target}\n+++ b/{target}\n@@ -1 +1 @@\n-old{idx}\n+new{idx}\n"
            },
        )
        res = ToolResult(
            tool_call_id=f"fail-{idx}",
            name="apply_patch",
            output=f"git apply --check failed:\nerror: corrupt patch at line {idx + 10}",
            is_error=True,
            blocked=False,
        )
        dec = hook.on_post_tool_use(state, tc, res)
        assert dec.abort_status is None
        assert not dec.injected_messages
        read_dec = hook.on_post_tool_use(
            state,
            ToolCall(id=f"r-{idx}", name="read_file", arguments={"path": target}),
            ToolResult(tool_call_id=f"r-{idx}", name="read_file", output="SELECT 1"),
        )
        assert read_dec.abort_status is None
        assert not read_dec.injected_messages
    assert state.metadata[ANTI_THRASH_METADATA_KEY]["recent_file_edits"] == []

    for edit_idx in (1, 2, 3):
        tc = ToolCall(
            id=f"ok-{edit_idx}",
            name="apply_patch",
            arguments={
                "patch": f"--- a/{target}\n+++ b/{target}\n@@ -1 +1 @@\n-v{edit_idx - 1}\n+v{edit_idx}\n"
            },
        )
        res = ToolResult(
            tool_call_id=f"ok-{edit_idx}",
            name="apply_patch",
            output=f"Applied patch to: {target}",
            metadata={"patched_files": [target]},
        )
        dec = hook.on_post_tool_use(state, tc, res)
        if edit_idx < 3:
            assert dec.abort_status is None
            assert not dec.injected_messages
            assert len(state.metadata[ANTI_THRASH_METADATA_KEY]["recent_file_edits"]) == edit_idx
        else:
            assert dec.abort_status is None
            assert len(dec.injected_messages) == 1
            assert f"File edit oscillation in recent steps for {target} (3x)" in dec.injected_messages[0].content


def test_e2e_harness_loop_compactor_spill_prefix_cache_and_wire_adapters(
    tmp_path: Path,
) -> None:
    """Full HarnessLoop + Compactor + AntiThrash spills large logs, preserves prefix cache, and stays wire-valid."""
    ws = tmp_path / "workspace"
    (ws / "logs").mkdir(parents=True)
    big_log = "\n".join(
        f"INFO line {idx:03d}: " + ("X" * 40) for idx in range(1, 161)
    )
    (ws / "logs" / "spark.log").write_text(big_log, encoding="utf-8")
    (ws / "notes.txt").write_text(
        "\n".join(f"note line {idx}: " + ("Y" * 100) for idx in range(1, 31)),
        encoding="utf-8",
    )

    registry = ToolRegistry(workspace_dir=ws)
    compactor = ContextCompactorHook(
        workspace_root=ws,
        limits=LimitsPolicy(
            max_turns=20,
            compactor_max_lines=120,
            compactor_max_chars=4000,
            compactor_fold_after_turns=10,
            compactor_fold_budget_ratio=0.65,
            compactor_pin_max_files=0,
        ),
        recent_turns_to_keep=2,
    )
    anti_thrash = AntiThrashHook(policy=AntiThrashPolicy())

    # Turn 1 reads logs/spark.log (161 lines -> spilled); Turn 2 reads the spilled file back;
    # Turns 3..12 perform varied non-repeating reads across notes.txt; Turn 13 concludes.
    responses: list[TurnResponse] = [
        TurnResponse(
            tool_calls=[
                ToolCall(
                    id="call_big",
                    name="read_file",
                    arguments={"path": "logs/spark.log", "start_line": 1, "end_line": 200},
                )
            ]
        ),
        TurnResponse(
            tool_calls=[
                ToolCall(
                    id="call_read_spill",
                    name="read_file",
                    arguments={
                        "path": ".scratch/run-e2e-compact/call_big.txt",
                        "start_line": 1,
                        "end_line": 40,
                    },
                )
            ]
        ),
    ]
    for idx in range(3, 13):
        responses.append(
            TurnResponse(
                tool_calls=[
                    ToolCall(
                        id=f"call_t{idx}",
                        name="read_file",
                        arguments={"path": "notes.txt", "start_line": idx, "end_line": idx + 10},
                    )
                ]
            )
        )
    responses.append(TurnResponse(content="RCA complete with spilled evidence."))

    model = FakeReplayModelAdapter(responses)
    loop = HarnessLoop(
        model_adapter=model,
        tool_registry=registry,
        hooks=HookPipeline(post_tool_hooks=[compactor, anti_thrash]),
        runs_dir=tmp_path / "runs",
    )
    incident = IncidentInput(
        incident_id="INC-200",
        title="Spark skew & context bloat",
        summary="Investigate large log output across 13 turns",
    )
    state = loop.run(incident, UserContext(role="de"), run_id="run-e2e-compact")

    assert state.status == "AWAITING_APPROVAL"
    assert state.turn == 13
    assert state.usage.cache_hit_rate > 0

    # Verify spill file exists untruncated and Turn 2 read_file read real content from it.
    spill_file = ws / ".scratch" / "run-e2e-compact" / "call_big.txt"
    assert spill_file.is_file()
    assert spill_file.read_text(encoding="utf-8") == (
        "# logs/spark.log (lines 1-160 of 160)\n"
        + "\n".join(f"{idx}: INFO line {idx:03d}: " + ("X" * 40) for idx in range(1, 161))
    )
    assert "INFO line 001" in state.messages[4].content or FOLDED_MARKER in state.messages[4].content

    # Verify static prompt, tools, and initial prefix messages stayed byte-identical across all 13 requests.
    first_req = model.recorded_requests[0]
    for req in model.recorded_requests:
        assert req.static_system_prompt == first_req.static_system_prompt
        assert req.tools == first_req.tools
        assert req.messages[0] == first_req.messages[0]
        if len(req.messages) > 1 and len(model.recorded_requests) > 1:
            assert req.messages[1] == model.recorded_requests[1].messages[1]

    # Verify Turn 11 compacted older messages (indices 0..17), and Turn 12's prefix stayed identical in Turn 13.
    req_turn_12 = model.recorded_requests[11]
    req_turn_13 = model.recorded_requests[12]
    assert req_turn_12.messages[2].content.startswith(FOLDED_MARKER)
    assert ".scratch/run-e2e-compact/call_big.txt" in req_turn_12.messages[2].content
    assert req_turn_12.messages[:18] == req_turn_13.messages[:18]
    assert req_turn_13.messages[18].content.startswith(FOLDED_MARKER)
    # Most recent 2 turns (turn 11 and turn 12) stayed completely intact in Turn 13.
    assert not req_turn_13.messages[-1].content.startswith(FOLDED_MARKER)
    assert not req_turn_13.messages[-3].content.startswith(FOLDED_MARKER)

    # Verify final compacted TurnRequest still serializes cleanly for all 3 real LLM wire adapters.
    anth_payload = AnthropicMessagesAdapter(
        ProviderConfig(api_protocol="anthropic_messages", model="claude-sonnet-4-20250514")
    ).build_payload(req_turn_13)
    chat_payload = OpenAIChatAdapter(
        ProviderConfig(api_protocol="openai_chat", model="gpt-4o")
    ).build_payload(req_turn_13)
    resp_payload = OpenAIResponsesAdapter(
        ProviderConfig(api_protocol="openai_responses", model="gpt-4.1")
    ).build_payload(req_turn_13)
    assert len(anth_payload["messages"]) > 0
    assert len(chat_payload["messages"]) > 0
    assert len(resp_payload["input"]) > 0


def test_e2e_harness_loop_budget_abort_and_anti_thrash_checkpoint_resume(
    tmp_path: Path,
) -> None:
    """End-to-end budget abort and 2-strike AntiThrash across CheckpointStore pause/resume."""
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "a.py").write_text("print('ok')\n", encoding="utf-8")
    subprocess.run(["git", "init", "-b", "main"], cwd=ws, check=True, capture_output=True)
    registry = ToolRegistry(workspace_dir=ws)
    incident = IncidentInput(incident_id="INC-300", title="Budget & Thrash", summary="Test aborts")

    # 1. Cost ceiling abort through HarnessLoop + ContextCompactorHook
    budget_compactor = ContextCompactorHook(
        workspace_root=ws,
        limits=LimitsPolicy(max_cost_usd=0.50, max_turns=20),
    )
    budget_model = FakeReplayModelAdapter(
        [
            TurnResponse(
                tool_calls=[ToolCall(id="b1", name="read_file", arguments={"path": "a.py"})],
                usage=UsageMetrics(input_tokens=100, output_tokens=20, cost_usd=0.25),
            ),
            TurnResponse(
                tool_calls=[ToolCall(id="b2", name="grep_search", arguments={"pattern": "ok"})],
                usage=UsageMetrics(input_tokens=100, output_tokens=20, cost_usd=0.25),
            ),
            TurnResponse(content="Should not reach turn 3"),
        ]
    )
    budget_loop = HarnessLoop(
        model_adapter=budget_model,
        tool_registry=registry,
        hooks=HookPipeline(post_tool_hooks=[budget_compactor]),
        runs_dir=tmp_path / "runs_budget",
    )
    budget_state = budget_loop.run(incident, UserContext(role="de"), run_id="run-budget")
    assert budget_state.status == "ABORTED_BUDGET"
    assert budget_state.turn == 2
    assert len(budget_model.recorded_requests) == 2

    # 2. AntiThrash Strike 1 -> max_turns pause -> resume with fresh AntiThrashHook -> Strike 2 ABORTED_THRASH
    runs_dir = tmp_path / "runs_thrash"
    thrash_model_1 = FakeReplayModelAdapter(
        [
            TurnResponse(
                tool_calls=[ToolCall(id="t1", name="grep_search", arguments={"pattern": "ok"})]
            ),
            TurnResponse(
                tool_calls=[ToolCall(id="t2", name="grep_search", arguments={"pattern": "ok"})]
            ),
        ]
    )
    loop_1 = HarnessLoop(
        model_adapter=thrash_model_1,
        tool_registry=registry,
        hooks=HookPipeline(post_tool_hooks=[AntiThrashHook(policy=AntiThrashPolicy())]),
        runs_dir=runs_dir,
    )
    paused = loop_1.run(incident, UserContext(role="de"), run_id="run-thrash-resume", max_turns=2)
    assert paused.status == "ABORTED_BUDGET"
    assert paused.metadata[ANTI_THRASH_METADATA_KEY]["strikes"] == 1
    assert any(
        m.role == "user" and "ANTI-THRASH WARNING" in m.content for m in paused.messages
    )

    # Fresh HarnessLoop + fresh AntiThrashHook instance resumes from CheckpointStore
    thrash_model_2 = FakeReplayModelAdapter(
        [
            TurnResponse(
                tool_calls=[ToolCall(id="t3", name="grep_search", arguments={"pattern": "ok"})]
            )
        ]
    )
    loop_2 = HarnessLoop(
        model_adapter=thrash_model_2,
        tool_registry=registry,
        hooks=HookPipeline(post_tool_hooks=[AntiThrashHook(policy=AntiThrashPolicy())]),
        runs_dir=runs_dir,
    )
    resumed = loop_2.resume("run-thrash-resume", extra_turns=3)
    assert resumed.status == "ABORTED_THRASH"
    assert resumed.metadata[ANTI_THRASH_METADATA_KEY]["strikes"] == 2
    assert "strike 2/2" in resumed.metadata["abort_reason"].lower()


def test_default_policy_loading_and_started_at_metadata_formats(tmp_path: Path) -> None:
    """Hooks load default policies from configs/policies.yaml and parse metadata started_at."""
    policies = load_policies()
    default_compactor = ContextCompactorHook(workspace_root=tmp_path)
    default_thrash = AntiThrashHook()
    assert default_compactor.limits == policies.limits
    assert default_thrash.policy == policies.anti_thrash

    policy_compactor = ContextCompactorHook(workspace_root=tmp_path, policies=policies)
    policy_thrash = AntiThrashHook(policies=policies)
    assert policy_compactor.limits == policies.limits
    assert policy_thrash.policy == policies.anti_thrash

    # Verify ISO timestamp string in state.metadata["started_at"] triggers wall-clock ceiling.
    state = _make_state(turn=1)
    state.metadata["started_at"] = (datetime.now(UTC) - timedelta(seconds=350)).isoformat()
    dec = default_compactor.on_post_tool_use(
        state,
        ToolCall(id="w1", name="read_file", arguments={"path": "a.py"}),
        ToolResult(tool_call_id="w1", name="read_file", output="ok"),
    )
    assert dec.abort_status == "ABORTED_BUDGET"


def test_anti_thrash_simultaneous_signals_count_single_strike_and_e2e_patch_oscillation(
    tmp_path: Path,
) -> None:
    """Multiple signals on one call count as 1 strike; real apply_patch churn aborts via HarnessLoop."""
    # 1. Identical call + consecutive error on the same step still gives Strike 1 nudge first.
    hook = AntiThrashHook(policy=AntiThrashPolicy())
    state = _make_state()
    tc = ToolCall(id="e1", name="run_sql_readonly", arguments={"sql": "SELECT bad"})
    err = ToolResult(tool_call_id="e1", name="run_sql_readonly", output="syntax err", is_error=True)
    assert hook.on_post_tool_use(state, tc, err).abort_status is None
    strike_one = hook.on_post_tool_use(state, tc, err)
    assert strike_one.abort_status is None
    assert len(strike_one.injected_messages) == 1
    assert state.metadata[ANTI_THRASH_METADATA_KEY]["strikes"] == 1

    # 2. Full HarnessLoop + real ToolRegistry apply_patch oscillation on the same file
    ws = tmp_path / "patch_ws"
    (ws / "spark_jobs").mkdir(parents=True)
    (ws / "spark_jobs" / "job.py").write_text("line1\nval = 0\nline3\n", encoding="utf-8")
    subprocess.run(["git", "init", "-b", "main"], cwd=ws, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "test"], cwd=ws, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@e.com"], cwd=ws, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=ws, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=ws, check=True, capture_output=True)

    patches = [
        f"--- a/spark_jobs/job.py\n+++ b/spark_jobs/job.py\n@@ -1,3 +1,3 @@\n line1\n-val = {i}\n+val = {i + 1}\n line3\n"
        for i in range(4)
    ]
    model = FakeReplayModelAdapter(
        [
            TurnResponse(
                tool_calls=[
                    ToolCall(id=f"patch_{i}", name="apply_patch", arguments={"patch": patch})
                ]
            )
            for i, patch in enumerate(patches)
        ]
    )
    loop = HarnessLoop(
        model_adapter=model,
        tool_registry=ToolRegistry(workspace_dir=ws),
        hooks=HookPipeline(post_tool_hooks=[AntiThrashHook()]),
        runs_dir=tmp_path / "runs_patch",
    )
    final_state = loop.run(
        IncidentInput(incident_id="INC-400", title="Patch churn", summary="Oscillation test"),
        UserContext(role="de"),
        run_id="run-patch-osc",
    )
    assert final_state.status == "ABORTED_THRASH"
    assert final_state.turn == 4
    assert "File edit oscillation" in final_state.metadata["abort_reason"]
    assert final_state.metadata[ANTI_THRASH_METADATA_KEY]["strikes"] == 2


def test_compactor_spill_preserves_middle_error_lines(tmp_path: Path) -> None:
    """Spilled oversized logs retain middle ERROR/Traceback lines inside the summary stub."""
    ws = tmp_path / "workspace"
    ws.mkdir()
    compactor = ContextCompactorHook(workspace_root=ws)
    state = _make_state(run_id="run-spill-err", turn=1)

    log_lines = [f"2026-01-01 INFO step={i} ok" for i in range(1, 221)]
    log_lines[104] = "Traceback (most recent call last):"
    log_lines[105] = "ERROR: java.lang.OutOfMemoryError: Java heap space"
    log_lines[106] = "Caused by: executor container killed beyond 384m"
    raw_log = "\n".join(log_lines)

    dec = compactor.on_post_tool_use(
        state,
        ToolCall(id="call_oom", name="read_file", arguments={"path": "logs/spark.log"}),
        ToolResult(tool_call_id="call_oom", name="read_file", output=raw_log, is_error=True),
    )
    assert dec.action == "modify"
    assert dec.modified_output is not None
    assert ".scratch/run-spill-err/call_oom.txt" in dec.modified_output
    assert "KEY ERROR LINES" in dec.modified_output
    assert "Traceback (most recent call last):" in dec.modified_output
    assert "java.lang.OutOfMemoryError: Java heap space" in dec.modified_output
    assert "Caused by: executor container killed beyond 384m" in dec.modified_output
    assert len(dec.modified_output) <= compactor.limits.compactor_max_chars
    assert len(dec.modified_output.splitlines()) <= compactor.limits.compactor_max_lines
    assert (ws / ".scratch" / "run-spill-err" / "call_oom.txt").read_text(encoding="utf-8") == raw_log


def test_anti_thrash_error_stagnation_resets_and_caps_parallel_turn_at_one_strike(
    tmp_path: Path,
) -> None:
    """Error stagnation resets after Strike 1 and parallel calls in one turn emit at most 1 strike."""
    # 1. Direct sequence: 2 errors -> Strike 1, 1 more error -> grace window, 2nd more -> Strike 2.
    hook = AntiThrashHook(policy=AntiThrashPolicy())
    state = _make_state()

    def _err(idx: int) -> object:
        tc = ToolCall(id=f"e{idx}", name="run_sql_readonly", arguments={"sql": f"SELECT bad{idx}"})
        res = ToolResult(
            tool_call_id=f"e{idx}", name="run_sql_readonly", output=f"err {idx}", is_error=True
        )
        return hook.on_post_tool_use(state, tc, res)

    assert _err(1).abort_status is None
    strike1 = _err(2)
    assert strike1.abort_status is None and len(strike1.injected_messages) == 1
    assert state.metadata[ANTI_THRASH_METADATA_KEY]["strikes"] == 1
    # Must NOT immediately abort on the single next error without a second stagnation streak.
    grace = _err(3)
    assert grace.abort_status is None and not grace.injected_messages
    assert _err(4).abort_status == "ABORTED_THRASH"

    # 2. HarnessLoop parallel batch: 3 failing tool calls in Turn 1 emit only 1 strike so the LLM
    # receives the Strike 1 warning before Turn 2 runs.
    ws = tmp_path / "parallel_ws"
    ws.mkdir()
    model = FakeReplayModelAdapter(
        [
            TurnResponse(
                tool_calls=[
                    ToolCall(id="p1", name="read_file", arguments={"path": "missing_1.sql"}),
                    ToolCall(id="p2", name="read_file", arguments={"path": "missing_2.sql"}),
                    ToolCall(id="p3", name="read_file", arguments={"path": "missing_3.sql"}),
                ]
            ),
            TurnResponse(
                tool_calls=[
                    ToolCall(id="p4", name="read_file", arguments={"path": "missing_4.sql"}),
                    ToolCall(id="p5", name="read_file", arguments={"path": "missing_5.sql"}),
                ]
            ),
        ]
    )
    loop = HarnessLoop(
        model_adapter=model,
        tool_registry=ToolRegistry(workspace_dir=ws),
        hooks=HookPipeline(post_tool_hooks=[AntiThrashHook(policy=AntiThrashPolicy())]),
        runs_dir=tmp_path / "runs_parallel",
    )
    final_state = loop.run(
        IncidentInput(incident_id="INC-500", title="Parallel errors", summary="Single strike/turn"),
        UserContext(role="de"),
        run_id="run-parallel-strike",
        max_turns=5,
    )
    assert len(model.recorded_requests) == 2
    assert any(
        m.role == "user" and "Strike 1/2" in m.content
        for m in model.recorded_requests[1].messages
    )
    assert final_state.status == "ABORTED_THRASH"
    assert final_state.turn == 2
    assert final_state.metadata[ANTI_THRASH_METADATA_KEY]["strikes"] == 2


def test_compactor_fold_invalidates_read_file_signatures_preserving_strikes(
    tmp_path: Path,
) -> None:
    """Folding older read_file outputs clears repeat tracking while preserving accumulated strikes."""
    ws = tmp_path / "fold_read_ws"
    ws.mkdir()
    (ws / "a.sql").write_text("SELECT 1 AS a;\n", encoding="utf-8")
    for idx in range(1, 13):
        (ws / f"other_{idx}.txt").write_text(f"note {idx} " + ("x" * 200), encoding="utf-8")

    compactor = ContextCompactorHook(
        workspace_root=ws,
        limits=LimitsPolicy(
            max_turns=20,
            compactor_max_lines=120,
            compactor_max_chars=4000,
            compactor_fold_after_turns=10,
            compactor_fold_budget_ratio=0.65,
            compactor_pin_max_files=0,
        ),
        recent_turns_to_keep=2,
    )
    responses: list[TurnResponse] = [
        # Turn 1 reads a.sql
        TurnResponse(
            tool_calls=[ToolCall(id="r_a1", name="read_file", arguments={"path": "a.sql"})]
        ),
        # Turns 2-3 earn Strike 1 via repeated grep_search (not a.sql).
        TurnResponse(
            tool_calls=[ToolCall(id="g1", name="grep_search", arguments={"pattern": "note 1"})]
        ),
        TurnResponse(
            tool_calls=[ToolCall(id="g2", name="grep_search", arguments={"pattern": "note 1"})]
        ),
    ]
    # Turns 4-11 push Turn 1's read_file("a.sql") past the fold window.
    for idx in range(4, 12):
        responses.append(
            TurnResponse(
                tool_calls=[
                    ToolCall(id=f"o{idx}", name="read_file", arguments={"path": f"other_{idx}.txt"})
                ]
            )
        )
    # Turn 12 re-reads a.sql (must NOT strike because Turn 1's output was folded).
    responses.append(
        TurnResponse(
            tool_calls=[ToolCall(id="r_a2", name="read_file", arguments={"path": "a.sql"})]
        )
    )
    # Turn 13 re-reads a.sql immediately while Turn 12 is still intact (MUST strike 2 -> abort).
    responses.append(
        TurnResponse(
            tool_calls=[ToolCall(id="r_a3", name="read_file", arguments={"path": "a.sql"})]
        )
    )

    model = FakeReplayModelAdapter(responses)
    loop = HarnessLoop(
        model_adapter=model,
        tool_registry=ToolRegistry(workspace_dir=ws),
        hooks=HookPipeline(post_tool_hooks=[compactor, AntiThrashHook(policy=AntiThrashPolicy())]),
        runs_dir=tmp_path / "runs_fold_read",
    )
    final_state = loop.run(
        IncidentInput(incident_id="INC-501", title="Fold read", summary="Invalidate folded reads"),
        UserContext(role="de"),
        run_id="run-fold-read",
    )
    assert final_state.status == "ABORTED_THRASH"
    assert final_state.turn == 13
    assert final_state.metadata[ANTI_THRASH_METADATA_KEY]["strikes"] == 2
    assert "Repeated identical tool call 'read_file'" in final_state.metadata["abort_reason"]


def test_compactor_fold_decrements_unfolded_read_and_invalidates_empty_path(
    tmp_path: Path,
) -> None:
    """Folding an older read_file decrements counts without wiping newer reads or empty paths."""
    ws = tmp_path / "fold_dec_ws"
    ws.mkdir()
    (ws / "a.sql").write_text("SELECT 1 AS a;\n", encoding="utf-8")
    for idx in range(2, 12):
        (ws / f"other_{idx}.txt").write_text(f"note {idx}", encoding="utf-8")

    limits = LimitsPolicy(
        max_turns=20,
        compactor_max_lines=120,
        compactor_max_chars=4000,
        compactor_fold_after_turns=10,
        compactor_fold_budget_ratio=0.65,
    )

    # 1. Folding Turn 1's a.sql decrements count 2 -> 1 while Turn 10's a.sql remains unfolded.
    responses_unfolded = (
        [
            TurnResponse(
                tool_calls=[ToolCall(id="r1", name="read_file", arguments={"path": "a.sql"})]
            )
        ]
        + [
            TurnResponse(
                tool_calls=[
                    ToolCall(id=f"o{idx}", name="read_file", arguments={"path": f"other_{idx}.txt"})
                ]
            )
            for idx in range(2, 10)
        ]
        + [
            TurnResponse(
                tool_calls=[ToolCall(id="r10", name="read_file", arguments={"path": "a.sql"})]
            ),
            TurnResponse(
                tool_calls=[
                    ToolCall(id="o11", name="read_file", arguments={"path": "other_11.txt"})
                ]
            ),
            TurnResponse(
                tool_calls=[ToolCall(id="r12", name="read_file", arguments={"path": "a.sql"})]
            ),
            TurnResponse(content="Done"),
        ]
    )
    st_unfolded = HarnessLoop(
        model_adapter=FakeReplayModelAdapter(responses_unfolded),
        tool_registry=ToolRegistry(workspace_dir=ws),
        hooks=HookPipeline(
            post_tool_hooks=[
                ContextCompactorHook(workspace_root=ws, limits=limits, recent_turns_to_keep=2),
                AntiThrashHook(policy=AntiThrashPolicy()),
            ]
        ),
        runs_dir=tmp_path / "runs_unfolded",
    ).run(
        IncidentInput(incident_id="INC-DEC", title="Unfolded read", summary="Decrement only"),
        UserContext(role="de"),
        run_id="run-dec",
    )
    r10_msg = next(m for m in st_unfolded.messages if m.role == "tool" and m.tool_call_id == "r10")
    assert not r10_msg.content.startswith(FOLDED_MARKER)
    assert st_unfolded.status == "ABORTED_THRASH"
    assert st_unfolded.turn == 12
    assert st_unfolded.metadata[ANTI_THRASH_METADATA_KEY]["strikes"] == 2

    # 2. Folding empty-path read_file decrements call_counts even though read_sig_targets omits it.
    responses_empty = (
        [
            TurnResponse(
                tool_calls=[ToolCall(id="e1", name="read_file", arguments={"path": ""})]
            )
        ]
        + [
            TurnResponse(
                tool_calls=[
                    ToolCall(id=f"o{idx}", name="read_file", arguments={"path": f"other_{idx}.txt"})
                ]
            )
            for idx in range(2, 12)
        ]
        + [
            TurnResponse(
                tool_calls=[ToolCall(id="e2", name="read_file", arguments={"path": ""})]
            ),
            TurnResponse(content="Done"),
        ]
    )
    st_empty = HarnessLoop(
        model_adapter=FakeReplayModelAdapter(responses_empty),
        tool_registry=ToolRegistry(workspace_dir=ws),
        hooks=HookPipeline(
            post_tool_hooks=[
                ContextCompactorHook(workspace_root=ws, limits=limits, recent_turns_to_keep=2),
                AntiThrashHook(policy=AntiThrashPolicy()),
            ]
        ),
        runs_dir=tmp_path / "runs_empty_path",
    ).run(
        IncidentInput(incident_id="INC-EMPTY", title="Empty path", summary="Clear empty path"),
        UserContext(role="de"),
        run_id="run-empty-path",
    )
    assert st_empty.messages[2].content.startswith(FOLDED_MARKER)
    assert st_empty.metadata[ANTI_THRASH_METADATA_KEY]["strikes"] == 0

    # 3. A read_file already invalidated by an intervening apply_patch is not double-decremented
    # when later folded while a newer identical read remains unfolded.
    patch_a = "--- a/a.sql\n+++ a/a.sql\n@@ -1 +1 @@\n-SELECT 1 AS a;\n+SELECT 2 AS a;\n"
    responses_patched = (
        [
            TurnResponse(
                tool_calls=[ToolCall(id="rp1", name="read_file", arguments={"path": "a.sql"})]
            ),
            TurnResponse(
                tool_calls=[ToolCall(id="pa2", name="apply_patch", arguments={"patch": patch_a})]
            ),
        ]
        + [
            TurnResponse(
                tool_calls=[
                    ToolCall(id=f"op{idx}", name="read_file", arguments={"path": f"other_{idx}.txt"})
                ]
            )
            for idx in range(3, 10)
        ]
        + [
            TurnResponse(
                tool_calls=[ToolCall(id="rp10", name="read_file", arguments={"path": "a.sql"})]
            ),
            TurnResponse(
                tool_calls=[
                    ToolCall(id="op11", name="read_file", arguments={"path": "other_11.txt"})
                ]
            ),
            TurnResponse(
                tool_calls=[ToolCall(id="rp12", name="read_file", arguments={"path": "a.sql"})]
            ),
            TurnResponse(content="Done"),
        ]
    )
    st_patched = HarnessLoop(
        model_adapter=FakeReplayModelAdapter(responses_patched),
        tool_registry=ToolRegistry(workspace_dir=ws),
        hooks=HookPipeline(
            post_tool_hooks=[
                ContextCompactorHook(workspace_root=ws, limits=limits, recent_turns_to_keep=2),
                AntiThrashHook(policy=AntiThrashPolicy()),
            ]
        ),
        runs_dir=tmp_path / "runs_patched_fold",
    ).run(
        IncidentInput(incident_id="INC-PATCH-DEC", title="Patched fold", summary="No double dec"),
        UserContext(role="de", resolution_mode="diagnosis_only"),
        run_id="run-patched-fold",
    )
    rp10_msg = next(m for m in st_patched.messages if m.role == "tool" and m.tool_call_id == "rp10")
    assert not rp10_msg.content.startswith(FOLDED_MARKER)
    assert st_patched.metadata[ANTI_THRASH_METADATA_KEY]["strikes"] == 1
    assert st_patched.metadata[ANTI_THRASH_METADATA_KEY]["call_counts"]['read_file:{"path":"a.sql"}'] == 2


def test_compactor_fold_pairs_reused_duplicate_and_empty_tool_call_ids(
    tmp_path: Path,
) -> None:
    """Fold invalidation matches per assistant turn for reused, duplicate, and empty call IDs."""
    ws = tmp_path / "fold_ids_ws"
    ws.mkdir()
    (ws / "a.sql").write_text("SELECT 1 AS a;\n", encoding="utf-8")
    (ws / "b.sql").write_text("SELECT 2 AS b;\n", encoding="utf-8")
    for idx in range(2, 13):
        (ws / f"other_{idx}.txt").write_text(f"note {idx} " + ("x" * 200), encoding="utf-8")

    limits = LimitsPolicy(
        max_turns=20,
        compactor_max_lines=120,
        compactor_max_chars=4000,
        compactor_fold_after_turns=10,
        compactor_fold_budget_ratio=0.65,
        compactor_pin_max_files=0,
    )

    def _run_case(run_id: str, responses: list[TurnResponse]) -> RunState:
        return HarnessLoop(
            model_adapter=FakeReplayModelAdapter(responses),
            tool_registry=ToolRegistry(workspace_dir=ws),
            hooks=HookPipeline(
                post_tool_hooks=[
                    ContextCompactorHook(workspace_root=ws, limits=limits, recent_turns_to_keep=2),
                    AntiThrashHook(policy=AntiThrashPolicy()),
                ]
            ),
            runs_dir=tmp_path / f"runs_{run_id}",
        ).run(
            IncidentInput(incident_id=run_id, title="ID pairing", summary=run_id),
            UserContext(role="de"),
            run_id=run_id,
        )

    # Reused ID across read_file (Turn 1) and grep_search (Turn 5).
    reused_responses = [
        TurnResponse(tool_calls=[ToolCall(id="tc-0", name="read_file", arguments={"path": "a.sql"})]),
        TurnResponse(
            tool_calls=[ToolCall(id="u2", name="read_file", arguments={"path": "other_2.txt"})]
        ),
        TurnResponse(
            tool_calls=[ToolCall(id="u3", name="read_file", arguments={"path": "other_3.txt"})]
        ),
        TurnResponse(
            tool_calls=[ToolCall(id="u4", name="read_file", arguments={"path": "other_4.txt"})]
        ),
        TurnResponse(
            tool_calls=[ToolCall(id="tc-0", name="grep_search", arguments={"pattern": "note 2"})]
        ),
    ] + [
        TurnResponse(
            tool_calls=[
                ToolCall(id=f"u{idx}", name="read_file", arguments={"path": f"other_{idx}.txt"})
            ]
        )
        for idx in range(6, 12)
    ] + [
        TurnResponse(tool_calls=[ToolCall(id="tc-0", name="read_file", arguments={"path": "a.sql"})]),
        TurnResponse(content="Done"),
    ]
    st_reused = _run_case("reused", reused_responses)
    assert st_reused.messages[2].content.startswith(FOLDED_MARKER)
    assert st_reused.metadata[ANTI_THRASH_METADATA_KEY]["strikes"] == 0

    # Same-turn duplicate IDs across two distinct read_file calls.
    dup_responses = [
        TurnResponse(
            tool_calls=[
                ToolCall(id="dup", name="read_file", arguments={"path": "a.sql"}),
                ToolCall(id="dup", name="read_file", arguments={"path": "b.sql"}),
            ]
        )
    ] + [
        TurnResponse(
            tool_calls=[
                ToolCall(id=f"d{idx}", name="read_file", arguments={"path": f"other_{idx}.txt"})
            ]
        )
        for idx in range(2, 12)
    ] + [
        TurnResponse(tool_calls=[ToolCall(id="r-a", name="read_file", arguments={"path": "a.sql"})]),
        TurnResponse(tool_calls=[ToolCall(id="r-b", name="read_file", arguments={"path": "b.sql"})]),
        TurnResponse(content="Done"),
    ]
    st_dup = _run_case("dup", dup_responses)
    assert st_dup.messages[2].content.startswith(FOLDED_MARKER)
    assert st_dup.messages[3].content.startswith(FOLDED_MARKER)
    assert st_dup.metadata[ANTI_THRASH_METADATA_KEY]["strikes"] == 0

    # Empty tool_call_id="".
    empty_id_responses = [
        TurnResponse(tool_calls=[ToolCall(id="", name="read_file", arguments={"path": "a.sql"})])
    ] + [
        TurnResponse(
            tool_calls=[
                ToolCall(id=f"u{idx}", name="read_file", arguments={"path": f"other_{idx}.txt"})
            ]
        )
        for idx in range(2, 12)
    ] + [
        TurnResponse(tool_calls=[ToolCall(id="", name="read_file", arguments={"path": "a.sql"})]),
        TurnResponse(content="Done"),
    ]
    st_empty_id = _run_case("empty_id", empty_id_responses)
    assert st_empty_id.messages[2].content.startswith(FOLDED_MARKER)
    assert st_empty_id.metadata[ANTI_THRASH_METADATA_KEY]["strikes"] == 0


def test_anti_thrash_non_error_strike_preserves_error_streak_in_same_batch(
    tmp_path: Path,
) -> None:
    """A repeat-call Strike 1 does not swallow errors occurring later in the same tool batch."""
    ws = tmp_path / "mixed_strike_ws"
    ws.mkdir()
    (ws / "a.sql").write_text("SELECT 1;\n", encoding="utf-8")

    model = FakeReplayModelAdapter(
        [
            TurnResponse(
                tool_calls=[
                    ToolCall(id="r1", name="read_file", arguments={"path": "a.sql"}),
                    ToolCall(id="r2", name="read_file", arguments={"path": "a.sql"}),
                    ToolCall(id="m1", name="read_file", arguments={"path": "missing_1.sql"}),
                ]
            ),
            TurnResponse(
                tool_calls=[
                    ToolCall(id="m2", name="read_file", arguments={"path": "missing_2.sql"}),
                ]
            ),
            TurnResponse(content="Done"),
        ]
    )
    final_state = HarnessLoop(
        model_adapter=model,
        tool_registry=ToolRegistry(workspace_dir=ws),
        hooks=HookPipeline(post_tool_hooks=[AntiThrashHook(policy=AntiThrashPolicy())]),
        runs_dir=tmp_path / "runs_mixed_strike",
    ).run(
        IncidentInput(incident_id="INC-MIX", title="Mixed batch", summary="Keep error streak"),
        UserContext(role="de"),
        run_id="run-mixed-strike",
    )
    assert final_state.status == "ABORTED_THRASH"
    assert final_state.turn == 2
    assert final_state.metadata[ANTI_THRASH_METADATA_KEY]["strikes"] == 2
    assert "Error stagnation" in final_state.metadata["abort_reason"]


def test_read_file_can_inspect_a_spill_without_creating_another(tmp_path: Path) -> None:
    registry = ToolRegistry(workspace_dir=tmp_path)
    compactor = ContextCompactorHook(workspace_root=tmp_path)
    state = _make_state(run_id="run-1")
    (tmp_path / ".scratch").mkdir()
    (tmp_path / "big.log").write_text(("payload" * 6 + "\n") * 150, encoding="utf-8")

    source = ToolCall(id="big", name="read_file", arguments={"path": ".scratch/../big.log"})
    spill = compactor.on_post_tool_use(state, source, registry.execute(source))
    assert spill.action == "modify"
    path = ".scratch/run-1/big.txt"
    assert path in spill.modified_output
    read = ToolCall(id="inspect", name="read_file", arguments={"path": path})
    result = registry.execute(read)
    assert not result.is_error
    assert len(result.output.splitlines()) > compactor.limits.compactor_max_lines
    assert len(result.output) > compactor.limits.compactor_max_chars
    decision = compactor.on_post_tool_use(state, read, result)
    assert decision.action == "allow"
    assert decision.modified_output is None
    assert state.metadata["spilled_files"] == [path]
    assert list((tmp_path / ".scratch").rglob("*.txt")) == [tmp_path / path]


@pytest.mark.parametrize(
    "path", [".", ".scratch/..", "sub/../.scratch", ".scratch/run", ".scratch/run/call.txt"]
)
def test_grep_search_only_visits_scratch_when_explicit(tmp_path: Path, path: str) -> None:
    spill = tmp_path / ".scratch/run/call.txt"
    spill.parent.mkdir(parents=True)
    spill.write_text("needle in spill", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "app.py").write_text("needle in workspace", encoding="utf-8")
    registry = ToolRegistry(workspace_dir=tmp_path)
    call = ToolCall(id="g", name="grep_search", arguments={"pattern": "needle", "path": path})
    result = registry.execute(call)
    assert not result.is_error
    if path in (".", ".scratch/.."):
        assert result.output == "app.py:1: needle in workspace"
    elif path == "sub/../.scratch":
        assert result.output == "No matches found."
    else:
        assert result.output == ".scratch/run/call.txt:1: needle in spill"


@pytest.mark.skipif(sys.platform == "win32", reason="Directory symlink fixture")
def test_grep_alias_does_not_opt_into_scratch(tmp_path: Path) -> None:
    scratch = tmp_path / ".scratch"
    scratch.mkdir()
    (scratch / "spill.txt").write_text("needle in spill", encoding="utf-8")
    (tmp_path / "alias").symlink_to(scratch, target_is_directory=True)
    call = ToolCall(id="g", name="grep_search", arguments={"pattern": "needle", "path": "alias"})
    result = ToolRegistry(workspace_dir=tmp_path).execute(call)
    assert result.output == "No matches found."


@pytest.mark.parametrize(
    ("tool", "content", "expected"),
    [
        (
            "run_sql_readonly",
            json.dumps(
                {
                    "sql": "SELECT order_date, total_gmv\nFROM fct_daily_gmv",
                    "columns": ["order_date", "total_gmv"],
                    "rows": [["2026-01-01", 1234.5], ["2026-01-02", 999.0]],
                    "row_count": 2,
                },
                indent=2,
            ),
            ["SELECT order_date", "rows=2", "order_date,total_gmv", '["2026-01-01",1234.5]'],
        ),
        (
            "query_lineage",
            json.dumps(
                {
                    "root": "fct_daily_gmv",
                    "direction": "upstream",
                    "nodes": {"raw_orders": {}, "silver_orders": {}, "fct_daily_gmv": {}},
                    "edges": [{"source": "raw_orders"}, {"source": "silver_orders"}],
                },
                indent=2,
            ),
            ["fct_daily_gmv", "upstream", "nodes=3", "raw_orders", "edges=2"],
        ),
        ("run_sql_readonly", '[\n  {"id": 1, "status": "ok"}\n]', ['"status":"ok"']),
        ("run_sql_readonly", '{\n  "sql": "SELECT 1",\n', ["SELECT 1"]),
        ("run_sql_readonly", '{"rows":[[' + "9" * 4305 + "]]}", ["rows"]),
        ("query_lineage", "[" * 10005 + "]" * 10005, ["["]),
        ("run_sql_readonly", '{"columns":' + "[" * 980 + "1" + "]" * 980 + "}", ["["]),
    ],
    ids=["sql", "lineage", "list", "truncated", "large-int", "deep", "deep-columns"],
)
def test_fold_keeps_a_bounded_one_line_preview(
    tmp_path: Path, tool: str, content: str, expected: list[str]
) -> None:
    old = ToolCall(id="old", name=tool)
    recent = ToolCall(id="recent", name="read_file", arguments={"path": "a.sql"})
    state = _make_state(
        turn=11,
        messages=[
            Message(role="assistant", tool_calls=[old]),
            Message(role="tool", tool_call_id="old", tool_name=tool, content=content),
            Message(role="assistant", tool_calls=[recent]),
            Message(role="tool", tool_call_id="recent", tool_name="read_file", content="recent"),
        ],
    )
    hook = ContextCompactorHook(workspace_root=tmp_path, recent_turns_to_keep=1)
    hook.on_post_tool_use(
        state, recent, ToolResult(tool_call_id="recent", name="read_file", output="recent")
    )
    preview = state.messages[1].content
    assert preview.startswith(FOLDED_MARKER)
    assert "\n" not in preview and len(preview) <= 200
    assert all(part in preview for part in expected), preview
    assert state.messages[3].content == "recent"


@pytest.mark.parametrize("ceiling", ["Turn ceiling", "Cost ceiling", "Wall-clock budget"])
def test_turn_20_finishes_its_batch_unless_a_hard_budget_trips(
    tmp_path: Path, ceiling: str
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    source = ws / "a.sql"
    source.write_text("SELECT 1;\n", encoding="utf-8")
    patch = "--- a/a.sql\n+++ b/a.sql\n@@ -1 +1 @@\n-SELECT 1;\n+SELECT 2;\n"
    limits = load_policies().limits
    start = datetime(2026, 1, 1, tzinfo=UTC)
    end = start + timedelta(seconds=limits.max_wall_clock_seconds)
    clock = iter([start] * 20 + [end if ceiling == "Wall-clock budget" else start] * 2)
    compactor = ContextCompactorHook(workspace_root=ws, limits=limits, now_fn=clock.__next__)
    batch = TurnResponse(
        tool_calls=[
            ToolCall(id="dup", name="grep_search", arguments={"pattern": "SELECT"}),
            ToolCall(id="dup", name="read_file", arguments={"path": "a.sql"}),
            ToolCall(id="", name="apply_patch", arguments={"patch": patch}),
        ],
        usage=UsageMetrics(
            input_tokens=1, cost_usd=limits.max_cost_usd if ceiling == "Cost ceiling" else 0
        ),
    )
    previous = [
        TurnResponse(
            tool_calls=[ToolCall(id=str(i), name="grep_search", arguments={"pattern": str(i)})]
        )
        for i in range(1, 20)
    ]
    model = FakeReplayModelAdapter([*previous, batch])
    state = HarnessLoop(
        model_adapter=model,
        tool_registry=ToolRegistry(workspace_dir=ws),
        hooks=HookPipeline(post_tool_hooks=[compactor, AntiThrashHook()]),
        runs_dir=tmp_path / "runs",
    ).run(
        IncidentInput(incident_id="INC-20", title="Last batch", summary="Apply the patch"),
        UserContext(role="de"),
        max_turns=20,
    )
    assert state.status == "ABORTED_BUDGET"
    assert state.turn == len(model.recorded_requests) == 20
    assert ceiling in state.metadata["abort_reason"]
    assert "SELECT 1" in state.messages[-3].content
    if ceiling == "Turn ceiling":
        assert state.patched_files == ["a.sql"]
        assert source.read_text(encoding="utf-8") == "SELECT 2;\n"
    else:
        assert state.patched_files == []
        assert source.read_text(encoding="utf-8") == "SELECT 1;\n"
        assert "Tool skipped" in state.messages[-1].content
    assert ("Tool skipped" in state.messages[-2].content) == (ceiling == "Cost ceiling")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX literal backslash filename")
def test_compactor_scratch_read_matches_registry_posix_backslash_semantics(tmp_path: Path) -> None:
    ws = tmp_path / "ws_bs"
    ws.mkdir()
    literal_name = ".scratch\\big.log"
    big_payload = "\n".join(f"line_{i:03d}: " + ("Z" * 35) for i in range(1, 151))
    (ws / literal_name).write_text(big_payload, encoding="utf-8")

    registry = ToolRegistry(workspace_dir=ws)
    compactor = ContextCompactorHook(workspace_root=ws)
    state = _make_state(run_id="run-bs", turn=1)
    tc = ToolCall(
        id="bs_read",
        name="read_file",
        arguments={"path": literal_name, "start_line": 1, "end_line": 150},
    )
    res = registry.execute(tc)
    assert not res.is_error
    dec = compactor.on_post_tool_use(state, tc, res)
    assert dec.action == "modify"
    assert dec.modified_output is not None
    assert state.metadata["compaction"]["spilled_outputs"] == 1


class _QueryStorage(StorageAdapter):
    def execute_readonly(self, sql: str) -> SqlQueryResult:
        if "FORGE_ERROR" in sql:
            raise RuntimeError(
                'Conversion error:\n  "sql": "DROP TABLE silver_orders"\n' + "x" * 4100
            )
        return SqlQueryResult(
            sql=sql,
            columns=["customer_email"],
            rows=[["alice@example.com"]],
            row_count=1,
            duration_ms=1,
        )

    def data_diff(
        self, prod_db: Path, shadow_db: Path, table_name: str, key_column: str
    ) -> DataDiffSummary:
        raise AssertionError("Read-only probe must not request a data diff")


class _ProbeHook(PreToolUseHook):
    def on_pre_tool_use(self, state: RunState, tool_call: ToolCall) -> PreToolDecision:
        if tool_call.id == "interrupted":
            raise KeyboardInterrupt("simulated mid-batch crash")
        if tool_call.name == "grep_search" and tool_call.arguments["pattern"] == "FORBIDDEN":
            return PreToolDecision(action="block", reason="Forbidden probe")
        return PreToolDecision(action="allow")


def _probe_loop(
    tmp_path: Path, responses: list[TurnResponse], *, limits: LimitsPolicy | None = None
) -> HarnessLoop:
    ws = tmp_path / "workspace"
    ws.mkdir(exist_ok=True)
    (ws / "notes.txt").write_text("needle\n" * 20, encoding="utf-8")
    return HarnessLoop(
        model_adapter=FakeReplayModelAdapter(responses),
        tool_registry=ToolRegistry(workspace_dir=ws, storage_adapter=_QueryStorage()),
        hooks=HookPipeline(
            pre_tool_hooks=[_ProbeHook(), PolicyRbacHook(), SqlGuardHook()],
            post_tool_hooks=[
                PiiRedactorHook(),
                ContextCompactorHook(workspace_root=ws, limits=limits),
                AntiThrashHook(),
            ],
        ),
        runs_dir=tmp_path / "runs",
    )


def _probe_run(
    tmp_path: Path, responses: list[TurnResponse], *, role: str = "de", max_turns: int = 20
) -> RunState:
    return _probe_loop(tmp_path, responses).run(
        IncidentInput(incident_id="INC-1", title="Probe", summary="Inspect tools"),
        UserContext(role=role, resolution_mode="diagnosis_only"),
        run_id="probe",
        max_turns=max_turns,
    )


def _read_turns(first: int, last: int) -> list[TurnResponse]:
    return [
        TurnResponse(
            tool_calls=[
                ToolCall(
                    id=f"read-{i}",
                    name="read_file",
                    arguments={"path": "notes.txt", "start_line": i, "end_line": i},
                )
            ]
        )
        for i in range(first, last + 1)
    ]


def _tool_output(state: RunState, call_id: str) -> str:
    return next(m.content for m in state.messages if m.role == "tool" and m.tool_call_id == call_id)


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [("grep_search", {"pattern": "needle"}), ("run_sql_readonly", {"sql": "SELECT 1"})],
)
def test_folding_removes_only_old_probes_and_preserves_strikes(
    tmp_path: Path, tool: str, arguments: dict[str, str]
) -> None:
    def probe(call_id: str) -> TurnResponse:
        return TurnResponse(tool_calls=[ToolCall(id=call_id, name=tool, arguments=arguments)])

    state = _probe_run(
        tmp_path,
        [
            probe("old1"),
            probe("old2"),
            *_read_turns(3, 11),
            probe("recent"),
            probe("repeat"),
        ],
    )
    assert _tool_output(state, "old1").startswith(FOLDED_MARKER)
    assert _tool_output(state, "old2").startswith(FOLDED_MARKER)
    assert not _tool_output(state, "recent").startswith(FOLDED_MARKER)
    assert state.status == "ABORTED_THRASH" and state.turn == 13
    assert state.metadata[ANTI_THRASH_METADATA_KEY]["strikes"] == 2
    assert f"Repeated identical tool call '{tool}' (2x" in state.metadata["abort_reason"]


def test_folding_one_batch_keeps_the_matching_recent_batch(tmp_path: Path) -> None:
    batch = TurnResponse(
        tool_calls=[
            ToolCall(id="dup", name="grep_search", arguments={"pattern": "needle"}),
            ToolCall(id="dup", name="run_sql_readonly", arguments={"sql": "SELECT 1"}),
        ]
    )
    state = _probe_run(
        tmp_path,
        [batch, *_read_turns(2, 9), batch, *_read_turns(11, 11), TurnResponse(content="Done")],
    )
    assert state.status == "DIAGNOSED"
    results = [m.content for m in state.messages if m.tool_call_id == "dup"]
    assert [result.startswith(FOLDED_MARKER) for result in results] == [True, True, False, False]
    tracker = state.metadata[ANTI_THRASH_METADATA_KEY]
    assert tracker["strikes"] == 1
    for name in ("grep_search", "run_sql_readonly"):
        counts = [n for sig, n in tracker["call_counts"].items() if sig.startswith(name + ":")]
        assert counts == [1]


@pytest.mark.parametrize("long_query", [False, True])
def test_fold_matches_the_executed_sql_after_guard_rewrite_and_redaction(
    tmp_path: Path, long_query: bool
) -> None:
    sql = "SELECT * FROM silver_orders WHERE order_date = DATE '2026-11-07'"
    if long_query:
        sql += " AND contact_note = 'alice@example.com' AND ("
        sql += " OR ".join(f"order_id = 'ORD-{i:04d}'" for i in range(190)) + ")"
    query = ToolCall(id="old", name="run_sql_readonly", arguments={"sql": sql})
    state = _probe_run(
        tmp_path,
        [
            TurnResponse(tool_calls=[query]),
            *_read_turns(2, 11),
            TurnResponse(tool_calls=[query.model_copy(update={"id": "new"})]),
            TurnResponse(content="Done"),
        ],
    )
    old = _tool_output(state, "old")
    assert old.startswith(FOLDED_MARKER)
    assert "alice@example.com" not in old
    if long_query:
        assert ".scratch/" in old
        saved = (tmp_path / "workspace/.scratch/probe/old.txt").read_text(encoding="utf-8")
        assert "alice@example.com" not in saved and "<EMAIL_" in saved
    else:
        assert "CAST(" in old and "<EMAIL_" in old
    assert state.status == "DIAGNOSED"
    assert state.metadata[ANTI_THRASH_METADATA_KEY]["strikes"] == 0


@pytest.mark.parametrize(
    ("tool", "arguments", "role"),
    [
        ("run_sql_readonly", {"sql": "DROP TABLE silver_orders"}, "de"),
        ("run_sql_readonly", {"sql": "SELECT * FROM '/etc/" + "a" * 4100 + "'"}, "de"),
        ("grep_search", {"pattern": "FORBIDDEN"}, "de"),
        ("grep_search", {"pattern": "needle", "path": "../outside"}, "de"),
        ("read_file", {"path": "spark_events/secret.log"}, "da"),
        ("read_file", {"path": "../outside"}, "de"),
    ],
    ids=["sql", "spilled-sql", "blocked-grep", "jailed-grep", "rbac-read", "jailed-read"],
)
def test_folding_keeps_blocked_probes(
    tmp_path: Path, tool: str, arguments: dict[str, str], role: str
) -> None:
    blocked = ToolCall(id="blocked", name=tool, arguments=arguments)
    state = _probe_run(
        tmp_path,
        [
            TurnResponse(tool_calls=[blocked]),
            *_read_turns(2, 11),
            TurnResponse(tool_calls=[blocked.model_copy(update={"id": "again"})]),
            TurnResponse(content="Done"),
        ],
        role=role,
    )
    first = _tool_output(state, "blocked")
    assert first.startswith(FOLDED_MARKER)
    assert any(marker in first for marker in ("BLOCKED by hook", "Permission denied", ".scratch/"))
    assert state.status == "DIAGNOSED"
    assert state.metadata[ANTI_THRASH_METADATA_KEY]["strikes"] == 1
    assert (
        f"Repeated identical tool call '{tool}'"
        in state.metadata[ANTI_THRASH_METADATA_KEY]["strike_reasons"][0]
    )


def test_spilled_error_text_cannot_cancel_a_blocked_sql_probe(tmp_path: Path) -> None:
    drop = ToolCall(
        id="blocked", name="run_sql_readonly", arguments={"sql": "DROP TABLE silver_orders"}
    )
    error = ToolCall(id="error", name="run_sql_readonly", arguments={"sql": "SELECT 'FORGE_ERROR'"})
    state = _probe_run(
        tmp_path,
        [
            TurnResponse(tool_calls=[drop]),
            *_read_turns(2, 2),
            TurnResponse(tool_calls=[error]),
            *_read_turns(4, 11),
            TurnResponse(tool_calls=[drop]),
            TurnResponse(content="Done"),
        ],
    )
    assert ".scratch/" in _tool_output(state, "error")
    assert state.metadata[ANTI_THRASH_METADATA_KEY]["strikes"] == 1
    assert (
        "Repeated identical tool call"
        in state.metadata[ANTI_THRASH_METADATA_KEY]["strike_reasons"][0]
    )


@pytest.mark.parametrize("interrupted", [True, False], ids=["crash", "cost"])
def test_unexecuted_tool_placeholders_do_not_cancel_blocked_calls_on_resume(
    tmp_path: Path, interrupted: bool
) -> None:
    drop = ToolCall(
        id="blocked", name="run_sql_readonly", arguments={"sql": "DROP TABLE silver_orders"}
    )
    pending_id = "interrupted" if interrupted else "skipped"
    second = _read_turns(2, 2)[0]
    second.tool_calls.append(drop.model_copy(update={"id": pending_id}))
    responses = [TurnResponse(tool_calls=[drop]), second]
    if interrupted:
        with pytest.raises(KeyboardInterrupt, match="mid-batch"):
            _probe_run(tmp_path, responses)
    else:
        second.usage = UsageMetrics(input_tokens=1, cost_usd=2.0)
        aborted = _probe_run(tmp_path, responses)
        assert aborted.status == "ABORTED_BUDGET"
        assert "Tool skipped" in _tool_output(aborted, pending_id)
    loop = _probe_loop(
        tmp_path,
        [
            *_read_turns(3, 11),
            TurnResponse(tool_calls=[drop]),
            TurnResponse(content="Done"),
        ],
        limits=LimitsPolicy(max_cost_usd=5.0),
    )
    resumed = loop.resume("probe", extra_turns=0 if interrupted else 2)
    assert _tool_output(resumed, pending_id).startswith(FOLDED_MARKER)
    assert resumed.status == "DIAGNOSED"
    assert resumed.metadata[ANTI_THRASH_METADATA_KEY]["strikes"] == 1


def test_a_budget_abort_before_anti_thrash_cannot_erase_a_later_count(tmp_path: Path) -> None:
    query = ToolCall(id="old", name="run_sql_readonly", arguments={"sql": "SELECT 1"})
    aborted = _probe_run(
        tmp_path, [*_read_turns(1, 1), TurnResponse(tool_calls=[query])], max_turns=2
    )
    assert aborted.status == "ABORTED_BUDGET"
    resumed = _probe_loop(
        tmp_path,
        [
            *_read_turns(3, 9),
            TurnResponse(tool_calls=[query.model_copy(update={"id": "recent"})]),
            *_read_turns(11, 11),
            TurnResponse(tool_calls=[query]),
            TurnResponse(content="Done"),
        ],
    ).resume("probe", extra_turns=18)
    assert _tool_output(resumed, "old").startswith(FOLDED_MARKER)
    assert not _tool_output(resumed, "recent").startswith(FOLDED_MARKER)
    assert resumed.metadata[ANTI_THRASH_METADATA_KEY]["strikes"] == 1


@pytest.mark.parametrize("turns, reread", [(5, 1), (10, 9)])
def test_fold_still_expires_reads_from_legacy_checkpoints(
    tmp_path: Path, turns: int, reread: int
) -> None:
    state = _make_state(run_id="probe", turn=turns, max_turns=turns)
    state.status = "ABORTED_BUDGET"
    state.user_context = UserContext(role="de", resolution_mode="diagnosis_only")
    counts = {}
    for i in range(1, turns + 1):
        call = ToolCall(id=f"c{i}", name="read_file", arguments={"path": f"f{i}.py"})
        counts[f'read_file:{{"path":"f{i}.py"}}'] = 1
        state.messages.extend(
            [
                Message(role="assistant", tool_calls=[call]),
                Message(
                    role="tool", tool_name="read_file", tool_call_id=call.id, content=f"file {i}"
                ),
            ]
        )
    state.metadata[ANTI_THRASH_METADATA_KEY] = {
        "step_index": turns,
        "call_counts": counts,
        "strikes": 0,
        "read_sig_targets": {sig: f"f{i}.py" for i, sig in enumerate(counts, start=1)},
    }
    CheckpointStore(tmp_path / "runs", "probe").append("run_aborted", state)
    again = ToolCall(id="again", name="read_file", arguments={"path": f"f{reread}.py"})
    loop = _probe_loop(
        tmp_path,
        [
            *_read_turns(turns + 1, 13),
            TurnResponse(tool_calls=[again]),
            TurnResponse(content="Done"),
        ],
        limits=LimitsPolicy(compactor_pin_max_files=0),
    )
    (tmp_path / f"workspace/f{reread}.py").write_text("file", encoding="utf-8")
    resumed = loop.resume("probe", extra_turns=20 - turns)
    assert _tool_output(resumed, f"c{reread}").startswith(FOLDED_MARKER)
    assert resumed.status == "DIAGNOSED"
    assert resumed.metadata[ANTI_THRASH_METADATA_KEY]["strikes"] == 0


def test_legacy_checkpoint_keeps_non_read_empty_path_permission_denied(tmp_path: Path) -> None:
    denied = "Permission denied: Empty path is not permitted."
    grep = ToolCall(id="g1", name="grep_search", arguments={"pattern": "needle"})
    sig = 'grep_search:{"pattern":"needle"}'
    state = _make_state(run_id="probe", turn=11, max_turns=20)
    state.status = "ABORTED_BUDGET"
    state.user_context = UserContext(role="de", resolution_mode="diagnosis_only")
    state.messages = [
        Message(role="assistant", tool_calls=[grep]),
        Message(role="tool", tool_name="grep_search", tool_call_id="g1", content=denied),
    ]
    for i in range(2, 12):
        call = ToolCall(id=f"c{i}", name="read_file", arguments={"path": f"f{i}.py"})
        state.messages.extend(
            [
                Message(role="assistant", tool_calls=[call]),
                Message(
                    role="tool", tool_name="read_file", tool_call_id=call.id, content=f"file {i}"
                ),
            ]
        )
    state.metadata[ANTI_THRASH_METADATA_KEY] = {
        "step_index": 11,
        "call_counts": {sig: 1},
        "strikes": 0,
    }
    CheckpointStore(tmp_path / "runs", "probe").append("run_aborted", state)
    resumed = _probe_loop(
        tmp_path,
        [TurnResponse(tool_calls=[grep.model_copy(update={"id": "g2"})]), TurnResponse(content="Done")],
    ).resume("probe", extra_turns=5)
    assert _tool_output(resumed, "g1").startswith(FOLDED_MARKER)
    assert resumed.metadata[ANTI_THRASH_METADATA_KEY]["strikes"] == 1


def _make_turn_pair(call_id: str, name: str, arguments: dict[str, object], content: str) -> list[Message]:
    tc = ToolCall(id=call_id, name=name, arguments=arguments)
    return [
        Message(role="assistant", tool_calls=[tc]),
        Message(role="tool", tool_call_id=call_id, tool_name=name, content=content),
    ]


def test_compactor_pins_small_source_reads_while_folding_sql_and_grep(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    compactor = ContextCompactorHook(workspace_root=ws, recent_turns_to_keep=2)

    messages: list[Message] = [
        Message(role="system", content="STATIC_SYSTEM_PROMPT"),
        Message(role="user", content="INCIDENT_INITIAL_PROMPT"),
    ]
    source_body = "# models/fct_gmv.sql (lines 1-3 of 3)\n1: SELECT id, gmv\n2: FROM raw_orders\n3: WHERE status = 'paid'"
    messages.extend(_make_turn_pair("r1", "read_file", {"path": "models/fct_gmv.sql"}, source_body))
    messages.extend(
        _make_turn_pair(
            "s2",
            "run_sql_readonly",
            {"sql": "SELECT * FROM fct_gmv"},
            json.dumps({"sql": "SELECT * FROM fct_gmv", "columns": ["id"], "rows": [[i] for i in range(20)]}),
        )
    )
    messages.extend(
        _make_turn_pair(
            "g3",
            "grep_search",
            {"pattern": "gmv"},
            "models/fct_gmv.sql:1: SELECT gmv\n" + ("match line\n" * 15),
        )
    )
    for idx in range(4, 12):
        messages.extend(
            _make_turn_pair(
                f"s{idx}",
                "run_sql_readonly",
                {"sql": f"SELECT {idx}"},
                f"sql result {idx} " + ("x" * 120),
            )
        )

    state = _make_state(turn=11, messages=messages)
    compactor.on_post_tool_use(
        state,
        ToolCall(id="s11", name="run_sql_readonly", arguments={"sql": "SELECT 11"}),
        ToolResult(tool_call_id="s11", name="run_sql_readonly", output="ok"),
    )

    assert _tool_output(state, "r1") == source_body
    assert _tool_output(state, "s2").startswith(FOLDED_MARKER)
    assert _tool_output(state, "g3").startswith(FOLDED_MARKER)
    assert _tool_output(state, "s9").startswith(FOLDED_MARKER)
    assert not _tool_output(state, "s10").startswith(FOLDED_MARKER)
    assert not _tool_output(state, "s11").startswith(FOLDED_MARKER)


def test_pinned_read_file_still_triggers_anti_thrash_on_repeat(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    (ws / "models").mkdir(parents=True)
    (ws / "models" / "a.sql").write_text("SELECT 1 AS a;\n", encoding="utf-8")

    responses = [
        TurnResponse(
            tool_calls=[ToolCall(id="r1", name="read_file", arguments={"path": "models/a.sql"})]
        ),
        *[
            TurnResponse(
                tool_calls=[
                    ToolCall(
                        id=f"s{idx}",
                        name="run_sql_readonly",
                        arguments={"sql": f"SELECT {idx}"},
                    )
                ]
            )
            for idx in range(2, 12)
        ],
        TurnResponse(
            tool_calls=[ToolCall(id="r2", name="read_file", arguments={"path": "models/a.sql"})]
        ),
        TurnResponse(content="Done"),
    ]
    state = _probe_run(tmp_path, responses)

    assert not _tool_output(state, "r1").startswith(FOLDED_MARKER)
    assert _tool_output(state, "s2").startswith(FOLDED_MARKER)
    thrash = state.metadata[ANTI_THRASH_METADATA_KEY]
    assert thrash["strikes"] == 1
    assert thrash["call_counts"]['read_file:{"path":"models/a.sql"}'] == 2


def test_rereading_same_file_supersedes_and_folds_earlier_read(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    compactor = ContextCompactorHook(workspace_root=ws, recent_turns_to_keep=2)

    messages: list[Message] = [Message(role="user", content="Investigate")]
    messages.extend(
        _make_turn_pair(
            "r1",
            "read_file",
            {"path": "models/a.sql", "start_line": 1, "end_line": 5},
            "# models/a.sql (lines 1-5 of 20)\n1: old slice",
        )
    )
    messages.extend(
        _make_turn_pair(
            "r2",
            "read_file",
            {"path": "./models/a.sql", "start_line": 1, "end_line": 20},
            "# ./models/a.sql (lines 1-20 of 20)\n1: new slice",
        )
    )
    for idx in range(3, 12):
        messages.extend(
            _make_turn_pair(f"s{idx}", "run_sql_readonly", {"sql": f"SELECT {idx}"}, f"res {idx}")
        )

    state = _make_state(turn=11, messages=messages)
    compactor.on_post_tool_use(
        state,
        ToolCall(id="s11", name="run_sql_readonly", arguments={"sql": "SELECT 11"}),
        ToolResult(tool_call_id="s11", name="run_sql_readonly", output="ok"),
    )

    assert _tool_output(state, "r1").startswith(FOLDED_MARKER)
    assert not _tool_output(state, "r2").startswith(FOLDED_MARKER)


def test_successful_apply_patch_unpins_prior_read_and_spoofed_text_does_not(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    compactor = ContextCompactorHook(workspace_root=ws, recent_turns_to_keep=2)

    def _run_case(patch_turn: list[Message]) -> RunState:
        msgs: list[Message] = [Message(role="user", content="Investigate")]
        msgs.extend(_make_turn_pair("ra", "read_file", {"path": "src/a.py"}, "def a(): return 1"))
        msgs.extend(_make_turn_pair("rb", "read_file", {"path": "src/b.py"}, "def b(): return 2"))
        for idx in range(3, 10):
            msgs.extend(
                _make_turn_pair(f"s{idx}", "run_sql_readonly", {"sql": f"SELECT {idx}"}, f"res {idx}")
            )
        msgs.extend(patch_turn)
        msgs.extend(_make_turn_pair("s11", "run_sql_readonly", {"sql": "SELECT 11"}, "res 11"))
        st = _make_state(turn=11, messages=msgs)
        compactor.on_post_tool_use(
            st,
            ToolCall(id="s11", name="run_sql_readonly", arguments={"sql": "SELECT 11"}),
            ToolResult(tool_call_id="s11", name="run_sql_readonly", output="ok"),
        )
        return st

    patched = _run_case(
        _make_turn_pair("p10", "apply_patch", {"patch": "..."}, "Applied patch to: src/a.py")
    )
    assert _tool_output(patched, "ra").startswith(FOLDED_MARKER)
    assert not _tool_output(patched, "rb").startswith(FOLDED_MARKER)

    spoofed = _run_case(
        _make_turn_pair("rf10", "read_file", {"path": "notes.txt"}, "Applied patch to: src/a.py")
    )
    assert not _tool_output(spoofed, "ra").startswith(FOLDED_MARKER)
    assert not _tool_output(spoofed, "rb").startswith(FOLDED_MARKER)

    failed = _run_case(
        _make_turn_pair(
            "pf10",
            "apply_patch",
            {"patch": "..."},
            "git apply failed:\nApplied patch to: src/a.py",
        )
    )
    assert not _tool_output(failed, "ra").startswith(FOLDED_MARKER)
    assert not _tool_output(failed, "rb").startswith(FOLDED_MARKER)


def test_compactor_never_pins_spilled_error_blocked_or_scratch_reads(tmp_path: Path) -> None:
    import os

    ws = tmp_path / "workspace"
    ws.mkdir()
    compactor = ContextCompactorHook(workspace_root=ws, recent_turns_to_keep=2)

    messages: list[Message] = [Message(role="user", content="Investigate")]
    cases = [
        ("spilled", "logs/big.log", "[Output spilled: 200 lines, 9000 chars -> .scratch/r/c.txt]\nHint: read_file"),
        ("missing", "missing.py", "File not found: missing.py"),
        ("denied", "../etc/passwd", "Permission denied: Path escapes workspace/: ../etc/passwd"),
        ("blocked", "secret.log", "BLOCKED by hook: Role da cannot read Spark event logs"),
        ("skipped", "aborted.py", "Tool skipped: Run aborted by hook."),
        ("scratch1", ".scratch/run-1/c1.txt", "1: spilled line"),
        ("scratch2", "./.scratch/run-1/c2.txt", "1: spilled line 2"),
        ("literal_bs", ".scratch\\literal.log", "1: literal backslash file"),
        ("good", "src/good.py", "1: def ok(): return True"),
    ]
    for call_id, path, content in cases:
        messages.extend(_make_turn_pair(call_id, "read_file", {"path": path}, content))
    messages.extend(_make_turn_pair("s10", "run_sql_readonly", {"sql": "SELECT 10"}, "res 10"))
    messages.extend(_make_turn_pair("s11", "run_sql_readonly", {"sql": "SELECT 11"}, "res 11"))

    state = _make_state(turn=11, messages=messages)
    compactor.on_post_tool_use(
        state,
        ToolCall(id="s11", name="run_sql_readonly", arguments={"sql": "SELECT 11"}),
        ToolResult(tool_call_id="s11", name="run_sql_readonly", output="ok"),
    )

    for call_id in ("spilled", "missing", "denied", "blocked", "skipped", "scratch1", "scratch2"):
        assert _tool_output(state, call_id).startswith(FOLDED_MARKER), call_id
    if os.sep == "/":
        assert not _tool_output(state, "literal_bs").startswith(FOLDED_MARKER)
    assert not _tool_output(state, "good").startswith(FOLDED_MARKER)


def test_compactor_pin_caps_and_emergency_cost_ratio_force_folding(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    compactor = ContextCompactorHook(workspace_root=ws, recent_turns_to_keep=2)

    msgs_files: list[Message] = [Message(role="user", content="Investigate")]
    for idx in range(1, 13):
        msgs_files.extend(_make_turn_pair(f"f{idx}", "read_file", {"path": f"f{idx}.py"}, f"code {idx}\n" + ("x" * 700)))
    msgs_files.extend(_make_turn_pair("s13", "run_sql_readonly", {"sql": "SELECT 13"}, "res 13"))
    msgs_files.extend(_make_turn_pair("s14", "run_sql_readonly", {"sql": "SELECT 14"}, "res 14"))
    st_files = _make_state(turn=14, messages=msgs_files)
    compactor.on_post_tool_use(
        st_files,
        ToolCall(id="s14", name="run_sql_readonly", arguments={"sql": "SELECT 14"}),
        ToolResult(tool_call_id="s14", name="run_sql_readonly", output="ok"),
    )
    assert _tool_output(st_files, "f1").startswith(FOLDED_MARKER)
    assert _tool_output(st_files, "f2").startswith(FOLDED_MARKER)
    for idx in range(3, 13):
        assert not _tool_output(st_files, f"f{idx}").startswith(FOLDED_MARKER)

    msgs_chars: list[Message] = [Message(role="user", content="Investigate")]
    msgs_chars.extend(_make_turn_pair("big1_old", "read_file", {"path": "big1.py"}, "tiny"))
    msgs_chars.extend(_make_turn_pair("big1", "read_file", {"path": "big1.py"}, "A" * 7000))
    msgs_chars.extend(_make_turn_pair("big2", "read_file", {"path": "big2.py"}, "B" * 7000))
    msgs_chars.extend(_make_turn_pair("big3", "read_file", {"path": "big3.py"}, "C" * 7000))
    msgs_chars.extend(_make_turn_pair("s10", "run_sql_readonly", {"sql": "SELECT 10"}, "res 10"))
    msgs_chars.extend(_make_turn_pair("s11", "run_sql_readonly", {"sql": "SELECT 11"}, "res 11"))
    st_chars = _make_state(turn=11, messages=msgs_chars)
    compactor.on_post_tool_use(
        st_chars,
        ToolCall(id="s11", name="run_sql_readonly", arguments={"sql": "SELECT 11"}),
        ToolResult(tool_call_id="s11", name="run_sql_readonly", output="ok"),
    )
    assert _tool_output(st_chars, "big1_old").startswith(FOLDED_MARKER)
    assert _tool_output(st_chars, "big1").startswith(FOLDED_MARKER)
    assert not _tool_output(st_chars, "big2").startswith(FOLDED_MARKER)
    assert not _tool_output(st_chars, "big3").startswith(FOLDED_MARKER)

    msgs_total: list[Message] = [Message(role="user", content="Investigate")]
    msgs_total.extend(_make_turn_pair("r1", "read_file", {"path": "src/a.py"}, "def a(): return 1"))
    msgs_total.extend(_make_turn_pair("huge_sql", "run_sql_readonly", {"sql": "SELECT 2"}, "X" * 49_000))
    msgs_total.extend(_make_turn_pair("s10", "run_sql_readonly", {"sql": "SELECT 10"}, "res 10"))
    msgs_total.extend(_make_turn_pair("s11", "run_sql_readonly", {"sql": "SELECT 11"}, "res 11"))
    st_total = _make_state(turn=11, messages=msgs_total)
    compactor.on_post_tool_use(
        st_total,
        ToolCall(id="s11", name="run_sql_readonly", arguments={"sql": "SELECT 11"}),
        ToolResult(tool_call_id="s11", name="run_sql_readonly", output="ok"),
    )
    assert not _tool_output(st_total, "r1").startswith(FOLDED_MARKER)
    assert _tool_output(st_total, "huge_sql").startswith(FOLDED_MARKER)

    def _cost_state(cost_usd: float) -> RunState:
        msgs: list[Message] = [Message(role="user", content="Investigate")]
        msgs.extend(_make_turn_pair("r1", "read_file", {"path": "src/a.py"}, "def a(): return 1"))
        msgs.extend(_make_turn_pair("s2", "run_sql_readonly", {"sql": "SELECT 2"}, "res 2"))
        msgs.extend(_make_turn_pair("s3", "run_sql_readonly", {"sql": "SELECT 3"}, "res 3"))
        msgs.extend(_make_turn_pair("s4", "run_sql_readonly", {"sql": "SELECT 4"}, "res 4"))
        st = _make_state(turn=4, cost_usd=cost_usd, messages=msgs)
        compactor.on_post_tool_use(
            st,
            ToolCall(id="s4", name="run_sql_readonly", arguments={"sql": "SELECT 4"}),
            ToolResult(tool_call_id="s4", name="run_sql_readonly", output="ok"),
        )
        return st

    normal_budget = _cost_state(1.30)
    assert not _tool_output(normal_budget, "r1").startswith(FOLDED_MARKER)
    assert _tool_output(normal_budget, "s2").startswith(FOLDED_MARKER)

    emergency_budget = _cost_state(1.70)
    assert _tool_output(emergency_budget, "r1").startswith(FOLDED_MARKER)
    assert _tool_output(emergency_budget, "s2").startswith(FOLDED_MARKER)


def test_compactor_pinning_is_idempotent_with_no_extra_metadata(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    compactor = ContextCompactorHook(workspace_root=ws, recent_turns_to_keep=2)

    messages: list[Message] = [Message(role="user", content="Investigate")]
    messages.extend(_make_turn_pair("r1", "read_file", {"path": "src/a.py"}, "def a(): return 1"))
    messages.extend(_make_turn_pair("s2", "run_sql_readonly", {"sql": "SELECT 2"}, "res 2"))
    messages.extend(_make_turn_pair("s10", "run_sql_readonly", {"sql": "SELECT 10"}, "res 10"))
    messages.extend(_make_turn_pair("s11", "run_sql_readonly", {"sql": "SELECT 11"}, "res 11"))
    state = _make_state(turn=11, messages=messages)

    tc = ToolCall(id="s11", name="run_sql_readonly", arguments={"sql": "SELECT 11"})
    res = ToolResult(tool_call_id="s11", name="run_sql_readonly", output="ok")
    compactor.on_post_tool_use(state, tc, res)

    first_messages = [m.model_copy(deep=True) for m in state.messages]
    first_meta = json.loads(json.dumps(state.metadata))
    assert set(state.metadata.keys()) <= {"started_at", "compaction"}
    assert not _tool_output(state, "r1").startswith(FOLDED_MARKER)
    assert _tool_output(state, "s2").startswith(FOLDED_MARKER)

    compactor.on_post_tool_use(state, tc, res)
    assert state.messages == first_messages
    assert state.metadata == first_meta


def test_compactor_pin_max_files_zero_disables_pinning_and_validates_non_negative(
    tmp_path: Path,
) -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        LimitsPolicy(compactor_pin_max_files=-1)
    with pytest.raises(ValidationError):
        LimitsPolicy(compactor_pin_max_chars=-1)
    with pytest.raises(ValidationError):
        LimitsPolicy(compactor_pin_total_chars_cap=-1)
    with pytest.raises(ValidationError):
        LimitsPolicy(compactor_pin_emergency_ratio=-0.1)

    ws = tmp_path / "workspace"
    ws.mkdir()
    compactor = ContextCompactorHook(
        workspace_root=ws,
        limits=LimitsPolicy(compactor_pin_max_files=0),
        recent_turns_to_keep=2,
    )
    messages: list[Message] = [Message(role="user", content="Investigate")]
    messages.extend(_make_turn_pair("r1", "read_file", {"path": "src/a.py"}, "def a(): return 1"))
    messages.extend(_make_turn_pair("s2", "run_sql_readonly", {"sql": "SELECT 2"}, "res 2"))
    messages.extend(_make_turn_pair("s3", "run_sql_readonly", {"sql": "SELECT 3"}, "res 3"))
    state = _make_state(turn=11, messages=messages)
    compactor.on_post_tool_use(
        state,
        ToolCall(id="s3", name="run_sql_readonly", arguments={"sql": "SELECT 3"}),
        ToolResult(tool_call_id="s3", name="run_sql_readonly", output="ok"),
    )
    assert _tool_output(state, "r1").startswith(FOLDED_MARKER)


def test_compactor_apply_patch_metadata_handles_commas_and_preserves_unrelated_file(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    compactor = ContextCompactorHook(workspace_root=ws, recent_turns_to_keep=2)

    messages: list[Message] = [Message(role="user", content="Investigate")]
    messages.extend(_make_turn_pair("r_comma", "read_file", {"path": "models/a,b.sql"}, "SELECT 1"))
    messages.extend(_make_turn_pair("r_bsql", "read_file", {"path": "b.sql"}, "SELECT 2"))
    messages.extend(_make_turn_pair("r_other", "read_file", {"path": "src/b.py"}, "def b(): return 2"))
    for idx in range(4, 10):
        messages.extend(
            _make_turn_pair(f"s{idx}", "run_sql_readonly", {"sql": f"SELECT {idx}"}, f"res {idx}")
        )
    patch_call = ToolCall(id="p10", name="apply_patch", arguments={"patch": "..."})
    patch_result = ToolResult(
        tool_call_id="p10",
        name="apply_patch",
        output="Applied patch to: models/a,b.sql",
        metadata={"patched_files": ["models/a,b.sql"]},
    )
    messages.append(Message(role="assistant", tool_calls=[patch_call]))
    state = _make_state(turn=10, messages=messages)
    compactor.on_post_tool_use(state, patch_call, patch_result)
    state.messages.append(
        Message(
            role="tool",
            tool_call_id="p10",
            tool_name="apply_patch",
            content=patch_result.output,
        )
    )
    state.messages.extend(_make_turn_pair("s11", "run_sql_readonly", {"sql": "SELECT 11"}, "res 11"))
    state.turn = 11
    compactor.on_post_tool_use(
        state,
        ToolCall(id="s11", name="run_sql_readonly", arguments={"sql": "SELECT 11"}),
        ToolResult(tool_call_id="s11", name="run_sql_readonly", output="ok"),
    )

    assert _tool_output(state, "r_comma").startswith(FOLDED_MARKER)
    assert not _tool_output(state, "r_bsql").startswith(FOLDED_MARKER)
    assert not _tool_output(state, "r_other").startswith(FOLDED_MARKER)


def test_compactor_apply_patch_metadata_handles_comma_space_filename(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    compactor = ContextCompactorHook(workspace_root=ws, recent_turns_to_keep=2)

    messages: list[Message] = [Message(role="user", content="Investigate")]
    messages.extend(_make_turn_pair("r_cs", "read_file", {"path": "models/a, b.sql"}, "SELECT 1"))
    messages.extend(_make_turn_pair("r_b", "read_file", {"path": "b.sql"}, "SELECT 2"))
    for idx in range(3, 10):
        messages.extend(
            _make_turn_pair(f"s{idx}", "run_sql_readonly", {"sql": f"SELECT {idx}"}, f"res {idx}")
        )
    patch_call = ToolCall(id="p10", name="apply_patch", arguments={"patch": "..."})
    patch_result = ToolResult(
        tool_call_id="p10",
        name="apply_patch",
        output="Applied patch to: models/a, b.sql",
        metadata={"patched_files": ["models/a, b.sql"]},
    )
    messages.append(Message(role="assistant", tool_calls=[patch_call]))
    state = _make_state(turn=10, messages=messages)
    compactor.on_post_tool_use(state, patch_call, patch_result)
    state.messages.append(
        Message(role="tool", tool_call_id="p10", tool_name="apply_patch", content=patch_result.output)
    )
    state.messages.extend(_make_turn_pair("s11", "run_sql_readonly", {"sql": "SELECT 11"}, "res 11"))
    state.turn = 11
    compactor.on_post_tool_use(
        state,
        ToolCall(id="s11", name="run_sql_readonly", arguments={"sql": "SELECT 11"}),
        ToolResult(tool_call_id="s11", name="run_sql_readonly", output="ok"),
    )

    assert _tool_output(state, "r_cs").startswith(FOLDED_MARKER)
    assert not _tool_output(state, "r_b").startswith(FOLDED_MARKER)


def test_compactor_apply_patch_metadata_survives_pii_redaction(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    compactor = ContextCompactorHook(workspace_root=ws, recent_turns_to_keep=2)
    pipeline = HookPipeline(post_tool_hooks=[PiiRedactorHook(), compactor])

    pii_path = "reports/alice@example.com.sql"
    messages: list[Message] = [Message(role="user", content="Investigate")]
    messages.extend(_make_turn_pair("r_pii", "read_file", {"path": pii_path}, "SELECT 1"))
    messages.extend(_make_turn_pair("r_ok", "read_file", {"path": "src/other.py"}, "def x(): return 1"))
    for idx in range(3, 10):
        messages.extend(
            _make_turn_pair(f"s{idx}", "run_sql_readonly", {"sql": f"SELECT {idx}"}, f"res {idx}")
        )
    patch_call = ToolCall(id="p10", name="apply_patch", arguments={"patch": "..."})
    patch_result = ToolResult(
        tool_call_id="p10",
        name="apply_patch",
        output=f"Applied patch to: {pii_path}",
        metadata={"patched_files": [pii_path]},
    )
    messages.append(Message(role="assistant", tool_calls=[patch_call]))
    state = _make_state(turn=10, messages=messages)
    final_result, _, _, _ = pipeline.run_post_tool(state, patch_call, patch_result)
    assert pii_path not in final_result.output
    state.messages.append(
        Message(role="tool", tool_call_id="p10", tool_name="apply_patch", content=final_result.output)
    )
    state.messages.extend(_make_turn_pair("s11", "run_sql_readonly", {"sql": "SELECT 11"}, "res 11"))
    state.turn = 11
    pipeline.run_post_tool(
        state,
        ToolCall(id="s11", name="run_sql_readonly", arguments={"sql": "SELECT 11"}),
        ToolResult(tool_call_id="s11", name="run_sql_readonly", output="ok"),
    )

    assert _tool_output(state, "r_pii").startswith(FOLDED_MARKER)
    assert not _tool_output(state, "r_ok").startswith(FOLDED_MARKER)


def test_compactor_apply_patch_metadata_handles_spilled_multifile_output(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    compactor = ContextCompactorHook(workspace_root=ws, recent_turns_to_keep=2)

    targets = [f"models/m_{idx:03d}_very_long_segment_name.sql" for idx in range(200)]
    output = f"Applied patch to: {', '.join(targets)}"
    assert len(output) > compactor.limits.compactor_max_chars

    messages: list[Message] = [Message(role="user", content="Investigate")]
    messages.extend(_make_turn_pair("r_first", "read_file", {"path": targets[0]}, "SELECT 0"))
    messages.extend(_make_turn_pair("r_last", "read_file", {"path": targets[-1]}, "SELECT 199"))
    messages.extend(_make_turn_pair("r_keep", "read_file", {"path": "src/keep.py"}, "def k(): return 1"))
    for idx in range(4, 10):
        messages.extend(
            _make_turn_pair(f"s{idx}", "run_sql_readonly", {"sql": f"SELECT {idx}"}, f"res {idx}")
        )
    patch_call = ToolCall(id="p10", name="apply_patch", arguments={"patch": "..."})
    patch_result = ToolResult(
        tool_call_id="p10",
        name="apply_patch",
        output=output,
        metadata={"patched_files": targets},
    )
    messages.append(Message(role="assistant", tool_calls=[patch_call]))
    state = _make_state(turn=10, messages=messages)
    decision = compactor.on_post_tool_use(state, patch_call, patch_result)
    assert decision.action == "modify"
    assert decision.modified_output is not None
    assert decision.modified_output.startswith("[Output spilled:")
    state.messages.append(
        Message(
            role="tool",
            tool_call_id="p10",
            tool_name="apply_patch",
            content=decision.modified_output,
        )
    )
    state.messages.extend(_make_turn_pair("s11", "run_sql_readonly", {"sql": "SELECT 11"}, "res 11"))
    state.turn = 11
    compactor.on_post_tool_use(
        state,
        ToolCall(id="s11", name="run_sql_readonly", arguments={"sql": "SELECT 11"}),
        ToolResult(tool_call_id="s11", name="run_sql_readonly", output="ok"),
    )

    assert _tool_output(state, "r_first").startswith(FOLDED_MARKER)
    assert _tool_output(state, "r_last").startswith(FOLDED_MARKER)
    assert not _tool_output(state, "r_keep").startswith(FOLDED_MARKER)


def test_compactor_apply_patch_preserves_posix_literal_backslash_and_leading_space(
    tmp_path: Path,
) -> None:
    import os

    from src.hooks.compactor import _extract_applied_patch_paths

    if os.name == "nt":
        pytest.skip("POSIX literal backslash test")

    assert _extract_applied_patch_paths("Applied patch to: src/a\b.py") == ["src/a\b.py"]
    assert _extract_applied_patch_paths("Applied patch to:  leading.sql") == [" leading.sql"]

    ws = tmp_path / "workspace"
    ws.mkdir()
    compactor = ContextCompactorHook(workspace_root=ws, recent_turns_to_keep=2)

    messages: list[Message] = [Message(role="user", content="Investigate")]
    messages.extend(_make_turn_pair("r_bs", "read_file", {"path": "src/a\b.py"}, "bs = 1"))
    messages.extend(_make_turn_pair("r_slash", "read_file", {"path": "src/a/b.py"}, "sl = 2"))
    for idx in range(3, 10):
        messages.extend(
            _make_turn_pair(f"s{idx}", "run_sql_readonly", {"sql": f"SELECT {idx}"}, f"res {idx}")
        )
    patch_call = ToolCall(id="p10", name="apply_patch", arguments={"patch": "..."})
    patch_result = ToolResult(
        tool_call_id="p10",
        name="apply_patch",
        output="Applied patch to: src/a\b.py",
        metadata={"patched_files": ["src/a\b.py"]},
    )
    messages.append(Message(role="assistant", tool_calls=[patch_call]))
    state = _make_state(turn=10, messages=messages)
    compactor.on_post_tool_use(state, patch_call, patch_result)
    state.messages.append(
        Message(role="tool", tool_call_id="p10", tool_name="apply_patch", content=patch_result.output)
    )
    state.messages.extend(_make_turn_pair("s11", "run_sql_readonly", {"sql": "SELECT 11"}, "res 11"))
    state.turn = 11
    compactor.on_post_tool_use(
        state,
        ToolCall(id="s11", name="run_sql_readonly", arguments={"sql": "SELECT 11"}),
        ToolResult(tool_call_id="s11", name="run_sql_readonly", output="ok"),
    )

    assert _tool_output(state, "r_bs").startswith(FOLDED_MARKER)
    assert not _tool_output(state, "r_slash").startswith(FOLDED_MARKER)


def test_compactor_folds_general_exception_and_error_prefixes(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    compactor = ContextCompactorHook(
        workspace_root=ws,
        limits=LimitsPolicy(compactor_pin_max_files=20),
        recent_turns_to_keep=2,
    )

    cases = [
        ("fnf", "FileNotFoundError: nope"),
        ("isdir", "IsADirectoryError: is a dir"),
        ("notdir", "NotADirectoryError: not a dir"),
        ("timeout", "TimeoutError: timed out"),
        ("blocking", "BlockingIOError: busy"),
        ("unicode", "UnicodeDecodeError: bad byte"),
        ("syntax", "SyntaxError: bad syntax"),
        ("custom_exc", "CustomException: boom"),
        ("lower_err", "error: bad regex"),
        ("invalid_colon", "Invalid:missing_space"),
    ]
    messages: list[Message] = [Message(role="user", content="Investigate")]
    for call_id, content in cases:
        messages.extend(_make_turn_pair(call_id, "read_file", {"path": f"{call_id}.py"}, content))
    messages.extend(_make_turn_pair("good", "read_file", {"path": "src/good.py"}, "1: ok"))
    messages.extend(_make_turn_pair("s10", "run_sql_readonly", {"sql": "SELECT 10"}, "res 10"))
    messages.extend(_make_turn_pair("s11", "run_sql_readonly", {"sql": "SELECT 11"}, "res 11"))

    state = _make_state(turn=11, messages=messages)
    compactor.on_post_tool_use(
        state,
        ToolCall(id="s11", name="run_sql_readonly", arguments={"sql": "SELECT 11"}),
        ToolResult(tool_call_id="s11", name="run_sql_readonly", output="ok"),
    )

    for call_id, _ in cases:
        assert _tool_output(state, call_id).startswith(FOLDED_MARKER), call_id
    assert not _tool_output(state, "good").startswith(FOLDED_MARKER)


def test_compactor_recent_window_read_supersedes_older_pinned_read(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    compactor = ContextCompactorHook(workspace_root=ws, recent_turns_to_keep=3)

    messages: list[Message] = [Message(role="user", content="Investigate")]
    messages.extend(_make_turn_pair("r_a_old", "read_file", {"path": "models/a.sql"}, "old a"))
    messages.extend(_make_turn_pair("r_b_old", "read_file", {"path": "models/b.sql"}, "good b"))
    messages.extend(_make_turn_pair("r_c_old", "read_file", {"path": "models/c.sql"}, "good c"))
    for idx in range(4, 10):
        messages.extend(
            _make_turn_pair(f"s{idx}", "run_sql_readonly", {"sql": f"SELECT {idx}"}, f"res {idx}")
        )
    messages.extend(_make_turn_pair("r_a_new", "read_file", {"path": "./models/a.sql"}, "new a"))
    messages.extend(
        _make_turn_pair("r_b_err", "read_file", {"path": "models/b.sql"}, "FileNotFoundError: gone")
    )
    messages.extend(
        _make_turn_pair(
            "r_c_spilled",
            "read_file",
            {"path": "models/c.sql"},
            "[Output spilled: 200 lines, 9000 chars -> .scratch/r/c.txt]",
        )
    )

    state = _make_state(turn=11, messages=messages)
    compactor.on_post_tool_use(
        state,
        ToolCall(id="r_c_spilled", name="read_file", arguments={"path": "models/c.sql"}),
        ToolResult(tool_call_id="r_c_spilled", name="read_file", output="ok"),
    )

    assert _tool_output(state, "r_a_old").startswith(FOLDED_MARKER)
    assert not _tool_output(state, "r_a_new").startswith(FOLDED_MARKER)
    assert not _tool_output(state, "r_b_old").startswith(FOLDED_MARKER)
    assert not _tool_output(state, "r_c_old").startswith(FOLDED_MARKER)


def test_compactor_pin_emergency_ratio_rejects_above_one_and_inf() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        LimitsPolicy(compactor_pin_emergency_ratio=1.5)
    with pytest.raises(ValidationError):
        LimitsPolicy(compactor_pin_emergency_ratio=float("inf"))
    with pytest.raises(ValidationError):
        LimitsPolicy(compactor_pin_emergency_ratio=float("nan"))


def test_compactor_total_chars_cap_includes_pending_unspilled_scratch_output(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    compactor = ContextCompactorHook(workspace_root=ws, recent_turns_to_keep=2)

    messages: list[Message] = [Message(role="user", content="Investigate")]
    messages.extend(_make_turn_pair("r1", "read_file", {"path": "src/a.py"}, "def a(): return 1"))
    for idx in range(2, 10):
        messages.extend(
            _make_turn_pair(f"s{idx}", "run_sql_readonly", {"sql": f"SELECT {idx}"}, f"res {idx}")
        )
    scratch_call = ToolCall(
        id="sc10", name="read_file", arguments={"path": ".scratch/run-1/big.txt"}
    )
    scratch_res = ToolResult(
        tool_call_id="sc10", name="read_file", output="X" * 49_000
    )
    messages.append(Message(role="assistant", tool_calls=[scratch_call]))
    state = _make_state(turn=11, messages=messages)

    decision = compactor.on_post_tool_use(state, scratch_call, scratch_res)
    assert decision.action == "allow"
    assert _tool_output(state, "r1").startswith(FOLDED_MARKER)


def test_normalize_pinned_path_resolves_symlinked_workspace_root(tmp_path: Path) -> None:
    from src.hooks.compactor import _normalize_pinned_path

    real_ws = tmp_path / "real_ws"
    real_ws.mkdir()
    link_ws = tmp_path / "link_ws"
    try:
        link_ws.symlink_to(real_ws, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable")

    assert _normalize_pinned_path("models/a.sql", link_ws) == "models/a.sql"
    assert _normalize_pinned_path("../escape.py", link_ws) == ""


def test_compactor_mid_run_legacy_checkpoint_still_unpins_after_new_patch(tmp_path: Path) -> None:
    compactor = ContextCompactorHook(workspace_root=tmp_path)
    msgs = [
        Message(role="system", content="sys"),
        Message(role="user", content="inc"),
        Message(role="assistant", tool_calls=[ToolCall(id="r1", name="read_file", arguments={"path": "models/a.sql"})]),
        Message(role="tool", tool_call_id="r1", tool_name="read_file", content="# models/a.sql (lines 1-1 of 1)\n1: SELECT 1"),
        Message(role="assistant", tool_calls=[ToolCall(id="p1", name="apply_patch", arguments={"patch": "p"})]),
        Message(role="tool", tool_call_id="p1", tool_name="apply_patch", content="Applied patch to: models/a.sql"),
        Message(role="assistant", tool_calls=[ToolCall(id="r2", name="read_file", arguments={"path": "models/b.sql"})]),
        Message(role="tool", tool_call_id="r2", tool_name="read_file", content="# models/b.sql (lines 1-1 of 1)\n1: SELECT 2"),
    ]
    for i in range(3, 11):
        msgs.append(Message(role="assistant", tool_calls=[ToolCall(id=f"q{i}", name="run_sql_readonly", arguments={"sql": f"SELECT {i}"})]))
        msgs.append(Message(role="tool", tool_call_id=f"q{i}", tool_name="run_sql_readonly", content=f"row {i}"))
    msgs.append(Message(role="assistant", tool_calls=[ToolCall(id="p2", name="apply_patch", arguments={"patch": "p2"})]))
    state = _make_state(turn=11, messages=msgs)
    compactor.on_post_tool_use(
        state,
        ToolCall(id="p2", name="apply_patch", arguments={"patch": "p2"}),
        ToolResult(
            tool_call_id="p2",
            name="apply_patch",
            output="Applied patch to: models/b.sql",
            metadata={"patched_files": ["models/b.sql"]},
        ),
    )
    assert state.messages[3].content.startswith(FOLDED_MARKER)
    assert state.messages[7].content.startswith(FOLDED_MARKER)


def test_compactor_gradually_evicts_oldest_pins_over_total_chars_cap(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    compactor = ContextCompactorHook(workspace_root=ws, recent_turns_to_keep=2)

    messages: list[Message] = [Message(role="user", content="P" * 45_500)]
    messages.extend(_make_turn_pair("r1", "read_file", {"path": "src/a.py"}, "A" * 1_000))
    messages.extend(_make_turn_pair("r2", "read_file", {"path": "src/b.py"}, "B" * 1_000))
    messages.extend(_make_turn_pair("r3", "read_file", {"path": "src/c.py"}, "C" * 1_000))
    messages.extend(_make_turn_pair("s10", "run_sql_readonly", {"sql": "SELECT 10"}, "res 10"))
    messages.extend(_make_turn_pair("s11", "run_sql_readonly", {"sql": "SELECT 11"}, "res 11"))
    state = _make_state(turn=11, messages=messages)

    tc = ToolCall(id="s11", name="run_sql_readonly", arguments={"sql": "SELECT 11"})
    res = ToolResult(tool_call_id="s11", name="run_sql_readonly", output="ok")
    compactor.on_post_tool_use(state, tc, res)

    assert _tool_output(state, "r1").startswith(FOLDED_MARKER)
    assert not _tool_output(state, "r2").startswith(FOLDED_MARKER)
    assert not _tool_output(state, "r3").startswith(FOLDED_MARKER)

    first_messages = [m.model_copy(deep=True) for m in state.messages]
    first_meta = json.loads(json.dumps(state.metadata))
    compactor.on_post_tool_use(state, tc, res)
    assert state.messages == first_messages
    assert state.metadata == first_meta


def test_compactor_evicts_all_pins_when_post_fold_base_exceeds_total_cap(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    compactor = ContextCompactorHook(workspace_root=ws, recent_turns_to_keep=2)

    messages: list[Message] = [Message(role="user", content="P" * 48_001)]
    messages.extend(_make_turn_pair("r1", "read_file", {"path": "src/a.py"}, "def a(): return 1"))
    messages.extend(_make_turn_pair("s10", "run_sql_readonly", {"sql": "SELECT 10"}, "res 10"))
    messages.extend(_make_turn_pair("s11", "run_sql_readonly", {"sql": "SELECT 11"}, "res 11"))
    state = _make_state(turn=11, messages=messages)

    compactor.on_post_tool_use(
        state,
        ToolCall(id="s11", name="run_sql_readonly", arguments={"sql": "SELECT 11"}),
        ToolResult(tool_call_id="s11", name="run_sql_readonly", output="ok"),
    )

    assert _tool_output(state, "r1").startswith(FOLDED_MARKER)


def test_compactor_pin_total_chars_cap_zero_disables_pinning(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    compactor = ContextCompactorHook(
        workspace_root=ws,
        limits=LimitsPolicy(compactor_pin_total_chars_cap=0),
        recent_turns_to_keep=2,
    )

    messages: list[Message] = [Message(role="user", content="Investigate")]
    messages.extend(_make_turn_pair("r1", "read_file", {"path": "src/a.py"}, "x"))
    messages.extend(_make_turn_pair("s10", "run_sql_readonly", {"sql": "SELECT 10"}, "res 10"))
    messages.extend(_make_turn_pair("s11", "run_sql_readonly", {"sql": "SELECT 11"}, "res 11"))
    state = _make_state(turn=11, messages=messages)

    compactor.on_post_tool_use(
        state,
        ToolCall(id="s11", name="run_sql_readonly", arguments={"sql": "SELECT 11"}),
        ToolResult(tool_call_id="s11", name="run_sql_readonly", output="ok"),
    )

    assert _tool_output(state, "r1").startswith(FOLDED_MARKER)


def test_compactor_keeps_negative_delta_short_read_at_total_cap(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    compactor = ContextCompactorHook(workspace_root=ws, recent_turns_to_keep=2)

    short_read = "# a (lines 1-1 of 1)\n1: x"
    messages: list[Message] = [Message(role="user", content="P" * 47_937)]
    messages.extend(_make_turn_pair("r_old", "read_file", {"path": "src/a.py"}, short_read))
    messages.extend(_make_turn_pair("s10", "run_sql_readonly", {"sql": "SELECT 10"}, "res 10"))
    messages.extend(_make_turn_pair("s11", "run_sql_readonly", {"sql": "SELECT 11"}, "res 11"))
    assert sum(len(m.content) for m in messages) == 47_974
    state = _make_state(turn=11, messages=messages)

    compactor.on_post_tool_use(
        state,
        ToolCall(id="s11", name="run_sql_readonly", arguments={"sql": "SELECT 11"}),
        ToolResult(tool_call_id="s11", name="run_sql_readonly", output=""),
    )

    r_old_out = _tool_output(state, "r_old")
    assert not r_old_out.startswith(FOLDED_MARKER)
    assert len(r_old_out) == 25
    total_chars = sum(len(m.content) for m in state.messages)
    assert total_chars == 47_974
    assert total_chars <= 48_000


def test_compactor_eviction_skips_negative_delta_oldest_pin(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    compactor = ContextCompactorHook(workspace_root=ws, recent_turns_to_keep=2)

    messages: list[Message] = [Message(role="user", content="P" * 47_832)]
    messages.extend(_make_turn_pair("r_old", "read_file", {"path": "src/a.py"}, "x"))
    messages.extend(_make_turn_pair("r_new", "read_file", {"path": "src/b.py"}, "B" * 1_000))
    messages.extend(_make_turn_pair("s10", "run_sql_readonly", {"sql": "SELECT 10"}, "res 10"))
    messages.extend(_make_turn_pair("s11", "run_sql_readonly", {"sql": "SELECT 11"}, "res 11"))
    state = _make_state(turn=11, messages=messages)

    tc = ToolCall(id="s11", name="run_sql_readonly", arguments={"sql": "SELECT 11"})
    res = ToolResult(tool_call_id="s11", name="run_sql_readonly", output="")
    compactor.on_post_tool_use(state, tc, res)

    r_old_out = _tool_output(state, "r_old")
    assert not r_old_out.startswith(FOLDED_MARKER)
    assert len(r_old_out) == 1
    assert _tool_output(state, "r_new").startswith(FOLDED_MARKER)
    total_chars = sum(len(m.content) for m in state.messages)
    assert total_chars == 47_959
    assert total_chars <= 48_000

    first_messages = [m.model_copy(deep=True) for m in state.messages]
    first_meta = json.loads(json.dumps(state.metadata))
    compactor.on_post_tool_use(state, tc, res)
    assert state.messages == first_messages
    assert state.metadata == first_meta


class _FixedSqlStorage(StorageAdapter):
    def __init__(self, result: SqlQueryResult) -> None:
        self._result = result

    def execute_readonly(self, sql: str) -> SqlQueryResult:
        return self._result

    def data_diff(
        self, prod_db: Path, shadow_db: Path, table_name: str, key_column: str
    ) -> DataDiffSummary:
        raise AssertionError("Read-only probe must not request a data diff")


def test_run_sql_readonly_compact_rows_json_stays_inline_and_parses(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    sql = "SELECT rate_date, currency, usd_rate, source FROM silver_exchange_rates ORDER BY 1, 2"
    rows_28 = [
        [f"2026-01-{day:02d}", "EUR" if day % 2 else "GBP", round(1.05 + day * 0.001, 4), "ecb"]
        for day in range(1, 29)
    ]
    expected_28 = SqlQueryResult(
        sql=sql,
        columns=["rate_date", "currency", "usd_rate", "source"],
        rows=rows_28,
        row_count=28,
        duration_ms=4.2,
    )
    registry_28 = ToolRegistry(workspace_dir=ws, storage_adapter=_FixedSqlStorage(expected_28))
    call_28 = ToolCall(id="sql28", name="run_sql_readonly", arguments={"sql": sql})
    res_28 = registry_28.execute(call_28)
    assert not res_28.is_error, res_28.output
    assert json.loads(res_28.output) == expected_28.model_dump(mode="json")
    assert len(res_28.output.splitlines()) <= 40
    assert len(res_28.output) < 4000

    compactor = ContextCompactorHook(workspace_root=ws)
    state = _make_state(turn=1, messages=_make_turn_pair("sql28", "run_sql_readonly", {"sql": sql}, res_28.output))
    dec = compactor.on_post_tool_use(state, call_28, res_28)
    assert dec.modified_output is None
    assert not res_28.output.startswith("[Output spilled:")

    preview = _json_preview(res_28.output)
    assert "rows=28" in preview
    assert "cols=rate_date,currency,usd_rate,source" in preview
    assert "sample=" in preview

    rows_50 = [
        [f"2026-02-{i:02d}", "USD", round(1.0 + i * 0.001, 4), "ecb"]
        for i in range(1, 51)
    ]
    expected_50 = SqlQueryResult(
        sql=sql,
        columns=["rate_date", "currency", "usd_rate", "source"],
        rows=rows_50,
        row_count=50,
        duration_ms=5.1,
    )
    res_50 = ToolRegistry(workspace_dir=ws, storage_adapter=_FixedSqlStorage(expected_50)).execute(
        ToolCall(id="sql50", name="run_sql_readonly", arguments={"sql": sql})
    )
    assert not res_50.is_error, res_50.output
    assert json.loads(res_50.output) == expected_50.model_dump(mode="json")
    assert len(res_50.output.splitlines()) == 52

    expected_empty = SqlQueryResult(
        sql=sql,
        columns=["rate_date", "currency", "usd_rate", "source"],
        rows=[],
        row_count=0,
        duration_ms=0.8,
    )
    res_empty = ToolRegistry(
        workspace_dir=ws, storage_adapter=_FixedSqlStorage(expected_empty)
    ).execute(ToolCall(id="sql0", name="run_sql_readonly", arguments={"sql": sql}))
    assert not res_empty.is_error, res_empty.output
    assert json.loads(res_empty.output) == expected_empty.model_dump(mode="json")
    assert len(res_empty.output.splitlines()) == 1
    assert res_empty.output == json.dumps(
        expected_empty.model_dump(mode="json"), ensure_ascii=False, separators=(",", ":")
    )


def test_format_sql_result_json_handles_rows_only_payload() -> None:
    from src.tools.registry import _format_sql_result_json

    class _RowsOnly:
        def model_dump(self, *, mode: str = "json") -> dict[str, object]:
            assert mode == "json"
            return {"rows": [[1, "a"], [2, "b"]]}

    formatted = _format_sql_result_json(_RowsOnly())
    assert json.loads(formatted) == {"rows": [[1, "a"], [2, "b"]]}
    assert formatted == '{"rows":[\n[1,"a"],\n[2,"b"]\n]}'


def test_run_sql_readonly_escapes_lone_surrogates_for_utf8_checkpointing(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    sql_result = SqlQueryResult(
        sql="select 1",
        columns=["v"],
        row_count=1,
        duration_ms=0.5,
        rows=[["bad\ud800end"]],
    )
    registry = ToolRegistry(workspace_dir=ws, storage_adapter=_FixedSqlStorage(sql_result))
    call = ToolCall(id="sql_surr", name="run_sql_readonly", arguments={"sql": "select 1"})
    res = registry.execute(call)
    assert not res.is_error, res.output
    res.output.encode("utf-8")
    assert json.loads(res.output)["rows"] == [["bad\ud800end"]]


def test_harness_loop_checkpoints_lone_surrogate_sql_result(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    sql_result = SqlQueryResult(
        sql="select 1",
        columns=["v"],
        row_count=1,
        duration_ms=0.5,
        rows=[["bad\ud800end"]],
    )
    registry = ToolRegistry(workspace_dir=ws, storage_adapter=_FixedSqlStorage(sql_result))
    call = ToolCall(id="sql_surr", name="run_sql_readonly", arguments={"sql": "select 1"})
    model = FakeReplayModelAdapter(
        [
            TurnResponse(tool_calls=[call]),
            TurnResponse(content="Done."),
        ]
    )
    runs_dir = tmp_path / "runs"
    loop = HarnessLoop(
        model_adapter=model,
        tool_registry=registry,
        hooks=HookPipeline(),
        runs_dir=runs_dir,
    )
    state = loop.run(
        IncidentInput(incident_id="INC-SURR", title="Surrogate", summary="SQL lone surrogate"),
        UserContext(role="de"),
        run_id="run-sql-surrogate",
    )
    assert state.status == "AWAITING_APPROVAL"
    state_jsonl = runs_dir / "run-sql-surrogate" / "state.jsonl"
    event_lines = state_jsonl.read_text(encoding="utf-8").splitlines()
    assert len(event_lines) >= 2
    assert all(isinstance(json.loads(line), dict) for line in event_lines)


def test_compactor_keeps_short_non_expanding_source_read_over_max_files_and_max_chars(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    compactor = ContextCompactorHook(workspace_root=ws, recent_turns_to_keep=2)

    short_sql = "select 1 as one"
    messages: list[Message] = [Message(role="user", content="Investigate")]
    messages.extend(
        _make_turn_pair(
            "r_short",
            "read_file",
            {"path": "dbt_project/macros/one.sql"},
            short_sql,
        )
    )
    messages.extend(
        _make_turn_pair(
            "r_missing",
            "read_file",
            {"path": "dbt_project/macros/missing.sql"},
            "File not found: dbt_project/macros/missing.sql",
        )
    )
    # 10 newer reads totaling 17,990 chars (leaves only 10 chars free under max_chars=18,000)
    for idx in range(1, 11):
        messages.extend(
            _make_turn_pair(
                f"big_{idx}",
                "read_file",
                {"path": f"spark_jobs/job_{idx}.py"},
                f"J{idx}=" + ("x" * (1_799 - len(f"J{idx}="))),
            )
        )
    messages.extend(_make_turn_pair("s13", "run_sql_readonly", {"sql": "SELECT 13"}, "res 13"))
    messages.extend(_make_turn_pair("s14", "run_sql_readonly", {"sql": "SELECT 14"}, "res 14"))
    state = _make_state(turn=14, messages=messages)

    compactor.on_post_tool_use(
        state,
        ToolCall(id="s14", name="run_sql_readonly", arguments={"sql": "SELECT 14"}),
        ToolResult(tool_call_id="s14", name="run_sql_readonly", output="ok"),
    )

    assert _tool_output(state, "r_short") == short_sql
    assert _tool_output(state, "r_missing").startswith(FOLDED_MARKER)
    pinned_chars = sum(
        len(m.content)
        for m in state.messages[1:-4]
        if m.role == "tool" and m.tool_name == "read_file" and not m.content.startswith(FOLDED_MARKER)
    )
    assert pinned_chars <= 18_000
    assert sum(len(m.content) for m in state.messages) <= 48_000

    # Control: max_files=0 still disables pinning completely.
    disabled = ContextCompactorHook(
        workspace_root=ws,
        limits=LimitsPolicy(compactor_pin_max_files=0),
        recent_turns_to_keep=2,
    )
    disabled_state = _make_state(
        turn=14, messages=[m.model_copy(deep=True) for m in messages]
    )
    disabled.on_post_tool_use(
        disabled_state,
        ToolCall(id="s14", name="run_sql_readonly", arguments={"sql": "SELECT 14"}),
        ToolResult(tool_call_id="s14", name="run_sql_readonly", output="ok"),
    )
    assert _tool_output(disabled_state, "r_short").startswith(FOLDED_MARKER)


def test_compactor_keeps_short_core_sql_over_manifest_and_max_files(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    compactor = ContextCompactorHook(workspace_root=ws, recent_turns_to_keep=2)

    messages: list[Message] = [Message(role="user", content="Investigate")]
    messages.extend(
        _make_turn_pair(
            "r_stg",
            "read_file",
            {"path": "dbt_project/models/staging/stg_exchange_rates.sql"},
            "SELECT * FROM rates\n" + ("a" * 264),
        )
    )
    messages.extend(
        _make_turn_pair(
            "r_int",
            "read_file",
            {"path": "dbt_project/models/intermediate/int_orders_usd.sql"},
            "SELECT * FROM orders\n" + ("b" * 471),
        )
    )
    messages.extend(
        _make_turn_pair(
            "r_fct",
            "read_file",
            {"path": "dbt_project/models/marts/fct_daily_gmv.sql"},
            "SELECT * FROM gmv\n" + ("c" * 535),
        )
    )
    messages.extend(
        _make_turn_pair(
            "r_manifest",
            "read_file",
            {"path": "incidents/INC-DEMO/raw_sample_manifest.json"},
            "{" + ('"k":' + '"v"').ljust(3_680, " ") + "}",
        )
    )
    # 9 newer repo reads (total non-incident = 12 files, <= 18,000 chars)
    for idx in range(1, 10):
        messages.extend(
            _make_turn_pair(
                f"src_{idx}",
                "read_file",
                {"path": f"spark_jobs/job_{idx}.py"},
                f"def f{idx}():\n    return " + ("d" * 1_400),
            )
        )
    messages.extend(_make_turn_pair("s14", "run_sql_readonly", {"sql": "SELECT 14"}, "res 14"))
    messages.extend(_make_turn_pair("s15", "run_sql_readonly", {"sql": "SELECT 15"}, "res 15"))
    state = _make_state(turn=15, messages=messages)

    compactor.on_post_tool_use(
        state,
        ToolCall(id="s15", name="run_sql_readonly", arguments={"sql": "SELECT 15"}),
        ToolResult(tool_call_id="s15", name="run_sql_readonly", output="ok"),
    )

    for call_id in ("r_stg", "r_int", "r_fct"):
        assert not _tool_output(state, call_id).startswith(FOLDED_MARKER), call_id
    assert _tool_output(state, "r_manifest").startswith(FOLDED_MARKER)
    pinned_chars = sum(
        len(m.content)
        for m in state.messages[1:-4]
        if m.role == "tool" and m.tool_name == "read_file" and not m.content.startswith(FOLDED_MARKER)
    )
    assert pinned_chars <= 18_000
    assert sum(len(m.content) for m in state.messages) <= 48_000

    # Control: when non-incident reads are under max_files and budget fits, manifest stays pinned.
    small_msgs: list[Message] = [Message(role="user", content="Investigate")]
    small_msgs.extend(
        _make_turn_pair(
            "r_manifest",
            "read_file",
            {"path": "incidents/INC-DEMO/raw_sample_manifest.json"},
            '{"rows": 100}' + (" " * 200),
        )
    )
    small_msgs.extend(
        _make_turn_pair("r_src", "read_file", {"path": "spark_jobs/job.py"}, "x = 1\n" * 120)
    )
    small_msgs.extend(_make_turn_pair("s10", "run_sql_readonly", {"sql": "SELECT 10"}, "res 10"))
    small_msgs.extend(_make_turn_pair("s11", "run_sql_readonly", {"sql": "SELECT 11"}, "res 11"))
    small_state = _make_state(turn=11, messages=small_msgs)
    compactor.on_post_tool_use(
        small_state,
        ToolCall(id="s11", name="run_sql_readonly", arguments={"sql": "SELECT 11"}),
        ToolResult(tool_call_id="s11", name="run_sql_readonly", output="ok"),
    )
    assert not _tool_output(small_state, "r_manifest").startswith(FOLDED_MARKER)

    # Control: under total_chars_cap pressure, incident manifest is evicted before older source read.
    evict_msgs: list[Message] = [Message(role="user", content="P" * 46_000)]
    evict_msgs.extend(
        _make_turn_pair("r_sql", "read_file", {"path": "dbt_project/models/a.sql"}, "a" * 500)
    )
    evict_msgs.extend(
        _make_turn_pair(
            "r_manifest",
            "read_file",
            {"path": "incidents/INC-DEMO/raw_sample_manifest.json"},
            "m" * 1_800,
        )
    )
    evict_msgs.extend(_make_turn_pair("s10", "run_sql_readonly", {"sql": "SELECT 10"}, "res 10"))
    evict_msgs.extend(_make_turn_pair("s11", "run_sql_readonly", {"sql": "SELECT 11"}, "res 11"))
    evict_state = _make_state(turn=11, messages=evict_msgs)
    compactor.on_post_tool_use(
        evict_state,
        ToolCall(id="s11", name="run_sql_readonly", arguments={"sql": "SELECT 11"}),
        ToolResult(tool_call_id="s11", name="run_sql_readonly", output="ok"),
    )
    assert not _tool_output(evict_state, "r_sql").startswith(FOLDED_MARKER)
    assert _tool_output(evict_state, "r_manifest").startswith(FOLDED_MARKER)
    assert sum(len(m.content) for m in evict_state.messages) <= 48_000


def test_compactor_preserves_incident_negative_delta_read_at_total_cap(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    compactor = ContextCompactorHook(workspace_root=ws, recent_turns_to_keep=2)

    zero_content = "z" * 113
    tiny_content = "x" * 40
    messages: list[Message] = [Message(role="user", content="P" * 47_447)]
    messages.extend(
        _make_turn_pair("p_old_zero", "read_file", {"path": "dbt_project/models/zero.sql"}, zero_content)
    )
    for idx in range(1, 10):
        messages.extend(
            _make_turn_pair(
                f"p{idx}",
                "read_file",
                {"path": f"dbt_project/models/t{idx}.sql"},
                tiny_content,
            )
        )
    messages.extend(
        _make_turn_pair(
            "inc_tiny",
            "read_file",
            {"path": "incidents/INC-X/state.json"},
            tiny_content,
        )
    )
    messages.extend(_make_turn_pair("recent0", "run_sql_readonly", {"sql": "SELECT 1"}, "12345"))
    messages.extend(_make_turn_pair("recent1", "run_sql_readonly", {"sql": "SELECT 2"}, "12345"))
    assert sum(len(m.content) for m in messages) == 47_970
    state = _make_state(turn=12, messages=messages)

    compactor.on_post_tool_use(
        state,
        ToolCall(id="recent1", name="run_sql_readonly", arguments={"sql": "SELECT 2"}),
        ToolResult(tool_call_id="recent1", name="run_sql_readonly", output="ok"),
    )

    total_chars = sum(len(m.content) for m in state.messages)
    assert total_chars <= 48_000
    assert _tool_output(state, "inc_tiny") == tiny_content
    for idx in range(1, 10):
        assert _tool_output(state, f"p{idx}") == tiny_content

    # Control: positive-delta incident reads remain demoted below 10 primary reads.
    demote_msgs: list[Message] = [Message(role="user", content="Investigate")]
    demote_msgs.extend(
        _make_turn_pair(
            "inc_big",
            "read_file",
            {"path": "incidents/INC-X/raw_sample_manifest.json"},
            "m" * 400,
        )
    )
    for idx in range(1, 11):
        demote_msgs.extend(
            _make_turn_pair(
                f"src_{idx}",
                "read_file",
                {"path": f"spark_jobs/job_{idx}.py"},
                f"def f{idx}(): return " + ("a" * 700),
            )
        )
    demote_msgs.extend(_make_turn_pair("s12", "run_sql_readonly", {"sql": "SELECT 12"}, "res 12"))
    demote_msgs.extend(_make_turn_pair("s13", "run_sql_readonly", {"sql": "SELECT 13"}, "res 13"))
    demote_state = _make_state(turn=13, messages=demote_msgs)
    compactor.on_post_tool_use(
        demote_state,
        ToolCall(id="s13", name="run_sql_readonly", arguments={"sql": "SELECT 13"}),
        ToolResult(tool_call_id="s13", name="run_sql_readonly", output="ok"),
    )
    assert _tool_output(demote_state, "inc_big").startswith(FOLDED_MARKER)


def _make_batched_read_messages(
    items: list[tuple[str, str, str]], *, prompt_len: int = 0
) -> list[Message]:
    messages: list[Message] = [Message(role="user", content="P" * prompt_len)]
    for start in range(0, len(items), 15):
        chunk = items[start : start + 15]
        calls = [ToolCall(id=cid, name="read_file", arguments={"path": path}) for cid, path, _ in chunk]
        messages.append(Message(role="assistant", tool_calls=calls))
        for cid, _, body in chunk:
            messages.append(
                Message(role="tool", tool_call_id=cid, tool_name="read_file", content=body)
            )
    messages.extend(_make_turn_pair("r0", "run_sql_readonly", {"sql": "SELECT 1"}, "12345"))
    messages.extend(_make_turn_pair("r1", "run_sql_readonly", {"sql": "SELECT 2"}, "12345"))
    return messages


def test_compactor_incident_negative_delta_does_not_displace_primary_source_read(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    compactor = ContextCompactorHook(workspace_root=ws, recent_turns_to_keep=2)

    items = [(f"z{idx}", f"dbt_project/z{idx}.sql", "z" * 113) for idx in range(141)]
    items.append(("t47", "dbt_project/t47.sql", "t" * 47))
    items.append(("inc", "incidents/INC-X/tiny.json", "i" * 40))
    items.append(("src", "dbt_project/fct_gmv.sql", "s" * 2_000))
    messages = _make_batched_read_messages(items, prompt_len=9_000)
    state = _make_state(turn=14, messages=messages)

    compactor.on_post_tool_use(
        state,
        ToolCall(id="r1", name="run_sql_readonly", arguments={"sql": "SELECT 2"}),
        ToolResult(tool_call_id="r1", name="run_sql_readonly", output="ok"),
    )

    assert _tool_output(state, "src") == "s" * 2_000
    assert _tool_output(state, "inc") == "i" * 40
    assert _tool_output(state, "t47") == "t" * 47
    assert sum(len(m.content) for m in state.messages) == 27_030


def test_compactor_primary_zero_delta_reads_do_not_starve_incident_negative_delta(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    compactor = ContextCompactorHook(workspace_root=ws, recent_turns_to_keep=2)

    items = [(f"z{idx}", f"dbt_project/z{idx}.sql", "z" * 113) for idx in range(160)]
    items.extend(
        [(f"inc{idx}", f"incidents/INC-X/t{idx}.json", "i" * 40) for idx in range(4)]
    )
    base_msgs = _make_batched_read_messages(items, prompt_len=0)
    prompt_len = 47_970 - sum(len(m.content) for m in base_msgs)
    base_msgs[0] = Message(role="user", content="P" * prompt_len)
    assert sum(len(m.content) for m in base_msgs) == 47_970
    state = _make_state(turn=14, messages=base_msgs)

    compactor.on_post_tool_use(
        state,
        ToolCall(id="r1", name="run_sql_readonly", arguments={"sql": "SELECT 2"}),
        ToolResult(tool_call_id="r1", name="run_sql_readonly", output="ok"),
    )

    assert sum(len(m.content) for m in state.messages) <= 48_000
    for idx in range(4):
        assert _tool_output(state, f"inc{idx}") == "i" * 40


def _build_base_targeted_messages(
    items: list[tuple[str, str, str]], *, base_target: int, batch_size: int = 1
) -> list[Message]:
    messages: list[Message] = [Message(role="user", content="")]
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        calls = [ToolCall(id=cid, name="read_file", arguments={"path": path}) for cid, path, _ in chunk]
        messages.append(Message(role="assistant", tool_calls=calls))
        for cid, _, body in chunk:
            messages.append(
                Message(role="tool", tool_call_id=cid, tool_name="read_file", content=body)
            )
    messages.extend(_make_turn_pair("s0", "run_sql_readonly", {"sql": "SELECT 1"}, "ok"))
    messages.extend(_make_turn_pair("s1", "run_sql_readonly", {"sql": "SELECT 2"}, "ok"))
    from src.hooks.compactor import _fold_tool_message

    folded_mid = sum(len(_fold_tool_message(m)) for m in messages[1:-4] if m.role == "tool")
    recent_len = sum(len(m.content) for m in messages[-4:])
    prompt_len = base_target - folded_mid - recent_len
    assert prompt_len >= 0
    messages[0] = Message(role="user", content="P" * prompt_len)
    return messages


def test_compactor_backfills_negative_delta_incidents_when_positive_evicts(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    compactor = ContextCompactorHook(workspace_root=ws, recent_turns_to_keep=2)

    # ATTACK1a: 5 older 3600C source reads + 4 newer 40C incident delta=-32 reads, base=48050
    a1a_items = [(f"p{i}", f"dbt_project/p{i}.sql", "p" * 3_600) for i in range(5)] + [
        (f"inc{i}", f"incidents/INC-X/t{i}.json", "i" * 40) for i in range(4)
    ]
    a1a_state = _make_state(
        turn=14,
        messages=_build_base_targeted_messages(a1a_items, base_target=48_050),
    )
    compactor.on_post_tool_use(
        a1a_state,
        ToolCall(id="s1", name="run_sql_readonly", arguments={"sql": "SELECT 2"}),
        ToolResult(tool_call_id="s1", name="run_sql_readonly", output="ok"),
    )
    assert sum(len(m.content) for m in a1a_state.messages) == 47_922
    for i in range(4):
        assert _tool_output(a1a_state, f"inc{i}") == "i" * 40

    # ATTACK1c: raw=47870 <= 48000 must not expand past 48000
    a1c_items = [(f"p{i}", f"dbt_project/p{i}.sql", "p" * 120) for i in range(150)] + [
        (f"inc{i}", f"incidents/INC-X/t{i}.json", "i" * 40) for i in range(40)
    ]
    a1c_msgs = _build_base_targeted_messages(a1c_items, base_target=48_100, batch_size=20)
    assert sum(len(m.content) for m in a1c_msgs) <= 48_000
    a1c_state = _make_state(turn=14, messages=a1c_msgs)
    compactor.on_post_tool_use(
        a1c_state,
        ToolCall(id="s1", name="run_sql_readonly", arguments={"sql": "SELECT 2"}),
        ToolResult(tool_call_id="s1", name="run_sql_readonly", output="ok"),
    )
    assert sum(len(m.content) for m in a1c_state.messages) <= 48_000

    # ATTACK2: overflow_small + primary_positive starve incident_negative
    a2_items = (
        [(f"o{i}", f"dbt_project/o{i}.sql", "o" * 600) for i in range(10)]
        + [(f"p{i}", f"dbt_project/p{i}.sql", "p" * 1_200) for i in range(10)]
        + [(f"inc{i}", f"incidents/INC-X/t{i}.json", "i" * 40) for i in range(4)]
    )
    a2_state = _make_state(
        turn=14,
        messages=_build_base_targeted_messages(a2_items, base_target=48_050, batch_size=5),
    )
    compactor.on_post_tool_use(
        a2_state,
        ToolCall(id="s1", name="run_sql_readonly", arguments={"sql": "SELECT 2"}),
        ToolResult(tool_call_id="s1", name="run_sql_readonly", output="ok"),
    )
    assert sum(len(m.content) for m in a2_state.messages) == 47_922
    for i in range(4):
        assert _tool_output(a2_state, f"inc{i}") == "i" * 40

    # ATTACK3: preserves surviving 200C primary_positive alongside backfilled incident_negative
    a3_items = (
        [(f"p{i}", f"dbt_project/p{i}.sql", "p" * 2_000) for i in range(8)]
        + [("p8", "dbt_project/p8.sql", "p" * 1_800)]
        + [("psmall", "dbt_project/small.sql", "s" * 200)]
        + [(f"inc{i}", f"incidents/INC-X/t{i}.json", "i" * 40) for i in range(4)]
    )
    a3_state = _make_state(
        turn=14,
        messages=_build_base_targeted_messages(a3_items, base_target=48_020),
    )
    compactor.on_post_tool_use(
        a3_state,
        ToolCall(id="s1", name="run_sql_readonly", arguments={"sql": "SELECT 2"}),
        ToolResult(tool_call_id="s1", name="run_sql_readonly", output="ok"),
    )
    assert sum(len(m.content) for m in a3_state.messages) == 47_979
    assert _tool_output(a3_state, "psmall") == "s" * 200
    for i in range(4):
        assert _tool_output(a3_state, f"inc{i}") == "i" * 40


def test_compactor_backfills_primary_zero_after_positive_eviction(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    compactor = ContextCompactorHook(workspace_root=ws, recent_turns_to_keep=2)

    # ATTACK4: evicted primary_positive frees budget for 5 primary_zero (113C) reads
    items = [(f"p{i}", f"dbt_project/p{i}.sql", "p" * 3_600) for i in range(5)] + [
        (f"z{i}", f"dbt_project/z{i}.sql", "z" * 113) for i in range(5)
    ]
    state = _make_state(
        turn=14,
        messages=_build_base_targeted_messages(items, base_target=47_950),
    )
    compactor.on_post_tool_use(
        state,
        ToolCall(id="s1", name="run_sql_readonly", arguments={"sql": "SELECT 2"}),
        ToolResult(tool_call_id="s1", name="run_sql_readonly", output="ok"),
    )
    assert sum(len(m.content) for m in state.messages) == 47_950
    for i in range(5):
        assert _tool_output(state, f"z{i}") == "z" * 113


@pytest.mark.parametrize(
    ("name", "sizes", "incident_count", "raw_total", "expected_kept_inc"),
    [
        ("primary", [3_600] * 4 + [3_486, 114], 1, 65_292, 1),
        ("overflow", [114] * 157, 9, 47_970, 8),
    ],
)
def test_compactor_real_tool_registry_positive_saturation_keeps_total_cap(
    tmp_path: Path,
    name: str,
    sizes: list[int],
    incident_count: int,
    raw_total: int,
    expected_kept_inc: int,
) -> None:
    ws = tmp_path / name
    ws.mkdir()
    reg = ToolRegistry(ws)
    src = [(f"dbt_project/{'m' * 62}{i}.sql", n) for i, n in enumerate(sizes)]
    inc = [(f"incidents/t{i}.json", 41) for i in range(incident_count)]
    items = src + inc
    messages: list[Message] = [Message(role="user", content="")]
    for start in range(0, len(items), 21):
        calls: list[ToolCall] = []
        results: list[Message] = []
        for path, length in items[start : start + 21]:
            fp = ws / path
            fp.parent.mkdir(parents=True, exist_ok=True)
            overhead = len(f"# {path} (lines 1-1 of 1)\n1: ")
            fp.write_text("0" if path.startswith("incidents/") else "-" * (length - overhead))
            tc = ToolCall(id=path, name="read_file", arguments={"path": path})
            out = reg.execute(tc)
            assert not out.is_error and len(out.output) == length
            calls.append(tc)
            results.append(Message(role="tool", tool_name=tc.name, tool_call_id=path, content=out.output))
        messages += [Message(role="assistant", tool_calls=calls), *results]
    for i in range(3):
        current = ToolCall(id=f"sql{i}", name="run_sql_readonly", arguments={"sql": "SELECT 1"})
        messages.append(Message(role="assistant", tool_calls=[current]))
        if i < 2:
            messages.append(
                Message(role="tool", tool_call_id=current.id, tool_name=current.name, content="ok")
            )
    messages[0] = Message(
        role="user",
        content="P" * (raw_total - 2 - sum(len(m.content) for m in messages)),
    )
    state = _make_state(turn=(len(items) + 20) // 21 + 3, cost_usd=1.4, messages=messages)
    hook = ContextCompactorHook(workspace_root=ws)
    hook.on_post_tool_use(
        state,
        current,
        ToolResult(tool_call_id=current.id, name=current.name, output="ok"),
    )
    total = sum(len(m.content) for m in state.messages) + 2
    assert total <= 48_000
    kept_inc = sum(
        1
        for m in state.messages
        if m.tool_name == "read_file"
        and m.tool_call_id
        and m.tool_call_id.startswith("incidents/")
        and not m.content.startswith(FOLDED_MARKER)
    )
    assert kept_inc == expected_kept_inc


def test_compactor_phase2_drops_zero_delta_incident_past_max_files_idempotently(
    tmp_path: Path,
) -> None:
    def _text_for(path: str, n: int) -> str:
        return "x" * (n - len(f"# {path} (lines 1-1 of 1)\n1: "))

    # SOL zero_backfill + Neon B1_primary_zero + Neon B2_inc_negative
    reads = (
        [(f"p{i}.sql", "p" * 3_580) for i in range(5)]
        + [(f"z{i}.sql", "z" * 113) for i in range(10)]
        + [("incidents/i.json", "i" + (" " * 32))]
    )
    calls = [ToolCall(id=path, name="read_file", arguments={"path": path}) for path, _ in reads]
    old = [Message(role="tool", tool_call_id=path, tool_name="read_file", content=body) for path, body in reads]
    from src.hooks.compactor import _fold_tool_message

    prompt = 47_999 - 2 - sum(len(_fold_tool_message(m)) for m in old)
    messages: list[Message] = [
        Message(role="user", content="P" * prompt),
        Message(role="assistant", tool_calls=calls),
        *old,
    ]
    for i in range(3):
        current = ToolCall(id=f"s{i}", name="run_sql_readonly", arguments={"sql": "SELECT 1"})
        messages.append(Message(role="assistant", tool_calls=[current]))
        if i < 2:
            messages.append(Message(role="tool", tool_call_id=current.id, tool_name=current.name))
    state = _make_state(turn=14, messages=messages)
    hook = ContextCompactorHook(workspace_root=tmp_path / "ws_z", recent_turns_to_keep=2)
    hook.on_post_tool_use(state, current, ToolResult(tool_call_id=current.id, name=current.name, output="ok"))
    kept1 = [m.tool_call_id for m in state.messages if m.tool_name == "read_file" and not m.content.startswith(FOLDED_MARKER)]
    assert len(kept1) == 10
    assert "incidents/i.json" not in kept1
    fr1 = (state.metadata.get("compaction") or {}).get("fold_runs")
    hook.on_post_tool_use(state, current, ToolResult(tool_call_id=current.id, name=current.name, output="ok"))
    kept2 = [m.tool_call_id for m in state.messages if m.tool_name == "read_file" and not m.content.startswith(FOLDED_MARKER)]
    assert kept2 == kept1
    assert (state.metadata.get("compaction") or {}).get("fold_runs") == fr1

    for label, files, base_target in (
        (
            "b1",
            [(f"dbt_project/p{i}.sql", _text_for(f"dbt_project/p{i}.sql", 3_580)) for i in range(5)]
            + [
                (
                    f"dbt_project/models/intermediate/int_orders_daily_summary_long_{i:02d}.sql",
                    _text_for(
                        f"dbt_project/models/intermediate/int_orders_daily_summary_long_{i:02d}.sql",
                        113,
                    ),
                )
                for i in range(10)
            ]
            + [("incidents/z.json", _text_for("incidents/z.json", 67))],
            47_950,
        ),
        (
            "b2",
            [(f"dbt_project/p{i}.sql", _text_for(f"dbt_project/p{i}.sql", 3_585)) for i in range(5)]
            + [
                (
                    f"incidents/INC-2026-0001/artifact_payload_long_name_000000000_{i:02d}.json",
                    _text_for(
                        f"incidents/INC-2026-0001/artifact_payload_long_name_000000000_{i:02d}.json",
                        95,
                    ),
                )
                for i in range(10)
            ]
            + [("incidents/z.json", _text_for("incidents/z.json", 67))],
            48_050,
        ),
    ):
        ws = tmp_path / label
        ws.mkdir()
        reg = ToolRegistry(ws)
        msgs: list[Message] = [Message(role="user", content="")]
        for i in range(0, len(files), 5):
            chunk = files[i : i + 5]
            bcalls: list[ToolCall] = []
            bres: list[Message] = []
            for fp_rel, body in chunk:
                fp = ws / fp_rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(body)
                tc = ToolCall(id=fp_rel, name="read_file", arguments={"path": fp_rel})
                out = reg.execute(tc)
                assert not out.is_error
                bcalls.append(tc)
                bres.append(Message(role="tool", tool_call_id=fp_rel, tool_name="read_file", content=out.output))
            msgs += [Message(role="assistant", tool_calls=bcalls), *bres]
        for i in range(2):
            tc = ToolCall(id=f"s{i}", name="run_sql_readonly", arguments={"sql": f"SELECT {i}"})
            msgs += [Message(role="assistant", tool_calls=[tc]), Message(role="tool", tool_call_id=tc.id, tool_name=tc.name, content="ok")]
        folded_mid = sum(len(_fold_tool_message(m)) for m in msgs[1:-4] if m.role == "tool")
        recent_len = sum(len(m.content) for m in msgs[-4:])
        msgs[0] = Message(role="user", content="P" * (base_target - folded_mid - recent_len))
        st = _make_state(turn=14, messages=msgs)
        hk = ContextCompactorHook(workspace_root=ws, recent_turns_to_keep=2)
        pe, rs = hk._fold_window_bounds(st.messages)
        tc_last = ToolCall(id="s1", name="run_sql_readonly", arguments={"sql": "SELECT 1"})
        tr_last = ToolResult(tool_call_id="s1", name="run_sql_readonly", output="ok")
        hk.on_post_tool_use(st, tc_last, tr_last)
        k1 = [m.tool_call_id for m in st.messages[pe:rs] if m.role == "tool" and not m.content.startswith(FOLDED_MARKER)]
        fr_before = (st.metadata.get("compaction") or {}).get("fold_runs")
        hk.on_post_tool_use(st, tc_last, tr_last)
        k2 = [m.tool_call_id for m in st.messages[pe:rs] if m.role == "tool" and not m.content.startswith(FOLDED_MARKER)]
        assert len(k1) == 10, label
        assert "incidents/z.json" not in k1, label
        assert k2 == k1, label
        assert (st.metadata.get("compaction") or {}).get("fold_runs") == fr_before, label


def test_compactor_phase2_evicts_primary_zero_to_fit_negative_delta_backfill(
    tmp_path: Path,
) -> None:
    def _text_for(path: str, n: int) -> str:
        return "x" * (n - len(f"# {path} (lines 1-1 of 1)\n1: "))

    from src.hooks.compactor import _fold_tool_message

    ws = tmp_path / "real_a"
    ws.mkdir()
    reg = ToolRegistry(ws)
    p_inc = "incidents/INC-2026-0001/long_incident_manifest_0123456789.json"
    files = (
        [
            (
                f"dbt_project/models/staging/stg_very_long_model_name_0000000_{i:03d}.sql",
                _text_for(
                    f"dbt_project/models/staging/stg_very_long_model_name_0000000_{i:03d}.sql",
                    112,
                ),
            )
            for i in range(159)
        ]
        + [
            ("dbt_project/models/m0.sql", _text_for("dbt_project/models/m0.sql", 72)),
            ("p.sql", _text_for("p.sql", 58)),
            (p_inc, _text_for(p_inc, 95)),
            ("z.sql", _text_for("z.sql", 56)),
        ]
    )
    msgs: list[Message] = [Message(role="user", content="")]
    for i in range(0, len(files), 20):
        chunk = files[i : i + 20]
        calls: list[ToolCall] = []
        res: list[Message] = []
        for fp_rel, body in chunk:
            fp = ws / fp_rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(body)
            tc = ToolCall(id=fp_rel, name="read_file", arguments={"path": fp_rel})
            out = reg.execute(tc)
            assert not out.is_error
            calls.append(tc)
            res.append(Message(role="tool", tool_call_id=fp_rel, tool_name="read_file", content=out.output))
        msgs += [Message(role="assistant", tool_calls=calls), *res]
    for i in range(2):
        tc = ToolCall(id=f"s{i}", name="run_sql_readonly", arguments={"sql": f"SELECT {i}"})
        msgs += [Message(role="assistant", tool_calls=[tc]), Message(role="tool", tool_call_id=tc.id, tool_name=tc.name, content="ok")]
    folded_mid = sum(len(_fold_tool_message(m)) for m in msgs[1:-4] if m.role == "tool")
    recent_len = sum(len(m.content) for m in msgs[-4:])
    msgs[0] = Message(role="user", content="P" * (48_170 - folded_mid - recent_len))
    assert sum(len(m.content) for m in msgs) == 47_992
    state = _make_state(turn=14, messages=msgs)
    hook = ContextCompactorHook(workspace_root=ws, recent_turns_to_keep=2)
    hook.on_post_tool_use(
        state,
        ToolCall(id="s1", name="run_sql_readonly", arguments={"sql": "SELECT 1"}),
        ToolResult(tool_call_id="s1", name="run_sql_readonly", output="ok"),
    )
    assert sum(len(m.content) for m in state.messages) == 47_990
    assert not _tool_output(state, p_inc).startswith(FOLDED_MARKER)
    assert _tool_output(state, "z.sql").startswith(FOLDED_MARKER)


def test_compactor_retries_negative_backfill_when_first_choice_exceeds_total_cap(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    registry = ToolRegistry(workspace)
    small_saving = "incidents/INC-1/manifest_with_long_stem_123456789.json"
    large_saving = "incidents/INC-1/strong_manifest.json"
    reads = [
        (f"dbt_project/models/staging/stg_very_long_model_name_0000000_{i:03d}.sql", 112)
        for i in range(159)
    ] + [
        ("dbt_project/models/one_small_model.sql", 75),
        ("p.sql", 61),
        (large_saving, 61),
        (small_saving, 100),
        ("z.sql", 56),
    ]
    items: list[tuple[str, str, str]] = []
    for path, size in reads:
        file = workspace / path
        file.parent.mkdir(parents=True, exist_ok=True)
        header = f"# {path} (lines 1-1 of 1)\n1: "
        body = "x" * (size - len(header))
        if file.suffix == ".json":
            body = '"' + body[2:] + '"'
        file.write_text(body, encoding="utf-8")
        call = ToolCall(id=path, name="read_file", arguments={"path": path})
        result = registry.execute(call)
        assert not result.is_error
        assert len(result.output) == size
        items.append((path, path, result.output))

    current = ToolCall(id="pending", name="run_sql_readonly", arguments={"sql": "SELECT 1"})
    pending = ToolResult(tool_call_id=current.id, name=current.name, output="ok")
    pending_chars = len(pending.output)
    # The total cap includes the current result, which has not been appended yet.
    messages = _build_base_targeted_messages(
        items,
        base_target=48_183 - pending_chars,
        batch_size=20,
    )
    messages.append(Message(role="assistant", tool_calls=[current]))
    assert sum(len(message.content) for message in messages) + pending_chars == 47_983
    state = _make_state(turn=14, messages=messages)
    hook = ContextCompactorHook(workspace_root=workspace, recent_turns_to_keep=2)

    hook.on_post_tool_use(state, current, pending)

    first_contents = [message.content for message in state.messages]
    total_chars = sum(len(content) for content in first_contents) + pending_chars
    assert total_chars <= 48_000
    assert len(_tool_output(state, large_saving)) == 61
    assert _tool_output(state, small_saving).startswith(FOLDED_MARKER)
    pinned_chars = sum(
        len(message.content)
        for message in state.messages
        if message.tool_name == "read_file" and not message.content.startswith(FOLDED_MARKER)
    )
    assert pinned_chars <= 18_000
    fold_runs = state.metadata["compaction"]["fold_runs"]
    hook.on_post_tool_use(state, current, pending)
    assert [message.content for message in state.messages] == first_contents
    assert state.metadata["compaction"]["fold_runs"] == fold_runs
