from __future__ import annotations

import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from src.adapters.model_adapter import FakeReplayModelAdapter
from src.core.context import (
    CheckpointStore,
    IncidentInput,
    RunState,
    ToolCall,
    UserContext,
)
from src.core.loop import HarnessLoop
from src.core.policy import load_policies
from src.core.worktree import RunWorktreeManager
from src.hooks.sql_guard import SqlGuardHook, parse_single_statement, unwrap_explain
from src.tools import registry as registry_module
from src.tools.registry import (
    MAX_GIT_OUTPUT_BYTES,
    MAX_GREP_FILE_BYTES,
    MAX_PATCH_BYTES,
    MAX_READ_OUTPUT_BYTES,
    ToolRegistry,
)


def _state(role: str = "de", run_id: str = "run-p2-runtime") -> RunState:
    return RunState(
        run_id=run_id,
        incident=IncidentInput(
            incident_id="INC-P2-RUNTIME",
            title="P2 runtime regression",
            summary="P2 runtime regression scenario",
        ),
        user_context=UserContext(role=role),
    )


def _sql_call(sql: str, *, engine: str | None = None) -> ToolCall:
    arguments: dict[str, Any] = {"sql": sql}
    if engine is not None:
        arguments["engine"] = engine
    return ToolCall(id="sql-p2", name="run_sql_readonly", arguments=arguments)


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "README.md").write_text("p2 runtime\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "p2@example.com"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "P2 Runtime"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-q", "-m", "initial"],
        cwd=repo,
        check=True,
        capture_output=True,
    )


def test_p2_5_model_exception_persists_failed_error_and_reraises(
    tmp_path: Path,
) -> None:
    def crash(_request: Any) -> Any:
        raise RuntimeError(
            "LLM upstream failed at https://alice:super-secret@example.com/v1"
        )

    runs_dir = tmp_path / "runs"
    loop = HarnessLoop(
        model_adapter=FakeReplayModelAdapter(crash),
        tool_registry=ToolRegistry(workspace_dir=tmp_path),
        runs_dir=runs_dir,
    )
    with pytest.raises(RuntimeError, match="LLM upstream failed"):
        loop.run(
            IncidentInput(
                incident_id="INC-P2-5",
                title="Provider failure",
                summary="Simulate provider crash",
            ),
            UserContext(role="de"),
            run_id="run-p2-5",
        )

    store = CheckpointStore(runs_dir, "run-p2-5")
    events = store.read_events()
    latest = store.load_latest()
    assert latest.status == "FAILED_ERROR"
    assert events[-1]["event_type"] == "run_failed"
    last_error = latest.metadata["last_error"]
    assert "RuntimeError" in last_error
    assert "super-secret" not in last_error
    assert "https://***@example.com/v1" in last_error


def test_p2_6_read_file_streams_slice_and_caps_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    large_file = workspace / "large.txt"
    large_file.write_text(
        "".join(f"line-{index}-" + "x" * 40 + "\n" for index in range(1, 2001)),
        encoding="utf-8",
    )

    def forbid_read_text(*_args: Any, **_kwargs: Any) -> str:
        raise AssertionError("read_file must stream instead of loading the full file")

    monkeypatch.setattr(Path, "read_text", forbid_read_text)
    registry = ToolRegistry(workspace_dir=workspace)
    result = registry.execute(
        ToolCall(
            id="r-slice",
            name="read_file",
            arguments={"path": "large.txt", "start_line": 1500, "end_line": 1502},
        )
    )
    assert result.is_error is False, result.output
    assert "lines 1500-1502 of 2000" in result.output
    assert "1500: line-1500-" in result.output
    assert "1502: line-1502-" in result.output
    assert "1499:" not in result.output
    assert "1503:" not in result.output

    huge_line = workspace / "huge-line.txt"
    huge_line.write_text("z" * (MAX_READ_OUTPUT_BYTES + 4096), encoding="utf-8")
    huge_result = registry.execute(
        ToolCall(
            id="r-huge",
            name="read_file",
            arguments={"path": "huge-line.txt", "start_line": 1, "end_line": 1},
        )
    )
    assert huge_result.is_error is False
    assert len(huge_result.output.encode("utf-8")) <= MAX_READ_OUTPUT_BYTES
    assert huge_result.output.endswith("\n... (output truncated)")


def test_p2_6_grep_prunes_dirs_skips_large_files_and_guards_patterns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "needle.txt").write_text("first NEEDLE match\n", encoding="utf-8")
    (workspace / ".git").mkdir()
    (workspace / ".git" / "hidden.txt").write_text("NEEDLE in git\n", encoding="utf-8")
    (workspace / "lakehouse").mkdir()
    (workspace / "lakehouse" / "ignored.txt").write_text(
        "NEEDLE in lakehouse\n", encoding="utf-8"
    )
    big_file = workspace / "big.txt"
    with big_file.open("wb") as handle:
        handle.write(b"NEEDLE at start\n")
        handle.truncate(MAX_GREP_FILE_BYTES + 1)

    def forbid_rglob(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("grep_search must prune with os.walk instead of rglob")

    monkeypatch.setattr(Path, "rglob", forbid_rglob)
    registry = ToolRegistry(workspace_dir=workspace)
    result = registry.execute(
        ToolCall(
            id="g-pruned",
            name="grep_search",
            arguments={"pattern": "NEEDLE", "path": "."},
        )
    )
    assert result.is_error is False, result.output
    assert "needle.txt:1: first NEEDLE match" in result.output
    assert "big.txt" not in result.output
    assert ".git" not in result.output
    assert "lakehouse" not in result.output

    too_long = registry.execute(
        ToolCall(
            id="g-long",
            name="grep_search",
            arguments={"pattern": "a" * 513, "path": "."},
        )
    )
    assert too_long.is_error is True
    assert "Pattern is too long" in too_long.output

    catastrophic = registry.execute(
        ToolCall(
            id="g-catastrophic",
            name="grep_search",
            arguments={"pattern": "(a+)+", "path": "."},
        )
    )
    assert catastrophic.is_error is True
    assert "catastrophic backtracking" in catastrophic.output


def test_p2_6_git_inspect_applies_timeout_and_caps_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append({"cmd": cmd, **kwargs})
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout="g" * (MAX_GIT_OUTPUT_BYTES + 2048),
            stderr="",
        )

    monkeypatch.setattr(registry_module.subprocess, "run", fake_run)
    registry = ToolRegistry(workspace_dir=tmp_path)
    result = registry.execute(
        ToolCall(
            id="git-cap",
            name="git_inspect",
            arguments={"subcommand": "log", "args": ["--oneline", "-n", "1"]},
        )
    )
    assert result.is_error is False
    assert len(result.output.encode("utf-8")) <= MAX_GIT_OUTPUT_BYTES
    assert result.output.endswith("\n... (output truncated)")
    assert len(calls) == 1
    assert calls[0]["timeout"] == 30.0


def test_p2_6_apply_patch_caps_patch_size_and_passes_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "a.txt").write_text("old\n", encoding="utf-8")
    calls: list[dict[str, Any]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append({"cmd": cmd, **kwargs})
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(registry_module.subprocess, "run", fake_run)
    registry = ToolRegistry(workspace_dir=workspace)
    oversized = registry.execute(
        ToolCall(
            id="patch-big",
            name="apply_patch",
            arguments={"patch": "x" * (MAX_PATCH_BYTES + 1)},
        )
    )
    assert oversized.is_error is True
    assert "exceeds maximum size" in oversized.output
    assert calls == []

    valid_patch = (
        "--- a/a.txt\n"
        "+++ b/a.txt\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n"
    )
    applied = registry.execute(
        ToolCall(
            id="patch-ok",
            name="apply_patch",
            arguments={"patch": valid_patch},
        )
    )
    assert applied.is_error is False, applied.output
    assert len(calls) == 2
    assert all(call["timeout"] == 30.0 for call in calls)


def test_p2_6_concurrent_worktree_creation_is_serialized(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    runs_dir = tmp_path / "runs"
    run_ids = [f"run-concurrent-{index}" for index in range(6)]

    with ThreadPoolExecutor(max_workers=len(run_ids)) as executor:
        worktrees = list(
            executor.map(
                lambda run_id: RunWorktreeManager.create(repo, runs_dir, run_id),
                run_ids,
            )
        )

    assert len({path.resolve() for path in worktrees}) == len(run_ids)
    for worktree in worktrees:
        assert worktree.is_dir()
        assert (worktree / "README.md").read_text(encoding="utf-8") == "p2 runtime\n"
    assert not (repo / ".git" / "index.lock").exists()
    for worktree in worktrees:
        RunWorktreeManager.cleanup(repo, worktree)


def test_p2_7_explain_analyze_row_query_is_rewritten_with_default_limit(
    tmp_path: Path,
) -> None:
    hook = SqlGuardHook(policies=load_policies(), workspace_dir=tmp_path / "workspace")
    state = _state("de")

    decision = hook.on_pre_tool_use(
        state,
        _sql_call("EXPLAIN ANALYZE SELECT * FROM silver_users"),
    )
    assert decision.action == "modify", decision
    rewritten_sql = decision.modified_arguments["sql"]
    assert "LIMIT 50" in rewritten_sql
    reparsed = parse_single_statement(rewritten_sql)
    inner = unwrap_explain(reparsed)
    assert inner.args.get("limit") is not None
    assert inner.args["limit"].expression.this == "50"

    partition_decision = hook.on_pre_tool_use(
        state,
        _sql_call(
            "EXPLAIN ANALYZE SELECT * FROM silver_orders "
            "WHERE order_date = '2026-01-01'"
        ),
    )
    assert partition_decision.action == "modify", partition_decision
    assert "LIMIT 50" in partition_decision.modified_arguments["sql"]

    plain_explain = hook.on_pre_tool_use(
        state,
        _sql_call("EXPLAIN SELECT * FROM silver_users"),
    )
    assert plain_explain.action == "allow", plain_explain

    aggregate_analyze = hook.on_pre_tool_use(
        state,
        _sql_call("EXPLAIN ANALYZE SELECT COUNT(*) FROM silver_users"),
    )
    assert aggregate_analyze.action == "allow", aggregate_analyze

    over_limit = hook.on_pre_tool_use(
        state,
        _sql_call(
            "EXPLAIN ANALYZE SELECT * FROM silver_orders "
            "WHERE order_date = '2026-01-01' LIMIT 999"
        ),
    )
    assert over_limit.action == "block", over_limit


def test_p2_7_explain_analyze_with_spark_dialect_rewrites_cleanly(
    tmp_path: Path,
) -> None:
    hook = SqlGuardHook(policies=load_policies(), workspace_dir=tmp_path / "workspace")
    decision = hook.on_pre_tool_use(
        _state("de"),
        _sql_call(
            "EXPLAIN ANALYZE SELECT * FROM silver_users",
            engine="spark",
        ),
    )
    assert decision.action == "modify", decision
    rewritten = decision.modified_arguments["sql"]
    assert rewritten.upper().startswith("EXPLAIN ANALYZE")
    assert "LIMIT 50" in rewritten.upper()
    parse_single_statement(rewritten, dialect="spark")
