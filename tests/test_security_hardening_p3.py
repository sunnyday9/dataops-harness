from __future__ import annotations

import json
import os
import re
import subprocess
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

import src.hooks.stop_gate as stop_gate_module
from src.adapters.feishu_approval import (
    DEFAULT_FEISHU_API_RESPONSE_MAX_BYTES,
    FeishuApiError,
    FeishuConfig,
    FeishuOpenApiClient,
)
from src.core.context import (
    IncidentInput,
    RunState,
    ToolCall,
    ToolResult,
    UserContext,
)
from src.core.policy import AntiThrashPolicy, load_policies
from src.core.rca import ShadowVerificationResult
from src.core.worktree import RunWorktreeManager
from src.hooks.anti_thrash import AntiThrashHook
from src.hooks.pii_redactor import PiiRedactorHook
from src.hooks.stop_gate import StopGateHook

REPO_ROOT = Path(__file__).resolve().parent.parent


class _FeishuHttpState:
    def __init__(self) -> None:
        self.redirect_hits = 0
        self.target_hits = 0
        self.target_auth_headers: list[str | None] = []
        self.large_size = 65


class _FeishuHttpHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or "0")
        if length > 0:
            self.rfile.read(length)
        state: _FeishuHttpState = self.server.state  # type: ignore[attr-defined]
        if self.path == "/redirect":
            state.redirect_hits += 1
            body = b'{"code":0,"msg":"moved"}'
            self.send_response(302)
            self.send_header("Location", "/target")
        elif self.path == "/target":
            state.target_hits += 1
            state.target_auth_headers.append(self.headers.get("Authorization"))
            body = b'{"code":0}'
            self.send_response(200)
        elif self.path == "/large":
            body = b"x" * state.large_size
            self.send_response(200)
        else:
            body = b"x" * state.large_size
            self.send_response(500)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _FeishuTestServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


@contextmanager
def _running_feishu_server(state: _FeishuHttpState) -> Iterator[str]:
    server = _FeishuTestServer(("127.0.0.1", 0), _FeishuHttpHandler)
    server.state = state  # type: ignore[attr-defined]
    host, port = server.server_address[:2]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


def _feishu_config(base_url: str) -> FeishuConfig:
    return FeishuConfig(
        app_id="p3-app",
        app_secret="p3-app-secret",
        verification_token="p3-verification-token",
        encrypt_key="p3-encrypt-key",
        approval_chat_id="p3-chat",
        api_base_url=base_url,
    )


def test_p3_1_feishu_blocks_redirects_and_bounds_response_and_error_bodies() -> None:
    state = _FeishuHttpState()
    with _running_feishu_server(state) as base_url:
        client = FeishuOpenApiClient(
            _feishu_config(base_url),
            timeout_seconds=2.0,
            max_response_bytes=64,
        )
        with pytest.raises(FeishuApiError) as redirect_exc:
            client._request_json(
                f"{base_url}/redirect",
                {},
                {"Authorization": "Bearer p3-secret-token"},
            )
        assert redirect_exc.value.code == "redirect_blocked"
        assert state.redirect_hits == 1
        assert state.target_hits == 0
        assert state.target_auth_headers == []
        assert "p3-secret-token" not in str(redirect_exc.value)

        with pytest.raises(FeishuApiError) as response_exc:
            client._request_json(f"{base_url}/large", {}, {})
        assert response_exc.value.code == "response_too_large"
        assert "64" in str(response_exc.value)

        with pytest.raises(FeishuApiError) as error_exc:
            client._request_json(f"{base_url}/large-error", {}, {})
        assert error_exc.value.code == "response_too_large"
        assert "64" in str(error_exc.value)

    assert DEFAULT_FEISHU_API_RESPONSE_MAX_BYTES == 4 * 1024 * 1024


def test_p3_2_dockerfile_supports_optional_uv_extras_after_python_flag() -> None:
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert 'ARG UV_EXTRAS=""' in dockerfile
    sync_line = next(line for line in dockerfile.splitlines() if "uv sync" in line)
    python_flag = "--python /usr/local/bin/python3.12"
    assert python_flag in sync_line
    assert "${UV_EXTRAS}" in sync_line
    assert sync_line.index("${UV_EXTRAS}") > sync_line.index(python_flag)


def _init_git_repo(repo: Path) -> None:
    (repo / "models").mkdir(parents=True, exist_ok=True)
    (repo / "models" / "m.sql").write_text("SELECT 1 AS x\n", encoding="utf-8")
    (repo / "dbt_project.yml").write_text(
        'name: p3_app\nmodel-paths: ["models"]\n', encoding="utf-8"
    )
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "p3@example.com"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "P3 Tests"],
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


def _fix_state(run_id: str) -> RunState:
    return RunState(
        run_id=run_id,
        incident=IncidentInput(
            incident_id="INC-P3-STOP",
            title="P3 stop gate",
            summary="Stop gate regression scenario",
        ),
        user_context=UserContext(role="de", resolution_mode="fix"),
    )


def _rca_json() -> str:
    return json.dumps(
        {
            "incident_id": "INC-P3-STOP",
            "root_cause_summary": "The model emitted an incorrect expression.",
            "affected_assets": ["m"],
            "evidence": ["shadow verification failed"],
            "engine": "dbt",
            "proposed_fix_summary": "Correct the model expression.",
            "patched_files": ["models/m.sql"],
            "confidence": "high",
        }
    )


class _PassingVerifier:
    def __init__(self, runs_dir: Path) -> None:
        self.runs_dir = runs_dir

    def verify(self, run_id: str, worktree_dir: Path) -> ShadowVerificationResult:
        return ShadowVerificationResult(
            passed=True,
            run_id=run_id,
            worktree_path=str(worktree_dir),
            backend_name="p3_stub",
            shadow_schema="p3_shadow",
            changed_files=["models/m.sql"],
            dbt_run_ok=True,
            dbt_test_ok=True,
        )


def test_p3_3_2_stop_gate_rejects_whitespace_diff_before_writing_packet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    runs_dir = tmp_path / "runs"
    run_id = "run-p3-empty-diff"
    wt = RunWorktreeManager.create(repo, runs_dir, run_id)
    hook = StopGateHook(
        verifier=_PassingVerifier(runs_dir),
        worktree_dir=wt,
        runs_dir=runs_dir,
    )
    state = _fix_state(run_id)

    decision = hook.on_stop(state, _rca_json())
    assert decision.allow_stop is False
    assert "non-empty unified diff" in decision.feedback_message.lower()
    packet_path = runs_dir / run_id / "approval_packet.json"
    assert not packet_path.exists()
    assert "approval_packet" not in state.metadata

    monkeypatch.setattr(
        RunWorktreeManager,
        "unified_diff",
        classmethod(lambda cls, worktree: " \n\t \n"),
    )
    whitespace_state = _fix_state(run_id)
    whitespace_decision = hook.on_stop(whitespace_state, _rca_json())
    assert whitespace_decision.allow_stop is False
    assert "non-empty unified diff" in whitespace_decision.feedback_message.lower()
    assert not packet_path.exists()
    assert "approval_packet" not in whitespace_state.metadata


def test_p3_3_2_stop_gate_writes_packet_atomically_and_cleans_temp_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    runs_dir = tmp_path / "runs"
    run_id = "run-p3-atomic"
    wt = RunWorktreeManager.create(repo, runs_dir, run_id)
    (wt / "models" / "m.sql").write_text("SELECT 2 AS x\n", encoding="utf-8")
    hook = StopGateHook(
        verifier=_PassingVerifier(runs_dir),
        worktree_dir=wt,
        runs_dir=runs_dir,
    )
    packet_path = runs_dir / run_id / "approval_packet.json"

    class _FailingReplaceOs:
        def __getattr__(self, name: str) -> Any:
            return getattr(os, name)

        def replace(self, src: str, dst: str) -> None:
            del src, dst
            raise OSError("simulated atomic replace failure")

    failing_state = _fix_state(run_id)
    with monkeypatch.context() as scoped:
        scoped.setattr(stop_gate_module, "os", _FailingReplaceOs())
        with pytest.raises(OSError, match="simulated atomic replace failure"):
            hook.on_stop(failing_state, _rca_json())
    assert not packet_path.exists()
    run_dir = runs_dir / run_id
    if run_dir.exists():
        assert not [path for path in run_dir.iterdir() if path.name.endswith(".tmp")]
    assert "approval_packet" not in failing_state.metadata

    success_state = _fix_state(run_id)
    decision = hook.on_stop(success_state, _rca_json())
    assert decision.allow_stop is True
    assert decision.target_status == "AWAITING_APPROVAL"
    packet = json.loads(packet_path.read_text(encoding="utf-8"))
    assert packet["run_id"] == run_id
    assert "SELECT 2 AS x" in packet["unified_diff"]
    assert not [path for path in run_dir.iterdir() if path.name.endswith(".tmp")]
    assert success_state.metadata["approval_packet_path"] == str(packet_path)


def _run_state(role: str = "de", run_id: str = "run-p3-hooks") -> RunState:
    return RunState(
        run_id=run_id,
        incident=IncidentInput(
            incident_id="INC-P3-HOOKS",
            title="P3 hook regression",
            summary="Hook regression scenario",
        ),
        user_context=UserContext(role=role, resolution_mode="fix"),
    )


def test_p3_3_3_anti_thrash_prefers_identical_error_reason_over_generic_stagnation() -> None:
    hook = AntiThrashHook(policy=AntiThrashPolicy())
    state = _run_state(run_id="run-p3-thrash-identical")
    first_call = ToolCall(id="e1", name="run_sql_readonly", arguments={"sql": "SELECT bad1"})
    second_call = ToolCall(id="e2", name="run_sql_readonly", arguments={"sql": "SELECT bad2"})
    first = hook.on_post_tool_use(
        state,
        first_call,
        ToolResult(
            tool_call_id="e1",
            name="run_sql_readonly",
            output="same syntax error",
            is_error=True,
        ),
    )
    assert first.abort_status is None and not first.injected_messages
    second = hook.on_post_tool_use(
        state,
        second_call,
        ToolResult(
            tool_call_id="e2",
            name="run_sql_readonly",
            output="same syntax error",
            is_error=True,
        ),
    )
    assert second.abort_status is None
    assert len(second.injected_messages) == 1
    message = second.injected_messages[0].content
    assert "Identical error repeated 2x" in message
    assert "Error stagnation" not in message

    generic_hook = AntiThrashHook(policy=AntiThrashPolicy())
    generic_state = _run_state(run_id="run-p3-thrash-generic")
    generic_hook.on_post_tool_use(
        generic_state,
        first_call,
        ToolResult(
            tool_call_id="e1",
            name="run_sql_readonly",
            output="first error",
            is_error=True,
        ),
    )
    generic = generic_hook.on_post_tool_use(
        generic_state,
        second_call,
        ToolResult(
            tool_call_id="e2",
            name="run_sql_readonly",
            output="different error",
            is_error=True,
        ),
    )
    assert generic.injected_messages
    assert "Error stagnation" in generic.injected_messages[0].content


def test_p3_3_4_pii_redactor_recursively_redacts_all_structured_json_strings() -> None:
    redactor = PiiRedactorHook(policies=load_policies())
    state = _run_state(run_id="run-p3-pii")
    payload = {
        "sql": "SELECT 'alice@example.com' AS email",
        "columns": ["email", "secret_col@example.com", "notes"],
        "rows": [
            [
                "alice@example.com",
                {
                    "phone": "13812345678",
                    "contact": "bob@corp.org",
                    "nested": [{"id": "NID-123456-99"}],
                    "score": 7,
                },
                42,
            ],
            {
                "email": "carol@example.com",
                "notes": ["dave@example.com", 9, {"msg": "ssn 123-45-6789"}],
                "count": 3,
            },
            ["plain@example.com", "x", "y"],
        ],
        "error": "failed for alice@example.com at +1-415-555-0199",
        "message": {"detail": "NID-123456-99", "attempts": 2},
        "row_count": 3,
        "meta": {"nested": [{"note": "carol@example.com"}], "ok": True},
    }
    call = ToolCall(id="pii-1", name="run_sql_readonly", arguments={"sql": "SELECT 1"})
    result = ToolResult(
        tool_call_id="pii-1",
        name="run_sql_readonly",
        output=json.dumps(payload),
    )
    decision = redactor.on_post_tool_use(state, call, result)
    assert decision.action == "modify"
    assert decision.modified_output is not None
    redacted = decision.modified_output
    for secret in (
        "alice@example.com",
        "secret_col@example.com",
        "bob@corp.org",
        "carol@example.com",
        "dave@example.com",
        "plain@example.com",
        "13812345678",
        "415-555-0199",
        "NID-123456-99",
        "123-45-6789",
    ):
        assert secret not in redacted

    parsed = json.loads(redacted)
    assert parsed["row_count"] == 3
    assert parsed["message"]["attempts"] == 2
    assert parsed["meta"]["ok"] is True
    assert parsed["rows"][0][2] == 42
    assert parsed["rows"][0][1]["score"] == 7
    assert parsed["rows"][1]["count"] == 3
    assert parsed["rows"][1]["notes"][1] == 9
    assert len(parsed["rows"]) == 3
    assert re.search(r"<EMAIL_[0-9a-f]{8}>", parsed["rows"][0][0])
    assert re.search(r"<PHONE_[0-9a-f]{8}>", parsed["rows"][0][1]["phone"])
    assert re.search(r"<EMAIL_[0-9a-f]{8}>", parsed["error"])
    assert re.search(r"<PHONE_[0-9a-f]{8}>", parsed["error"])
    assert re.search(r"<ID_[0-9a-f]{8}>", parsed["message"]["detail"])
    assert re.search(r"<EMAIL_[0-9a-f]{8}>", parsed["meta"]["nested"][0]["note"])
    assert "<EMAIL_" in parsed["columns"][1]

    again = redactor.on_post_tool_use(
        state,
        call,
        ToolResult(
            tool_call_id="pii-1",
            name="run_sql_readonly",
            output=redacted,
        ),
    )
    assert again.action == "allow"
