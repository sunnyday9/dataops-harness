from __future__ import annotations

import json
import os
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from src.adapters.approval_http import (
    ApprovalDaemonApp,
    create_approval_http_server,
)
from src.adapters.github_pr import _lock_file_path
from src.adapters.shadow_backend import _snapshot_lock_path
from src.core.approval_decisions import apply_approval_decision
from src.core.approval_store import (
    DATAOPS_HARNESS_LOCK_DIR,
    ApprovalDecisionRecord,
    FileApprovalStore,
    exclusive_file_lock,
    lock_file_path,
)
from src.core.approval_tokens import (
    ApprovalTokenClaims,
    approval_packet_hash,
    mint_approval_token,
)
from src.core.context import CheckpointStore, IncidentInput, RunState, UserContext
from src.core.promotion import PromotionResult
from src.core.rca import ApprovalPacket, RcaReport, ShadowVerificationResult

SECRET = "p2-core-test-secret"
NOW = datetime.now(UTC)


def _state(
    run_id: str,
    *,
    turn: int = 0,
    status: Any = "RUNNING",
    incident_id: str = "INC-P2",
) -> RunState:
    return RunState(
        run_id=run_id,
        incident=IncidentInput(
            incident_id=incident_id,
            title="P2 regression",
            summary="P2 regression scenario",
            affected_assets=["fct_orders"],
        ),
        user_context=UserContext(role="de", resolution_mode="fix"),
        status=status,
        turn=turn,
        max_turns=20,
        patched_files=["models/fct_orders.sql"],
    )


def _create_paused_run(
    tmp_path: Path,
    *,
    run_id: str = "run-p2",
    incident_id: str = "INC-P2",
) -> tuple[Path, ApprovalPacket]:
    packet = ApprovalPacket(
        run_id=run_id,
        incident_id=incident_id,
        rca_report=RcaReport(
            incident_id=incident_id,
            root_cause_summary="Accidental 2x multiplier doubled order revenue.",
            affected_assets=["fct_orders"],
            evidence=["assert_orders_reconciliation failed with 2x delta"],
            engine="dbt",
            proposed_fix_summary="Remove accidental 2x multiplier in fct_orders.sql.",
            patched_files=["models/fct_orders.sql"],
            confidence="high",
        ),
        unified_diff=(
            "--- a/models/fct_orders.sql\n"
            "+++ b/models/fct_orders.sql\n"
            "@@ -1 +1 @@\n"
            "-SELECT 1 * 2 AS order_id\n"
            "+SELECT 1 AS order_id\n"
        ),
        shadow_verification=ShadowVerificationResult(
            passed=True,
            run_id=run_id,
            worktree_path="",
            changed_files=["models/fct_orders.sql"],
            affected_dbt_models=["fct_orders"],
            dbt_run_ok=True,
            dbt_test_ok=True,
        ),
    )
    runs_dir = tmp_path / "runs"
    state = _state(run_id, status="AWAITING_APPROVAL", incident_id=incident_id)
    state.metadata["approval_packet"] = packet.model_dump(mode="json")
    CheckpointStore(runs_dir, run_id).append("hitl_requested", state)
    return runs_dir, packet


def _mint_token(
    packet: ApprovalPacket,
    *,
    run_id: str = "run-p2",
    incident_id: str = "INC-P2",
    decision: Any = "reject",
    nonce: str = "nonce-p2",
    reason: str | None = "Need stronger evidence.",
    secret: str = SECRET,
    now: datetime = NOW,
) -> str:
    claims = ApprovalTokenClaims(
        run_id=run_id,
        incident_id=incident_id,
        approval_packet_hash=approval_packet_hash(packet),
        decision=decision,
        nonce=nonce,
        actor="reviewer@example.com",
        channel="http",
        reason=reason,
        issued_at=int(now.timestamp()) - 60,
        expires_at=int(now.timestamp()) + 3600,
    )
    return mint_approval_token(claims, secret=secret)


class _FakePromotionService:
    """In-memory PromotionService substitute that persists state transitions."""

    def __init__(self, runs_dir: Path) -> None:
        self.runs_dir = runs_dir
        self.approve_calls = 0
        self.reject_calls = 0

    def approve(self, run_id: str) -> PromotionResult:
        self.approve_calls += 1
        store = CheckpointStore(self.runs_dir, run_id)
        state = store.load_latest()
        result = PromotionResult(
            run_id=run_id,
            status="RESOLVED",
            commit_sha="deadbeef",
            applied_files=["models/fct_orders.sql"],
            dbt_run_ok=True,
            dbt_test_ok=True,
            promotion_mode="local_replay",
        )
        state.status = "RESOLVED"
        state.metadata["promotion"] = result.model_dump(mode="json")
        store.append("run_resolved", state)
        return result

    def reject(self, run_id: str, reason: str, *, loop: Any = None) -> RunState:
        del loop
        self.reject_calls += 1
        store = CheckpointStore(self.runs_dir, run_id)
        state = store.load_latest()
        state.status = "RUNNING"
        state.rejection_count += 1
        state.max_turns += 8
        state.metadata.setdefault("rejections", []).append({"reason": reason})
        store.append("run_resumed", state)
        return state


class _CrashOnceApprovalStore(FileApprovalStore):
    def __init__(self, runs_dir: Path, run_id: str) -> None:
        super().__init__(runs_dir, run_id)
        self.record_calls = 0
        self.crash_next_record = True

    def record_decision(self, record: ApprovalDecisionRecord) -> ApprovalDecisionRecord:
        self.record_calls += 1
        if self.crash_next_record:
            self.crash_next_record = False
            raise RuntimeError("simulated crash before final decision persistence")
        return super().record_decision(record)


def _encode_chunked(parts: list[bytes]) -> bytes:
    out = bytearray()
    for part in parts:
        out.extend(f"{len(part):x}\r\n".encode("ascii"))
        out.extend(part)
        out.extend(b"\r\n")
    out.extend(b"0\r\n\r\n")
    return bytes(out)


@contextmanager
def _raw_server(app: ApprovalDaemonApp, **kwargs: Any) -> Iterator[tuple[str, int]]:
    server = create_approval_http_server(app, host="127.0.0.1", port=0, **kwargs)
    host, port = server.server_address[:2]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield host, port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


def _raw_http_request(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str],
    body: bytes,
) -> tuple[int, bytes]:
    lines = [f"{method} {path} HTTP/1.1", f"Host: {host}:{port}", "Connection: close"]
    lines.extend(f"{name}: {value}" for name, value in headers.items())
    raw = ("\r\n".join(lines) + "\r\n\r\n").encode("utf-8") + body
    with socket.create_connection((host, port), timeout=10.0) as sock:
        sock.sendall(raw)
        chunks: list[bytes] = []
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
    response = b"".join(chunks)
    head, _, payload = response.partition(b"\r\n\r\n")
    status_line = head.split(b"\r\n", 1)[0]
    status = int(status_line.split(b" ")[1])
    return status, payload


def test_p2_1_crash_after_approve_replays_without_double_promotion(tmp_path: Path) -> None:
    runs_dir, packet = _create_paused_run(
        tmp_path, run_id="run-p2-1", incident_id="INC-P2-1"
    )
    service = _FakePromotionService(runs_dir)
    token = _mint_token(
        packet,
        run_id="run-p2-1",
        incident_id="INC-P2-1",
        decision="approve",
        nonce="nonce-p2-1",
        reason=None,
        now=NOW,
    )
    store = _CrashOnceApprovalStore(runs_dir, "run-p2-1")

    with pytest.raises(RuntimeError, match="simulated crash"):
        apply_approval_decision(
            service,
            "run-p2-1",
            token,
            secret=SECRET,
            store=store,
            now=NOW,
        )
    assert service.approve_calls == 1
    assert CheckpointStore(runs_dir, "run-p2-1").load_latest().status == "RESOLVED"
    assert list(store.pending_dir.glob("*.json"))
    assert FileApprovalStore(runs_dir, "run-p2-1").get_decision("nonce-p2-1") is None

    replayed = apply_approval_decision(
        service,
        "run-p2-1",
        token,
        secret=SECRET,
        store=store,
        now=NOW,
    )
    assert replayed.replayed is True
    assert service.approve_calls == 1
    assert replayed.outcome.status == "RESOLVED"
    assert replayed.outcome.promotion is not None
    assert replayed.outcome.promotion.commit_sha == "deadbeef"
    assert store.record_calls == 2
    assert list(store.pending_dir.glob("*.json")) == []
    persisted = FileApprovalStore(runs_dir, "run-p2-1").get_decision("nonce-p2-1")
    assert persisted == replayed.record


def test_p2_2_chunked_post_body_valid_and_size_bounded(tmp_path: Path) -> None:
    runs_dir, packet = _create_paused_run(
        tmp_path, run_id="run-p2-2", incident_id="INC-P2-2"
    )
    service = _FakePromotionService(runs_dir)
    app = ApprovalDaemonApp(
        runs_dir=runs_dir,
        secret=SECRET,
        service_resolver=lambda run_id: service,
    )
    token = _mint_token(
        packet,
        run_id="run-p2-2",
        incident_id="INC-P2-2",
        decision="reject",
        nonce="nonce-p2-2-chunked",
        now=NOW,
    )
    body = json.dumps({"token": token}).encode("utf-8")
    chunked = _encode_chunked([body[:12], body[12:40], body[40:]])
    with _raw_server(app) as (host, port):
        status, payload = _raw_http_request(
            host,
            port,
            "POST",
            "/approvals/run-p2-2/decision",
            headers={
                "Transfer-Encoding": "chunked",
                "Content-Type": "application/json",
            },
            body=chunked,
        )
    assert status == 200, payload
    parsed = json.loads(payload)
    assert parsed["replayed"] is False
    assert parsed["record"]["nonce"] == "nonce-p2-2-chunked"
    assert parsed["record"]["decision"] == "reject"
    assert service.reject_calls == 1

    bounded_app = ApprovalDaemonApp(runs_dir=tmp_path / "runs-bounded", secret=SECRET)
    with _raw_server(bounded_app, max_request_body_bytes=64) as (host, port):
        status, payload = _raw_http_request(
            host,
            port,
            "POST",
            "/approvals/run-bounded/decision",
            headers={
                "Transfer-Encoding": "chunked",
                "Content-Type": "application/json",
            },
            body=_encode_chunked([b"a" * 40, b"b" * 40]),
        )
    assert status == 413
    assert json.loads(payload)["error"] == "request body too large"


def test_p2_2_chunked_post_rejects_malformed_framing_and_conflicts(
    tmp_path: Path,
) -> None:
    app = ApprovalDaemonApp(runs_dir=tmp_path / "runs", secret=SECRET)
    with _raw_server(app) as (host, port):
        status, payload = _raw_http_request(
            host,
            port,
            "POST",
            "/approvals/run-malformed/decision",
            headers={
                "Transfer-Encoding": "chunked",
                "Content-Type": "application/json",
            },
            body=b"zz\r\nnot-hex\r\n",
        )
        assert status == 400
        assert json.loads(payload)["error"] == "malformed chunked body"

        status, payload = _raw_http_request(
            host,
            port,
            "POST",
            "/approvals/run-conflict/decision",
            headers={
                "Transfer-Encoding": "chunked",
                "Content-Length": "10",
                "Content-Type": "application/json",
            },
            body=_encode_chunked([b"{}"]),
        )
        assert status == 400
        assert "conflicting" in json.loads(payload)["error"]


def test_p2_2_daemon_service_cache_evicts_least_recently_used(
    tmp_path: Path,
) -> None:
    app = ApprovalDaemonApp(
        runs_dir=tmp_path / "runs",
        secret=SECRET,
        max_cached_services=2,
    )
    service_one: Any = object()
    service_two: Any = object()
    service_three: Any = object()
    app._remember_service("run-1", service_one)
    app._remember_service("run-2", service_two)
    assert app._service_for("run-1") is service_one
    app._remember_service("run-3", service_three)
    assert list(app._services.keys()) == ["run-1", "run-3"]
    assert app._service_for("run-1") is service_one
    assert list(app._services.keys()) == ["run-3", "run-1"]
    with pytest.raises(ValueError, match="max_cached_services"):
        ApprovalDaemonApp(
            runs_dir=tmp_path / "runs",
            secret=SECRET,
            max_cached_services=0,
        )


@pytest.mark.skipif(os.name != "posix", reason="POSIX signal delivery required")
def test_p2_2_serve_approval_daemon_shuts_down_cleanly_on_sigterm(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "from src.adapters.approval_http import ApprovalDaemonApp, serve_approval_daemon\n"
        "app = ApprovalDaemonApp(runs_dir=Path(sys.argv[1]), secret='serve-test-secret')\n"
        "serve_approval_daemon(app, host='127.0.0.1', port=0)\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(repo_root), env.get("PYTHONPATH", "")]
    )
    process = subprocess.Popen(
        [sys.executable, "-c", script, str(tmp_path / "runs")],
        cwd=str(repo_root),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout is not None
        line = process.stdout.readline()
        assert "listening on http://127.0.0.1:" in line, line
        time.sleep(0.2)
        process.terminate()
        stdout, stderr = process.communicate(timeout=15)
        assert process.returncode == 0, (stdout, stderr)
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=10)


def test_p2_3_lock_paths_are_colocated_and_env_override_applies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target_dir = tmp_path / "run-p2-3"
    target_dir.mkdir()
    default_lock = lock_file_path("checkpoint", target_dir)
    assert default_lock.parent == target_dir.resolve() / ".locks"
    assert default_lock.parent.is_dir()
    assert Path(tempfile.gettempdir()) / "dataops-harness-locks" not in default_lock.parents
    if os.name == "posix":
        assert stat.S_IMODE(default_lock.parent.stat().st_mode) == 0o700

    state_path = target_dir / "state.jsonl"
    state_lock = lock_file_path("checkpoint", state_path)
    assert state_lock.parent == target_dir.resolve() / ".locks"
    assert state_lock != default_lock

    override = tmp_path / "override-locks"
    monkeypatch.setenv(DATAOPS_HARNESS_LOCK_DIR, str(override))
    with exclusive_file_lock("checkpoint", state_path, timeout_seconds=2.0) as held:
        assert held.parent == override.resolve()
        assert held.is_file()
        assert Path(tempfile.gettempdir()) / "dataops-harness-locks" not in held.parents
        if os.name == "posix":
            assert stat.S_IMODE(held.stat().st_mode) == 0o600


def test_p2_3_github_and_shadow_lock_paths_colocate_with_targets(
    tmp_path: Path,
) -> None:
    repo_git = tmp_path / "repo" / ".git"
    repo_git.mkdir(parents=True)
    gh_lock = _lock_file_path("repo-promo", repo_git)
    assert gh_lock.parent == repo_git.resolve() / ".locks"

    db_path = tmp_path / "runs" / "run-p2-3" / "shadow.duckdb"
    shadow_lock = _snapshot_lock_path(db_path)
    assert shadow_lock.parent == db_path.parent.resolve() / ".locks"


@pytest.mark.skipif(os.name != "posix", reason="symlink semantics are POSIX-specific")
def test_p2_3_symlink_lock_paths_are_rejected(tmp_path: Path) -> None:
    target_dir = tmp_path / "symlink-dir-target"
    target_dir.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    os.symlink(outside, target_dir / ".locks")
    with pytest.raises(PermissionError, match="symbolic link"):
        lock_file_path("checkpoint", target_dir)

    file_target = tmp_path / "symlink-file-target"
    file_target.mkdir()
    lock_path = lock_file_path("checkpoint", file_target)
    decoy = tmp_path / "decoy.txt"
    decoy.write_text("decoy", encoding="utf-8")
    os.symlink(decoy, lock_path)
    with (
        pytest.raises(PermissionError, match="symbolic link"),
        exclusive_file_lock("checkpoint", file_target, timeout_seconds=2.0),
    ):
        pass


def test_p2_4_checkpoint_append_repairs_torn_tail_and_resyncs_sequence(
    tmp_path: Path,
) -> None:
    runs_dir = tmp_path / "runs"
    run_id = "run-p2-4"
    store = CheckpointStore(runs_dir, run_id)
    store.append("turn_completed", _state(run_id, turn=1))
    with store.state_path.open("ab") as handle:
        handle.write(b'{"seq": 2, "state": {"turn": 999')

    store.append("turn_completed", _state(run_id, turn=2))
    raw = store.state_path.read_bytes()
    assert b'{"seq": 2, "state": {"turn": 999\n{"seq": 2, ' in raw
    assert b'"turn": 2' in raw

    reloaded = CheckpointStore(runs_dir, run_id)
    events = reloaded.read_events()
    assert [event["state"]["turn"] for event in events] == [1, 2]
    assert [event["seq"] for event in events] == [1, 2]
    assert reloaded.load_latest().turn == 2

    reloaded.append("turn_completed", _state(run_id, turn=3))
    events_after = CheckpointStore(runs_dir, run_id).read_events()
    assert [event["seq"] for event in events_after] == [1, 2, 3]
    assert CheckpointStore(runs_dir, run_id).load_latest().turn == 3


def test_p2_4_load_latest_scans_reverse_and_skips_corrupt_tail(
    tmp_path: Path,
) -> None:
    runs_dir = tmp_path / "runs"
    run_id = "run-p2-4-reverse"
    store = CheckpointStore(runs_dir, run_id)
    store.append("turn_completed", _state(run_id, turn=1))
    store.append("turn_completed", _state(run_id, turn=2))
    with store.state_path.open("ab") as handle:
        handle.write(b'{"seq": 99, "note": "no state key"}\n')
        handle.write(b'{"state": {"truncated": ')
    assert store.load_latest().turn == 2

    corrupt_only = CheckpointStore(tmp_path / "runs-corrupt", "run-corrupt")
    corrupt_only.state_path.parent.mkdir(parents=True)
    corrupt_only.state_path.write_bytes(b'{"seq": 1, "state": ')
    with pytest.raises(ValueError, match="No valid checkpoint events"):
        corrupt_only.load_latest()


def test_p2_4_load_latest_parses_only_latest_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs_dir = tmp_path / "runs"
    run_id = "run-p2-4-tail"
    store = CheckpointStore(runs_dir, run_id)
    for turn in range(1, 51):
        store.append("turn_completed", _state(run_id, turn=turn))
    assert store.state_path.stat().st_size > 8192

    fresh = CheckpointStore(runs_dir, run_id)
    parsed_lines: list[Any] = []
    real_loads = json.loads

    def counting_loads(raw: Any, *args: Any, **kwargs: Any) -> Any:
        parsed_lines.append(raw)
        return real_loads(raw, *args, **kwargs)

    def fail_read_events() -> list[dict[str, Any]]:
        raise AssertionError("load_latest must not parse the whole checkpoint file")

    monkeypatch.setattr("src.core.context.json.loads", counting_loads)
    monkeypatch.setattr(fresh, "read_events", fail_read_events)
    latest = fresh.load_latest()
    assert latest.turn == 50
    assert len(parsed_lines) == 1
