from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from src.adapters.approval_http import (
    MAX_REQUEST_BODY_BYTES,
    ApprovalDaemonApp,
    create_approval_http_server,
)
from src.adapters.base import LakehousePaths
from src.adapters.duckdb_adapter import DuckDBAdapter
from src.adapters.model_adapter import FakeReplayModelAdapter, TurnResponse
from src.cli import main as cli_main
from src.core.approval_store import FileApprovalStore
from src.core.approval_tokens import (
    APPROVAL_SECRET_ENV,
    ApprovalTokenClaims,
    approval_packet_hash,
    mint_approval_token,
)
from src.core.context import CheckpointStore, IncidentInput, RunState, ToolCall, UserContext
from src.core.loop import HarnessLoop
from src.core.rca import ApprovalPacket, RcaReport, ShadowVerificationResult
from src.core.shadow_verifier import ShadowOverlayVerifier
from src.core.worktree import RunWorktreeManager
from src.hooks.base import HookPipeline
from src.hooks.stop_gate import StopGateHook
from src.tools.registry import ToolRegistry

REPO_ROOT = Path(__file__).resolve().parent.parent
LIVE_WORKSPACE = REPO_ROOT / "workspace"
SKILLS_DIR = REPO_ROOT / "skills"
SECRET = "daemon-test-secret"


def _http_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    raw_body: bytes | None = None,
    timeout: float = 120.0,
) -> tuple[int, dict[str, Any], dict[str, str]]:
    if raw_body is not None:
        data = raw_body
    elif payload is not None:
        data = json.dumps(payload).encode("utf-8")
    else:
        data = None
    request = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return (
                response.status,
                json.loads(response.read().decode("utf-8")),
                dict(response.headers),
            )
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        return exc.code, json.loads(raw.decode("utf-8")), dict(exc.headers)


@contextmanager
def _running_server(app: ApprovalDaemonApp) -> Iterator[str]:
    server = create_approval_http_server(app, host="127.0.0.1", port=0)
    host, port = server.server_address[:2]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextmanager
def _serve_cli(prod_ws: Path, runs_dir: Path, secret: str) -> Iterator[str]:
    port = _free_port()
    env = dict(os.environ)
    env[APPROVAL_SECRET_ENV] = secret
    env["PYTHONPATH"] = os.pathsep.join(
        item for item in (str(REPO_ROOT), env.get("PYTHONPATH", "")) if item
    )
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "src.cli",
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--workspace",
            str(prod_ws),
            "--runs-dir",
            str(runs_dir),
        ],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    base_url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 20.0
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            if process.poll() is not None:
                stdout, stderr = process.communicate(timeout=5)
                raise AssertionError(
                    f"daemon exited early rc={process.returncode}\nstdout={stdout}\nstderr={stderr}"
                )
            try:
                status, payload, _ = _http_json("GET", f"{base_url}/healthz", timeout=2.0)
                if status == 200 and payload.get("status") == "ok":
                    break
            except (urllib.error.URLError, OSError) as exc:
                last_error = exc
            time.sleep(0.05)
        else:
            raise AssertionError(f"daemon did not become healthy: {last_error}")
        yield base_url
    finally:
        if process.poll() is None:
            process.terminate()
        try:
            process.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate(timeout=10)


def _create_paused_run(
    tmp_path: Path,
    *,
    run_id: str = "run-daemon",
    incident_id: str = "INC-DAEMON",
) -> tuple[Path, Path, ApprovalPacket]:
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True)
    (workspace / "dataops-harness.yaml").write_text(
        "version: 1\npromotion:\n  strategy: local_replay\n",
        encoding="utf-8",
    )
    (workspace / "models").mkdir()
    (workspace / "models" / "fct_orders.sql").write_text(
        "SELECT 1 AS order_id\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-b", "main"], cwd=workspace, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.name", "test"], cwd=workspace, check=True, capture_output=True
    )
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=workspace,
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "add", "."], cwd=workspace, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "baseline"],
        cwd=workspace,
        check=True,
        capture_output=True,
    )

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
    state = RunState(
        run_id=run_id,
        incident=IncidentInput(
            incident_id=incident_id,
            title="GMV doubled",
            summary="fct_orders revenue doubled",
            affected_assets=["fct_orders"],
        ),
        user_context=UserContext(role="de", resolution_mode="fix"),
        status="AWAITING_APPROVAL",
        max_turns=20,
        patched_files=["models/fct_orders.sql"],
        metadata={"approval_packet": packet.model_dump(mode="json")},
    )
    CheckpointStore(runs_dir, run_id).append("hitl_requested", state)
    return workspace, runs_dir, packet


def _mint_token(
    packet: ApprovalPacket,
    *,
    run_id: str = "run-daemon",
    incident_id: str = "INC-DAEMON",
    decision: str = "reject",
    nonce: str = "nonce-daemon",
    actor: str = "reviewer@example.com",
    channel: str = "http",
    reason: str | None = "Need stronger evidence for parity.",
    packet_hash: str | None = None,
    issued_at: int | None = None,
    expires_at: int | None = None,
    secret: str = SECRET,
) -> str:
    now_ts = int(datetime.now(UTC).timestamp())
    claims = ApprovalTokenClaims(
        run_id=run_id,
        incident_id=incident_id,
        approval_packet_hash=packet_hash or approval_packet_hash(packet),
        decision=decision,  # type: ignore[arg-type]
        nonce=nonce,
        actor=actor,
        channel=channel,
        reason=reason,
        issued_at=now_ts - 5 if issued_at is None else issued_at,
        expires_at=now_ts + 3600 if expires_at is None else expires_at,
    )
    return mint_approval_token(claims, secret=secret)


def _audit_lines(runs_dir: Path, run_id: str) -> list[dict[str, object]]:
    path = runs_dir / run_id / "approval_decisions.jsonl"
    if not path.is_file():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def test_healthz_routes_body_validation_and_secret_handling(tmp_path: Path) -> None:
    workspace, runs_dir, _ = _create_paused_run(tmp_path)
    with pytest.raises(ValueError, match="secret"):
        ApprovalDaemonApp(runs_dir=runs_dir, secret=b"")
    with pytest.raises(ValueError, match="port"):
        create_approval_http_server(
            ApprovalDaemonApp(runs_dir=runs_dir, secret=SECRET, workspace=workspace),
            port=70000,
        )
    app = ApprovalDaemonApp(runs_dir=runs_dir, secret=SECRET, workspace=workspace)
    with _running_server(app) as base_url:
        status, payload, _ = _http_json("GET", f"{base_url}/healthz")
        assert status == 200
        assert payload == {"status": "ok"}

        status, _, headers = _http_json("POST", f"{base_url}/healthz")
        assert status == 405
        assert headers.get("Allow") == "GET"

        status, _, headers = _http_json("GET", f"{base_url}/approvals/run-daemon/decision")
        assert status == 405
        assert headers.get("Allow") == "POST"

        status, payload, _ = _http_json("GET", f"{base_url}/unknown")
        assert status == 404
        assert payload == {"error": "not found"}

        decision_url = f"{base_url}/approvals/run-daemon/decision"
        for raw_body in (b"{not-json", b"[]", b"{}", b'{"token": "   "}', b'{"token": 123}'):
            status, payload, _ = _http_json("POST", decision_url, raw_body=raw_body)
            assert status == 400, (raw_body, payload)
            assert "error" in payload

        status, payload, _ = _http_json(
            "POST",
            decision_url,
            raw_body=b"x" * (MAX_REQUEST_BODY_BYTES + 1),
        )
        assert status == 413
        assert payload == {"error": "request body too large"}

    direct = app.handle("POST", "/approvals/..%2Fescape/decision", {}, b'{"token": "x"}')
    assert direct.status == 400
    assert direct.payload == {"error": "invalid run_id"}

    now_ts = int(datetime.now(UTC).timestamp())
    missing_token = mint_approval_token(
        ApprovalTokenClaims(
            run_id="missing-run",
            incident_id="INC-MISSING",
            approval_packet_hash="0" * 64,
            decision="reject",
            nonce="nonce-missing-run",
            actor="reviewer@example.com",
            channel="http",
            reason="missing",
            issued_at=now_ts - 5,
            expires_at=now_ts + 3600,
        ),
        secret=SECRET,
    )
    missing = app.handle(
        "POST",
        "/approvals/missing-run/decision",
        {},
        json.dumps({"token": missing_token}).encode("utf-8"),
    )
    assert missing.status == 404
    assert "not found" in missing.payload["error"]


def test_http_reject_decision_replays_once_and_audits(tmp_path: Path) -> None:
    workspace, runs_dir, packet = _create_paused_run(tmp_path)
    token = _mint_token(packet, nonce="nonce-http-reject", channel="http")
    app = ApprovalDaemonApp(runs_dir=runs_dir, secret=SECRET, workspace=workspace)
    checkpoint_store = CheckpointStore(runs_dir, "run-daemon")
    events_before = checkpoint_store.read_events()

    with _running_server(app) as base_url:
        url = f"{base_url}/approvals/run-daemon/decision"
        status, first, _ = _http_json("POST", url, {"token": token})
        assert status == 200
        assert first["replayed"] is False
        record = first["record"]
        assert record["run_id"] == "run-daemon"
        assert record["incident_id"] == "INC-DAEMON"
        assert record["approval_packet_hash"] == approval_packet_hash(packet)
        assert record["nonce"] == "nonce-http-reject"
        assert record["decision"] == "reject"
        assert record["actor"] == "reviewer@example.com"
        assert record["channel"] == "http"
        assert record["reason"] == "Need stronger evidence for parity."
        assert record["decided_at"]
        assert first["outcome"]["status"] == "RUNNING"
        assert first["outcome"]["rejection_count"] == 1
        assert first["outcome"]["max_turns"] == 28

        events_after_first = checkpoint_store.read_events()
        assert len(events_after_first) == len(events_before) + 1
        assert events_after_first[-1]["event_type"] == "hitl_rejected"
        assert len(_audit_lines(runs_dir, "run-daemon")) == 1

        status, replay, _ = _http_json("POST", url, {"token": token})
        assert status == 200
        assert replay["replayed"] is True
        assert replay["record"] == record
        assert replay["outcome"] == first["outcome"]
        assert checkpoint_store.read_events() == events_after_first
        assert len(_audit_lines(runs_dir, "run-daemon")) == 1

    stored = FileApprovalStore(runs_dir, "run-daemon").get_decision("nonce-http-reject")
    assert stored is not None
    assert stored.nonce == "nonce-http-reject"


def test_http_invalid_expired_and_wrong_bound_tokens_change_nothing(tmp_path: Path) -> None:
    workspace, runs_dir, packet = _create_paused_run(tmp_path)
    app = ApprovalDaemonApp(runs_dir=runs_dir, secret=SECRET, workspace=workspace)
    checkpoint_store = CheckpointStore(runs_dir, "run-daemon")
    events_before = checkpoint_store.read_events()
    now_ts = int(datetime.now(UTC).timestamp())
    cases: list[tuple[str, str, str]] = [
        (
            "forged",
            _mint_token(packet, nonce="nonce-forged", secret="wrong-secret"),
            "signature",
        ),
        (
            "expired",
            _mint_token(
                packet,
                nonce="nonce-expired",
                issued_at=now_ts - 7200,
                expires_at=now_ts - 60,
            ),
            "expired",
        ),
        ("wrong-run", _mint_token(packet, run_id="other-run", nonce="nonce-wrong-run"), "run"),
        (
            "wrong-incident",
            _mint_token(packet, incident_id="INC-OTHER", nonce="nonce-wrong-incident"),
            "incident",
        ),
        (
            "wrong-packet",
            _mint_token(packet, packet_hash="0" * 64, nonce="nonce-wrong-packet"),
            "packet",
        ),
        ("malformed", "v1.not-a-token", "malformed"),
    ]

    with _running_server(app) as base_url:
        url = f"{base_url}/approvals/run-daemon/decision"
        for label, token, expected in cases:
            status, payload, _ = _http_json("POST", url, {"token": token})
            assert status == 401, (label, payload)
            assert expected in payload["error"].lower(), (label, payload)
            assert checkpoint_store.read_events() == events_before, label
            state = checkpoint_store.load_latest()
            assert state.status == "AWAITING_APPROVAL", label
            assert state.rejection_count == 0, label
            assert _audit_lines(runs_dir, "run-daemon") == [], label


def test_http_concurrent_duplicate_reject_applies_once(tmp_path: Path) -> None:
    workspace, runs_dir, packet = _create_paused_run(tmp_path)
    token = _mint_token(packet, nonce="nonce-http-concurrent")
    app = ApprovalDaemonApp(runs_dir=runs_dir, secret=SECRET, workspace=workspace)
    checkpoint_store = CheckpointStore(runs_dir, "run-daemon")
    events_before = checkpoint_store.read_events()
    barrier = threading.Barrier(2)

    with _running_server(app) as base_url:
        url = f"{base_url}/approvals/run-daemon/decision"

        def call_once() -> tuple[int, dict[str, Any], dict[str, str]]:
            barrier.wait()
            return _http_json("POST", url, {"token": token})

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = [
                future.result() for future in (pool.submit(call_once), pool.submit(call_once))
            ]

    assert [status for status, _, _ in results] == [200, 200]
    payloads = [payload for _, payload, _ in results]
    assert sorted(item["replayed"] for item in payloads) == [False, True]
    assert payloads[0]["outcome"] == payloads[1]["outcome"]
    assert payloads[0]["record"] == payloads[1]["record"]
    assert payloads[0]["outcome"]["rejection_count"] == 1
    assert len(_audit_lines(runs_dir, "run-daemon")) == 1
    rejected_events = [
        event for event in checkpoint_store.read_events() if event["event_type"] == "hitl_rejected"
    ]
    assert len(rejected_events) == 1
    assert len(checkpoint_store.read_events()) == len(events_before) + 1


def test_http_perf_probe_200_sequential_callbacks_p95_under_500ms_and_max_under_1s(
    tmp_path: Path,
) -> None:
    workspace, runs_dir, packet = _create_paused_run(tmp_path)
    token = _mint_token(packet, nonce="nonce-http-perf")
    app = ApprovalDaemonApp(runs_dir=runs_dir, secret=SECRET, workspace=workspace)
    latencies_ms: list[float] = []

    with _running_server(app) as base_url:
        url = f"{base_url}/approvals/run-daemon/decision"
        for index in range(200):
            started = time.perf_counter()
            status, payload, _ = _http_json("POST", url, {"token": token})
            latencies_ms.append((time.perf_counter() - started) * 1000.0)
            assert status == 200
            assert payload["replayed"] is (index > 0)

    ordered = sorted(latencies_ms)
    p95 = ordered[int(0.95 * len(ordered)) - 1]
    assert p95 < 500.0, f"p95 callback latency {p95:.3f} ms exceeded 500 ms"
    assert max(latencies_ms) < 1000.0, (
        f"max callback latency {max(latencies_ms):.3f} ms exceeded 1 s"
    )
    assert len(_audit_lines(runs_dir, "run-daemon")) == 1


def _create_isolated_workspace(tmp_path: Path, *, inject_fct_bug: bool = False) -> Path:
    """Copy the seeded sandbox lakehouse into `tmp_path/workspace` and initialize git."""
    workspace = tmp_path / "workspace"
    shutil.copytree(
        LIVE_WORKSPACE,
        workspace,
        ignore=shutil.ignore_patterns(".git", ".scratch", "logs", ".user.yml", "__pycache__"),
    )
    if inject_fct_bug:
        fct_path = workspace / "dbt_project" / "models" / "marts" / "fct_daily_gmv.sql"
        original = fct_path.read_text(encoding="utf-8")
        buggy = original.replace("ROUND(SUM(amount_usd), 2)", "ROUND(SUM(amount_usd) * 2.0, 2)")
        assert buggy != original
        fct_path.write_text(buggy, encoding="utf-8")
        paths = LakehousePaths.from_workspace(workspace)
        proc = DuckDBAdapter(paths).run_dbt(["run", "--full-refresh", "--select", "fct_daily_gmv"])
        assert proc.returncode == 0, proc.stderr or proc.stdout
    subprocess.run(["git", "init", "-b", "main"], cwd=workspace, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.name", "test"], cwd=workspace, check=True, capture_output=True
    )
    subprocess.run(
        ["git", "config", "user.email", "t@e.com"],
        cwd=workspace,
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "add", "."], cwd=workspace, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "baseline"], cwd=workspace, check=True, capture_output=True
    )
    return workspace


def _rca_json(incident_id: str) -> str:
    return json.dumps(
        {
            "incident_id": incident_id,
            "root_cause_summary": "Duplicate multiplier in fct_daily_gmv inflated daily GMV 2x.",
            "affected_assets": ["fct_daily_gmv"],
            "evidence": ["assert_gmv_reconciliation failed; fct_daily_gmv was 2x dim_user_ltv."],
            "engine": "dbt",
            "proposed_fix_summary": "Removed * 2.0 factor in fct_daily_gmv.sql and re-ran dbt.",
            "patched_files": ["dbt_project/models/marts/fct_daily_gmv.sql"],
            "confidence": "high",
        }
    )


def _fix_fct_patch() -> str:
    return (
        "--- a/dbt_project/models/marts/fct_daily_gmv.sql\n"
        "+++ b/dbt_project/models/marts/fct_daily_gmv.sql\n"
        "@@ -9,6 +9,6 @@\n"
        " SELECT\n"
        "     order_date,\n"
        "     COUNT(*) AS order_count,\n"
        "-    ROUND(SUM(amount_usd) * 2.0, 2) AS net_gmv_usd\n"
        "+    ROUND(SUM(amount_usd), 2) AS net_gmv_usd\n"
        " FROM {{ ref('int_orders_usd') }}\n"
        " {% if is_incremental() %}\n"
    )


def _create_real_paused_run(
    tmp_path: Path,
    *,
    run_id: str,
    incident_id: str,
) -> tuple[Path, Path, ApprovalPacket, Path]:
    prod_ws = _create_isolated_workspace(tmp_path, inject_fct_bug=True)
    runs_dir = tmp_path / "runs"
    wt = RunWorktreeManager.create(prod_ws, runs_dir, run_id)
    verifier = ShadowOverlayVerifier(prod_ws, runs_dir)
    initial_model = FakeReplayModelAdapter(
        [
            TurnResponse(
                tool_calls=[
                    ToolCall(id="p1", name="apply_patch", arguments={"patch": _fix_fct_patch()})
                ]
            ),
            TurnResponse(content=_rca_json(incident_id)),
        ]
    )
    loop = HarnessLoop(
        model_adapter=initial_model,
        tool_registry=ToolRegistry(workspace_dir=wt, skills_dir=SKILLS_DIR),
        hooks=HookPipeline(stop_hooks=[StopGateHook(verifier=verifier, worktree_dir=wt)]),
        runs_dir=runs_dir,
    )
    state = loop.run(
        IncidentInput(
            incident_id=incident_id,
            title="GMV 2x",
            summary="fct_daily_gmv mismatch",
        ),
        UserContext(role="de"),
        run_id=run_id,
    )
    assert state.status == "AWAITING_APPROVAL"
    packet_path = runs_dir / run_id / "approval_packet.json"
    assert packet_path.is_file()
    packet = ApprovalPacket.model_validate_json(packet_path.read_text(encoding="utf-8"))
    assert packet.shadow_verification.passed is True
    return prod_ws, runs_dir, packet, wt


def test_serve_cli_health_real_paused_approve_replay_and_invalid_tokens(
    tmp_path: Path,
) -> None:
    run_id = "run-daemon-approve"
    incident_id = "INC-DAEMON-APPROVE"
    prod_ws, runs_dir, packet, wt = _create_real_paused_run(
        tmp_path,
        run_id=run_id,
        incident_id=incident_id,
    )
    now_ts = int(datetime.now(UTC).timestamp())
    approve_token = _mint_token(
        packet,
        run_id=run_id,
        incident_id=incident_id,
        decision="approve",
        nonce="nonce-daemon-approve-1",
        reason="Approved over HTTP.",
        issued_at=now_ts - 5,
        expires_at=now_ts + 3600,
    )
    expired_token = _mint_token(
        packet,
        run_id=run_id,
        incident_id=incident_id,
        decision="approve",
        nonce="nonce-daemon-expired",
        reason="Approved over HTTP.",
        issued_at=now_ts - 7200,
        expires_at=now_ts - 60,
    )
    forged_token = _mint_token(
        packet,
        run_id=run_id,
        incident_id=incident_id,
        decision="approve",
        nonce="nonce-daemon-forged",
        reason="Approved over HTTP.",
        secret="wrong-secret",
    )
    checkpoint_store = CheckpointStore(runs_dir, run_id)
    events_before = checkpoint_store.read_events()
    audit_path = runs_dir / run_id / "approval_decisions.jsonl"
    head_before = subprocess.run(
        ["git", "-C", str(prod_ws), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    commit_count_before = subprocess.run(
        ["git", "-C", str(prod_ws), "rev-list", "--count", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    with _serve_cli(prod_ws, runs_dir, SECRET) as base_url:
        url = f"{base_url}/approvals/{run_id}/decision"

        status, payload, _ = _http_json("POST", url, {"token": expired_token})
        assert status == 401
        assert "expired" in payload["error"]

        status, payload, _ = _http_json("POST", url, {"token": forged_token})
        assert status == 401
        assert "signature" in payload["error"]

        assert checkpoint_store.load_latest().status == "AWAITING_APPROVAL"
        assert checkpoint_store.read_events() == events_before
        assert not audit_path.exists()

        status, first, _ = _http_json("POST", url, {"token": approve_token})
        assert status == 200, first
        assert first["replayed"] is False
        record = first["record"]
        assert record["run_id"] == run_id
        assert record["incident_id"] == incident_id
        assert record["approval_packet_hash"] == approval_packet_hash(packet)
        assert record["nonce"] == "nonce-daemon-approve-1"
        assert record["decision"] == "approve"
        assert record["actor"] == "reviewer@example.com"
        assert record["channel"] == "http"
        assert record["decided_at"]
        outcome = first["outcome"]
        assert outcome["status"] == "RESOLVED"
        promotion = outcome["promotion"]
        assert promotion["status"] == "RESOLVED"
        assert promotion["commit_sha"] and promotion["commit_sha"] != head_before
        assert promotion["dbt_run_ok"] is True
        assert promotion["dbt_test_ok"] is True
        assert not wt.exists()
        assert "* 2.0" not in (
            prod_ws / "dbt_project" / "models" / "marts" / "fct_daily_gmv.sql"
        ).read_text(encoding="utf-8")

        events_after_first = checkpoint_store.read_events()
        assert len(events_after_first) == len(events_before) + 1
        assert events_after_first[-1]["event_type"] == "run_promoted"
        assert len(_audit_lines(runs_dir, run_id)) == 1
        promoted_head = subprocess.run(
            ["git", "-C", str(prod_ws), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        assert promoted_head == promotion["commit_sha"]
        commit_count_after = subprocess.run(
            ["git", "-C", str(prod_ws), "rev-list", "--count", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        assert int(commit_count_after) == int(commit_count_before) + 1

        status, replay, _ = _http_json("POST", url, {"token": approve_token})
        assert status == 200
        assert replay["replayed"] is True
        assert replay["record"] == record
        assert replay["outcome"] == first["outcome"]
        assert checkpoint_store.read_events() == events_after_first
        assert len(_audit_lines(runs_dir, run_id)) == 1
        replay_head = subprocess.run(
            ["git", "-C", str(prod_ws), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        assert replay_head == promoted_head
        replay_commit_count = subprocess.run(
            ["git", "-C", str(prod_ws), "rev-list", "--count", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        assert replay_commit_count == commit_count_after


def test_cli_serve_requires_approval_secret(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv(APPROVAL_SECRET_ENV, raising=False)
    exit_code = cli_main(
        [
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--runs-dir",
            str(tmp_path / "runs"),
        ]
    )
    assert exit_code == 1
    captured = capsys.readouterr()
    assert APPROVAL_SECRET_ENV in captured.err
