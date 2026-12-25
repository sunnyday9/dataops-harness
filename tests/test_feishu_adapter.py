from __future__ import annotations

import base64
import itertools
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
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest

from src.adapters.approval_http import (
    MAX_REQUEST_BODY_BYTES,
    ApprovalDaemonApp,
    create_approval_http_server,
)
from src.adapters.base import LakehousePaths
from src.adapters.duckdb_adapter import DuckDBAdapter
from src.adapters.feishu_approval import (
    CALLBACK_AUDIT_FILENAME,
    FEISHU_ACTION_TTL_ENV,
    FEISHU_API_BASE_URL_ENV,
    FEISHU_APP_ID_ENV,
    FEISHU_APP_SECRET_ENV,
    FEISHU_APPROVAL_CHAT_ID_ENV,
    FEISHU_ENCRYPT_KEY_ENV,
    FEISHU_VERIFICATION_TOKEN_ENV,
    NOTIFICATION_FILENAME,
    REQUIRED_FEISHU_ENV_VARS,
    FeishuActionError,
    FeishuActionExpiredError,
    FeishuApiError,
    FeishuApprovalAction,
    FeishuApprovalAdapter,
    FeishuApprovalDispatcher,
    FeishuCardSender,
    FeishuConfig,
    FeishuConfigError,
    FeishuOpenApiClient,
    FeishuProtocolError,
    build_feishu_approval_card,
    build_feishu_status_card,
    build_signed_feishu_request,
    decrypt_feishu_payload,
    encrypt_feishu_payload,
    ensure_action_not_expired,
    feishu_request_signature,
    has_feishu_signature_headers,
    mint_feishu_action_value,
    verify_feishu_action_value,
    verify_feishu_request_signature,
)
from src.adapters.model_adapter import FakeReplayModelAdapter, TurnResponse
from src.cli import main as cli_main
from src.core.approval_store import ApprovalDecisionRecord, FileApprovalStore
from src.core.approval_tokens import APPROVAL_SECRET_ENV, approval_packet_hash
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

APP_ID = "cli_test_app"
APP_SECRET = "feishu-test-app-secret"
VERIFICATION_TOKEN = "feishu-test-verification-token"
ENCRYPT_KEY = "feishu-test-encrypt-key"
CHAT_ID = "oc_test_chat"
APPROVAL_SECRET = "feishu-test-approval-secret"

SIGNATURE_FIXTURE = (
    "25373f2f72d2b2e94b71b62bfa2ec352da6e0c75cbdb0ffc5cfe5b9906f149d1"
)
ENCRYPTED_FIXTURE = (
    "MDEyMzQ1Njc4OWFiY2RlZki1OghnJiRRfxtNXE1F2Rv7glKXsp2OwDQByrxvmrEp"
)
FIXED_IV = b"0123456789abcdef"
_REQUEST_NONCE_SEQUENCE = itertools.count(1)


def _make_feishu_config(**overrides: Any) -> FeishuConfig:
    defaults: dict[str, Any] = {
        "app_id": APP_ID,
        "app_secret": APP_SECRET,
        "verification_token": VERIFICATION_TOKEN,
        "encrypt_key": ENCRYPT_KEY,
        "approval_chat_id": CHAT_ID,
        "api_base_url": "https://open.feishu.cn",
        "action_ttl_seconds": 3600,
    }
    defaults.update(overrides)
    return FeishuConfig(**defaults)


def _http_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    raw_body: bytes | None = None,
    headers: Mapping[str, str] | None = None,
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
    for name, value in (headers or {}).items():
        request.add_header(name, value)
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


class _EmulatorHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _EmulatorHTTPServer

    def log_message(self, format: str, *args: object) -> None:
        return

    def do_POST(self) -> None:
        raw_length = self.headers.get("Content-Length")
        try:
            length = int(raw_length) if raw_length is not None else 0
        except ValueError:
            length = 0
        raw_body = self.rfile.read(length) if length > 0 else b""
        if self.server.emulator.consume_truncated_send(self.path):
            partial = b'{"code":0,"data"'
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", "500")
            self.end_headers()
            self.wfile.write(partial)
            self.wfile.flush()
            self.close_connection = True
            try:
                self.connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            return
        try:
            parsed_payload = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        except (UnicodeDecodeError, json.JSONDecodeError):
            parsed_payload = None
        status, response = self.server.emulator.handle_post(
            self.path,
            self.headers.get("Authorization"),
            parsed_payload,
        )
        encoded = json.dumps(response, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


class _EmulatorHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, emulator: _FeishuEmulator) -> None:
        self.emulator = emulator
        super().__init__(("127.0.0.1", 0), _EmulatorHandler)


class _FeishuEmulator:
    """Local Feishu OpenAPI server and signed callback client for E2E tests."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.messages: list[dict[str, Any]] = []
        self.token_requests = 0
        self.card_requests = 0
        self.unauthorized_once = False
        self.error_with_secret = False
        self.truncate_next_send = False
        self.truncated_sends = 0
        self._token_counter = 0
        self._valid_tokens: set[str] = set()
        self._server = _EmulatorHTTPServer(self)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=10)

    def consume_truncated_send(self, path: str) -> bool:
        parsed = urlsplit(path)
        with self._lock:
            if self.truncate_next_send and parsed.path == "/open-apis/im/v1/messages":
                self.truncate_next_send = False
                self.truncated_sends += 1
                return True
            return False

    def _authenticate(self, authorization: str | None) -> str | None:
        prefix = "Bearer "
        if not authorization or not authorization.startswith(prefix):
            return None
        token = authorization[len(prefix) :].strip()
        return token if token in self._valid_tokens else None

    def _issue_token(self, payload: Any) -> tuple[int, dict[str, Any]]:
        if (
            not isinstance(payload, dict)
            or payload.get("app_id") != APP_ID
            or payload.get("app_secret") != APP_SECRET
        ):
            return 400, {"code": 10003, "msg": "invalid app credentials"}
        self.token_requests += 1
        self._token_counter += 1
        token = f"tenant-token-{self._token_counter}"
        self._valid_tokens.add(token)
        return 200, {"code": 0, "tenant_access_token": token, "expire": 7200}

    def _handle_send_card(
        self,
        authorization: str | None,
        payload: Any,
    ) -> tuple[int, dict[str, Any]]:
        self.card_requests += 1
        token = self._authenticate(authorization)
        if token is None or self.unauthorized_once:
            self.unauthorized_once = False
            if token is not None:
                self._valid_tokens.discard(token)
            return 401, {"code": 99991663, "msg": "invalid tenant token"}
        if self.error_with_secret:
            self.error_with_secret = False
            return 500, {
                "code": 500,
                "msg": (
                    f"upstream rejected app_secret={APP_SECRET} "
                    f"token={token or ''}"
                ),
            }
        if not isinstance(payload, dict):
            return 400, {"code": 230001, "msg": "invalid payload"}
        content = payload.get("content")
        try:
            card = json.loads(content) if isinstance(content, str) else None
        except json.JSONDecodeError:
            card = None
        if (
            payload.get("msg_type") != "interactive"
            or not isinstance(content, str)
            or not isinstance(card, dict)
            or card.get("schema") != "2.0"
        ):
            return 400, {"code": 230001, "msg": "invalid card payload"}
        message_id = f"om_emulator_{len(self.messages) + 1}"
        self.messages.append(
            {
                "message_id": message_id,
                "receive_id": payload.get("receive_id"),
                "msg_type": payload.get("msg_type"),
                "content": content,
                "card": card,
                "uuid": payload.get("uuid"),
                "authorization": authorization,
            }
        )
        return 200, {"code": 0, "data": {"message_id": message_id}}

    def handle_post(
        self,
        path: str,
        authorization: str | None,
        payload: Any,
    ) -> tuple[int, dict[str, Any]]:
        parsed = urlsplit(path)
        with self._lock:
            if parsed.path == "/open-apis/auth/v3/tenant_access_token/internal":
                return self._issue_token(payload)
            if (
                parsed.path == "/open-apis/im/v1/messages"
                and parsed.query == "receive_id_type=chat_id"
            ):
                return self._handle_send_card(authorization, payload)
        return 404, {"code": 404, "msg": "not found"}

    def latest_card(self) -> dict[str, Any]:
        with self._lock:
            if not self.messages:
                raise AssertionError("No Feishu card messages were sent")
            return self.messages[-1]["card"]

    def wait_for_messages(
        self,
        expected_count: int = 1,
        *,
        timeout: float = 15.0,
    ) -> list[dict[str, Any]]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                if len(self.messages) >= expected_count:
                    return list(self.messages)
            time.sleep(0.02)
        with self._lock:
            count = len(self.messages)
        raise AssertionError(
            f"Expected at least {expected_count} Feishu messages, got {count}"
        )

    def message_count(self) -> int:
        with self._lock:
            return len(self.messages)


@contextmanager
def _running_emulator() -> Iterator[_FeishuEmulator]:
    emulator = _FeishuEmulator()
    emulator.start()
    try:
        yield emulator
    finally:
        emulator.close()


class _RecordingSender:
    def __init__(self, *, failures: int = 0) -> None:
        self.messages: list[dict[str, Any]] = []
        self.failures = failures
        self._lock = threading.Lock()

    def send_card(
        self,
        chat_id: str,
        card: Mapping[str, Any],
        *,
        uuid: str | None = None,
    ) -> str:
        with self._lock:
            if self.failures > 0:
                self.failures -= 1
                raise FeishuApiError("simulated send failure", code="simulated")
            message_id = f"om_recorded_{len(self.messages) + 1}"
            self.messages.append(
                {
                    "message_id": message_id,
                    "chat_id": chat_id,
                    "card": json.loads(json.dumps(card, ensure_ascii=False)),
                    "uuid": uuid,
                }
            )
            return message_id


def _make_packet(run_id: str, incident_id: str) -> ApprovalPacket:
    return ApprovalPacket(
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


def _create_paused_run(
    base: Path,
    *,
    run_id: str = "run-feishu",
    incident_id: str = "INC-FEISHU",
) -> tuple[Path, Path, ApprovalPacket]:
    base.mkdir(parents=True, exist_ok=True)
    workspace = base / "workspace"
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
    packet = _make_packet(run_id, incident_id)
    runs_dir = base / "runs"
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


def _create_isolated_workspace(root: Path, *, inject_fct_bug: bool = False) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    workspace = root / "workspace"
    shutil.copytree(
        LIVE_WORKSPACE,
        workspace,
        ignore=shutil.ignore_patterns(
            ".git",
            ".scratch",
            "logs",
            ".user.yml",
            "__pycache__",
        ),
    )
    if inject_fct_bug:
        fct_path = workspace / "dbt_project" / "models" / "marts" / "fct_daily_gmv.sql"
        original = fct_path.read_text(encoding="utf-8")
        buggy = original.replace(
            "ROUND(SUM(amount_usd), 2)",
            "ROUND(SUM(amount_usd) * 2.0, 2)",
        )
        assert buggy != original
        fct_path.write_text(buggy, encoding="utf-8")
        paths = LakehousePaths.from_workspace(workspace)
        proc = DuckDBAdapter(paths).run_dbt(
            ["run", "--full-refresh", "--select", "fct_daily_gmv"]
        )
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
        ["git", "commit", "-m", "baseline"],
        cwd=workspace,
        check=True,
        capture_output=True,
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
    base: Path,
    *,
    run_id: str,
    incident_id: str,
) -> tuple[Path, Path, ApprovalPacket, Path]:
    prod_ws = _create_isolated_workspace(base, inject_fct_bug=True)
    runs_dir = base / "runs"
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


def _feishu_cli_env(emulator: _FeishuEmulator) -> dict[str, str]:
    return {
        FEISHU_APP_ID_ENV: APP_ID,
        FEISHU_APP_SECRET_ENV: APP_SECRET,
        FEISHU_VERIFICATION_TOKEN_ENV: VERIFICATION_TOKEN,
        FEISHU_ENCRYPT_KEY_ENV: ENCRYPT_KEY,
        FEISHU_APPROVAL_CHAT_ID_ENV: CHAT_ID,
        FEISHU_API_BASE_URL_ENV: emulator.base_url,
    }


@contextmanager
def _serve_cli(
    prod_ws: Path,
    runs_dir: Path,
    secret: str,
    *,
    feishu_env: Mapping[str, str] | None = None,
) -> Iterator[str]:
    port = _free_port()
    env = dict(os.environ)
    env[APPROVAL_SECRET_ENV] = secret
    for name in (
        *REQUIRED_FEISHU_ENV_VARS,
        FEISHU_API_BASE_URL_ENV,
        FEISHU_ACTION_TTL_ENV,
    ):
        env.pop(name, None)
    if feishu_env:
        env.update(feishu_env)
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
                    f"daemon exited early rc={process.returncode}\n"
                    f"stdout={stdout}\nstderr={stderr}"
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


def _make_feishu_daemon_app(
    workspace: Path,
    runs_dir: Path,
    *,
    feishu_config: FeishuConfig | None = None,
    feishu_sender: FeishuCardSender | None = None,
    feishu_clock: Callable[[], float] | None = None,
) -> ApprovalDaemonApp:
    return ApprovalDaemonApp(
        runs_dir=runs_dir,
        secret=APPROVAL_SECRET,
        workspace=workspace,
        feishu_config=feishu_config if feishu_config is not None else _make_feishu_config(),
        feishu_sender=feishu_sender,
        feishu_clock=feishu_clock,
    )


def _feishu_adapter_for(app: ApprovalDaemonApp) -> FeishuApprovalAdapter:
    assert app.feishu_adapter is not None
    return app.feishu_adapter


def _build_approval_card(
    *,
    run_id: str,
    incident_id: str,
    packet: ApprovalPacket,
    issued_at: int,
    expires_at: int,
    approve_nonce: str = "feishu-nonce-approve",
    reject_nonce: str = "feishu-nonce-reject",
) -> dict[str, Any]:
    return build_feishu_approval_card(
        run_id=run_id,
        incident_id=incident_id,
        approval_packet_hash=approval_packet_hash(packet),
        packet=packet,
        issued_at=issued_at,
        expires_at=expires_at,
        approve_nonce=approve_nonce,
        reject_nonce=reject_nonce,
        approval_secret=APPROVAL_SECRET,
    )


def _extract_button_value(card: Mapping[str, Any], decision: str) -> dict[str, Any]:
    elements = card.get("body", {}).get("elements", [])
    for element in elements:
        if not isinstance(element, Mapping) or element.get("tag") != "button":
            continue
        for behavior in element.get("behaviors", []):
            if not isinstance(behavior, Mapping) or behavior.get("type") != "callback":
                continue
            value = behavior.get("value")
            if isinstance(value, Mapping) and value.get("decision") == decision:
                return dict(value)
    raise AssertionError(f"Button {decision!r} not found in card: {card}")


def _card_action_event(
    action_value: Mapping[str, Any],
    *,
    chat_id: str = CHAT_ID,
    actor: str = "ou_test_reviewer",
    action_tag: str = "button",
    event_id: str = "evt-test-1",
    message_id: str = "om_test_message",
    token: str | None = VERIFICATION_TOKEN,
    schema: str = "2.0",
    event_type: str = "card.action.trigger",
    include_operator: bool = True,
) -> dict[str, Any]:
    header: dict[str, Any] = {
        "event_id": event_id,
        "event_type": event_type,
        "app_id": APP_ID,
    }
    if token is not None:
        header["token"] = token
    event: dict[str, Any] = {
        "action": {"tag": action_tag, "value": dict(action_value)},
        "context": {"open_message_id": message_id, "open_chat_id": chat_id},
    }
    if include_operator:
        event["operator"] = {"open_id": actor}
    return {"schema": schema, "header": header, "event": event}


def _post_signed_payload(
    adapter: FeishuApprovalAdapter,
    payload: Mapping[str, Any],
    *,
    route: str = "/feishu/card",
    encrypt: bool = True,
    timestamp: str = "1700000000",
    nonce: str | None = None,
    iv: bytes = FIXED_IV,
    encrypt_key: str = ENCRYPT_KEY,
    include_signature_headers: bool = True,
) -> Any:
    resolved_nonce = (
        nonce
        if nonce is not None
        else f"nonce-request-{next(_REQUEST_NONCE_SEQUENCE)}"
    )
    raw_body, headers = build_signed_feishu_request(
        payload,
        encrypt_key,
        encrypt=encrypt,
        timestamp=timestamp,
        nonce=resolved_nonce,
        iv=iv,
    )
    if not include_signature_headers:
        headers = {"Content-Type": headers["Content-Type"]}
    return adapter.handle(route, headers, raw_body)


def _post_feishu_http(
    base_url: str,
    payload: Mapping[str, Any],
    *,
    route: str = "/feishu/card",
    encrypt: bool = True,
    timestamp: str | None = None,
    nonce: str = "nonce-http-1",
    iv: bytes = FIXED_IV,
) -> tuple[int, dict[str, Any], dict[str, str]]:
    resolved_timestamp = (
        timestamp if timestamp is not None else str(int(time.time()))
    )
    raw_body, headers = build_signed_feishu_request(
        payload,
        ENCRYPT_KEY,
        encrypt=encrypt,
        timestamp=resolved_timestamp,
        nonce=nonce,
        iv=iv,
    )
    return _http_json(
        "POST",
        f"{base_url}{route}",
        raw_body=raw_body,
        headers=headers,
    )


def _audit_records(runs_dir: Path) -> list[dict[str, Any]]:
    path = runs_dir / CALLBACK_AUDIT_FILENAME
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _decision_records(runs_dir: Path, run_id: str) -> list[dict[str, Any]]:
    path = runs_dir / run_id / "approval_decisions.jsonl"
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _git_head_and_count(workspace: Path) -> tuple[str, int]:
    head = subprocess.run(
        ["git", "-C", str(workspace), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    count = subprocess.run(
        ["git", "-C", str(workspace), "rev-list", "--count", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return head, int(count)


def test_feishu_config_parsing_validation_and_secret_redaction() -> None:
    assert FeishuConfig.from_env_optional({}) is None

    partial_secret = "partial-secret-value-should-not-leak"
    with pytest.raises(FeishuConfigError) as exc_info:
        FeishuConfig.from_env_optional(
            {
                FEISHU_APP_ID_ENV: "app-id",
                FEISHU_APP_SECRET_ENV: partial_secret,
            }
        )
    message = str(exc_info.value)
    assert FEISHU_VERIFICATION_TOKEN_ENV in message
    assert FEISHU_ENCRYPT_KEY_ENV in message
    assert FEISHU_APPROVAL_CHAT_ID_ENV in message
    assert partial_secret not in message

    env = {
        FEISHU_APP_ID_ENV: " app-id ",
        FEISHU_APP_SECRET_ENV: APP_SECRET,
        FEISHU_VERIFICATION_TOKEN_ENV: VERIFICATION_TOKEN,
        FEISHU_ENCRYPT_KEY_ENV: ENCRYPT_KEY,
        FEISHU_APPROVAL_CHAT_ID_ENV: CHAT_ID,
        FEISHU_API_BASE_URL_ENV: "https://open.feishu.cn/",
        FEISHU_ACTION_TTL_ENV: "120",
    }
    config = FeishuConfig.from_env_optional(env)
    assert config is not None
    assert config.app_id == "app-id"
    assert config.api_base_url == "https://open.feishu.cn"
    assert config.action_ttl_seconds == 120
    rendered = repr(config)
    for secret in (APP_SECRET, VERIFICATION_TOKEN, ENCRYPT_KEY):
        assert secret not in rendered

    base_env = {
        name: value
        for name, value in env.items()
        if name not in {FEISHU_API_BASE_URL_ENV, FEISHU_ACTION_TTL_ENV}
    }
    for bad_url in (
        "ftp://open.feishu.cn",
        "https://user:pass@open.feishu.cn",
        "https://open.feishu.cn?x=1",
        "https://open.feishu.cn#frag",
    ):
        with pytest.raises(FeishuConfigError):
            FeishuConfig.from_env_optional(
                {**base_env, FEISHU_API_BASE_URL_ENV: bad_url}
            )
    for bad_ttl in ("0", "-5", "abc"):
        with pytest.raises(FeishuConfigError):
            FeishuConfig.from_env_optional(
                {**base_env, FEISHU_ACTION_TTL_ENV: bad_ttl}
            )


def test_cli_serve_rejects_partial_feishu_config_without_leaking_secrets(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv(APPROVAL_SECRET_ENV, APPROVAL_SECRET)
    for name in (
        *REQUIRED_FEISHU_ENV_VARS,
        FEISHU_API_BASE_URL_ENV,
        FEISHU_ACTION_TTL_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(FEISHU_APP_ID_ENV, APP_ID)
    monkeypatch.setenv(FEISHU_APP_SECRET_ENV, APP_SECRET)

    exit_code = cli_main(["serve", "--host", "127.0.0.1", "--port", "0"])
    assert exit_code == 1
    captured = capsys.readouterr()
    assert FEISHU_VERIFICATION_TOKEN_ENV in captured.err
    assert APP_SECRET not in captured.err
    assert APPROVAL_SECRET not in captured.err


def test_feishu_signature_encryption_and_url_verification_fixtures(
    tmp_path: Path,
) -> None:
    fixture_key = "encrypt-key"
    raw_body = b'{"hello":"world"}'
    signature = feishu_request_signature(
        "1700000000",
        "nonce-123",
        fixture_key,
        raw_body,
    )
    assert signature == SIGNATURE_FIXTURE
    headers = {
        "X-Lark-Request-Timestamp": "1700000000",
        "X-Lark-Request-Nonce": "nonce-123",
        "X-Lark-Signature": signature,
    }
    verify_feishu_request_signature(
        headers,
        raw_body,
        fixture_key,
        now=1700000000.0,
    )
    assert has_feishu_signature_headers(headers)
    assert not has_feishu_signature_headers({"Content-Type": "application/json"})

    with pytest.raises(FeishuProtocolError) as exc:
        verify_feishu_request_signature(
            headers,
            raw_body + b" ",
            fixture_key,
            now=1700000000.0,
        )
    assert exc.value.status == 401
    assert exc.value.code == "invalid_signature"
    with pytest.raises(FeishuProtocolError) as exc:
        verify_feishu_request_signature(
            {"X-Lark-Signature": signature},
            raw_body,
            fixture_key,
        )
    assert exc.value.status == 401
    assert exc.value.code == "missing_signature_headers"

    encrypted = encrypt_feishu_payload(
        {"challenge": "abc"},
        fixture_key,
        iv=FIXED_IV,
    )
    assert encrypted == ENCRYPTED_FIXTURE
    assert decrypt_feishu_payload(encrypted, fixture_key) == {"challenge": "abc"}
    with pytest.raises(FeishuProtocolError) as exc:
        decrypt_feishu_payload(encrypted, "wrong-key")
    assert exc.value.status == 400
    assert exc.value.code == "invalid_encrypted_payload"
    with pytest.raises(ValueError):
        encrypt_feishu_payload({"a": 1}, fixture_key, iv=b"short")

    tampered_raw = bytearray(base64.b64decode(encrypted.encode("ascii")))
    tampered_raw[-1] ^= 0xFF
    invalid_encrypted = [
        "***not-base64***",
        base64.b64encode(b"short").decode("ascii"),
        base64.b64encode(bytes(tampered_raw)).decode("ascii"),
    ]
    for invalid in invalid_encrypted:
        with pytest.raises(FeishuProtocolError) as exc:
            decrypt_feishu_payload(invalid, fixture_key)
        assert exc.value.code == "invalid_encrypted_payload"

    workspace, runs_dir, _ = _create_paused_run(tmp_path)
    app = _make_feishu_daemon_app(
        workspace,
        runs_dir,
        feishu_clock=lambda: 1700000000.0,
    )
    adapter = _feishu_adapter_for(app)

    v1_plain, _ = build_signed_feishu_request(
        {
            "type": "url_verification",
            "token": VERIFICATION_TOKEN,
            "challenge": "v1-challenge",
        },
        ENCRYPT_KEY,
        encrypt=False,
    )
    response = adapter.handle("/feishu/events", {}, v1_plain)
    assert response.status == 200
    assert response.payload == {"challenge": "v1-challenge"}
    assert _audit_records(runs_dir)[-1]["outcome"] == "verified"

    v2_payload = {
        "schema": "2.0",
        "header": {
            "event_type": "url_verification",
            "token": VERIFICATION_TOKEN,
        },
        "challenge": "v2-challenge",
    }
    v2_raw, v2_headers = build_signed_feishu_request(
        v2_payload,
        ENCRYPT_KEY,
        encrypt=True,
        timestamp="1700000000",
        nonce="n2",
        iv=FIXED_IV,
    )
    response = adapter.handle("/feishu/events", {}, v2_raw)
    assert response.status == 401
    assert response.payload["code"] == "missing_signature_headers"

    response = adapter.handle("/feishu/events", v2_headers, v2_raw)
    assert response.status == 200
    assert response.payload == {"challenge": "v2-challenge"}

    bad_headers = {**v2_headers, "X-Lark-Signature": "0" * 64}
    response = adapter.handle("/feishu/events", bad_headers, v2_raw)
    assert response.status == 401
    assert response.payload["code"] == "invalid_signature"

    bad_token_payload = {
        "schema": "2.0",
        "header": {
            "event_type": "url_verification",
            "token": "wrong-token",
        },
        "challenge": "nope",
    }
    response = _post_signed_payload(
        adapter,
        bad_token_payload,
        route="/feishu/events",
    )
    assert response.status == 401
    assert response.payload["code"] == "invalid_verification_token"


def test_feishu_action_signing_card_structure_and_secret_hygiene() -> None:
    issued_at = 1700000000
    expires_at = issued_at + 300
    value = mint_feishu_action_value(
        run_id="run-card",
        incident_id="INC-CARD",
        approval_packet_hash="a" * 64,
        decision="approve",
        nonce="nonce-card-approve",
        issued_at=issued_at,
        expires_at=expires_at,
        secret=APPROVAL_SECRET,
    )
    action = verify_feishu_action_value(value, secret=APPROVAL_SECRET)
    assert isinstance(action, FeishuApprovalAction)
    assert action.decision == "approve"
    ensure_action_not_expired(action, expires_at - 1)
    with pytest.raises(FeishuActionExpiredError):
        ensure_action_not_expired(action, expires_at)

    with pytest.raises(FeishuActionError) as exc:
        verify_feishu_action_value(
            {**value, "decision": "reject"},
            secret=APPROVAL_SECRET,
        )
    assert exc.value.code == "invalid_action_signature"
    with pytest.raises(FeishuActionError) as exc:
        verify_feishu_action_value({"run_id": "x"}, secret=APPROVAL_SECRET)
    assert exc.value.code == "invalid_action_value"
    with pytest.raises(ValueError):
        mint_feishu_action_value(
            run_id="../escape",
            incident_id="INC-CARD",
            approval_packet_hash="a" * 64,
            decision="approve",
            nonce="nonce",
            issued_at=issued_at,
            expires_at=expires_at,
            secret=APPROVAL_SECRET,
        )
    with pytest.raises(ValueError):
        mint_feishu_action_value(
            run_id="run-card",
            incident_id="INC-CARD",
            approval_packet_hash="a" * 64,
            decision="approve",
            nonce="nonce",
            issued_at=issued_at,
            expires_at=issued_at,
            secret=APPROVAL_SECRET,
        )

    packet = _make_packet("run-card", "INC-CARD")
    card = _build_approval_card(
        run_id="run-card",
        incident_id="INC-CARD",
        packet=packet,
        issued_at=issued_at,
        expires_at=expires_at,
        approve_nonce="nonce-card-approve",
        reject_nonce="nonce-card-reject",
    )
    assert card["schema"] == "2.0"
    assert card["header"]["template"] == "orange"
    button_elements = [
        item for item in card["body"]["elements"] if item.get("tag") == "button"
    ]
    assert len(button_elements) == 2
    for element in button_elements:
        behavior = element["behaviors"][0]
        assert behavior["type"] == "callback"
        verified = verify_feishu_action_value(
            behavior["value"],
            secret=APPROVAL_SECRET,
        )
        assert verified.run_id == "run-card"
    approve_value = _extract_button_value(card, "approve")
    reject_value = _extract_button_value(card, "reject")
    assert approve_value["nonce"] == "nonce-card-approve"
    assert reject_value["nonce"] == "nonce-card-reject"
    serialized = json.dumps(card, ensure_ascii=False)
    for secret in (APPROVAL_SECRET, APP_SECRET, VERIFICATION_TOKEN, ENCRYPT_KEY):
        assert secret not in serialized

    status_card = build_feishu_status_card(
        title="Done",
        template="green",
        lines=["**Status:** RESOLVED"],
    )
    assert status_card["schema"] == "2.0"
    assert all(
        item.get("tag") != "button" for item in status_card["body"]["elements"]
    )


def test_feishu_openapi_client_caches_tokens_refreshes_and_redacts_secrets() -> None:
    with _running_emulator() as emulator:
        config = _make_feishu_config(api_base_url=emulator.base_url)
        with pytest.raises(ValueError):
            FeishuOpenApiClient(config, timeout_seconds=0)
        client = FeishuOpenApiClient(config)
        card = build_feishu_status_card(
            title="Test",
            template="blue",
            lines=["hello"],
        )
        first_id = client.send_card(CHAT_ID, card, uuid="uuid-1")
        second_id = client.send_card(CHAT_ID, card, uuid="uuid-2")
        assert first_id == "om_emulator_1"
        assert second_id == "om_emulator_2"
        assert emulator.token_requests == 1
        assert emulator.card_requests == 2
        assert len(emulator.messages) == 2
        sent = emulator.messages[0]
        assert sent["receive_id"] == CHAT_ID
        assert sent["msg_type"] == "interactive"
        assert sent["uuid"] == "uuid-1"
        assert json.loads(sent["content"]) == card
        assert sent["authorization"] == "Bearer tenant-token-1"

        emulator.unauthorized_once = True
        third_id = client.send_card(CHAT_ID, card, uuid="uuid-3")
        assert third_id == "om_emulator_3"
        assert emulator.token_requests == 2
        assert emulator.card_requests == 4

        emulator.error_with_secret = True
        with pytest.raises(FeishuApiError) as exc:
            client.send_card(CHAT_ID, card)
        message = str(exc.value)
        assert APP_SECRET not in message
        assert "tenant-token-2" not in message
        assert "HTTP 500" in message
        assert "[REDACTED]" in message


def test_feishu_dispatcher_sends_once_retries_and_tracks_state_changes(
    tmp_path: Path,
) -> None:
    _, runs_dir, packet = _create_paused_run(tmp_path)
    sender = _RecordingSender(failures=1)
    dispatcher = FeishuApprovalDispatcher(
        config=_make_feishu_config(action_ttl_seconds=300),
        approval_secret=APPROVAL_SECRET,
        runs_dir=runs_dir,
        sender=sender,
        poll_interval_seconds=0.01,
        clock=lambda: 1700000000.0,
    )
    assert dispatcher.notify_run("run-feishu") is False
    assert sender.messages == []
    marker_path = runs_dir / "run-feishu" / NOTIFICATION_FILENAME
    assert not marker_path.exists()

    assert dispatcher.notify_run("run-feishu") is True
    assert len(sender.messages) == 1
    assert dispatcher.notify_run("run-feishu") is False
    assert len(sender.messages) == 1
    assert marker_path.is_file()

    sent = sender.messages[0]
    assert sent["chat_id"] == CHAT_ID
    assert sent["uuid"].startswith("dataops-")
    assert len(sent["uuid"]) <= 50
    approve_value = _extract_button_value(sent["card"], "approve")
    reject_value = _extract_button_value(sent["card"], "reject")
    assert approve_value["run_id"] == "run-feishu"
    assert approve_value["expires_at"] == 1700000300
    assert reject_value["decision"] == "reject"
    verify_feishu_action_value(approve_value, secret=APPROVAL_SECRET)
    verify_feishu_action_value(reject_value, secret=APPROVAL_SECRET)

    marker_text = marker_path.read_text(encoding="utf-8")
    marker = json.loads(marker_text)
    assert marker["message_id"] == sent["message_id"]
    assert marker["approval_packet_hash"] == approval_packet_hash(packet)
    assert marker["sent_at"] == 1700000000
    assert marker["expires_at"] == 1700000300
    assert marker["chat_id"] == CHAT_ID
    for secret in (APP_SECRET, VERIFICATION_TOKEN, ENCRYPT_KEY, APPROVAL_SECRET):
        assert secret not in marker_text

    state_store = CheckpointStore(runs_dir, "run-feishu")
    latest_state = state_store.load_latest()
    updated_state = latest_state.model_copy(
        update={"turn": latest_state.turn + 1, "rejection_count": 1}
    )
    state_store.append("hitl_requested_again", updated_state)
    assert dispatcher.notify_run("run-feishu") is True
    assert len(sender.messages) == 2
    second = sender.messages[1]
    assert second["uuid"] != sent["uuid"]
    second_approve = _extract_button_value(second["card"], "approve")
    assert second_approve["nonce"] != approve_value["nonce"]
    assert dispatcher.scan_once() == 0

    (runs_dir / "not-a-run").mkdir()
    (runs_dir / "stray.txt").write_text("x", encoding="utf-8")
    resolved_state = updated_state.model_copy(update={"status": "RESOLVED"})
    state_store.append("run_promoted", resolved_state)
    assert dispatcher.scan_once() == 0
    assert len(sender.messages) == 2


def test_feishu_dispatcher_background_thread_polls_and_stops(tmp_path: Path) -> None:
    _, runs_dir, _ = _create_paused_run(tmp_path)
    sender = _RecordingSender()
    dispatcher = FeishuApprovalDispatcher(
        config=_make_feishu_config(),
        approval_secret=APPROVAL_SECRET,
        runs_dir=runs_dir,
        sender=sender,
        poll_interval_seconds=0.02,
        clock=lambda: 1700000000.0,
    )
    try:
        dispatcher.start()
        dispatcher.start()
        deadline = time.monotonic() + 5.0
        while not sender.messages and time.monotonic() < deadline:
            time.sleep(0.02)
        assert len(sender.messages) == 1
    finally:
        dispatcher.stop()
    time.sleep(0.05)
    assert len(sender.messages) == 1


def test_feishu_dispatcher_resends_expired_card_with_fresh_actions(
    tmp_path: Path,
) -> None:
    _, runs_dir, _ = _create_paused_run(tmp_path)
    now = [1700000000.0]
    sender = _RecordingSender()
    dispatcher = FeishuApprovalDispatcher(
        config=_make_feishu_config(action_ttl_seconds=60),
        approval_secret=APPROVAL_SECRET,
        runs_dir=runs_dir,
        sender=sender,
        poll_interval_seconds=0.01,
        clock=lambda: now[0],
    )
    marker_path = runs_dir / "run-feishu" / NOTIFICATION_FILENAME

    assert dispatcher.notify_run("run-feishu") is True
    assert len(sender.messages) == 1
    first = sender.messages[0]
    first_approve = _extract_button_value(first["card"], "approve")
    first_reject = _extract_button_value(first["card"], "reject")
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    assert marker["expires_at"] == 1700000060

    now[0] = 1700000059.0
    assert dispatcher.notify_run("run-feishu") is False
    assert len(sender.messages) == 1

    now[0] = 1700000060.0
    assert dispatcher.notify_run("run-feishu") is True
    assert len(sender.messages) == 2
    second = sender.messages[1]
    second_approve = _extract_button_value(second["card"], "approve")
    second_reject = _extract_button_value(second["card"], "reject")
    verify_feishu_action_value(second_approve, secret=APPROVAL_SECRET)
    verify_feishu_action_value(second_reject, secret=APPROVAL_SECRET)
    assert second["uuid"] != first["uuid"]
    assert second["message_id"] != first["message_id"]
    assert second_approve["nonce"] != first_approve["nonce"]
    assert second_reject["nonce"] != first_reject["nonce"]
    assert second_approve["issued_at"] == 1700000060
    assert second_reject["issued_at"] == 1700000060
    assert second_approve["expires_at"] == 1700000120
    assert second_reject["expires_at"] == 1700000120
    assert second_approve["signature"] != first_approve["signature"]

    updated_marker = json.loads(marker_path.read_text(encoding="utf-8"))
    assert updated_marker["message_id"] == second["message_id"]
    assert updated_marker["sent_at"] == 1700000060
    assert updated_marker["expires_at"] == 1700000120
    assert dispatcher.notify_run("run-feishu") is False
    assert len(sender.messages) == 2


def test_feishu_dispatcher_recovers_from_truncated_send_response(
    tmp_path: Path,
) -> None:
    _, runs_dir, _ = _create_paused_run(tmp_path)
    with _running_emulator() as emulator:
        emulator.truncate_next_send = True
        config = _make_feishu_config(api_base_url=emulator.base_url)
        dispatcher = FeishuApprovalDispatcher(
            config=config,
            approval_secret=APPROVAL_SECRET,
            runs_dir=runs_dir,
            sender=FeishuOpenApiClient(config, timeout_seconds=2.0),
            poll_interval_seconds=0.02,
            clock=lambda: 1700000000.0,
        )
        try:
            dispatcher.start()
            messages = emulator.wait_for_messages(1, timeout=5.0)
        finally:
            dispatcher.stop()
        assert emulator.truncated_sends == 1
        assert len(messages) == 1


def test_feishu_adapter_reject_replay_expiry_and_state_conflicts(
    tmp_path: Path,
) -> None:
    workspace, runs_dir, packet = _create_paused_run(tmp_path)
    clock = [1700000000]
    app = _make_feishu_daemon_app(
        workspace,
        runs_dir,
        feishu_clock=lambda: float(clock[0]),
    )
    adapter = _feishu_adapter_for(app)
    checkpoint_store = CheckpointStore(runs_dir, "run-feishu")
    events_before = checkpoint_store.read_events()
    card = _build_approval_card(
        run_id="run-feishu",
        incident_id="INC-FEISHU",
        packet=packet,
        issued_at=clock[0],
        expires_at=clock[0] + 60,
        approve_nonce="nonce-approve-1",
        reject_nonce="nonce-reject-1",
    )
    reject_value = _extract_button_value(card, "reject")
    approve_value = _extract_button_value(card, "approve")

    response = _post_signed_payload(adapter, _card_action_event(reject_value))
    assert response.status == 200
    assert response.payload["toast"]["type"] == "success"
    assert response.payload["card"]["type"] == "raw"
    assert response.payload["card"]["data"]["schema"] == "2.0"
    state = checkpoint_store.load_latest()
    assert state.status == "RUNNING"
    assert state.rejection_count == 1
    assert state.max_turns == 28
    events_after = checkpoint_store.read_events()
    assert len(events_after) == len(events_before) + 1
    assert events_after[-1]["event_type"] == "hitl_rejected"
    decisions = _decision_records(runs_dir, "run-feishu")
    assert len(decisions) == 1
    record = decisions[0]
    assert record["channel"] == "feishu"
    assert record["actor"] == "ou_test_reviewer"
    assert record["decision"] == "reject"
    assert record["nonce"] == "nonce-reject-1"
    assert record["reason"] == "Rejected via Feishu approval card."
    audits = _audit_records(runs_dir)
    assert audits[-1]["outcome"] == "applied"
    assert audits[-1]["reason"] == "reject_applied"
    assert audits[-1]["channel"] == "feishu"

    clock[0] += 3600
    replay = _post_signed_payload(
        adapter,
        _card_action_event(reject_value),
        timestamp="1700003600",
    )
    assert replay.status == 200
    assert replay.payload["toast"]["type"] == "info"
    assert "already" in replay.payload["toast"]["content"].lower()
    assert checkpoint_store.read_events() == events_after
    assert len(_decision_records(runs_dir, "run-feishu")) == 1
    audits = _audit_records(runs_dir)
    assert audits[-1]["outcome"] == "replayed"
    assert audits[-1]["reason"] == "already_applied"

    clock[0] = 1700000000
    conflict = _post_signed_payload(adapter, _card_action_event(approve_value))
    assert conflict.status == 200
    assert conflict.payload["toast"]["type"] == "error"
    assert checkpoint_store.read_events() == events_after
    assert len(_decision_records(runs_dir, "run-feishu")) == 1
    audits = _audit_records(runs_dir)
    assert audits[-1]["outcome"] == "rejected"
    assert audits[-1]["reason"] == "decision_conflict"


def test_feishu_adapter_expired_action_changes_nothing(tmp_path: Path) -> None:
    workspace, runs_dir, packet = _create_paused_run(tmp_path)
    app = _make_feishu_daemon_app(
        workspace,
        runs_dir,
        feishu_clock=lambda: 1700000100.0,
    )
    adapter = _feishu_adapter_for(app)
    card = _build_approval_card(
        run_id="run-feishu",
        incident_id="INC-FEISHU",
        packet=packet,
        issued_at=1700000000,
        expires_at=1700000060,
    )
    approve_value = _extract_button_value(card, "approve")
    checkpoint_store = CheckpointStore(runs_dir, "run-feishu")
    events_before = checkpoint_store.read_events()

    response = _post_signed_payload(adapter, _card_action_event(approve_value))
    assert response.status == 200
    assert response.payload["toast"]["type"] == "warning"
    assert response.payload["card"]["data"]["header"]["template"] == "yellow"
    assert checkpoint_store.read_events() == events_before
    assert checkpoint_store.load_latest().status == "AWAITING_APPROVAL"
    assert _decision_records(runs_dir, "run-feishu") == []
    audit = _audit_records(runs_dir)[-1]
    assert audit["outcome"] == "expired"
    assert audit["reason"] == "action_expired"


def test_feishu_adapter_invalid_actions_are_rejected_and_audited(
    tmp_path: Path,
) -> None:
    workspace, runs_dir, packet = _create_paused_run(tmp_path)
    app = _make_feishu_daemon_app(
        workspace,
        runs_dir,
        feishu_clock=lambda: 1700000000.0,
    )
    adapter = _feishu_adapter_for(app)
    checkpoint_store = CheckpointStore(runs_dir, "run-feishu")
    events_before = checkpoint_store.read_events()
    card = _build_approval_card(
        run_id="run-feishu",
        incident_id="INC-FEISHU",
        packet=packet,
        issued_at=1700000000,
        expires_at=1700003600,
    )
    valid_value = _extract_button_value(card, "approve")

    forged_value = {**valid_value, "signature": "0" * 64}
    cases: list[tuple[str, dict[str, Any], str]] = [
        (
            "wrong-chat",
            _card_action_event(valid_value, chat_id="oc_other_chat"),
            "chat_mismatch",
        ),
        (
            "missing-operator",
            _card_action_event(valid_value, include_operator=False),
            "missing_actor",
        ),
        (
            "bad-tag",
            _card_action_event(valid_value, action_tag="select_static"),
            "invalid_card_action_tag",
        ),
        (
            "forged-action",
            _card_action_event(forged_value),
            "invalid_action_signature",
        ),
        (
            "malformed-value",
            _card_action_event({"bad": "shape"}),
            "invalid_action_value",
        ),
    ]
    for label, event, expected_reason in cases:
        response = _post_signed_payload(adapter, event)
        assert response.status == 200, label
        assert response.payload["toast"]["type"] == "error", label
        assert response.payload["card"]["data"]["schema"] == "2.0", label
        assert checkpoint_store.read_events() == events_before, label
        assert checkpoint_store.load_latest().status == "AWAITING_APPROVAL", label
        assert _decision_records(runs_dir, "run-feishu") == [], label
        audit = _audit_records(runs_dir)[-1]
        assert audit["outcome"] == "rejected", label
        assert audit["reason"] == expected_reason, label

    conflict_value = mint_feishu_action_value(
        run_id="run-feishu",
        incident_id="INC-FEISHU",
        approval_packet_hash=approval_packet_hash(packet),
        decision="approve",
        nonce="nonce-conflict",
        issued_at=1700000000,
        expires_at=1700003600,
        secret=APPROVAL_SECRET,
    )
    store = FileApprovalStore(runs_dir, "run-feishu")
    store.record_decision(
        ApprovalDecisionRecord(
            run_id="run-feishu",
            incident_id="INC-FEISHU",
            approval_packet_hash=approval_packet_hash(packet),
            nonce="nonce-conflict",
            decision="approve",
            actor="ou_other_reviewer",
            channel="feishu",
            reason="Approved via Feishu approval card.",
            outcome={"status": "RESOLVED", "promotion": None},
        )
    )
    response = _post_signed_payload(adapter, _card_action_event(conflict_value))
    assert response.status == 200
    assert response.payload["toast"]["type"] == "error"
    assert checkpoint_store.read_events() == events_before
    assert checkpoint_store.load_latest().status == "AWAITING_APPROVAL"
    assert len(_decision_records(runs_dir, "run-feishu")) == 1
    audit = _audit_records(runs_dir)[-1]
    assert audit["outcome"] == "rejected"
    assert audit["reason"] == "nonce_conflict"


def test_feishu_adapter_approve_real_paused_run_and_replay_once(tmp_path: Path) -> None:
    run_id = "run-feishu-approve"
    incident_id = "INC-FEISHU-APPROVE"
    prod_ws, runs_dir, packet, wt = _create_real_paused_run(
        tmp_path,
        run_id=run_id,
        incident_id=incident_id,
    )
    app = _make_feishu_daemon_app(
        prod_ws,
        runs_dir,
        feishu_clock=lambda: 1700000000.0,
    )
    adapter = _feishu_adapter_for(app)
    checkpoint_store = CheckpointStore(runs_dir, run_id)
    events_before = checkpoint_store.read_events()
    head_before, count_before = _git_head_and_count(prod_ws)
    card = _build_approval_card(
        run_id=run_id,
        incident_id=incident_id,
        packet=packet,
        issued_at=1700000000,
        expires_at=1700000300,
        approve_nonce="nonce-approve-real",
    )
    approve_value = _extract_button_value(card, "approve")

    response = _post_signed_payload(
        adapter,
        _card_action_event(approve_value, event_id="evt-approve-real"),
        nonce="nonce-request-approve-1",
    )
    assert response.status == 200
    assert response.payload["toast"]["type"] == "success"
    assert response.payload["card"]["type"] == "raw"
    assert response.payload["card"]["data"]["schema"] == "2.0"

    assert checkpoint_store.load_latest().status == "RESOLVED"
    events_after = checkpoint_store.read_events()
    assert len(events_after) == len(events_before) + 1
    assert events_after[-1]["event_type"] == "run_promoted"
    decisions = _decision_records(runs_dir, run_id)
    assert len(decisions) == 1
    record = decisions[0]
    assert record["channel"] == "feishu"
    assert record["actor"] == "ou_test_reviewer"
    assert record["decision"] == "approve"
    assert record["nonce"] == "nonce-approve-real"
    assert record["reason"] == "Approved via Feishu approval card."
    assert record["outcome"]["status"] == "RESOLVED"

    promoted_head, promoted_count = _git_head_and_count(prod_ws)
    assert promoted_head != head_before
    assert promoted_count == count_before + 1
    assert not wt.exists()
    fct_path = prod_ws / "dbt_project" / "models" / "marts" / "fct_daily_gmv.sql"
    assert "* 2.0" not in fct_path.read_text(encoding="utf-8")
    audit = _audit_records(runs_dir)[-1]
    assert audit["outcome"] == "applied"
    assert audit["reason"] == "approve_applied"
    assert audit["channel"] == "feishu"

    replay = _post_signed_payload(
        adapter,
        _card_action_event(approve_value, event_id="evt-approve-real-2"),
        nonce="nonce-request-approve-2",
    )
    assert replay.status == 200
    assert replay.payload["toast"]["type"] == "info"
    assert "already" in replay.payload["toast"]["content"].lower()
    assert checkpoint_store.read_events() == events_after
    assert len(_decision_records(runs_dir, run_id)) == 1
    assert _git_head_and_count(prod_ws) == (promoted_head, promoted_count)
    replay_audit = _audit_records(runs_dir)[-1]
    assert replay_audit["outcome"] == "replayed"
    assert replay_audit["reason"] == "already_applied"


def test_feishu_card_action_concurrent_duplicate_reject_applies_once(
    tmp_path: Path,
) -> None:
    workspace, runs_dir, packet = _create_paused_run(tmp_path)
    app = _make_feishu_daemon_app(
        workspace,
        runs_dir,
        feishu_clock=lambda: 1700000000.0,
    )
    checkpoint_store = CheckpointStore(runs_dir, "run-feishu")
    events_before = checkpoint_store.read_events()
    card = _build_approval_card(
        run_id="run-feishu",
        incident_id="INC-FEISHU",
        packet=packet,
        issued_at=1700000000,
        expires_at=1700000600,
        reject_nonce="nonce-concurrent-reject",
    )
    reject_value = _extract_button_value(card, "reject")
    event = _card_action_event(reject_value, event_id="evt-concurrent-reject")
    barrier = threading.Barrier(2)

    with _running_server(app) as base_url:

        def call_once(index: int) -> tuple[int, dict[str, Any], dict[str, str]]:
            barrier.wait(timeout=10)
            return _post_feishu_http(
                base_url,
                event,
                timestamp="1700000000",
                nonce=f"nonce-concurrent-http-{index}",
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(call_once, (0, 1)))

    assert [status for status, _, _ in results] == [200, 200]
    assert sorted(payload["toast"]["type"] for _, payload, _ in results) == [
        "info",
        "success",
    ]
    state = checkpoint_store.load_latest()
    assert state.status == "RUNNING"
    assert state.rejection_count == 1
    assert state.max_turns == 28
    events_after = checkpoint_store.read_events()
    assert len(events_after) == len(events_before) + 1
    assert [item["event_type"] for item in events_after].count("hitl_rejected") == 1
    decisions = _decision_records(runs_dir, "run-feishu")
    assert len(decisions) == 1
    assert decisions[0]["nonce"] == "nonce-concurrent-reject"
    audits = _audit_records(runs_dir)
    assert len(audits) == 2
    assert sorted(audit["outcome"] for audit in audits) == ["applied", "replayed"]
    replayed = next(audit for audit in audits if audit["outcome"] == "replayed")
    assert replayed["reason"] in {"already_applied", "concurrent_replay"}


def test_feishu_protocol_errors_are_rejected_and_audited_without_state_change(
    tmp_path: Path,
) -> None:
    workspace, runs_dir, packet = _create_paused_run(tmp_path)
    app = _make_feishu_daemon_app(
        workspace,
        runs_dir,
        feishu_clock=lambda: 1700000000.0,
    )
    adapter = _feishu_adapter_for(app)
    checkpoint_store = CheckpointStore(runs_dir, "run-feishu")
    events_before = checkpoint_store.read_events()
    card = _build_approval_card(
        run_id="run-feishu",
        incident_id="INC-FEISHU",
        packet=packet,
        issued_at=1700000000,
        expires_at=1700000600,
    )
    approve_value = _extract_button_value(card, "approve")
    valid_event = _card_action_event(approve_value, event_id="evt-protocol-valid")

    malformed = adapter.handle("/feishu/card", {}, b"{not-json")
    assert malformed.status == 400
    assert malformed.payload["code"] == "invalid_json"
    assert _audit_records(runs_dir)[-1]["reason"] == "invalid_json"

    broken_encrypted = adapter.handle("/feishu/card", {}, b'{"encrypt":"***bad***"}')
    assert broken_encrypted.status == 401
    assert broken_encrypted.payload["code"] == "missing_signature_headers"
    assert _audit_records(runs_dir)[-1]["reason"] == "missing_signature_headers"

    missing_headers = _post_signed_payload(
        adapter,
        valid_event,
        include_signature_headers=False,
    )
    assert missing_headers.status == 401
    assert missing_headers.payload["code"] == "missing_signature_headers"

    wrong_signature_body, wrong_signature_headers = build_signed_feishu_request(
        valid_event,
        ENCRYPT_KEY,
        encrypt=True,
        timestamp="1700000000",
        nonce="nonce-wrong-signature",
        iv=FIXED_IV,
    )
    wrong_signature_headers["X-Lark-Signature"] = "0" * 64
    invalid_signature = adapter.handle(
        "/feishu/card",
        wrong_signature_headers,
        wrong_signature_body,
    )
    assert invalid_signature.status == 401
    assert invalid_signature.payload["code"] == "invalid_signature"

    invalid_token = _post_signed_payload(
        adapter,
        _card_action_event(
            approve_value,
            event_id="evt-wrong-token",
            token="wrong-verification-token",
        ),
    )
    assert invalid_token.status == 401
    assert invalid_token.payload["code"] == "invalid_verification_token"

    unsupported_schema = _post_signed_payload(
        adapter,
        _card_action_event(
            approve_value,
            event_id="evt-old-schema",
            schema="1.0",
        ),
    )
    assert unsupported_schema.status == 400
    assert unsupported_schema.payload["code"] == "unsupported_schema"

    invalid_card_action = _post_signed_payload(
        adapter,
        {
            "schema": "2.0",
            "header": {
                "event_type": "card.action.trigger",
                "token": VERIFICATION_TOKEN,
            },
        },
    )
    assert invalid_card_action.status == 400
    assert invalid_card_action.payload["code"] == "invalid_card_action"

    ignored = _post_signed_payload(
        adapter,
        _card_action_event(
            approve_value,
            event_id="evt-ignored",
            event_type="im.message.receive_v1",
        ),
    )
    assert ignored.status == 200
    assert ignored.payload == {"msg": "ignored"}
    ignored_audit = _audit_records(runs_dir)[-1]
    assert ignored_audit["outcome"] == "ignored"
    assert ignored_audit["reason"] == "unsupported_event_type"

    missing_run_value = mint_feishu_action_value(
        run_id="run-does-not-exist",
        incident_id="INC-MISSING",
        approval_packet_hash="b" * 64,
        decision="approve",
        nonce="nonce-missing-run",
        issued_at=1700000000,
        expires_at=1700000600,
        secret=APPROVAL_SECRET,
    )
    missing_run = _post_signed_payload(
        adapter,
        _card_action_event(missing_run_value, event_id="evt-missing-run"),
    )
    assert missing_run.status == 200
    assert missing_run.payload["toast"]["type"] == "error"
    missing_run_audit = _audit_records(runs_dir)[-1]
    assert missing_run_audit["outcome"] == "rejected"
    assert missing_run_audit["reason"] == "run_not_found"

    assert checkpoint_store.read_events() == events_before
    assert checkpoint_store.load_latest().status == "AWAITING_APPROVAL"
    assert _decision_records(runs_dir, "run-feishu") == []


def test_feishu_non_ascii_auth_values_are_rejected_and_audited(
    tmp_path: Path,
) -> None:
    workspace, runs_dir, packet = _create_paused_run(tmp_path)
    app = _make_feishu_daemon_app(
        workspace,
        runs_dir,
        feishu_clock=lambda: 1700000000.0,
    )
    adapter = _feishu_adapter_for(app)
    checkpoint_store = CheckpointStore(runs_dir, "run-feishu")
    events_before = checkpoint_store.read_events()
    card = _build_approval_card(
        run_id="run-feishu",
        incident_id="INC-FEISHU",
        packet=packet,
        issued_at=1700000000,
        expires_at=1700003600,
    )
    approve_value = _extract_button_value(card, "approve")
    non_ascii = "\u7b7e\u540d"

    raw_body, headers = build_signed_feishu_request(
        _card_action_event(approve_value, event_id="evt-non-ascii-auth"),
        ENCRYPT_KEY,
        encrypt=True,
        timestamp="1700000000",
        nonce="nonce-non-ascii-auth",
        iv=FIXED_IV,
    )
    response = adapter.handle(
        "/feishu/card",
        {**headers, "X-Lark-Signature": non_ascii},
        raw_body,
    )
    assert response.status == 401
    assert response.payload["code"] == "invalid_signature"
    audit = _audit_records(runs_dir)[-1]
    assert audit["outcome"] == "rejected"
    assert audit["reason"] == "invalid_signature"

    url_body = json.dumps(
        {
            "type": "url_verification",
            "token": non_ascii,
            "challenge": "challenge-non-ascii",
        }
    ).encode("utf-8")
    response = adapter.handle("/feishu/events", {}, url_body)
    assert response.status == 401
    assert response.payload["code"] == "invalid_verification_token"
    audit = _audit_records(runs_dir)[-1]
    assert audit["outcome"] == "rejected"
    assert audit["reason"] == "invalid_verification_token"

    forged_value = {**approve_value, "signature": non_ascii}
    raw_body, headers = build_signed_feishu_request(
        _card_action_event(forged_value, event_id="evt-non-ascii-action"),
        ENCRYPT_KEY,
        encrypt=True,
        timestamp="1700000000",
        nonce="nonce-non-ascii-action",
        iv=FIXED_IV,
    )
    response = adapter.handle("/feishu/card", headers, raw_body)
    assert response.status == 200
    assert response.payload["toast"]["type"] == "error"
    audit = _audit_records(runs_dir)[-1]
    assert audit["outcome"] == "rejected"
    assert audit["reason"] == "invalid_action_signature"
    assert checkpoint_store.read_events() == events_before
    assert checkpoint_store.load_latest().status == "AWAITING_APPROVAL"
    assert _decision_records(runs_dir, "run-feishu") == []


def test_feishu_malformed_json_shapes_are_rejected_and_audited(
    tmp_path: Path,
) -> None:
    workspace, runs_dir, _ = _create_paused_run(tmp_path)
    app = _make_feishu_daemon_app(
        workspace,
        runs_dir,
        feishu_clock=lambda: 1700000000.0,
    )
    adapter = _feishu_adapter_for(app)
    checkpoint_store = CheckpointStore(runs_dir, "run-feishu")
    events_before = checkpoint_store.read_events()
    malformed_cases = [
        ("deeply_nested", b"[" * 30000 + b"]" * 30000),
        ("huge_integer", b'{"n":' + b"1" * 5000 + b"}"),
    ]
    for label, raw_body in malformed_cases:
        audits_before = len(_audit_records(runs_dir))
        response = adapter.handle("/feishu/card", {}, raw_body)
        assert response.status == 400, label
        assert response.payload["code"] == "invalid_json", label
        audits = _audit_records(runs_dir)
        assert len(audits) == audits_before + 1, label
        assert audits[-1]["outcome"] == "rejected", label
        assert audits[-1]["reason"] == "invalid_json", label
    assert checkpoint_store.read_events() == events_before
    assert checkpoint_store.load_latest().status == "AWAITING_APPROVAL"


def test_feishu_signature_checked_before_payload_decoding(
    tmp_path: Path,
) -> None:
    workspace, runs_dir, packet = _create_paused_run(tmp_path)
    app = _make_feishu_daemon_app(
        workspace,
        runs_dir,
        feishu_clock=lambda: 1700000000.0,
    )
    adapter = _feishu_adapter_for(app)
    checkpoint_store = CheckpointStore(runs_dir, "run-feishu")
    events_before = checkpoint_store.read_events()
    card = _build_approval_card(
        run_id="run-feishu",
        incident_id="INC-FEISHU",
        packet=packet,
        issued_at=1700000000,
        expires_at=1700003600,
    )
    event = _card_action_event(
        _extract_button_value(card, "approve"),
        event_id="evt-signature-order",
    )
    raw_body, _ = build_signed_feishu_request(
        event,
        ENCRYPT_KEY,
        encrypt=True,
        timestamp="1700000000",
        nonce="nonce-signature-order",
        iv=FIXED_IV,
    )
    bad_encrypted = b'{"encrypt":"***not-base64***"}'
    bad_timestamp = "1700000000"
    bad_nonce = "nonce-bad-encrypted"
    response = adapter.handle(
        "/feishu/card",
        {
            "Content-Type": "application/json; charset=utf-8",
            "X-Lark-Request-Timestamp": bad_timestamp,
            "X-Lark-Request-Nonce": bad_nonce,
            "X-Lark-Signature": "0" * 64,
        },
        bad_encrypted,
    )
    assert response.status == 401
    assert response.payload["code"] == "invalid_signature"
    audit = _audit_records(runs_dir)[-1]
    assert audit["outcome"] == "rejected"
    assert audit["reason"] == "invalid_signature"
    assert audit["phase"] == "signature"

    signed_bad_headers = {
        "Content-Type": "application/json; charset=utf-8",
        "X-Lark-Request-Timestamp": bad_timestamp,
        "X-Lark-Request-Nonce": bad_nonce,
        "X-Lark-Signature": feishu_request_signature(
            bad_timestamp,
            bad_nonce,
            ENCRYPT_KEY,
            bad_encrypted,
        ),
    }
    response = adapter.handle("/feishu/card", signed_bad_headers, bad_encrypted)
    assert response.status == 400
    assert response.payload["code"] == "invalid_encrypted_payload"
    audit = _audit_records(runs_dir)[-1]
    assert audit["outcome"] == "rejected"
    assert audit["reason"] == "invalid_encrypted_payload"

    response = adapter.handle("/feishu/card", {}, raw_body)
    assert response.status == 401
    assert response.payload["code"] == "missing_signature_headers"
    audit = _audit_records(runs_dir)[-1]
    assert audit["outcome"] == "rejected"
    assert audit["reason"] == "missing_signature_headers"
    assert audit["phase"] == "signature"

    ciphertext = json.loads(raw_body.decode("utf-8"))["encrypt"]
    tampered = bytearray(base64.b64decode(ciphertext.encode("ascii")))
    tampered[-1] ^= 0xFF
    tampered_body = json.dumps(
        {"encrypt": base64.b64encode(bytes(tampered)).decode("ascii")},
        separators=(",", ":"),
    ).encode("utf-8")
    response = adapter.handle("/feishu/card", {}, tampered_body)
    assert response.status == 401
    assert response.payload["code"] == "missing_signature_headers"
    audit = _audit_records(runs_dir)[-1]
    assert audit["outcome"] == "rejected"
    assert audit["reason"] == "missing_signature_headers"
    assert audit["phase"] == "signature"

    assert checkpoint_store.read_events() == events_before
    assert checkpoint_store.load_latest().status == "AWAITING_APPROVAL"
    assert _decision_records(runs_dir, "run-feishu") == []


@pytest.mark.parametrize(
    "failure",
    [
        RuntimeError(f"Production git apply --check failed with {APP_SECRET}"),
        PermissionError(f"workspace is not writable with {APP_SECRET}"),
        subprocess.SubprocessError(f"git failed with {APP_SECRET}"),
    ],
    ids=["runtime", "permission", "subprocess"],
)
def test_feishu_card_action_backend_failure_is_rejected_and_audited(
    tmp_path: Path,
    failure: Exception,
) -> None:
    workspace, runs_dir, packet = _create_paused_run(tmp_path)

    class _FailingService:
        def __init__(self) -> None:
            self.runs_dir = runs_dir

        def approve(self, run_id: str) -> Any:
            raise failure

        def reject(self, run_id: str, reason: str, *, loop: Any = None) -> Any:
            raise failure

    app = ApprovalDaemonApp(
        runs_dir=runs_dir,
        secret=APPROVAL_SECRET,
        workspace=workspace,
        feishu_config=_make_feishu_config(),
        feishu_clock=lambda: 1700000000.0,
        service_resolver=lambda _run_id: _FailingService(),
    )
    checkpoint_store = CheckpointStore(runs_dir, "run-feishu")
    events_before = checkpoint_store.read_events()
    card = _build_approval_card(
        run_id="run-feishu",
        incident_id="INC-FEISHU",
        packet=packet,
        issued_at=1700000000,
        expires_at=1700003600,
        approve_nonce=f"nonce-backend-{type(failure).__name__}",
    )
    event = _card_action_event(
        _extract_button_value(card, "approve"),
        event_id="evt-backend-failure",
    )
    raw_body, headers = build_signed_feishu_request(
        event,
        ENCRYPT_KEY,
        encrypt=True,
        timestamp="1700000000",
        nonce=f"nonce-request-{type(failure).__name__}",
        iv=FIXED_IV,
    )
    result = app.handle("POST", "/feishu/card", headers, raw_body)
    assert result.status == 200
    assert result.payload["toast"]["type"] == "error"
    assert result.payload["card"]["data"]["schema"] == "2.0"
    assert checkpoint_store.read_events() == events_before
    assert checkpoint_store.load_latest().status == "AWAITING_APPROVAL"
    assert _decision_records(runs_dir, "run-feishu") == []
    audit = _audit_records(runs_dir)[-1]
    assert audit["outcome"] == "rejected"
    assert audit["reason"] == "decision_failed"
    assert APP_SECRET not in json.dumps(result.payload)
    assert APP_SECRET not in json.dumps(audit)


def test_feishu_http_routes_methods_limits_and_unconfigured_behavior(
    tmp_path: Path,
) -> None:
    workspace, runs_dir, _ = _create_paused_run(tmp_path)
    unconfigured = ApprovalDaemonApp(
        runs_dir=runs_dir,
        secret=APPROVAL_SECRET,
        workspace=workspace,
    )
    with _running_server(unconfigured) as base_url:
        status, payload, _ = _http_json("GET", f"{base_url}/healthz")
        assert status == 200
        assert payload == {"status": "ok"}

        status, _, headers = _http_json("GET", f"{base_url}/feishu/events")
        assert status == 405
        assert headers.get("Allow") == "POST"

        status, payload, _ = _http_json("POST", f"{base_url}/feishu/events", {})
        assert status == 503
        assert "not configured" in payload["error"].lower()

        status, _, _ = _http_json(
            "POST",
            f"{base_url}/approvals/run-feishu/decision",
            {"token": "not-a-token"},
        )
        assert status == 401

    configured = _make_feishu_daemon_app(
        workspace,
        runs_dir,
        feishu_clock=lambda: 1700000000.0,
    )
    with _running_server(configured) as base_url:
        status, _, headers = _http_json("GET", f"{base_url}/feishu/card")
        assert status == 405
        assert headers.get("Allow") == "POST"

        status, payload, _ = _http_json(
            "POST",
            f"{base_url}/feishu/events",
            raw_body=b"x" * (MAX_REQUEST_BODY_BYTES + 1),
        )
        assert status == 413
        assert payload == {"error": "request body too large"}

        challenge_payload = {
            "schema": "2.0",
            "header": {
                "event_type": "url_verification",
                "token": VERIFICATION_TOKEN,
            },
            "challenge": "http-challenge",
        }
        status, payload, _ = _post_feishu_http(
            base_url,
            challenge_payload,
            route="/feishu/events",
            timestamp="1700000000",
            nonce="nonce-http-challenge",
        )
        assert status == 200
        assert payload == {"challenge": "http-challenge"}


def test_feishu_cli_serve_emulator_pause_approve_e2e(tmp_path: Path) -> None:
    run_id = "run-feishu-cli-approve"
    incident_id = "INC-FEISHU-CLI-APPROVE"
    prod_ws, runs_dir, packet, wt = _create_real_paused_run(
        tmp_path,
        run_id=run_id,
        incident_id=incident_id,
    )
    checkpoint_store = CheckpointStore(runs_dir, run_id)
    events_before = checkpoint_store.read_events()
    head_before, count_before = _git_head_and_count(prod_ws)

    with _running_emulator() as emulator, _serve_cli(
        prod_ws,
        runs_dir,
        APPROVAL_SECRET,
        feishu_env=_feishu_cli_env(emulator),
    ) as base_url:
        messages = emulator.wait_for_messages(1, timeout=30.0)
        time.sleep(0.6)
        assert emulator.message_count() == 1
        assert messages[0]["receive_id"] == CHAT_ID
        card = emulator.latest_card()
        assert card["schema"] == "2.0"
        approve_value = _extract_button_value(card, "approve")
        reject_value = _extract_button_value(card, "reject")
        assert approve_value["run_id"] == run_id
        assert approve_value["approval_packet_hash"] == approval_packet_hash(packet)
        assert reject_value["run_id"] == run_id
        verify_feishu_action_value(approve_value, secret=APPROVAL_SECRET)
        verify_feishu_action_value(reject_value, secret=APPROVAL_SECRET)

        status, payload, _ = _post_feishu_http(
            base_url,
            _card_action_event(approve_value, event_id="evt-cli-approve"),
            nonce="nonce-cli-approve-1",
        )
        assert status == 200
        assert payload["toast"]["type"] == "success"
        assert payload["card"]["type"] == "raw"
        assert payload["card"]["data"]["schema"] == "2.0"

        assert checkpoint_store.load_latest().status == "RESOLVED"
        events_after = checkpoint_store.read_events()
        assert len(events_after) == len(events_before) + 1
        assert events_after[-1]["event_type"] == "run_promoted"
        decisions = _decision_records(runs_dir, run_id)
        assert len(decisions) == 1
        assert decisions[0]["channel"] == "feishu"
        assert decisions[0]["actor"] == "ou_test_reviewer"
        assert decisions[0]["decision"] == "approve"
        assert decisions[0]["reason"] == "Approved via Feishu approval card."
        promoted_head, promoted_count = _git_head_and_count(prod_ws)
        assert promoted_head != head_before
        assert promoted_count == count_before + 1
        assert not wt.exists()

        marker_path = runs_dir / run_id / NOTIFICATION_FILENAME
        assert marker_path.is_file()
        marker_text = marker_path.read_text(encoding="utf-8")
        marker = json.loads(marker_text)
        assert marker["run_id"] == run_id
        for secret in (
            APP_SECRET,
            VERIFICATION_TOKEN,
            ENCRYPT_KEY,
            APPROVAL_SECRET,
        ):
            assert secret not in marker_text
        audit = _audit_records(runs_dir)[-1]
        assert audit["outcome"] == "applied"
        assert audit["reason"] == "approve_applied"
        assert audit["channel"] == "feishu"

        status, replay_payload, _ = _post_feishu_http(
            base_url,
            _card_action_event(
                approve_value,
                event_id="evt-cli-approve-2",
            ),
            nonce="nonce-cli-approve-2",
        )
        assert status == 200
        assert replay_payload["toast"]["type"] == "info"
        assert checkpoint_store.read_events() == events_after
        assert len(_decision_records(runs_dir, run_id)) == 1
        assert _git_head_and_count(prod_ws) == (promoted_head, promoted_count)
        assert emulator.message_count() == 1
        assert _audit_records(runs_dir)[-1]["outcome"] == "replayed"


def test_feishu_cli_serve_emulator_pause_reject_e2e(tmp_path: Path) -> None:
    run_id = "run-feishu-cli-reject"
    incident_id = "INC-FEISHU-CLI-REJECT"
    workspace, runs_dir, _ = _create_paused_run(
        tmp_path,
        run_id=run_id,
        incident_id=incident_id,
    )
    checkpoint_store = CheckpointStore(runs_dir, run_id)
    events_before = checkpoint_store.read_events()

    with _running_emulator() as emulator, _serve_cli(
        workspace,
        runs_dir,
        APPROVAL_SECRET,
        feishu_env=_feishu_cli_env(emulator),
    ) as base_url:
        emulator.wait_for_messages(1, timeout=30.0)
        card = emulator.latest_card()
        reject_value = _extract_button_value(card, "reject")
        assert reject_value["run_id"] == run_id
        verify_feishu_action_value(reject_value, secret=APPROVAL_SECRET)

        status, payload, _ = _post_feishu_http(
            base_url,
            _card_action_event(
                reject_value,
                actor="ou_cli_reviewer",
                event_id="evt-cli-reject",
            ),
            nonce="nonce-cli-reject-1",
        )
        assert status == 200
        assert payload["toast"]["type"] == "success"
        state = checkpoint_store.load_latest()
        assert state.status == "RUNNING"
        assert state.rejection_count == 1
        assert state.max_turns == 28
        events_after = checkpoint_store.read_events()
        assert len(events_after) == len(events_before) + 1
        assert events_after[-1]["event_type"] == "hitl_rejected"
        decisions = _decision_records(runs_dir, run_id)
        assert len(decisions) == 1
        assert decisions[0]["channel"] == "feishu"
        assert decisions[0]["actor"] == "ou_cli_reviewer"
        assert decisions[0]["decision"] == "reject"
        assert decisions[0]["reason"] == "Rejected via Feishu approval card."
        audit = _audit_records(runs_dir)[-1]
        assert audit["outcome"] == "applied"
        assert audit["reason"] == "reject_applied"
        assert audit.get("detail") == (
            "status=RUNNING;rejection_count=1;max_turns=28"
        )

        status, replay_payload, _ = _post_feishu_http(
            base_url,
            _card_action_event(
                reject_value,
                actor="ou_cli_reviewer",
                event_id="evt-cli-reject-2",
            ),
            nonce="nonce-cli-reject-2",
        )
        assert status == 200
        assert replay_payload["toast"]["type"] == "info"
        assert checkpoint_store.read_events() == events_after
        assert len(_decision_records(runs_dir, run_id)) == 1
        assert emulator.message_count() == 1
        replay_audit = _audit_records(runs_dir)[-1]
        assert replay_audit["outcome"] == "replayed"
        assert replay_audit["reason"] == "already_applied"


def test_feishu_card_callback_perf_probe_200_sequential_requests(
    tmp_path: Path,
) -> None:
    workspace, runs_dir, packet = _create_paused_run(tmp_path)
    app = _make_feishu_daemon_app(
        workspace,
        runs_dir,
        feishu_clock=lambda: 1700000000.0,
    )
    checkpoint_store = CheckpointStore(runs_dir, "run-feishu")
    events_before = checkpoint_store.read_events()
    card = _build_approval_card(
        run_id="run-feishu",
        incident_id="INC-FEISHU",
        packet=packet,
        issued_at=1700000000,
        expires_at=1700003600,
        reject_nonce="nonce-perf-reject",
    )
    reject_value = _extract_button_value(card, "reject")
    event = _card_action_event(reject_value, event_id="evt-feishu-perf")
    latencies_ms: list[float] = []

    with _running_server(app) as base_url:
        for index in range(200):
            started = time.perf_counter()
            status, payload, _ = _post_feishu_http(
                base_url,
                event,
                timestamp="1700000000",
                nonce=f"nonce-perf-{index}",
            )
            latencies_ms.append((time.perf_counter() - started) * 1000.0)
            assert status == 200
            expected_toast = "success" if index == 0 else "info"
            assert payload["toast"]["type"] == expected_toast

    ordered = sorted(latencies_ms)
    p95 = ordered[int(0.95 * len(ordered)) - 1]
    max_ms = max(latencies_ms)
    print(
        f"FEISHU_CARD_PERF n={len(latencies_ms)} "
        f"p95_ms={p95:.2f} max_ms={max_ms:.2f}"
    )
    assert p95 < 500.0, (
        f"p95 Feishu card callback latency {p95:.3f} ms exceeded 500 ms"
    )
    assert max_ms < 1000.0, (
        f"max Feishu card callback latency {max_ms:.3f} ms exceeded 1 s"
    )
    assert len(checkpoint_store.read_events()) == len(events_before) + 1
    assert checkpoint_store.load_latest().rejection_count == 1
    assert len(_decision_records(runs_dir, "run-feishu")) == 1
    audits = _audit_records(runs_dir)
    assert len(audits) == 200
    assert audits[0]["outcome"] == "applied"
    assert all(audit["outcome"] == "replayed" for audit in audits[1:])


def test_p1_1_stale_timestamp_and_replayed_nonce_are_rejected(
    tmp_path: Path,
) -> None:
    import src.adapters.feishu_approval as feishu_module

    verify_payload = {
        "schema": "2.0",
        "header": {
            "event_type": "url_verification",
            "token": VERIFICATION_TOKEN,
        },
        "challenge": "direct-challenge",
    }
    body, headers = build_signed_feishu_request(
        verify_payload,
        ENCRYPT_KEY,
        timestamp="1700000000",
        nonce="nonce-direct-replay",
    )
    cache = feishu_module._FeishuSignatureReplayCache()
    verify_feishu_request_signature(
        headers,
        body,
        ENCRYPT_KEY,
        now=1700000000.0,
        replay_cache=cache,
    )
    with pytest.raises(FeishuProtocolError) as replay_exc:
        verify_feishu_request_signature(
            headers,
            body,
            ENCRYPT_KEY,
            now=1700000000.0,
            replay_cache=cache,
        )
    assert replay_exc.value.code == "replayed_signature"
    with pytest.raises(FeishuProtocolError) as stale_exc:
        verify_feishu_request_signature(
            headers,
            body,
            ENCRYPT_KEY,
            now=1700000301.0,
            replay_cache=feishu_module._FeishuSignatureReplayCache(),
        )
    assert stale_exc.value.code == "invalid_signature_timestamp"

    unicode_body, unicode_headers = build_signed_feishu_request(
        verify_payload,
        ENCRYPT_KEY,
        timestamp="١٢٣",
        nonce="nonce-direct-unicode",
    )
    with pytest.raises(FeishuProtocolError) as unicode_exc:
        verify_feishu_request_signature(
            unicode_headers,
            unicode_body,
            ENCRYPT_KEY,
            now=123.0,
            replay_cache=feishu_module._FeishuSignatureReplayCache(),
        )
    assert unicode_exc.value.code == "invalid_signature_timestamp"

    workspace, runs_dir, _ = _create_paused_run(tmp_path)
    app = _make_feishu_daemon_app(
        workspace,
        runs_dir,
        feishu_clock=lambda: 1700000000.0,
    )
    adapter = _feishu_adapter_for(app)
    stale_body, stale_headers = build_signed_feishu_request(
        verify_payload,
        ENCRYPT_KEY,
        timestamp="1699999000",
        nonce="nonce-adapter-stale",
    )
    stale = adapter.handle("/feishu/events", stale_headers, stale_body)
    assert stale.status == 401
    assert stale.payload["code"] == "invalid_signature_timestamp"

    adapter_body, adapter_headers = build_signed_feishu_request(
        verify_payload,
        ENCRYPT_KEY,
        timestamp="1700000000",
        nonce="nonce-adapter-replay",
    )
    first = adapter.handle("/feishu/events", adapter_headers, adapter_body)
    assert first.status == 200
    replayed = adapter.handle("/feishu/events", adapter_headers, adapter_body)
    assert replayed.status == 401
    assert replayed.payload["code"] == "replayed_signature"


def test_p1_1_unsigned_ciphertext_rejected_without_decrypt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.adapters.feishu_approval as feishu_module

    workspace, runs_dir, _ = _create_paused_run(tmp_path)
    app = _make_feishu_daemon_app(
        workspace,
        runs_dir,
        feishu_clock=lambda: 1700000000.0,
    )
    adapter = _feishu_adapter_for(app)
    payload = _card_action_event(
        {
            "version": "v1",
            "run_id": "run-feishu",
            "incident_id": "INC-FEISHU",
            "approval_packet_hash": "a" * 64,
            "decision": "approve",
            "nonce": "nonce-unsigned",
            "issued_at": 1700000000,
            "expires_at": 1700000600,
            "signature": "0" * 64,
        },
        event_id="evt-unsigned-ciphertext",
    )
    raw_body, headers = build_signed_feishu_request(
        payload,
        ENCRYPT_KEY,
        timestamp="1700000000",
        nonce="nonce-unsigned-valid",
        iv=FIXED_IV,
    )
    calls: list[str] = []

    def spy_decrypt(encrypted: str, encrypt_key: str) -> dict[str, Any]:
        del encrypt_key
        calls.append(encrypted)
        raise AssertionError("decrypt must not run")

    monkeypatch.setattr(feishu_module, "decrypt_feishu_payload", spy_decrypt)
    unsigned = adapter.handle("/feishu/card", {}, raw_body)
    assert unsigned.status == 401
    assert unsigned.payload["code"] == "missing_signature_headers"

    partial = adapter.handle(
        "/feishu/card",
        {"X-Lark-Signature": headers["X-Lark-Signature"]},
        raw_body,
    )
    assert partial.status == 401
    assert partial.payload["code"] == "missing_signature_headers"

    bad_headers = {**headers, "X-Lark-Signature": "0" * 64}
    tampered = adapter.handle("/feishu/card", bad_headers, raw_body)
    assert tampered.status == 401
    assert tampered.payload["code"] == "invalid_signature"
    assert calls == []


def test_p1_1_missing_or_blank_verification_token_is_rejected(
    tmp_path: Path,
) -> None:
    workspace, runs_dir, _ = _create_paused_run(tmp_path)
    app = _make_feishu_daemon_app(
        workspace,
        runs_dir,
        feishu_clock=lambda: 1700000000.0,
    )
    adapter = _feishu_adapter_for(app)
    for label, token in (("missing", None), ("blank", "   ")):
        header: dict[str, Any] = {"event_type": "card.action.trigger"}
        if token is not None:
            header["token"] = token
        payload = {"schema": "2.0", "header": header, "event": {}}
        response = _post_signed_payload(
            adapter,
            payload,
            nonce=f"nonce-token-{label}",
        )
        assert response.status == 401, label
        assert response.payload["code"] == "invalid_verification_token", label
