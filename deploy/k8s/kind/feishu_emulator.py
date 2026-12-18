"""Minimal Feishu OpenAPI card emulator for the kind approval live gate."""

from __future__ import annotations

import argparse
import copy
import json
import os
import threading
from collections.abc import Mapping
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 9000
TENANT_ACCESS_TOKEN = "t-kind-e2e-token"
TENANT_TOKEN_EXPIRE_SECONDS = 7200
MAX_BODY_BYTES = 1024 * 1024


class EmulatorState:
    """Thread-safe in-memory record of cards sent through the emulator API."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._messages: list[dict[str, Any]] = []
        self._next_message_id = 0

    def record_message(
        self,
        *,
        chat_id: str,
        card: dict[str, Any],
        uuid: str | None,
    ) -> str:
        with self._lock:
            self._next_message_id += 1
            message_id = f"om_kind_e2e_{self._next_message_id:04d}"
            self._messages.append(
                {
                    "chat_id": chat_id,
                    "card": card,
                    "uuid": uuid,
                    "message_id": message_id,
                }
            )
            return message_id

    def messages(self) -> list[dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._messages)


class FeishuEmulatorHandler(BaseHTTPRequestHandler):
    """Serve tenant-token, card-send, health, and inspection routes."""

    protocol_version = "HTTP/1.1"
    server: FeishuEmulatorHTTPServer

    def log_message(self, format: str, *args: object) -> None:
        return

    def _read_json(self) -> Any:
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            return {}
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise ValueError("invalid Content-Length") from exc
        if length < 0 or length > MAX_BODY_BYTES:
            raise ValueError("invalid Content-Length")
        raw = self.rfile.read(length) if length else b""
        if not raw:
            return {}
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("invalid JSON body") from exc

    def _send_json(self, status: int, payload: Mapping[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/healthz":
            self._send_json(HTTPStatus.OK, {"status": "ok"})
            return
        if path == "/messages":
            self._send_json(HTTPStatus.OK, {"messages": self.server.state.messages()})
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path == "/open-apis/auth/v3/tenant_access_token/internal":
            self._handle_tenant_token()
            return
        if path == "/open-apis/im/v1/messages":
            self._handle_send_card()
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def _handle_tenant_token(self) -> None:
        try:
            self._read_json()
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"code": 400, "msg": str(exc)})
            return
        self._send_json(
            HTTPStatus.OK,
            {
                "code": 0,
                "msg": "ok",
                "tenant_access_token": TENANT_ACCESS_TOKEN,
                "expire": TENANT_TOKEN_EXPIRE_SECONDS,
            },
        )

    def _handle_send_card(self) -> None:
        try:
            payload = self._read_json()
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"code": 400, "msg": str(exc)})
            return
        if not isinstance(payload, dict):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"code": 400, "msg": "request body must be a JSON object"},
            )
            return
        chat_id = payload.get("receive_id")
        if not isinstance(chat_id, str) or not chat_id.strip():
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"code": 400, "msg": "receive_id is required"},
            )
            return
        content_raw = payload.get("content")
        if not isinstance(content_raw, str):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"code": 400, "msg": "content must be a JSON string"},
            )
            return
        try:
            card = json.loads(content_raw)
        except json.JSONDecodeError:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"code": 400, "msg": "content must contain valid JSON"},
            )
            return
        if not isinstance(card, dict):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"code": 400, "msg": "card content must be a JSON object"},
            )
            return
        raw_uuid = payload.get("uuid")
        uuid = raw_uuid if isinstance(raw_uuid, str) and raw_uuid.strip() else None
        message_id = self.server.state.record_message(
            chat_id=chat_id,
            card=card,
            uuid=uuid,
        )
        self._send_json(
            HTTPStatus.OK,
            {"code": 0, "msg": "ok", "data": {"message_id": message_id}},
        )


class FeishuEmulatorHTTPServer(ThreadingHTTPServer):
    """Threaded emulator server carrying one in-memory `EmulatorState`."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        state: EmulatorState | None = None,
    ) -> None:
        self.state = state if state is not None else EmulatorState()
        super().__init__(server_address, FeishuEmulatorHandler)


def create_emulator_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
) -> FeishuEmulatorHTTPServer:
    """Create a bound emulator server without starting its serve loop."""
    resolved_port = int(port)
    if not 0 <= resolved_port <= 65535:
        raise ValueError(f"port must be between 0 and 65535, got {port}")
    return FeishuEmulatorHTTPServer((host, resolved_port), EmulatorState())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Feishu approval-card emulator.")
    parser.add_argument("--host", default=os.environ.get("EMULATOR_HOST", DEFAULT_HOST))
    raw_env_port = os.environ.get("EMULATOR_PORT", str(DEFAULT_PORT))
    try:
        env_port = int(raw_env_port)
    except ValueError:
        parser.error(f"EMULATOR_PORT must be an integer, got {raw_env_port!r}")
    parser.add_argument("--port", type=int, default=env_port)
    args = parser.parse_args(argv)

    server = create_emulator_server(args.host, args.port)
    bound_host, bound_port = server.server_address[:2]
    print(f"feishu emulator listening on http://{bound_host}:{bound_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
