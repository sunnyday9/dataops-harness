"""HTTP adapter exposing health checks and signed approval decision callbacks.

The approval daemon is intentionally built on the Python standard library so it
can run as a single container without extra web-framework dependencies. Decision
callbacks reuse the same HMAC-signed tokens and idempotent application path as
the `dataops-harness decision` CLI command, so HTTP retries and duplicate
callbacks never apply a decision twice.

Routes:
- `GET /healthz`: liveness probe returning `{"status": "ok"}`.
- `POST /approvals/{run_id}/decision`: apply a signed decision token supplied
  as a JSON body `{"token": "<signed-token>"}`.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from src.core.approval_decisions import apply_approval_decision
from src.core.approval_tokens import ApprovalTokenError, verify_approval_token
from src.core.promotion import PromotionService
from src.core.runner import resolve_resume_promotion_context

logger = logging.getLogger(__name__)

MAX_REQUEST_BODY_BYTES = 64 * 1024


@dataclass(frozen=True)
class HttpResult:
    """Serializable HTTP response returned by the approval daemon app."""

    status: int
    payload: dict[str, Any]
    headers: Mapping[str, str] = field(default_factory=dict)


def _error_result(
    status: int,
    message: str,
    *,
    headers: Mapping[str, str] | None = None,
) -> HttpResult:
    return HttpResult(
        status=status,
        payload={"error": message},
        headers=dict(headers or {}),
    )


def _validate_run_id(raw_run_id: str) -> str:
    run_id = unquote(raw_run_id)
    if (
        not run_id
        or not run_id.strip()
        or run_id in {".", ".."}
        or any(ch in run_id for ch in ("/", "\\", "\x00"))
        or any(ord(ch) < 32 for ch in run_id)
    ):
        raise ValueError("invalid run_id")
    return run_id


class ApprovalDaemonApp:
    """Route and apply signed approval decision callbacks for paused Runs."""

    def __init__(
        self,
        *,
        runs_dir: Path,
        secret: str | bytes,
        workspace: Path | None = None,
        policies_config: Path | None = None,
        service_resolver: Callable[[str], PromotionService] | None = None,
    ) -> None:
        secret_bytes = secret.encode("utf-8") if isinstance(secret, str) else bytes(secret)
        if not secret_bytes:
            raise ValueError("Approval daemon secret must not be empty.")
        self.runs_dir = Path(runs_dir).resolve()
        self.secret = secret_bytes
        self.workspace = workspace
        self.policies_config = policies_config
        self._service_resolver = service_resolver
        self._services: dict[str, PromotionService] = {}
        self._services_lock = threading.Lock()

    def _resolve_service(self, run_id: str) -> PromotionService:
        if self._service_resolver is not None:
            return self._service_resolver(run_id)
        resolved_workspace, policies, project, lineage = resolve_resume_promotion_context(
            self.workspace,
            self.policies_config,
            self.runs_dir,
            run_id,
        )
        return PromotionService(
            resolved_workspace,
            self.runs_dir,
            policies=policies,
            project=project,
            lineage_adapter=lineage,
        )

    def _service_for(self, run_id: str) -> PromotionService:
        with self._services_lock:
            cached = self._services.get(run_id)
        if cached is not None:
            return cached
        return self._resolve_service(run_id)

    def _remember_service(self, run_id: str, service: PromotionService) -> None:
        if self._service_resolver is not None:
            return
        with self._services_lock:
            self._services.setdefault(run_id, service)

    def handle(
        self,
        method: str,
        raw_target: str,
        headers: Mapping[str, str],
        body: bytes,
    ) -> HttpResult:
        """Dispatch one HTTP request and return a JSON-ready response."""
        del headers  # Reserved for Feishu signature headers in the adapter layer.
        path = urlsplit(raw_target).path
        upper_method = method.upper()

        if path == "/healthz":
            if upper_method != "GET":
                return _error_result(
                    HTTPStatus.METHOD_NOT_ALLOWED,
                    "method not allowed",
                    headers={"Allow": "GET"},
                )
            return HttpResult(HTTPStatus.OK, {"status": "ok"})

        if path.startswith("/approvals/"):
            remainder = path[len("/approvals/") :]
            if remainder.endswith("/decision"):
                raw_run_id = remainder[: -len("/decision")]
                if raw_run_id and "/" not in raw_run_id:
                    if upper_method != "POST":
                        return _error_result(
                            HTTPStatus.METHOD_NOT_ALLOWED,
                            "method not allowed",
                            headers={"Allow": "POST"},
                        )
                    return self._handle_decision(raw_run_id, body)

        return _error_result(HTTPStatus.NOT_FOUND, "not found")

    def _handle_decision(self, raw_run_id: str, body: bytes) -> HttpResult:
        try:
            run_id = _validate_run_id(raw_run_id)
        except ValueError as exc:
            return _error_result(HTTPStatus.BAD_REQUEST, str(exc))

        if len(body) > MAX_REQUEST_BODY_BYTES:
            return _error_result(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "request body too large")

        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return _error_result(HTTPStatus.BAD_REQUEST, "request body must be valid JSON")
        if not isinstance(payload, dict):
            return _error_result(HTTPStatus.BAD_REQUEST, "request body must be a JSON object")
        token = payload.get("token")
        if not isinstance(token, str) or not token.strip():
            return _error_result(
                HTTPStatus.BAD_REQUEST,
                "request body must include a non-empty string 'token'",
            )

        try:
            verify_approval_token(token, secret=self.secret)
        except ApprovalTokenError as exc:
            return _error_result(HTTPStatus.UNAUTHORIZED, str(exc))

        try:
            service = self._service_for(run_id)
            result = apply_approval_decision(service, run_id, token, secret=self.secret)
        except ApprovalTokenError as exc:
            return _error_result(HTTPStatus.UNAUTHORIZED, str(exc))
        except FileNotFoundError:
            return _error_result(HTTPStatus.NOT_FOUND, f"Run {run_id!r} not found")
        except ValueError as exc:
            return _error_result(HTTPStatus.CONFLICT, str(exc))
        except TimeoutError as exc:
            return _error_result(HTTPStatus.SERVICE_UNAVAILABLE, str(exc))

        self._remember_service(run_id, service)
        return HttpResult(HTTPStatus.OK, result.model_dump(mode="json"))


class _RequestBodyError(Exception):
    def __init__(self, status: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


class ApprovalRequestHandler(BaseHTTPRequestHandler):
    """Translate HTTP requests into `ApprovalDaemonApp.handle` responses."""

    protocol_version = "HTTP/1.1"
    server: ApprovalHTTPServer

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def do_PUT(self) -> None:
        self._dispatch("PUT")

    def do_PATCH(self) -> None:
        self._dispatch("PATCH")

    def do_DELETE(self) -> None:
        self._dispatch("DELETE")

    def do_HEAD(self) -> None:
        self._dispatch("HEAD")

    def _read_body(self) -> bytes:
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            return b""
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise _RequestBodyError(HTTPStatus.BAD_REQUEST, "invalid Content-Length") from exc
        if length < 0:
            raise _RequestBodyError(HTTPStatus.BAD_REQUEST, "invalid Content-Length")
        if length > MAX_REQUEST_BODY_BYTES:
            raise _RequestBodyError(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                "request body too large",
            )
        return self.rfile.read(length) if length else b""

    def _dispatch(self, method: str) -> None:
        try:
            body = self._read_body()
        except _RequestBodyError as exc:
            if exc.status == HTTPStatus.REQUEST_ENTITY_TOO_LARGE:
                self.close_connection = True
            self._send(
                _error_result(
                    exc.status,
                    exc.message,
                    headers={"Connection": "close"} if self.close_connection else None,
                ),
                include_body=method != "HEAD",
            )
            return

        headers = {name.lower(): value for name, value in self.headers.items()}
        try:
            result = self.server.app.handle(method, self.path, headers, body)
        except Exception:
            logger.exception("Unhandled error while handling %s %s", method, self.path)
            result = _error_result(HTTPStatus.INTERNAL_SERVER_ERROR, "internal server error")
        self._send(result, include_body=method != "HEAD")

    def _send(self, result: HttpResult, *, include_body: bool) -> None:
        payload = json.dumps(result.payload, ensure_ascii=False).encode("utf-8")
        self.send_response(int(result.status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        for name, value in result.headers.items():
            self.send_header(name, value)
        self.end_headers()
        if include_body:
            self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:
        logger.info("%s - %s", self.address_string(), format % args)


class ApprovalHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP server bound to one `ApprovalDaemonApp`."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], app: ApprovalDaemonApp) -> None:
        self.app = app
        super().__init__(server_address, ApprovalRequestHandler)


def create_approval_http_server(
    app: ApprovalDaemonApp,
    *,
    host: str = "127.0.0.1",
    port: int = 8787,
) -> ApprovalHTTPServer:
    """Create a bound approval HTTP server without starting its serve loop."""
    if not 0 <= port <= 65535:
        raise ValueError(f"port must be between 0 and 65535, got {port}")
    return ApprovalHTTPServer((host, port), app)


def serve_approval_daemon(
    app: ApprovalDaemonApp,
    *,
    host: str = "127.0.0.1",
    port: int = 8787,
) -> None:
    """Bind and serve until interrupted, printing the bound address to stdout."""
    server = create_approval_http_server(app, host=host, port=port)
    bound_host, bound_port = server.server_address[:2]
    print(
        f"dataops-harness approval daemon listening on http://{bound_host}:{bound_port}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


__all__ = [
    "MAX_REQUEST_BODY_BYTES",
    "ApprovalDaemonApp",
    "ApprovalHTTPServer",
    "ApprovalRequestHandler",
    "HttpResult",
    "create_approval_http_server",
    "serve_approval_daemon",
]
