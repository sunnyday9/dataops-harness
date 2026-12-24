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
- `POST /feishu/events` and `POST /feishu/card`: verify Feishu request
  signatures, answer URL challenges, and process card action callbacks.
"""

from __future__ import annotations

import json
import logging
import math
import signal
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from src.adapters.feishu_approval import (
    FeishuApprovalAdapter,
    FeishuApprovalDispatcher,
    FeishuCallbackAuditLog,
    FeishuCardSender,
    FeishuConfig,
)
from src.core.approval_decisions import apply_approval_decision
from src.core.approval_tokens import ApprovalTokenError, verify_approval_token
from src.core.promotion import PromotionService
from src.core.runner import resolve_resume_promotion_context

logger = logging.getLogger(__name__)

MAX_REQUEST_BODY_BYTES = 64 * 1024
DEFAULT_REQUEST_TIMEOUT_SECONDS = 15.0
DEFAULT_MAX_CONCURRENT_REQUESTS = 32
DEFAULT_MAX_CACHED_SERVICES = 128
_MAX_CHUNK_LINE_BYTES = 4096
_OVERLOADED_BODY = b'{"error": "server overloaded"}\n'
_OVERLOADED_RESPONSE = (
    b"HTTP/1.1 503 Service Unavailable\r\n"
    b"Content-Type: application/json\r\n"
    + f"Content-Length: {len(_OVERLOADED_BODY)}\r\n".encode("ascii")
    + b"Connection: close\r\n\r\n"
    + _OVERLOADED_BODY
)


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
        feishu_config: FeishuConfig | None = None,
        feishu_sender: FeishuCardSender | None = None,
        feishu_audit_log: FeishuCallbackAuditLog | None = None,
        feishu_clock: Callable[[], float] | None = None,
        max_cached_services: int = DEFAULT_MAX_CACHED_SERVICES,
    ) -> None:
        secret_bytes = secret.encode("utf-8") if isinstance(secret, str) else bytes(secret)
        if not secret_bytes:
            raise ValueError("Approval daemon secret must not be empty.")
        if max_cached_services < 1:
            raise ValueError("max_cached_services must be at least 1.")
        self.runs_dir = Path(runs_dir).resolve()
        self.secret = secret_bytes
        self.workspace = workspace
        self.policies_config = policies_config
        self._service_resolver = service_resolver
        self.max_cached_services = max_cached_services
        self._services: OrderedDict[str, PromotionService] = OrderedDict()
        self._services_lock = threading.Lock()
        self.feishu_config = feishu_config
        self.feishu_audit_log: FeishuCallbackAuditLog | None = None
        self.feishu_adapter: FeishuApprovalAdapter | None = None
        self.feishu_dispatcher: FeishuApprovalDispatcher | None = None
        if feishu_config is not None:
            audit_log = (
                feishu_audit_log
                if feishu_audit_log is not None
                else FeishuCallbackAuditLog(self.runs_dir)
            )
            clock = feishu_clock if feishu_clock is not None else time.time
            self.feishu_audit_log = audit_log
            self.feishu_adapter = FeishuApprovalAdapter(
                config=feishu_config,
                approval_secret=self.secret,
                runs_dir=self.runs_dir,
                resolve_service=self._service_for,
                clock=clock,
                audit_log=audit_log,
            )
            self.feishu_dispatcher = FeishuApprovalDispatcher(
                config=feishu_config,
                approval_secret=self.secret,
                runs_dir=self.runs_dir,
                sender=feishu_sender,
                clock=clock,
            )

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
                self._services.move_to_end(run_id)
                return cached
        return self._resolve_service(run_id)

    def _remember_service(self, run_id: str, service: PromotionService) -> None:
        if self._service_resolver is not None:
            return
        with self._services_lock:
            if run_id in self._services:
                self._services.move_to_end(run_id)
                return
            self._services[run_id] = service
            while len(self._services) > self.max_cached_services:
                self._services.popitem(last=False)

    def handle(
        self,
        method: str,
        raw_target: str,
        headers: Mapping[str, str],
        body: bytes,
    ) -> HttpResult:
        """Dispatch one HTTP request and return a JSON-ready response."""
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

        if path in {"/feishu/events", "/feishu/card"}:
            if upper_method != "POST":
                return _error_result(
                    HTTPStatus.METHOD_NOT_ALLOWED,
                    "method not allowed",
                    headers={"Allow": "POST"},
                )
            if self.feishu_adapter is None:
                return _error_result(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    "Feishu integration is not configured",
                )
            if len(body) > MAX_REQUEST_BODY_BYTES:
                return _error_result(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    "request body too large",
                )
            result = self.feishu_adapter.handle(raw_target, headers, body)
            return HttpResult(result.status, result.payload, result.headers)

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

    def start_feishu_dispatcher(self) -> None:
        """Start automatic Feishu approval-card dispatch when configured."""
        if self.feishu_dispatcher is not None:
            self.feishu_dispatcher.start()

    def stop_feishu_dispatcher(self) -> None:
        """Stop the background Feishu approval-card dispatcher when configured."""
        if self.feishu_dispatcher is not None:
            self.feishu_dispatcher.stop()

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
    timeout = DEFAULT_REQUEST_TIMEOUT_SECONDS

    def setup(self) -> None:
        configured = getattr(
            self.server,
            "request_timeout_seconds",
            DEFAULT_REQUEST_TIMEOUT_SECONDS,
        )
        self.timeout = float(configured)
        super().setup()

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
        max_bytes = int(
            getattr(self.server, "max_request_body_bytes", MAX_REQUEST_BODY_BYTES)
        )
        te_values = self.headers.get_all("Transfer-Encoding") or []
        cl_values = self.headers.get_all("Content-Length") or []
        if te_values:
            if cl_values:
                raise _RequestBodyError(
                    HTTPStatus.BAD_REQUEST,
                    "conflicting Content-Length and Transfer-Encoding",
                )
            if len(te_values) != 1:
                raise _RequestBodyError(
                    HTTPStatus.BAD_REQUEST,
                    "unsupported Transfer-Encoding",
                )
            encodings = [part.strip().lower() for part in te_values[0].split(",")]
            if encodings != ["chunked"]:
                raise _RequestBodyError(
                    HTTPStatus.BAD_REQUEST,
                    "unsupported Transfer-Encoding",
                )
            return self._read_chunked_body(max_bytes)

        if not cl_values:
            return b""
        if len(cl_values) != 1:
            raise _RequestBodyError(
                HTTPStatus.BAD_REQUEST,
                "conflicting Content-Length headers",
            )
        raw_length = cl_values[0]
        if not (raw_length.isascii() and raw_length.isdigit()):
            raise _RequestBodyError(HTTPStatus.BAD_REQUEST, "invalid Content-Length")
        length = int(raw_length)
        if length > max_bytes:
            raise _RequestBodyError(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                "request body too large",
            )
        return self.rfile.read(length) if length else b""

    def _read_chunked_body(self, max_bytes: int) -> bytes:
        chunks: list[bytes] = []
        total = 0
        while True:
            line = self.rfile.readline(_MAX_CHUNK_LINE_BYTES + 1)
            if (
                not line
                or len(line) > _MAX_CHUNK_LINE_BYTES
                or not line.endswith(b"\r\n")
            ):
                raise _RequestBodyError(HTTPStatus.BAD_REQUEST, "malformed chunked body")
            size_token = line[:-2].split(b";", 1)[0]
            if not size_token or any(
                byte not in b"0123456789abcdefABCDEF" for byte in size_token
            ):
                raise _RequestBodyError(HTTPStatus.BAD_REQUEST, "malformed chunked body")
            chunk_size = int(size_token, 16)
            if chunk_size == 0:
                trailer_bytes = 0
                while True:
                    trailer = self.rfile.readline(_MAX_CHUNK_LINE_BYTES + 1)
                    if (
                        not trailer
                        or len(trailer) > _MAX_CHUNK_LINE_BYTES
                        or not trailer.endswith(b"\r\n")
                    ):
                        raise _RequestBodyError(
                            HTTPStatus.BAD_REQUEST,
                            "malformed chunked body",
                        )
                    if trailer == b"\r\n":
                        break
                    trailer_bytes += len(trailer)
                    if trailer_bytes > _MAX_CHUNK_LINE_BYTES * 4:
                        raise _RequestBodyError(
                            HTTPStatus.BAD_REQUEST,
                            "chunked trailers too large",
                        )
                break
            total += chunk_size
            if total > max_bytes:
                raise _RequestBodyError(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    "request body too large",
                )
            payload = self.rfile.read(chunk_size + 2)
            if len(payload) != chunk_size + 2 or not payload.endswith(b"\r\n"):
                raise _RequestBodyError(HTTPStatus.BAD_REQUEST, "malformed chunked body")
            chunks.append(payload[:chunk_size])
        return b"".join(chunks)

    def _dispatch(self, method: str) -> None:
        try:
            body = self._read_body()
        except _RequestBodyError as exc:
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
        except TimeoutError:
            self.close_connection = True
            try:
                self._send(
                    _error_result(
                        HTTPStatus.REQUEST_TIMEOUT,
                        "request timeout",
                        headers={"Connection": "close"},
                    ),
                    include_body=method != "HEAD",
                )
            except OSError:
                pass
            return
        except OSError:
            self.close_connection = True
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

    def __init__(
        self,
        server_address: tuple[str, int],
        app: ApprovalDaemonApp,
        *,
        request_timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        max_concurrent_requests: int = DEFAULT_MAX_CONCURRENT_REQUESTS,
        max_request_body_bytes: int = MAX_REQUEST_BODY_BYTES,
    ) -> None:
        if not math.isfinite(request_timeout_seconds) or request_timeout_seconds <= 0:
            raise ValueError("request_timeout_seconds must be positive and finite.")
        if max_concurrent_requests < 1:
            raise ValueError("max_concurrent_requests must be at least 1.")
        if max_request_body_bytes < 0:
            raise ValueError("max_request_body_bytes must be non-negative.")
        self.app = app
        self.request_timeout_seconds = float(request_timeout_seconds)
        self.max_concurrent_requests = max_concurrent_requests
        self.max_request_body_bytes = max_request_body_bytes
        self._request_slots = threading.BoundedSemaphore(max_concurrent_requests)
        super().__init__(server_address, ApprovalRequestHandler)

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._request_slots.acquire(blocking=False):
            try:
                request.sendall(_OVERLOADED_RESPONSE)
            except OSError:
                pass
            finally:
                self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._request_slots.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._request_slots.release()


def create_approval_http_server(
    app: ApprovalDaemonApp,
    *,
    host: str = "127.0.0.1",
    port: int = 8787,
    request_timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
    max_concurrent_requests: int = DEFAULT_MAX_CONCURRENT_REQUESTS,
    max_request_body_bytes: int = MAX_REQUEST_BODY_BYTES,
) -> ApprovalHTTPServer:
    """Create a bound approval HTTP server without starting its serve loop."""
    if not 0 <= port <= 65535:
        raise ValueError(f"port must be between 0 and 65535, got {port}")
    return ApprovalHTTPServer(
        (host, port),
        app,
        request_timeout_seconds=request_timeout_seconds,
        max_concurrent_requests=max_concurrent_requests,
        max_request_body_bytes=max_request_body_bytes,
    )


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
    previous_handlers: dict[int, Any] = {}
    shutdown_requested = threading.Event()
    if threading.current_thread() is threading.main_thread():
        def _request_shutdown(signum: int, frame: Any) -> None:
            del signum, frame
            if shutdown_requested.is_set():
                return
            shutdown_requested.set()
            threading.Thread(
                target=server.shutdown,
                name="approval-daemon-shutdown",
                daemon=True,
            ).start()

        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                previous_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _request_shutdown)
            except (ValueError, OSError):
                previous_handlers.pop(sig, None)
    try:
        app.start_feishu_dispatcher()
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for sig, previous in previous_handlers.items():
            try:
                signal.signal(sig, previous)
            except (ValueError, OSError):
                pass
        app.stop_feishu_dispatcher()
        server.server_close()


__all__ = [
    "DEFAULT_MAX_CACHED_SERVICES",
    "DEFAULT_MAX_CONCURRENT_REQUESTS",
    "DEFAULT_REQUEST_TIMEOUT_SECONDS",
    "MAX_REQUEST_BODY_BYTES",
    "ApprovalDaemonApp",
    "ApprovalHTTPServer",
    "ApprovalRequestHandler",
    "HttpResult",
    "create_approval_http_server",
    "serve_approval_daemon",
]
