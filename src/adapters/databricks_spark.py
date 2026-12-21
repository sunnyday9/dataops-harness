"""Databricks Jobs API 2.2 transport for staged serverless Spark scripts."""

from __future__ import annotations

import http.client
import io
import ipaddress
import json
import math
import re
import time
from copy import deepcopy
from dataclasses import dataclass
from io import StringIO
from threading import Lock
from typing import Any
from urllib.parse import quote, urlencode, urlsplit

from src.adapters.remote_spark import (
    RemoteSparkArtifacts,
    RemoteSparkJobHandle,
    RemoteSparkJobRequest,
    RemoteSparkJobState,
    RemoteSparkJobStatus,
    RemoteSparkTransportError,
    canonical_payload_hash,
)

_JOBS = "/api/2.2/jobs/runs"
_RUN_ENDPOINTS = frozenset({f"{_JOBS}/get", f"{_JOBS}/get-output", f"{_JOBS}/cancel", f"{_JOBS}/delete"})
_TASK = "spark"
_METRICS = "DATAOPS_SPARK_METRICS="
_RESPONSE_LIMIT = 32 * 1024 * 1024
_READ_CHUNK_BYTES = 65536
_ERROR_BODY_LIMIT = 16 * 1024
_RETRYABLE = {429, 500, 502, 503, 504}
_PENDING = {"BLOCKED", "PENDING", "QUEUED", "WAITING", "WAITING_FOR_RETRY"}
_TERMINAL = {
    "SUCCESS": (RemoteSparkJobState.SUCCEEDED, 0),
    "CANCELED": (RemoteSparkJobState.CANCELLED, 143),
    "USER_CANCELED": (RemoteSparkJobState.CANCELLED, 143),
    "TIMEDOUT": (RemoteSparkJobState.TIMED_OUT, 124),
    "TIMED_OUT": (RemoteSparkJobState.TIMED_OUT, 124),
}
_INT32_MAX = 2**31 - 1
_DATA_URI_SCHEMES = frozenset({"s3", "s3a", "gs", "abfs", "abfss", "adls"})
_API_PATH = re.compile(r"/api/[0-9]+\.[0-9]+(?:/[a-zA-Z0-9_-]+)+")
_MISSING_RUN_MESSAGE = re.compile(r"(?i)^run(?: id)?\s+(\d+)\s+does not exist(?:\.|$)")


class DatabricksJobsError(RemoteSparkTransportError):
    """A Databricks request or response failed the transport contract."""


def _loopback(hostname: str) -> bool:
    if hostname == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


def _origin(host: str) -> tuple[str, str, int | None]:
    if re.search(r"[\s\x00-\x1f\x7f\\@?#%]", host):
        raise ValueError("Databricks host must be an origin without credentials or URL parameters.")
    parsed = urlsplit(host if "://" in host else f"https://{host}")
    if (
        not parsed.hostname
        or parsed.path not in ("", "/")
        or not (
            parsed.scheme == "https" or (parsed.scheme == "http" and _loopback(parsed.hostname))
        )
    ):
        raise ValueError("Databricks requires an HTTPS origin or loopback HTTP for tests.")
    try:
        port = parsed.port
    except ValueError:
        raise ValueError("Databricks host includes an invalid port.") from None
    return parsed.scheme, parsed.hostname, port


def _positive_seconds(value: float, label: str) -> float:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be positive and finite.")
    return value


def _reject_nonfinite(_: str) -> None:
    raise ValueError("Non-finite JSON constant.")


def _parse_finite_float(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("Non-finite JSON number.")
    return value


def _object(raw: bytes | str) -> dict[str, Any]:
    try:
        value = json.loads(
            raw, parse_constant=_reject_nonfinite, parse_float=_parse_finite_float
        )
    except (ValueError, RecursionError):
        raise DatabricksJobsError("Databricks returned invalid JSON.") from None
    if not isinstance(value, dict):
        raise DatabricksJobsError("Databricks JSON must be an object.")
    return value


def _build_redaction_pattern(token: str) -> re.Pattern[str]:
    parts: list[str] = []
    for ch in token:
        options = [re.escape(ch)]
        json_char = json.dumps(ch)[1:-1]
        if json_char != ch:
            options.append(re.escape(json_char))
        if ch == "/":
            options.extend((r"\\/", r"(?i:\\u002f)"))
        encoded = quote(ch, safe="")
        if encoded != ch:
            options.append(
                re.sub(r"%([0-9A-Fa-f]{2})", lambda m: f"(?i:%{m.group(1)})", re.escape(encoded))
            )
        parts.append(options[0] if len(options) == 1 else "(?:" + "|".join(options) + ")")
    return re.compile("".join(parts))


class _DeadlineRawIO(io.RawIOBase):
    def __init__(self, owner: _DeadlineSocket) -> None:
        self._owner = owner

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        return self._owner.recv_into(buffer)

    def close(self) -> None:
        if not self.closed:
            super().close()
            self._owner.close()


class _DeadlineSocket:
    def __init__(self, sock: Any, deadline: float) -> None:
        self._sock = sock
        self._deadline = deadline
        self._refs = 1
        self._closed = False

    def _remaining(self) -> float:
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Databricks HTTP request exceeded deadline.")
        self._sock.settimeout(remaining)
        return remaining

    def _check_after(self) -> None:
        if time.monotonic() >= self._deadline:
            raise TimeoutError("Databricks HTTP request exceeded deadline.")

    def recv_into(self, buffer: Any) -> int:
        self._remaining()
        received = self._sock.recv_into(buffer)
        self._check_after()
        return received

    def sendall(self, data: Any) -> None:
        view = memoryview(data)
        while view:
            self._remaining()
            sent = self._sock.send(view)
            self._check_after()
            if sent == 0:
                raise OSError("Socket connection broken while sending request.")
            view = view[sent:]

    def send(self, data: Any) -> int:
        self._remaining()
        sent = self._sock.send(data)
        self._check_after()
        return sent

    def makefile(self, mode: str = "rb", buffering: int = -1) -> io.BufferedReader:
        if mode != "rb":
            raise ValueError(f"Unsupported makefile mode: {mode!r}")
        self._refs += 1
        return io.BufferedReader(
            _DeadlineRawIO(self), buffering if buffering > 0 else io.DEFAULT_BUFFER_SIZE
        )

    def close(self) -> None:
        if self._closed or self._refs <= 0:
            return
        self._refs -= 1
        if self._refs == 0:
            self._closed = True
            self._sock.close()

    def force_close(self) -> None:
        if not self._closed:
            self._closed = True
            self._refs = 0
            self._sock.close()


def _read_bounded(
    response: http.client.HTTPResponse,
    *,
    limit: int,
    deadline: float,
    limit_message: str,
) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while not response.isclosed():
        if time.monotonic() >= deadline:
            raise TimeoutError("Databricks response body exceeded deadline.")
        want = min(_READ_CHUNK_BYTES, limit + 1 - total)
        chunk = response.read1(want)
        if not chunk:
            if not response.chunked and response.length not in (None, 0):
                raise http.client.IncompleteRead(b"".join(chunks), response.length)
            break
        total += len(chunk)
        if total > limit:
            raise DatabricksJobsError(limit_message)
        chunks.append(chunk)
        if not response.chunked and response.length == 0:
            break
    if time.monotonic() >= deadline:
        raise TimeoutError("Databricks response body exceeded deadline.")
    return b"".join(chunks)


class DatabricksJobsClient:
    """Send bounded authenticated JSON requests without following redirects."""

    def __init__(
        self,
        host: str,
        token: str,
        *,
        request_timeout: float = 10,
        max_attempts: int = 3,
        retry_delay: float = 0.25,
    ) -> None:
        self._scheme, self._host, self._port = _origin(host)
        if not re.fullmatch(r"[\x21-\x7e]+", token):
            raise ValueError("Databricks token must contain printable non-whitespace ASCII.")
        if (
            type(max_attempts) is not int
            or max_attempts < 1
            or not math.isfinite(retry_delay)
            or retry_delay < 0
        ):
            raise ValueError("Databricks retry attempts and delay are invalid.")
        self._timeout = _positive_seconds(request_timeout, "request_timeout")
        self._max_attempts = max_attempts
        self._retry_delay = retry_delay
        self._token = token
        self._redaction = _build_redaction_pattern(token)
        self._replacement = "" if token in "[REDACTED]" else "[REDACTED]"

    def redact(self, value: str) -> str:
        return self._redaction.sub(lambda _: self._replacement, value)

    def request(
        self,
        method: str,
        path: str,
        *,
        body: dict[str, Any] | None = None,
        query: dict[str, int | str] | None = None,
        allow_missing: bool = False,
        deadline: float = math.inf,
        retry: bool = True,
    ) -> dict[str, Any] | None:
        if method not in {"GET", "POST"} or not _API_PATH.fullmatch(path):
            raise ValueError("Databricks request requires a relative API endpoint and GET or POST.")
        endpoint = f"{path}?{urlencode(query)}" if query else path
        headers = {"Authorization": f"Bearer {self._token}", "Accept": "application/json"}
        raw_body = None
        if body is not None:
            raw_body = json.dumps(body, allow_nan=False).encode()
            headers["Content-Type"] = "application/json"
        connect = (
            http.client.HTTPSConnection if self._scheme == "https" else http.client.HTTPConnection
        )
        attempts = self._max_attempts if retry else 1
        for attempt in range(attempts):
            now = time.monotonic()
            attempt_deadline = min(deadline, now + self._timeout)
            timeout = attempt_deadline - now
            if timeout <= 0:
                raise DatabricksJobsError(f"Databricks {method} {path} timed out.")
            connection = connect(self._host, self._port, timeout=timeout)
            deadline_sock: _DeadlineSocket | None = None
            retry_after = 0.0
            try:
                connection.connect()
                deadline_sock = _DeadlineSocket(connection.sock, attempt_deadline)
                connection.sock = deadline_sock
                connection.request(method, endpoint, body=raw_body, headers=headers)
                with connection.getresponse() as response:
                    status = response.status
                    if 200 <= status < 300:
                        raw = _read_bounded(
                            response,
                            limit=_RESPONSE_LIMIT,
                            deadline=attempt_deadline,
                            limit_message="Databricks response exceeded 32 MiB.",
                        )
                        return _object(raw) if raw else {}
                    if allow_missing and self._is_missing(
                        response,
                        method=method,
                        path=path,
                        query=query,
                        body=body,
                        deadline=attempt_deadline,
                    ):
                        return None
                    error = f"Databricks {method} {path} returned HTTP {status}."
                    if status not in _RETRYABLE:
                        raise DatabricksJobsError(error)
                    header = response.getheader("Retry-After", "")
                    if header.isascii() and header.isdecimal() and len(header) <= 10:
                        retry_after = min(5, int(header))
            except TimeoutError:
                error = f"Databricks {method} {path} timed out."
            except (OSError, http.client.HTTPException):
                error = f"Databricks {method} {path} failed at the HTTP transport."
            finally:
                connection.close()
                if deadline_sock is not None:
                    deadline_sock.force_close()
            # Submit has an idempotency token, and cancellation and deletion target one run ID.
            if attempt + 1 < attempts:
                remaining = max(0.0, deadline - time.monotonic())
                delay = max(retry_after, self._retry_delay * (attempt + 1))
                time.sleep(min(5.0, delay, remaining))
        raise DatabricksJobsError(error)

    @staticmethod
    def _is_missing(
        response: http.client.HTTPResponse,
        *,
        method: str,
        path: str,
        query: dict[str, int | str] | None,
        body: dict[str, Any] | None,
        deadline: float,
    ) -> bool:
        if response.status not in (400, 404):
            return False
        try:
            raw = _read_bounded(
                response,
                limit=_ERROR_BODY_LIMIT,
                deadline=deadline,
                limit_message="Databricks error response exceeded 16 KiB.",
            )
            payload = _object(raw)
        except DatabricksJobsError:
            return False
        code = payload.get("error_code")
        message = payload.get("message")
        expected_run_id = (
            (query or {}).get("run_id") if method == "GET" else (body or {}).get("run_id")
        )
        match = (
            _MISSING_RUN_MESSAGE.match(message.strip()) if isinstance(message, str) else None
        )
        if code in ("RESOURCE_DOES_NOT_EXIST", "RUN_NOT_FOUND"):
            return not (
                path in _RUN_ENDPOINTS
                and type(expected_run_id) is int
                and match is not None
                and match.group(1) != str(expected_run_id)
            )
        return (
            path in _RUN_ENDPOINTS
            and type(expected_run_id) is int
            and code == "INVALID_PARAMETER_VALUE"
            and match is not None
            and match.group(1) == str(expected_run_id)
        )


def _path_segments(path: str) -> list[str]:
    if re.search(r"[\x00-\x1f\x7f\\:%?#]", path):
        raise ValueError("Databricks workspace path contains an unsafe character.")
    parts = path.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError("Databricks workspace paths must stay under the staged source root.")
    return parts


def _validate_data_segments(path: str) -> None:
    if any(part in {"", ".", ".."} for part in path.split("/")):
        raise ValueError("Databricks jobs require provider-accessible data paths.")


def _validate_data_path(data_path: str) -> None:
    if re.search(r"[\x00-\x1f\x7f\\?#%]", data_path):
        raise ValueError("Databricks jobs require provider-accessible data paths.")
    for prefix in ("/Volumes/", "/Workspace/"):
        if data_path.startswith(prefix):
            _validate_data_segments(data_path[len(prefix) :].removesuffix("/"))
            return
    if data_path.startswith("dbfs:/") and not data_path.startswith("dbfs://"):
        _validate_data_segments(data_path[len("dbfs:/") :].removesuffix("/"))
        return
    parsed = urlsplit(data_path)
    if parsed.scheme not in _DATA_URI_SCHEMES or not parsed.netloc or re.search(r"\s", parsed.netloc):
        raise ValueError("Databricks jobs require provider-accessible data paths.")
    try:
        port = parsed.port
    except ValueError:
        raise ValueError("Databricks jobs require provider-accessible data paths.") from None
    if port == 0:
        raise ValueError("Databricks jobs require provider-accessible data paths.")
    if parsed.scheme in {"s3", "s3a", "gs"}:
        if "@" in parsed.netloc:
            raise ValueError("Databricks jobs require provider-accessible data paths.")
    elif (
        parsed.netloc.count("@") > 1
        or parsed.password is not None
        or ":" in (parsed.username or "")
        or ("@" in parsed.netloc and not parsed.username)
    ):
        raise ValueError("Databricks jobs require provider-accessible data paths.")
    if not parsed.hostname or parsed.hostname in {".", ".."}:
        raise ValueError("Databricks jobs require provider-accessible data paths.")
    if parsed.path and parsed.path != "/":
        _validate_data_segments(parsed.path[1:].removesuffix("/"))


def _run_id(value: Any) -> int:
    if type(value) is not int or not 0 < value < 2**63:
        raise DatabricksJobsError("Databricks response must include a positive integer run ID.")
    return value


@dataclass(frozen=True)
class _TaskOutput:
    artifacts: RemoteSparkArtifacts
    succeeded: bool


class DatabricksSparkBackend:
    """Run one staged workspace Python file and collect its terminal artifacts."""

    provider_name = "databricks"

    def __init__(
        self,
        client: DatabricksJobsClient,
        *,
        workspace_root: str,
        environment_version: str = "4",
        cancel_timeout: float = 60,
        poll_interval: float = 0.5,
    ) -> None:
        if not workspace_root.startswith("/"):
            raise ValueError("Databricks workspace_root must be absolute.")
        _path_segments(workspace_root[1:].rstrip("/"))
        if not re.fullmatch(r"[1-9][0-9]*", environment_version):
            raise ValueError("Databricks environment_version must be a positive integer string.")
        self._client = client
        self._workspace_root = workspace_root.rstrip("/")
        self._environment_version = environment_version
        self._cancel_timeout = _positive_seconds(cancel_timeout, "cancel_timeout")
        self._poll_interval = _positive_seconds(poll_interval, "poll_interval")
        self._output: dict[tuple[str, str], _TaskOutput] = {}
        self._output_lock = Lock()

    def submit(self, request: RemoteSparkJobRequest) -> RemoteSparkJobHandle:
        path = "/".join(_path_segments(request.job_path))
        if not path.endswith(".py"):
            raise ValueError("Databricks jobs require a staged .py workspace file.")
        for data_path in (request.raw_dir, request.silver_read_dir, request.silver_output_dir):
            if data_path:
                _validate_data_path(data_path)
        timeout_seconds = math.ceil(request.timeout_seconds)
        if timeout_seconds > _INT32_MAX:
            raise ValueError("Databricks timeout_seconds exceeds int32 maximum.")
        payload: dict[str, Any] = {
            "run_name": request.job_name,
            "timeout_seconds": timeout_seconds,
            "tasks": [
                {
                    "task_key": _TASK,
                    "environment_key": "default",
                    "spark_python_task": {
                        "source": "WORKSPACE",
                        "python_file": f"{self._workspace_root}/{path}",
                        "parameters": request.args,
                    },
                }
            ],
            "environments": [
                {
                    "environment_key": "default",
                    "spec": {"environment_version": self._environment_version},
                }
            ],
        }
        payload["idempotency_token"] = canonical_payload_hash(
            {
                "request": request.payload_hash,
                "workspace_root": self._workspace_root,
                "environment_version": self._environment_version,
            }
        )
        result = self._client.request("POST", f"{_JOBS}/submit", body=payload) or {}
        return RemoteSparkJobHandle(
            job_name=request.job_name,
            job_id=str(_run_id(result.get("run_id"))),
            run_id=request.run_id,
            payload_hash=request.payload_hash,
            provider=self.provider_name,
        )

    @staticmethod
    def _handle_id(handle: RemoteSparkJobHandle) -> int:
        if handle.provider != DatabricksSparkBackend.provider_name or not re.fullmatch(
            r"[1-9][0-9]{0,18}", handle.job_id
        ):
            raise DatabricksJobsError("Invalid Databricks run handle.")
        return _run_id(int(handle.job_id))

    def _get_run(
        self,
        handle: RemoteSparkJobHandle,
        *,
        allow_missing: bool = False,
        deadline: float = math.inf,
    ) -> dict[str, Any] | None:
        run_id = self._handle_id(handle)
        run = self._client.request(
            "GET",
            f"{_JOBS}/get",
            query={"run_id": run_id},
            allow_missing=allow_missing,
            deadline=deadline,
        )
        if run is not None and (
            _run_id(run.get("run_id")) != run_id or run.get("run_name") != handle.job_name
        ):
            raise DatabricksJobsError("Databricks run identity does not match the handle.")
        return run

    def _status(self, run: dict[str, Any]) -> RemoteSparkJobStatus:
        legacy = run.get("state")
        modern = run.get("status")
        if isinstance(legacy, dict) and legacy.get("life_cycle_state"):
            lifecycle = legacy["life_cycle_state"]
            result, detail = legacy.get("result_state"), legacy.get("state_message")
        elif isinstance(modern, dict):
            lifecycle = modern.get("state")
            termination = modern.get("termination_details")
            termination = termination if isinstance(termination, dict) else {}
            result, detail = termination.get("code"), termination.get("message")
        else:
            raise DatabricksJobsError("Databricks returned no run lifecycle state.")
        if not isinstance(lifecycle, str):
            raise DatabricksJobsError("Databricks returned an invalid run lifecycle state.")
        exit_code = None
        if lifecycle in _PENDING:
            state = RemoteSparkJobState.PENDING
        elif lifecycle in {"RUNNING", "TERMINATING"}:
            state = RemoteSparkJobState.RUNNING
        elif lifecycle == "TERMINATED":
            state, exit_code = _TERMINAL.get(
                result if isinstance(result, str) else "", (RemoteSparkJobState.FAILED, 1)
            )
        elif lifecycle in {"SKIPPED", "INTERNAL_ERROR"}:
            state, exit_code = RemoteSparkJobState.FAILED, 1
        else:
            raise DatabricksJobsError("Databricks returned an unknown run lifecycle state.")
        message = self._client.redact(detail) if isinstance(detail, str) else f"Run {state.value}."
        duration = run.get("run_duration")
        return RemoteSparkJobStatus(
            state=state,
            exit_code=exit_code,
            message=message,
            error=message if exit_code else None,
            duration_ms=duration if type(duration) is int and 0 <= duration < 2**63 else None,
        )

    def poll(self, handle: RemoteSparkJobHandle) -> RemoteSparkJobStatus:
        return self._status(self._get_run(handle) or {})

    def _read_artifacts(self, handle: RemoteSparkJobHandle) -> _TaskOutput:
        run = self._get_run(handle) or {}
        status = self._status(run)
        if not status.is_terminal:
            raise DatabricksJobsError("Databricks task artifacts require a terminal run.")
        succeeded = status.state is RemoteSparkJobState.SUCCEEDED
        raw_tasks = run.get("tasks")
        tasks = [] if raw_tasks is None else raw_tasks
        if not isinstance(tasks, list) or not all(isinstance(task, dict) for task in tasks):
            raise DatabricksJobsError("Databricks returned an invalid task list.")
        matching_tasks = [task for task in tasks if task.get("task_key") == _TASK]
        if not matching_tasks:
            return _TaskOutput(RemoteSparkArtifacts(), succeeded)
        if len(matching_tasks) != 1:
            raise DatabricksJobsError("Databricks returned duplicate Spark task identities.")
        task_run_id = matching_tasks[0].get("run_id")
        if task_run_id is None and not succeeded:
            return _TaskOutput(RemoteSparkArtifacts(), succeeded)
        output = (
            self._client.request(
                "GET",
                f"{_JOBS}/get-output",
                query={"run_id": _run_id(task_run_id)},
                allow_missing=not succeeded,
            )
            or {}
        )
        raw_logs = output.get("logs")
        logs = "" if raw_logs is None else raw_logs
        if not isinstance(logs, str):
            raise DatabricksJobsError("Databricks returned invalid task logs.")
        regular_logs: list[str] = []
        marker_payloads: list[str] = []
        for line in StringIO(logs):
            if line.startswith(_METRICS):
                marker_payloads.append(line[len(_METRICS) :].rstrip("\r\n"))
            else:
                regular_logs.append(line)
        if not succeeded:
            diagnostic = output.get("error")
            if isinstance(diagnostic, str) and diagnostic:
                regular_logs.append(f"\n{diagnostic}\n")
        redacted_logs = self._client.redact("".join(regular_logs))
        if len(marker_payloads) != 1:
            return _TaskOutput(RemoteSparkArtifacts(logs=redacted_logs), succeeded)
        try:
            raw = marker_payloads[0]
            metrics = _object(raw)
            redacted = self._redact_metrics(metrics)
            if redacted != metrics or self._client.redact(raw) != raw:
                raw = json.dumps(redacted, allow_nan=False)
            if self._client.redact(raw) != raw:
                raise DatabricksJobsError("Databricks metrics still contain credential material.")
        except (DatabricksJobsError, ValueError, RecursionError):
            return _TaskOutput(RemoteSparkArtifacts(logs=redacted_logs), succeeded)
        artifacts = RemoteSparkArtifacts(logs=redacted_logs, metrics=redacted, metrics_raw=raw)
        return _TaskOutput(artifacts, succeeded)

    def _redact_metrics(self, value: Any) -> Any:
        if isinstance(value, dict):
            return {
                self._client.redact(key): self._redact_metrics(item) for key, item in value.items()
            }
        if isinstance(value, list):
            return [self._redact_metrics(item) for item in value]
        return self._client.redact(value) if isinstance(value, str) else value

    def _artifacts(self, handle: RemoteSparkJobHandle) -> _TaskOutput:
        self._handle_id(handle)
        key = (handle.job_id, handle.job_name)
        with self._output_lock:
            if key not in self._output:
                self._output[key] = self._read_artifacts(handle)
            return self._output[key]

    def fetch_logs(self, handle: RemoteSparkJobHandle) -> str:
        return self._artifacts(handle).artifacts.logs

    def fetch_metrics(self, handle: RemoteSparkJobHandle) -> dict[str, Any]:
        output = self._artifacts(handle)
        self._require_metrics(output)
        return deepcopy(output.artifacts.metrics)

    def fetch_metrics_raw(self, handle: RemoteSparkJobHandle) -> str:
        output = self._artifacts(handle)
        self._require_metrics(output)
        return output.artifacts.metrics_raw or "{}"

    @staticmethod
    def _require_metrics(output: _TaskOutput) -> None:
        if output.succeeded and output.artifacts.metrics_raw is None:
            raise DatabricksJobsError("Successful Databricks task requires one valid metrics line.")

    def cancel(self, handle: RemoteSparkJobHandle, *, reason: str = "") -> RemoteSparkJobStatus:
        run_id = self._handle_id(handle)
        deadline = time.monotonic() + self._cancel_timeout
        run = self._get_run(handle, allow_missing=True, deadline=deadline)
        if run is not None:
            status = self._status(run)
            if status.is_terminal:
                return status
            try:
                self._client.request(
                    "POST",
                    f"{_JOBS}/cancel",
                    body={"run_id": run_id},
                    allow_missing=True,
                    deadline=deadline,
                )
            except DatabricksJobsError:
                # It could have reached a terminal state while the request was in flight.
                run = self._get_run(handle, allow_missing=True, deadline=deadline)
                if run is not None:
                    status = self._status(run)
                    if status.is_terminal:
                        return status
                    raise
            while run is not None:
                run = self._get_run(handle, allow_missing=True, deadline=deadline)
                if run is None:
                    break
                status = self._status(run)
                if status.is_terminal:
                    return status
                time.sleep(max(0.0, min(self._poll_interval, deadline - time.monotonic())))
        return RemoteSparkJobStatus(
            state=RemoteSparkJobState.CANCELLED,
            exit_code=143,
            message=self._client.redact(reason) or "Databricks run is absent.",
        )

    def teardown(self, handle: RemoteSparkJobHandle) -> None:
        run = self._get_run(handle, allow_missing=True)
        if run is not None and not self._status(run).is_terminal:
            self.cancel(handle, reason="teardown")
        with self._output_lock:
            if run is not None:
                self._client.request(
                    "POST",
                    f"{_JOBS}/delete",
                    body={"run_id": self._handle_id(handle)},
                    allow_missing=True,
                )
            self._output.pop((handle.job_id, handle.job_name), None)
