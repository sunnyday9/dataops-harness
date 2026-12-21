from __future__ import annotations

import json
import socket
import time
from collections import Counter, deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import parse_qs, quote, urlsplit

import pytest

from src.adapters.databricks_spark import DatabricksJobsClient, DatabricksSparkBackend
from src.adapters.remote_spark import (
    RemoteSparkBackend,
    RemoteSparkJobHandle,
    RemoteSparkJobRequest,
    RemoteSparkJobState,
    RemoteSparkTransportError,
)

_TOKEN = "fake-databricks-token"
_ROOT = "/Shared/issue-50-fixture"
_RUNS = "/api/2.2/jobs/runs/"
_RAW_METRICS = '{ "rows": 8, "total": 15850 }'
_RUN_ID = 120
_TASK_ID = 427


@dataclass
class FakeJobs:
    host: str = ""
    run_name: str = ""
    lifecycle: str = "PENDING"
    result: str | None = None
    message: str = ""
    assign_task: bool = True
    exists: bool = False
    accept_then_fail: bool = False
    finish_cancel: bool = True
    poll_delay: float = 0
    redirect: str | None = None
    output: dict = field(
        default_factory=lambda: {
            "logs": f"fixture started\nDATAOPS_SPARK_METRICS={_RAW_METRICS}\nfixture done\n",
            "logs_truncated": False,
        }
    )
    calls: list[tuple[str, dict]] = field(default_factory=list)
    faults: dict[str, deque[int]] = field(default_factory=dict)
    tokens: set[str] = field(default_factory=set)
    response_codes: Counter[int] = field(default_factory=Counter)

    def reply(self, endpoint: str, params: dict) -> tuple[int, dict]:
        self.calls.append((endpoint, params))
        faults = self.faults.get(endpoint)
        if faults:
            return faults.popleft(), {"message": f"upstream echoed Bearer {_TOKEN}"}
        if endpoint == "submit":
            self.tokens.add(params["idempotency_token"])
            self.run_name = params["run_name"]
            self.exists = True
            if self.accept_then_fail:
                self.accept_then_fail = False
                return 503, {"message": "accepted but gateway unavailable"}
            return 200, {"run_id": _RUN_ID}
        if not self.exists:
            return 404, {"error_code": "RESOURCE_DOES_NOT_EXIST"}
        if endpoint == "get-output":
            if params != {"run_id": _TASK_ID}:
                return 400, {"message": "task run ID required"}
            return 200, self.output
        if params != {"run_id": _RUN_ID}:
            return 400, {"message": "parent run ID required"}
        if endpoint == "get":
            return 200, {
                "run_id": _RUN_ID,
                "run_name": self.run_name,
                "state": {
                    "life_cycle_state": self.lifecycle,
                    "result_state": self.result,
                    "state_message": self.message,
                },
                "tasks": [{"task_key": "spark", "run_id": _TASK_ID}] if self.assign_task else [],
            }
        if endpoint == "cancel":
            if self.finish_cancel:
                self.lifecycle, self.result = "TERMINATED", "CANCELED"
            return 200, {}
        if endpoint == "delete" and self.lifecycle in {"TERMINATED", "SKIPPED", "INTERNAL_ERROR"}:
            self.exists = False
            return 200, {}
        return 400, {"message": "foreign endpoint or active run"}


@pytest.fixture
def jobs() -> Iterator[FakeJobs]:
    fake = FakeJobs()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self._handle()

        def do_POST(self) -> None:
            self._handle()

        def _handle(self) -> None:
            parsed = urlsplit(self.path)
            endpoint = parsed.path.removeprefix(_RUNS)
            expected_method = "GET" if endpoint in {"get", "get-output"} else "POST"
            if self.headers.get("Authorization") != f"Bearer {_TOKEN}":
                status, body = 401, {}
            elif not parsed.path.startswith(_RUNS) or self.command != expected_method:
                status, body = 405, {}
            else:
                if self.command == "POST":
                    params = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                else:
                    params = {key: int(values[0]) for key, values in parse_qs(parsed.query).items()}
                status, body = fake.reply(endpoint, params)

            if endpoint == "get" and fake.poll_delay:
                time.sleep(fake.poll_delay)
            fake.response_codes[status] += 1
            payload = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            if status == 302 and fake.redirect:
                self.send_header("Location", fake.redirect)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            try:
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                if not fake.poll_delay:
                    raise

        def log_message(self, *_args: object) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        fake.host = f"http://127.0.0.1:{server.server_port}"
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield fake
        finally:
            server.shutdown()
            thread.join()


def _backend(fake: FakeJobs, *, cancel_timeout: float = 0.5) -> DatabricksSparkBackend:
    client = DatabricksJobsClient(
        fake.host, _TOKEN, request_timeout=0.5, max_attempts=3, retry_delay=0
    )
    return DatabricksSparkBackend(
        client, workspace_root=_ROOT, cancel_timeout=cancel_timeout, poll_interval=0.01
    )


def _request() -> RemoteSparkJobRequest:
    return RemoteSparkJobRequest(
        run_id="issue-50",
        job_path="jobs/aggregate.py",
        args=["--label", "region sales"],
        timeout_seconds=30.5,
    )


def test_serverless_submit_poll_collect_then_delete(jobs: FakeJobs) -> None:
    backend = _backend(jobs)
    assert isinstance(backend, RemoteSparkBackend)
    handle = backend.submit(_request())
    assert handle.job_name == _request().job_name
    assert handle.job_id == str(_RUN_ID)
    endpoint, submitted = jobs.calls[0]
    assert endpoint == "submit"
    assert submitted["run_name"] == handle.job_name
    assert submitted["timeout_seconds"] == 31
    assert len(submitted["idempotency_token"]) == 64
    assert len(submitted["tasks"]) == 1
    task = submitted["tasks"][0]
    assert task["task_key"] == "spark"
    assert not {"new_cluster", "existing_cluster_id", "job_cluster_key"}.intersection(task)
    assert submitted["environments"] == [
        {"environment_key": task["environment_key"], "spec": {"environment_version": "4"}}
    ]
    assert task["spark_python_task"] == {
        "source": "WORKSPACE",
        "python_file": f"{_ROOT}/jobs/aggregate.py",
        "parameters": ["--label", "region sales"],
    }
    assert backend.poll(handle).state is RemoteSparkJobState.PENDING
    jobs.lifecycle = "RUNNING"
    assert backend.poll(handle).state is RemoteSparkJobState.RUNNING
    jobs.lifecycle, jobs.result = "TERMINATED", "SUCCESS"
    status = backend.poll(handle)
    assert (status.state, status.exit_code) == (RemoteSparkJobState.SUCCEEDED, 0)
    assert "fixture done" in backend.fetch_logs(handle)
    assert backend.fetch_metrics(handle) == {"rows": 8, "total": 15850}
    assert backend.fetch_metrics_raw(handle) == _RAW_METRICS
    backend.teardown(handle)
    backend.teardown(handle)
    assert not jobs.exists
    assert [params for endpoint, params in jobs.calls if endpoint == "get-output"] == [
        {"run_id": _TASK_ID}
    ]
    assert [e for e, _ in jobs.calls].index("get-output") < [e for e, _ in jobs.calls].index(
        "delete"
    )


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        ("FAILED", RemoteSparkJobState.FAILED),
        ("TIMEDOUT", RemoteSparkJobState.TIMED_OUT),
        ("CANCELED", RemoteSparkJobState.CANCELLED),
        ("SUCCESS_WITH_FAILURES", RemoteSparkJobState.FAILED),
    ],
)
def test_jobs_terminal_states(jobs: FakeJobs, result: str, expected: RemoteSparkJobState) -> None:
    backend = _backend(jobs)
    handle = backend.submit(_request())
    jobs.lifecycle, jobs.result = "TERMINATED", result
    jobs.message = f"Databricks reported {result}"
    jobs.output = {"logs": "task diagnostic\n", "error": "test task failed"}
    status = backend.poll(handle)
    assert status.state is expected
    assert status.is_terminal
    assert "task diagnostic" in backend.fetch_logs(handle)
    assert backend.fetch_metrics(handle) == {}
    assert backend.fetch_metrics_raw(handle) == "{}"
    backend.teardown(handle)
    assert not jobs.exists


def test_cancel_preserves_task_output_until_teardown(jobs: FakeJobs) -> None:
    backend = _backend(jobs)
    handle = backend.submit(_request())
    jobs.lifecycle = "RUNNING"
    status = backend.cancel(handle, reason="operator cancelled")
    assert status.state is RemoteSparkJobState.CANCELLED
    assert jobs.exists
    assert backend.fetch_metrics(handle)["rows"] == 8
    backend.teardown(handle)
    events = [e for e, _ in jobs.calls]
    assert events.index("cancel") < events.index("get-output") < events.index("delete")
    assert not jobs.exists


def test_cancel_times_out_and_teardown_never_deletes_active_run(jobs: FakeJobs) -> None:
    backend = _backend(jobs, cancel_timeout=0.04)
    handle = backend.submit(_request())
    jobs.lifecycle = "RUNNING"
    jobs.finish_cancel = False
    with pytest.raises(RemoteSparkTransportError, match=r"(?i)cancel|time"):
        backend.cancel(handle)
    assert jobs.exists
    assert not any(e == "delete" for e, _ in jobs.calls)

    jobs.finish_cancel = True
    backend.teardown(handle)
    assert not jobs.exists


def test_teardown_rejects_mismatched_run_identity(jobs: FakeJobs) -> None:
    backend = _backend(jobs)
    handle = backend.submit(_request())
    jobs.run_name = "different-owned-run"
    jobs.lifecycle, jobs.result = "TERMINATED", "SUCCESS"
    with pytest.raises(RemoteSparkTransportError, match="identity"):
        backend.teardown(handle)
    assert not any(endpoint == "delete" for endpoint, _ in jobs.calls)
    assert jobs.exists


def test_timeout_change_preserves_remote_run_identity(jobs: FakeJobs) -> None:
    backend = _backend(jobs)
    request = _request()
    original = backend.submit(request)
    repeated = backend.submit(request.model_copy(update={"timeout_seconds": 2}))
    assert repeated == original
    assert len(jobs.tokens) == 1
    backend.teardown(original)


def test_retry_uses_same_token_after_ambiguous_submit_and_retries_poll(jobs: FakeJobs) -> None:
    backend = _backend(jobs)
    jobs.accept_then_fail = True
    jobs.faults["get"] = deque([429, 502])
    handle = backend.submit(_request())
    assert backend.poll(handle).state is RemoteSparkJobState.PENDING
    assert len(jobs.tokens) == 1
    assert [e for e, _ in jobs.calls] == ["submit", "submit", "get", "get", "get"]
    assert jobs.response_codes == {200: 2, 429: 1, 502: 1, 503: 1}
    backend.teardown(handle)


@pytest.mark.parametrize(("status", "attempts"), [(403, 1), (503, 3)])
def test_poll_failure_has_bounded_retries_and_redacts_token(
    jobs: FakeJobs, status: int, attempts: int
) -> None:
    backend = _backend(jobs)
    handle = backend.submit(_request())
    jobs.faults["get"] = deque([status] * 4)
    with pytest.raises(RemoteSparkTransportError) as error:
        backend.poll(handle)
    assert _TOKEN not in str(error.value)
    assert [e for e, _ in jobs.calls].count("get") == attempts


def test_http_request_timeout_raises_transport_error(jobs: FakeJobs) -> None:
    client = DatabricksJobsClient(jobs.host, _TOKEN, request_timeout=0.05, max_attempts=1)
    backend = DatabricksSparkBackend(client, workspace_root=_ROOT)
    handle = backend.submit(_request())
    jobs.poll_delay = 0.5
    with pytest.raises(RemoteSparkTransportError, match=r"(?i)time"):
        backend.poll(handle)
    assert [e for e, _ in jobs.calls].count("get") == 1


def test_http_redirect_is_not_followed(jobs: FakeJobs) -> None:
    backend = _backend(jobs)
    handle = backend.submit(_request())
    jobs.faults["get"] = deque([302])
    jobs.redirect = f"{jobs.host}{_RUNS}get?run_id={_RUN_ID}"
    with pytest.raises(RemoteSparkTransportError):
        backend.poll(handle)
    assert [e for e, _ in jobs.calls].count("get") == 1


def test_artifacts_and_state_messages_do_not_expose_token(jobs: FakeJobs) -> None:
    backend = _backend(jobs)
    handle = backend.submit(_request())
    jobs.lifecycle, jobs.result = "TERMINATED", "FAILED"
    jobs.message = f"account sent Bearer {_TOKEN}"
    jobs.output = {
        "logs": f'debug: {_TOKEN}\nDATAOPS_SPARK_METRICS={{"nested":["{_TOKEN}"]}}\n',
        "error": f"authentication error: {_TOKEN}",
        "error_trace": f"trace contained {_TOKEN}",
    }
    assert _TOKEN not in backend.poll(handle).model_dump_json()
    assert _TOKEN not in backend.fetch_logs(handle)
    assert _TOKEN not in json.dumps(backend.fetch_metrics(handle))
    assert _TOKEN not in (backend.fetch_metrics_raw(handle) or "")
    backend.teardown(handle)


def test_failed_before_task_assignment_has_no_output_to_fetch(jobs: FakeJobs) -> None:
    backend = _backend(jobs)
    handle = backend.submit(_request())
    jobs.lifecycle = "INTERNAL_ERROR"
    jobs.assign_task = False
    assert backend.poll(handle).state is RemoteSparkJobState.FAILED
    assert backend.fetch_logs(handle) == ""
    assert backend.fetch_metrics(handle) == {}
    assert backend.fetch_metrics_raw(handle) == "{}"
    backend.teardown(handle)
    assert "get-output" not in [e for e, _ in jobs.calls]


@pytest.mark.parametrize("logs", ["missing", "DATAOPS_SPARK_METRICS=[]", "DATAOPS_SPARK_METRICS={"])
def test_success_does_not_accept_missing_or_invalid_metrics(jobs: FakeJobs, logs: str) -> None:
    backend = _backend(jobs)
    handle = backend.submit(_request())
    jobs.lifecycle, jobs.result = "TERMINATED", "SUCCESS"
    jobs.output = {"logs": logs}
    assert backend.poll(handle).state is RemoteSparkJobState.SUCCEEDED
    with pytest.raises(RemoteSparkTransportError, match=r"(?i)metrics"):
        backend.fetch_metrics(handle)
    backend.teardown(handle)


@pytest.mark.parametrize("job_path", ["../foreign.py", "/Shared/foreign.py", "https://host/a.py"])
def test_untrusted_script_paths_are_rejected_before_http(jobs: FakeJobs, job_path: str) -> None:
    backend = _backend(jobs)
    with pytest.raises((ValueError, RemoteSparkTransportError)):
        backend.submit(_request().model_copy(update={"job_path": job_path}))
    assert not jobs.calls


def test_500_fake_rest_calls_under_five_seconds(jobs: FakeJobs) -> None:
    backend = _backend(jobs)
    handle = backend.submit(_request())
    jobs.lifecycle = "RUNNING"
    before = jobs.response_codes.copy()
    started = time.perf_counter()
    states = [backend.poll(handle).state for _ in range(500)]
    elapsed = time.perf_counter() - started
    responses = jobs.response_codes - before
    print(f"Databricks fake REST: {sum(responses.values())} responses in {elapsed:.3f} s")
    assert states == [RemoteSparkJobState.RUNNING] * 500
    assert responses == {200: 500}
    assert len(jobs.calls) == 501
    assert elapsed < 5, f"500 successful loopback REST polls took {elapsed:.3f} s"
    backend.teardown(handle)


@contextmanager
def _custom_server(
    handler: Callable[[str, str, dict, BaseHTTPRequestHandler], None],
) -> Iterator[str]:
    class CustomHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self._dispatch()

        def do_POST(self) -> None:
            self._dispatch()

        def _dispatch(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(length)) if length else {}
            parsed = urlsplit(self.path)
            qs = {k: v[0] for k, v in parse_qs(parsed.query).items()}
            handler(self.command, parsed.path, body if self.command == "POST" else qs, self)

        def log_message(self, *_args: object) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), CustomHandler) as server:
        server.daemon_threads = True
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


def _send_bytes(
    req: BaseHTTPRequestHandler,
    status: int,
    payload: bytes,
    *,
    content_type: str = "application/json",
    trickle_delay: float = 0.0,
    truncate_at: int | None = None,
) -> None:
    req.send_response(status)
    req.send_header("Content-Type", content_type)
    req.send_header("Content-Length", str(len(payload)))
    req.end_headers()
    if truncate_at is not None:
        req.wfile.write(payload[:truncate_at])
        req.wfile.flush()
        return
    if trickle_delay > 0:
        for i in range(len(payload)):
            try:
                req.wfile.write(payload[i : i + 1])
                req.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return
            time.sleep(trickle_delay)
        return
    req.wfile.write(payload)


def test_body_read_honors_request_deadline_and_cancel_timeout() -> None:
    request = _request()
    handle = RemoteSparkJobHandle(
        job_name=request.job_name,
        job_id=str(_RUN_ID),
        run_id=request.run_id,
        payload_hash=request.payload_hash,
        provider="databricks",
    )
    cancel_posts: list[str] = []
    run_body = json.dumps(
        {
            "run_id": _RUN_ID,
            "run_name": request.job_name,
            "state": {"life_cycle_state": "RUNNING"},
        },
        separators=(",", ":"),
    ).encode()

    def serve(_method: str, path: str, _params: dict, req: BaseHTTPRequestHandler) -> None:
        if path == f"{_RUNS}cancel":
            cancel_posts.append(path)
            _send_bytes(req, 200, b"{}")
            return
        _send_bytes(req, 200, run_body, trickle_delay=0.015)

    with _custom_server(serve) as host:
        client = DatabricksJobsClient(host, _TOKEN, request_timeout=0.5, max_attempts=1)
        started = time.monotonic()
        with pytest.raises(RemoteSparkTransportError, match=r"(?i)timed out"):
            client.request(
                "GET", f"{_RUNS}get", query={"run_id": _RUN_ID}, deadline=started + 0.2
            )
        assert time.monotonic() - started < 0.55

        backend = DatabricksSparkBackend(
            client, workspace_root=_ROOT, cancel_timeout=0.2, poll_interval=0.01
        )
        started = time.monotonic()
        with pytest.raises(RemoteSparkTransportError, match=r"(?i)timed out"):
            backend.cancel(handle)
        assert time.monotonic() - started < 0.55
        assert cancel_posts == []


def test_missing_run_trickle_body_honors_deadline() -> None:
    request = _request()
    handle = RemoteSparkJobHandle(
        job_name=request.job_name,
        job_id=str(_RUN_ID),
        run_id=request.run_id,
        payload_hash=request.payload_hash,
        provider="databricks",
    )
    error_body = json.dumps(
        {"error_code": "INVALID_PARAMETER_VALUE", "message": f"Run {_RUN_ID} does not exist"}
    ).encode()

    def serve(_method: str, _path: str, _params: dict, req: BaseHTTPRequestHandler) -> None:
        _send_bytes(req, 400, error_body, trickle_delay=0.015)

    with _custom_server(serve) as host:
        client = DatabricksJobsClient(host, _TOKEN, request_timeout=0.5, max_attempts=1)
        backend = DatabricksSparkBackend(
            client, workspace_root=_ROOT, cancel_timeout=0.2, poll_interval=0.01
        )
        started = time.monotonic()
        with pytest.raises(RemoteSparkTransportError, match=r"(?i)timed out"):
            backend.cancel(handle)
        assert time.monotonic() - started < 0.55


def test_interrupted_submit_response_retries_with_same_token() -> None:
    tokens: list[str] = []
    full = json.dumps({"run_id": _RUN_ID}).encode()

    def serve(_method: str, path: str, params: dict, req: BaseHTTPRequestHandler) -> None:
        assert path == f"{_RUNS}submit"
        tokens.append(params["idempotency_token"])
        _send_bytes(req, 200, full, truncate_at=6 if len(tokens) == 1 else None)

    with _custom_server(serve) as host:
        client = DatabricksJobsClient(
            host, _TOKEN, request_timeout=0.5, max_attempts=3, retry_delay=0
        )
        backend = DatabricksSparkBackend(client, workspace_root=_ROOT)
        handle = backend.submit(_request())
    assert handle.job_id == str(_RUN_ID)
    assert len(tokens) == 2
    assert len(set(tokens)) == 1


def test_missing_run_accepts_databricks_400_and_rejects_unconfirmed_404() -> None:
    request = _request()
    handle = RemoteSparkJobHandle(
        job_name=request.job_name,
        job_id=str(_RUN_ID),
        run_id=request.run_id,
        payload_hash=request.payload_hash,
        provider="databricks",
    )
    deleted = False

    def serve_400(_method: str, path: str, _params: dict, req: BaseHTTPRequestHandler) -> None:
        nonlocal deleted
        if path == f"{_RUNS}delete":
            deleted = True
            _send_bytes(req, 200, b"{}")
            return
        if deleted:
            body = {
                "error_code": "INVALID_PARAMETER_VALUE",
                "message": f"Run {_RUN_ID} does not exist",
            }
            _send_bytes(req, 400, json.dumps(body).encode())
            return
        body = {
            "run_id": _RUN_ID,
            "run_name": request.job_name,
            "state": {"life_cycle_state": "TERMINATED", "result_state": "SUCCESS"},
            "tasks": [],
        }
        _send_bytes(req, 200, json.dumps(body).encode())

    with _custom_server(serve_400) as host:
        client = DatabricksJobsClient(
            host, _TOKEN, request_timeout=0.5, max_attempts=1, retry_delay=0
        )
        backend = DatabricksSparkBackend(client, workspace_root=_ROOT)
        backend.teardown(handle)
        backend.teardown(handle)
        cancelled = backend.cancel(handle)
        assert cancelled.state is RemoteSparkJobState.CANCELLED
        assert cancelled.exit_code == 143

    for status, content_type, raw in (
        (404, "text/html", b"<html><body>Gateway route not found</body></html>"),
        (404, "application/json", json.dumps({"error_code": "ENDPOINT_NOT_FOUND"}).encode()),
        (
            400,
            "application/json",
            json.dumps({"error_code": "INVALID_PARAMETER_VALUE", "message": "Invalid run_name"})
            .encode(),
        ),
    ):

        def serve_bad(
            _method: str,
            _path: str,
            _params: dict,
            req: BaseHTTPRequestHandler,
            *,
            _s: int = status,
            _ct: str = content_type,
            _raw: bytes = raw,
        ) -> None:
            _send_bytes(req, _s, _raw, content_type=_ct)

        with _custom_server(serve_bad) as host:
            client = DatabricksJobsClient(
                host, _TOKEN, request_timeout=0.5, max_attempts=1, retry_delay=0
            )
            backend = DatabricksSparkBackend(client, workspace_root=_ROOT)
            with pytest.raises(RemoteSparkTransportError):
                backend.cancel(handle)
            with pytest.raises(RemoteSparkTransportError):
                backend.teardown(handle)


@pytest.mark.parametrize("task_entry", [{"task_key": "spark"}, {"task_key": "spark", "run_id": None}])
def test_cancelled_without_task_run_id_skips_get_output(task_entry: dict) -> None:
    request = _request()
    handle = RemoteSparkJobHandle(
        job_name=request.job_name,
        job_id=str(_RUN_ID),
        run_id=request.run_id,
        payload_hash=request.payload_hash,
        provider="databricks",
    )
    cancelled = False
    output_calls = 0

    def serve(_method: str, path: str, _params: dict, req: BaseHTTPRequestHandler) -> None:
        nonlocal cancelled, output_calls
        if path == f"{_RUNS}cancel":
            cancelled = True
            _send_bytes(req, 200, b"{}")
            return
        if path == f"{_RUNS}get-output":
            output_calls += 1
            _send_bytes(req, 200, b"{}")
            return
        body = {
            "run_id": _RUN_ID,
            "run_name": request.job_name,
            "state": {
                "life_cycle_state": "TERMINATED" if cancelled else "QUEUED",
                "result_state": "CANCELED" if cancelled else None,
            },
            "tasks": [task_entry],
        }
        _send_bytes(req, 200, json.dumps(body).encode())

    with _custom_server(serve) as host:
        client = DatabricksJobsClient(
            host, _TOKEN, request_timeout=0.5, max_attempts=1, retry_delay=0
        )
        backend = DatabricksSparkBackend(client, workspace_root=_ROOT, poll_interval=0.01)
        assert backend.cancel(handle).state is RemoteSparkJobState.CANCELLED
        assert backend.fetch_logs(handle) == ""
        assert backend.fetch_metrics(handle) == {}
        assert output_calls == 0


def test_succeeded_without_task_run_id_still_raises() -> None:
    request = _request()
    handle = RemoteSparkJobHandle(
        job_name=request.job_name,
        job_id=str(_RUN_ID),
        run_id=request.run_id,
        payload_hash=request.payload_hash,
        provider="databricks",
    )

    def serve(_method: str, _path: str, _params: dict, req: BaseHTTPRequestHandler) -> None:
        body = {
            "run_id": _RUN_ID,
            "run_name": request.job_name,
            "state": {"life_cycle_state": "TERMINATED", "result_state": "SUCCESS"},
            "tasks": [{"task_key": "spark"}],
        }
        _send_bytes(req, 200, json.dumps(body).encode())

    with _custom_server(serve) as host:
        client = DatabricksJobsClient(host, _TOKEN, request_timeout=0.5, max_attempts=1)
        backend = DatabricksSparkBackend(client, workspace_root=_ROOT)
        with pytest.raises(RemoteSparkTransportError, match="run ID"):
            backend.fetch_logs(handle)


def test_null_tasks_and_null_logs_preserve_diagnostics() -> None:
    request = _request()
    handle = RemoteSparkJobHandle(
        job_name=request.job_name,
        job_id=str(_RUN_ID),
        run_id=request.run_id,
        payload_hash=request.payload_hash,
        provider="databricks",
    )
    run_state = {
        "lifecycle": "TERMINATED",
        "result": "FAILED",
        "tasks": [{"task_key": "spark", "run_id": _TASK_ID}],
    }

    def serve(_method: str, path: str, _params: dict, req: BaseHTTPRequestHandler) -> None:
        if path == f"{_RUNS}get-output":
            _send_bytes(
                req,
                200,
                json.dumps({"logs": None, "error": "Spark driver crashed before stdout"}).encode(),
            )
            return
        body = {
            "run_id": _RUN_ID,
            "run_name": request.job_name,
            "state": {
                "life_cycle_state": run_state["lifecycle"],
                "result_state": run_state["result"],
            },
            "tasks": run_state["tasks"],
        }
        _send_bytes(req, 200, json.dumps(body).encode())

    with _custom_server(serve) as host:
        client = DatabricksJobsClient(host, _TOKEN, request_timeout=0.5, max_attempts=1)
        backend = DatabricksSparkBackend(client, workspace_root=_ROOT)
        assert "Spark driver crashed before stdout" in backend.fetch_logs(handle)
        assert backend.fetch_metrics(handle) == {}

        run_state.update({"lifecycle": "INTERNAL_ERROR", "result": None, "tasks": None})
        backend2 = DatabricksSparkBackend(client, workspace_root=_ROOT)
        assert backend2.fetch_logs(handle) == ""
        assert backend2.fetch_metrics(handle) == {}


@pytest.mark.parametrize(
    "raw_metrics",
    ['{"x": 1e999}', '{"x": -1e999}', f'{{"x": 1e999, "t": "{_TOKEN}"}}'],
)
def test_metrics_reject_nonfinite_float_overflow_consistently(
    jobs: FakeJobs, raw_metrics: str
) -> None:
    backend = _backend(jobs)
    handle = backend.submit(_request())
    jobs.lifecycle, jobs.result = "TERMINATED", "SUCCESS"
    jobs.output = {"logs": f"DATAOPS_SPARK_METRICS={raw_metrics}\n"}
    with pytest.raises(RemoteSparkTransportError, match=r"(?i)metrics"):
        backend.fetch_metrics(handle)
    backend.teardown(handle)


@pytest.mark.parametrize(
    ("field_name", "bad_path"),
    [
        ("raw_dir", "/Volumes/"),
        ("raw_dir", "/Volumes/../etc/passwd"),
        ("raw_dir", "/Volumes/a//b"),
        ("raw_dir", "/Volumes/foo\nbar"),
        ("silver_read_dir", "/Workspace/"),
        ("silver_read_dir", "/Workspace/../Users/other/secret"),
        ("silver_output_dir", "/Workspace/app?token=leak#frag\n\x00"),
        ("raw_dir", "s3://bucket/../etc"),
        ("raw_dir", "s3://user:pass@bucket/path"),
        ("raw_dir", "s3://bucket/a\nb"),
        ("raw_dir", "dbfs:/../secret\n"),
        ("raw_dir", "dbfs://bucket/path"),
        ("silver_read_dir", "abfss://user:pass@account.dfs.core.windows.net/data"),
        ("raw_dir", "s3://../etc/passwd"),
        ("raw_dir", "s3://./etc/passwd"),
        ("raw_dir", "s3://bucket:badport/path"),
        ("raw_dir", "s3://bucket:99999/path"),
        ("silver_read_dir", "abfss://@account.dfs.core.windows.net/data"),
        ("silver_read_dir", "abfss://container@account.dfs.core.windows.net@evil.example/data"),
        ("silver_read_dir", "abfss://container@../data"),
    ],
)
def test_unsafe_data_paths_rejected_before_http(
    jobs: FakeJobs, field_name: str, bad_path: str
) -> None:
    backend = _backend(jobs)
    with pytest.raises(ValueError):
        backend.submit(_request().model_copy(update={field_name: bad_path}))
    assert not jobs.calls


@pytest.mark.parametrize(
    "good_path",
    [
        "/Volumes/catalog/schema/volume/safe/",
        "/Workspace/shared/data",
        "s3://bucket/path",
        "abfss://container@account.dfs.core.windows.net/data",
        "dbfs:/mnt/data",
        "s3://bucket/events/date=2026-12-21T12:00:00Z/part.parquet",
        "/Volumes/catalog/schema/vol/etl:raw",
        "abfss://container@account.dfs.core.windows.net/events/date=2026-12-21T12:00:00Z/data",
        "dbfs:/mnt/ts=2026-12-21T12:00:00Z/part.parquet",
    ],
)
def test_valid_data_paths_accepted(jobs: FakeJobs, good_path: str) -> None:
    backend = _backend(jobs)
    handle = backend.submit(_request().model_copy(update={"raw_dir": good_path}))
    assert handle.job_id == str(_RUN_ID)
    backend.teardown(handle)


def test_submit_rejects_timeout_above_int32_max(jobs: FakeJobs) -> None:
    backend = _backend(jobs)
    with pytest.raises(ValueError, match="int32"):
        backend.submit(_request().model_copy(update={"timeout_seconds": float(2**31)}))
    assert not jobs.calls


def test_redaction_covers_lowercase_percent_encoding_and_json_slash_escape() -> None:
    token = "dapiAB12/cd+ef=="
    quoted_upper = quote(token, safe="")
    quoted_lower = quoted_upper.replace("%2F", "%2f").replace("%2B", "%2b").replace("%3D", "%3d")
    quoted_mixed = quoted_upper.replace("%2F", "%2f").replace("%3D", "%3d")
    quote_default = quote(token)
    quote_safe_plus_eq = quote(token, safe="+=")
    slash_escaped = token.replace("/", r"\/")
    mixed_slash_lower = r"dapiAB12\/cd%2bef%3d%3d"
    unicode_slash = token.replace("/", r"\u002f")
    variants = (
        token,
        quoted_upper,
        quoted_lower,
        quoted_mixed,
        quote_default,
        quote_safe_plus_eq,
        slash_escaped,
        mixed_slash_lower,
        unicode_slash,
    )
    state = {"run_name": ""}

    def serve(_method: str, path: str, params: dict, req: BaseHTTPRequestHandler) -> None:
        if path == f"{_RUNS}submit":
            state["run_name"] = params["run_name"]
            _send_bytes(req, 200, json.dumps({"run_id": _RUN_ID}).encode())
        elif path == f"{_RUNS}get":
            body = {
                "run_id": _RUN_ID,
                "run_name": state["run_name"],
                "state": {
                    "life_cycle_state": "TERMINATED",
                    "result_state": "SUCCESS",
                    "state_message": " ".join(variants),
                },
                "tasks": [{"task_key": "spark", "run_id": _TASK_ID}],
            }
            _send_bytes(req, 200, json.dumps(body).encode())
        elif path == f"{_RUNS}get-output":
            metrics_obj = {f"k{i}": v for i, v in enumerate(variants)}
            logs = "\n".join(variants) + "\nDATAOPS_SPARK_METRICS=" + json.dumps(metrics_obj)
            _send_bytes(req, 200, json.dumps({"logs": logs}).encode())
        else:
            _send_bytes(req, 200, b"{}")

    with _custom_server(serve) as host:
        tok_client = DatabricksJobsClient(host, token, request_timeout=0.5, max_attempts=1)
        backend = DatabricksSparkBackend(tok_client, workspace_root=_ROOT)
        handle = backend.submit(_request())
        poll_json = backend.poll(handle).model_dump_json()
        logs = backend.fetch_logs(handle)
        metrics_json = json.dumps(backend.fetch_metrics(handle))
        metrics_raw = backend.fetch_metrics_raw(handle)
        for secret_form in variants:
            assert secret_form not in poll_json
            assert secret_form not in logs
            assert secret_form not in metrics_json
            assert secret_form not in metrics_raw


@pytest.mark.parametrize(
    ("commit_before_503", "conflict_status", "conflict_body", "expected_imports"),
    [
        (True, 400, {"error_code": "RESOURCE_ALREADY_EXISTS"}, 1),
        (True, 409, {"error_code": "ALREADY_EXISTS"}, 1),
        (False, 400, {"error_code": "RESOURCE_ALREADY_EXISTS"}, 2),
    ],
)
def test_live_smoke_reconciles_ambiguous_workspace_import_503(
    monkeypatch: pytest.MonkeyPatch,
    commit_before_503: bool,
    conflict_status: int,
    conflict_body: dict,
    expected_imports: int,
) -> None:
    import tests.test_databricks_spark_live as live

    stage: set[str] = set()
    imports = 0
    run_name = ""

    def serve(_method: str, path: str, params: dict, req: BaseHTTPRequestHandler) -> None:
        nonlocal imports, run_name
        if path == "/api/2.0/workspace/import":
            imports += 1
            target = params["path"]
            if target in stage and not params["overwrite"]:
                _send_bytes(req, conflict_status, json.dumps(conflict_body).encode())
                return
            if imports == 1:
                if commit_before_503:
                    stage.add(target)
                _send_bytes(req, 503, json.dumps({"message": "gateway unavailable"}).encode())
                return
            stage.add(target)
            _send_bytes(req, 200, b"{}")
            return
        if path == "/api/2.0/workspace/get-status":
            if params["path"] in stage:
                _send_bytes(req, 200, json.dumps({"object_type": "FILE"}).encode())
            else:
                _send_bytes(
                    req, 404, json.dumps({"error_code": "RESOURCE_DOES_NOT_EXIST"}).encode()
                )
            return
        if path == "/api/2.0/workspace/delete":
            stage.discard(params["path"])
            _send_bytes(req, 200, b"{}")
            return
        if path == f"{_RUNS}submit":
            run_name = params["run_name"]
            _send_bytes(req, 200, json.dumps({"run_id": _RUN_ID}).encode())
            return
        if path == f"{_RUNS}get":
            body = {
                "run_id": _RUN_ID,
                "run_name": run_name,
                "state": {"life_cycle_state": "TERMINATED", "result_state": "SUCCESS"},
                "tasks": [{"task_key": "spark", "run_id": _TASK_ID}],
            }
            _send_bytes(req, 200, json.dumps(body).encode())
            return
        if path == f"{_RUNS}get-output":
            logs = 'dataops smoke query completed\nDATAOPS_SPARK_METRICS={"rows": 8, "total": 28}\n'
            _send_bytes(req, 200, json.dumps({"logs": logs}).encode())
            return
        _send_bytes(req, 200, b"{}")

    with _custom_server(serve) as host:
        monkeypatch.setenv("DATABRICKS_HOST", host)
        monkeypatch.setenv("DATABRICKS_TOKEN", _TOKEN)
        result = live._run_smoke()
    assert result == {"rows": 8, "total": 28}
    assert imports == expected_imports
    assert not stage


def test_is_missing_checks_run_id_and_endpoint_and_retries_truncated_404() -> None:
    request = _request()
    handle = RemoteSparkJobHandle(
        job_name=request.job_name,
        job_id=str(_RUN_ID),
        run_id=request.run_id,
        payload_hash=request.payload_hash,
        provider="databricks",
    )

    def serve_wrong_run(_method: str, _path: str, _params: dict, req: BaseHTTPRequestHandler) -> None:
        raw = json.dumps(
            {"error_code": "INVALID_PARAMETER_VALUE", "message": "Run 999999 does not exist."}
        ).encode()
        _send_bytes(req, 400, raw)

    with _custom_server(serve_wrong_run) as host:
        client = DatabricksJobsClient(host, _TOKEN, request_timeout=0.5, max_attempts=1)
        backend = DatabricksSparkBackend(client, workspace_root=_ROOT)
        with pytest.raises(RemoteSparkTransportError, match="HTTP 400"):
            backend.cancel(handle)
        with pytest.raises(RemoteSparkTransportError, match="HTTP 400"):
            backend.teardown(handle)
        with pytest.raises(RemoteSparkTransportError, match="HTTP 400"):
            client.request(
                "GET",
                "/api/2.0/workspace/get-status",
                query={"path": "/Shared/a.py"},
                allow_missing=True,
            )

    attempts = 0

    def serve_truncated_404(
        _method: str, _path: str, _params: dict, req: BaseHTTPRequestHandler
    ) -> None:
        nonlocal attempts
        attempts += 1
        raw = json.dumps({"error_code": "RESOURCE_DOES_NOT_EXIST"}).encode()
        _send_bytes(req, 404, raw, truncate_at=10 if attempts == 1 else None)

    with _custom_server(serve_truncated_404) as host:
        client = DatabricksJobsClient(
            host, _TOKEN, request_timeout=0.5, max_attempts=3, retry_delay=0
        )
        backend = DatabricksSparkBackend(client, workspace_root=_ROOT)
        backend.teardown(handle)
    assert attempts == 2


@pytest.mark.parametrize("mode", ["header", "chunk_size_line"])
def test_deadline_bounds_trickled_headers_and_chunk_framing(mode: str) -> None:
    request = _request()
    handle = RemoteSparkJobHandle(
        job_name=request.job_name,
        job_id=str(_RUN_ID),
        run_id=request.run_id,
        payload_hash=request.payload_hash,
        provider="databricks",
    )
    cancel_posts: list[str] = []
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(2)
    port = listener.getsockname()[1]

    def serve_raw() -> None:
        try:
            conn, _ = listener.accept()
            with conn:
                data = b""
                while b"\r\n\r\n" not in data:
                    part = conn.recv(4096)
                    if not part:
                        return
                    data += part
                if data.startswith(b"POST "):
                    cancel_posts.append("cancel")
                    return
                if mode == "header":
                    conn.sendall(b"HTTP/1.1 200 OK\r\n")
                    for i in range(12):
                        conn.sendall(f"X-Slow-{i}: pad\r\n".encode())
                        time.sleep(0.06)
                    conn.sendall(b"Content-Length: 2\r\n\r\n{}")
                else:
                    conn.sendall(
                        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                        b"Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
                    )
                    for byte in b"2;padding=" + b"x" * 30 + b"\r\n{}\r\n0\r\n\r\n":
                        conn.sendall(bytes([byte]))
                        time.sleep(0.02)
        except OSError:
            pass
        finally:
            listener.close()

    worker = Thread(target=serve_raw, daemon=True)
    worker.start()
    client = DatabricksJobsClient(
        f"http://127.0.0.1:{port}", _TOKEN, request_timeout=2.0, max_attempts=1
    )
    backend = DatabricksSparkBackend(
        client, workspace_root=_ROOT, cancel_timeout=0.25, poll_interval=0.01
    )
    started = time.monotonic()
    with pytest.raises(RemoteSparkTransportError, match=r"(?i)timed out"):
        backend.cancel(handle)
    elapsed = time.monotonic() - started
    worker.join(timeout=2)
    assert elapsed < 0.55
    assert cancel_posts == []


def test_stage_smoke_script_reconciles_invalid_json_and_retry_conflict() -> None:
    from tests.test_databricks_spark_live import _stage_smoke_script

    calls: list[str] = []
    state = {"imports": 0, "get_status": 0}

    def serve_conflict(_method: str, path: str, _params: dict, req: BaseHTTPRequestHandler) -> None:
        if path == "/api/2.0/workspace/import":
            state["imports"] += 1
            if state["imports"] == 1:
                calls.append("import:503")
                _send_bytes(req, 503, json.dumps({"message": "gateway unavailable"}).encode())
            else:
                calls.append("import:409")
                _send_bytes(req, 409, json.dumps({"error_code": "ALREADY_EXISTS"}).encode())
            return
        state["get_status"] += 1
        if state["get_status"] == 1:
            calls.append("get-status:404")
            _send_bytes(req, 404, json.dumps({"error_code": "RESOURCE_DOES_NOT_EXIST"}).encode())
        else:
            calls.append("get-status:FILE")
            _send_bytes(req, 200, json.dumps({"object_type": "FILE"}).encode())

    with _custom_server(serve_conflict) as host:
        client = DatabricksJobsClient(host, _TOKEN, request_timeout=0.5, max_attempts=1)
        _stage_smoke_script(client, "/Shared/smoke_conflict.py", "print(1)\n")
    assert calls == ["import:503", "get-status:404", "import:409", "get-status:FILE"]

    json_calls: list[str] = []

    def serve_bad_json(_method: str, path: str, _params: dict, req: BaseHTTPRequestHandler) -> None:
        if path == "/api/2.0/workspace/import":
            json_calls.append("import:bad-json")
            _send_bytes(req, 200, b"not-json")
            return
        json_calls.append("get-status:FILE")
        _send_bytes(req, 200, json.dumps({"object_type": "FILE"}).encode())

    with _custom_server(serve_bad_json) as host:
        client = DatabricksJobsClient(host, _TOKEN, request_timeout=0.5, max_attempts=1)
        _stage_smoke_script(client, "/Shared/smoke_bad_json.py", "print(1)\n")
    assert json_calls == ["import:bad-json", "get-status:FILE"]


def test_databricks_live_gate_missing_secrets_fails_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tests import databricks_live_gate as gate

    evidence_path = tmp_path / "evidence.json"
    artifact_dir = tmp_path / "artifacts"

    code = gate.main(
        ["--artifact-dir", str(artifact_dir), "--evidence-file", str(evidence_path)],
        env={},
    )
    captured = capsys.readouterr()
    assert code == gate.MISSING_SECRET_EXIT_CODE
    assert "DATABRICKS_HOST" in captured.err
    assert "DATABRICKS_TOKEN" in captured.err
    assert not evidence_path.exists()

    secret = "super-secret-value-not-logged"
    code = gate.main(
        ["--artifact-dir", str(artifact_dir), "--evidence-file", str(evidence_path)],
        env={"DATABRICKS_HOST": "   ", "DATABRICKS_TOKEN": secret},
    )
    captured = capsys.readouterr()
    assert code == gate.MISSING_SECRET_EXIT_CODE
    assert "DATABRICKS_HOST" in captured.err
    assert "DATABRICKS_TOKEN" not in captured.err
    assert secret not in captured.err
    assert secret not in captured.out


def test_databricks_live_gate_collects_sanitized_evidence_and_cleans_up(tmp_path: Path) -> None:
    from tests import databricks_live_gate as gate

    token = "dapiLiveGateSecret123"
    calls: list[tuple[str, str]] = []
    state = {"staged_path": "", "deleted_path": "", "run_deleted": False, "run_name": ""}

    def serve(method: str, path: str, params: dict, req: BaseHTTPRequestHandler) -> None:
        calls.append((method, path))
        if path == "/api/2.0/workspace/import":
            state["staged_path"] = params["path"]
            _send_bytes(req, 200, b"{}")
            return
        if path == "/api/2.0/workspace/get-status":
            _send_bytes(req, 200, json.dumps({"object_type": "FILE"}).encode())
            return
        if path == "/api/2.2/jobs/runs/submit":
            state["run_name"] = params["run_name"]
            _send_bytes(req, 200, json.dumps({"run_id": 777}).encode())
            return
        if path == "/api/2.2/jobs/runs/get":
            _send_bytes(
                req,
                200,
                json.dumps(
                    {
                        "run_id": 777,
                        "run_name": state["run_name"],
                        "state": {"life_cycle_state": "TERMINATED", "result_state": "SUCCESS"},
                        "tasks": [{"task_key": "spark", "run_id": 778}],
                    }
                ).encode(),
            )
            return
        if path == "/api/2.2/jobs/runs/get-output":
            _send_bytes(
                req,
                200,
                json.dumps(
                    {
                        "logs": (
                            f"echo {token}\n"
                            "dataops smoke query completed\n"
                            'DATAOPS_SPARK_METRICS={"rows": 8, "total": 28}\n'
                        )
                    }
                ).encode(),
            )
            return
        if path == "/api/2.2/jobs/runs/delete":
            state["run_deleted"] = True
            _send_bytes(req, 200, b"{}")
            return
        if path == "/api/2.0/workspace/delete":
            state["deleted_path"] = params["path"]
            _send_bytes(req, 200, b"{}")
            return
        _send_bytes(req, 404, b"{}")

    with _custom_server(serve) as host:
        artifact_dir = tmp_path / "artifacts"
        evidence_path = tmp_path / "evidence.json"
        code = gate.main(
            [
                "--workspace-root",
                "/Shared",
                "--artifact-dir",
                str(artifact_dir),
                "--evidence-file",
                str(evidence_path),
                "--poll-timeout",
                "10",
                "--poll-interval",
                "0.01",
            ],
            env={"DATABRICKS_HOST": host, "DATABRICKS_TOKEN": token},
        )
    assert code == 0
    assert state["staged_path"].startswith("/Shared/dataops_harness_smoke_")
    assert state["deleted_path"] == state["staged_path"]
    assert state["run_deleted"] is True

    raw_evidence = evidence_path.read_text(encoding="utf-8")
    assert token not in raw_evidence
    assert host not in raw_evidence
    evidence = json.loads(raw_evidence)
    assert evidence["passed"] is True
    assert evidence["metrics"] == {"rows": 8, "total": 28}
    assert evidence["teardown_completed"] is True
    assert evidence["script_deleted"] is True
    assert evidence["cleanup_errors"] == []
    assert evidence["timings"]["total_seconds"] is not None

    smoke_log = (artifact_dir / "smoke.log").read_text(encoding="utf-8")
    assert token not in smoke_log
    assert "[REDACTED]" in smoke_log
    assert "dataops smoke query completed" in smoke_log
    assert json.loads((artifact_dir / "metrics.json").read_text(encoding="utf-8")) == {
        "rows": 8,
        "total": 28,
    }


def test_databricks_live_gate_cleans_up_on_ambiguous_stage_and_fails_closed_on_cleanup_error(
    tmp_path: Path,
) -> None:
    from tests import databricks_live_gate as gate

    delete_calls: list[str] = []

    def serve(_method: str, path: str, params: dict, req: BaseHTTPRequestHandler) -> None:
        if path == "/api/2.0/workspace/import":
            _send_bytes(req, 403, json.dumps({"message": "permission denied"}).encode())
            return
        if path == "/api/2.0/workspace/delete":
            delete_calls.append(params["path"])
            _send_bytes(req, 500, json.dumps({"message": "cleanup failed"}).encode())
            return
        _send_bytes(req, 404, b"{}")

    with _custom_server(serve) as host:
        evidence = gate.run_gate(
            host=host,
            token="dapiStageFailToken",
            artifact_dir=tmp_path / "artifacts",
            evidence_file=tmp_path / "evidence.json",
            poll_timeout=5.0,
            poll_interval=0.01,
        )
    assert len(delete_calls) == 3
    assert evidence["passed"] is False
    assert evidence["script_deleted"] is False
    assert evidence["error"] is not None
    assert len(evidence["cleanup_errors"]) == 1
    assert "dapiStageFailToken" not in json.dumps(evidence)


def test_databricks_live_gate_script_runs_without_pythonpath(tmp_path: Path) -> None:
    import os
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parent.parent
    clean_env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"PYTHONPATH", "DATABRICKS_HOST", "DATABRICKS_TOKEN"}
    }
    proc = subprocess.run(
        [
            sys.executable,
            "tests/databricks_live_gate.py",
            "--artifact-dir",
            str(tmp_path / "artifacts"),
            "--evidence-file",
            str(tmp_path / "evidence.json"),
        ],
        cwd=repo_root,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "DATABRICKS_HOST" in proc.stderr
    assert "DATABRICKS_TOKEN" in proc.stderr
    assert "ModuleNotFoundError" not in proc.stderr
