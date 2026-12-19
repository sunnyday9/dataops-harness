from __future__ import annotations

import json
import time
from collections import Counter, deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from urllib.parse import parse_qs, urlsplit

import pytest

from src.adapters.databricks_spark import DatabricksJobsClient, DatabricksSparkBackend
from src.adapters.remote_spark import (
    RemoteSparkBackend,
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
