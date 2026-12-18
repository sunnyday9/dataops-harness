from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

import pytest
from pydantic import ValidationError

from benchmarks.remote_spark_probe import run_probe
from src.adapters.base import AffectedSubgraph, LineageNode
from src.adapters.remote_spark import (
    FakeRemoteSparkBackend,
    FakeRemoteSparkScenario,
    RemoteSparkBackend,
    RemoteSparkJobHandle,
    RemoteSparkJobRequest,
    RemoteSparkJobState,
    RemoteSparkJobStatus,
    RemoteSparkShadowBackend,
    RemoteSparkTransportError,
    remote_spark_job_name,
)
from src.adapters.shadow_backend import ShadowBackend
from src.core.project import discover_project
from src.core.rca import ShadowVerificationResult
from src.core.shadow_verifier import ShadowOverlayVerifier
from src.core.worktree import RunWorktreeManager

_SAFE_JOB_NAME_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")


def _init_git_repo(repo_dir: Path, message: str = "baseline") -> str:
    subprocess.run(["git", "init", "-b", "main"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.name", "test"], cwd=repo_dir, check=True, capture_output=True
    )
    subprocess.run(
        ["git", "config", "user.email", "t@e.com"], cwd=repo_dir, check=True, capture_output=True
    )
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", message], cwd=repo_dir, check=True, capture_output=True)
    return subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _create_remote_spark_repo(tmp_path: Path, *, with_dbt_test: bool = False) -> Path:
    repo = tmp_path / "remote_spark_repo"
    (repo / "spark_jobs").mkdir(parents=True)
    (repo / "dataops-harness.yaml").write_text(
        "version: 1\nspark_jobs_dir: spark_jobs\nlakehouse_dir: lakehouse\n",
        encoding="utf-8",
    )
    (repo / "spark_jobs" / "trivial_shadow.py").write_text(
        "print('v1')\n",
        encoding="utf-8",
    )
    for script_name, marker in (
        ("build_silver_orders.py", "orders"),
        ("build_silver_users.py", "users"),
        ("build_silver_exchange_rates.py", "rates"),
    ):
        (repo / "spark_jobs" / script_name).write_text(
            f"print('{marker} v1')\n",
            encoding="utf-8",
        )
    if with_dbt_test:
        dbt_dir = repo / "dbt_project"
        (dbt_dir / "models").mkdir(parents=True)
        (dbt_dir / "tests").mkdir(parents=True)
        (dbt_dir / "dbt_project.yml").write_text(
            'name: remote_app\nversion: "1.0.0"\nconfig-version: 2\n'
            'profile: remote_app\nmodel-paths: ["models"]\ntest-paths: ["tests"]\n',
            encoding="utf-8",
        )
        (dbt_dir / "tests" / "assert_positive.sql").write_text(
            "select 1 where 1 = 0\n",
            encoding="utf-8",
        )
    _init_git_repo(repo)
    return repo


def _worktree_with_patch(
    repo: Path,
    runs_dir: Path,
    run_id: str,
    content: str = "print('v2 fixed')\n",
) -> Path:
    wt = RunWorktreeManager.create(repo, runs_dir, run_id)
    (wt / "spark_jobs" / "trivial_shadow.py").write_text(content, encoding="utf-8")
    return wt


def _events_for(fake: FakeRemoteSparkBackend, job_name: str) -> list[str]:
    return [event.split(":", 1)[0] for event in fake.events if event.endswith(f":{job_name}")]


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += max(seconds, 0.001)


class _LineageStub:
    def __init__(self, nodes: dict[str, LineageNode]) -> None:
        self._nodes = nodes

    def all_nodes(self) -> dict[str, LineageNode]:
        return dict(self._nodes)

    def ordered_spark_jobs(self, jobs: list[str]) -> list[str]:
        return list(jobs)


def _base_request_payload() -> dict[str, object]:
    return {
        "run_id": "Run/47:Weird ID",
        "job_path": "spark_jobs/trivial_shadow.py",
        "script_sha256": "a" * 64,
        "args": ["--raw-dir", "/raw", "--output-dir", "/shadow/silver"],
        "raw_dir": "/raw",
        "silver_read_dir": "/prod/silver",
        "silver_output_dir": "/shadow/silver",
        "metadata": {"b": 2, "a": 1},
    }


def test_remote_spark_protocol_models_and_deterministic_naming() -> None:
    fake = FakeRemoteSparkBackend()
    assert isinstance(fake, RemoteSparkBackend)
    payload = _base_request_payload()
    request_one = RemoteSparkJobRequest(**payload)
    request_two = RemoteSparkJobRequest(
        **{
            **payload,
            "metadata": {"a": 1, "b": 2},
        }
    )
    assert request_one.payload_hash == request_two.payload_hash
    assert request_one.job_name == request_two.job_name
    assert request_one.job_name == remote_spark_job_name(
        request_one.run_id,
        request_one.payload_hash,
    )
    assert request_one.job_name.startswith("dsh-")
    assert len(request_one.job_name) <= 63
    assert _SAFE_JOB_NAME_RE.fullmatch(request_one.job_name)

    request_timeout = RemoteSparkJobRequest(**{**payload, "timeout_seconds": 9.0})
    assert request_timeout.payload_hash == request_one.payload_hash
    assert request_timeout.job_name == request_one.job_name

    request_other_run = RemoteSparkJobRequest(**{**payload, "run_id": "run-48"})
    assert request_other_run.payload_hash != request_one.payload_hash
    assert request_other_run.job_name != request_one.job_name

    request_other_script = RemoteSparkJobRequest(**{**payload, "script_sha256": "b" * 64})
    request_other_args = RemoteSparkJobRequest(**{**payload, "args": ["--raw-dir", "/raw"]})
    assert request_other_script.job_name != request_one.job_name
    assert request_other_args.job_name != request_one.job_name

    request_windows = RemoteSparkJobRequest(
        **{
            **payload,
            "job_path": "spark_jobs\\trivial_shadow.py",
            "args": ["--raw-dir", "C:\\raw", "--output-dir", "C:\\shadow\\silver"],
            "raw_dir": "C:\\raw",
            "silver_read_dir": "C:\\prod\\silver",
            "silver_output_dir": "C:\\shadow\\silver",
        }
    )
    request_posix = RemoteSparkJobRequest(
        **{
            **payload,
            "job_path": "spark_jobs/trivial_shadow.py",
            "args": ["--raw-dir", "C:/raw", "--output-dir", "C:/shadow/silver"],
            "raw_dir": "C:/raw",
            "silver_read_dir": "C:/prod/silver",
            "silver_output_dir": "C:/shadow/silver",
        }
    )
    assert request_windows.payload_hash == request_posix.payload_hash
    assert request_windows.job_name == request_posix.job_name

    long_run = RemoteSparkJobRequest(**{**payload, "run_id": "RUN/测试 " * 20})
    assert len(long_run.job_name) <= 63
    assert _SAFE_JOB_NAME_RE.fullmatch(long_run.job_name)

    with pytest.raises(ValueError):
        remote_spark_job_name("run-1", "not-a-hex-hash")
    with pytest.raises(ValueError):
        remote_spark_job_name("run-1", "a" * 11)

    with pytest.raises(ValidationError):
        RemoteSparkJobHandle(
            job_name="Bad_Name",
            job_id="fake",
            run_id="run-1",
            payload_hash="a" * 64,
        )


def test_fake_remote_spark_transport_lifecycle_duplicate_and_cancel() -> None:
    fake = FakeRemoteSparkBackend(
        scenarios={
            "spark_jobs/slow.py": FakeRemoteSparkScenario(
                polls_until_terminal=3,
                logs="slow log\n",
                metrics={"num_tasks": 3},
            )
        }
    )
    request = RemoteSparkJobRequest(
        run_id="run-direct-1",
        job_path="spark_jobs/slow.py",
        script_sha256="a" * 64,
    )
    handle = fake.submit(request)
    duplicate = fake.submit(request)
    assert duplicate == handle
    assert fake.created_jobs == 1
    assert fake.duplicate_submit_count == 1
    initial = fake.job_status(handle.job_name)
    assert initial is not None and initial.state is RemoteSparkJobState.PENDING
    assert fake.active_jobs == [handle.job_name]
    assert fake.poll(handle).state is RemoteSparkJobState.RUNNING
    assert fake.poll(handle).state is RemoteSparkJobState.RUNNING
    assert fake.poll(handle).state is RemoteSparkJobState.SUCCEEDED
    assert fake.poll(handle).state is RemoteSparkJobState.SUCCEEDED
    assert fake.fetch_logs(handle) == "slow log\n"
    assert fake.fetch_metrics(handle) == {"num_tasks": 3}
    assert fake.active_jobs == []
    assert fake.outstanding_jobs == [handle.job_name]
    fake.teardown(handle)
    fake.teardown(handle)
    assert fake.outstanding_jobs == []
    assert _events_for(fake, handle.job_name) == [
        "submit",
        "submit_duplicate",
        "poll",
        "poll",
        "poll",
        "poll",
        "fetch_logs",
        "fetch_metrics",
        "teardown",
        "teardown_missing",
    ]

    cancel_fake = FakeRemoteSparkBackend(
        scenarios={"spark_jobs/slow.py": FakeRemoteSparkScenario(polls_until_terminal=None)}
    )
    cancel_request = RemoteSparkJobRequest(
        run_id="run-direct-cancel",
        job_path="spark_jobs/slow.py",
        script_sha256="a" * 64,
    )
    cancel_handle = cancel_fake.submit(cancel_request)
    assert cancel_fake.poll(cancel_handle).state is RemoteSparkJobState.RUNNING
    cancelled = cancel_fake.cancel(cancel_handle, reason="operator stop")
    assert cancelled.state is RemoteSparkJobState.CANCELLED
    assert cancelled.error == "operator stop"
    assert cancel_fake.active_jobs == []
    assert cancel_fake.outstanding_jobs == [cancel_handle.job_name]
    cancel_fake.teardown(cancel_handle)
    assert cancel_fake.outstanding_jobs == []
    assert _events_for(cancel_fake, cancel_handle.job_name) == [
        "submit",
        "poll",
        "cancel",
        "teardown",
    ]
    with pytest.raises(RemoteSparkTransportError):
        cancel_fake.poll(cancel_handle)


def test_remote_spark_shadow_backend_request_building_and_determinism(tmp_path: Path) -> None:
    repo = _create_remote_spark_repo(tmp_path)
    project = discover_project(repo)
    backend = RemoteSparkShadowBackend(
        project,
        transport=FakeRemoteSparkBackend(),
        poll_interval_seconds=0.0,
    )
    assert isinstance(backend, ShadowBackend)
    assert backend.backend_name == "remote_spark"
    runs_dir = tmp_path / "runs"
    wt = _worktree_with_patch(repo, runs_dir, "run-remote-req")
    ctx = backend.prepare_shadow("run-remote-req", wt, runs_dir)
    request_one = backend.build_request(ctx, "spark_jobs/trivial_shadow.py")
    request_two = backend.build_request(ctx, "spark_jobs/trivial_shadow.py")
    assert request_one == request_two
    assert request_one.job_name == request_two.job_name
    script_path = wt / "spark_jobs" / "trivial_shadow.py"
    assert request_one.script_sha256 == hashlib.sha256(script_path.read_bytes()).hexdigest()
    assert "--raw-dir" in request_one.args
    assert "--output-dir" in request_one.args
    assert "--silver-read-dir" not in request_one.args
    assert request_one.silver_read_dir == str(backend.prod_paths.prod_silver_dir)
    assert request_one.silver_output_dir == str(ctx.shadow_silver_dir)

    script_path.write_text("print('v3 changed again')\n", encoding="utf-8")
    changed_request = backend.build_request(ctx, "spark_jobs/trivial_shadow.py")
    assert changed_request.script_sha256 != request_one.script_sha256
    assert changed_request.job_name != request_one.job_name

    ctx_two = backend.prepare_shadow("run-remote-req-2", wt, runs_dir)
    other_run_request = backend.build_request(ctx_two, "spark_jobs/trivial_shadow.py")
    assert other_run_request.job_name != changed_request.job_name


def test_remote_spark_request_building_honors_lineage_silver_reads(tmp_path: Path) -> None:
    repo = _create_remote_spark_repo(tmp_path)
    project = discover_project(repo)
    lineage = _LineageStub(
        {
            "silver_orders": LineageNode(
                name="silver_orders",
                engine="spark",
                layer="silver",
                file_path="spark_jobs/build_silver_orders.py",
                upstream=["silver_users", "silver_exchange_rates"],
            ),
            "silver_users": LineageNode(
                name="silver_users",
                engine="spark",
                layer="silver",
                file_path="spark_jobs/build_silver_users.py",
                upstream=["raw_users"],
            ),
            "silver_exchange_rates": LineageNode(
                name="silver_exchange_rates",
                engine="spark",
                layer="silver",
                file_path="spark_jobs/build_silver_exchange_rates.py",
                upstream=["raw_exchange_rates"],
            ),
        }
    )
    backend = RemoteSparkShadowBackend(
        project,
        transport=FakeRemoteSparkBackend(),
        lineage_adapter=lineage,
        poll_interval_seconds=0.0,
    )
    runs_dir = tmp_path / "runs"
    wt = RunWorktreeManager.create(repo, runs_dir, "run-remote-lineage")
    (wt / "spark_jobs" / "build_silver_orders.py").write_text(
        "print('orders v2')\n",
        encoding="utf-8",
    )
    ctx = backend.prepare_shadow("run-remote-lineage", wt, runs_dir)
    assert ctx.shadow_silver_dir is not None

    prod_request = backend.build_request(ctx, "spark_jobs/build_silver_orders.py")
    assert prod_request.silver_read_dir == str(backend.prod_paths.prod_silver_dir)
    assert prod_request.args[-2:] == [
        "--silver-read-dir",
        str(backend.prod_paths.prod_silver_dir),
    ]

    shadow_users = ctx.shadow_silver_dir / "silver_users"
    shadow_users.mkdir(parents=True)
    prod_rates = backend.prod_paths.prod_silver_dir / "silver_exchange_rates"
    prod_rates.mkdir(parents=True)
    ctx.silver_overrides["silver_users"] = shadow_users

    shadow_request = backend.build_request(ctx, "spark_jobs/build_silver_orders.py")
    assert shadow_request.silver_read_dir == str(ctx.shadow_silver_dir)
    assert shadow_request.args[-2:] == [
        "--silver-read-dir",
        str(ctx.shadow_silver_dir),
    ]
    linked_rates = ctx.shadow_silver_dir / "silver_exchange_rates"
    assert linked_rates.exists()
    assert linked_rates.resolve() == prod_rates.resolve()

    users_request = backend.build_request(ctx, "spark_jobs/build_silver_users.py")
    assert "--silver-read-dir" not in users_request.args

    class WritingTransport(FakeRemoteSparkBackend):
        def __init__(self) -> None:
            super().__init__()
            self.requests: list[RemoteSparkJobRequest] = []

        def submit(self, request: RemoteSparkJobRequest) -> RemoteSparkJobHandle:
            handle = super().submit(request)
            self.requests.append(request)
            table = Path(request.job_path).stem.removeprefix("build_")
            (Path(request.silver_output_dir) / table).mkdir()
            return handle

    transport = WritingTransport()
    backend = RemoteSparkShadowBackend(
        project, transport=transport, lineage_adapter=lineage, poll_interval_seconds=0.0
    )
    ctx = backend.prepare_shadow("run-remote-ordered", wt, runs_dir)
    jobs = ["spark_jobs/build_silver_users.py", "spark_jobs/build_silver_orders.py"]
    result = backend.execute_subset(
        ctx,
        changed_files=jobs,
        affected=AffectedSubgraph(
            changed_paths=jobs, spark_jobs=jobs, dbt_models=[], affected_assets=[]
        ),
    )
    assert result.passed
    assert set(result.silver_overrides) == {"silver_users", "silver_orders"}
    users_request, orders_request = transport.requests
    assert users_request.silver_read_dir == str(backend.prod_paths.prod_silver_dir)
    assert orders_request.silver_read_dir == str(ctx.shadow_silver_dir)
    assert transport.outstanding_jobs == []
    backend.teardown(ctx)


def test_shadow_verifier_remote_spark_success_logs_metrics_oracle_and_teardown(
    tmp_path: Path,
) -> None:
    repo = _create_remote_spark_repo(tmp_path, with_dbt_test=True)
    project = discover_project(repo)
    scenario = FakeRemoteSparkScenario(
        polls_until_terminal=1,
        logs="remote spark shard logs\nstage=1 ok\n",
        metrics={"num_tasks": 4, "failed_tasks": 0, "duration_ms": 12.5},
    )
    fake = FakeRemoteSparkBackend(default_scenario=scenario)
    backend = RemoteSparkShadowBackend(
        project,
        transport=fake,
        poll_interval_seconds=0.0,
    )
    runs_dir = tmp_path / "runs"
    wt = _worktree_with_patch(repo, runs_dir, "run-remote-ok")
    verifier = ShadowOverlayVerifier(
        repo,
        runs_dir,
        project=project,
        backend=backend,
    )
    res = verifier.verify("run-remote-ok", wt)
    assert res.passed is True, res.failure_reasons
    assert res.backend_name == "remote_spark"
    assert res.oracle_verdict is not None
    assert res.oracle_verdict.passed is True
    assert res.oracle_verdict.oracle_name == "default_integrity"
    assert len(res.spark_runs) == 1
    run = res.spark_runs[0]
    assert run["state"] == "succeeded"
    assert run["returncode"] == 0
    assert run["logs"] == "remote spark shard logs\nstage=1 ok\n"
    assert run["stdout"] == run["logs"]
    assert run["metrics"] == {"num_tasks": 4, "failed_tasks": 0, "duration_ms": 12.5}
    assert run["timed_out"] is False
    assert run["cancelled"] is False
    assert run["job_name"].startswith("dsh-")
    assert len(run["job_name"]) <= 63
    assert _SAFE_JOB_NAME_RE.fullmatch(run["job_name"])
    artifact_paths = run["artifact_paths"]
    assert set(artifact_paths) == {"logs", "metrics", "evidence"}
    for path_str in artifact_paths.values():
        assert Path(path_str).is_file()
    assert Path(artifact_paths["logs"]).read_text(encoding="utf-8") == run["logs"]
    assert json.loads(Path(artifact_paths["metrics"]).read_text(encoding="utf-8")) == run["metrics"]
    evidence = json.loads(Path(artifact_paths["evidence"]).read_text(encoding="utf-8"))
    assert evidence["request"]["job_path"] == "spark_jobs/trivial_shadow.py"
    assert evidence["artifacts"]["logs"] == run["logs"]
    assert evidence["artifacts"]["metrics"] == run["metrics"]
    summaries = res.shadow_metadata["remote_spark_jobs"]
    assert len(summaries) == 1
    assert summaries[0]["metrics"] == run["metrics"]
    assert summaries[0]["evidence_path"] == artifact_paths["evidence"]
    assert not (runs_dir / "run-remote-ok" / "shadow").exists()
    assert Path(res.shadow_metadata["remote_spark_evidence_dir"]).is_dir()
    assert fake.active_jobs == []
    assert fake.outstanding_jobs == []
    assert _events_for(fake, run["job_name"]) == [
        "submit",
        "poll",
        "fetch_logs",
        "fetch_metrics",
        "teardown",
    ]


def test_shadow_verifier_maps_remote_failures_and_transport_errors(tmp_path: Path) -> None:
    repo = _create_remote_spark_repo(tmp_path)
    project = discover_project(repo)
    runs_dir = tmp_path / "runs"

    def run_case(
        run_id: str,
        scenario: FakeRemoteSparkScenario,
    ) -> tuple[ShadowVerificationResult, FakeRemoteSparkBackend, dict[str, object]]:
        fake = FakeRemoteSparkBackend(default_scenario=scenario)
        backend = RemoteSparkShadowBackend(
            project,
            transport=fake,
            poll_interval_seconds=0.0,
        )
        wt = _worktree_with_patch(repo, runs_dir, run_id)
        res = ShadowOverlayVerifier(
            repo,
            runs_dir,
            project=project,
            backend=backend,
        ).verify(run_id, wt)
        assert fake.active_jobs == []
        assert fake.outstanding_jobs == []
        assert res.oracle_verdict is None
        assert len(res.spark_runs) == 1
        return res, fake, res.spark_runs[0]

    failed_res, failed_fake, failed_run = run_case(
        "run-remote-fail",
        FakeRemoteSparkScenario(
            final_state=RemoteSparkJobState.FAILED,
            exit_code=2,
            error="executor lost",
            logs="partial failure log\n",
            metrics={"failed_tasks": 2, "num_tasks": 4},
        ),
    )
    assert failed_res.passed is False
    assert any("failed (rc=2): executor lost" in reason for reason in failed_res.failure_reasons)
    assert failed_run["state"] == "failed"
    assert failed_run["returncode"] == 2
    assert failed_run["logs"] == "partial failure log\n"
    assert failed_run["metrics"] == {"failed_tasks": 2, "num_tasks": 4}
    assert _events_for(failed_fake, str(failed_run["job_name"])) == [
        "submit",
        "poll",
        "fetch_logs",
        "fetch_metrics",
        "teardown",
    ]

    submit_res, submit_fake, submit_run = run_case(
        "run-remote-submit-err",
        FakeRemoteSparkScenario(fail_submit="submit endpoint unavailable"),
    )
    assert submit_res.passed is False
    assert any(
        "submit failed: submit endpoint unavailable" in reason
        for reason in submit_res.failure_reasons
    )
    assert submit_run["state"] == "failed"
    assert submit_run["job_id"] == ""
    assert _events_for(submit_fake, str(submit_run["job_name"])) == ["submit_failed"]

    poll_res, poll_fake, poll_run = run_case(
        "run-remote-poll-err",
        FakeRemoteSparkScenario(
            polls_until_terminal=None,
            poll_error_at=2,
            poll_error_message="poll connection reset",
            logs="partial poll log\n",
            metrics={"num_tasks": 1},
        ),
    )
    assert poll_res.passed is False
    assert any(
        "poll failed: poll connection reset" in reason for reason in poll_res.failure_reasons
    )
    assert _events_for(poll_fake, str(poll_run["job_name"])) == [
        "submit",
        "poll",
        "poll",
        "cancel",
        "fetch_logs",
        "fetch_metrics",
        "teardown",
    ]

    logs_res, logs_fake, logs_run = run_case(
        "run-remote-log-err",
        FakeRemoteSparkScenario(logs_error="log store unavailable"),
    )
    assert logs_res.passed is False
    assert any(
        "log fetch failed: log store unavailable" in reason for reason in logs_res.failure_reasons
    )
    assert logs_run["state"] == "succeeded"
    assert _events_for(logs_fake, str(logs_run["job_name"])) == [
        "submit",
        "poll",
        "fetch_logs",
        "fetch_metrics",
        "teardown",
    ]

    teardown_res, teardown_fake, teardown_run = run_case(
        "run-remote-teardown-err",
        FakeRemoteSparkScenario(teardown_failures=1),
    )
    assert teardown_res.passed is False
    assert any("teardown failed" in reason for reason in teardown_res.failure_reasons)
    assert _events_for(teardown_fake, str(teardown_run["job_name"])) == [
        "submit",
        "poll",
        "fetch_logs",
        "fetch_metrics",
        "teardown",
        "cancel",
        "fetch_logs",
        "fetch_metrics",
        "teardown",
    ]


def test_shadow_verifier_remote_timeout_cancels_tears_down_and_keeps_evidence(
    tmp_path: Path,
) -> None:
    repo = _create_remote_spark_repo(tmp_path)
    project = discover_project(repo)
    clock = _FakeClock()
    fake = FakeRemoteSparkBackend(
        default_scenario=FakeRemoteSparkScenario(
            polls_until_terminal=None,
            logs="partial timeout log\n",
            metrics={"num_tasks": 1},
        )
    )
    backend = RemoteSparkShadowBackend(
        project,
        transport=fake,
        poll_interval_seconds=0.01,
        job_timeout_seconds=0.03,
        max_polls=100,
        clock=clock,
        sleep=clock.sleep,
    )
    runs_dir = tmp_path / "runs"
    wt = _worktree_with_patch(repo, runs_dir, "run-remote-timeout")
    verifier = ShadowOverlayVerifier(
        repo,
        runs_dir,
        project=project,
        backend=backend,
    )
    res = verifier.verify("run-remote-timeout", wt)
    assert res.passed is False
    assert any("timed out" in reason for reason in res.failure_reasons)
    assert res.oracle_verdict is None
    run = res.spark_runs[0]
    assert run["state"] == "timed_out"
    assert run["timed_out"] is True
    assert run["cancelled"] is True
    assert run["logs"] == "partial timeout log\n"
    assert run["metrics"] == {"num_tasks": 1}
    assert run["polls"] >= 2
    job_name = str(run["job_name"])
    events = _events_for(fake, job_name)
    assert events[0] == "submit"
    assert events.count("poll") >= 2
    cancel_index = events.index("cancel")
    logs_index = events.index("fetch_logs")
    metrics_index = events.index("fetch_metrics")
    teardown_index = events.index("teardown")
    assert cancel_index < logs_index < metrics_index < teardown_index
    assert fake.active_jobs == []
    assert fake.outstanding_jobs == []
    assert not (runs_dir / "run-remote-timeout" / "shadow").exists()
    evidence_path = Path(run["artifact_paths"]["evidence"])
    assert evidence_path.is_file()
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    assert evidence["timed_out"] is True
    assert evidence["artifacts"]["logs"] == "partial timeout log\n"


def test_shadow_verifier_marks_poll_returning_after_deadline_as_timeout(tmp_path: Path) -> None:
    repo = _create_remote_spark_repo(tmp_path)
    project = discover_project(repo)
    clock = _FakeClock()

    class SlowPollTransport(FakeRemoteSparkBackend):
        def poll(self, handle: RemoteSparkJobHandle) -> RemoteSparkJobStatus:
            clock.sleep(0.04)
            return super().poll(handle)

    transport = SlowPollTransport()
    backend = RemoteSparkShadowBackend(
        project,
        transport=transport,
        job_timeout_seconds=0.03,
        clock=clock,
        sleep=clock.sleep,
    )
    runs_dir = tmp_path / "runs"
    run_id = "run-remote-late-poll"
    wt = _worktree_with_patch(repo, runs_dir, run_id)
    result = ShadowOverlayVerifier(repo, runs_dir, project=project, backend=backend).verify(
        run_id, wt
    )

    assert not result.passed
    assert result.spark_runs[0]["state"] == "timed_out"
    assert result.spark_runs[0]["returncode"] != 0
    assert not result.spark_runs[0]["cancelled"]
    assert result.oracle_verdict is None
    assert transport.outstanding_jobs == []


def test_remote_spark_cancel_run_leaves_no_active_jobs_and_records_evidence(
    tmp_path: Path,
) -> None:
    repo = _create_remote_spark_repo(tmp_path)
    project = discover_project(repo)
    fake = FakeRemoteSparkBackend(
        default_scenario=FakeRemoteSparkScenario(polls_until_terminal=None)
    )
    backend = RemoteSparkShadowBackend(
        project,
        transport=fake,
        poll_interval_seconds=0.0,
    )
    runs_dir = tmp_path / "runs"
    wt = _worktree_with_patch(repo, runs_dir, "run-remote-cancel")
    ctx = backend.prepare_shadow("run-remote-cancel", wt, runs_dir)
    request = backend.build_request(ctx, "spark_jobs/trivial_shadow.py")
    handle = backend.submit_job(ctx, request)
    duplicate = backend.submit_job(ctx, request)
    assert duplicate == handle
    assert fake.created_jobs == 1
    assert fake.active_jobs == [handle.job_name]
    statuses = backend.cancel_run(ctx, reason="operator_cancel")
    assert len(statuses) == 1
    assert statuses[0].state is RemoteSparkJobState.CANCELLED
    assert statuses[0].error == "operator_cancel"
    assert fake.active_jobs == []
    assert fake.outstanding_jobs == []
    assert _events_for(fake, handle.job_name) == [
        "submit",
        "submit_duplicate",
        "cancel",
        "fetch_logs",
        "fetch_metrics",
        "teardown",
    ]
    evidence_dir = Path(str(ctx.metadata["remote_spark_evidence_dir"]))
    cancellations_path = evidence_dir / "cancellations.json"
    assert cancellations_path.is_file()
    cancellations = json.loads(cancellations_path.read_text(encoding="utf-8"))
    assert cancellations[0]["job_name"] == handle.job_name
    assert cancellations[0]["reason"] == "operator_cancel"
    assert cancellations[0]["status"]["state"] == "cancelled"
    assert Path(cancellations[0]["logs_path"]).read_text(encoding="utf-8") == (
        "fake remote spark job completed\n"
    )
    assert json.loads(
        Path(cancellations[0]["metrics_path"]).read_text(encoding="utf-8")
    ) == {"num_tasks": 1, "failed_tasks": 0, "duration_ms": 1.0}
    backend.teardown(ctx)
    assert not ctx.shadow_root.exists()
    assert cancellations_path.is_file()


def test_shadow_verifier_maps_default_integrity_oracle_failure_with_remote_success(
    tmp_path: Path,
) -> None:
    repo = _create_remote_spark_repo(tmp_path, with_dbt_test=True)
    project = discover_project(repo)
    fake = FakeRemoteSparkBackend(
        default_scenario=FakeRemoteSparkScenario(
            polls_until_terminal=1,
            logs="oracle-fail run log\n",
            metrics={"num_tasks": 2},
        )
    )
    backend = RemoteSparkShadowBackend(
        project,
        transport=fake,
        poll_interval_seconds=0.0,
    )
    runs_dir = tmp_path / "runs"
    wt = _worktree_with_patch(repo, runs_dir, "run-remote-oracle-fail")
    (wt / "dbt_project" / "tests" / "assert_positive.sql").unlink()
    res = ShadowOverlayVerifier(
        repo,
        runs_dir,
        project=project,
        backend=backend,
    ).verify("run-remote-oracle-fail", wt)
    assert res.passed is False
    assert res.oracle_verdict is not None
    assert res.oracle_verdict.passed is False
    assert any("Singular dbt test deleted or emptied" in reason for reason in res.failure_reasons)
    assert res.spark_runs[0]["state"] == "succeeded"
    assert res.spark_runs[0]["logs"] == "oracle-fail run log\n"
    assert fake.active_jobs == []
    assert fake.outstanding_jobs == []


def test_fake_remote_spark_submit_poll_probe_100_cycles_under_2s(
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = run_probe(cycles=100, threshold_seconds=2.0)
    print(json.dumps(result, sort_keys=True))
    captured = capsys.readouterr()
    assert result["cycles"] == 100
    assert result["successes"] == 100
    assert result["elapsed_seconds"] < 2.0
    assert result["passed"] is True
    assert result["outstanding_jobs_after_cleanup"] == 0
    assert "elapsed_seconds" in captured.out
