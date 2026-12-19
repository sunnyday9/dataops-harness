from __future__ import annotations

import hashlib
import json
import re
import shutil
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.adapters._shadow_models import ShadowContext, ShadowExecutionResult
from src.adapters.base import AffectedSubgraph, DataDiffSummary

if TYPE_CHECKING:
    from src.adapters.base import LineageAdapterBase
    from src.core.project import ResolvedProject

REMOTE_SPARK_JOB_NAME_PREFIX = "dsh"
REMOTE_SPARK_MAX_JOB_NAME_LEN = 63
_PAYLOAD_HASH_LEN = 12
_PROVIDER_SAFE_JOB_NAME_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")


class RemoteSparkTransportError(RuntimeError):
    """Raised when a remote Spark transport operation fails."""


class RemoteSparkJobState(str, Enum):
    """Explicit lifecycle states for a remote Spark job."""

    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"

    @property
    def is_terminal(self) -> bool:
        return self in _TERMINAL_JOB_STATES


_TERMINAL_JOB_STATES = frozenset(
    {
        RemoteSparkJobState.SUCCEEDED,
        RemoteSparkJobState.FAILED,
        RemoteSparkJobState.CANCELLED,
        RemoteSparkJobState.TIMED_OUT,
    }
)


def canonical_payload_hash(payload: Mapping[str, Any]) -> str:
    """Return a stable SHA-256 hex digest of a canonical JSON payload."""
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def remote_spark_job_name(
    run_id: str,
    payload_hash: str,
    *,
    prefix: str = REMOTE_SPARK_JOB_NAME_PREFIX,
) -> str:
    """Build a provider-safe deterministic job name from `run_id` and payload hash."""
    normalized_prefix = re.sub(r"[^a-z0-9]+", "-", prefix.lower()).strip("-") or "dsh"
    normalized_hash = payload_hash.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{12,}", normalized_hash):
        raise ValueError("payload_hash must contain at least 12 hexadecimal characters.")
    hash_part = normalized_hash[:_PAYLOAD_HASH_LEN]
    safe_run = re.sub(r"[^a-z0-9]+", "-", run_id.lower()).strip("-") or "run"
    suffix = f"-{hash_part}"
    max_run = REMOTE_SPARK_MAX_JOB_NAME_LEN - len(normalized_prefix) - 1 - len(suffix)
    if max_run < 1:
        raise ValueError(f"Job name prefix {prefix!r} is too long for provider-safe names.")
    safe_run = safe_run[:max_run].rstrip("-") or "run"
    name = f"{normalized_prefix}-{safe_run}{suffix}"
    if not _PROVIDER_SAFE_JOB_NAME_RE.fullmatch(name):
        raise ValueError(f"Unable to derive a provider-safe remote Spark job name from {run_id!r}.")
    return name


class RemoteSparkJobRequest(BaseModel):
    """Provider-neutral specification for one isolated remote Spark job."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(min_length=1)
    job_path: str = Field(min_length=1)
    script_sha256: str = ""
    args: list[str] = Field(default_factory=list)
    raw_dir: str = ""
    silver_read_dir: str | None = None
    silver_output_dir: str = ""
    timeout_seconds: float = Field(default=120.0, gt=0.0, allow_inf_nan=False)
    metadata: dict[str, Any] = Field(default_factory=dict)
    name_prefix: str = Field(default=REMOTE_SPARK_JOB_NAME_PREFIX, min_length=1)

    def canonical_payload(self) -> dict[str, Any]:
        """Return the deterministic identity payload used for job naming."""
        return {
            "run_id": self.run_id,
            "job_path": self.job_path.replace("\\", "/"),
            "script_sha256": self.script_sha256,
            "args": [arg.replace("\\", "/") for arg in self.args],
            "raw_dir": self.raw_dir.replace("\\", "/"),
            "silver_read_dir": (
                self.silver_read_dir.replace("\\", "/") if self.silver_read_dir else None
            ),
            "silver_output_dir": self.silver_output_dir.replace("\\", "/"),
            "metadata": self.metadata,
            "name_prefix": self.name_prefix,
        }

    @property
    def payload_hash(self) -> str:
        return canonical_payload_hash(self.canonical_payload())

    @property
    def job_name(self) -> str:
        return remote_spark_job_name(
            self.run_id,
            self.payload_hash,
            prefix=self.name_prefix,
        )


class RemoteSparkJobHandle(BaseModel):
    """Provider handle returned after a remote Spark job submission."""

    model_config = ConfigDict(extra="forbid")

    job_name: str = Field(min_length=1)
    job_id: str = ""
    run_id: str = Field(min_length=1)
    payload_hash: str = Field(min_length=1)
    provider: str = "remote_spark"

    @field_validator("job_name")
    @classmethod
    def _validate_job_name(cls, value: str) -> str:
        if len(value) > REMOTE_SPARK_MAX_JOB_NAME_LEN or not _PROVIDER_SAFE_JOB_NAME_RE.fullmatch(
            value
        ):
            raise ValueError(
                "job_name must be a lowercase DNS-label-safe identifier of at most 63 characters."
            )
        return value


class RemoteSparkJobStatus(BaseModel):
    """Point-in-time state reported by polling or cancelling a remote Spark job."""

    model_config = ConfigDict(extra="forbid")

    state: RemoteSparkJobState
    message: str = ""
    exit_code: int | None = None
    error: str | None = None
    duration_ms: float | None = None

    @property
    def is_terminal(self) -> bool:
        return self.state.is_terminal


class RemoteSparkArtifacts(BaseModel):
    """Logs, structured metrics, and durable file references collected for a remote job."""

    model_config = ConfigDict(extra="forbid")

    logs: str = ""
    metrics: dict[str, Any] = Field(default_factory=dict)
    metrics_raw: str | None = Field(default=None, exclude=True)
    files: dict[str, str] = Field(default_factory=dict)


class RemoteSparkTerminalResult(BaseModel):
    """Collected outcome of one remote Spark job owned by the shadow lifecycle."""

    model_config = ConfigDict(extra="forbid")

    request: RemoteSparkJobRequest
    handle: RemoteSparkJobHandle
    status: RemoteSparkJobStatus
    artifacts: RemoteSparkArtifacts = Field(default_factory=RemoteSparkArtifacts)
    timed_out: bool = False
    cancelled: bool = False
    failure_reasons: list[str] = Field(default_factory=list)
    polls: int = 0
    duration_ms: float = 0.0

    @property
    def succeeded(self) -> bool:
        return (
            self.status.state is RemoteSparkJobState.SUCCEEDED
            and not self.timed_out
            and not self.cancelled
            and not self.failure_reasons
        )

    def to_spark_run(self) -> dict[str, Any]:
        """Return a `ShadowExecutionResult.spark_runs` compatible evidence record."""
        state = self.status
        returncode = 0 if self.succeeded else (state.exit_code or 1)
        return {
            "job_name": self.handle.job_name,
            "job_id": self.handle.job_id,
            "run_id": self.handle.run_id,
            "payload_hash": self.handle.payload_hash,
            "job_path": self.request.job_path,
            "state": state.state.value,
            "message": state.message,
            "error": state.error,
            "returncode": returncode,
            "exit_code": state.exit_code,
            "duration_ms": self.duration_ms,
            "polls": self.polls,
            "timed_out": self.timed_out,
            "cancelled": self.cancelled,
            "stdout": self.artifacts.logs,
            "stderr": state.error or "",
            "logs": self.artifacts.logs,
            "metrics": dict(self.artifacts.metrics),
            "artifact_paths": dict(self.artifacts.files),
            "failure_reasons": list(self.failure_reasons),
        }


@runtime_checkable
class RemoteSparkBackend(Protocol):
    """Provider-neutral remote Spark transport contract for shadow jobs."""

    def submit(self, request: RemoteSparkJobRequest) -> RemoteSparkJobHandle:
        """Submit `request` and return a handle for the remote job."""
        ...

    def poll(self, handle: RemoteSparkJobHandle) -> RemoteSparkJobStatus:
        """Return the current remote job status."""
        ...

    def fetch_logs(self, handle: RemoteSparkJobHandle) -> str:
        """Fetch job logs before remote resources are torn down."""
        ...

    def fetch_metrics(self, handle: RemoteSparkJobHandle) -> dict[str, Any]:
        """Fetch structured Spark metrics before remote resources are torn down."""
        ...

    def cancel(self, handle: RemoteSparkJobHandle, *, reason: str = "") -> RemoteSparkJobStatus:
        """Cancel an active remote job and return the resulting status."""
        ...

    def teardown(self, handle: RemoteSparkJobHandle) -> None:
        """Idempotently remove all remote resources owned by `handle`."""
        ...


class FakeRemoteSparkScenario(BaseModel):
    """Deterministic behavior for one fake remote Spark job."""

    model_config = ConfigDict(extra="forbid")

    final_state: RemoteSparkJobState = RemoteSparkJobState.SUCCEEDED
    polls_until_terminal: int | None = 1
    exit_code: int | None = None
    error: str | None = None
    logs: str = "fake remote spark job completed\n"
    metrics: dict[str, Any] = Field(
        default_factory=lambda: {"num_tasks": 1, "failed_tasks": 0, "duration_ms": 1.0}
    )
    fail_submit: str | None = None
    poll_error_at: int | None = None
    poll_error_message: str = "fake remote Spark poll failed"
    logs_error: str | None = None
    metrics_error: str | None = None
    cancel_error: str | None = None
    teardown_failures: int = 0

    @field_validator("polls_until_terminal")
    @classmethod
    def _validate_polls_until_terminal(cls, value: int | None) -> int | None:
        if value is not None and value < 1:
            raise ValueError("polls_until_terminal must be >= 1 or None.")
        return value

    @field_validator("poll_error_at")
    @classmethod
    def _validate_poll_error_at(cls, value: int | None) -> int | None:
        if value is not None and value < 1:
            raise ValueError("poll_error_at must be >= 1 or None.")
        return value

    @field_validator("teardown_failures")
    @classmethod
    def _validate_teardown_failures(cls, value: int) -> int:
        if value < 0:
            raise ValueError("teardown_failures must be >= 0.")
        return value


@dataclass
class _FakeRemoteJob:
    request: RemoteSparkJobRequest
    handle: RemoteSparkJobHandle
    scenario: FakeRemoteSparkScenario
    status: RemoteSparkJobStatus
    poll_calls: int = 0
    cancel_calls: int = 0
    teardown_calls: int = 0
    teardown_failures_remaining: int = 0


class FakeRemoteSparkBackend:
    """In-memory deterministic `RemoteSparkBackend` transport for tests and probes."""

    provider_name: str = "fake"

    def __init__(
        self,
        *,
        scenarios: Mapping[str, FakeRemoteSparkScenario | Mapping[str, Any]] | None = None,
        default_scenario: FakeRemoteSparkScenario | None = None,
    ) -> None:
        self._scenarios: dict[str, FakeRemoteSparkScenario] = {}
        for key, scenario in (scenarios or {}).items():
            if isinstance(scenario, FakeRemoteSparkScenario):
                self._scenarios[key] = scenario
            else:
                self._scenarios[key] = FakeRemoteSparkScenario.model_validate(scenario)
        self._default_scenario = default_scenario or FakeRemoteSparkScenario()
        self._jobs: dict[str, _FakeRemoteJob] = {}
        self.events: list[str] = []
        self.submit_calls = 0
        self.created_jobs = 0
        self.duplicate_submit_count = 0

    def _scenario_for(self, request: RemoteSparkJobRequest) -> FakeRemoteSparkScenario:
        normalized = request.job_path.replace("\\", "/")
        if normalized in self._scenarios:
            return self._scenarios[normalized]
        basename = Path(normalized).name
        if basename in self._scenarios:
            return self._scenarios[basename]
        return self._default_scenario

    def _require_job(self, handle: RemoteSparkJobHandle) -> _FakeRemoteJob:
        job = self._jobs.get(handle.job_name)
        if job is None or job.handle.job_id != handle.job_id:
            raise RemoteSparkTransportError(
                f"Unknown or torn down fake remote Spark job: {handle.job_name}"
            )
        return job

    def submit(self, request: RemoteSparkJobRequest) -> RemoteSparkJobHandle:
        self.submit_calls += 1
        job_name = request.job_name
        scenario = self._scenario_for(request)
        existing = self._jobs.get(job_name)
        if existing is not None:
            self.duplicate_submit_count += 1
            self.events.append(f"submit_duplicate:{job_name}")
            return existing.handle
        if scenario.fail_submit is not None:
            self.events.append(f"submit_failed:{job_name}")
            raise RemoteSparkTransportError(scenario.fail_submit)
        handle = RemoteSparkJobHandle(
            job_name=job_name,
            job_id=f"fake-{job_name}",
            run_id=request.run_id,
            payload_hash=request.payload_hash,
            provider=self.provider_name,
        )
        job = _FakeRemoteJob(
            request=request,
            handle=handle,
            scenario=scenario,
            status=RemoteSparkJobStatus(state=RemoteSparkJobState.PENDING),
            teardown_failures_remaining=scenario.teardown_failures,
        )
        self._jobs[job_name] = job
        self.created_jobs += 1
        self.events.append(f"submit:{job_name}")
        return handle

    def poll(self, handle: RemoteSparkJobHandle) -> RemoteSparkJobStatus:
        job = self._require_job(handle)
        job.poll_calls += 1
        self.events.append(f"poll:{handle.job_name}")
        scenario = job.scenario
        if scenario.poll_error_at is not None and job.poll_calls == scenario.poll_error_at:
            raise RemoteSparkTransportError(scenario.poll_error_message)
        if job.status.is_terminal:
            return job.status
        threshold = scenario.polls_until_terminal
        if threshold is not None and job.poll_calls >= threshold:
            job.status = self._terminal_status(scenario)
            return job.status
        if job.status.state is RemoteSparkJobState.PENDING:
            job.status = RemoteSparkJobStatus(
                state=RemoteSparkJobState.RUNNING,
                message="remote Spark job running",
            )
        return job.status

    @staticmethod
    def _terminal_status(scenario: FakeRemoteSparkScenario) -> RemoteSparkJobStatus:
        duration = scenario.metrics.get("duration_ms")
        duration_ms = (
            float(duration)
            if isinstance(duration, (int, float)) and not isinstance(duration, bool)
            else 1.0
        )
        if scenario.final_state is RemoteSparkJobState.SUCCEEDED:
            return RemoteSparkJobStatus(
                state=RemoteSparkJobState.SUCCEEDED,
                message="remote Spark job succeeded",
                exit_code=0 if scenario.exit_code is None else scenario.exit_code,
                duration_ms=duration_ms,
            )
        if scenario.final_state is RemoteSparkJobState.FAILED:
            return RemoteSparkJobStatus(
                state=RemoteSparkJobState.FAILED,
                message="remote Spark job failed",
                exit_code=1 if scenario.exit_code is None else scenario.exit_code,
                error=scenario.error or "fake remote Spark job failed",
                duration_ms=duration_ms,
            )
        return RemoteSparkJobStatus(
            state=scenario.final_state,
            message=scenario.error or f"remote Spark job {scenario.final_state.value}",
            exit_code=scenario.exit_code,
            error=scenario.error,
            duration_ms=duration_ms,
        )

    def fetch_logs(self, handle: RemoteSparkJobHandle) -> str:
        job = self._require_job(handle)
        self.events.append(f"fetch_logs:{handle.job_name}")
        if job.scenario.logs_error is not None:
            raise RemoteSparkTransportError(job.scenario.logs_error)
        return job.scenario.logs

    def fetch_metrics(self, handle: RemoteSparkJobHandle) -> dict[str, Any]:
        job = self._require_job(handle)
        self.events.append(f"fetch_metrics:{handle.job_name}")
        if job.scenario.metrics_error is not None:
            raise RemoteSparkTransportError(job.scenario.metrics_error)
        return dict(job.scenario.metrics)

    def cancel(self, handle: RemoteSparkJobHandle, *, reason: str = "") -> RemoteSparkJobStatus:
        job = self._require_job(handle)
        job.cancel_calls += 1
        self.events.append(f"cancel:{handle.job_name}")
        if job.scenario.cancel_error is not None:
            raise RemoteSparkTransportError(job.scenario.cancel_error)
        if job.status.is_terminal:
            return job.status
        message = reason or "cancelled"
        job.status = RemoteSparkJobStatus(
            state=RemoteSparkJobState.CANCELLED,
            message=message,
            exit_code=143,
            error=message,
        )
        return job.status

    def teardown(self, handle: RemoteSparkJobHandle) -> None:
        job = self._jobs.get(handle.job_name)
        if job is None or job.handle.job_id != handle.job_id:
            self.events.append(f"teardown_missing:{handle.job_name}")
            return
        job.teardown_calls += 1
        self.events.append(f"teardown:{handle.job_name}")
        if job.teardown_failures_remaining > 0:
            job.teardown_failures_remaining -= 1
            raise RemoteSparkTransportError("fake remote Spark teardown failed")
        self._jobs.pop(handle.job_name, None)

    @property
    def active_jobs(self) -> list[str]:
        return sorted(name for name, job in self._jobs.items() if not job.status.is_terminal)

    @property
    def outstanding_jobs(self) -> list[str]:
        return sorted(self._jobs)

    def job_status(self, job_name: str) -> RemoteSparkJobStatus | None:
        job = self._jobs.get(job_name)
        return job.status if job is not None else None

    def job_snapshot(self, job_name: str) -> dict[str, Any] | None:
        job = self._jobs.get(job_name)
        if job is None:
            return None
        return {
            "job_name": job.handle.job_name,
            "job_id": job.handle.job_id,
            "state": job.status.state.value,
            "poll_calls": job.poll_calls,
            "cancel_calls": job.cancel_calls,
            "teardown_calls": job.teardown_calls,
            "request": job.request.model_dump(mode="json"),
            "status": job.status.model_dump(mode="json"),
        }


def _run_tracking_key(ctx: ShadowContext) -> str:
    return f"{ctx.run_id}:{ctx.shadow_root.resolve()}"


class RemoteSparkShadowBackend:
    """`ShadowBackend` implementation that owns remote Spark job lifecycles."""

    backend_name: str = "remote_spark"
    preserve_artifacts: bool = False

    def __init__(
        self,
        project: ResolvedProject,
        *,
        transport: RemoteSparkBackend,
        lineage_adapter: LineageAdapterBase | None = None,
        poll_interval_seconds: float = 0.25,
        job_timeout_seconds: float = 120.0,
        max_polls: int = 2000,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        name_prefix: str = REMOTE_SPARK_JOB_NAME_PREFIX,
    ) -> None:
        if poll_interval_seconds < 0:
            raise ValueError("poll_interval_seconds must be non-negative.")
        if job_timeout_seconds <= 0:
            raise ValueError("job_timeout_seconds must be positive.")
        if max_polls < 1:
            raise ValueError("max_polls must be at least 1.")
        from src.adapters.shadow_backend import SparkSubprocessBackend

        self.project = project
        self.transport = transport
        self.lineage_adapter = lineage_adapter
        self.poll_interval_seconds = poll_interval_seconds
        self.job_timeout_seconds = job_timeout_seconds
        self.max_polls = max_polls
        self.name_prefix = name_prefix
        self._clock = clock
        self._sleep = sleep
        self._spark_contract = SparkSubprocessBackend(project, lineage_adapter=lineage_adapter)
        self.prod_paths = self._spark_contract.prod_paths
        self._jobs_lock = threading.RLock()
        self._handles_by_run: dict[str, dict[str, RemoteSparkJobHandle]] = {}

    def prepare_shadow(self, run_id: str, worktree_dir: Path, runs_dir: Path) -> ShadowContext:
        if not run_id or run_id in {".", ".."} or any(char in run_id for char in "/\\:"):
            raise ValueError("Run ID must be a single directory name.")
        run_root = runs_dir.resolve() / run_id
        shadow_root = run_root / "shadow"
        evidence_dir = run_root / "remote_spark"
        if any(path.is_symlink() for path in (run_root, shadow_root, evidence_dir)):
            raise ValueError("Remote Spark shadow and evidence paths must not be symlinks.")
        if shadow_root.exists():
            shutil.rmtree(shadow_root)
        shadow_silver_dir = shadow_root / "silver"
        shadow_events_dir = shadow_root / "spark_events"
        shadow_silver_dir.mkdir(parents=True, exist_ok=True)
        shadow_events_dir.mkdir(parents=True, exist_ok=True)
        evidence_dir.mkdir(parents=True, exist_ok=True)
        return ShadowContext(
            run_id=run_id,
            backend_name=self.backend_name,
            worktree_dir=worktree_dir.resolve(),
            shadow_root=shadow_root,
            shadow_silver_dir=shadow_silver_dir,
            spark_events_dir=shadow_events_dir,
            metadata={
                "prod_silver_dir": str(self.prod_paths.prod_silver_dir),
                "remote_spark_transport": type(self.transport).__name__,
                "remote_spark_evidence_dir": str(evidence_dir),
            },
        )

    def _job_lineage_tables(self, normalized_job: str) -> tuple[list[str], list[str]]:
        if self.lineage_adapter is None:
            return [], []
        from src.adapters.shadow_backend import _all_nodes_from, _lookup_node_ci

        all_nodes = _all_nodes_from(self.lineage_adapter)
        produced_tables: list[str] = []
        for name, node in all_nodes.items():
            if node.engine != "spark" or not node.file_path:
                continue
            norm_fp = node.file_path.replace("\\", "/").lstrip("./")
            if norm_fp == normalized_job:
                produced_tables.append(name)
        produced_lower = {table.lower() for table in produced_tables}
        upstream_spark_tables: list[str] = []
        seen_ups_lower: set[str] = set()
        for table in produced_tables:
            node = _lookup_node_ci(all_nodes, table)
            if node is None:
                continue
            for upstream in node.upstream:
                up_node = _lookup_node_ci(all_nodes, upstream)
                if (
                    up_node is not None
                    and up_node.engine == "spark"
                    and up_node.name.lower() not in produced_lower
                    and up_node.name.lower() not in seen_ups_lower
                ):
                    upstream_spark_tables.append(up_node.name)
                    seen_ups_lower.add(up_node.name.lower())
        return produced_tables, upstream_spark_tables

    def _prepare_silver_read_dir(
        self,
        ctx: ShadowContext,
        normalized_job: str,
    ) -> tuple[list[str], Path]:
        _, upstream_spark_tables = self._job_lineage_tables(normalized_job)
        prod_silver = self.prod_paths.prod_silver_dir
        if not upstream_spark_tables or ctx.shadow_silver_dir is None:
            return upstream_spark_tables, prod_silver
        overrides_lower = {k.lower(): v for k, v in ctx.silver_overrides.items()}
        has_shadow_upstream = any(up.lower() in overrides_lower for up in upstream_spark_tables)
        if not has_shadow_upstream:
            return upstream_spark_tables, prod_silver
        from src.adapters.shadow_backend import _find_dir_ci

        ctx.shadow_silver_dir.mkdir(parents=True, exist_ok=True)
        for up in upstream_spark_tables:
            if up.lower() in overrides_lower:
                continue
            prod_up = _find_dir_ci(prod_silver, up)
            if prod_up is not None and _find_dir_ci(ctx.shadow_silver_dir, up) is None:
                tgt_up = ctx.shadow_silver_dir / prod_up.name
                try:
                    tgt_up.symlink_to(prod_up)
                except OSError:
                    shutil.copytree(prod_up, tgt_up, dirs_exist_ok=True)
        return upstream_spark_tables, ctx.shadow_silver_dir

    def build_request(
        self,
        ctx: ShadowContext,
        job_path: str,
        *,
        args: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> RemoteSparkJobRequest:
        normalized_job = job_path.replace("\\", "/").lstrip("./")
        script_path = ctx.worktree_dir / normalized_job
        script_sha256 = (
            hashlib.sha256(script_path.read_bytes()).hexdigest() if script_path.is_file() else ""
        )
        raw_dir = str(self.prod_paths.raw_dir)
        upstream_spark_tables, silver_read_path = self._prepare_silver_read_dir(ctx, normalized_job)
        silver_read_dir = str(silver_read_path)
        silver_output_dir = str(ctx.shadow_silver_dir or (ctx.shadow_root / "silver"))
        if args is None:
            job_args = ["--raw-dir", raw_dir, "--output-dir", silver_output_dir]
            if upstream_spark_tables:
                job_args.extend(["--silver-read-dir", silver_read_dir])
        else:
            job_args = list(args)
        return RemoteSparkJobRequest(
            run_id=ctx.run_id,
            job_path=normalized_job,
            script_sha256=script_sha256,
            args=job_args,
            raw_dir=raw_dir,
            silver_read_dir=silver_read_dir,
            silver_output_dir=silver_output_dir,
            timeout_seconds=self.job_timeout_seconds,
            metadata=dict(metadata or {}),
            name_prefix=self.name_prefix,
        )

    def submit_job(
        self, ctx: ShadowContext, request: RemoteSparkJobRequest
    ) -> RemoteSparkJobHandle:
        handle = self.transport.submit(request)
        if handle.job_name != request.job_name:
            cleanup_note = ""
            try:
                self.transport.teardown(handle)
            except Exception as exc:  # noqa: BLE001
                cleanup_note = f" (cleanup also failed: {exc})"
            raise RemoteSparkTransportError(
                f"Transport returned job {handle.job_name!r} for request {request.job_name!r}."
                f"{cleanup_note}"
            )
        key = _run_tracking_key(ctx)
        with self._jobs_lock:
            self._handles_by_run.setdefault(key, {})[handle.job_name] = handle
        return handle

    def _mark_torn_down(self, ctx: ShadowContext, job_name: str) -> None:
        key = _run_tracking_key(ctx)
        with self._jobs_lock:
            handles = self._handles_by_run.get(key)
            if not handles:
                return
            handles.pop(job_name, None)
            if not handles:
                self._handles_by_run.pop(key, None)

    def _evidence_dir(self, ctx: ShadowContext) -> Path:
        configured = ctx.metadata.get("remote_spark_evidence_dir")
        if isinstance(configured, str) and configured:
            return Path(configured)
        return ctx.shadow_root.parent / "remote_spark"

    def _fetch_raw_metrics(self, handle: RemoteSparkJobHandle) -> str | None:
        cached = getattr(self.transport, "metrics_raw_from_last_fetch", None)
        if callable(cached):
            raw = cached(handle)
            if raw is not None:
                if not isinstance(raw, str):
                    raise RemoteSparkTransportError(
                        f"Remote Spark transport returned non-text raw metrics for "
                        f"{handle.job_name!r}."
                    )
                return raw
        fetcher = getattr(self.transport, "fetch_metrics_raw", None)
        if not callable(fetcher):
            return None
        raw = fetcher(handle)
        if not isinstance(raw, str):
            raise RemoteSparkTransportError(
                f"Remote Spark transport returned non-text raw metrics for {handle.job_name!r}."
            )
        return raw

    def cancel_run(
        self,
        ctx: ShadowContext,
        *,
        reason: str = "cancelled",
    ) -> list[RemoteSparkJobStatus]:
        key = _run_tracking_key(ctx)
        with self._jobs_lock:
            handles = list(self._handles_by_run.get(key, {}).values())
        statuses: list[RemoteSparkJobStatus] = []
        records: list[dict[str, Any]] = []
        for handle in handles:
            status: RemoteSparkJobStatus | None = None
            cancel_error: str | None = None
            logs: str | None = None
            metrics: dict[str, Any] | None = None
            metrics_raw: str | None = None
            logs_error: str | None = None
            metrics_error: str | None = None
            teardown_error: str | None = None
            try:
                status = self.transport.cancel(handle, reason=reason)
            except Exception as exc:  # noqa: BLE001
                cancel_error = str(exc)
            try:
                fetched_logs = self.transport.fetch_logs(handle)
                logs = fetched_logs if fetched_logs else None
            except Exception as exc:  # noqa: BLE001
                logs_error = str(exc)
            try:
                fetched_metrics = dict(self.transport.fetch_metrics(handle) or {})
                fetched_metrics_raw = self._fetch_raw_metrics(handle)
            except Exception as exc:  # noqa: BLE001
                metrics_error = str(exc)
            else:
                metrics = fetched_metrics
                metrics_raw = fetched_metrics_raw
            try:
                self.transport.teardown(handle)
            except Exception as exc:  # noqa: BLE001
                teardown_error = str(exc)
            else:
                self._mark_torn_down(ctx, handle.job_name)
            artifact_paths = self._write_cancel_artifacts(
                ctx,
                handle,
                logs,
                metrics,
                metrics_raw,
            )
            if status is not None:
                statuses.append(status)
            records.append(
                {
                    "job_name": handle.job_name,
                    "job_id": handle.job_id,
                    "reason": reason,
                    "status": status.model_dump(mode="json") if status is not None else None,
                    "cancel_error": cancel_error,
                    "logs_error": logs_error,
                    "metrics_error": metrics_error,
                    "teardown_error": teardown_error,
                    **artifact_paths,
                }
            )
        if records:
            self._append_cancellation_evidence(ctx, records)
        return statuses

    def _write_cancel_artifacts(
        self,
        ctx: ShadowContext,
        handle: RemoteSparkJobHandle,
        logs: str | None,
        metrics: dict[str, Any] | None,
        metrics_raw: str | None = None,
    ) -> dict[str, str]:
        artifacts: dict[str, str] = {}
        if logs is None and metrics is None:
            return artifacts
        evidence_dir = self._evidence_dir(ctx)
        evidence_dir.mkdir(parents=True, exist_ok=True)
        if logs is not None:
            log_path = evidence_dir / f"{handle.job_name}.log"
            log_path.write_bytes(logs.encode("utf-8"))
            artifacts["logs_path"] = str(log_path)
        if metrics is not None:
            metrics_path = evidence_dir / f"{handle.job_name}.metrics.json"
            if metrics_raw is not None:
                metrics_path.write_bytes(metrics_raw.encode("utf-8"))
            else:
                metrics_path.write_text(
                    json.dumps(metrics, indent=2, sort_keys=True, default=str),
                    encoding="utf-8",
                )
            artifacts["metrics_path"] = str(metrics_path)
        return artifacts

    def _append_cancellation_evidence(
        self,
        ctx: ShadowContext,
        records: list[dict[str, Any]],
    ) -> None:
        evidence_dir = self._evidence_dir(ctx)
        evidence_dir.mkdir(parents=True, exist_ok=True)
        path = evidence_dir / "cancellations.json"
        existing: list[dict[str, Any]] = []
        if path.is_file():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                loaded = []
            if isinstance(loaded, list):
                existing = loaded
        existing.extend(records)
        path.write_text(
            json.dumps(existing, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def _write_result_evidence(
        self,
        ctx: ShadowContext,
        result: RemoteSparkTerminalResult,
    ) -> RemoteSparkTerminalResult:
        evidence_dir = self._evidence_dir(ctx)
        evidence_dir.mkdir(parents=True, exist_ok=True)
        job_name = result.handle.job_name
        log_path = evidence_dir / f"{job_name}.log"
        metrics_path = evidence_dir / f"{job_name}.metrics.json"
        evidence_path = evidence_dir / f"{job_name}.json"
        log_path.write_bytes(result.artifacts.logs.encode("utf-8"))
        if result.artifacts.metrics_raw is not None:
            metrics_path.write_bytes(result.artifacts.metrics_raw.encode("utf-8"))
        else:
            metrics_path.write_text(
                json.dumps(result.artifacts.metrics, indent=2, sort_keys=True, default=str),
                encoding="utf-8",
            )
        result.artifacts.files = {
            "logs": str(log_path),
            "metrics": str(metrics_path),
            "evidence": str(evidence_path),
        }
        evidence_path.write_text(
            json.dumps(result.model_dump(mode="json"), indent=2, sort_keys=True, default=str),
            encoding="utf-8",
        )
        return result

    def _run_remote_job(
        self,
        ctx: ShadowContext,
        request: RemoteSparkJobRequest,
    ) -> RemoteSparkTerminalResult:
        started_at = self._clock()
        failure_reasons: list[str] = []
        handle: RemoteSparkJobHandle | None = None
        submit_error: str | None = None
        try:
            handle = self.submit_job(ctx, request)
        except Exception as exc:  # noqa: BLE001
            submit_error = str(exc)
            failure_reasons.append(
                f"Remote Spark job {request.job_name} submit failed: {submit_error}"
            )

        if handle is None:
            fallback_handle = RemoteSparkJobHandle(
                job_name=request.job_name,
                job_id="",
                run_id=request.run_id,
                payload_hash=request.payload_hash,
                provider=type(self.transport).__name__,
            )
            result = RemoteSparkTerminalResult(
                request=request,
                handle=fallback_handle,
                status=RemoteSparkJobStatus(
                    state=RemoteSparkJobState.FAILED,
                    message="remote Spark job submission failed",
                    error=submit_error,
                ),
                artifacts=RemoteSparkArtifacts(),
                failure_reasons=failure_reasons,
                polls=0,
                duration_ms=max(0.0, (self._clock() - started_at) * 1000.0),
            )
            return self._write_result_evidence(ctx, result)

        deadline = started_at + request.timeout_seconds
        polls = 0
        timed_out = False
        cancelled = False
        last_status = RemoteSparkJobStatus(state=RemoteSparkJobState.PENDING)
        poll_error: str | None = None
        poll_limit_exceeded = False
        while True:
            if self._clock() >= deadline:
                timed_out = True
                break
            polls += 1
            try:
                last_status = self.transport.poll(handle)
            except Exception as exc:  # noqa: BLE001
                poll_error = str(exc)
                last_status = RemoteSparkJobStatus(
                    state=RemoteSparkJobState.FAILED,
                    message="remote Spark poll failed",
                    error=poll_error,
                )
                break
            remaining = deadline - self._clock()
            if remaining <= 0:
                timed_out = True
                break
            if last_status.is_terminal:
                break
            if polls >= self.max_polls:
                poll_limit_exceeded = True
                break
            if self.poll_interval_seconds > 0:
                self._sleep(min(self.poll_interval_seconds, remaining))

        abort_reason: str | None = None
        if poll_error is not None:
            abort_reason = "poll_error"
            failure_reasons.append(f"Remote Spark job {handle.job_name} poll failed: {poll_error}")
        elif poll_limit_exceeded:
            timed_out = True
            abort_reason = "max_polls"
            failure_reasons.append(
                f"Remote Spark job {handle.job_name} timed out after {polls} polls "
                f"(max_polls={self.max_polls})."
            )
        elif timed_out:
            abort_reason = "timeout"
            failure_reasons.append(
                f"Remote Spark job {handle.job_name} timed out after "
                f"{request.timeout_seconds:.2f}s ({polls} polls)."
            )

        cancel_error: str | None = None
        if abort_reason is not None:
            try:
                cancel_status = self.transport.cancel(handle, reason=abort_reason)
            except Exception as exc:  # noqa: BLE001
                cancel_error = str(exc)
                failure_reasons.append(
                    f"Remote Spark job {handle.job_name} cancel failed: {cancel_error}"
                )
            else:
                cancelled = cancel_status.state is RemoteSparkJobState.CANCELLED
                if poll_error is None:
                    last_status = cancel_status
            if timed_out:
                status = RemoteSparkJobStatus(
                    state=RemoteSparkJobState.TIMED_OUT,
                    message=f"remote Spark job timed out after {request.timeout_seconds:.2f}s",
                    exit_code=last_status.exit_code,
                    error=f"cancel failed: {cancel_error}" if cancel_error else None,
                )
            else:
                status = RemoteSparkJobStatus(
                    state=RemoteSparkJobState.FAILED,
                    message="remote Spark job aborted after poll failure",
                    exit_code=last_status.exit_code,
                    error=poll_error,
                )
        else:
            status = last_status
            if status.state is RemoteSparkJobState.CANCELLED:
                cancelled = True
                failure_reasons.append(
                    f"Remote Spark job {handle.job_name} was cancelled: "
                    f"{status.error or status.message or 'cancelled'}"
                )
            elif status.state is RemoteSparkJobState.TIMED_OUT:
                timed_out = True
                failure_reasons.append(
                    f"Remote Spark job {handle.job_name} timed out: "
                    f"{status.error or status.message or 'timed out'}"
                )
            elif status.state is RemoteSparkJobState.FAILED:
                detail = status.error or status.message or "failed"
                exit_code = status.exit_code if status.exit_code is not None else 1
                failure_reasons.append(
                    f"Remote Spark job {handle.job_name} failed (rc={exit_code}): {detail}"
                )
            elif status.state is not RemoteSparkJobState.SUCCEEDED:
                failure_reasons.append(
                    f"Remote Spark job {handle.job_name} ended in unexpected state "
                    f"{status.state.value!r}."
                )

        logs = ""
        metrics: dict[str, Any] = {}
        metrics_raw: str | None = None
        try:
            logs = self.transport.fetch_logs(handle) or ""
        except Exception as exc:  # noqa: BLE001
            failure_reasons.append(f"Remote Spark job {handle.job_name} log fetch failed: {exc}")
        try:
            fetched_metrics = dict(self.transport.fetch_metrics(handle) or {})
            fetched_metrics_raw = self._fetch_raw_metrics(handle)
        except Exception as exc:  # noqa: BLE001
            failure_reasons.append(
                f"Remote Spark job {handle.job_name} metrics fetch failed: {exc}"
            )
        else:
            metrics = fetched_metrics
            metrics_raw = fetched_metrics_raw

        try:
            self.transport.teardown(handle)
        except Exception as exc:  # noqa: BLE001
            failure_reasons.append(f"Remote Spark job {handle.job_name} teardown failed: {exc}")
        else:
            self._mark_torn_down(ctx, handle.job_name)

        duration_ms = status.duration_ms
        if duration_ms is None:
            duration_ms = max(0.0, (self._clock() - started_at) * 1000.0)
        result = RemoteSparkTerminalResult(
            request=request,
            handle=handle,
            status=status,
            artifacts=RemoteSparkArtifacts(
                logs=logs,
                metrics=metrics,
                metrics_raw=metrics_raw,
            ),
            timed_out=timed_out,
            cancelled=cancelled,
            failure_reasons=failure_reasons,
            polls=polls,
            duration_ms=duration_ms,
        )
        return self._write_result_evidence(ctx, result)

    @staticmethod
    def _top_level_silver_dirs(ctx: ShadowContext) -> set[str]:
        if ctx.shadow_silver_dir is None or not ctx.shadow_silver_dir.is_dir():
            return set()
        return {
            entry.name
            for entry in ctx.shadow_silver_dir.iterdir()
            if entry.is_dir() and not entry.is_symlink()
        }

    @staticmethod
    def _sync_silver_overrides(
        ctx: ShadowContext,
        silver_overrides: dict[str, Path],
        *,
        produced_tables: list[str] | None = None,
        pre_existing_dirs: set[str] | None = None,
    ) -> None:
        if ctx.shadow_silver_dir is None or not ctx.shadow_silver_dir.is_dir():
            return
        if produced_tables:
            from src.adapters.shadow_backend import _find_dir_ci

            for table_name in produced_tables:
                written = _find_dir_ci(
                    ctx.shadow_silver_dir,
                    table_name,
                    exclude_symlinks=True,
                )
                if written is not None:
                    silver_overrides[table_name] = written
            return
        skip_dirs = pre_existing_dirs or set()
        for entry in sorted(ctx.shadow_silver_dir.iterdir()):
            if entry.is_dir() and not entry.is_symlink() and entry.name not in skip_dirs:
                silver_overrides[entry.name] = entry.resolve()

    @staticmethod
    def _summary_for_result(result: RemoteSparkTerminalResult) -> dict[str, Any]:
        return {
            "job_name": result.handle.job_name,
            "job_id": result.handle.job_id,
            "run_id": result.handle.run_id,
            "payload_hash": result.handle.payload_hash,
            "job_path": result.request.job_path,
            "state": result.status.state.value,
            "returncode": result.status.exit_code,
            "polls": result.polls,
            "timed_out": result.timed_out,
            "cancelled": result.cancelled,
            "metrics": dict(result.artifacts.metrics),
            "logs_path": result.artifacts.files.get("logs", ""),
            "metrics_path": result.artifacts.files.get("metrics", ""),
            "evidence_path": result.artifacts.files.get("evidence", ""),
            "failure_reasons": list(result.failure_reasons),
        }

    def execute_subset(
        self,
        ctx: ShadowContext,
        *,
        changed_files: list[str],
        affected: AffectedSubgraph,
        full_refresh: bool = True,
    ) -> ShadowExecutionResult:
        del full_refresh
        if ctx.shadow_silver_dir is None:
            return ShadowExecutionResult(
                failure_reasons=["RemoteSparkShadowBackend context is missing shadow_silver_dir."]
            )
        spark_jobs = self._spark_contract._resolve_spark_jobs(
            changed_files=changed_files,
            affected=affected,
        )
        if not spark_jobs:
            return ShadowExecutionResult(
                failure_reasons=["Patched files do not map to any Spark job."]
            )
        spark_runs: list[dict[str, Any]] = []
        silver_overrides: dict[str, Path] = {}
        job_summaries: list[dict[str, Any]] = []
        failure_reasons: list[str] = []
        for job_rel in spark_jobs:
            normalized_job = job_rel.replace("\\", "/").lstrip("./")
            script_path = ctx.worktree_dir / normalized_job
            if not script_path.is_file():
                failure_reasons.append(f"Affected Spark script missing: {normalized_job}")
                break
            produced_tables, _ = self._job_lineage_tables(normalized_job)
            pre_existing_dirs = self._top_level_silver_dirs(ctx)
            request = self.build_request(ctx, normalized_job)
            result = self._run_remote_job(ctx, request)
            spark_runs.append(result.to_spark_run())
            job_summaries.append(self._summary_for_result(result))
            if result.failure_reasons:
                failure_reasons.extend(result.failure_reasons)
                break
            self._sync_silver_overrides(
                ctx,
                silver_overrides,
                produced_tables=produced_tables,
                pre_existing_dirs=pre_existing_dirs,
            )
            ctx.silver_overrides.update(silver_overrides)
        ctx.metadata["remote_spark_evidence_dir"] = str(self._evidence_dir(ctx))
        ctx.metadata["remote_spark_jobs"] = job_summaries
        return ShadowExecutionResult(
            spark_runs=spark_runs,
            silver_overrides=dict(silver_overrides),
            dbt_run_ok=not failure_reasons,
            dbt_test_ok=not failure_reasons,
            failure_reasons=failure_reasons,
        )

    def diff_against_prod(self, ctx: ShadowContext) -> list[DataDiffSummary]:
        return self._spark_contract.diff_against_prod(ctx)

    def teardown(self, ctx: ShadowContext) -> None:
        self.cancel_run(ctx, reason="teardown")
        key = _run_tracking_key(ctx)
        with self._jobs_lock:
            remaining = list(self._handles_by_run.get(key, {}).values())
        for handle in remaining:
            torn_down = False
            try:
                self.transport.teardown(handle)
                torn_down = True
            except Exception as exc:  # noqa: BLE001
                ctx.metadata.setdefault("remote_spark_teardown_errors", []).append(
                    {"job_name": handle.job_name, "error": str(exc)}
                )
            if torn_down:
                self._mark_torn_down(ctx, handle.job_name)
        if ctx.shadow_root.exists():
            shutil.rmtree(ctx.shadow_root, ignore_errors=True)


__all__ = [
    "REMOTE_SPARK_JOB_NAME_PREFIX",
    "REMOTE_SPARK_MAX_JOB_NAME_LEN",
    "FakeRemoteSparkBackend",
    "FakeRemoteSparkScenario",
    "RemoteSparkArtifacts",
    "RemoteSparkBackend",
    "RemoteSparkJobHandle",
    "RemoteSparkJobRequest",
    "RemoteSparkJobState",
    "RemoteSparkJobStatus",
    "RemoteSparkShadowBackend",
    "RemoteSparkTerminalResult",
    "RemoteSparkTransportError",
    "canonical_payload_hash",
    "remote_spark_job_name",
]
