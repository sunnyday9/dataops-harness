"""Run the Databricks Free Edition live smoke gate and emit sanitized evidence."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adapters.databricks_spark import (
    DatabricksJobsClient,
    DatabricksJobsError,
    DatabricksSparkBackend,
)
from src.adapters.remote_spark import (
    RemoteSparkJobRequest,
    RemoteSparkJobState,
    RemoteSparkTransportError,
)
from tests.test_databricks_spark_live import (
    _CREDENTIALS,
    _EXPECTED,
    _SOURCE,
    _stage_smoke_script,
)

MISSING_SECRET_EXIT_CODE = 2
DEFAULT_WORKSPACE_ROOT = "/Shared"
DEFAULT_POLL_TIMEOUT_SECONDS = 360.0
MAX_POLL_TIMEOUT_SECONDS = 1500.0
DEFAULT_CANCEL_TIMEOUT_SECONDS = 60.0
DEFAULT_POLL_INTERVAL_SECONDS = 2.0


def _validate_positive_finite(value: float, label: str, *, maximum: float | None = None) -> float:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be positive and finite.")
    if maximum is not None and value > maximum:
        raise ValueError(f"{label} must not exceed {maximum:g} seconds.")
    return value


def require_credentials(env: Mapping[str, str]) -> tuple[str, str]:
    """Fail closed when Databricks credentials are absent, naming only missing keys."""
    missing = [key for key in _CREDENTIALS if not env.get(key, "").strip()]
    if missing:
        joined = ", ".join(missing)
        raise SystemExit(
            f"Missing required Databricks secrets: {joined}. "
            "Configure both repository secrets before running the Databricks live gate."
        )
    return env["DATABRICKS_HOST"].strip(), env["DATABRICKS_TOKEN"].strip()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _safe_redact(client: DatabricksJobsClient | None, text: str) -> str:
    return client.redact(text) if client is not None else text


def run_gate(
    *,
    host: str,
    token: str,
    workspace_root: str = DEFAULT_WORKSPACE_ROOT,
    artifact_dir: Path,
    evidence_file: Path,
    poll_timeout: float = DEFAULT_POLL_TIMEOUT_SECONDS,
    cancel_timeout: float = DEFAULT_CANCEL_TIMEOUT_SECONDS,
    poll_interval: float = DEFAULT_POLL_INTERVAL_SECONDS,
    source: str = _SOURCE,
    expected_metrics: dict[str, Any] = _EXPECTED,
) -> dict[str, Any]:
    """Execute one serverless smoke run, store sanitized artifacts, and always tear down."""
    poll_timeout = _validate_positive_finite(
        poll_timeout, "poll_timeout", maximum=MAX_POLL_TIMEOUT_SECONDS
    )
    cancel_timeout = _validate_positive_finite(cancel_timeout, "cancel_timeout")
    poll_interval = _validate_positive_finite(poll_interval, "poll_interval")

    cleaned_root = workspace_root.rstrip("/")
    if not cleaned_root:
        raise ValueError("Databricks workspace_root must name a non-root directory.")

    client = DatabricksJobsClient(host, token)
    backend = DatabricksSparkBackend(
        client,
        workspace_root=cleaned_root,
        cancel_timeout=cancel_timeout,
        poll_interval=poll_interval,
    )
    nonce = uuid4().hex
    run_id = f"smoke-{nonce}"
    script_name = f"dataops_harness_smoke_{nonce}.py"
    script_path = f"{cleaned_root}/{script_name}"
    handle = None
    logs = ""
    metrics: dict[str, Any] | None = None
    metrics_raw: str | None = None
    state = "not_started"
    status_message = ""
    error_message = ""
    cleanup_errors: list[str] = []
    teardown_completed = False
    script_deleted = False
    timings: dict[str, float | None] = {
        "stage_seconds": None,
        "submit_to_terminal_seconds": None,
        "teardown_seconds": None,
        "script_delete_seconds": None,
        "total_seconds": None,
    }

    started = time.monotonic()
    try:
        try:
            stage_started = time.monotonic()
            _stage_smoke_script(client, script_path, source)
            timings["stage_seconds"] = round(time.monotonic() - stage_started, 3)

            submit_started = time.monotonic()
            handle = backend.submit(
                RemoteSparkJobRequest(
                    run_id=run_id,
                    job_path=script_name,
                    timeout_seconds=min(300, max(1, math.ceil(poll_timeout))),
                )
            )
            deadline = time.monotonic() + poll_timeout
            while True:
                status = backend.poll(handle)
                state = status.state.value
                status_message = client.redact(status.message or "")
                if status.is_terminal:
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Databricks smoke did not reach terminal state in {poll_timeout:g} s."
                    )
                time.sleep(min(poll_interval, max(0.0, deadline - time.monotonic())))
            timings["submit_to_terminal_seconds"] = round(time.monotonic() - submit_started, 3)

            logs = client.redact(backend.fetch_logs(handle))
            if status.state is not RemoteSparkJobState.SUCCEEDED:
                raise RuntimeError(
                    f"Databricks smoke ended in {status.state.value}: {status_message}"
                )
            if "dataops smoke query completed" not in logs:
                raise RuntimeError("Databricks smoke query log marker is missing.")
            metrics = backend.fetch_metrics(handle)
            metrics_raw = backend.fetch_metrics_raw(handle)
            if metrics != expected_metrics:
                raise RuntimeError("Databricks smoke query returned unexpected metrics.")
        except (
            DatabricksJobsError,
            RemoteSparkTransportError,
            RuntimeError,
            TimeoutError,
            ValueError,
            OSError,
        ) as exc:
            error_message = _safe_redact(client, f"{type(exc).__name__}: {exc}")
        finally:
            if handle is not None:
                teardown_started = time.monotonic()
                try:
                    backend.teardown(handle)
                    teardown_completed = True
                except (
                    DatabricksJobsError,
                    RemoteSparkTransportError,
                    RuntimeError,
                    TimeoutError,
                    ValueError,
                    OSError,
                ) as exc:
                    cleanup_errors.append(
                        _safe_redact(client, f"teardown failed: {type(exc).__name__}: {exc}")
                    )
                finally:
                    timings["teardown_seconds"] = round(time.monotonic() - teardown_started, 3)
            else:
                teardown_completed = True

            delete_started = time.monotonic()
            try:
                client.request(
                    "POST",
                    "/api/2.0/workspace/delete",
                    body={"path": script_path, "recursive": False},
                    allow_missing=True,
                )
                script_deleted = True
            except (
                DatabricksJobsError,
                RemoteSparkTransportError,
                RuntimeError,
                TimeoutError,
                ValueError,
                OSError,
            ) as exc:
                cleanup_errors.append(
                    _safe_redact(client, f"script delete failed: {type(exc).__name__}: {exc}")
                )
            finally:
                timings["script_delete_seconds"] = round(time.monotonic() - delete_started, 3)
    finally:
        timings["total_seconds"] = round(time.monotonic() - started, 3)

    artifact_dir.mkdir(parents=True, exist_ok=True)
    if logs:
        (artifact_dir / "smoke.log").write_text(logs, encoding="utf-8")
    if metrics_raw is not None:
        (artifact_dir / "metrics.json").write_text(client.redact(metrics_raw), encoding="utf-8")
    elif metrics is not None:
        (artifact_dir / "metrics.json").write_text(
            client.redact(json.dumps(metrics, sort_keys=True)), encoding="utf-8"
        )

    passed = (
        not error_message
        and not cleanup_errors
        and state == RemoteSparkJobState.SUCCEEDED.value
        and metrics == expected_metrics
        and teardown_completed
        and script_deleted
    )
    evidence: dict[str, Any] = {
        "passed": passed,
        "provider": "databricks",
        "workspace_root": cleaned_root,
        "run_id": run_id,
        "script_name": script_name,
        "state": state,
        "status_message": status_message,
        "metrics": metrics,
        "expected_metrics": expected_metrics,
        "timings": timings,
        "teardown_completed": teardown_completed,
        "script_deleted": script_deleted,
        "cleanup_errors": cleanup_errors,
        "error": error_message or None,
    }
    _write_json(evidence_file, evidence)
    return evidence


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-root", default=DEFAULT_WORKSPACE_ROOT)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--evidence-file", type=Path, required=True)
    parser.add_argument("--poll-timeout", type=float, default=DEFAULT_POLL_TIMEOUT_SECONDS)
    parser.add_argument("--cancel-timeout", type=float, default=DEFAULT_CANCEL_TIMEOUT_SECONDS)
    parser.add_argument("--poll-interval", type=float, default=DEFAULT_POLL_INTERVAL_SECONDS)
    return parser


def main(argv: Sequence[str] | None = None, *, env: Mapping[str, str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    effective_env = os.environ if env is None else env
    try:
        host, token = require_credentials(effective_env)
    except SystemExit as exc:
        print(str(exc), file=sys.stderr)
        return MISSING_SECRET_EXIT_CODE

    evidence = run_gate(
        host=host,
        token=token,
        workspace_root=args.workspace_root,
        artifact_dir=args.artifact_dir,
        evidence_file=args.evidence_file,
        poll_timeout=args.poll_timeout,
        cancel_timeout=args.cancel_timeout,
        poll_interval=args.poll_interval,
    )
    print(
        f"Databricks live gate passed={evidence['passed']} state={evidence['state']} "
        f"timings={json.dumps(evidence['timings'], sort_keys=True)}"
    )
    if not evidence["passed"]:
        details = evidence["error"] or "; ".join(evidence["cleanup_errors"]) or "unknown failure"
        print(f"Databricks live gate failed: {details}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
