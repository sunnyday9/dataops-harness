"""Run an opt-in Spark workload on a Databricks workspace supplied through the environment."""

from __future__ import annotations

import base64
import os
import re
import time
from uuid import uuid4

import pytest

from src.adapters.databricks_spark import (
    DatabricksJobsClient,
    DatabricksJobsError,
    DatabricksSparkBackend,
)
from src.adapters.remote_spark import RemoteSparkJobRequest, RemoteSparkJobState

_CREDENTIALS = ("DATABRICKS_HOST", "DATABRICKS_TOKEN")
_EXPECTED = {"rows": 8, "total": 28}
_AMBIGUOUS_IMPORT = re.compile(
    r"(?:HTTP (?:429|500|502|503|504)\.|timed out\.|HTTP transport\.|invalid JSON\.|JSON must be an object\.)$"
)
_CONFLICT_IMPORT = re.compile(r"HTTP (?:400|409)\.$")
_SOURCE = """\
import json
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
row = spark.sql("SELECT count(*) AS rows, sum(id) AS total FROM range(8)").first()
print("dataops smoke query completed", flush=True)
print("DATAOPS_SPARK_METRICS=" + json.dumps(row.asDict()), flush=True)
"""


def _credentials_available() -> bool:
    return all(os.environ.get(key, "").strip() for key in _CREDENTIALS)


def _stage_smoke_script(client: DatabricksJobsClient, script_path: str, source: str) -> None:
    body = {
        "path": script_path,
        "format": "AUTO",
        "content": base64.b64encode(source.encode()).decode(),
        "overwrite": False,
    }
    saw_ambiguous = False
    for attempt in range(3):
        try:
            client.request("POST", "/api/2.0/workspace/import", body=body, retry=False)
            break
        except DatabricksJobsError as exc:
            message = str(exc)
            ambiguous = bool(_AMBIGUOUS_IMPORT.search(message))
            retry_conflict = saw_ambiguous and bool(_CONFLICT_IMPORT.search(message))
            if not (ambiguous or retry_conflict):
                raise
            saw_ambiguous = True
            script = client.request(
                "GET",
                "/api/2.0/workspace/get-status",
                query={"path": script_path},
                allow_missing=True,
            )
            if script and script.get("object_type") == "FILE":
                return
            if script is not None or attempt == 2:
                raise
    script = client.request("GET", "/api/2.0/workspace/get-status", query={"path": script_path})
    if not script or script.get("object_type") != "FILE":
        raise RuntimeError("Databricks smoke requires the staged Python source to be a FILE.")


def _run_smoke() -> dict[str, int]:
    if not _credentials_available():
        raise SystemExit("Set DATABRICKS_HOST and DATABRICKS_TOKEN to run the live smoke.")

    client = DatabricksJobsClient(os.environ["DATABRICKS_HOST"], os.environ["DATABRICKS_TOKEN"])
    workspace_root = "/Shared"
    backend = DatabricksSparkBackend(client, workspace_root=workspace_root, cancel_timeout=60)
    nonce = uuid4().hex
    script_name = f"dataops_harness_smoke_{nonce}.py"
    script_path = f"{workspace_root}/{script_name}"
    try:
        _stage_smoke_script(client, script_path, _SOURCE)

        handle = backend.submit(
            RemoteSparkJobRequest(
                run_id=f"smoke-{nonce}", job_path=script_name, timeout_seconds=300
            )
        )
        try:
            deadline = time.monotonic() + 360
            while True:
                status = backend.poll(handle)
                if status.is_terminal:
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError("Databricks smoke did not reach terminal state in 360 s.")
                time.sleep(2)
            logs = backend.fetch_logs(handle)
            if status.state is not RemoteSparkJobState.SUCCEEDED:
                raise RuntimeError(
                    f"Databricks smoke ended in {status.state.value}: {status.message}"
                )
            if "dataops smoke query completed" not in logs:
                raise RuntimeError("Databricks smoke query log marker is missing.")
            metrics = backend.fetch_metrics(handle)
            if metrics != _EXPECTED:
                raise RuntimeError("Databricks smoke query returned unexpected metrics.")
        finally:
            backend.teardown(handle)
    finally:
        client.request(
            "POST",
            "/api/2.0/workspace/delete",
            body={"path": script_path, "recursive": False},
            allow_missing=True,
        )

    return metrics


@pytest.mark.skipif(
    not _credentials_available(), reason="DATABRICKS_HOST and DATABRICKS_TOKEN are required"
)
def test_live_databricks_serverless_smoke() -> None:
    assert _run_smoke() == {"rows": 8, "total": 28}
