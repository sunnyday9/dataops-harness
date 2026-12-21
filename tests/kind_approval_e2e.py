#!/usr/bin/env python3
"""Kind live gate for the containerized approval daemon and signed Feishu callbacks.

This script is a CI harness rather than a pytest module. It builds a paused
`AWAITING_APPROVAL` fixture from the seeded sandbox workspace, copies it into a
kind node, deploys the unmodified Kubernetes manifests, and drives the real
Feishu card callback path through the containerized daemon and emulator.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import secrets
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import yaml

from src.adapters.base import LakehousePaths
from src.adapters.duckdb_adapter import DuckDBAdapter
from src.adapters.feishu_approval import (
    build_signed_feishu_request,
    verify_feishu_action_value,
)
from src.adapters.model_adapter import FakeReplayModelAdapter, TurnResponse
from src.core.approval_tokens import approval_packet_hash
from src.core.context import IncidentInput, ToolCall, UserContext
from src.core.loop import HarnessLoop
from src.core.rca import ApprovalPacket
from src.core.shadow_verifier import ShadowOverlayVerifier
from src.core.worktree import RunWorktreeManager
from src.hooks.base import HookPipeline
from src.hooks.stop_gate import StopGateHook
from src.tools.registry import ToolRegistry

DEFAULT_CLUSTER = "dataops-approval"
DEFAULT_IMAGE = "dataops-harness:0.3.2"
DEFAULT_MANIFEST = "deploy/k8s/daemon.yaml"
DEFAULT_EMULATOR_MANIFEST = "deploy/k8s/kind/feishu-emulator.yaml"
DEFAULT_EMULATOR_SCRIPT = "deploy/k8s/kind/feishu_emulator.py"
DEFAULT_RUN_ID = "run-kind-approval-e2e"
DEFAULT_INCIDENT_ID = "INC-KIND-APPROVAL-E2E"
DEFAULT_APP_ID = "cli_kind_e2e_app"
DEFAULT_CHAT_ID = "oc_kind_e2e_chat"
DEFAULT_ACTOR = "ou_kind_e2e_reviewer"

FCT_SQL_REL = "dbt_project/models/marts/fct_daily_gmv.sql"
WAREHOUSE_REL = "lakehouse/prod/mart/warehouse.duckdb"
KIND_DATA_ROOT = "/var/dataops-kind-e2e"
DAEMON_NAME = "dataops-harness-approval"
DAEMON_SELECTOR = (
    "app.kubernetes.io/name=dataops-harness,app.kubernetes.io/component=approval-daemon"
)
EMULATOR_NAME = "feishu-emulator"
EMULATOR_SELECTOR = (
    "app.kubernetes.io/name=feishu-emulator,app.kubernetes.io/component=approval-emulator"
)
SERVICE_ACCOUNT_SECRET_NAME = "dataops-harness-approval-secrets"
CONFIG_MAP_NAME = "dataops-harness-approval-config"
EMULATOR_CONFIG_MAP_NAME = "feishu-emulator-script"
_FIXTURE_MARKER = ".dataops-kind-e2e-fixture"

_READ_TEXT_PY = (
    "import pathlib, sys; print(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'), end='')"
)


def extract_button_value(card: Mapping[str, Any], decision: str) -> dict[str, Any]:
    """Return the signed callback value for the requested card decision."""
    if decision not in {"approve", "reject"}:
        raise ValueError(f"unsupported decision {decision!r}")
    body = card.get("body")
    if not isinstance(body, Mapping):
        raise TypeError("card body is missing")
    elements = body.get("elements")
    if not isinstance(elements, list):
        raise TypeError("card body elements are missing")
    for element in elements:
        if not isinstance(element, Mapping) or element.get("tag") != "button":
            continue
        behaviors = element.get("behaviors")
        if not isinstance(behaviors, list):
            continue
        for behavior in behaviors:
            if not isinstance(behavior, Mapping) or behavior.get("type") != "callback":
                continue
            value = behavior.get("value")
            if isinstance(value, Mapping) and value.get("decision") == decision:
                return dict(value)
    raise ValueError(f"button {decision!r} not found in card")


def build_card_action_event(
    action_value: Mapping[str, Any],
    *,
    chat_id: str,
    actor: str,
    verification_token: str,
    event_id: str,
    message_id: str,
    app_id: str = DEFAULT_APP_ID,
    event_type: str = "card.action.trigger",
    schema: str = "2.0",
) -> dict[str, Any]:
    """Build a Feishu Card JSON 2.0 `card.action.trigger` callback envelope."""
    return {
        "schema": schema,
        "header": {
            "event_id": event_id,
            "event_type": event_type,
            "app_id": app_id,
            "token": verification_token,
        },
        "event": {
            "operator": {"open_id": actor},
            "action": {
                "tag": "button",
                "value": dict(action_value),
            },
            "context": {
                "open_message_id": message_id,
                "open_chat_id": chat_id,
            },
        },
    }


def build_signed_card_action_callback(
    payload: Mapping[str, Any],
    *,
    encrypt_key: str,
    encrypt: bool = True,
    timestamp: str | None = None,
    request_nonce: str | None = None,
) -> tuple[bytes, dict[str, str]]:
    """Sign and optionally encrypt a card-action payload for `POST /feishu/card`."""
    return build_signed_feishu_request(
        payload,
        encrypt_key,
        encrypt=encrypt,
        timestamp=timestamp,
        nonce=request_nonce,
    )


def assert_health_budget(ready_seconds: float, health_timeout: float) -> None:
    """Assert the daemon became Ready inside the configured cold-start budget."""
    if not math.isfinite(ready_seconds) or ready_seconds < 0:
        raise ValueError(f"ready_seconds must be finite and non-negative, got {ready_seconds}")
    if not math.isfinite(health_timeout) or health_timeout <= 0:
        raise ValueError(f"health_timeout must be finite and positive, got {health_timeout}")
    if ready_seconds >= health_timeout:
        raise AssertionError(
            f"approval daemon became ready in {ready_seconds:.3f}s, "
            f"exceeding the <{health_timeout:.3f}s health budget"
        )


def _rca_json(incident_id: str) -> str:
    return json.dumps(
        {
            "incident_id": incident_id,
            "root_cause_summary": "Duplicate multiplier in fct_daily_gmv inflated daily GMV 2x.",
            "affected_assets": ["fct_daily_gmv"],
            "evidence": ["assert_gmv_reconciliation failed; fct_daily_gmv was 2x dim_user_ltv."],
            "engine": "dbt",
            "proposed_fix_summary": "Removed * 2.0 factor in fct_daily_gmv.sql and re-ran dbt.",
            "patched_files": [FCT_SQL_REL],
            "confidence": "high",
        }
    )


def _fix_fct_patch() -> str:
    return (
        "--- a/dbt_project/models/marts/fct_daily_gmv.sql\n"
        "+++ b/dbt_project/models/marts/fct_daily_gmv.sql\n"
        "@@ -9,6 +9,6 @@\n"
        " SELECT\n"
        "     order_date,\n"
        "     COUNT(*) AS order_count,\n"
        "-    ROUND(SUM(amount_usd) * 2.0, 2) AS net_gmv_usd\n"
        "+    ROUND(SUM(amount_usd), 2) AS net_gmv_usd\n"
        " FROM {{ ref('int_orders_usd') }}\n"
        " {% if is_incremental() %}\n"
    )


def _run_git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"git {' '.join(args)} failed: {detail}")
    return proc.stdout.strip()


def _validate_safe_id(label: str, value: str) -> str:
    if (
        not value
        or not value.strip()
        or value in {".", ".."}
        or any(ch in value for ch in ("/", "\\", "\x00"))
        or any(ord(ch) < 32 for ch in value)
    ):
        raise ValueError(f"{label} must be a single safe path segment")
    return value


def build_fixture(
    fixture_dir: Path,
    *,
    run_id: str,
    incident_id: str,
) -> dict[str, Any]:
    """Seed, inject the dbt bug, pause a real Run, and clean its shadow worktree."""
    _validate_safe_id("run_id", run_id)
    _validate_safe_id("incident_id", incident_id)
    seeded_workspace = REPO_ROOT / "workspace"
    resolved_fixture = fixture_dir.expanduser().resolve()
    if resolved_fixture == REPO_ROOT or resolved_fixture == seeded_workspace:
        raise ValueError(f"Refusing to overwrite unsafe fixture directory: {resolved_fixture}")
    if resolved_fixture.is_relative_to(seeded_workspace):
        raise ValueError(
            f"Fixture directory must not be inside the seeded workspace: {resolved_fixture}"
        )
    if resolved_fixture.exists():
        marker = resolved_fixture / _FIXTURE_MARKER
        if not resolved_fixture.is_dir() or not marker.is_file():
            raise ValueError(
                f"Refusing to replace existing non-fixture directory: {resolved_fixture}"
            )

    warehouse_path = seeded_workspace / WAREHOUSE_REL
    if not warehouse_path.is_file():
        raise FileNotFoundError(
            f"Seeded workspace missing {WAREHOUSE_REL} under {seeded_workspace}. "
            "Run `uv run python benchmarks/reset_env.py --seed 42 --orders 6000 --users 1000` first."
        )

    if resolved_fixture.exists():
        shutil.rmtree(resolved_fixture)
    resolved_fixture.mkdir(parents=True)
    (resolved_fixture / _FIXTURE_MARKER).write_text(
        "dataops-harness kind approval E2E fixture\n",
        encoding="utf-8",
    )

    workspace = resolved_fixture / "workspace"
    runs_dir = resolved_fixture / "runs"
    shutil.copytree(
        seeded_workspace,
        workspace,
        ignore=shutil.ignore_patterns(
            ".git",
            ".scratch",
            "logs",
            ".user.yml",
            "__pycache__",
        ),
    )

    fct_path = workspace / FCT_SQL_REL
    original = fct_path.read_text(encoding="utf-8")
    buggy = original.replace(
        "ROUND(SUM(amount_usd), 2)",
        "ROUND(SUM(amount_usd) * 2.0, 2)",
    )
    if buggy == original:
        raise RuntimeError(f"Expected ROUND(SUM(amount_usd), 2) in {fct_path}")
    fct_path.write_text(buggy, encoding="utf-8")

    paths = LakehousePaths.from_workspace(workspace)
    dbt_proc = DuckDBAdapter(paths).run_dbt(["run", "--full-refresh", "--select", "fct_daily_gmv"])
    if dbt_proc.returncode != 0:
        raise RuntimeError(
            f"Failed to build buggy fct_daily_gmv (rc={dbt_proc.returncode}): "
            f"{dbt_proc.stderr or dbt_proc.stdout}"
        )

    if not (workspace / ".gitignore").is_file():
        (workspace / ".gitignore").write_text(
            "lakehouse/\n"
            ".scratch/\n"
            "incidents/\n"
            "dbt_project/target/\n"
            "dbt_project/logs/\n"
            "dbt_project/dbt_packages/\n"
            "__pycache__/\n"
            "*.pyc\n",
            encoding="utf-8",
        )
    _run_git(workspace, "init", "-b", "main")
    _run_git(workspace, "config", "user.name", "dataops-kind-e2e")
    _run_git(workspace, "config", "user.email", "kind-e2e@dataops.local")
    _run_git(workspace, "add", "-A")
    _run_git(
        workspace,
        "commit",
        "-m",
        "baseline: seeded workspace with fct_daily_gmv regression",
    )
    head_before = _run_git(workspace, "rev-parse", "HEAD")
    commit_count_before = int(_run_git(workspace, "rev-list", "--count", "HEAD"))
    sql_before = fct_path.read_text(encoding="utf-8")

    worktree_dir = RunWorktreeManager.create(workspace, runs_dir, run_id)
    verifier = ShadowOverlayVerifier(workspace, runs_dir)
    initial_model = FakeReplayModelAdapter(
        [
            TurnResponse(
                tool_calls=[
                    ToolCall(
                        id="p1",
                        name="apply_patch",
                        arguments={"patch": _fix_fct_patch()},
                    )
                ]
            ),
            TurnResponse(content=_rca_json(incident_id)),
        ]
    )
    loop = HarnessLoop(
        model_adapter=initial_model,
        tool_registry=ToolRegistry(workspace_dir=worktree_dir, skills_dir=REPO_ROOT / "skills"),
        hooks=HookPipeline(
            stop_hooks=[
                StopGateHook(
                    verifier=verifier,
                    worktree_dir=worktree_dir,
                    runs_dir=runs_dir,
                )
            ]
        ),
        runs_dir=runs_dir,
    )
    state = loop.run(
        IncidentInput(
            incident_id=incident_id,
            title="fct_daily_gmv doubled",
            summary="GMV reconciliation failed with a 2x multiplier in fct_daily_gmv.sql",
            affected_assets=["fct_daily_gmv"],
        ),
        UserContext(role="de"),
        run_id=run_id,
    )
    if state.status != "AWAITING_APPROVAL":
        raise RuntimeError(f"Expected AWAITING_APPROVAL after fixture run, got {state.status}")
    packet_path = runs_dir / run_id / "approval_packet.json"
    if not packet_path.is_file():
        raise RuntimeError(f"Approval packet was not written at {packet_path}")
    packet = ApprovalPacket.model_validate_json(packet_path.read_text(encoding="utf-8"))
    if not packet.shadow_verification.passed:
        raise RuntimeError("Fixture shadow verification did not pass")

    try:
        RunWorktreeManager.cleanup(workspace, worktree_dir)
        _run_git(workspace, "worktree", "prune")
    finally:
        if worktree_dir.exists():
            shutil.rmtree(worktree_dir, ignore_errors=True)
    worktree_metadata = workspace / ".git" / "worktrees"
    if worktree_metadata.exists() and any(worktree_metadata.iterdir()):
        raise RuntimeError("Shadow worktree metadata was not cleaned before node copy")

    return {
        "fixture_dir": resolved_fixture,
        "workspace": workspace,
        "runs_dir": runs_dir,
        "run_id": run_id,
        "incident_id": incident_id,
        "approval_packet_sha256": approval_packet_hash(packet),
        "head_before": head_before,
        "commit_count_before": commit_count_before,
        "sql_before": sql_before,
    }


def run_command(
    command: Sequence[str],
    *,
    input_text: str | None = None,
    timeout: float | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run a subprocess without ever echoing sensitive stdin in errors."""
    try:
        proc = subprocess.run(
            list(command),
            input=input_text,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(f"Required executable not found: {command[0]}") from exc
    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(
            f"Command failed with exit code {proc.returncode}: {' '.join(command)}"
            + (f"\n{detail}" if detail else "")
        )
    return proc


def kubectl(
    *args: str, input_text: str | None = None, timeout: float | None = 60.0, check: bool = True
) -> subprocess.CompletedProcess[str]:
    return run_command(
        ["kubectl", *args],
        input_text=input_text,
        timeout=timeout,
        check=check,
    )


def docker(
    *args: str, timeout: float | None = 120.0, check: bool = True
) -> subprocess.CompletedProcess[str]:
    return run_command(["docker", *args], timeout=timeout, check=check)


def resolve_kind_node(cluster: str) -> str:
    """Return the kind node that hosts the static hostPath test volumes."""
    proc = run_command(["kind", "get", "nodes", "--name", cluster], timeout=60.0)
    nodes = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not nodes:
        raise RuntimeError(f"kind cluster {cluster!r} returned no nodes")
    control_plane = next((node for node in nodes if "control-plane" in node), None)
    return control_plane or nodes[0]


def copy_fixture_to_node(node: str, fixture_dir: Path) -> None:
    """Copy the fixture into the kind node and align ownership with UID/GID 10001."""
    docker("exec", node, "rm", "-rf", KIND_DATA_ROOT)
    docker("exec", node, "mkdir", "-p", KIND_DATA_ROOT)
    docker("cp", f"{fixture_dir}{os.sep}.", f"{node}:{KIND_DATA_ROOT}")
    docker("exec", node, "chown", "-R", "10001:10001", KIND_DATA_ROOT)


def build_support_manifests(
    *,
    approval_secret: str,
    app_id: str,
    app_secret: str,
    verification_token: str,
    encrypt_key: str,
    approval_chat_id: str,
    emulator_script_text: str,
) -> list[dict[str, Any]]:
    """Build runtime-only Secret, ConfigMaps, static PVs, and PVCs for kind."""
    common_labels = {
        "app.kubernetes.io/name": "dataops-harness",
        "app.kubernetes.io/component": "approval-daemon",
    }
    return [
        {
            "apiVersion": "v1",
            "kind": "Secret",
            "metadata": {"name": SERVICE_ACCOUNT_SECRET_NAME},
            "type": "Opaque",
            "stringData": {
                "DATAOPS_HARNESS_APPROVAL_SECRET": approval_secret,
                "FEISHU_APP_ID": app_id,
                "FEISHU_APP_SECRET": app_secret,
                "FEISHU_VERIFICATION_TOKEN": verification_token,
                "FEISHU_ENCRYPT_KEY": encrypt_key,
                "FEISHU_APPROVAL_CHAT_ID": approval_chat_id,
            },
        },
        {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {"name": CONFIG_MAP_NAME},
            "data": {"feishu-api-base-url": f"http://{EMULATOR_NAME}:9000"},
        },
        {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {"name": EMULATOR_CONFIG_MAP_NAME},
            "data": {"feishu_emulator.py": emulator_script_text},
        },
        {
            "apiVersion": "v1",
            "kind": "PersistentVolume",
            "metadata": {"name": "dataops-harness-runs-pv", "labels": dict(common_labels)},
            "spec": {
                "capacity": {"storage": "1Gi"},
                "accessModes": ["ReadWriteOnce"],
                "persistentVolumeReclaimPolicy": "Retain",
                "storageClassName": "",
                "volumeMode": "Filesystem",
                "hostPath": {"path": f"{KIND_DATA_ROOT}/runs", "type": "Directory"},
            },
        },
        {
            "apiVersion": "v1",
            "kind": "PersistentVolume",
            "metadata": {"name": "dataops-harness-workspace-pv", "labels": dict(common_labels)},
            "spec": {
                "capacity": {"storage": "2Gi"},
                "accessModes": ["ReadWriteOnce"],
                "persistentVolumeReclaimPolicy": "Retain",
                "storageClassName": "",
                "volumeMode": "Filesystem",
                "hostPath": {"path": f"{KIND_DATA_ROOT}/workspace", "type": "Directory"},
            },
        },
        {
            "apiVersion": "v1",
            "kind": "PersistentVolumeClaim",
            "metadata": {"name": "dataops-harness-runs", "labels": dict(common_labels)},
            "spec": {
                "accessModes": ["ReadWriteOnce"],
                "storageClassName": "",
                "volumeName": "dataops-harness-runs-pv",
                "resources": {"requests": {"storage": "1Gi"}},
            },
        },
        {
            "apiVersion": "v1",
            "kind": "PersistentVolumeClaim",
            "metadata": {"name": "dataops-harness-workspace", "labels": dict(common_labels)},
            "spec": {
                "accessModes": ["ReadWriteOnce"],
                "storageClassName": "",
                "volumeName": "dataops-harness-workspace-pv",
                "resources": {"requests": {"storage": "2Gi"}},
            },
        },
    ]


def _get_json(args: Sequence[str]) -> dict[str, Any] | None:
    proc = kubectl(*args, check=False)
    if proc.returncode != 0:
        return None
    try:
        loaded = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None
    return loaded if isinstance(loaded, dict) else None


def wait_for_pvc_bound(names: Sequence[str], *, timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    pending = list(names)
    while time.monotonic() < deadline:
        pending = []
        for name in names:
            pvc = _get_json(["get", "pvc", name, "-o", "json"])
            phase = ((pvc or {}).get("status") or {}).get("phase")
            if phase != "Bound":
                pending.append(name)
        if not pending:
            return
        time.sleep(0.2)
    raise RuntimeError(f"PVCs did not bind within {timeout:.1f}s: {', '.join(pending)}")


def _deployment_is_ready(deployment_name: str, selector: str) -> bool:
    deployment = _get_json(["get", "deployment", deployment_name, "-o", "json"])
    if deployment is None:
        return False
    status = deployment.get("status") or {}
    if int(status.get("readyReplicas") or 0) < 1:
        return False
    conditions = status.get("conditions") or []
    if not any(
        isinstance(condition, Mapping)
        and condition.get("type") == "Available"
        and condition.get("status") == "True"
        for condition in conditions
    ):
        return False
    pods = _get_json(["get", "pods", "-l", selector, "-o", "json"])
    if pods is None:
        return False
    for pod in pods.get("items") or []:
        pod_status = pod.get("status") or {}
        if pod_status.get("phase") != "Running":
            continue
        pod_conditions = pod_status.get("conditions") or []
        ready_condition = any(
            isinstance(condition, Mapping)
            and condition.get("type") == "Ready"
            and condition.get("status") == "True"
            for condition in pod_conditions
        )
        container_statuses = pod_status.get("containerStatuses") or []
        containers_ready = bool(container_statuses) and all(
            isinstance(item, Mapping) and item.get("ready") is True for item in container_statuses
        )
        if ready_condition and containers_ready:
            return True
    return False


def wait_for_daemon_ready(
    *,
    deployment_name: str,
    selector: str,
    started_at: float,
    health_timeout: float,
) -> float:
    """Poll the Deployment and Pod Ready conditions until the health budget expires."""
    deadline = started_at + health_timeout
    while time.monotonic() < deadline:
        if _deployment_is_ready(deployment_name, selector):
            return time.monotonic() - started_at
        time.sleep(0.2)
    diagnostics = kubectl("get", "pods", "-l", selector, "-o", "wide", check=False)
    diagnostic_text = (diagnostics.stdout or diagnostics.stderr or "").strip()
    raise AssertionError(
        f"Deployment {deployment_name!r} did not become Ready within {health_timeout:.1f}s"
        + (f"\n{diagnostic_text}" if diagnostic_text else "")
    )


def resolve_pod_name(selector: str) -> str:
    """Resolve the Ready pod name for a label selector."""
    pods = _get_json(["get", "pods", "-l", selector, "-o", "json"])
    if pods is None:
        raise RuntimeError(f"Could not list pods for selector {selector!r}")
    ready_names: list[str] = []
    for pod in pods.get("items") or []:
        metadata = pod.get("metadata") or {}
        name = metadata.get("name")
        if not isinstance(name, str) or not name:
            continue
        status = pod.get("status") or {}
        conditions = status.get("conditions") or []
        ready = any(
            isinstance(condition, Mapping)
            and condition.get("type") == "Ready"
            and condition.get("status") == "True"
            for condition in conditions
        )
        if status.get("phase") == "Running" and ready:
            ready_names.append(name)
    if not ready_names:
        raise RuntimeError(f"No Ready pod found for selector {selector!r}")
    return min(ready_names)


def pod_exec(pod: str, command: Sequence[str], *, timeout: float = 30.0) -> str:
    proc = kubectl("exec", pod, "--", *command, timeout=timeout)
    return proc.stdout


def refresh_container_dbt_views(pod: str) -> None:
    """Rebuild dbt models in the container so copied DuckDB views use mounted paths."""
    pod_exec(
        pod,
        [
            "/bin/sh",
            "-c",
            (
                "cd /data/workspace/dbt_project && "
                "DATAOPS_DUCKDB_PATH=/data/workspace/lakehouse/prod/mart/warehouse.duckdb "
                "DATAOPS_PROD_SILVER_DIR=/data/workspace/lakehouse/prod/silver "
                "DBT_PARTIAL_PARSE=false "
                "/app/.venv/bin/dbt run --full-refresh --profiles-dir ."
            ),
        ],
        timeout=120.0,
    )


def pod_read_text(pod: str, absolute_path: str) -> str:
    return pod_exec(
        pod,
        ["/app/.venv/bin/python", "-c", _READ_TEXT_PY, absolute_path],
    )


def pod_read_jsonl(pod: str, absolute_path: str) -> list[dict[str, Any]]:
    text = pod_read_text(pod, absolute_path)
    records: list[dict[str, Any]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        loaded = json.loads(stripped)
        if isinstance(loaded, dict):
            records.append(loaded)
    return records


def pod_state_events(pod: str, run_id: str) -> list[dict[str, Any]]:
    return pod_read_jsonl(pod, f"/data/runs/{run_id}/state.jsonl")


def pod_latest_status(pod: str, run_id: str) -> str:
    events = pod_state_events(pod, run_id)
    if not events:
        raise RuntimeError(f"No checkpoint events found for Run {run_id!r} in the pod")
    state = events[-1].get("state") or {}
    status = state.get("status")
    if not isinstance(status, str):
        raise TypeError(f"Latest checkpoint for Run {run_id!r} has no status")
    return status


def pod_git_head(pod: str) -> tuple[str, int]:
    common = [
        "git",
        "-c",
        "safe.directory=/data/workspace",
        "-C",
        "/data/workspace",
    ]
    head = pod_exec(pod, [*common, "rev-parse", "HEAD"]).strip()
    count_raw = pod_exec(pod, [*common, "rev-list", "--count", "HEAD"]).strip()
    return head, int(count_raw)


def http_json_request(
    method: str,
    url: str,
    *,
    raw_body: bytes | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict[str, Any], Mapping[str, str]]:
    request = urllib.request.Request(url, data=raw_body, method=method)
    if raw_body is not None:
        request.add_header("Content-Type", "application/json")
    for name, value in (headers or {}).items():
        request.add_header(name, value)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = int(response.status)
            raw = response.read()
            response_headers = dict(response.headers)
    except urllib.error.HTTPError as exc:
        status = int(exc.code)
        raw = exc.read()
        response_headers = dict(exc.headers or {})
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        raise RuntimeError(f"HTTP {method} {url} failed: {type(exc).__name__}") from exc
    try:
        decoded = json.loads(raw.decode("utf-8")) if raw else {}
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"HTTP {method} {url} returned non-JSON response (HTTP {status})"
        ) from exc
    if not isinstance(decoded, dict):
        raise TypeError(f"HTTP {method} {url} returned non-object JSON (HTTP {status})")
    return status, decoded, response_headers


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class PortForward:
    """Own one `kubectl port-forward` process and wait for its health endpoint."""

    def __init__(
        self,
        *,
        resource: str,
        remote_port: int,
        local_port: int,
        timeout: float = 30.0,
    ) -> None:
        self.resource = resource
        self.remote_port = remote_port
        self.local_port = local_port
        self.timeout = timeout
        self.process: subprocess.Popen[str] | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.local_port}"

    def start(self) -> None:
        command = [
            "kubectl",
            "port-forward",
            "--address",
            "127.0.0.1",
            self.resource,
            f"{self.local_port}:{self.remote_port}",
        ]
        self.process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                stdout, stderr = self.process.communicate(timeout=5)
                detail = (stderr or stdout or "").strip()
                raise RuntimeError(
                    f"kubectl port-forward for {self.resource} exited early "
                    f"(rc={self.process.returncode})" + (f": {detail}" if detail else "")
                )
            try:
                status, payload, _ = http_json_request(
                    "GET",
                    f"{self.base_url}/healthz",
                    timeout=2.0,
                )
                if status == 200 and payload == {"status": "ok"}:
                    return
            except RuntimeError:
                pass
            time.sleep(0.2)
        self.stop()
        raise RuntimeError(
            f"port-forward for {self.resource} was not healthy within {self.timeout:.1f}s"
        )

    def stop(self) -> None:
        proc = self.process
        self.process = None
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate(timeout=5)


def wait_for_single_card(emulator_base_url: str, *, timeout: float = 30.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    messages: list[Any] = []
    while time.monotonic() < deadline:
        status, payload, _ = http_json_request(
            "GET",
            f"{emulator_base_url}/messages",
            timeout=10.0,
        )
        if status == 200 and isinstance(payload.get("messages"), list):
            messages = payload["messages"]
            if messages:
                break
        time.sleep(0.25)
    if not messages:
        raise AssertionError(f"emulator received no approval card within {timeout:.1f}s")
    time.sleep(0.6)
    status, payload, _ = http_json_request(
        "GET",
        f"{emulator_base_url}/messages",
        timeout=10.0,
    )
    if status != 200 or not isinstance(payload.get("messages"), list):
        raise AssertionError(f"emulator /messages failed with HTTP {status}")
    settled = payload["messages"]
    if len(settled) != 1:
        raise AssertionError(f"expected exactly 1 approval card, got {len(settled)}")
    record = settled[0]
    if not isinstance(record, dict):
        raise TypeError("emulator message record must be an object")
    return record


def assert_no_secret_in_evidence(
    evidence: Mapping[str, Any],
    secret_values: Sequence[str],
) -> None:
    serialized = json.dumps(evidence, ensure_ascii=False, sort_keys=True)
    for secret in secret_values:
        if secret and secret in serialized:
            raise AssertionError("Generated runtime secret leaked into evidence JSON")


def _resolve_repo_path(raw: Path) -> Path:
    return raw if raw.is_absolute() else (REPO_ROOT / raw).resolve()


def _write_evidence(path_value: Path | None, evidence: Mapping[str, Any]) -> None:
    if path_value is None:
        return
    path = path_value.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def run_fixture_only(fixture_dir: Path, *, run_id: str, incident_id: str) -> dict[str, Any]:
    fixture = build_fixture(fixture_dir, run_id=run_id, incident_id=incident_id)
    return {
        "schema": "v1",
        "fixture_only": True,
        "fixture_dir": str(fixture["fixture_dir"]),
        "workspace": str(fixture["workspace"]),
        "runs_dir": str(fixture["runs_dir"]),
        "run_id": run_id,
        "incident_id": incident_id,
        "status": "AWAITING_APPROVAL",
        "approval_packet_sha256": fixture["approval_packet_sha256"],
        "head_before": fixture["head_before"],
        "commit_count_before": fixture["commit_count_before"],
    }


def run_kind_gate(args: argparse.Namespace) -> dict[str, Any]:
    manifest = _resolve_repo_path(args.manifest)
    emulator_manifest = _resolve_repo_path(args.emulator_manifest)
    emulator_script = _resolve_repo_path(args.emulator_script)
    for required in (manifest, emulator_manifest, emulator_script):
        if not required.is_file():
            raise FileNotFoundError(f"Required deployment file not found: {required}")
    fixture_dir = Path(args.fixture_dir).expanduser().resolve()

    fixture = build_fixture(fixture_dir, run_id=args.run_id, incident_id=args.incident_id)
    node = resolve_kind_node(args.cluster)
    copy_fixture_to_node(node, fixture_dir)

    approval_secret = secrets.token_urlsafe(48)
    app_secret = secrets.token_urlsafe(32)
    verification_token = secrets.token_urlsafe(32)
    encrypt_key = secrets.token_urlsafe(32)
    secret_values = [approval_secret, app_secret, verification_token, encrypt_key]

    support_manifests = build_support_manifests(
        approval_secret=approval_secret,
        app_id=DEFAULT_APP_ID,
        app_secret=app_secret,
        verification_token=verification_token,
        encrypt_key=encrypt_key,
        approval_chat_id=DEFAULT_CHAT_ID,
        emulator_script_text=emulator_script.read_text(encoding="utf-8"),
    )
    kubectl(
        "apply",
        "-f",
        "-",
        input_text=yaml.safe_dump_all(support_manifests, sort_keys=False),
        timeout=60.0,
    )
    wait_for_pvc_bound(
        ["dataops-harness-runs", "dataops-harness-workspace"],
        timeout=60.0,
    )

    kubectl("apply", "-f", str(emulator_manifest), timeout=60.0)
    kubectl(
        "rollout",
        "status",
        f"deployment/{EMULATOR_NAME}",
        "--timeout=120s",
        timeout=130.0,
    )

    started_at = time.monotonic()
    kubectl("apply", "-f", str(manifest), timeout=60.0)
    ready_seconds = wait_for_daemon_ready(
        deployment_name=DAEMON_NAME,
        selector=DAEMON_SELECTOR,
        started_at=started_at,
        health_timeout=args.health_timeout,
    )
    assert_health_budget(ready_seconds, args.health_timeout)

    forwards: list[PortForward] = []
    try:
        daemon_forward = PortForward(
            resource=f"svc/{DAEMON_NAME}",
            remote_port=8787,
            local_port=find_free_port(),
        )
        forwards.append(daemon_forward)
        daemon_forward.start()
        emulator_forward = PortForward(
            resource=f"svc/{EMULATOR_NAME}",
            remote_port=9000,
            local_port=find_free_port(),
        )
        forwards.append(emulator_forward)
        emulator_forward.start()

        daemon_health_status, daemon_health_payload, _ = http_json_request(
            "GET",
            f"{daemon_forward.base_url}/healthz",
            timeout=10.0,
        )
        if daemon_health_status != 200 or daemon_health_payload != {"status": "ok"}:
            raise AssertionError(
                f"daemon /healthz returned HTTP {daemon_health_status}: {daemon_health_payload}"
            )
        emulator_health_status, emulator_health_payload, _ = http_json_request(
            "GET",
            f"{emulator_forward.base_url}/healthz",
            timeout=10.0,
        )
        if emulator_health_status != 200 or emulator_health_payload != {"status": "ok"}:
            raise AssertionError(
                f"emulator /healthz returned HTTP {emulator_health_status}: "
                f"{emulator_health_payload}"
            )

        pod = resolve_pod_name(DAEMON_SELECTOR)
        refresh_container_dbt_views(pod)
        message_record = wait_for_single_card(emulator_forward.base_url, timeout=30.0)
        card = message_record.get("card")
        if not isinstance(card, dict):
            raise TypeError("emulator card record is not an object")
        if card.get("schema") != "2.0":
            raise AssertionError(f"approval card schema must be 2.0, got {card.get('schema')!r}")
        message_id = message_record.get("message_id")
        if not isinstance(message_id, str) or not message_id:
            raise AssertionError("emulator card record has no message_id")
        if message_record.get("chat_id") != DEFAULT_CHAT_ID:
            raise AssertionError("approval card was sent to an unexpected chat")

        approve_value = extract_button_value(card, "approve")
        reject_value = extract_button_value(card, "reject")
        approve_action = verify_feishu_action_value(approve_value, secret=approval_secret)
        reject_action = verify_feishu_action_value(reject_value, secret=approval_secret)
        if approve_action.decision != "approve" or reject_action.decision != "reject":
            raise AssertionError("approval card buttons are not bound to approve/reject")
        if approve_action.run_id != args.run_id or reject_action.run_id != args.run_id:
            raise AssertionError("approval card buttons are bound to a different Run")
        if approve_action.incident_id != args.incident_id:
            raise AssertionError("approval card button is bound to a different Incident")
        if approve_action.approval_packet_hash != fixture["approval_packet_sha256"]:
            raise AssertionError("approval card button packet hash does not match fixture packet")
        if approve_action.nonce == reject_action.nonce:
            raise AssertionError("approve and reject buttons must carry distinct nonces")

        pre_status = pod_latest_status(pod, args.run_id)
        if pre_status != "AWAITING_APPROVAL":
            raise AssertionError(f"expected pre-callback AWAITING_APPROVAL, got {pre_status}")
        head_before, count_before = pod_git_head(pod)
        sql_before = pod_read_text(pod, f"/data/workspace/{FCT_SQL_REL}")
        if head_before != fixture["head_before"] or count_before != fixture["commit_count_before"]:
            raise AssertionError("workspace HEAD changed before the approval callback")
        if sql_before != fixture["sql_before"] or "* 2.0" not in sql_before:
            raise AssertionError("workspace SQL changed before the approval callback")

        approve_event = build_card_action_event(
            approve_value,
            chat_id=DEFAULT_CHAT_ID,
            actor=DEFAULT_ACTOR,
            verification_token=verification_token,
            event_id="evt-kind-approve-1",
            message_id=message_id,
        )
        approve_raw, approve_headers = build_signed_card_action_callback(
            approve_event,
            encrypt_key=encrypt_key,
            timestamp=str(int(time.time())),
            request_nonce="kind-approve-request-1",
        )
        approve_status, approve_payload, _ = http_json_request(
            "POST",
            f"{daemon_forward.base_url}/feishu/card",
            raw_body=approve_raw,
            headers=approve_headers,
            timeout=120.0,
        )
        if approve_status != 200:
            audits = pod_read_jsonl(pod, "/data/runs/feishu_callbacks.jsonl")
            raise AssertionError(
                f"approve callback returned HTTP {approve_status}: {approve_payload}; "
                f"callbacks={audits[-3:]}"
            )
        if (approve_payload.get("toast") or {}).get("type") != "success":
            audits = pod_read_jsonl(pod, "/data/runs/feishu_callbacks.jsonl")
            raise AssertionError(
                f"approve callback did not return success toast: {approve_payload}; "
                f"callbacks={audits[-3:]}"
            )
        response_card = (approve_payload.get("card") or {}).get("data")
        if not isinstance(response_card, dict) or response_card.get("schema") != "2.0":
            raise AssertionError("approve callback did not return a Card JSON 2.0 response")

        status_after = pod_latest_status(pod, args.run_id)
        if status_after != "RESOLVED":
            raise AssertionError(f"expected post-approval RESOLVED, got {status_after}")
        decisions = pod_read_jsonl(
            pod,
            f"/data/runs/{args.run_id}/approval_decisions.jsonl",
        )
        if len(decisions) != 1:
            raise AssertionError(f"expected 1 approval decision record, got {len(decisions)}")
        decision = decisions[0]
        if decision.get("channel") != "feishu" or decision.get("decision") != "approve":
            raise AssertionError("decision record is not a Feishu approve record")
        if decision.get("run_id") != args.run_id or decision.get("incident_id") != args.incident_id:
            raise AssertionError("decision record is bound to a different Run or Incident")
        if decision.get("actor") != DEFAULT_ACTOR:
            raise AssertionError("decision record has an unexpected actor")
        if decision.get("nonce") != approve_action.nonce:
            raise AssertionError("decision record nonce does not match the approved button")
        if (decision.get("outcome") or {}).get("status") != "RESOLVED":
            raise AssertionError("decision outcome does not record RESOLVED")

        audits = pod_read_jsonl(pod, "/data/runs/feishu_callbacks.jsonl")
        applied_audits = [record for record in audits if record.get("outcome") == "applied"]
        if len(applied_audits) != 1:
            raise AssertionError(f"expected 1 applied audit record, got {len(applied_audits)}")
        if applied_audits[0].get("reason") != "approve_applied":
            raise AssertionError("applied audit record has an unexpected reason")

        head_after, count_after = pod_git_head(pod)
        if count_after != count_before + 1 or head_after == head_before:
            raise AssertionError(
                f"workspace HEAD did not advance by one commit: {head_before} -> {head_after} "
                f"({count_before} -> {count_after})"
            )
        sql_after = pod_read_text(pod, f"/data/workspace/{FCT_SQL_REL}")
        if "* 2.0" in sql_after or "ROUND(SUM(amount_usd), 2)" not in sql_after:
            raise AssertionError("workspace SQL was not fixed after approval")
        events_after_first = pod_state_events(pod, args.run_id)
        if events_after_first[-1].get("event_type") != "run_promoted":
            raise AssertionError("last checkpoint event after approval is not run_promoted")

        replay_event = build_card_action_event(
            approve_value,
            chat_id=DEFAULT_CHAT_ID,
            actor=DEFAULT_ACTOR,
            verification_token=verification_token,
            event_id="evt-kind-approve-replay-1",
            message_id=message_id,
        )
        replay_raw, replay_headers = build_signed_card_action_callback(
            replay_event,
            encrypt_key=encrypt_key,
            timestamp=str(int(time.time())),
            request_nonce="kind-replay-request-1",
        )
        replay_status, replay_payload, _ = http_json_request(
            "POST",
            f"{daemon_forward.base_url}/feishu/card",
            raw_body=replay_raw,
            headers=replay_headers,
            timeout=120.0,
        )
        if replay_status != 200:
            raise AssertionError(f"replay callback returned HTTP {replay_status}: {replay_payload}")
        if (replay_payload.get("toast") or {}).get("type") != "info":
            raise AssertionError(f"replay callback did not return info toast: {replay_payload}")
        replay_response_card = (replay_payload.get("card") or {}).get("data")
        if (
            not isinstance(replay_response_card, dict)
            or replay_response_card.get("schema") != "2.0"
        ):
            raise AssertionError("replay callback did not return a Card JSON 2.0 response")
        events_after_replay = pod_state_events(pod, args.run_id)
        head_replay, count_replay = pod_git_head(pod)
        decisions_after_replay = pod_read_jsonl(
            pod,
            f"/data/runs/{args.run_id}/approval_decisions.jsonl",
        )
        if len(events_after_replay) != len(events_after_first):
            raise AssertionError("replay callback appended checkpoint events")
        if len(decisions_after_replay) != 1:
            raise AssertionError("replay callback appended an approval decision")
        if head_replay != head_after or count_replay != count_after:
            raise AssertionError("replay callback advanced workspace HEAD")
        audits_after_replay = pod_read_jsonl(pod, "/data/runs/feishu_callbacks.jsonl")
        replay_audits = [
            record for record in audits_after_replay if record.get("outcome") == "replayed"
        ]
        if not replay_audits or replay_audits[-1].get("reason") != "already_applied":
            raise AssertionError("replay callback was not audited as already_applied")

        unsigned_raw, unsigned_headers = build_signed_card_action_callback(
            replay_event,
            encrypt_key=encrypt_key,
            timestamp=str(int(time.time())),
            request_nonce="kind-unsigned-request-1",
        )
        unsigned_status, unsigned_payload, _ = http_json_request(
            "POST",
            f"{daemon_forward.base_url}/feishu/card",
            raw_body=unsigned_raw,
            headers={"Content-Type": unsigned_headers["Content-Type"]},
            timeout=30.0,
        )
        if unsigned_status != 401:
            raise AssertionError(f"unsigned callback returned HTTP {unsigned_status}")
        if unsigned_payload.get("code") != "missing_signature_headers":
            raise AssertionError(f"unsigned callback returned unexpected error: {unsigned_payload}")
        audits_after_unsigned = pod_read_jsonl(pod, "/data/runs/feishu_callbacks.jsonl")
        rejected_audits = [
            record for record in audits_after_unsigned if record.get("outcome") == "rejected"
        ]
        if not rejected_audits or rejected_audits[-1].get("reason") != "missing_signature_headers":
            raise AssertionError("unsigned callback was not audited as rejected")

        latencies_ms: list[float] = []
        for index in range(20):
            latency_event = build_card_action_event(
                approve_value,
                chat_id=DEFAULT_CHAT_ID,
                actor=DEFAULT_ACTOR,
                verification_token=verification_token,
                event_id=f"evt-kind-latency-{index}",
                message_id=message_id,
            )
            latency_raw, latency_headers = build_signed_card_action_callback(
                latency_event,
                encrypt_key=encrypt_key,
                timestamp=str(int(time.time())),
                request_nonce=f"kind-latency-request-{index}",
            )
            request_started = time.perf_counter()
            latency_status, latency_payload, _ = http_json_request(
                "POST",
                f"{daemon_forward.base_url}/feishu/card",
                raw_body=latency_raw,
                headers=latency_headers,
                timeout=30.0,
            )
            latencies_ms.append((time.perf_counter() - request_started) * 1000.0)
            if latency_status != 200:
                raise AssertionError(
                    f"latency replay {index} returned HTTP {latency_status}: {latency_payload}"
                )
            if (latency_payload.get("toast") or {}).get("type") != "info":
                raise AssertionError(f"latency replay {index} was not idempotent")

        ordered = sorted(latencies_ms)
        p95_ms = ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]
        max_ms = max(latencies_ms)
        if p95_ms >= 500.0:
            raise AssertionError(
                f"p95 Feishu replay callback latency {p95_ms:.3f} ms exceeded 500 ms"
            )
        if max_ms >= 1000.0:
            raise AssertionError(
                f"max Feishu replay callback latency {max_ms:.3f} ms exceeded 1000 ms"
            )

        if len(pod_state_events(pod, args.run_id)) != len(events_after_first):
            raise AssertionError("latency replay callbacks changed checkpoint state")
        if len(pod_read_jsonl(pod, f"/data/runs/{args.run_id}/approval_decisions.jsonl")) != 1:
            raise AssertionError("latency replay callbacks added decision records")
        if pod_git_head(pod) != (head_after, count_after):
            raise AssertionError("latency replay callbacks advanced workspace HEAD")

        evidence: dict[str, Any] = {
            "schema": "v1",
            "cluster": args.cluster,
            "image": args.image,
            "node": node,
            "run_id": args.run_id,
            "incident_id": args.incident_id,
            "ready_seconds": round(ready_seconds, 3),
            "health_timeout_seconds": args.health_timeout,
            "daemon_health": {
                "http_status": daemon_health_status,
                "status": daemon_health_payload.get("status"),
            },
            "emulator_health": {
                "http_status": emulator_health_status,
                "status": emulator_health_payload.get("status"),
            },
            "approval_card": {
                "count": 1,
                "schema": card.get("schema"),
                "chat_id": message_record.get("chat_id"),
                "message_id": message_id,
            },
            "approval": {
                "http_status": approve_status,
                "toast_type": (approve_payload.get("toast") or {}).get("type"),
                "response_card_schema": response_card.get("schema"),
                "run_status": status_after,
                "decision_count": len(decisions),
                "decision_channel": decision.get("channel"),
                "decision": decision.get("decision"),
                "applied_audit_count": len(applied_audits),
                "head_before": head_before,
                "head_after": head_after,
                "commit_count_before": count_before,
                "commit_count_after": count_after,
                "sql_fixed": "* 2.0" not in sql_after,
            },
            "replay": {
                "http_status": replay_status,
                "toast_type": (replay_payload.get("toast") or {}).get("type"),
                "state_events_unchanged": len(events_after_replay) == len(events_after_first),
                "decision_count": len(decisions_after_replay),
                "head_unchanged": head_replay == head_after,
                "replayed_audit_count": len(replay_audits),
            },
            "unsigned_rejection": {
                "http_status": unsigned_status,
                "error_code": unsigned_payload.get("code"),
                "rejected_audit_count": len(rejected_audits),
            },
            "latency": {
                "count": len(latencies_ms),
                "samples_ms": [round(value, 3) for value in latencies_ms],
                "p95_ms": round(p95_ms, 3),
                "max_ms": round(max_ms, 3),
                "p95_limit_ms": 500.0,
                "max_limit_ms": 1000.0,
            },
        }
        assert_no_secret_in_evidence(evidence, secret_values)
        return evidence
    finally:
        for forward in reversed(forwards):
            forward.stop()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the kind approval-daemon container gate and capture JSON evidence."
    )
    parser.add_argument("--cluster", default=DEFAULT_CLUSTER)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--manifest", type=Path, default=Path(DEFAULT_MANIFEST))
    parser.add_argument(
        "--emulator-manifest",
        type=Path,
        default=Path(DEFAULT_EMULATOR_MANIFEST),
    )
    parser.add_argument("--emulator-script", type=Path, default=Path(DEFAULT_EMULATOR_SCRIPT))
    parser.add_argument("--fixture-dir", type=Path, default=Path(".kind-e2e"))
    parser.add_argument("--health-timeout", type=float, default=10.0)
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    parser.add_argument("--incident-id", default=DEFAULT_INCIDENT_ID)
    parser.add_argument("--evidence-file", type=Path, default=None)
    parser.add_argument("--fixture-only", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not math.isfinite(args.health_timeout) or args.health_timeout <= 0:
        raise SystemExit("--health-timeout must be finite and positive")
    _validate_safe_id("run_id", args.run_id)
    _validate_safe_id("incident_id", args.incident_id)
    if args.fixture_only:
        evidence = run_fixture_only(
            args.fixture_dir,
            run_id=args.run_id,
            incident_id=args.incident_id,
        )
    else:
        evidence = run_kind_gate(args)
    _write_evidence(args.evidence_file, evidence)
    print(json.dumps(evidence, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
