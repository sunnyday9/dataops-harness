from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
import threading
import tomllib
import urllib.request
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

from src.adapters.feishu_approval import (
    FeishuConfig,
    FeishuOpenApiClient,
    FeishuProtocolError,
    build_feishu_approval_card,
    decrypt_feishu_payload,
    verify_feishu_action_value,
    verify_feishu_request_signature,
)
from src.core.approval_tokens import approval_packet_hash
from src.core.rca import ApprovalPacket, RcaReport, ShadowVerificationResult

REPO_ROOT = Path(__file__).resolve().parent.parent

APP_ID = "cli_release_test_app"
APP_SECRET = "release-test-app-secret"
VERIFICATION_TOKEN = "release-test-verification-token"
ENCRYPT_KEY = "release-test-encrypt-key"
CHAT_ID = "oc_release_test_chat"
APPROVAL_SECRET = "release-test-approval-secret"
ACTOR = "ou_release_test_reviewer"
RUN_ID = "run-release-test"
INCIDENT_ID = "INC-RELEASE-TEST"


def _load_module(name: str, relative_path: str) -> ModuleType:
    path = REPO_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None, f"Could not build import spec for {path}"
    loader = spec.loader
    assert loader is not None, f"Could not build import loader for {path}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


_E2E = _load_module("kind_approval_e2e_for_tests", "tests/kind_approval_e2e.py")
_EMULATOR = _load_module("feishu_emulator_for_tests", "deploy/k8s/kind/feishu_emulator.py")


def _yaml_documents(relative_path: str) -> list[dict[str, Any]]:
    text = (REPO_ROOT / relative_path).read_text(encoding="utf-8")
    loaded = list(yaml.safe_load_all(text))
    assert loaded and all(isinstance(item, dict) for item in loaded)
    return loaded


def _dockerfile_instructions(text: str) -> list[str]:
    instructions: list[str] = []
    current = ""
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not current and (not stripped or stripped.startswith("#")):
            continue
        if stripped.endswith("\\"):
            current += stripped[:-1].rstrip() + " "
            continue
        current += stripped
        if current.strip():
            instructions.append(" ".join(current.split()))
        current = ""
    if current.strip():
        instructions.append(" ".join(current.split()))
    return instructions


def _make_packet(run_id: str = RUN_ID, incident_id: str = INCIDENT_ID) -> ApprovalPacket:
    return ApprovalPacket(
        run_id=run_id,
        incident_id=incident_id,
        rca_report=RcaReport(
            incident_id=incident_id,
            root_cause_summary="A 2x multiplier doubled daily gross merchandise value.",
            affected_assets=["fct_daily_gmv"],
            evidence=["assert_gmv_reconciliation found doubled daily GMV"],
            engine="dbt",
            proposed_fix_summary="Remove the 2x multiplier from fct_daily_gmv.sql.",
            patched_files=["dbt_project/models/marts/fct_daily_gmv.sql"],
            confidence="high",
        ),
        unified_diff=(
            "--- a/dbt_project/models/marts/fct_daily_gmv.sql\n"
            "+++ b/dbt_project/models/marts/fct_daily_gmv.sql\n"
            "@@ -1 +1 @@\n"
            "-ROUND(SUM(amount_usd) * 2.0, 2)\n"
            "+ROUND(SUM(amount_usd), 2)\n"
        ),
        shadow_verification=ShadowVerificationResult(
            passed=True,
            run_id=run_id,
            worktree_path="",
            changed_files=["dbt_project/models/marts/fct_daily_gmv.sql"],
            affected_dbt_models=["fct_daily_gmv"],
            dbt_run_ok=True,
            dbt_test_ok=True,
        ),
    )


def _approval_card(packet: ApprovalPacket) -> dict[str, Any]:
    issued_at = 1_700_000_000
    return build_feishu_approval_card(
        run_id=packet.run_id,
        incident_id=packet.incident_id,
        approval_packet_hash=approval_packet_hash(packet),
        packet=packet,
        issued_at=issued_at,
        expires_at=issued_at + 3600,
        approve_nonce="nonce-release-approve",
        reject_nonce="nonce-release-reject",
        approval_secret=APPROVAL_SECRET,
    )


def _http_json(method: str, url: str) -> dict[str, Any]:
    request = urllib.request.Request(url, method=method)
    with urllib.request.urlopen(request, timeout=5.0) as response:
        assert response.status == 200
        payload = json.loads(response.read().decode("utf-8"))
    assert isinstance(payload, dict)
    return payload


def _frontmatter(text: str) -> dict[str, Any]:
    assert text.startswith("---\n"), "document must start with YAML frontmatter"
    parts = text.split("---\n", 2)
    assert len(parts) == 3, "frontmatter closing delimiter is missing"
    loaded = yaml.safe_load(parts[1])
    assert isinstance(loaded, dict)
    return loaded


def test_dockerfile_and_dockerignore_contract() -> None:
    instructions = _dockerfile_instructions((REPO_ROOT / "Dockerfile").read_text(encoding="utf-8"))
    assert instructions[0] == "FROM ghcr.io/astral-sh/uv:0.13.17 AS uv"
    assert instructions[1] == "FROM python:3.12-slim-bookworm"
    assert "COPY --from=uv /uv /uvx /bin/" in instructions

    run_steps = [instruction for instruction in instructions if instruction.startswith("RUN ")]
    apt_step = next(step for step in run_steps if "apt-get install" in step)
    for package in ("ca-certificates", "git", "openjdk-17-jre-headless"):
        assert package in apt_step
    assert "--no-install-recommends" in apt_step
    assert "rm -rf /var/lib/apt/lists/*" in apt_step

    copy_steps = [instruction for instruction in instructions if instruction.startswith("COPY ")]
    for source in (
        "pyproject.toml",
        "setup.py",
        "README.md",
        "MANIFEST.in",
        "uv.lock",
        "src/",
        "configs/",
        "skills/",
    ):
        assert any(source in step for step in copy_steps), f"missing COPY input {source}"

    sync_step = next(step for step in run_steps if "uv sync" in step)
    assert "uv sync --frozen --no-dev --python /usr/local/bin/python3.12" in sync_step

    user_step = next(step for step in run_steps if "useradd" in step)
    assert "groupadd --gid 10001" in user_step
    assert "useradd --uid 10001 --gid 10001" in user_step
    assert "mkdir -p /data/runs /data/workspace" in user_step
    assert "chown -R 10001:10001 /data /app" in user_step

    env_step = next(instruction for instruction in instructions if instruction.startswith("ENV "))
    for assignment in (
        "PYTHONDONTWRITEBYTECODE=1",
        "PYTHONUNBUFFERED=1",
        "HOME=/tmp",
        'PATH="/app/.venv/bin:$PATH"',
    ):
        assert assignment in env_step

    assert "USER 10001:10001" in instructions
    assert "EXPOSE 8787" in instructions
    assert "STOPSIGNAL SIGTERM" in instructions

    healthcheck = next(
        instruction for instruction in instructions if instruction.startswith("HEALTHCHECK ")
    )
    assert "http://127.0.0.1:8787/healthz" in healthcheck
    assert "urllib.request" in healthcheck
    assert "status == 200" in healthcheck

    entrypoint = next(
        instruction for instruction in instructions if instruction.startswith("ENTRYPOINT ")
    )
    assert json.loads(entrypoint.removeprefix("ENTRYPOINT ")) == ["/app/.venv/bin/dataops-harness"]
    cmd = next(instruction for instruction in instructions if instruction.startswith("CMD "))
    assert json.loads(cmd.removeprefix("CMD ")) == [
        "serve",
        "--host",
        "0.0.0.0",
        "--port",
        "8787",
        "--workspace",
        "/data/workspace",
        "--runs-dir",
        "/data/runs",
        "--policies-config",
        "/app/configs/policies.yaml",
    ]

    ignored = {
        line.strip()
        for line in (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    assert {
        ".git",
        ".venv",
        ".pytest_cache",
        ".ruff_cache",
        "__pycache__",
        "*.duckdb",
        ".env",
        ".kind-e2e",
        "workspace",
        "runs",
    } <= ignored


def test_daemon_kubernetes_manifest_contract() -> None:
    documents = _yaml_documents("deploy/k8s/daemon.yaml")
    assert [document["kind"] for document in documents] == ["Deployment", "Service"]
    deployment, service = documents
    raw_manifest = (REPO_ROOT / "deploy/k8s/daemon.yaml").read_text(encoding="utf-8")
    assert "kind: Secret" not in raw_manifest
    assert "kind: PersistentVolumeClaim" not in raw_manifest

    labels = {
        "app.kubernetes.io/name": "dataops-harness",
        "app.kubernetes.io/component": "approval-daemon",
    }
    assert deployment["metadata"]["name"] == "dataops-harness-approval"
    assert deployment["metadata"]["labels"] == labels
    deployment_spec = deployment["spec"]
    assert deployment_spec["replicas"] == 1
    assert deployment_spec["selector"]["matchLabels"] == labels
    pod_template = deployment_spec["template"]
    assert pod_template["metadata"]["labels"] == labels
    pod_spec = pod_template["spec"]

    pod_security = pod_spec["securityContext"]
    assert pod_security["runAsNonRoot"] is True
    assert pod_security["runAsUser"] == 10001
    assert pod_security["runAsGroup"] == 10001
    assert pod_security["fsGroup"] == 10001
    assert pod_security["seccompProfile"] == {"type": "RuntimeDefault"}

    containers = pod_spec["containers"]
    assert len(containers) == 1
    container = containers[0]
    assert container["image"] == "dataops-harness:0.4.0"
    assert container["imagePullPolicy"] == "IfNotPresent"
    assert container["args"] == [
        "serve",
        "--host",
        "0.0.0.0",
        "--port",
        "8787",
        "--workspace",
        "/data/workspace",
        "--runs-dir",
        "/data/runs",
        "--policies-config",
        "/app/configs/policies.yaml",
    ]
    assert container["ports"] == [{"name": "http", "containerPort": 8787, "protocol": "TCP"}]

    readiness = container["readinessProbe"]
    assert readiness["httpGet"] == {"path": "/healthz", "port": "http"}
    assert readiness["initialDelaySeconds"] == 1
    assert readiness["periodSeconds"] == 1
    assert readiness["timeoutSeconds"] == 1
    assert readiness["failureThreshold"] == 3
    liveness = container["livenessProbe"]
    assert liveness["httpGet"] == {"path": "/healthz", "port": "http"}
    assert liveness["initialDelaySeconds"] >= 5
    assert liveness["periodSeconds"] >= 5

    assert container["envFrom"] == [{"secretRef": {"name": "dataops-harness-approval-secrets"}}]
    env_items = container["env"]
    assert len(env_items) == 1
    env_item = env_items[0]
    assert env_item["name"] == "FEISHU_API_BASE_URL"
    assert "value" not in env_item
    assert env_item["valueFrom"]["configMapKeyRef"] == {
        "name": "dataops-harness-approval-config",
        "key": "feishu-api-base-url",
        "optional": True,
    }

    container_security = container["securityContext"]
    assert container_security["allowPrivilegeEscalation"] is False
    assert container_security["readOnlyRootFilesystem"] is True
    assert container_security["capabilities"]["drop"] == ["ALL"]

    resources = container["resources"]
    assert resources["requests"]["cpu"] and resources["requests"]["memory"]
    assert resources["limits"]["cpu"] and resources["limits"]["memory"]

    volumes = {volume["name"]: volume for volume in pod_spec["volumes"]}
    assert volumes["runs"]["persistentVolumeClaim"]["claimName"] == "dataops-harness-runs"
    assert volumes["workspace"]["persistentVolumeClaim"]["claimName"] == "dataops-harness-workspace"
    assert volumes["tmp"]["emptyDir"] == {}
    mounts = {mount["name"]: mount["mountPath"] for mount in container["volumeMounts"]}
    assert mounts == {"runs": "/data/runs", "workspace": "/data/workspace", "tmp": "/tmp"}

    assert service["metadata"]["name"] == "dataops-harness-approval"
    assert service["spec"]["type"] == "ClusterIP"
    assert service["spec"]["selector"] == labels
    assert service["spec"]["ports"] == [
        {"name": "http", "port": 8787, "targetPort": "http", "protocol": "TCP"}
    ]


def test_kind_emulator_manifest_and_configmap_match_script() -> None:
    documents = _yaml_documents("deploy/k8s/kind/feishu-emulator.yaml")
    assert [document["kind"] for document in documents] == [
        "ConfigMap",
        "Deployment",
        "Service",
    ]
    config_map, deployment, service = documents
    script_path = REPO_ROOT / "deploy/k8s/kind/feishu_emulator.py"
    script_text = script_path.read_text(encoding="utf-8")
    assert config_map["metadata"]["name"] == "feishu-emulator-script"
    assert config_map["data"]["feishu_emulator.py"].rstrip("\n") == script_text.rstrip("\n")

    labels = {
        "app.kubernetes.io/name": "feishu-emulator",
        "app.kubernetes.io/component": "approval-emulator",
    }
    assert deployment["metadata"]["name"] == "feishu-emulator"
    assert deployment["metadata"]["labels"] == labels
    assert deployment["spec"]["replicas"] == 1
    assert deployment["spec"]["selector"]["matchLabels"] == labels
    pod_template = deployment["spec"]["template"]
    assert pod_template["metadata"]["labels"] == labels
    pod_spec = pod_template["spec"]
    assert pod_spec["securityContext"]["runAsNonRoot"] is True
    assert pod_spec["securityContext"]["runAsUser"] == 10001
    assert pod_spec["securityContext"]["runAsGroup"] == 10001
    assert pod_spec["securityContext"]["seccompProfile"] == {"type": "RuntimeDefault"}

    container = pod_spec["containers"][0]
    assert container["image"] == "dataops-harness:0.4.0"
    assert container["command"] == [
        "/app/.venv/bin/python",
        "/opt/emulator/feishu_emulator.py",
    ]
    env = {item["name"]: item.get("value") for item in container["env"]}
    assert env["EMULATOR_PORT"] == "9000"
    assert container["ports"] == [{"name": "http", "containerPort": 9000, "protocol": "TCP"}]
    assert container["readinessProbe"]["httpGet"] == {"path": "/healthz", "port": "http"}
    assert container["livenessProbe"]["httpGet"] == {"path": "/healthz", "port": "http"}
    security = container["securityContext"]
    assert security["allowPrivilegeEscalation"] is False
    assert security["readOnlyRootFilesystem"] is True
    assert security["capabilities"]["drop"] == ["ALL"]

    mounts = container["volumeMounts"]
    script_mount = next(mount for mount in mounts if mount["mountPath"] == "/opt/emulator")
    assert script_mount["name"] == "emulator-script"
    assert script_mount["readOnly"] is True
    volumes = {volume["name"]: volume for volume in pod_spec["volumes"]}
    config_volume = volumes["emulator-script"]["configMap"]
    assert config_volume["name"] == "feishu-emulator-script"
    assert config_volume["items"] == [{"key": "feishu_emulator.py", "path": "feishu_emulator.py"}]

    assert service["metadata"]["name"] == "feishu-emulator"
    assert service["spec"]["type"] == "ClusterIP"
    assert service["spec"]["selector"] == labels
    assert service["spec"]["ports"] == [
        {"name": "http", "port": 9000, "targetPort": "http", "protocol": "TCP"}
    ]


def test_kind_approval_ci_job_contract() -> None:
    ci_path = REPO_ROOT / ".github/workflows/ci.yml"
    ci_text = ci_path.read_text(encoding="utf-8")
    workflow = yaml.safe_load(ci_text)
    assert isinstance(workflow, dict)
    assert "continue-on-error" not in ci_text
    job = workflow["jobs"]["kind-approval"]
    assert job["runs-on"] == "ubuntu-latest"
    assert job["timeout-minutes"] == 30
    steps = job["steps"]

    checkout = next(step for step in steps if step.get("uses") == "actions/checkout@v7")
    assert checkout["with"]["fetch-depth"] == 0
    setup_java = next(step for step in steps if step.get("uses") == "actions/setup-java@v6")
    assert setup_java["with"] == {"distribution": "temurin", "java-version": "17"}
    setup_uv = next(step for step in steps if step.get("uses") == "astral-sh/setup-uv@v5")
    assert setup_uv["with"]["enable-cache"] is True
    cache = next(step for step in steps if step.get("uses") == "actions/cache@v6")
    assert cache["with"]["path"] == "~/.ivy2"

    run_script = "\n".join(str(step.get("run", "")) for step in steps)
    for command in (
        "uv python install 3.12",
        "uv sync --locked --python 3.12",
        "uv run python benchmarks/reset_env.py --seed 42 --orders 6000 --users 1000",
        "docker build --tag dataops-harness:0.4.0 .",
        "kind load docker-image dataops-harness:0.4.0 --name dataops-approval",
    ):
        assert command in run_script

    kind_step = next(step for step in steps if step.get("uses") == "helm/kind-action@v1.15.2")
    assert kind_step["with"] == {
        "version": "v0.33.0",
        "cluster_name": "dataops-approval",
        "wait": "120s",
    }

    e2e_step = next(step for step in steps if "tests/kind_approval_e2e.py" in step.get("run", ""))
    e2e_command = e2e_step["run"]
    for argument in (
        "--cluster dataops-approval",
        "--image dataops-harness:0.4.0",
        "--manifest deploy/k8s/daemon.yaml",
        "--emulator-manifest deploy/k8s/kind/feishu-emulator.yaml",
        '--fixture-dir "$RUNNER_TEMP/dataops-kind-e2e"',
        "--health-timeout 10",
        '--evidence-file "$RUNNER_TEMP/kind-approval-evidence.json"',
    ):
        assert argument in e2e_command

    upload = next(step for step in steps if step.get("uses") == "actions/upload-artifact@v7")
    assert upload["if"] == "always()"
    assert upload["with"]["name"] == "kind-approval-evidence"
    assert "kind-approval-evidence.json" in upload["with"]["path"]
    assert upload["with"]["if-no-files-found"] == "ignore"

    diagnostics = next(
        step for step in steps if step.get("name") == "Collect kind approval diagnostics"
    )
    assert diagnostics["if"] == "failure()"
    for command in (
        "kubectl logs deployment/dataops-harness-approval",
        "cat /data/runs/feishu_callbacks.jsonl",
        "git -C /data/workspace status --short",
        "ls -ld /tmp /tmp/.duckdb",
    ):
        assert command in diagnostics["run"]

    e2e_source = (REPO_ROOT / "tests/kind_approval_e2e.py").read_text(encoding="utf-8")
    assert 'kubectl("apply", "-f", str(manifest), timeout=60.0)' in e2e_source
    assert "callbacks={audits[-3:]}" in e2e_source
    gate_source = e2e_source.split("def run_kind_gate(", 1)[1]
    assert gate_source.index("refresh_container_dbt_views(pod)") < gate_source.index(
        "approve_status, approve_payload, _ = http_json_request("
    )


def test_kind_gate_refreshes_container_dbt_views(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[tuple[str, ...], dict[str, object]]] = []

    def fake_kubectl(*args: str, **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append((args, kwargs))
        return subprocess.CompletedProcess(["kubectl", *args], 0, "", "")

    monkeypatch.setattr(_E2E, "kubectl", fake_kubectl)
    _E2E.refresh_container_dbt_views("approval-pod-0")

    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args[:5] == ("exec", "approval-pod-0", "--", "/bin/sh", "-c")
    shell_command = args[-1]
    assert "cd /data/workspace/dbt_project" in shell_command
    assert (
        "DATAOPS_DUCKDB_PATH=/data/workspace/lakehouse/prod/mart/warehouse.duckdb" in shell_command
    )
    assert "DATAOPS_PROD_SILVER_DIR=/data/workspace/lakehouse/prod/silver" in shell_command
    assert "DBT_PARTIAL_PARSE=false" in shell_command
    assert "/app/.venv/bin/dbt run --full-refresh --profiles-dir ." in shell_command
    assert kwargs == {"timeout": 120.0}


def test_e2e_helpers_build_signed_card_action_and_validate_health_budget() -> None:
    packet = _make_packet()
    card = _approval_card(packet)
    for secret in (APPROVAL_SECRET, APP_SECRET, VERIFICATION_TOKEN, ENCRYPT_KEY):
        assert secret not in json.dumps(card)

    approve_value = _E2E.extract_button_value(card, "approve")
    reject_value = _E2E.extract_button_value(card, "reject")
    approve_action = verify_feishu_action_value(approve_value, secret=APPROVAL_SECRET)
    reject_action = verify_feishu_action_value(reject_value, secret=APPROVAL_SECRET)
    assert approve_action.run_id == RUN_ID
    assert approve_action.incident_id == INCIDENT_ID
    assert approve_action.approval_packet_hash == approval_packet_hash(packet)
    assert approve_action.decision == "approve"
    assert reject_action.decision == "reject"
    assert approve_action.nonce != reject_action.nonce

    with pytest.raises(ValueError):
        _E2E.extract_button_value(card, "abstain")
    with pytest.raises(TypeError):
        _E2E.extract_button_value({"body": {}}, "approve")

    event = _E2E.build_card_action_event(
        approve_value,
        chat_id=CHAT_ID,
        actor=ACTOR,
        verification_token=VERIFICATION_TOKEN,
        event_id="evt-release-1",
        message_id="om_release_1",
        app_id=APP_ID,
    )
    assert event == {
        "schema": "2.0",
        "header": {
            "event_id": "evt-release-1",
            "event_type": "card.action.trigger",
            "app_id": APP_ID,
            "token": VERIFICATION_TOKEN,
        },
        "event": {
            "operator": {"open_id": ACTOR},
            "action": {"tag": "button", "value": approve_value},
            "context": {"open_message_id": "om_release_1", "open_chat_id": CHAT_ID},
        },
    }

    raw_body, headers = _E2E.build_signed_card_action_callback(
        event,
        encrypt_key=ENCRYPT_KEY,
        timestamp="1700000000",
        request_nonce="request-nonce-release-1",
    )
    verify_feishu_request_signature(
        headers,
        raw_body,
        ENCRYPT_KEY,
        now=1700000000.0,
    )
    outer = json.loads(raw_body.decode("utf-8"))
    assert set(outer) == {"encrypt"}
    assert decrypt_feishu_payload(outer["encrypt"], ENCRYPT_KEY) == event

    tampered = raw_body[:-1] + (b"x" if raw_body[-1:] != b"x" else b"y")
    with pytest.raises(FeishuProtocolError) as exc_info:
        verify_feishu_request_signature(
            headers,
            tampered,
            ENCRYPT_KEY,
            now=1700000000.0,
        )
    assert exc_info.value.code == "invalid_signature"

    plain_body, plain_headers = _E2E.build_signed_card_action_callback(
        event,
        encrypt_key=ENCRYPT_KEY,
        encrypt=False,
        timestamp="1700000000",
        request_nonce="request-nonce-release-plain",
    )
    verify_feishu_request_signature(
        plain_headers,
        plain_body,
        ENCRYPT_KEY,
        now=1700000000.0,
    )
    assert json.loads(plain_body.decode("utf-8")) == event

    _E2E.assert_health_budget(9.99, 10.0)
    with pytest.raises(AssertionError):
        _E2E.assert_health_budget(10.0, 10.0)
    with pytest.raises(ValueError):
        _E2E.assert_health_budget(-1.0, 10.0)

    args = _E2E.build_parser().parse_args([])
    assert args.cluster == "dataops-approval"
    assert args.image == "dataops-harness:0.4.0"
    assert args.manifest == Path("deploy/k8s/daemon.yaml")
    assert args.emulator_manifest == Path("deploy/k8s/kind/feishu-emulator.yaml")
    assert args.emulator_script == Path("deploy/k8s/kind/feishu_emulator.py")
    assert args.health_timeout == 10.0
    assert args.fixture_only is False

    support = _E2E.build_support_manifests(
        approval_secret=APPROVAL_SECRET,
        app_id=APP_ID,
        app_secret=APP_SECRET,
        verification_token=VERIFICATION_TOKEN,
        encrypt_key=ENCRYPT_KEY,
        approval_chat_id=CHAT_ID,
        emulator_script_text="print('emulator')\n",
    )
    by_kind_name = {(doc["kind"], doc["metadata"]["name"]): doc for doc in support}
    secret = by_kind_name[("Secret", "dataops-harness-approval-secrets")]
    assert secret["stringData"]["DATAOPS_HARNESS_APPROVAL_SECRET"] == APPROVAL_SECRET
    assert secret["stringData"]["FEISHU_ENCRYPT_KEY"] == ENCRYPT_KEY
    config_map = by_kind_name[("ConfigMap", "dataops-harness-approval-config")]
    assert config_map["data"]["feishu-api-base-url"] == "http://feishu-emulator:9000"
    script_config = by_kind_name[("ConfigMap", "feishu-emulator-script")]
    assert script_config["data"]["feishu_emulator.py"] == "print('emulator')\n"
    runs_pv = by_kind_name[("PersistentVolume", "dataops-harness-runs-pv")]
    assert runs_pv["spec"]["hostPath"]["path"] == "/var/dataops-kind-e2e/runs"
    runs_pvc = by_kind_name[("PersistentVolumeClaim", "dataops-harness-runs")]
    assert runs_pvc["spec"]["volumeName"] == "dataops-harness-runs-pv"
    assert runs_pvc["spec"]["storageClassName"] == ""

    _E2E.assert_no_secret_in_evidence({"ready_seconds": 1.2}, [APPROVAL_SECRET])
    with pytest.raises(AssertionError):
        _E2E.assert_no_secret_in_evidence({"detail": APPROVAL_SECRET}, [APPROVAL_SECRET])


def test_kind_fixture_refuses_to_replace_unmarked_directory(tmp_path: Path) -> None:
    protected = tmp_path / "existing-directory"
    protected.mkdir()
    sentinel = protected / "keep.txt"
    sentinel.write_text("keep\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Refusing to replace existing non-fixture directory"):
        _E2E.build_fixture(protected, run_id=RUN_ID, incident_id=INCIDENT_ID)

    assert sentinel.read_text(encoding="utf-8") == "keep\n"


def test_feishu_emulator_openapi_send_card_and_inspection() -> None:
    server = _EMULATOR.create_emulator_server("127.0.0.1", 0)
    host, port = server.server_address[:2]
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    try:
        base_url = f"http://{host}:{port}"
        config = FeishuConfig(
            app_id=APP_ID,
            app_secret=APP_SECRET,
            verification_token=VERIFICATION_TOKEN,
            encrypt_key=ENCRYPT_KEY,
            approval_chat_id=CHAT_ID,
            api_base_url=base_url,
        )
        client = FeishuOpenApiClient(config, timeout_seconds=5.0)
        card = _approval_card(_make_packet())
        message_id = client.send_card(
            CHAT_ID,
            card,
            uuid="dataops-release-test-uuid",
        )
        assert message_id == "om_kind_e2e_0001"

        messages = _http_json("GET", f"{base_url}/messages")
        assert len(messages["messages"]) == 1
        record = messages["messages"][0]
        assert record["chat_id"] == CHAT_ID
        assert record["message_id"] == message_id
        assert record["uuid"] == "dataops-release-test-uuid"
        assert record["card"] == json.loads(json.dumps(card))
        assert record["card"]["schema"] == "2.0"
        assert _http_json("GET", f"{base_url}/healthz") == {"status": "ok"}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


def test_approval_plane_adr_and_container_runbook_contract() -> None:
    adr_path = REPO_ROOT / "docs/adr/0007-approval-plane.md"
    assert adr_path.is_file()
    adr_text = adr_path.read_text(encoding="utf-8")
    assert _frontmatter(adr_text).get("status") == "accepted"
    lower_adr = adr_text.lower()
    for term in (
        "threat model",
        "internet",
        "forged",
        "replayed",
        "expired",
        "confused deputy",
        "secret leakage",
        "malformed json",
        "aes",
        "oversized",
        "untrusted patch",
        "token lifecycle",
        "hmac-sha256",
        "verify signature before decrypt",
        "ttl",
        "fresh card",
        "rotation",
        "verification token",
        "encrypt key",
        "idempotency",
        "fileapprovalstore",
        "per-run lock",
        "duplicate",
        "zero effects",
        "single approval effect",
        "feishu_callbacks.jsonl",
        "applied",
        "replayed",
        "rejected",
        "approval_decisions.jsonl",
        "redaction",
        "raw bodies",
        "single image",
        "non-root",
        "read-only root filesystem",
        "persistentvolumeclaim",
        "/healthz",
        "single writer",
        "single replica",
        "kind",
        "alternatives considered",
    ):
        assert term in lower_adr, f"ADR-0007 is missing required coverage: {term}"

    runbook_path = REPO_ROOT / "docs/runbooks/feishu-approval.md"
    runbook_text = runbook_path.read_text(encoding="utf-8")
    lower_runbook = runbook_text.lower()
    for term in (
        "feishu approval cards runbook",
        "local signed emulator verification",
        "github codespaces live smoke",
        "docker build",
        "docker run",
        "kubectl apply -f deploy/k8s/daemon.yaml",
        "dataops-harness:0.4.0",
        "kind",
        "healthz",
        "dataops-harness-approval-secrets",
        "feishu_api_base_url",
        "persistentvolumeclaim",
        "kubectl port-forward",
        "kubectl logs",
        "imagepullbackoff",
        "crashloopbackoff",
        "pending",
        "readiness",
    ):
        assert term in lower_runbook, f"Feishu runbook is missing required coverage: {term}"


def test_readme_release_notes_and_version_metadata() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for term in (
        "Dockerfile",
        "deploy/k8s/daemon.yaml",
        "docs/adr/0007-approval-plane.md",
        "docs/adr/0008-remote-spark-backends.md",
        "docs/runbooks/feishu-approval.md",
        "docs/runbooks/kubernetes-spark.md",
        "docs/releases/v0.3.0.md",
        "docs/releases/v0.3.1.md",
        "docs/releases/v0.3.2.md",
        "docs/releases/v0.3.3.md",
        "docs/releases/v0.4.0.md",
        "docker build --tag dataops-harness:0.4.0 .",
        "kubectl apply -f deploy/k8s/daemon.yaml",
        "deploy/k8s/spark-rbac.yaml",
        "kind-kubernetes-spark",
        "/healthz",
        "34 pytest modules",
    ):
        assert term in readme, f"README is missing required content: {term}"
    assert "33 pytest modules" not in readme

    release_path = REPO_ROOT / "docs/releases/v0.3.0.md"
    assert release_path.is_file()
    release_text = release_path.read_text(encoding="utf-8")
    for term in (
        "v0.3.0",
        "ApprovalStore",
        "signed approval",
        "HTTP approval daemon",
        "Feishu",
        "formal",
        "554",
        "1468",
        "13",
        "9",
        "12",
        "Dockerfile",
        "Kubernetes",
        "kind-approval",
        "10s",
        "p95",
        "500",
        "1s",
        "kind-approval-evidence",
        "#46",
        "#38",
        "annotated tag",
    ):
        assert term.lower() in release_text.lower(), f"Release notes missing: {term}"

    adr_text = (REPO_ROOT / "docs/adr/0007-approval-plane.md").read_text(encoding="utf-8")
    runbook_text = (REPO_ROOT / "docs/runbooks/feishu-approval.md").read_text(encoding="utf-8")
    for document in (adr_text, runbook_text, readme, release_text):
        normalized = document.lower()
        for issue_number in ("46", "38"):
            assert f"closes #{issue_number}" not in normalized
            assert f"fixes #{issue_number}" not in normalized
            assert f"resolves #{issue_number}" not in normalized

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == "0.4.0"
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    project_packages = [
        package for package in lock["package"] if package.get("name") == "dataops-harness"
    ]
    assert len(project_packages) == 1
    assert project_packages[0]["version"] == "0.4.0"


def test_remote_spark_adr_runbook_release_notes_and_drift_watch() -> None:
    adr_path = REPO_ROOT / "docs/adr/0008-remote-spark-backends.md"
    assert adr_path.is_file()
    adr_text = adr_path.read_text(encoding="utf-8")
    assert _frontmatter(adr_text).get("status") == "accepted"
    lower_adr = adr_text.lower()
    for term in (
        "remote spark boundary",
        "deterministic identity",
        "kubernetes job lifecycle",
        "cleanup semantics",
        "uid ownership",
        "preconditions.uid",
        "ownerreference",
        "same-name",
        "cancel and timeout ordering",
        "fetch_logs",
        "fetch_metrics",
        "teardown",
        "namespace-scoped",
        "role",
        "rolebinding",
        "no `clusterrole`",
        "pods/exec",
        "spark_metrics.json",
        "exact raw utf-8 bytes",
        "kind live gate",
        "30-second target",
        "60 seconds",
        "alternatives considered",
    ):
        assert term in lower_adr, f"ADR-0008 is missing required coverage: {term}"

    runbook_path = REPO_ROOT / "docs/runbooks/kubernetes-spark.md"
    assert runbook_path.is_file()
    runbook_text = runbook_path.read_text(encoding="utf-8")
    lower_runbook = runbook_text.lower()
    for term in (
        "kubernetes remote spark backend runbook",
        "## setup",
        "docker build --tag dataops-harness:0.4.0 .",
        "deploy/k8s/spark-rbac.yaml",
        "namespace-scoped rbac",
        "dataops-harness-spark-controller",
        "dataops-harness-spark-runner",
        "no `clusterrole`",
        "pods/exec",
        "kind create cluster --name dataops-kubernetes-spark",
        "kind load docker-image dataops-harness:0.4.0 --name dataops-kubernetes-spark",
        "tests/kind_kubernetes_spark_e2e.py",
        "kind-kubernetes-spark",
        "kubectl auth can-i",
        "submit -> pod running",
        "60 seconds",
        "troubleshooting",
    ):
        assert term in lower_runbook, f"Kubernetes Remote Spark runbook missing: {term}"

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8").lower()
    for term in (
        "## remote spark backends",
        "deploy/k8s/spark-rbac.yaml",
        "dataops-harness-spark-controller",
        "dataops-harness-spark-runner",
        "tests/kind_kubernetes_spark_e2e.py",
        "kind-kubernetes-spark",
        "docs/adr/0008-remote-spark-backends.md",
        "docs/runbooks/kubernetes-spark.md",
        "docs/releases/v0.3.1.md",
        "docs/releases/v0.3.2.md",
        "docs/releases/v0.3.3.md",
    ):
        assert term in readme, f"README Remote Spark coverage missing: {term}"

    release_path = REPO_ROOT / "docs/releases/v0.3.1.md"
    assert release_path.is_file()
    release_text = release_path.read_text(encoding="utf-8")
    lower_release = release_text.lower()
    for term in (
        "v0.3.1",
        "remote spark",
        "remotesparkbackend",
        "namespace-scoped",
        "pods/exec",
        "spark_metrics.json",
        "crlf",
        "cleanup",
        "kind-kubernetes-spark",
        "30s target",
        "60s hard limit",
        "554",
        "1468",
        "13",
        "9",
        "12",
        "kind-kubernetes-spark-evidence",
        "annotated tag",
        "#49",
        "#39",
    ):
        assert term in lower_release, f"v0.3.1 release notes missing: {term}"

    for document in (adr_text, runbook_text, readme, release_text):
        normalized = document.lower()
        for issue_number in ("48", "49"):
            assert f"closes #{issue_number}" not in normalized
            assert f"fixes #{issue_number}" not in normalized
            assert f"resolves #{issue_number}" not in normalized

    formal_md = (
        REPO_ROOT / ".agents/skills/verify-run-state-machine/SKILL.md"
    ).read_text(encoding="utf-8")
    for watched_path in (
        "src/adapters/remote_spark.py",
        "src/adapters/kubernetes_spark.py",
        "src/adapters/kubernetes_spark_runner.py",
        "src/adapters/databricks_spark.py",
    ):
        assert watched_path in formal_md
        assert (REPO_ROOT / watched_path).is_file()
    sync_match = re.search(
        r"\*\*Last Verified Sync Commit\*\*:\s*`([0-9a-f]{7,40})`", formal_md
    )
    assert sync_match is not None
    sync_sha = sync_match.group(1)
    ancestor = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "merge-base", "--is-ancestor", "dfd8d03", sync_sha],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ancestor.returncode == 0, f"Sync commit {sync_sha} must descend from dfd8d03."


def test_databricks_release_gate_docs_and_workflow() -> None:
    workflow_path = REPO_ROOT / ".github/workflows/databricks-live.yml"
    assert workflow_path.is_file()
    workflow = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
    triggers = workflow.get("on", workflow.get(True, {}))
    assert "workflow_dispatch" in triggers
    assert triggers["push"]["tags"] == ["v0.3.2"]
    assert workflow["permissions"] == {"contents": "read"}
    assert workflow["concurrency"]["cancel-in-progress"] is False
    job = workflow["jobs"]["databricks-live"]
    assert job["timeout-minutes"] == 30
    steps = job["steps"]
    secret_check = next(
        step for step in steps if step.get("name") == "Verify Databricks secrets are configured"
    )
    assert "DATABRICKS_HOST" in secret_check["run"]
    assert "DATABRICKS_TOKEN" in secret_check["run"]
    assert "exit 1" in secret_check["run"]
    upload = next(step for step in steps if step.get("uses") == "actions/upload-artifact@v7")
    assert upload["if"] == "always()"
    assert upload["with"]["name"] == "databricks-live-evidence"

    adr_text = (REPO_ROOT / "docs/adr/0008-remote-spark-backends.md").read_text(encoding="utf-8")
    assert "## Databricks Free Edition Backend" in adr_text
    assert "databricks-live.yml" in adr_text
    assert "databricks_spark.py" in adr_text

    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for term in (
        "### Databricks Free Edition",
        "DATABRICKS_HOST",
        "DATABRICKS_TOKEN",
        "databricks-live.yml",
        "docs/releases/v0.3.2.md",
        "docs/spikes/databricks-free-edition.md",
    ):
        assert term in readme_text

    release_text = (REPO_ROOT / "docs/releases/v0.3.2.md").read_text(encoding="utf-8")
    for term in ("v0.3.2", "databricks-live.yml", "databricks-live-evidence", "#51", "#40"):
        assert term in release_text


def test_clickhouse_adr_runbook_release_notes_and_drift_watch() -> None:
    adr_path = REPO_ROOT / "docs/adr/0009-clickhouse-shadow-backend.md"
    assert adr_path.is_file()
    adr_text = adr_path.read_text(encoding="utf-8")
    assert _frontmatter(adr_text).get("status") == "accepted"
    lower_adr = adr_text.lower()
    for term in (
        "shadow.connection_env",
        "shadow.schema_prefix",
        "shadow.max_scan_rows",
        "shadow.max_scan_bytes",
        "dbt_started",
        "explain estimate",
        "system.parts",
        "read_overflow_mode=throw",
        "x-clickhouse-key",
        "promotion caveats",
        "github_pr",
        "local_replay",
        "diagnosis-only mode",
        "clickhouse/clickhouse-server:24.8",
        "180 s",
        "30 s",
    ):
        assert term in lower_adr, f"ADR-0009 missing required coverage: {term}"

    runbook_text = (REPO_ROOT / "docs/runbooks/clickhouse-shadow.md").read_text(encoding="utf-8").lower()
    for term in (
        "shadow.max_scan_rows",
        "shadow.max_scan_bytes",
        "## isolation and teardown",
        "## promotion caveats",
        "dbt_started",
        "local_replay",
        "../adr/0009-clickhouse-shadow-backend.md",
    ):
        assert term in runbook_text, f"ClickHouse runbook missing: {term}"

    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8").lower()
    for term in (
        "## clickhouse shadow backend",
        "docs/adr/0009-clickhouse-shadow-backend.md",
        "docs/runbooks/clickhouse-shadow.md",
        "docs/releases/v0.3.3.md",
        "max_scan_rows",
        "max_scan_bytes",
        "promotion caveats",
    ):
        assert term in readme_text, f"README missing ClickHouse coverage: {term}"

    release_text = (REPO_ROOT / "docs/releases/v0.3.3.md").read_text(encoding="utf-8")
    for term in ("v0.3.3", "ADR-0009", "clickhouse-shadow", "#53", "#41", "#36"):
        assert term in release_text

    formal_md = (REPO_ROOT / ".agents/skills/verify-run-state-machine/SKILL.md").read_text(
        encoding="utf-8"
    )
    assert "src/adapters/clickhouse_adapter.py" in formal_md


def test_v040_release_notes_and_verifier_docs() -> None:
    release_path = REPO_ROOT / "docs/releases/v0.4.0.md"
    assert release_path.is_file()
    release_text = release_path.read_text(encoding="utf-8")
    for term in (
        "v0.4.0",
        "ed1d5be",
        "opencode_go_ds_max",
        "verify-dataops-harness",
        "approval_daemon.json",
        "remote_spark_e2e.json",
        "clickhouse_e2e.json",
        "--skip-clickhouse",
        "#97",
        "#100",
        "#101",
        "#103",
        "#104",
        "#105",
        "#106",
    ):
        assert term in release_text, f"v0.4.0 release notes missing: {term}"

    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for term in (
        "docs/releases/v0.4.0.md",
        "doctor.json",
        "cli_lifecycle.json",
        "formal_check.json",
        "approval_daemon.json",
        "remote_spark_e2e.json",
        "clickhouse_e2e.json",
        "ablation_report.md",
        "external_e2e.json",
        "verification_summary.md",
    ):
        assert term in readme_text, f"README missing v0.4.0 verifier/release term: {term}"
