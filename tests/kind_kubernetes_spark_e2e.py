#!/usr/bin/env python3
"""Kind live gate for the namespace-scoped Kubernetes RemoteSparkBackend.

The harness applies the real RBAC manifest, verifies the runtime image is
preloaded on every kind node, drives real Kubernetes Jobs through the existing
RemoteSparkShadowBackend lifecycle, and captures raw Pod logs plus the exact
Spark metrics ConfigMap payload before cleanup.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import secrets
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import yaml

from src.adapters.kubernetes_spark import (
    COMPONENT_LABEL,
    MANAGED_LABEL,
    METRICS_CONFIGMAP_KEY,
    NAME_LABEL,
    PAYLOAD_HASH_ANNOTATION,
    POD_JOB_LABEL,
    KubernetesSparkBackend,
    KubernetesSparkPodConfig,
    KubernetesVolumeMountConfig,
    SubprocessKubectlTransport,
    artifact_configmap_name,
)
from src.adapters.remote_spark import (
    RemoteSparkJobHandle,
    RemoteSparkJobRequest,
    RemoteSparkJobState,
    RemoteSparkJobStatus,
    RemoteSparkShadowBackend,
    RemoteSparkTransportError,
)
from src.core.project import ResolvedProject

DEFAULT_CLUSTER = "dataops-kubernetes-spark"
DEFAULT_IMAGE = "dataops-harness:0.3.3"
DEFAULT_NAMESPACE = "dataops-spark"
DEFAULT_RBAC_MANIFEST = "deploy/k8s/spark-rbac.yaml"
DEFAULT_FIXTURE_DIR = "deploy/k8s/kind/kubernetes-spark-fixture"
DEFAULT_ARTIFACT_DIR = ".kind-kubernetes-spark-evidence"
SOURCE_CONFIGMAP_NAME = "dataops-kind-spark-source"
CONTROLLER_SERVICE_ACCOUNT = "dataops-harness-spark-controller"
RUNNER_SERVICE_ACCOUNT = "dataops-harness-spark-runner"
TARGET_SECONDS = 30.0
HARD_LIMIT_SECONDS = 60.0
DEFAULT_TIMEOUT_SECONDS = 75.0
DEFAULT_HOLD_SECONDS = 240.0
METRICS_SCHEMA = "dataops.kubernetes-spark.kind-metrics.v1"
SPARK_ACTION = "read_csv_group_by_region_write_parquet"
EXPECTED_REGIONS = {
    "DE": {"sale_count": 3, "total_amount_cents": 2300},
    "JP": {"sale_count": 2, "total_amount_cents": 10050},
    "US": {"sale_count": 3, "total_amount_cents": 3500},
}

EXPECTED_ROLE_RULES: dict[str, dict[tuple[str, str], frozenset[str]]] = {
    CONTROLLER_SERVICE_ACCOUNT: {
        ("batch", "jobs"): frozenset({"create", "get", "patch", "delete"}),
        ("", "pods"): frozenset({"get", "list", "delete"}),
        ("", "pods/log"): frozenset({"get"}),
        ("", "configmaps"): frozenset({"create", "delete", "get", "update"}),
        ("rbac.authorization.k8s.io", "roles"): frozenset({"create", "delete", "get"}),
        ("rbac.authorization.k8s.io", "rolebindings"): frozenset({"create", "delete", "get"}),
    },
    # The runner gets only per-Job resourceName-scoped RoleBindings at submit time.
    RUNNER_SERVICE_ACCOUNT: {},
}

_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}")
_AUTHORIZATION_LINE_RE = re.compile(r"(?im)^(\s*authorization\s*[:=]\s*).+$")
_SECRET_KV_RE = re.compile(
    r"(?i)\b(access[_-]?token|refresh[_-]?token|password|passwd|client[_-]?secret|"
    r"api[_-]?key|secret|token|authorization)"
    r"\b(\s*[:=]\s*)(['\"]?)([^'\"\s,;}]+)"
)
_SENSITIVE_KEY_NAMES = frozenset(
    {
        "access_token",
        "api_key",
        "apikey",
        "authorization",
        "bearer",
        "client_secret",
        "password",
        "passwd",
        "refresh_token",
        "secret",
        "token",
    }
)


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


ExecFn = Callable[[Sequence[str], str | None, float], CommandResult]


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _redact_kv(match: re.Match[str]) -> str:
    return f"{match.group(1)}{match.group(2)}{match.group(3)}[REDACTED]"


def sanitize_text(text: str) -> str:
    """Redact bearer tokens and key/value secrets from diagnostics and artifacts."""

    cleaned = _AUTHORIZATION_LINE_RE.sub(r"\1[REDACTED]", text)
    cleaned = _BEARER_RE.sub("Bearer [REDACTED]", cleaned)
    return _SECRET_KV_RE.sub(_redact_kv, cleaned)


def sanitize_json(value: Any) -> Any:
    """Recursively sanitize an evidence structure before writing it to disk."""

    if isinstance(value, Mapping):
        sanitized: dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key)
            normalized = key_text.lower().replace("-", "_")
            if normalized in _SENSITIVE_KEY_NAMES:
                sanitized[key_text] = "[REDACTED]"
            else:
                sanitized[key_text] = sanitize_json(item)
        return sanitized
    if isinstance(value, list):
        return [sanitize_json(item) for item in value]
    if isinstance(value, tuple):
        return [sanitize_json(item) for item in value]
    if isinstance(value, str):
        return sanitize_text(value)
    return value


def assert_no_secret_in_value(value: Any, secret_values: Sequence[str]) -> None:
    serialized = json.dumps(sanitize_json(value), ensure_ascii=False, sort_keys=True)
    for secret in secret_values:
        if secret and secret in serialized:
            raise AssertionError("Runtime credential leaked into evidence or diagnostics")


def execute(
    argv: Sequence[str],
    input_text: str | None = None,
    timeout: float = 60.0,
) -> CommandResult:
    """Run a bounded subprocess and return captured text output."""

    command = [str(item) for item in argv]
    try:
        completed = subprocess.run(
            command,
            input=input_text,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(f"Required executable not found: {command[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Command timed out after {timeout:.1f}s: {command[0]}") from exc
    return CommandResult(
        returncode=int(completed.returncode),
        stdout=completed.stdout or "",
        stderr=completed.stderr or "",
    )


def _call_exec(
    exec_fn: ExecFn,
    argv: Sequence[str],
    input_text: str | None,
    timeout: float,
) -> CommandResult:
    return exec_fn([str(item) for item in argv], input_text, timeout)


class KubectlClient:
    """Bounded kubectl wrapper that always targets one explicit context."""

    def __init__(
        self,
        *,
        context: str | None,
        kubeconfig: Path | None = None,
        exec_fn: ExecFn = execute,
    ) -> None:
        self.context = context
        self.kubeconfig = kubeconfig
        self._exec_fn = exec_fn

    def command(self, *args: str) -> list[str]:
        command = ["kubectl"]
        if self.kubeconfig is not None:
            command.extend(["--kubeconfig", str(self.kubeconfig)])
        if self.context:
            command.extend(["--context", self.context])
        command.extend(str(arg) for arg in args)
        return command

    def run(
        self,
        *args: str,
        input_text: str | None = None,
        timeout: float = 60.0,
        check: bool = True,
    ) -> CommandResult:
        result = _call_exec(self._exec_fn, self.command(*args), input_text, timeout)
        if check and result.returncode != 0:
            detail = sanitize_text((result.stderr or result.stdout or "").strip())
            if len(detail) > 1200:
                detail = detail[:1200] + "..."
            raise RuntimeError(
                f"kubectl {' '.join(str(arg) for arg in args[:3])} failed "
                f"(rc={result.returncode}): {detail}"
            )
        return result


def normalize_image_reference(reference: str) -> str:
    """Normalize common Docker image shorthand for containerd tag comparison."""

    ref = reference.strip()
    if not ref:
        return ref
    if "@" in ref:
        name, digest = ref.split("@", 1)
        if "/" not in name:
            name = f"docker.io/library/{name}"
        return f"{name}@{digest}"
    if "/" not in ref:
        return f"docker.io/library/{ref}"
    first = ref.split("/", 1)[0]
    if "." in first or ":" in first or first == "localhost":
        return ref
    return f"docker.io/{ref}"


def resolve_kind_nodes(cluster: str, *, exec_fn: ExecFn = execute) -> list[str]:
    """Return the Docker container names that back a kind cluster."""

    result = _call_exec(exec_fn, ["kind", "get", "nodes", "--name", cluster], None, 60.0)
    if result.returncode != 0:
        detail = sanitize_text((result.stderr or result.stdout or "").strip())
        raise RuntimeError(f"kind get nodes failed for cluster {cluster!r}: {detail}")
    nodes = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not nodes:
        raise RuntimeError(f"kind cluster {cluster!r} returned no nodes")
    return nodes


def verify_image_preloaded_on_nodes(
    nodes: Sequence[str],
    image: str,
    *,
    exec_fn: ExecFn = execute,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Fail unless every kind node already contains the exact runtime image tag."""

    if not nodes:
        raise ValueError("At least one kind node is required for image verification")
    expected = normalize_image_reference(image)
    details: dict[str, dict[str, Any]] = {}
    for node in nodes:
        found = False
        source = ""
        crictl = _call_exec(
            exec_fn,
            ["docker", "exec", node, "crictl", "images", "-o", "json"],
            None,
            timeout,
        )
        if crictl.returncode == 0:
            try:
                payload = json.loads(crictl.stdout)
            except json.JSONDecodeError:
                payload = {}
            images = payload.get("images") if isinstance(payload, Mapping) else None
            for item in images if isinstance(images, list) else []:
                if not isinstance(item, Mapping):
                    continue
                tags = item.get("repoTags") or []
                for tag in tags if isinstance(tags, list) else []:
                    if isinstance(tag, str) and normalize_image_reference(tag) == expected:
                        found = True
                        source = "crictl"
                        break
                if found:
                    break
        if not found:
            ctr = _call_exec(
                exec_fn,
                ["docker", "exec", node, "ctr", "-n", "k8s.io", "images", "ls", "-q"],
                None,
                timeout,
            )
            if ctr.returncode == 0:
                for line in ctr.stdout.splitlines():
                    if normalize_image_reference(line.strip()) == expected:
                        found = True
                        source = "ctr"
                        break
        details[node] = {"preloaded": found, "source": source or "missing"}
    missing = [node for node, item in details.items() if not item["preloaded"]]
    summary = {"ok": not missing, "image": image, "nodes": details}
    if missing:
        raise RuntimeError(f"Image {image!r} is not preloaded on kind nodes: {', '.join(missing)}")
    return summary


def validate_rbac_manifest(
    manifest_path: Path,
    *,
    namespace: str = DEFAULT_NAMESPACE,
) -> dict[str, Any]:
    """Enforce that the manifest contains only the expected namespace-scoped RBAC."""

    raw = manifest_path.read_text(encoding="utf-8")
    documents = [doc for doc in yaml.safe_load_all(raw) if doc is not None]
    if not documents:
        raise AssertionError(f"RBAC manifest {manifest_path} is empty")

    namespaces: list[str] = []
    service_accounts: dict[str, Mapping[str, Any]] = {}
    roles: dict[str, dict[tuple[str, str], frozenset[str]]] = {}
    bindings: dict[str, Mapping[str, Any]] = {}
    allowed_kinds = {"Namespace", "ServiceAccount", "Role", "RoleBinding"}

    for document in documents:
        if not isinstance(document, Mapping):
            raise TypeError("RBAC manifest entry must be a mapping")
        kind = document.get("kind")
        if kind in {"ClusterRole", "ClusterRoleBinding"}:
            raise AssertionError(f"Cluster-wide RBAC resource is forbidden: {kind}")
        if kind not in allowed_kinds:
            raise AssertionError(f"Unexpected manifest kind: {kind!r}")
        metadata = document.get("metadata")
        if not isinstance(metadata, Mapping):
            raise TypeError(f"{kind} metadata must be a mapping")
        name = metadata.get("name")
        if not isinstance(name, str) or not name:
            raise AssertionError(f"{kind} is missing metadata.name")
        if kind == "Namespace":
            if name != namespace:
                raise AssertionError(f"Unexpected Namespace {name!r}; expected {namespace!r}")
            namespaces.append(name)
            continue
        if metadata.get("namespace") != namespace:
            raise AssertionError(f"{kind} {name!r} is not scoped to namespace {namespace!r}")
        if kind == "ServiceAccount":
            service_accounts[name] = document
        elif kind == "Role":
            normalized: dict[tuple[str, str], set[str]] = {}
            rules = document.get("rules")
            if not isinstance(rules, list) or not rules:
                raise AssertionError(f"Role {name!r} must define rules")
            for rule in rules:
                if not isinstance(rule, Mapping):
                    raise TypeError(f"Role {name!r} contains a non-mapping rule")
                if rule.get("resourceNames") or rule.get("nonResourceURLs"):
                    raise AssertionError(f"Role {name!r} uses unsupported rule fields")
                api_groups = rule.get("apiGroups")
                resources = rule.get("resources")
                verbs = rule.get("verbs")
                if not all(
                    isinstance(item, list) and item for item in (api_groups, resources, verbs)
                ):
                    raise AssertionError(f"Role {name!r} has an invalid RBAC rule")
                for group in api_groups:
                    for resource in resources:
                        if not isinstance(group, str) or not isinstance(resource, str):
                            raise TypeError(f"Role {name!r} has a non-string group/resource")
                        normalized.setdefault((group, resource), set()).update(
                            str(verb) for verb in verbs
                        )
            roles[name] = {key: frozenset(verbs) for key, verbs in normalized.items()}
        elif kind == "RoleBinding":
            bindings[name] = document

    if namespaces != [namespace]:
        raise AssertionError(f"Expected exactly one Namespace {namespace!r}")
    for account_name, expected_rules in EXPECTED_ROLE_RULES.items():
        if account_name not in service_accounts:
            raise AssertionError(f"Missing ServiceAccount {account_name!r}")
        if not expected_rules:
            if account_name in roles or account_name in bindings:
                raise AssertionError(
                    f"ServiceAccount {account_name!r} must not have static RBAC grants"
                )
            continue
        if account_name not in roles:
            raise AssertionError(f"Missing Role {account_name!r}")
        if account_name not in bindings:
            raise AssertionError(f"Missing RoleBinding {account_name!r}")
        if roles[account_name] != expected_rules:
            raise AssertionError(
                f"Role {account_name!r} verbs {roles[account_name]!r} do not match "
                f"least-privilege expectation {expected_rules!r}"
            )
        binding = bindings[account_name]
        role_ref = binding.get("roleRef")
        if role_ref != {
            "apiGroup": "rbac.authorization.k8s.io",
            "kind": "Role",
            "name": account_name,
        }:
            raise AssertionError(f"RoleBinding {account_name!r} has an unexpected roleRef")
        subjects = binding.get("subjects")
        if subjects != [
            {
                "kind": "ServiceAccount",
                "name": account_name,
                "namespace": namespace,
            }
        ]:
            raise AssertionError(f"RoleBinding {account_name!r} has unexpected subjects")
    if set(service_accounts) != set(EXPECTED_ROLE_RULES):
        raise AssertionError("RBAC manifest defines unexpected ServiceAccounts")
    if (
        service_accounts[CONTROLLER_SERVICE_ACCOUNT].get("automountServiceAccountToken")
        is not False
    ):
        raise AssertionError("Controller ServiceAccount must not automount a token")
    if service_accounts[RUNNER_SERVICE_ACCOUNT].get("automountServiceAccountToken") is not True:
        raise AssertionError("Runner ServiceAccount must automount its token in Job pods")
    granted_accounts = {
        account for account, rules in EXPECTED_ROLE_RULES.items() if rules
    }
    if set(roles) != granted_accounts or set(bindings) != granted_accounts:
        raise AssertionError("RBAC manifest defines unexpected Roles or RoleBindings")

    return {
        "ok": True,
        "manifest": str(manifest_path),
        "sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        "namespace": namespace,
        "namespace_scoped": True,
        "cluster_wide_resources": 0,
        "service_accounts": sorted(service_accounts),
        "rules": {
            account: {
                f"{group or 'core'}/{resource}": sorted(verbs)
                for (group, resource), verbs in sorted(roles.get(account, {}).items())
            }
            for account in EXPECTED_ROLE_RULES
        },
    }


def _service_account_identity(namespace: str, name: str) -> str:
    return f"system:serviceaccount:{namespace}:{name}"


def _rbac_auth_checks(namespace: str) -> list[tuple[str, str, str, str, bool]]:
    return [
        (CONTROLLER_SERVICE_ACCOUNT, "create", "jobs", namespace, True),
        (CONTROLLER_SERVICE_ACCOUNT, "get", "jobs", namespace, True),
        (CONTROLLER_SERVICE_ACCOUNT, "patch", "jobs", namespace, True),
        (CONTROLLER_SERVICE_ACCOUNT, "delete", "jobs", namespace, True),
        (CONTROLLER_SERVICE_ACCOUNT, "get", "pods", namespace, True),
        (CONTROLLER_SERVICE_ACCOUNT, "list", "pods", namespace, True),
        (CONTROLLER_SERVICE_ACCOUNT, "delete", "pods", namespace, True),
        (CONTROLLER_SERVICE_ACCOUNT, "get", "pods/log", namespace, True),
        (CONTROLLER_SERVICE_ACCOUNT, "create", "configmaps", namespace, True),
        (CONTROLLER_SERVICE_ACCOUNT, "get", "configmaps", namespace, True),
        (CONTROLLER_SERVICE_ACCOUNT, "update", "configmaps", namespace, True),
        (CONTROLLER_SERVICE_ACCOUNT, "delete", "configmaps", namespace, True),
        (CONTROLLER_SERVICE_ACCOUNT, "create", "roles", namespace, True),
        (CONTROLLER_SERVICE_ACCOUNT, "get", "roles", namespace, True),
        (CONTROLLER_SERVICE_ACCOUNT, "delete", "roles", namespace, True),
        (CONTROLLER_SERVICE_ACCOUNT, "create", "rolebindings", namespace, True),
        (CONTROLLER_SERVICE_ACCOUNT, "get", "rolebindings", namespace, True),
        (CONTROLLER_SERVICE_ACCOUNT, "delete", "rolebindings", namespace, True),
        (CONTROLLER_SERVICE_ACCOUNT, "create", "pods", namespace, False),
        (CONTROLLER_SERVICE_ACCOUNT, "create", "pods/exec", namespace, False),
        (CONTROLLER_SERVICE_ACCOUNT, "get", "jobs", "default", False),
        (CONTROLLER_SERVICE_ACCOUNT, "get", "pods/log", "default", False),
        (CONTROLLER_SERVICE_ACCOUNT, "get", "nodes", "default", False),
        (CONTROLLER_SERVICE_ACCOUNT, "create", "clusterroles", "default", False),
        (RUNNER_SERVICE_ACCOUNT, "create", "configmaps", namespace, False),
        (RUNNER_SERVICE_ACCOUNT, "get", "configmaps", namespace, False),
        (RUNNER_SERVICE_ACCOUNT, "update", "configmaps", namespace, False),
        (RUNNER_SERVICE_ACCOUNT, "delete", "configmaps", namespace, False),
        (RUNNER_SERVICE_ACCOUNT, "create", "roles", namespace, False),
        (RUNNER_SERVICE_ACCOUNT, "create", "rolebindings", namespace, False),
        (RUNNER_SERVICE_ACCOUNT, "get", "jobs", namespace, False),
        (RUNNER_SERVICE_ACCOUNT, "delete", "jobs", namespace, False),
        (RUNNER_SERVICE_ACCOUNT, "get", "pods", namespace, False),
        (RUNNER_SERVICE_ACCOUNT, "list", "pods", namespace, False),
        (RUNNER_SERVICE_ACCOUNT, "delete", "pods", namespace, False),
        (RUNNER_SERVICE_ACCOUNT, "get", "pods/log", namespace, False),
        (RUNNER_SERVICE_ACCOUNT, "create", "pods/exec", namespace, False),
        (RUNNER_SERVICE_ACCOUNT, "get", "configmaps", "default", False),
        (RUNNER_SERVICE_ACCOUNT, "get", "nodes", "default", False),
        (RUNNER_SERVICE_ACCOUNT, "create", "clusterroles", "default", False),
    ]


def _parse_auth_can_i(result: CommandResult) -> bool:
    output = (result.stdout.strip() or result.stderr.strip()).lower()
    if output.startswith("yes"):
        return True
    if output.startswith("no"):
        return False
    detail = sanitize_text(output)[:300]
    raise RuntimeError(f"Unexpected kubectl auth can-i output: {detail!r}")


def verify_rbac_auth(
    kubectl: KubectlClient,
    *,
    namespace: str = DEFAULT_NAMESPACE,
) -> dict[str, Any]:
    """Verify both ServiceAccounts through `kubectl auth can-i --as`."""

    records: list[dict[str, Any]] = []
    failures: list[str] = []
    for account, verb, resource, target_namespace, expected in _rbac_auth_checks(namespace):
        identity = _service_account_identity(namespace, account)
        result = kubectl.run(
            "auth",
            "can-i",
            verb,
            resource,
            "--namespace",
            target_namespace,
            "--as",
            identity,
            check=False,
            timeout=30.0,
        )
        actual = _parse_auth_can_i(result)
        passed = actual is expected
        record = {
            "service_account": account,
            "verb": verb,
            "resource": resource,
            "namespace": target_namespace,
            "expected": expected,
            "actual": actual,
            "passed": passed,
        }
        records.append(record)
        if not passed:
            failures.append(f"{account} {verb} {resource} in {target_namespace}")
    if failures:
        raise AssertionError("RBAC authorization checks failed: " + "; ".join(failures))
    return {"ok": True, "checks": records}


def verify_effective_controller_permissions(
    controller_kubectl: KubectlClient,
    *,
    namespace: str = DEFAULT_NAMESPACE,
) -> dict[str, Any]:
    """Verify the temporary controller kubeconfig enforces the Role directly."""

    checks = [
        ("create jobs in target namespace", ("create", "jobs", "--namespace", namespace), True),
        (
            "create configmaps in target namespace",
            ("create", "configmaps", "--namespace", namespace),
            True,
        ),
        (
            "create roles in target namespace",
            ("create", "roles", "--namespace", namespace),
            True,
        ),
        (
            "create rolebindings in target namespace",
            ("create", "rolebindings", "--namespace", namespace),
            True,
        ),
        ("get pods in default namespace", ("get", "pods", "--namespace", "default"), False),
        ("create clusterroles", ("create", "clusterroles", "--namespace", "default"), False),
    ]
    records: list[dict[str, Any]] = []
    failures: list[str] = []
    for description, args, expected in checks:
        result = controller_kubectl.run("auth", "can-i", *args, check=False, timeout=30.0)
        actual = _parse_auth_can_i(result)
        passed = actual is expected
        records.append(
            {
                "check": description,
                "expected": expected,
                "actual": actual,
                "passed": passed,
            }
        )
        if not passed:
            failures.append(description)
    if failures:
        raise AssertionError(
            "Controller ServiceAccount effective permissions failed: " + "; ".join(failures)
        )
    return {"ok": True, "checks": records}


def build_controller_kubeconfig(
    admin_kubectl: KubectlClient,
    *,
    namespace: str,
    destination: Path,
) -> Path:
    """Write a temporary kubeconfig authenticated only as the controller ServiceAccount."""

    token_result = admin_kubectl.run(
        "create",
        "token",
        CONTROLLER_SERVICE_ACCOUNT,
        "--namespace",
        namespace,
        "--duration=1h",
        timeout=30.0,
    )
    token = token_result.stdout.strip()
    if not token or any(char.isspace() for char in token):
        raise RuntimeError("kubectl create token returned an invalid token")
    view = admin_kubectl.run(
        "config",
        "view",
        "--minify",
        "--raw",
        "-o",
        "json",
        timeout=30.0,
    )
    try:
        config = json.loads(view.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("kubectl config view did not return JSON") from exc
    clusters = config.get("clusters") if isinstance(config, Mapping) else None
    contexts = config.get("contexts") if isinstance(config, Mapping) else None
    if (
        not isinstance(clusters, list)
        or not clusters
        or not isinstance(contexts, list)
        or not contexts
    ):
        raise RuntimeError("kubectl config view is missing cluster or context entries")
    requested_context = admin_kubectl.context or str(config.get("current-context") or "")
    context_entry = next(
        (
            item
            for item in contexts
            if isinstance(item, Mapping) and item.get("name") == requested_context
        ),
        contexts[0],
    )
    if not isinstance(context_entry, Mapping) or not isinstance(
        context_entry.get("context"), Mapping
    ):
        raise TypeError("kubectl config view has an invalid context entry")
    context_name = str(context_entry.get("name") or requested_context)
    context_data = context_entry["context"]
    cluster_name = context_data.get("cluster")
    cluster_entry = next(
        (
            item
            for item in clusters
            if isinstance(item, Mapping) and item.get("name") == cluster_name
        ),
        clusters[0],
    )
    if not isinstance(cluster_entry, Mapping) or not isinstance(
        cluster_entry.get("cluster"), Mapping
    ):
        raise TypeError("kubectl config view has an invalid cluster entry")
    cluster_name = str(cluster_entry.get("name") or cluster_name)
    allowed_cluster_fields = (
        "server",
        "certificate-authority-data",
        "certificate-authority",
        "insecure-skip-tls-verify",
        "tls-server-name",
    )
    cluster_data = {
        key: cluster_entry["cluster"][key]
        for key in allowed_cluster_fields
        if key in cluster_entry["cluster"]
    }
    if not cluster_data.get("server"):
        raise RuntimeError("kubectl config view is missing the cluster server URL")
    user_name = "dataops-harness-spark-controller-token"
    restricted = {
        "apiVersion": "v1",
        "kind": "Config",
        "clusters": [{"name": cluster_name, "cluster": cluster_data}],
        "contexts": [
            {
                "name": context_name,
                "context": {"cluster": cluster_name, "user": user_name},
            }
        ],
        "current-context": context_name,
        "users": [{"name": user_name, "user": {"token": token}}],
    }
    destination.write_text(
        json.dumps(restricted, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    try:
        destination.chmod(0o600)
    except OSError:
        pass
    return destination


def apply_rbac_manifest(
    kubectl: KubectlClient,
    manifest_path: Path,
    *,
    namespace: str = DEFAULT_NAMESPACE,
) -> dict[str, Any]:
    summary = validate_rbac_manifest(manifest_path, namespace=namespace)
    kubectl.run("apply", "-f", str(manifest_path), timeout=60.0)
    return summary


def apply_source_configmap(
    kubectl: KubectlClient,
    fixture_dir: Path,
    *,
    namespace: str = DEFAULT_NAMESPACE,
) -> dict[str, Any]:
    required = ("sales.csv", "spark_smoke.py")
    data: dict[str, str] = {}
    for name in required:
        path = fixture_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Kind Spark fixture file is missing: {path}")
        data[name] = path.read_bytes().decode("utf-8")
    manifest = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {
            "name": SOURCE_CONFIGMAP_NAME,
            "namespace": namespace,
            "labels": {
                NAME_LABEL: "dataops-harness",
                COMPONENT_LABEL: "kind-fixture",
                MANAGED_LABEL: "dataops-harness",
            },
        },
        "data": data,
    }
    kubectl.run(
        "apply",
        "-f",
        "-",
        input_text=json.dumps(manifest, sort_keys=True),
        timeout=60.0,
    )
    return {
        "name": SOURCE_CONFIGMAP_NAME,
        "namespace": namespace,
        "sha256": {
            name: hashlib.sha256(value.encode("utf-8")).hexdigest()
            for name, value in sorted(data.items())
        },
    }


def delete_source_configmap(kubectl: KubectlClient, *, namespace: str) -> CommandResult:
    return kubectl.run(
        "delete",
        "configmap",
        SOURCE_CONFIGMAP_NAME,
        "--namespace",
        namespace,
        "--ignore-not-found",
        "--wait=true",
        "--timeout=30s",
        check=False,
        timeout=45.0,
    )


def emergency_cleanup_remote_spark(kubectl: KubectlClient, *, namespace: str) -> CommandResult:
    selector = f"{NAME_LABEL}=dataops-harness,{COMPONENT_LABEL}=remote-spark"
    return kubectl.run(
        "delete",
        "jobs,pods,configmaps",
        "--namespace",
        namespace,
        "-l",
        selector,
        "--ignore-not-found",
        "--cascade=foreground",
        "--wait=true",
        "--timeout=45s",
        check=False,
        timeout=60.0,
    )


def _parse_json_or_none(stdout: str, context: str) -> Any:
    if not stdout.strip():
        return None
    try:
        return json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Kubernetes returned invalid JSON for {context}: {exc}") from exc


def inspect_remote_spark_resources(
    kubectl: KubectlClient,
    *,
    namespace: str,
    job_name: str,
) -> dict[str, Any]:
    """Inspect the exact Job, owned Pods, and per-Job metrics ConfigMap."""

    job_result = kubectl.run(
        "get",
        "job",
        job_name,
        "--namespace",
        namespace,
        "-o",
        "json",
        "--ignore-not-found",
        timeout=30.0,
    )
    job = _parse_json_or_none(job_result.stdout, f"Job {job_name}")
    pods_result = kubectl.run(
        "get",
        "pods",
        "--namespace",
        namespace,
        "-l",
        f"{POD_JOB_LABEL}={job_name}",
        "-o",
        "json",
        timeout=30.0,
    )
    pods_payload = _parse_json_or_none(pods_result.stdout, f"Pod list for {job_name}") or {}
    items = pods_payload.get("items") if isinstance(pods_payload, Mapping) else None
    pods = [item for item in items if isinstance(item, Mapping)] if isinstance(items, list) else []
    pod_names = [
        str((pod.get("metadata") or {}).get("name"))
        for pod in pods
        if isinstance(pod.get("metadata"), Mapping)
    ]
    artifact_name = artifact_configmap_name(job_name)
    configmap_result = kubectl.run(
        "get",
        "configmap",
        artifact_name,
        "--namespace",
        namespace,
        "-o",
        "json",
        "--ignore-not-found",
        timeout=30.0,
    )
    configmap = _parse_json_or_none(configmap_result.stdout, f"ConfigMap {artifact_name}")
    return {
        "job_absent": job is None,
        "pods_absent": not pods,
        "metrics_configmap_absent": configmap is None,
        "pod_names": pod_names,
        "metrics_configmap_name": artifact_name,
    }


def assert_resources_absent(snapshot: Mapping[str, Any], *, label: str) -> None:
    missing = [
        key
        for key in ("job_absent", "pods_absent", "metrics_configmap_absent")
        if snapshot.get(key) is not True
    ]
    if missing:
        raise AssertionError(
            f"{label} cleanup incomplete for {', '.join(missing)}: {dict(snapshot)}"
        )


def expected_spark_metrics(mode: str) -> dict[str, Any]:
    return {
        "schema": METRICS_SCHEMA,
        "mode": mode,
        "spark_action": SPARK_ACTION,
        "input_rows": 8,
        "region_count": 3,
        "regions": EXPECTED_REGIONS,
        "total_amount_cents": 15850,
        "parquet_path": "/work/output/region_sales",
    }


def validate_spark_metrics(metrics: Mapping[str, Any], *, mode: str) -> None:
    if not isinstance(metrics, Mapping):
        raise TypeError("Spark metrics must be a JSON object")
    expected = expected_spark_metrics(mode)
    if set(metrics) != set(expected) | {"spark_version"}:
        raise AssertionError(f"Spark metrics keys {sorted(metrics)} do not match expected schema")
    for key, expected_value in expected.items():
        if metrics.get(key) != expected_value:
            raise AssertionError(
                f"Spark metrics {key!r}={metrics.get(key)!r} does not match expected "
                f"{expected_value!r}"
            )
    version = metrics.get("spark_version")
    if not isinstance(version, str) or not version.startswith("3.5."):
        raise AssertionError(f"Unexpected Spark version evidence: {version!r}")


def validate_exact_raw_metrics(raw: str, structured: Mapping[str, Any], *, mode: str) -> None:
    if not isinstance(raw, str) or not raw:
        raise AssertionError("Exact Spark metrics payload is missing")
    try:
        loaded = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise AssertionError(f"Exact Spark metrics payload is invalid JSON: {exc}") from exc
    if loaded != dict(structured):
        raise AssertionError("Exact ConfigMap metrics differ from lifecycle structured metrics")
    validate_spark_metrics(loaded, mode=mode)
    canonical = json.dumps(loaded, indent=2, sort_keys=True) + "\n"
    if raw != canonical:
        raise AssertionError("Exact Spark metrics payload text is not the Spark-produced JSON")


def assert_lifecycle_metrics_exact(path: str | Path, raw: str, *, scenario: str) -> None:
    metrics_path = Path(path)
    if not metrics_path.is_file():
        raise AssertionError(
            f"{scenario} lifecycle metrics artifact is missing: {metrics_path}"
        )
    actual = metrics_path.read_bytes()
    expected = raw.encode("utf-8")
    if actual != expected:
        raise AssertionError(
            f"{scenario} lifecycle metrics artifact is not the exact Spark metrics bytes"
        )


def expected_log_markers(mode: str) -> list[str]:
    markers = [
        f"KIND_SPARK_SCRIPT_START mode={mode}",
        f"KIND_SPARK_ACTION_DONE mode={mode} rows=8 regions=3 total_amount_cents=15850",
        "KIND_SPARK_PARQUET_WRITTEN path=/work/output/region_sales",
        "KIND_SPARK_METRICS_READY",
        "KUBERNETES_SPARK_METRICS_UPLOADED job=",
    ]
    if mode == "success":
        markers.append("KUBERNETES_SPARK_OK job=")
    else:
        markers.append(f"KIND_SPARK_HOLDING mode={mode}")
    return markers


def assert_log_markers(logs: str, *, mode: str) -> list[str]:
    if not isinstance(logs, str):
        raise TypeError("Pod logs must be text")
    markers = expected_log_markers(mode)
    missing = [marker for marker in markers if marker not in logs]
    if missing:
        raise AssertionError(f"Pod logs are missing Spark markers: {missing}")
    if mode != "success" and "KUBERNETES_SPARK_OK job=" in logs:
        raise AssertionError(f"Cancel/timeout scenario {mode!r} unexpectedly completed")
    return markers


def validate_latency_measurement(
    label: str,
    seconds: Any,
    *,
    target_seconds: float = TARGET_SECONDS,
    hard_limit_seconds: float = HARD_LIMIT_SECONDS,
) -> dict[str, Any]:
    """Require a measured finite duration no greater than the hard limit."""

    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        raise TypeError(f"{label} is missing a measured duration: {seconds!r}")
    value = float(seconds)
    if not math.isfinite(value) or value < 0:
        raise AssertionError(f"{label} must be finite and non-negative: {seconds!r}")
    if value > hard_limit_seconds:
        raise AssertionError(
            f"{label} took {value:.3f}s, exceeding {hard_limit_seconds:.1f}s hard limit"
        )
    return {
        "seconds": round(value, 3),
        "target_seconds": target_seconds,
        "hard_limit_seconds": hard_limit_seconds,
        "target_met": value < target_seconds,
        "hard_limit_met": True,
    }


def _parse_iso_timestamp(label: str, value: Any) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"{label} timestamp is missing")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise AssertionError(f"{label} timestamp is invalid: {value!r}") from exc
    if parsed.tzinfo is None:
        raise AssertionError(f"{label} timestamp must include timezone information")
    return parsed


def _order_contains(order: Any, required_sequence: Sequence[str]) -> bool:
    if not isinstance(order, list):
        return False
    cursor = 0
    for item in order:
        if cursor < len(required_sequence) and item == required_sequence[cursor]:
            cursor += 1
    return cursor == len(required_sequence)


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a JSON object")
    return value


def _require_sha256(value: Any, label: str) -> None:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise AssertionError(f"{label} must be a lowercase SHA-256 hex digest")


def validate_live_gate_evidence(evidence: Mapping[str, Any]) -> None:
    """Fail closed when any measured lifecycle assertion or proof is missing."""

    _require_mapping(evidence, "Gate evidence")
    if evidence.get("schema") != "dataops.kubernetes-spark.kind-gate.v1":
        raise AssertionError("Gate evidence schema is missing or invalid")
    if evidence.get("status") != "passed":
        raise AssertionError("Gate evidence status is not passed")
    _parse_iso_timestamp("started_at", evidence.get("started_at"))
    _parse_iso_timestamp("finished_at", evidence.get("finished_at"))
    duration = evidence.get("duration_seconds")
    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        raise TypeError("Gate duration_seconds is missing")
    if not math.isfinite(float(duration)) or float(duration) < 0:
        raise AssertionError("Gate duration_seconds must be finite and non-negative")

    image = evidence.get("image_preloaded")
    if not isinstance(image, Mapping) or image.get("ok") is not True:
        raise AssertionError("Runtime image preload verification is missing or failed")
    nodes = image.get("nodes")
    if not isinstance(nodes, Mapping) or not nodes:
        raise AssertionError("Runtime image preload node evidence is missing")
    if any(
        not isinstance(item, Mapping) or item.get("preloaded") is not True
        for item in nodes.values()
    ):
        raise AssertionError("Not every kind node reports a preloaded image")

    rbac = evidence.get("rbac")
    if not isinstance(rbac, Mapping) or rbac.get("ok") is not True:
        raise AssertionError("RBAC evidence is missing or failed")
    if rbac.get("namespace_scoped") is not True or rbac.get("cluster_wide_resources") != 0:
        raise AssertionError("RBAC evidence does not prove namespace-only permissions")
    if rbac.get("namespace") != evidence.get("namespace"):
        raise AssertionError("RBAC evidence targets a different namespace")
    _require_sha256(rbac.get("sha256"), "RBAC manifest sha256")
    if rbac.get("service_accounts") != sorted(EXPECTED_ROLE_RULES):
        raise AssertionError("RBAC evidence does not name the expected ServiceAccounts")
    for section in ("checks", "effective_controller"):
        checks = rbac.get(section)
        if not isinstance(checks, list) or not checks:
            raise AssertionError(f"RBAC {section} checks are missing")
        if any(not isinstance(item, Mapping) or item.get("passed") is not True for item in checks):
            raise AssertionError(f"RBAC {section} has a failed check")

    namespace_clean = evidence.get("namespace_clean")
    if not isinstance(namespace_clean, Mapping) or namespace_clean.get("ok") is not True:
        raise AssertionError("Namespace cleanup verification is missing or failed")
    counts = namespace_clean.get("counts")
    if not isinstance(counts, Mapping) or any(
        counts.get(resource) != 0
        for resource in ("jobs", "pods", "configmaps", "roles", "rolebindings")
    ):
        raise AssertionError("Namespace cleanup verification reports residual resources")

    scenarios = evidence.get("scenarios")
    if not isinstance(scenarios, Mapping):
        raise TypeError("Gate scenario evidence is missing")
    expected_scenarios = {
        "success": ("succeeded", "success", False, False),
        "explicit_cancel": ("cancelled", "cancel", False, True),
        "timeout": ("timed_out", "timeout", True, True),
    }
    for scenario_name, (
        expected_state,
        expected_mode,
        expected_timed_out,
        expected_cancelled,
    ) in expected_scenarios.items():
        scenario = scenarios.get(scenario_name)
        if not isinstance(scenario, Mapping):
            raise TypeError(f"Scenario {scenario_name!r} evidence is missing")
        if scenario.get("scenario") != scenario_name:
            raise AssertionError(f"Scenario {scenario_name!r} has a mismatched name")
        if scenario.get("timed_out") is not expected_timed_out:
            raise AssertionError(f"Scenario {scenario_name!r} timed_out proof is invalid")
        if scenario.get("cancelled") is not expected_cancelled:
            raise AssertionError(f"Scenario {scenario_name!r} cancelled proof is invalid")
        handle = scenario.get("handle")
        if not isinstance(handle, Mapping) or handle.get("job_name") != scenario.get("job_name"):
            raise AssertionError(f"Scenario {scenario_name!r} Job handle evidence is invalid")
        if not isinstance(scenario.get("lifecycle_evidence_path"), str) or not scenario.get(
            "lifecycle_evidence_path"
        ):
            raise AssertionError(f"Scenario {scenario_name!r} lifecycle evidence path is missing")
        status = scenario.get("status")
        if not isinstance(status, Mapping) or status.get("state") != expected_state:
            raise AssertionError(
                f"Scenario {scenario_name!r} state {status!r} is not {expected_state!r}"
            )
        if scenario.get("idempotent_resubmit_verified") is not True:
            raise AssertionError(f"Scenario {scenario_name!r} lacks idempotent resubmit proof")
        for metric_key in ("submit_to_running", "cleanup_to_absent"):
            measurement = scenario.get(metric_key)
            if not isinstance(measurement, Mapping):
                raise TypeError(f"Scenario {scenario_name!r} is missing {metric_key}")
            validated = validate_latency_measurement(
                f"{scenario_name}.{metric_key}",
                measurement.get("seconds"),
            )
            for field in ("target_seconds", "hard_limit_seconds", "target_met", "hard_limit_met"):
                if measurement.get(field) != validated[field]:
                    raise AssertionError(
                        f"Scenario {scenario_name!r} {metric_key}.{field} is inconsistent"
                    )
        timestamps = scenario.get("timestamps")
        if not isinstance(timestamps, Mapping):
            raise TypeError(f"Scenario {scenario_name!r} timestamps are missing")
        submit_started = _parse_iso_timestamp(
            f"{scenario_name}.submit_started", timestamps.get("submit_started")
        )
        running_observed = _parse_iso_timestamp(
            f"{scenario_name}.pod_running_observed", timestamps.get("pod_running_observed")
        )
        cleanup_requested = _parse_iso_timestamp(
            f"{scenario_name}.cleanup_requested", timestamps.get("cleanup_requested")
        )
        cleanup_absent = _parse_iso_timestamp(
            f"{scenario_name}.cleanup_confirmed_absent",
            timestamps.get("cleanup_confirmed_absent"),
        )
        if not (submit_started <= running_observed <= cleanup_requested <= cleanup_absent):
            raise AssertionError(
                f"Scenario {scenario_name!r} lifecycle timestamps are out of order"
            )
        if "cancel_requested" in timestamps:
            cancel_requested = _parse_iso_timestamp(
                f"{scenario_name}.cancel_requested", timestamps.get("cancel_requested")
            )
            if not running_observed <= cancel_requested <= cleanup_requested:
                raise AssertionError(f"Scenario {scenario_name!r} cancel timestamp is out of order")
        cleanup = scenario.get("cleanup_verified")
        if not isinstance(cleanup, Mapping):
            raise TypeError(f"Scenario {scenario_name!r} cleanup proof is missing")
        if any(
            cleanup.get(key) is not True
            for key in ("job_absent", "pods_absent", "metrics_configmap_absent")
        ):
            raise AssertionError(f"Scenario {scenario_name!r} cleanup was not verified")
        admin_cleanup = scenario.get("namespace_cleanup_check")
        if not isinstance(admin_cleanup, Mapping) or any(
            admin_cleanup.get(key) is not True
            for key in ("job_absent", "pods_absent", "metrics_configmap_absent")
        ):
            raise AssertionError(f"Scenario {scenario_name!r} admin cleanup proof is missing")
        metrics = scenario.get("metrics")
        if not isinstance(metrics, Mapping):
            raise TypeError(f"Scenario {scenario_name!r} metrics proof is missing")
        if (
            metrics.get("expected_validated") is not True
            or metrics.get("exact_raw_validated") is not True
        ):
            raise AssertionError(f"Scenario {scenario_name!r} Spark metrics were not validated")
        for key in ("raw_path", "structured_path"):
            if not isinstance(metrics.get(key), str) or not metrics.get(key):
                raise AssertionError(f"Scenario {scenario_name!r} metrics {key} is missing")
        hashes = metrics.get("sha256")
        if not isinstance(hashes, Mapping):
            raise TypeError(f"Scenario {scenario_name!r} metrics hashes are missing")
        _require_sha256(hashes.get("raw"), f"{scenario_name}.metrics.raw")
        _require_sha256(hashes.get("structured"), f"{scenario_name}.metrics.structured")
        if metrics.get("mode") != expected_mode or metrics.get("total_amount_cents") != 15850:
            raise AssertionError(f"Scenario {scenario_name!r} metrics workload identity is invalid")
        spark_version = metrics.get("spark_version")
        if not isinstance(spark_version, str) or not spark_version.startswith("3.5."):
            raise AssertionError(f"Scenario {scenario_name!r} Spark version is missing")
        logs = scenario.get("logs")
        if not isinstance(logs, Mapping):
            raise TypeError(f"Scenario {scenario_name!r} log proof is missing")
        if logs.get("markers_validated") is not True:
            raise AssertionError(f"Scenario {scenario_name!r} log markers were not validated")
        if logs.get("markers") != expected_log_markers(expected_mode):
            raise AssertionError(f"Scenario {scenario_name!r} log marker list is invalid")
        if not isinstance(logs.get("path"), str) or not logs.get("path"):
            raise AssertionError(f"Scenario {scenario_name!r} log artifact path is missing")
        _require_sha256(logs.get("sha256"), f"{scenario_name}.logs")
        if scenario_name == "success":
            if scenario.get("failure_reasons"):
                raise AssertionError("Success scenario reported failure reasons")
            if not _order_contains(
                scenario.get("capture_order"),
                ["fetch_logs", "fetch_metrics", "teardown"],
            ):
                raise AssertionError("Success scenario lacks fetch -> teardown order")
        else:
            pre_cancel = scenario.get("pre_cancel")
            if not isinstance(pre_cancel, Mapping):
                raise AssertionError(f"Scenario {scenario_name!r} pre-cancel evidence is missing")
            if pre_cancel.get("pod_running") is not True:
                raise AssertionError(f"Scenario {scenario_name!r} did not cancel a running Pod")
            if pre_cancel.get("holding_log_observed") is not True:
                raise AssertionError(
                    f"Scenario {scenario_name!r} did not observe the holding workload before cancel"
                )
            if pre_cancel.get("holding_marker") != f"KIND_SPARK_HOLDING mode={expected_mode}":
                raise AssertionError(f"Scenario {scenario_name!r} holding marker is invalid")
            if not _order_contains(
                scenario.get("capture_order"),
                ["cancel", "fetch_logs", "fetch_metrics", "teardown"],
            ):
                raise AssertionError(
                    f"Scenario {scenario_name!r} lacks cancel -> fetch -> teardown order"
                )
        if scenario_name == "explicit_cancel" and (
            not isinstance(scenario.get("cancellations_path"), str)
            or not scenario.get("cancellations_path")
        ):
            raise AssertionError("Explicit cancel lifecycle evidence path is missing")

    baseline = evidence.get("baseline")
    if not isinstance(baseline, Mapping):
        raise TypeError("Baseline latency measurements are missing")
    for scenario_name, scenario in expected_scenarios.items():
        entry = baseline.get(scenario_name)
        if not isinstance(entry, Mapping):
            raise TypeError(f"Baseline for {scenario_name!r} is missing")
        for baseline_key, scenario_key in (
            ("submit_to_running_seconds", "submit_to_running"),
            ("cleanup_to_absent_seconds", "cleanup_to_absent"),
        ):
            if baseline_key not in entry:
                raise AssertionError(f"Baseline {scenario_name}.{baseline_key} is missing")
            measured = validate_latency_measurement(
                f"baseline.{scenario_name}.{baseline_key}", entry[baseline_key]
            )
            scenario_measurement = scenarios[scenario_name][scenario_key]
            if measured["seconds"] != scenario_measurement.get("seconds"):
                raise AssertionError(
                    f"Baseline {scenario_name}.{baseline_key} does not match scenario evidence"
                )


class ObservedKubernetesBackend(KubernetesSparkBackend):
    """Instrumentation around the real backend without stubbing Kubernetes I/O."""

    def __init__(
        self,
        *,
        verify_idempotent_resubmit: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.verify_idempotent_resubmit = verify_idempotent_resubmit
        self.submit_started_at: float | None = None
        self.submit_started_wall: str | None = None
        self.pod_running_at: float | None = None
        self.pod_running_wall: str | None = None
        self.cancel_requested_at: float | None = None
        self.cancel_requested_wall: str | None = None
        self.cleanup_requested_at: float | None = None
        self.cleanup_requested_wall: str | None = None
        self.cleanup_absent_at: float | None = None
        self.cleanup_absent_wall: str | None = None
        self.pre_cancel_pod_running = False
        self.pre_cancel_logs = ""
        self.cancel_status: RemoteSparkJobStatus | None = None
        self.idempotent_resubmit_verified = False
        self.capture_order: list[str] = []
        self.logs_by_job: dict[str, str] = {}
        self.metrics_by_job: dict[str, dict[str, Any]] = {}
        self.raw_metrics_by_job: dict[str, str] = {}
        self.cleanup_verification: dict[str, dict[str, bool]] = {}
        self.events: list[dict[str, Any]] = []

    def _pod_is_running(self, job_name: str) -> bool:
        pods = self._list_job_pods(job_name)
        for pod in pods:
            status = pod.get("status") or {}
            if not isinstance(status, Mapping) or status.get("phase") != "Running":
                continue
            container_statuses = status.get("containerStatuses")
            if not isinstance(container_statuses, list) or not container_statuses:
                return True
            for container_status in container_statuses:
                if not isinstance(container_status, Mapping):
                    continue
                if container_status.get("name") != self.spec.container_name:
                    continue
                state = container_status.get("state") or {}
                if isinstance(state, Mapping) and isinstance(state.get("running"), Mapping):
                    return True
        return False

    def _observe_running(self, job_name: str) -> None:
        if self.pod_running_at is not None:
            return
        if self._pod_is_running(job_name):
            self.pod_running_at = time.monotonic()
            self.pod_running_wall = _utc_now()
            self.events.append(
                {
                    "event": "pod_running_observed",
                    "at": self.pod_running_wall,
                }
            )

    def submit(self, request: RemoteSparkJobRequest) -> RemoteSparkJobHandle:
        if self.submit_started_at is None:
            self.submit_started_at = time.monotonic()
            self.submit_started_wall = _utc_now()
        handle = super().submit(request)
        if self.verify_idempotent_resubmit:
            duplicate = super().submit(request)
            if duplicate != handle:
                raise AssertionError(
                    "Same-payload idempotent resubmission returned a different handle: "
                    f"{duplicate!r} != {handle!r}"
                )
            self.idempotent_resubmit_verified = True
        return handle

    def poll(self, handle: RemoteSparkJobHandle) -> RemoteSparkJobStatus:
        status = super().poll(handle)
        self._observe_running(handle.job_name)
        return status

    def _capture_raw_metrics(self, handle: RemoteSparkJobHandle) -> bool:
        artifact_name = artifact_configmap_name(handle.job_name)
        configmap = self._get_configmap(artifact_name)
        if configmap is None:
            return False
        metadata = configmap.get("metadata") or {}
        labels = metadata.get("labels") if isinstance(metadata, Mapping) else None
        annotations = metadata.get("annotations") if isinstance(metadata, Mapping) else None
        labels = labels if isinstance(labels, Mapping) else {}
        annotations = annotations if isinstance(annotations, Mapping) else {}
        if (
            labels.get(POD_JOB_LABEL) != handle.job_name
            or annotations.get(PAYLOAD_HASH_ANNOTATION) != handle.payload_hash
        ):
            raise AssertionError(
                f"Metrics ConfigMap {artifact_name!r} belongs to a different Job payload"
            )
        data = configmap.get("data") or {}
        raw = data.get(METRICS_CONFIGMAP_KEY) if isinstance(data, Mapping) else None
        if not isinstance(raw, str):
            return False
        self.raw_metrics_by_job[handle.job_name] = raw
        return True

    def cancel(
        self,
        handle: RemoteSparkJobHandle,
        *,
        reason: str = "",
    ) -> RemoteSparkJobStatus:
        started = time.monotonic()
        wall = _utc_now()
        if self.cancel_requested_at is None:
            self.cancel_requested_at = started
            self.cancel_requested_wall = wall
        if self.cleanup_requested_at is None:
            self.cleanup_requested_at = started
            self.cleanup_requested_wall = wall
        self.capture_order.append("cancel")
        try:
            self.pre_cancel_pod_running = self._pod_is_running(handle.job_name)
        except RemoteSparkTransportError:
            self.pre_cancel_pod_running = False
        status = super().cancel(handle, reason=reason)
        self.cancel_status = status
        if status.state is RemoteSparkJobState.CANCELLED:
            try:
                self.pre_cancel_logs = super().fetch_logs(handle)
            except RemoteSparkTransportError as exc:
                self.pre_cancel_logs = ""
                self.events.append(
                    {
                        "event": "cancel_log_capture_failed",
                        "error": sanitize_text(str(exc)),
                    }
                )
        return status

    def fetch_logs(self, handle: RemoteSparkJobHandle) -> str:
        logs = super().fetch_logs(handle)
        self.logs_by_job[handle.job_name] = logs
        self.capture_order.append("fetch_logs")
        return logs

    def fetch_metrics(self, handle: RemoteSparkJobHandle) -> dict[str, Any]:
        metrics = super().fetch_metrics(handle)
        self.metrics_by_job[handle.job_name] = dict(metrics)
        if not self._capture_raw_metrics(handle):
            raise AssertionError(
                f"Unable to capture exact metrics for {handle.job_name!r} before teardown"
            )
        self.capture_order.append("fetch_metrics")
        return metrics

    def _inspect_absent(self, job_name: str) -> dict[str, bool]:
        return {
            "job_absent": self._get_job(job_name) is None,
            "pods_absent": not self._list_job_pods(job_name),
            "metrics_configmap_absent": self._get_configmap(artifact_configmap_name(job_name))
            is None,
        }

    def teardown(self, handle: RemoteSparkJobHandle) -> None:
        started = time.monotonic()
        wall = _utc_now()
        if self.cleanup_requested_at is None:
            self.cleanup_requested_at = started
            self.cleanup_requested_wall = wall
        self.capture_order.append("teardown")
        super().teardown(handle)
        snapshot = self._inspect_absent(handle.job_name)
        self.cleanup_verification[handle.job_name] = snapshot
        assert_resources_absent(snapshot, label=f"transport teardown for {handle.job_name}")
        self.cleanup_absent_at = time.monotonic()
        self.cleanup_absent_wall = _utc_now()

    def wait_for_running_and_holding(
        self,
        handle: RemoteSparkJobHandle,
        *,
        timeout_seconds: float,
    ) -> str:
        deadline = time.monotonic() + timeout_seconds
        last_logs = ""
        while time.monotonic() < deadline:
            status = self.poll(handle)
            if status.state in {
                RemoteSparkJobState.FAILED,
                RemoteSparkJobState.SUCCEEDED,
                RemoteSparkJobState.CANCELLED,
                RemoteSparkJobState.TIMED_OUT,
            }:
                raise AssertionError(
                    f"Cancel workload ended before cancellation in state {status.state.value}: "
                    f"{status.message}"
                )
            try:
                last_logs = self._collect_pod_logs(handle)
            except RemoteSparkTransportError:
                last_logs = ""
            configmap = self._get_configmap(artifact_configmap_name(handle.job_name))
            data = configmap.get("data") if isinstance(configmap, Mapping) else None
            metrics_ready = isinstance(data, Mapping) and isinstance(
                data.get(METRICS_CONFIGMAP_KEY), str
            )
            if (
                self.pod_running_at is not None
                and "KIND_SPARK_HOLDING mode=cancel" in last_logs
                and metrics_ready
            ):
                return last_logs
            time.sleep(0.25)
        raise AssertionError(
            "Timed out waiting for running cancel Pod plus holding marker and metrics; "
            f"recent logs: {sanitize_text(last_logs[-1200:])}"
        )

    @property
    def submit_to_running_seconds(self) -> float | None:
        if self.submit_started_at is None or self.pod_running_at is None:
            return None
        return max(0.0, self.pod_running_at - self.submit_started_at)

    @property
    def cleanup_to_absent_seconds(self) -> float | None:
        if self.cleanup_requested_at is None or self.cleanup_absent_at is None:
            return None
        return max(0.0, self.cleanup_absent_at - self.cleanup_requested_at)


def build_pod_config(image: str, *, source_configmap: str) -> KubernetesSparkPodConfig:
    return KubernetesSparkPodConfig(
        image=image,
        image_pull_policy="Never",
        service_account_name=RUNNER_SERVICE_ACCOUNT,
        working_dir="/work/source",
        env={
            "HOME": "/tmp",
            "PYTHONPATH": "/app",
            "PYTHONUNBUFFERED": "1",
            "SPARK_LOCAL_IP": "127.0.0.1",
            "SPARK_LOCAL_DIRS": "/tmp/spark-local",
        },
        volumes=(
            KubernetesVolumeMountConfig(
                name="source",
                mount_path="/work/source",
                config_map_name=source_configmap,
                read_only=True,
            ),
            KubernetesVolumeMountConfig(
                name="output",
                mount_path="/work/output",
                empty_dir=True,
                read_only=False,
            ),
        ),
        cpu_request="500m",
        memory_request="512Mi",
        cpu_limit="2",
        memory_limit="3Gi",
        termination_grace_period_seconds=10,
    )


def _write_text_artifact(
    artifact_root: Path,
    path: Path,
    text: str,
    *,
    exact: bool = False,
) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = sanitize_text(text)
    if exact and cleaned != text:
        raise AssertionError(f"Artifact {path.name} unexpectedly contained secret-like text")
    path.write_bytes(cleaned.encode("utf-8"))
    return {
        "path": path.relative_to(artifact_root).as_posix(),
        "sha256": hashlib.sha256(cleaned.encode("utf-8")).hexdigest(),
        "redacted": cleaned != text,
    }


def _copy_artifact(
    artifact_root: Path,
    source: Path,
    destination: Path,
) -> dict[str, Any]:
    if not source.is_file():
        raise AssertionError(f"Expected lifecycle artifact is missing: {source}")
    return _write_text_artifact(
        artifact_root,
        destination,
        source.read_bytes().decode("utf-8"),
    )


def _write_scenario_artifacts(
    artifact_root: Path,
    *,
    scenario_name: str,
    job_name: str,
    logs: str,
    metrics: Mapping[str, Any],
    raw_metrics: str,
    lifecycle_evidence_source: Path | None,
    cancellations_source: Path | None = None,
) -> dict[str, dict[str, Any]]:
    scenario_dir = artifact_root / "artifacts" / scenario_name
    records = {
        "logs": _write_text_artifact(
            artifact_root,
            scenario_dir / f"{job_name}.log",
            logs,
        ),
        "metrics_raw": _write_text_artifact(
            artifact_root,
            scenario_dir / f"{job_name}.spark_metrics.json",
            raw_metrics,
            exact=True,
        ),
        "metrics_structured": _write_text_artifact(
            artifact_root,
            scenario_dir / f"{job_name}.metrics.json",
            json.dumps(dict(metrics), indent=2, sort_keys=True, default=str) + "\n",
        ),
    }
    if lifecycle_evidence_source is not None:
        records["lifecycle_evidence"] = _copy_artifact(
            artifact_root,
            lifecycle_evidence_source,
            scenario_dir / f"{job_name}.evidence.json",
        )
    if cancellations_source is not None:
        records["cancellations"] = _copy_artifact(
            artifact_root,
            cancellations_source,
            scenario_dir / "cancellations.json",
        )
    return records


def _assemble_scenario_evidence(
    scenario_name: str,
    *,
    mode: str,
    backend: ObservedKubernetesBackend,
    handle: RemoteSparkJobHandle,
    status: RemoteSparkJobStatus,
    logs: str,
    metrics: Mapping[str, Any],
    raw_metrics: str,
    artifact_records: Mapping[str, Mapping[str, Any]],
    admin_snapshot: Mapping[str, Any],
    timed_out: bool,
    cancelled: bool,
    failure_reasons: Sequence[str],
    lifecycle_evidence_path: str,
    cancellations_path: str | None = None,
) -> dict[str, Any]:
    assert_log_markers(logs, mode=mode)
    validate_spark_metrics(metrics, mode=mode)
    validate_exact_raw_metrics(raw_metrics, metrics, mode=mode)
    if not artifact_records.get("lifecycle_evidence"):
        raise AssertionError(f"Scenario {scenario_name!r} lifecycle evidence is missing")
    backend_cleanup = backend.cleanup_verification.get(handle.job_name) or {}
    cleanup_verified = {
        "job_absent": backend_cleanup.get("job_absent") is True
        and admin_snapshot.get("job_absent") is True,
        "pods_absent": backend_cleanup.get("pods_absent") is True
        and admin_snapshot.get("pods_absent") is True,
        "metrics_configmap_absent": backend_cleanup.get("metrics_configmap_absent") is True
        and admin_snapshot.get("metrics_configmap_absent") is True,
    }
    if not all(cleanup_verified.values()):
        raise AssertionError(
            f"Scenario {scenario_name!r} cleanup was not verified on both paths: "
            f"{cleanup_verified!r}"
        )
    submit_measurement = validate_latency_measurement(
        f"{scenario_name}.submit_to_running",
        backend.submit_to_running_seconds,
    )
    cleanup_measurement = validate_latency_measurement(
        f"{scenario_name}.cleanup_to_absent",
        backend.cleanup_to_absent_seconds,
    )
    for measurement_name, measurement in (
        ("submit_to_running", submit_measurement),
        ("cleanup_to_absent", cleanup_measurement),
    ):
        if not measurement["target_met"]:
            print(
                f"WARN {scenario_name}.{measurement_name}={measurement['seconds']}s "
                f"missed {TARGET_SECONDS:.0f}s target but stayed under "
                f"{HARD_LIMIT_SECONDS:.0f}s hard limit",
                file=sys.stderr,
                flush=True,
            )
    pre_cancel: dict[str, Any] | None = None
    if cancelled:
        holding_marker = f"KIND_SPARK_HOLDING mode={mode}"
        pre_cancel = {
            "pod_running": backend.pre_cancel_pod_running,
            "holding_marker": holding_marker,
            "holding_log_observed": holding_marker in backend.pre_cancel_logs,
            "log_tail": sanitize_text(backend.pre_cancel_logs[-1500:]),
        }
    scenario: dict[str, Any] = {
        "scenario": scenario_name,
        "run_id": handle.run_id,
        "job_name": handle.job_name,
        "handle": handle.model_dump(mode="json"),
        "status": status.model_dump(mode="json"),
        "timed_out": timed_out,
        "cancelled": cancelled,
        "failure_reasons": [sanitize_text(str(item)) for item in failure_reasons],
        "idempotent_resubmit_verified": backend.idempotent_resubmit_verified,
        "submit_to_running": submit_measurement,
        "cleanup_to_absent": cleanup_measurement,
        "timestamps": {
            "submit_started": backend.submit_started_wall,
            "pod_running_observed": backend.pod_running_wall,
            "cleanup_requested": backend.cleanup_requested_wall,
            "cleanup_confirmed_absent": backend.cleanup_absent_wall,
            **(
                {"cancel_requested": backend.cancel_requested_wall}
                if backend.cancel_requested_wall is not None
                else {}
            ),
        },
        "pre_cancel": pre_cancel,
        "cleanup_verified": cleanup_verified,
        "namespace_cleanup_check": {
            "job_absent": admin_snapshot.get("job_absent"),
            "pods_absent": admin_snapshot.get("pods_absent"),
            "metrics_configmap_absent": admin_snapshot.get("metrics_configmap_absent"),
            "pod_names": admin_snapshot.get("pod_names", []),
        },
        "metrics": {
            "expected_validated": True,
            "exact_raw_validated": True,
            "raw_path": artifact_records["metrics_raw"]["path"],
            "structured_path": artifact_records["metrics_structured"]["path"],
            "sha256": {
                "raw": artifact_records["metrics_raw"]["sha256"],
                "structured": artifact_records["metrics_structured"]["sha256"],
            },
            "spark_version": metrics.get("spark_version"),
            "total_amount_cents": metrics.get("total_amount_cents"),
            "mode": mode,
        },
        "logs": {
            "markers_validated": True,
            "path": artifact_records["logs"]["path"],
            "sha256": artifact_records["logs"]["sha256"],
            "markers": expected_log_markers(mode),
            "redacted": artifact_records["logs"]["redacted"],
        },
        "capture_order": list(backend.capture_order),
        "lifecycle_evidence_path": lifecycle_evidence_path,
    }
    if cancellations_path is not None:
        scenario["cancellations_path"] = cancellations_path
    return scenario


def assert_no_remote_spark_resources(
    kubectl: KubectlClient,
    *,
    namespace: str,
) -> dict[str, Any]:
    selector = f"{NAME_LABEL}=dataops-harness,{COMPONENT_LABEL}=remote-spark"
    counts: dict[str, int] = {}
    leftover: list[str] = []
    for resource in ("jobs", "pods", "configmaps", "roles", "rolebindings"):
        result = kubectl.run(
            "get",
            resource,
            "--namespace",
            namespace,
            "-l",
            selector,
            "-o",
            "json",
            timeout=30.0,
        )
        payload = _parse_json_or_none(result.stdout, f"{resource} list") or {}
        items = payload.get("items") if isinstance(payload, Mapping) else None
        resource_items = items if isinstance(items, list) else []
        resource_leftover = 0
        for item in resource_items:
            metadata = item.get("metadata") if isinstance(item, Mapping) else None
            name = metadata.get("name") if isinstance(metadata, Mapping) else "unknown"
            labels = metadata.get("labels") if isinstance(metadata, Mapping) else None
            if (
                resource in {"roles", "rolebindings"}
                and name == CONTROLLER_SERVICE_ACCOUNT
                and not (
                    isinstance(labels, Mapping)
                    and labels.get(MANAGED_LABEL) == "dataops-harness"
                )
            ):
                continue
            leftover.append(f"{resource}/{name}")
            resource_leftover += 1
        counts[resource] = resource_leftover
    if leftover:
        raise AssertionError(f"RemoteSpark resources remain after gate cleanup: {leftover}")
    return {"ok": True, "counts": counts, "selector": selector}


def _new_observed_backend(
    *,
    namespace: str,
    spec: KubernetesSparkPodConfig,
    kubectl: SubprocessKubectlTransport,
) -> ObservedKubernetesBackend:
    return ObservedKubernetesBackend(
        namespace=namespace,
        spec=spec,
        kubectl=kubectl,
        command_timeout_seconds=20.0,
        delete_timeout_seconds=45.0,
        active_deadline_grace_seconds=30.0,
        verify_idempotent_resubmit=True,
    )


def _new_lifecycle(
    backend: ObservedKubernetesBackend,
    *,
    fixture_dir: Path,
    job_timeout_seconds: float,
    poll_interval_seconds: float,
) -> RemoteSparkShadowBackend:
    return RemoteSparkShadowBackend(
        ResolvedProject(repo_root=fixture_dir),
        transport=backend,
        poll_interval_seconds=poll_interval_seconds,
        job_timeout_seconds=job_timeout_seconds,
        max_polls=5000,
    )


def _request_args(mode: str, hold_seconds: float) -> list[str]:
    return [
        "--input",
        "/work/source/sales.csv",
        "--output-dir",
        "/work/output",
        "--mode",
        mode,
        "--hold-seconds",
        f"{hold_seconds:g}",
    ]


def run_success_scenario(
    *,
    artifact_root: Path,
    admin_kubectl: KubectlClient,
    namespace: str,
    fixture_dir: Path,
    runs_dir: Path,
    spec: KubernetesSparkPodConfig,
    kubectl: SubprocessKubectlTransport,
    run_id: str,
    hold_seconds: float,
    poll_interval_seconds: float,
    success_timeout_seconds: float,
) -> dict[str, Any]:
    backend = _new_observed_backend(
        namespace=namespace,
        spec=spec,
        kubectl=kubectl,
    )
    lifecycle = _new_lifecycle(
        backend,
        fixture_dir=fixture_dir,
        job_timeout_seconds=success_timeout_seconds,
        poll_interval_seconds=poll_interval_seconds,
    )
    ctx = lifecycle.prepare_shadow(run_id, fixture_dir, runs_dir)
    request = lifecycle.build_request(
        ctx,
        "spark_smoke.py",
        args=_request_args("success", hold_seconds),
    )
    result = lifecycle._run_remote_job(ctx, request)
    if not result.succeeded:
        raise AssertionError(
            f"Success Spark Job did not succeed: state={result.status.state.value} "
            f"reasons={result.failure_reasons!r}"
        )
    handle = result.handle
    job_name = handle.job_name
    admin_snapshot = inspect_remote_spark_resources(
        admin_kubectl,
        namespace=namespace,
        job_name=job_name,
    )
    assert_resources_absent(admin_snapshot, label=f"success Job {job_name}")
    raw_metrics = backend.raw_metrics_by_job.get(job_name)
    if raw_metrics is None:
        raise AssertionError(
            f"Exact Spark metrics ConfigMap payload was not captured for {job_name!r}"
        )
    assert_lifecycle_metrics_exact(
        result.artifacts.files["metrics"],
        raw_metrics,
        scenario="success",
    )
    lifecycle_evidence = Path(result.artifacts.files["evidence"])
    records = _write_scenario_artifacts(
        artifact_root,
        scenario_name="success",
        job_name=job_name,
        logs=result.artifacts.logs,
        metrics=result.artifacts.metrics,
        raw_metrics=raw_metrics,
        lifecycle_evidence_source=lifecycle_evidence,
    )
    lifecycle.teardown(ctx)
    return _assemble_scenario_evidence(
        "success",
        mode="success",
        backend=backend,
        handle=handle,
        status=result.status,
        logs=result.artifacts.logs,
        metrics=result.artifacts.metrics,
        raw_metrics=raw_metrics,
        artifact_records=records,
        admin_snapshot=admin_snapshot,
        timed_out=False,
        cancelled=False,
        failure_reasons=result.failure_reasons,
        lifecycle_evidence_path=records["lifecycle_evidence"]["path"],
    )


def run_explicit_cancel_scenario(
    *,
    artifact_root: Path,
    admin_kubectl: KubectlClient,
    namespace: str,
    fixture_dir: Path,
    runs_dir: Path,
    spec: KubernetesSparkPodConfig,
    kubectl: SubprocessKubectlTransport,
    run_id: str,
    hold_seconds: float,
    poll_interval_seconds: float,
    cancel_ready_timeout_seconds: float,
) -> dict[str, Any]:
    backend = _new_observed_backend(
        namespace=namespace,
        spec=spec,
        kubectl=kubectl,
    )
    lifecycle = _new_lifecycle(
        backend,
        fixture_dir=fixture_dir,
        job_timeout_seconds=max(hold_seconds + 60.0, 300.0),
        poll_interval_seconds=poll_interval_seconds,
    )
    ctx = lifecycle.prepare_shadow(run_id, fixture_dir, runs_dir)
    request = lifecycle.build_request(
        ctx,
        "spark_smoke.py",
        args=_request_args("cancel", hold_seconds),
    )
    handle = lifecycle.submit_job(ctx, request)
    backend.wait_for_running_and_holding(
        handle,
        timeout_seconds=cancel_ready_timeout_seconds,
    )
    statuses = lifecycle.cancel_run(ctx, reason="kind-explicit-cancel")
    lifecycle_teardown_error: Exception | None = None
    try:
        if len(statuses) != 1:
            raise AssertionError(
                f"Explicit cancel returned {len(statuses)} statuses; expected exactly 1"
            )
        status = statuses[0]
        if (
            status.state is not RemoteSparkJobState.CANCELLED
            or status.error != "kind-explicit-cancel"
        ):
            raise AssertionError(
                f"Explicit cancel returned unexpected status {status.model_dump(mode='json')}"
            )
        admin_snapshot = inspect_remote_spark_resources(
            admin_kubectl,
            namespace=namespace,
            job_name=handle.job_name,
        )
        assert_resources_absent(admin_snapshot, label=f"explicit cancel Job {handle.job_name}")
        logs = backend.logs_by_job.get(handle.job_name)
        metrics = backend.metrics_by_job.get(handle.job_name)
        raw_metrics = backend.raw_metrics_by_job.get(handle.job_name)
        if logs is None or metrics is None or raw_metrics is None:
            raise AssertionError(
                "Explicit cancel did not capture raw logs and exact metrics before teardown"
            )
        evidence_dir = Path(str(ctx.metadata["remote_spark_evidence_dir"]))
        cancellations_source = evidence_dir / "cancellations.json"
        if not cancellations_source.is_file():
            raise AssertionError("Explicit cancel did not write cancellations.json")
        cancellations = json.loads(cancellations_source.read_text(encoding="utf-8"))
        if not isinstance(cancellations, list) or len(cancellations) != 1:
            raise AssertionError("Explicit cancel evidence must contain exactly one record")
        cancellation = cancellations[0]
        if (
            cancellation.get("job_name") != handle.job_name
            or cancellation.get("reason") != "kind-explicit-cancel"
            or cancellation.get("cancel_error") is not None
            or cancellation.get("logs_error") is not None
            or cancellation.get("metrics_error") is not None
            or cancellation.get("teardown_error") is not None
            or (cancellation.get("status") or {}).get("state") != "cancelled"
        ):
            raise AssertionError(f"Unexpected explicit cancellation evidence: {cancellation!r}")
        for key in ("logs_path", "metrics_path"):
            raw_path = cancellation.get(key)
            if not isinstance(raw_path, str) or not Path(raw_path).is_file():
                raise AssertionError(f"Explicit cancellation missing {key}: {cancellation!r}")
        assert_lifecycle_metrics_exact(
            cancellation["metrics_path"],
            raw_metrics,
            scenario="explicit_cancel",
        )
        records = _write_scenario_artifacts(
            artifact_root,
            scenario_name="explicit_cancel",
            job_name=handle.job_name,
            logs=logs,
            metrics=metrics,
            raw_metrics=raw_metrics,
            lifecycle_evidence_source=cancellations_source,
            cancellations_source=cancellations_source,
        )
        scenario = _assemble_scenario_evidence(
            "explicit_cancel",
            mode="cancel",
            backend=backend,
            handle=handle,
            status=status,
            logs=logs,
            metrics=metrics,
            raw_metrics=raw_metrics,
            artifact_records=records,
            admin_snapshot=admin_snapshot,
            timed_out=False,
            cancelled=True,
            failure_reasons=[],
            lifecycle_evidence_path=records["cancellations"]["path"],
            cancellations_path=records["cancellations"]["path"],
        )
    finally:
        try:
            lifecycle.teardown(ctx)
        except Exception as exc:  # noqa: BLE001
            lifecycle_teardown_error = exc
    if lifecycle_teardown_error is not None:
        raise lifecycle_teardown_error
    return scenario


def run_timeout_scenario(
    *,
    artifact_root: Path,
    admin_kubectl: KubectlClient,
    namespace: str,
    fixture_dir: Path,
    runs_dir: Path,
    spec: KubernetesSparkPodConfig,
    kubectl: SubprocessKubectlTransport,
    run_id: str,
    hold_seconds: float,
    poll_interval_seconds: float,
    timeout_seconds: float,
) -> dict[str, Any]:
    backend = _new_observed_backend(
        namespace=namespace,
        spec=spec,
        kubectl=kubectl,
    )
    lifecycle = _new_lifecycle(
        backend,
        fixture_dir=fixture_dir,
        job_timeout_seconds=timeout_seconds,
        poll_interval_seconds=poll_interval_seconds,
    )
    ctx = lifecycle.prepare_shadow(run_id, fixture_dir, runs_dir)
    request = lifecycle.build_request(
        ctx,
        "spark_smoke.py",
        args=_request_args("timeout", hold_seconds),
    )
    result = lifecycle._run_remote_job(ctx, request)
    if (
        not result.timed_out
        or not result.cancelled
        or result.status.state is not RemoteSparkJobState.TIMED_OUT
    ):
        raise AssertionError(
            f"Timeout scenario produced unexpected result: state={result.status.state.value} "
            f"timed_out={result.timed_out} cancelled={result.cancelled}"
        )
    handle = result.handle
    job_name = handle.job_name
    admin_snapshot = inspect_remote_spark_resources(
        admin_kubectl,
        namespace=namespace,
        job_name=job_name,
    )
    assert_resources_absent(admin_snapshot, label=f"timeout Job {job_name}")
    raw_metrics = backend.raw_metrics_by_job.get(job_name)
    if raw_metrics is None:
        raise AssertionError(
            f"Exact Spark metrics ConfigMap payload was not captured for timeout Job {job_name!r}"
        )
    assert_lifecycle_metrics_exact(
        result.artifacts.files["metrics"],
        raw_metrics,
        scenario="timeout",
    )
    records = _write_scenario_artifacts(
        artifact_root,
        scenario_name="timeout",
        job_name=job_name,
        logs=result.artifacts.logs,
        metrics=result.artifacts.metrics,
        raw_metrics=raw_metrics,
        lifecycle_evidence_source=Path(result.artifacts.files["evidence"]),
    )
    lifecycle.teardown(ctx)
    return _assemble_scenario_evidence(
        "timeout",
        mode="timeout",
        backend=backend,
        handle=handle,
        status=result.status,
        logs=result.artifacts.logs,
        metrics=result.artifacts.metrics,
        raw_metrics=raw_metrics,
        artifact_records=records,
        admin_snapshot=admin_snapshot,
        timed_out=True,
        cancelled=True,
        failure_reasons=result.failure_reasons,
        lifecycle_evidence_path=records["lifecycle_evidence"]["path"],
    )


def collect_diagnostics(
    artifact_root: Path,
    kubectl: KubectlClient | None,
    *,
    namespace: str,
    filename: str = "diagnostics.txt",
) -> dict[str, Any]:
    generated_at = _utc_now()
    sections = [f"generated_at={generated_at}", f"namespace={namespace}"]
    commands: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("resources_wide", ("get", "jobs,pods,configmaps", "--namespace", namespace, "-o", "wide")),
        ("jobs_json", ("get", "jobs", "--namespace", namespace, "-o", "json")),
        ("pods_json", ("get", "pods", "--namespace", namespace, "-o", "json")),
        (
            "events",
            (
                "get",
                "events",
                "--namespace",
                namespace,
                "--sort-by=.metadata.creationTimestamp",
            ),
        ),
        ("describe_jobs", ("describe", "jobs", "--namespace", namespace)),
        ("describe_pods", ("describe", "pods", "--namespace", namespace)),
    )
    if kubectl is None:
        sections.append("kubectl unavailable")
    else:
        for label, args in commands:
            try:
                result = kubectl.run(*args, check=False, timeout=30.0)
            except Exception as exc:  # noqa: BLE001
                sections.append(f"=== {label} ERROR ===\n{sanitize_text(str(exc))}")
                continue
            sections.append(f"=== {label} rc={result.returncode} ===")
            output = sanitize_text((result.stdout or "") + (result.stderr or ""))
            sections.append(output[:25_000])
        selector = f"{NAME_LABEL}=dataops-harness,{COMPONENT_LABEL}=remote-spark"
        try:
            pods_result = kubectl.run(
                "get",
                "pods",
                "--namespace",
                namespace,
                "-l",
                selector,
                "-o",
                "json",
                check=False,
                timeout=30.0,
            )
            pods_payload = json.loads(pods_result.stdout) if pods_result.stdout.strip() else {}
            items = pods_payload.get("items") if isinstance(pods_payload, Mapping) else []
            for item in (items if isinstance(items, list) else [])[:8]:
                metadata = item.get("metadata") if isinstance(item, Mapping) else None
                pod_name = metadata.get("name") if isinstance(metadata, Mapping) else None
                if not isinstance(pod_name, str) or not pod_name:
                    continue
                logs_result = kubectl.run(
                    "logs",
                    pod_name,
                    "--namespace",
                    namespace,
                    "-c",
                    "spark",
                    "--tail=400",
                    check=False,
                    timeout=30.0,
                )
                sections.append(f"=== pod_logs {pod_name} rc={logs_result.returncode} ===")
                output = sanitize_text((logs_result.stdout or "") + (logs_result.stderr or ""))
                sections.append(output[:30_000])
        except Exception as exc:  # noqa: BLE001
            sections.append(f"=== residual_pod_logs ERROR ===\n{sanitize_text(str(exc))}")
    text = sanitize_text("\n".join(sections) + "\n")
    path = artifact_root / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return {
        "path": path.relative_to(artifact_root).as_posix(),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "generated_at": generated_at,
    }


def _resolve_repo_path(raw: str | Path) -> Path:
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def _read_runtime_secret_from_kubeconfig(path: Path) -> str:
    payload = json.loads(path.read_text(encoding="utf-8"))
    users = payload.get("users") if isinstance(payload, Mapping) else None
    if not isinstance(users, list) or not users:
        return ""
    user = users[0].get("user") if isinstance(users[0], Mapping) else None
    token = user.get("token") if isinstance(user, Mapping) else None
    return str(token) if isinstance(token, str) else ""


def _assert_no_secret_on_disk(artifact_root: Path, secret: str) -> None:
    if not secret:
        return
    for path in artifact_root.rglob("*"):
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if secret in text:
            raise AssertionError(f"Runtime credential leaked into artifact {path.name!r}")


def _write_evidence(path: Path, evidence: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sanitized = sanitize_json(evidence)
    path.write_text(
        json.dumps(sanitized, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def run_gate(args: argparse.Namespace) -> dict[str, Any]:
    artifact_dir = _resolve_repo_path(args.artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    evidence_file = (
        _resolve_repo_path(args.evidence_file)
        if args.evidence_file
        else artifact_dir / "evidence.json"
    )
    rbac_manifest = _resolve_repo_path(args.rbac_manifest)
    fixture_dir = _resolve_repo_path(args.fixture_dir)
    context = args.context or f"kind-{args.cluster}"
    namespace = args.namespace
    gate_started = time.monotonic()
    evidence: dict[str, Any] = {
        "schema": "dataops.kubernetes-spark.kind-gate.v1",
        "status": "running",
        "started_at": _utc_now(),
        "cluster": args.cluster,
        "context": context,
        "image": args.image,
        "namespace": namespace,
        "artifact_dir": str(artifact_dir),
        "evidence_file": str(evidence_file),
        "limits": {
            "target_seconds": TARGET_SECONDS,
            "hard_limit_seconds": HARD_LIMIT_SECONDS,
        },
        "parameters": {
            "timeout_seconds": args.timeout_seconds,
            "success_timeout_seconds": args.success_timeout_seconds,
            "cancel_ready_timeout_seconds": args.cancel_ready_timeout_seconds,
            "hold_seconds": args.hold_seconds,
            "poll_interval_seconds": args.poll_interval_seconds,
        },
    }
    admin_kubectl = KubectlClient(context=context)
    runtime_secret = ""
    tempdir = tempfile.TemporaryDirectory(prefix="dataops-kubernetes-spark-")
    source_applied = False
    failure: Exception | None = None
    try:
        nodes = resolve_kind_nodes(args.cluster)
        evidence["nodes"] = nodes
        evidence["image_preloaded"] = verify_image_preloaded_on_nodes(nodes, args.image)
        rbac_manifest_summary = apply_rbac_manifest(
            admin_kubectl,
            rbac_manifest,
            namespace=namespace,
        )
        rbac_auth = verify_rbac_auth(admin_kubectl, namespace=namespace)
        controller_kubeconfig = build_controller_kubeconfig(
            admin_kubectl,
            namespace=namespace,
            destination=Path(tempdir.name) / "controller.kubeconfig",
        )
        runtime_secret = _read_runtime_secret_from_kubeconfig(controller_kubeconfig)
        controller_kubectl = KubectlClient(context=context, kubeconfig=controller_kubeconfig)
        effective = verify_effective_controller_permissions(
            controller_kubectl,
            namespace=namespace,
        )
        evidence["rbac"] = {
            **rbac_manifest_summary,
            **rbac_auth,
            "effective_controller": effective["checks"],
        }
        evidence["source_configmap"] = apply_source_configmap(
            admin_kubectl,
            fixture_dir,
            namespace=namespace,
        )
        source_applied = True
        spec = build_pod_config(args.image, source_configmap=SOURCE_CONFIGMAP_NAME)
        runs_dir = artifact_dir / "runs"
        runs_dir.mkdir(parents=True, exist_ok=True)
        kubectl_transport = SubprocessKubectlTransport(
            kubeconfig=controller_kubeconfig,
            context=context,
        )
        gate_token = secrets.token_hex(3)
        scenarios: dict[str, Any] = {}
        scenarios["success"] = run_success_scenario(
            artifact_root=artifact_dir,
            admin_kubectl=admin_kubectl,
            namespace=namespace,
            fixture_dir=fixture_dir,
            runs_dir=runs_dir,
            spec=spec,
            kubectl=kubectl_transport,
            run_id=f"ks-success-{gate_token}",
            hold_seconds=args.hold_seconds,
            poll_interval_seconds=args.poll_interval_seconds,
            success_timeout_seconds=args.success_timeout_seconds,
        )
        scenarios["explicit_cancel"] = run_explicit_cancel_scenario(
            artifact_root=artifact_dir,
            admin_kubectl=admin_kubectl,
            namespace=namespace,
            fixture_dir=fixture_dir,
            runs_dir=runs_dir,
            spec=spec,
            kubectl=kubectl_transport,
            run_id=f"ks-cancel-{gate_token}",
            hold_seconds=args.hold_seconds,
            poll_interval_seconds=args.poll_interval_seconds,
            cancel_ready_timeout_seconds=args.cancel_ready_timeout_seconds,
        )
        scenarios["timeout"] = run_timeout_scenario(
            artifact_root=artifact_dir,
            admin_kubectl=admin_kubectl,
            namespace=namespace,
            fixture_dir=fixture_dir,
            runs_dir=runs_dir,
            spec=spec,
            kubectl=kubectl_transport,
            run_id=f"ks-timeout-{gate_token}",
            hold_seconds=args.hold_seconds,
            poll_interval_seconds=args.poll_interval_seconds,
            timeout_seconds=args.timeout_seconds,
        )
        evidence["scenarios"] = scenarios
        evidence["namespace_clean"] = assert_no_remote_spark_resources(
            admin_kubectl,
            namespace=namespace,
        )
        evidence["baseline"] = {
            name: {
                "submit_to_running_seconds": scenario["submit_to_running"]["seconds"],
                "cleanup_to_absent_seconds": scenario["cleanup_to_absent"]["seconds"],
            }
            for name, scenario in scenarios.items()
        }
        evidence["status"] = "passed"
        evidence["finished_at"] = _utc_now()
        evidence["duration_seconds"] = round(max(0.0, time.monotonic() - gate_started), 3)
        validate_live_gate_evidence(evidence)
    except Exception as exc:  # noqa: BLE001
        failure = exc
        evidence["status"] = "failed"
        evidence["error"] = {
            "type": type(exc).__name__,
            "message": sanitize_text(str(exc))[:4000],
        }
        try:
            evidence["failure_diagnostics"] = collect_diagnostics(
                artifact_dir,
                admin_kubectl,
                namespace=namespace,
                filename="diagnostics-failure.txt",
            )
        except Exception as diag_exc:  # noqa: BLE001
            evidence["failure_diagnostics_error"] = sanitize_text(str(diag_exc))
        try:
            cleanup = emergency_cleanup_remote_spark(admin_kubectl, namespace=namespace)
            evidence["emergency_cleanup"] = {
                "returncode": cleanup.returncode,
                "output": sanitize_text((cleanup.stdout + cleanup.stderr)[:2000]),
            }
        except Exception as cleanup_exc:  # noqa: BLE001
            evidence["emergency_cleanup_error"] = sanitize_text(str(cleanup_exc))
    finally:
        if source_applied:
            try:
                deleted = delete_source_configmap(admin_kubectl, namespace=namespace)
                evidence["source_configmap_deleted"] = deleted.returncode == 0
                if deleted.returncode != 0 and failure is None:
                    failure = RuntimeError("Failed to delete the kind source ConfigMap")
                    evidence["status"] = "failed"
                    evidence["error"] = {
                        "type": type(failure).__name__,
                        "message": sanitize_text((deleted.stderr + deleted.stdout)[:1000]),
                    }
            except Exception as exc:  # noqa: BLE001
                evidence["source_configmap_delete_error"] = sanitize_text(str(exc))
                if failure is None:
                    failure = exc
                    evidence["status"] = "failed"
                    evidence["error"] = {
                        "type": type(exc).__name__,
                        "message": sanitize_text(str(exc))[:1000],
                    }
        try:
            evidence["diagnostics"] = collect_diagnostics(
                artifact_dir,
                admin_kubectl,
                namespace=namespace,
            )
        except Exception as exc:  # noqa: BLE001
            evidence["diagnostics_error"] = sanitize_text(str(exc))
        if runtime_secret:
            try:
                assert_no_secret_in_value(evidence, [runtime_secret])
                _assert_no_secret_on_disk(artifact_dir, runtime_secret)
            except AssertionError as exc:
                if failure is None:
                    failure = exc
                evidence["status"] = "failed"
                evidence["error"] = {
                    "type": "AssertionError",
                    "message": sanitize_text(str(exc)),
                }
        evidence["finished_at"] = _utc_now()
        evidence["duration_seconds"] = round(max(0.0, time.monotonic() - gate_started), 3)
        _write_evidence(evidence_file, evidence)
        tempdir.cleanup()
    if failure is not None:
        raise failure
    return evidence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the kind Kubernetes RemoteSparkBackend live gate."
    )
    parser.add_argument("--cluster", default=DEFAULT_CLUSTER)
    parser.add_argument("--context", default=None)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--namespace", default=DEFAULT_NAMESPACE)
    parser.add_argument("--rbac-manifest", default=DEFAULT_RBAC_MANIFEST)
    parser.add_argument("--fixture-dir", default=DEFAULT_FIXTURE_DIR)
    parser.add_argument("--artifact-dir", default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--evidence-file", default=None)
    parser.add_argument("--timeout-seconds", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--success-timeout-seconds", type=float, default=120.0)
    parser.add_argument("--cancel-ready-timeout-seconds", type=float, default=90.0)
    parser.add_argument("--hold-seconds", type=float, default=DEFAULT_HOLD_SECONDS)
    parser.add_argument("--poll-interval-seconds", type=float, default=0.25)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    for label in (
        "timeout_seconds",
        "success_timeout_seconds",
        "cancel_ready_timeout_seconds",
        "hold_seconds",
        "poll_interval_seconds",
    ):
        value = float(getattr(args, label))
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{label.replace('_', '-')} must be finite and positive")
    if args.hold_seconds <= args.timeout_seconds:
        parser.error("--hold-seconds must be greater than --timeout-seconds")
    evidence = run_gate(args)
    summary = {
        "status": evidence.get("status"),
        "evidence_file": evidence.get("evidence_file"),
        "baseline": evidence.get("baseline"),
    }
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
