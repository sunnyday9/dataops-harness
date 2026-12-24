from __future__ import annotations

import json
import math
import re
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.adapters.remote_spark import (
    RemoteSparkJobHandle,
    RemoteSparkJobRequest,
    RemoteSparkJobState,
    RemoteSparkJobStatus,
    RemoteSparkTransportError,
)

KUBERNETES_PROVIDER_NAME = "kubernetes"
_DNS_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_DNS_SUBDOMAIN_RE = re.compile(
    r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
    r"(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*$"
)
_IMAGE_RE = re.compile(r"^[^\s\x00-\x1f\x7f]+$")
_MOUNT_PATH_RE = re.compile(r"^/[^\x00]*$")

MANAGED_LABEL = "app.kubernetes.io/managed-by"
COMPONENT_LABEL = "app.kubernetes.io/component"
NAME_LABEL = "app.kubernetes.io/name"
POD_JOB_LABEL = "dataops-harness/remote-spark-job"
MANAGED_ANNOTATION = "dataops-harness/remote-spark-managed"
PAYLOAD_HASH_ANNOTATION = "dataops-harness/remote-spark-payload-hash"
RUN_ID_ANNOTATION = "dataops-harness/remote-spark-run-id"
SCRIPT_SHA_ANNOTATION = "dataops-harness/remote-spark-script-sha256"
JOB_PATH_ANNOTATION = "dataops-harness/remote-spark-job-path"
JOB_UID_ANNOTATION = "dataops-harness/remote-spark-job-uid"
METRICS_CONFIGMAP_KEY = "spark_metrics.json"
METRICS_MOUNT_PATH = "/tmp/remote-spark/spark_metrics.json"
DEFAULT_CONTAINER_NAME = "spark"
DEFAULT_SERVICE_ACCOUNT_NAME = "dataops-harness-spark-runner"
DEFAULT_CONTAINER_COMMAND = ("python", "-m", "src.adapters.kubernetes_spark_runner")
DEFAULT_MAX_PODS = 8
SUBMIT_RECOVERY_LOOKUP_ATTEMPTS = 3


def _validate_dns_label(value: str, label: str) -> str:
    if not _DNS_LABEL_RE.fullmatch(value):
        raise ValueError(
            f"{label} must be a lowercase DNS label of at most 63 characters: {value!r}."
        )
    return value


def _validate_dns_subdomain(value: str, label: str) -> str:
    if len(value) > 253 or not _DNS_SUBDOMAIN_RE.fullmatch(value):
        raise ValueError(f"{label} must be a lowercase DNS subdomain: {value!r}.")
    return value


def _validate_absolute_path(value: str, label: str) -> str:
    if not _MOUNT_PATH_RE.fullmatch(value):
        raise ValueError(f"{label} must be an absolute path without NUL bytes: {value!r}.")
    parts = Path(value).parts
    if ".." in parts:
        raise ValueError(f"{label} must not contain '..' segments: {value!r}.")
    return value


@dataclass(frozen=True)
class KubectlResult:
    """Captured result of one bounded `kubectl` command."""

    returncode: int
    stdout: str
    stderr: str


class KubectlTransportError(RuntimeError):
    """Raised when the narrow kubectl transport itself cannot execute a command."""


@runtime_checkable
class KubectlTransport(Protocol):
    """Narrow injectable boundary for namespace-scoped Kubernetes calls."""

    def run(
        self,
        args: Sequence[str],
        *,
        input_text: str | None = None,
        timeout_seconds: float = 20.0,
    ) -> KubectlResult:
        """Execute one bounded kubectl argv and return captured output."""
        ...


class SubprocessKubectlTransport:
    """Real kubectl transport with a hard per-command timeout."""

    def __init__(
        self,
        executable: str = "kubectl",
        *,
        kubeconfig: str | Path | None = None,
        context: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        if not executable or not executable.strip() or "\x00" in executable:
            raise ValueError("kubectl executable must be a non-empty path without NUL bytes.")
        if context is not None and not context.strip():
            raise ValueError("kubectl context must not be empty.")
        self.executable = executable
        self.kubeconfig = str(kubeconfig) if kubeconfig is not None else None
        self.context = context
        self.env = dict(env) if env is not None else None

    def run(
        self,
        args: Sequence[str],
        *,
        input_text: str | None = None,
        timeout_seconds: float = 20.0,
    ) -> KubectlResult:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        argv = [self.executable]
        if self.kubeconfig is not None:
            argv.extend(["--kubeconfig", self.kubeconfig])
        if self.context is not None:
            argv.extend(["--context", self.context])
        argv.extend(str(arg) for arg in args)
        try:
            completed = subprocess.run(
                argv,
                input=input_text.encode("utf-8") if input_text is not None else None,
                capture_output=True,
                timeout=timeout_seconds,
                check=False,
                env=self.env,
            )
        except subprocess.TimeoutExpired as exc:
            raise KubectlTransportError(
                f"kubectl timed out after {timeout_seconds:.1f}s for command: {' '.join(argv)}"
            ) from exc
        except OSError as exc:
            raise KubectlTransportError(f"Unable to execute kubectl: {exc}") from exc
        stdout = (completed.stdout or b"").decode("utf-8", errors="replace")
        stderr = (completed.stderr or b"").decode("utf-8", errors="replace")
        return KubectlResult(
            returncode=completed.returncode,
            stdout=stdout,
            stderr=stderr,
        )


class KubernetesVolumeMountConfig(BaseModel):
    """Trusted ConfigMap or emptyDir volume mounted into every Spark Job pod."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    mount_path: str
    config_map_name: str | None = None
    empty_dir: bool = False
    read_only: bool = True

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        return _validate_dns_label(value, "volume name")

    @field_validator("mount_path")
    @classmethod
    def _validate_mount_path(cls, value: str) -> str:
        _validate_absolute_path(value, "mount_path")
        if value == "/":
            raise ValueError("mount_path must not be the container root.")
        if value == "/tmp" or value.startswith("/tmp/"):
            raise ValueError("mount_path must not overlap the managed /tmp emptyDir volume.")
        return value

    @field_validator("config_map_name")
    @classmethod
    def _validate_config_map_name(cls, value: str | None) -> str | None:
        if value is not None:
            _validate_dns_subdomain(value, "config_map_name")
        return value

    @model_validator(mode="after")
    def _validate_source(self) -> KubernetesVolumeMountConfig:
        if bool(self.config_map_name) == self.empty_dir:
            raise ValueError(
                "Each volume must set exactly one of config_map_name or empty_dir=True."
            )
        if self.config_map_name is not None and not self.read_only:
            raise ValueError("ConfigMap volume mounts must be read_only.")
        return self


class KubernetesSparkPodConfig(BaseModel):
    """Trusted operator configuration for Kubernetes Spark Job pods.

    Request metadata never controls the image, command, service account, volumes,
    security context, or namespace.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    image: str = Field(min_length=1, max_length=512)
    service_account_name: str = DEFAULT_SERVICE_ACCOUNT_NAME
    container_name: str = DEFAULT_CONTAINER_NAME
    command: tuple[str, ...] = DEFAULT_CONTAINER_COMMAND
    image_pull_policy: Literal["Always", "IfNotPresent", "Never"] = "IfNotPresent"
    working_dir: str | None = None
    env: dict[str, str] = Field(default_factory=dict)
    volumes: tuple[KubernetesVolumeMountConfig, ...] = ()
    run_as_user: int = 10001
    termination_grace_period_seconds: int = 10
    cpu_request: str = "100m"
    memory_request: str = "256Mi"
    cpu_limit: str = "1"
    memory_limit: str = "2Gi"
    metrics_path: str = METRICS_MOUNT_PATH

    @field_validator("image")
    @classmethod
    def _validate_image(cls, value: str) -> str:
        if not _IMAGE_RE.fullmatch(value):
            raise ValueError("image must be a non-empty reference without whitespace or controls.")
        return value

    @field_validator("service_account_name")
    @classmethod
    def _validate_service_account(cls, value: str) -> str:
        return _validate_dns_subdomain(value, "service_account_name")

    @field_validator("container_name")
    @classmethod
    def _validate_container_name(cls, value: str) -> str:
        return _validate_dns_label(value, "container_name")

    @field_validator("command")
    @classmethod
    def _validate_command(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value or any(not part or "\x00" in part for part in value):
            raise ValueError("command must contain non-empty argv entries without NUL bytes.")
        return value

    @field_validator("working_dir")
    @classmethod
    def _validate_working_dir(cls, value: str | None) -> str | None:
        if value is not None:
            _validate_absolute_path(value, "working_dir")
        return value

    @field_validator("env")
    @classmethod
    def _validate_env(cls, value: dict[str, str]) -> dict[str, str]:
        reserved = {
            "REMOTE_SPARK_JOB_NAME",
            "REMOTE_SPARK_JOB_UID",
            "REMOTE_SPARK_RUN_ID",
            "REMOTE_SPARK_PAYLOAD_HASH",
            "REMOTE_SPARK_SCRIPT_SHA256",
            "REMOTE_SPARK_JOB_PATH",
            "REMOTE_SPARK_ARTIFACT_CONFIGMAP",
            "REMOTE_SPARK_NAMESPACE",
            "REMOTE_SPARK_METRICS_PATH",
        }
        for key, item in value.items():
            if not key or "=" in key or "\x00" in key or "\x00" in item:
                raise ValueError("env keys and values must be non-empty and free of NUL bytes.")
            if key in reserved:
                raise ValueError(f"env must not override managed variable {key!r}.")
        return dict(value)

    @field_validator("volumes")
    @classmethod
    def _validate_volumes(
        cls, value: tuple[KubernetesVolumeMountConfig, ...]
    ) -> tuple[KubernetesVolumeMountConfig, ...]:
        names = [item.name for item in value]
        if len(names) != len(set(names)):
            raise ValueError("volume names must be unique.")
        if "remote-spark-tmp" in names:
            raise ValueError("volume name 'remote-spark-tmp' is reserved for the /tmp emptyDir.")
        paths = [Path(item.mount_path).parts for item in value]
        if len({tuple(parts) for parts in paths}) != len(paths):
            raise ValueError("volume mount paths must be unique.")
        for index, parts in enumerate(paths):
            for other in paths[index + 1 :]:
                shared = min(len(parts), len(other))
                if parts[:shared] == other[:shared]:
                    raise ValueError("volume mount paths must not be nested or overlap.")
        return value

    @field_validator("run_as_user")
    @classmethod
    def _validate_run_as_user(cls, value: int) -> int:
        if value < 1:
            raise ValueError("run_as_user must be positive for runAsNonRoot pods.")
        return value

    @field_validator("termination_grace_period_seconds")
    @classmethod
    def _validate_termination_grace(cls, value: int) -> int:
        if value < 0 or value > 300:
            raise ValueError("termination_grace_period_seconds must be between 0 and 300.")
        return value

    @field_validator("metrics_path")
    @classmethod
    def _validate_metrics_path(cls, value: str) -> str:
        _validate_absolute_path(value, "metrics_path")
        if not value.startswith("/tmp/"):
            raise ValueError("metrics_path must be inside the writable /tmp emptyDir.")
        return value


def artifact_configmap_name(job_name: str) -> str:
    """Return the deterministic ConfigMap name that carries Spark metrics."""

    return f"{job_name}-metrics"


def artifact_role_name(job_name: str) -> str:
    """Return the deterministic per-Job Role/RoleBinding name for metrics access."""

    return f"{job_name}-metrics-writer"


class KubernetesSparkBackend:
    """`RemoteSparkBackend` implementation using namespace-scoped Kubernetes Jobs."""

    provider_name = KUBERNETES_PROVIDER_NAME

    def __init__(
        self,
        *,
        namespace: str,
        spec: KubernetesSparkPodConfig | Mapping[str, Any],
        kubectl: KubectlTransport | None = None,
        command_timeout_seconds: float = 20.0,
        delete_timeout_seconds: float = 45.0,
        active_deadline_grace_seconds: float = 30.0,
        max_pods: int = DEFAULT_MAX_PODS,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        poll_interval_seconds: float = 0.25,
    ) -> None:
        self.namespace = _validate_dns_label(namespace, "namespace")
        if isinstance(spec, KubernetesSparkPodConfig):
            self.spec = spec
        else:
            self.spec = KubernetesSparkPodConfig.model_validate(spec)
        if command_timeout_seconds <= 0:
            raise ValueError("command_timeout_seconds must be positive.")
        if delete_timeout_seconds <= 0:
            raise ValueError("delete_timeout_seconds must be positive.")
        if active_deadline_grace_seconds < 0:
            raise ValueError("active_deadline_grace_seconds must be non-negative.")
        if max_pods < 1:
            raise ValueError("max_pods must be at least 1.")
        if poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds must be positive.")
        self._kubectl = kubectl or SubprocessKubectlTransport()
        self._command_timeout = float(command_timeout_seconds)
        self._delete_timeout = float(delete_timeout_seconds)
        self._active_deadline_grace = float(active_deadline_grace_seconds)
        self._max_pods = max_pods
        self._clock = clock
        self._sleep = sleep
        self._poll_interval = float(poll_interval_seconds)
        self._log_cache: dict[tuple[str, str], str] = {}
        self._metrics_raw_cache: dict[tuple[str, str], str] = {}
        self._cancelled: set[tuple[str, str]] = set()

    @property
    def _common_labels(self) -> dict[str, str]:
        return {
            NAME_LABEL: "dataops-harness",
            COMPONENT_LABEL: "remote-spark",
            MANAGED_LABEL: "dataops-harness",
        }

    def _manifest_annotations(self, request: RemoteSparkJobRequest) -> dict[str, str]:
        job_path = request.job_path.replace("\\", "/")
        if len(job_path) > 4096 or "\x00" in job_path:
            raise RemoteSparkTransportError("request job_path is too long or contains NUL bytes.")
        if len(request.run_id) > 1024 or "\x00" in request.run_id:
            raise RemoteSparkTransportError("request run_id is too long or contains NUL bytes.")
        return {
            MANAGED_ANNOTATION: "true",
            PAYLOAD_HASH_ANNOTATION: request.payload_hash,
            RUN_ID_ANNOTATION: request.run_id,
            SCRIPT_SHA_ANNOTATION: request.script_sha256,
            JOB_PATH_ANNOTATION: job_path,
        }

    def _manifest_env(self, request: RemoteSparkJobRequest) -> dict[str, str]:
        env = dict(self.spec.env)
        env.update(
            {
                "REMOTE_SPARK_JOB_NAME": request.job_name,
                "REMOTE_SPARK_RUN_ID": request.run_id,
                "REMOTE_SPARK_PAYLOAD_HASH": request.payload_hash,
                "REMOTE_SPARK_SCRIPT_SHA256": request.script_sha256,
                "REMOTE_SPARK_JOB_PATH": request.job_path.replace("\\", "/"),
                "REMOTE_SPARK_ARTIFACT_CONFIGMAP": artifact_configmap_name(request.job_name),
                "REMOTE_SPARK_NAMESPACE": self.namespace,
                "REMOTE_SPARK_METRICS_PATH": self.spec.metrics_path,
            }
        )
        return env

    def build_job_manifest(self, request: RemoteSparkJobRequest) -> dict[str, Any]:
        """Build a deterministic, namespace-scoped Job from trusted pod configuration."""

        job_name = request.job_name
        annotations = self._manifest_annotations(request)
        labels = dict(self._common_labels)
        pod_labels = {**labels, POD_JOB_LABEL: job_name}
        volumes: list[dict[str, Any]] = []
        volume_mounts: list[dict[str, Any]] = []
        for item in self.spec.volumes:
            if item.config_map_name is not None:
                volumes.append({"name": item.name, "configMap": {"name": item.config_map_name}})
            else:
                volumes.append({"name": item.name, "emptyDir": {}})
            volume_mounts.append(
                {
                    "name": item.name,
                    "mountPath": item.mount_path,
                    "readOnly": item.read_only,
                }
            )
        volumes.append({"name": "remote-spark-tmp", "emptyDir": {}})
        volume_mounts.append({"name": "remote-spark-tmp", "mountPath": "/tmp", "readOnly": False})
        container: dict[str, Any] = {
            "name": self.spec.container_name,
            "image": self.spec.image,
            "imagePullPolicy": self.spec.image_pull_policy,
            "command": list(self.spec.command),
            "args": list(request.args),
            "env": [
                {"name": key, "value": value}
                for key, value in sorted(self._manifest_env(request).items())
            ]
            + [
                {
                    "name": "REMOTE_SPARK_JOB_UID",
                    "valueFrom": {
                        "fieldRef": {
                            "fieldPath": "metadata.labels['batch.kubernetes.io/controller-uid']"
                        }
                    },
                }
            ],
            "securityContext": {
                "allowPrivilegeEscalation": False,
                "readOnlyRootFilesystem": True,
                "capabilities": {"drop": ["ALL"]},
            },
            "resources": {
                "requests": {
                    "cpu": self.spec.cpu_request,
                    "memory": self.spec.memory_request,
                },
                "limits": {
                    "cpu": self.spec.cpu_limit,
                    "memory": self.spec.memory_limit,
                },
            },
            "volumeMounts": volume_mounts,
        }
        if self.spec.working_dir is not None:
            container["workingDir"] = self.spec.working_dir
        pod_spec: dict[str, Any] = {
            "automountServiceAccountToken": True,
            "containers": [container],
            "restartPolicy": "Never",
            "serviceAccountName": self.spec.service_account_name,
            "terminationGracePeriodSeconds": self.spec.termination_grace_period_seconds,
            "securityContext": {
                "runAsNonRoot": True,
                "runAsUser": self.spec.run_as_user,
                "runAsGroup": self.spec.run_as_user,
                "fsGroup": self.spec.run_as_user,
                "seccompProfile": {"type": "RuntimeDefault"},
            },
            "volumes": volumes,
        }
        active_deadline = max(
            1,
            math.ceil(float(request.timeout_seconds) + self._active_deadline_grace),
        )
        return {
            "apiVersion": "batch/v1",
            "kind": "Job",
            "metadata": {
                "name": job_name,
                "namespace": self.namespace,
                "labels": labels,
                "annotations": annotations,
            },
            "spec": {
                "activeDeadlineSeconds": active_deadline,
                "backoffLimit": 0,
                "completions": 1,
                "parallelism": 1,
                "suspend": True,
                "template": {
                    "metadata": {"labels": pod_labels},
                    "spec": pod_spec,
                },
            },
        }

    def _invoke(
        self,
        *args: str,
        input_text: str | None = None,
        timeout_seconds: float | None = None,
    ) -> KubectlResult:
        argv = ["--namespace", self.namespace, *args]
        timeout = self._command_timeout if timeout_seconds is None else timeout_seconds
        try:
            return self._kubectl.run(argv, input_text=input_text, timeout_seconds=timeout)
        except KubectlTransportError as exc:
            raise RemoteSparkTransportError(str(exc)) from exc
        except TimeoutError as exc:
            raise RemoteSparkTransportError(f"Kubernetes transport timed out: {exc}") from exc

    @staticmethod
    def _error_detail(result: KubectlResult) -> str:
        raw = result.stderr.strip() or result.stdout.strip() or "no error output"
        compact = " ".join(raw.split())
        return compact[:600]

    def _ok(
        self,
        *args: str,
        input_text: str | None = None,
        timeout_seconds: float | None = None,
    ) -> KubectlResult:
        result = self._invoke(
            *args,
            input_text=input_text,
            timeout_seconds=timeout_seconds,
        )
        if result.returncode != 0:
            raise RemoteSparkTransportError(
                f"kubectl {' '.join(args[:3])} failed (rc={result.returncode}): "
                f"{self._error_detail(result)}"
            )
        return result

    @staticmethod
    def _parse_json(payload: str, context: str) -> Any:
        text = payload.strip()
        if not text:
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise RemoteSparkTransportError(
                f"Kubernetes returned invalid JSON for {context}: {exc}"
            ) from exc

    def _get_job(self, job_name: str) -> dict[str, Any] | None:
        result = self._ok(
            "get",
            "job",
            job_name,
            "-o",
            "json",
            "--ignore-not-found",
        )
        loaded = self._parse_json(result.stdout, f"Job {job_name}")
        if loaded is None:
            return None
        if not isinstance(loaded, dict):
            raise RemoteSparkTransportError(f"Unexpected Kubernetes Job payload for {job_name}.")
        return loaded

    def _get_configmap(self, configmap_name: str) -> dict[str, Any] | None:
        result = self._ok(
            "get",
            "configmap",
            configmap_name,
            "-o",
            "json",
            "--ignore-not-found",
        )
        loaded = self._parse_json(result.stdout, f"ConfigMap {configmap_name}")
        if loaded is None:
            return None
        if not isinstance(loaded, dict):
            raise RemoteSparkTransportError(
                f"Unexpected Kubernetes ConfigMap payload for {configmap_name}."
            )
        return loaded

    def _get_role(self, role_name: str) -> dict[str, Any] | None:
        result = self._ok(
            "get",
            "role",
            role_name,
            "-o",
            "json",
            "--ignore-not-found",
        )
        loaded = self._parse_json(result.stdout, f"Role {role_name}")
        if loaded is None:
            return None
        if not isinstance(loaded, dict):
            raise RemoteSparkTransportError(f"Unexpected Kubernetes Role payload for {role_name}.")
        return loaded

    def _get_rolebinding(self, rolebinding_name: str) -> dict[str, Any] | None:
        result = self._ok(
            "get",
            "rolebinding",
            rolebinding_name,
            "-o",
            "json",
            "--ignore-not-found",
        )
        loaded = self._parse_json(result.stdout, f"RoleBinding {rolebinding_name}")
        if loaded is None:
            return None
        if not isinstance(loaded, dict):
            raise RemoteSparkTransportError(
                f"Unexpected Kubernetes RoleBinding payload for {rolebinding_name}."
            )
        return loaded

    def _list_job_pods(self, job_name: str) -> list[dict[str, Any]]:
        result = self._ok(
            "get",
            "pods",
            "-l",
            f"{POD_JOB_LABEL}={job_name}",
            "-o",
            "json",
        )
        loaded = self._parse_json(result.stdout, f"Pod list for {job_name}")
        if loaded is None:
            return []
        if not isinstance(loaded, dict):
            raise RemoteSparkTransportError(f"Unexpected Kubernetes Pod list for {job_name}.")
        items = loaded.get("items", [])
        if not isinstance(items, list):
            raise RemoteSparkTransportError(f"Unexpected Kubernetes Pod items for {job_name}.")
        pods = [item for item in items if isinstance(item, dict)]
        return sorted(
            pods,
            key=lambda pod: (
                str(((pod.get("metadata") or {}).get("creationTimestamp")) or ""),
                str(((pod.get("metadata") or {}).get("name")) or ""),
            ),
        )

    @staticmethod
    def _pod_name(pod: Mapping[str, Any]) -> str:
        metadata = pod.get("metadata") or {}
        name = metadata.get("name") if isinstance(metadata, Mapping) else None
        if not isinstance(name, str) or not name:
            raise RemoteSparkTransportError("Kubernetes Pod metadata is missing a name.")
        return name

    def _handle_for_existing_job(
        self,
        request: RemoteSparkJobRequest,
        job: Mapping[str, Any],
    ) -> RemoteSparkJobHandle:
        metadata = job.get("metadata") or {}
        annotations = metadata.get("annotations") if isinstance(metadata, Mapping) else None
        annotations = annotations if isinstance(annotations, Mapping) else {}
        existing_payload = annotations.get(PAYLOAD_HASH_ANNOTATION)
        existing_run = annotations.get(RUN_ID_ANNOTATION)
        existing_script = annotations.get(SCRIPT_SHA_ANNOTATION)
        existing_managed = annotations.get(MANAGED_ANNOTATION)
        if (
            existing_managed != "true"
            or existing_payload != request.payload_hash
            or existing_run != request.run_id
            or existing_script != request.script_sha256
        ):
            raise RemoteSparkTransportError(
                f"Kubernetes Job name collision for {request.job_name!r}: "
                f"expected payload {request.payload_hash}, found {existing_payload!r}; "
                "refusing to reuse or overwrite an existing Job with different identity."
            )
        uid = metadata.get("uid") if isinstance(metadata, Mapping) else None
        if not isinstance(uid, str) or not uid:
            raise RemoteSparkTransportError(f"Kubernetes Job {request.job_name!r} has no UID.")
        return RemoteSparkJobHandle(
            job_name=request.job_name,
            job_id=uid,
            run_id=request.run_id,
            payload_hash=request.payload_hash,
            provider=KUBERNETES_PROVIDER_NAME,
        )

    def _job_scope_metadata(
        self,
        handle: RemoteSparkJobHandle,
        *,
        name: str,
    ) -> dict[str, Any]:
        return {
            "name": name,
            "namespace": self.namespace,
            "labels": {**self._common_labels, POD_JOB_LABEL: handle.job_name},
            "annotations": {
                MANAGED_ANNOTATION: "true",
                PAYLOAD_HASH_ANNOTATION: handle.payload_hash,
                JOB_UID_ANNOTATION: handle.job_id,
            },
        }

    def _build_metrics_role_manifest(self, handle: RemoteSparkJobHandle) -> dict[str, Any]:
        return {
            "apiVersion": "rbac.authorization.k8s.io/v1",
            "kind": "Role",
            "metadata": self._job_scope_metadata(
                handle,
                name=artifact_role_name(handle.job_name),
            ),
            "rules": [
                {
                    "apiGroups": [""],
                    "resources": ["configmaps"],
                    "resourceNames": [artifact_configmap_name(handle.job_name)],
                    "verbs": ["get", "update"],
                }
            ],
        }

    def _build_metrics_rolebinding_manifest(
        self,
        handle: RemoteSparkJobHandle,
    ) -> dict[str, Any]:
        role_name = artifact_role_name(handle.job_name)
        return {
            "apiVersion": "rbac.authorization.k8s.io/v1",
            "kind": "RoleBinding",
            "metadata": self._job_scope_metadata(handle, name=role_name),
            "roleRef": {
                "apiGroup": "rbac.authorization.k8s.io",
                "kind": "Role",
                "name": role_name,
            },
            "subjects": [
                {
                    "kind": "ServiceAccount",
                    "name": self.spec.service_account_name,
                    "namespace": self.namespace,
                }
            ],
        }

    def _build_empty_metrics_configmap(self, handle: RemoteSparkJobHandle) -> dict[str, Any]:
        return {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": self._job_scope_metadata(
                handle,
                name=artifact_configmap_name(handle.job_name),
            ),
            "data": {},
        }

    @staticmethod
    def _managed_metadata_matches(
        handle: RemoteSparkJobHandle,
        resource: Mapping[str, Any],
    ) -> bool:
        metadata = resource.get("metadata") or {}
        if not isinstance(metadata, Mapping):
            return False
        labels = metadata.get("labels")
        labels = labels if isinstance(labels, Mapping) else {}
        annotations = metadata.get("annotations")
        annotations = annotations if isinstance(annotations, Mapping) else {}
        return (
            labels.get(POD_JOB_LABEL) == handle.job_name
            and annotations.get(MANAGED_ANNOTATION) == "true"
            and annotations.get(PAYLOAD_HASH_ANNOTATION) == handle.payload_hash
            and annotations.get(JOB_UID_ANNOTATION) == handle.job_id
        )

    def _assert_role_matches(
        self,
        handle: RemoteSparkJobHandle,
        role: Mapping[str, Any],
    ) -> None:
        name = artifact_role_name(handle.job_name)
        if not self._managed_metadata_matches(handle, role):
            raise RemoteSparkTransportError(
                f"Kubernetes Role {name!r} belongs to a different Job payload or UID."
            )
        rules = role.get("rules")
        expected = self._build_metrics_role_manifest(handle)["rules"]
        if not isinstance(rules, list) or len(rules) != len(expected):
            raise RemoteSparkTransportError(
                f"Kubernetes Role {name!r} does not match the metrics-only rule."
            )
        rule = rules[0]
        expected_rule = expected[0]
        if (
            not isinstance(rule, Mapping)
            or list(rule.get("apiGroups") or []) != expected_rule["apiGroups"]
            or list(rule.get("resources") or []) != expected_rule["resources"]
            or list(rule.get("resourceNames") or []) != expected_rule["resourceNames"]
            or set(rule.get("verbs") or []) != set(expected_rule["verbs"])
        ):
            raise RemoteSparkTransportError(
                f"Kubernetes Role {name!r} does not match the metrics-only rule."
            )

    def _assert_rolebinding_matches(
        self,
        handle: RemoteSparkJobHandle,
        binding: Mapping[str, Any],
    ) -> None:
        name = artifact_role_name(handle.job_name)
        if not self._managed_metadata_matches(handle, binding):
            raise RemoteSparkTransportError(
                f"Kubernetes RoleBinding {name!r} belongs to a different Job payload or UID."
            )
        expected = self._build_metrics_rolebinding_manifest(handle)
        if binding.get("roleRef") != expected["roleRef"]:
            raise RemoteSparkTransportError(
                f"Kubernetes RoleBinding {name!r} has an unexpected roleRef."
            )
        subjects = binding.get("subjects")
        if not isinstance(subjects, list) or len(subjects) != 1:
            raise RemoteSparkTransportError(
                f"Kubernetes RoleBinding {name!r} has unexpected subjects."
            )
        subject = subjects[0]
        expected_subject = expected["subjects"][0]
        if (
            not isinstance(subject, Mapping)
            or subject.get("kind") != expected_subject["kind"]
            or subject.get("name") != expected_subject["name"]
            or subject.get("namespace") != expected_subject["namespace"]
        ):
            raise RemoteSparkTransportError(
                f"Kubernetes RoleBinding {name!r} has unexpected subjects."
            )

    def _create_scoped_resource(
        self,
        kind: str,
        manifest: Mapping[str, Any],
        *,
        getter: Callable[[str], dict[str, Any] | None],
        validator: Callable[[dict[str, Any]], None],
    ) -> dict[str, Any]:
        name = str((manifest.get("metadata") or {}).get("name") or "")
        result = self._invoke(
            "create",
            "-f",
            "-",
            "-o",
            "json",
            input_text=json.dumps(manifest, sort_keys=True),
        )
        if result.returncode != 0:
            detail = self._error_detail(result)
            if "already exists" not in detail.lower():
                raise RemoteSparkTransportError(
                    f"kubectl create {kind} {name} failed (rc={result.returncode}): {detail}"
                )
            existing = getter(name)
            if existing is None:
                raise RemoteSparkTransportError(
                    f"kubectl create {kind} {name} reported already exists but it was not found."
                )
            validator(existing)
            return existing
        created = self._parse_json(result.stdout, f"created {kind} {name}")
        if not isinstance(created, dict):
            raise RemoteSparkTransportError(
                f"Kubernetes did not return the created {kind} object for {name}."
            )
        validator(created)
        return created

    def _ensure_metrics_scope(self, handle: RemoteSparkJobHandle) -> None:
        role_name = artifact_role_name(handle.job_name)
        role = self._get_role(role_name)
        if role is None:
            self._create_scoped_resource(
                "Role",
                self._build_metrics_role_manifest(handle),
                getter=self._get_role,
                validator=lambda item: self._assert_role_matches(handle, item),
            )
        else:
            self._assert_role_matches(handle, role)

        binding = self._get_rolebinding(role_name)
        if binding is None:
            self._create_scoped_resource(
                "RoleBinding",
                self._build_metrics_rolebinding_manifest(handle),
                getter=self._get_rolebinding,
                validator=lambda item: self._assert_rolebinding_matches(handle, item),
            )
        else:
            self._assert_rolebinding_matches(handle, binding)

        artifact_name = artifact_configmap_name(handle.job_name)
        configmap = self._get_configmap(artifact_name)
        if configmap is None:
            self._create_scoped_resource(
                "ConfigMap",
                self._build_empty_metrics_configmap(handle),
                getter=self._get_configmap,
                validator=lambda item: self._assert_metrics_configmap_matches(handle, item),
            )
        else:
            self._assert_metrics_configmap_matches(handle, configmap)

    def _lookup_submitted_job(
        self,
        job_name: str,
    ) -> tuple[dict[str, Any] | None, RemoteSparkTransportError | None]:
        last_error: RemoteSparkTransportError | None = None
        for attempt in range(SUBMIT_RECOVERY_LOOKUP_ATTEMPTS):
            try:
                job = self._get_job(job_name)
            except RemoteSparkTransportError as exc:
                last_error = exc
            else:
                if job is not None:
                    return job, None
                last_error = None
            if attempt + 1 < SUBMIT_RECOVERY_LOOKUP_ATTEMPTS:
                self._sleep(self._poll_interval)
        return None, last_error

    def _recover_submitted_job(
        self,
        request: RemoteSparkJobRequest,
        cause: RemoteSparkTransportError,
    ) -> RemoteSparkJobHandle:
        job, lookup_error = self._lookup_submitted_job(request.job_name)
        if lookup_error is not None:
            raise RemoteSparkTransportError(
                f"{cause}; recovery lookup failed: {lookup_error}"
            ) from cause
        if job is None:
            raise cause
        try:
            return self._handle_for_existing_job(request, job)
        except RemoteSparkTransportError as identity_error:
            raise RemoteSparkTransportError(
                f"{cause}; recovery identity check failed: {identity_error}"
            ) from cause

    def _unsuspend_job(self, handle: RemoteSparkJobHandle) -> None:
        job = self._get_job(handle.job_name)
        if job is None:
            raise RemoteSparkTransportError(
                f"Kubernetes Job {handle.job_name!r} disappeared before unsuspend."
            )
        metadata = job.get("metadata") or {}
        if not isinstance(metadata, Mapping) or metadata.get("uid") != handle.job_id:
            raise RemoteSparkTransportError(
                f"Kubernetes Job {handle.job_name!r} was replaced before unsuspend."
            )
        spec = job.get("spec") or {}
        if not isinstance(spec, Mapping) or spec.get("suspend") is not True:
            return
        patch_ops = [
            {"op": "test", "path": "/metadata/uid", "value": handle.job_id},
            {"op": "replace", "path": "/spec/suspend", "value": False},
        ]
        self._ok(
            "patch",
            "job",
            handle.job_name,
            "--type=json",
            "-p",
            json.dumps(patch_ops, separators=(",", ":")),
        )

    def _submit_handle(
        self,
        handle: RemoteSparkJobHandle,
        *,
        cleanup_on_failure: bool = False,
    ) -> RemoteSparkJobHandle:
        try:
            self._ensure_metrics_scope(handle)
            self._unsuspend_job(handle)
        except Exception as exc:
            if cleanup_on_failure:
                try:
                    self.teardown(handle)
                except RemoteSparkTransportError as cleanup_error:
                    raise RemoteSparkTransportError(
                        f"{exc}; cleanup after failed submit also failed: {cleanup_error}"
                    ) from exc
            raise
        return handle

    def submit(self, request: RemoteSparkJobRequest) -> RemoteSparkJobHandle:
        job_name = request.job_name
        existing = self._get_job(job_name)
        if existing is not None:
            return self._submit_handle(self._handle_for_existing_job(request, existing))

        artifact_name = artifact_configmap_name(job_name)
        if self._get_configmap(artifact_name) is not None:
            raced = self._get_job(job_name)
            if raced is not None:
                return self._submit_handle(self._handle_for_existing_job(request, raced))
            raise RemoteSparkTransportError(
                f"Metrics ConfigMap {artifact_name!r} already exists without its Job."
            )
        manifest = self.build_job_manifest(request)
        try:
            create_result = self._invoke(
                "create",
                "-f",
                "-",
                "-o",
                "json",
                input_text=json.dumps(manifest, sort_keys=True),
            )
        except RemoteSparkTransportError as exc:
            return self._submit_handle(self._recover_submitted_job(request, exc))
        if create_result.returncode != 0:
            detail = self._error_detail(create_result)
            if "already exists" in detail.lower():
                raced = self._get_job(job_name)
                if raced is not None:
                    return self._submit_handle(self._handle_for_existing_job(request, raced))
            cause = RemoteSparkTransportError(
                f"kubectl create Job {job_name} failed (rc={create_result.returncode}): {detail}"
            )
            return self._submit_handle(self._recover_submitted_job(request, cause))
        try:
            created = self._parse_json(create_result.stdout, f"created Job {job_name}")
            if not isinstance(created, dict):
                raise RemoteSparkTransportError(
                    f"Kubernetes did not return the created Job object for {job_name}."
                )
            handle = self._handle_for_existing_job(request, created)
        except RemoteSparkTransportError as exc:
            return self._submit_handle(self._recover_submitted_job(request, exc))
        return self._submit_handle(handle, cleanup_on_failure=True)

    @staticmethod
    def _parse_timestamp(value: Any) -> datetime | None:
        if not isinstance(value, str) or not value.strip():
            return None
        text = value.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed

    @classmethod
    def _duration_ms(cls, status: Mapping[str, Any]) -> float | None:
        started = cls._parse_timestamp(status.get("startTime"))
        finished = cls._parse_timestamp(status.get("completionTime"))
        if started is None or finished is None:
            return None
        return max(0.0, (finished - started).total_seconds() * 1000.0)

    def _owned_pods(self, handle: RemoteSparkJobHandle) -> list[dict[str, Any]]:
        return [
            pod
            for pod in self._list_job_pods(handle.job_name)
            if any(
                owner.get("kind") == "Job"
                and owner.get("name") == handle.job_name
                and owner.get("uid") == handle.job_id
                for owner in (pod.get("metadata") or {}).get("ownerReferences", [])
            )
        ]

    def _pod_exit_code(self, handle: RemoteSparkJobHandle, container_name: str) -> int | None:
        pods = self._owned_pods(handle)
        for pod in pods:
            status = pod.get("status") or {}
            container_statuses = (
                status.get("containerStatuses") if isinstance(status, Mapping) else None
            )
            if not isinstance(container_statuses, list):
                continue
            for item in container_statuses:
                if not isinstance(item, Mapping):
                    continue
                if item.get("name") != container_name:
                    continue
                state = item.get("state") or {}
                terminated = state.get("terminated") if isinstance(state, Mapping) else None
                if not isinstance(terminated, Mapping):
                    last_state = item.get("lastState") or {}
                    terminated = (
                        last_state.get("terminated") if isinstance(last_state, Mapping) else None
                    )
                if isinstance(terminated, Mapping):
                    exit_code = terminated.get("exitCode")
                    if isinstance(exit_code, int) and not isinstance(exit_code, bool):
                        return exit_code
        return None

    @staticmethod
    def _assert_job_identity(handle: RemoteSparkJobHandle, job: Mapping[str, Any]) -> None:
        metadata = job.get("metadata") or {}
        annotations = metadata.get("annotations") if isinstance(metadata, Mapping) else None
        annotations = annotations if isinstance(annotations, Mapping) else {}
        if (
            metadata.get("uid") != handle.job_id
            or annotations.get(MANAGED_ANNOTATION) != "true"
            or annotations.get(PAYLOAD_HASH_ANNOTATION) != handle.payload_hash
        ):
            raise RemoteSparkTransportError(
                f"Kubernetes Job {handle.job_name!r} no longer matches handle UID and payload."
            )

    def _status_from_job(
        self,
        handle: RemoteSparkJobHandle,
        job: Mapping[str, Any],
    ) -> RemoteSparkJobStatus:
        self._assert_job_identity(handle, job)
        metadata = job.get("metadata") or {}
        if metadata.get("deletionTimestamp"):
            return RemoteSparkJobStatus(
                state=RemoteSparkJobState.CANCELLED,
                message=f"Kubernetes Job {handle.job_name} is being deleted",
                exit_code=143,
                error="deletion requested",
            )
        status = job.get("status") or {}
        status = status if isinstance(status, Mapping) else {}
        conditions = status.get("conditions") or []
        conditions = [item for item in conditions if isinstance(item, Mapping)]
        duration = self._duration_ms(status)
        for condition in conditions:
            if condition.get("type") == "Failed" and condition.get("status") == "True":
                reason = str(condition.get("reason") or "JobFailed")
                message = str(condition.get("message") or reason)
                exit_code = self._pod_exit_code(handle, self.spec.container_name)
                return RemoteSparkJobStatus(
                    state=RemoteSparkJobState.FAILED,
                    message=f"Kubernetes Job {handle.job_name} failed: {reason}",
                    exit_code=exit_code if exit_code is not None else 1,
                    error=message,
                    duration_ms=duration,
                )
        for condition in conditions:
            if condition.get("type") == "Complete" and condition.get("status") == "True":
                return RemoteSparkJobStatus(
                    state=RemoteSparkJobState.SUCCEEDED,
                    message=f"Kubernetes Job {handle.job_name} completed",
                    exit_code=0,
                    duration_ms=duration,
                )
        active = status.get("active")
        if isinstance(active, int) and active > 0:
            return RemoteSparkJobStatus(
                state=RemoteSparkJobState.RUNNING,
                message=f"Kubernetes Job {handle.job_name} has {active} active pod(s)",
                duration_ms=duration,
            )
        return RemoteSparkJobStatus(
            state=RemoteSparkJobState.PENDING,
            message=f"Kubernetes Job {handle.job_name} is pending",
            duration_ms=duration,
        )

    def poll(self, handle: RemoteSparkJobHandle) -> RemoteSparkJobStatus:
        key = (handle.job_name, handle.job_id)
        job = self._get_job(handle.job_name)
        if job is None:
            if key in self._cancelled:
                return RemoteSparkJobStatus(
                    state=RemoteSparkJobState.CANCELLED,
                    message=f"Kubernetes Job {handle.job_name} was cancelled",
                    exit_code=143,
                    error="cancelled",
                )
            raise RemoteSparkTransportError(
                f"Kubernetes Job {handle.job_name!r} was not found while polling."
            )
        return self._status_from_job(handle, job)

    def _pod_logs(self, pod_name: str) -> str:
        result = self._ok(
            "logs",
            pod_name,
            "-c",
            self.spec.container_name,
        )
        return result.stdout

    def _collect_pod_logs(self, handle: RemoteSparkJobHandle) -> str:
        job_name = handle.job_name
        pods = self._owned_pods(handle)
        if not pods:
            raise RemoteSparkTransportError(
                f"No Kubernetes Pod found for Job {job_name!r} while collecting logs."
            )
        chunks: list[str] = []
        errors: list[str] = []
        for pod in pods:
            pod_name = self._pod_name(pod)
            try:
                chunks.append(self._pod_logs(pod_name))
            except RemoteSparkTransportError as exc:
                errors.append(f"{pod_name}: {exc}")
        if not chunks and errors:
            raise RemoteSparkTransportError(
                f"Unable to collect Pod logs for Job {job_name!r}: {' | '.join(errors)}"
            )
        return "\n".join(chunks)

    def fetch_logs(self, handle: RemoteSparkJobHandle) -> str:
        key = (handle.job_name, handle.job_id)
        cached = self._log_cache.get(key)
        if cached is not None:
            return cached
        return self._collect_pod_logs(handle)

    @staticmethod
    def _metrics_configmap_matches(
        handle: RemoteSparkJobHandle,
        configmap: Mapping[str, Any],
    ) -> bool:
        metadata = configmap.get("metadata") or {}
        labels = metadata.get("labels") if isinstance(metadata, Mapping) else None
        labels = labels if isinstance(labels, Mapping) else {}
        annotations = metadata.get("annotations") if isinstance(metadata, Mapping) else None
        annotations = annotations if isinstance(annotations, Mapping) else {}
        return (
            labels.get(POD_JOB_LABEL) == handle.job_name
            and annotations.get(MANAGED_ANNOTATION) == "true"
            and annotations.get(PAYLOAD_HASH_ANNOTATION) == handle.payload_hash
            and annotations.get(JOB_UID_ANNOTATION) == handle.job_id
        )

    def _assert_metrics_configmap_matches(
        self,
        handle: RemoteSparkJobHandle,
        configmap: Mapping[str, Any],
    ) -> None:
        if not self._metrics_configmap_matches(handle, configmap):
            artifact_name = artifact_configmap_name(handle.job_name)
            raise RemoteSparkTransportError(
                f"Spark metrics ConfigMap {artifact_name!r} belongs to a different Job payload or UID."
            )

    def _get_owned_metrics(self, handle: RemoteSparkJobHandle) -> dict[str, Any] | None:
        artifact_name = artifact_configmap_name(handle.job_name)
        configmap = self._get_configmap(artifact_name)
        if configmap is None:
            return None
        if not self._metrics_configmap_matches(handle, configmap):
            raise RemoteSparkTransportError(
                f"Spark metrics ConfigMap {artifact_name!r} belongs to a different Job payload or UID."
            )
        return configmap

    def _metrics_configmap_uid_present(self, handle: RemoteSparkJobHandle) -> bool:
        configmap = self._get_configmap(artifact_configmap_name(handle.job_name))
        if configmap is None:
            return False
        metadata = configmap.get("metadata") or {}
        annotations = metadata.get("annotations") if isinstance(metadata, Mapping) else None
        annotations = annotations if isinstance(annotations, Mapping) else {}
        return annotations.get(JOB_UID_ANNOTATION) == handle.job_id

    def _delete_metrics_configmap_if_present(self, handle: RemoteSparkJobHandle) -> None:
        artifact_name = artifact_configmap_name(handle.job_name)
        configmap = self._get_configmap(artifact_name)
        if configmap is None:
            return
        metadata = configmap.get("metadata") or {}
        annotations = metadata.get("annotations") if isinstance(metadata, Mapping) else None
        annotations = annotations if isinstance(annotations, Mapping) else {}
        owner_uid = annotations.get(JOB_UID_ANNOTATION)
        if isinstance(owner_uid, str) and owner_uid and owner_uid != handle.job_id:
            return
        if not self._metrics_configmap_matches(handle, configmap):
            raise RemoteSparkTransportError(
                f"Spark metrics ConfigMap {artifact_name!r} belongs to a different Job payload or UID."
            )
        self._delete_by_uid("configmaps", configmap)
        if not self._wait_for(lambda: not self._metrics_configmap_uid_present(handle)):
            raise RemoteSparkTransportError(
                f"Spark metrics ConfigMap {artifact_name!r} is still present after teardown."
            )

    def _delete_metrics_access_if_present(self, handle: RemoteSparkJobHandle) -> None:
        name = artifact_role_name(handle.job_name)
        binding = self._get_rolebinding(name)
        if binding is not None:
            metadata = binding.get("metadata") or {}
            annotations = metadata.get("annotations") if isinstance(metadata, Mapping) else None
            annotations = annotations if isinstance(annotations, Mapping) else {}
            owner_uid = annotations.get(JOB_UID_ANNOTATION)
            if not (isinstance(owner_uid, str) and owner_uid and owner_uid != handle.job_id):
                self._assert_rolebinding_matches(handle, binding)
                self._delete_by_uid("rolebindings", binding)
        role = self._get_role(name)
        if role is not None:
            metadata = role.get("metadata") or {}
            annotations = metadata.get("annotations") if isinstance(metadata, Mapping) else None
            annotations = annotations if isinstance(annotations, Mapping) else {}
            owner_uid = annotations.get(JOB_UID_ANNOTATION)
            if not (isinstance(owner_uid, str) and owner_uid and owner_uid != handle.job_id):
                self._assert_role_matches(handle, role)
                self._delete_by_uid("roles", role)

    @staticmethod
    def _parse_metrics_artifact(
        artifact_name: str,
        raw: str,
    ) -> dict[str, Any]:
        try:
            loaded = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RemoteSparkTransportError(
                f"Spark metrics ConfigMap {artifact_name!r} contains invalid JSON: {exc}"
            ) from exc
        if not isinstance(loaded, dict):
            raise RemoteSparkTransportError(
                f"Spark metrics ConfigMap {artifact_name!r} must contain a JSON object."
            )
        return loaded

    def _load_metrics_artifact(
        self,
        handle: RemoteSparkJobHandle,
    ) -> tuple[dict[str, Any], str] | None:
        artifact_name = artifact_configmap_name(handle.job_name)
        configmap = self._get_owned_metrics(handle)
        if configmap is None:
            return None
        data = configmap.get("data") or {}
        raw = data.get(METRICS_CONFIGMAP_KEY) if isinstance(data, Mapping) else None
        if raw is None and isinstance(data, Mapping) and not data:
            # Controller pre-creates the empty owned ConfigMap before the runner uploads.
            return None
        if not isinstance(raw, str):
            raise RemoteSparkTransportError(
                f"Spark metrics ConfigMap {artifact_name!r} is missing {METRICS_CONFIGMAP_KEY!r}."
            )
        return self._parse_metrics_artifact(artifact_name, raw), raw

    def _resolve_metrics_artifact(
        self,
        handle: RemoteSparkJobHandle,
    ) -> tuple[dict[str, Any], str]:
        key = (handle.job_name, handle.job_id)
        loaded = self._load_metrics_artifact(handle)
        if loaded is not None:
            parsed, raw = loaded
            self._metrics_raw_cache[key] = raw
            return parsed, raw
        artifact_name = artifact_configmap_name(handle.job_name)
        cached = self._metrics_raw_cache.get(key)
        if cached is None:
            raise RemoteSparkTransportError(
                f"Spark metrics ConfigMap {artifact_name!r} was not produced for "
                f"Job {handle.job_name!r}."
            )
        return self._parse_metrics_artifact(artifact_name, cached), cached

    def fetch_metrics_raw(self, handle: RemoteSparkJobHandle) -> str:
        _, raw = self._resolve_metrics_artifact(handle)
        return raw

    def metrics_raw_from_last_fetch(self, handle: RemoteSparkJobHandle) -> str | None:
        """Return raw metrics captured by the immediately preceding successful fetch."""
        return self._metrics_raw_cache.get((handle.job_name, handle.job_id))

    def fetch_metrics(self, handle: RemoteSparkJobHandle) -> dict[str, Any]:
        parsed, _ = self._resolve_metrics_artifact(handle)
        return parsed

    def cancel(self, handle: RemoteSparkJobHandle, *, reason: str = "") -> RemoteSparkJobStatus:
        key = (handle.job_name, handle.job_id)
        message = reason or "cancelled"
        job = self._get_job(handle.job_name)
        if job is None:
            self._cancelled.add(key)
            return RemoteSparkJobStatus(
                state=RemoteSparkJobState.CANCELLED,
                message=message,
                exit_code=143,
                error=message,
            )
        current = self._status_from_job(handle, job)
        if current.is_terminal:
            return current
        try:
            self._log_cache[key] = self._collect_pod_logs(handle)
        except RemoteSparkTransportError:
            # Cancellation must still stop the Job; fetch_logs can retry before teardown.
            pass
        self._delete_by_uid("jobs", job, propagation="Background")
        self._cancelled.add(key)
        return RemoteSparkJobStatus(
            state=RemoteSparkJobState.CANCELLED,
            message=message,
            exit_code=143,
            error=message,
        )

    def _delete_by_uid(
        self, resource: str, obj: Mapping[str, Any], *, propagation: str = "Background"
    ) -> None:
        metadata = obj.get("metadata") or {}
        name, uid = metadata.get("name"), metadata.get("uid")
        if not isinstance(name, str) or not isinstance(uid, str) or not uid:
            raise RemoteSparkTransportError(
                f"Kubernetes {resource} deletion requires name and UID."
            )
        _validate_dns_subdomain(name, "resource name")
        if resource == "jobs":
            api = "/apis/batch/v1"
        elif resource in {"roles", "rolebindings"}:
            api = "/apis/rbac.authorization.k8s.io/v1"
        else:
            api = "/api/v1"
        endpoint = f"{api}/namespaces/{self.namespace}/{resource}/{name}"
        options = {
            "apiVersion": "v1",
            "kind": "DeleteOptions",
            "preconditions": {"uid": uid},
            "propagationPolicy": propagation,
        }
        result = self._invoke(
            "delete", f"--raw={endpoint}", "-f", "-", input_text=json.dumps(options)
        )
        if result.returncode != 0:
            detail = self._error_detail(result)
            if "(notfound)" not in detail.lower():
                raise RemoteSparkTransportError(
                    f"Kubernetes could not delete {resource} {name!r}: {detail}"
                )

    def _delete_job_if_present(self, handle: RemoteSparkJobHandle) -> None:
        job = self._get_job(handle.job_name)
        if job is None:
            return
        metadata = job.get("metadata") or {}
        if metadata.get("uid") != handle.job_id:
            return
        self._assert_job_identity(handle, job)
        self._delete_by_uid("jobs", job, propagation="Foreground")
        if not self._wait_for(lambda: not self._job_uid_present(handle)):
            raise RemoteSparkTransportError(
                f"Kubernetes Job {handle.job_name!r} is still present after teardown."
            )

    def _job_uid_present(self, handle: RemoteSparkJobHandle) -> bool:
        job = self._get_job(handle.job_name)
        if job is None:
            return False
        metadata = job.get("metadata") or {}
        return metadata.get("uid") == handle.job_id

    def _wait_for(self, predicate: Callable[[], bool]) -> bool:
        deadline = self._clock() + max(1.0, self._delete_timeout)
        while True:
            if predicate():
                return True
            remaining = deadline - self._clock()
            if remaining <= 0:
                return False
            self._sleep(min(self._poll_interval, remaining))

    def teardown(self, handle: RemoteSparkJobHandle) -> None:
        key = (handle.job_name, handle.job_id)
        errors: list[str] = []
        try:
            self._delete_job_if_present(handle)
        except RemoteSparkTransportError as exc:
            errors.append(str(exc))
        try:
            pods = self._owned_pods(handle)
            if len(pods) > self._max_pods:
                raise RemoteSparkTransportError(
                    f"Refusing to delete {len(pods)} Pods for Job {handle.job_name!r}; "
                    f"limit is {self._max_pods}."
                )
            if pods:
                for pod in pods:
                    self._delete_by_uid("pods", pod)
                if not self._wait_for(lambda: not self._owned_pods(handle)):
                    remaining_pods = self._owned_pods(handle)
                    names = ", ".join(self._pod_name(pod) for pod in remaining_pods)
                    raise RemoteSparkTransportError(
                        f"Kubernetes Pods for Job {handle.job_name!r} remain after "
                        f"teardown: {names}"
                    )
        except RemoteSparkTransportError as exc:
            errors.append(str(exc))
        try:
            self._delete_metrics_configmap_if_present(handle)
        except RemoteSparkTransportError as exc:
            errors.append(str(exc))
        try:
            self._delete_metrics_access_if_present(handle)
        except RemoteSparkTransportError as exc:
            errors.append(str(exc))
        if errors:
            raise RemoteSparkTransportError("; ".join(errors))
        self._log_cache.pop(key, None)
        self._metrics_raw_cache.pop(key, None)
        self._cancelled.discard(key)


__all__ = [
    "COMPONENT_LABEL",
    "DEFAULT_CONTAINER_COMMAND",
    "DEFAULT_CONTAINER_NAME",
    "DEFAULT_SERVICE_ACCOUNT_NAME",
    "JOB_PATH_ANNOTATION",
    "KUBERNETES_PROVIDER_NAME",
    "MANAGED_ANNOTATION",
    "MANAGED_LABEL",
    "METRICS_CONFIGMAP_KEY",
    "METRICS_MOUNT_PATH",
    "NAME_LABEL",
    "PAYLOAD_HASH_ANNOTATION",
    "POD_JOB_LABEL",
    "RUN_ID_ANNOTATION",
    "SCRIPT_SHA_ANNOTATION",
    "KubectlResult",
    "KubectlTransport",
    "KubectlTransportError",
    "KubernetesSparkBackend",
    "KubernetesSparkPodConfig",
    "KubernetesVolumeMountConfig",
    "SubprocessKubectlTransport",
    "artifact_configmap_name",
    "artifact_role_name",
]
