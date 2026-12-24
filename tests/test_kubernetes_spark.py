from __future__ import annotations

import copy
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from src.adapters._shadow_models import ShadowContext
from src.adapters.kubernetes_spark import (
    JOB_UID_ANNOTATION,
    KUBERNETES_PROVIDER_NAME,
    MANAGED_ANNOTATION,
    METRICS_CONFIGMAP_KEY,
    PAYLOAD_HASH_ANNOTATION,
    POD_JOB_LABEL,
    SCRIPT_SHA_ANNOTATION,
    KubectlResult,
    KubectlTransportError,
    KubernetesSparkBackend,
    KubernetesSparkPodConfig,
    KubernetesVolumeMountConfig,
    SubprocessKubectlTransport,
    artifact_configmap_name,
    artifact_role_name,
)
from src.adapters.kubernetes_spark_runner import (
    KubernetesArtifactUploadError,
    build_metrics_configmap_body,
    run_kubernetes_spark_job,
    upload_metrics_artifact,
    validate_metrics_json_text,
    verify_job_script,
)
from src.adapters.remote_spark import (
    RemoteSparkArtifacts,
    RemoteSparkBackend,
    RemoteSparkJobHandle,
    RemoteSparkJobRequest,
    RemoteSparkJobState,
    RemoteSparkJobStatus,
    RemoteSparkShadowBackend,
    RemoteSparkTerminalResult,
    RemoteSparkTransportError,
)
from src.core.project import ResolvedProject

NAMESPACE = "spark-test"
IMAGE = "dataops-harness:0.3.3"


def _spec() -> KubernetesSparkPodConfig:
    return KubernetesSparkPodConfig(
        image=IMAGE,
        image_pull_policy="Never",
        service_account_name="dataops-harness-spark-runner",
        working_dir="/work/source",
        env={"SPARK_DRIVER_MEMORY": "512m"},
        volumes=(
            KubernetesVolumeMountConfig(
                name="source",
                mount_path="/work/source",
                config_map_name="spark-source",
                read_only=True,
            ),
            KubernetesVolumeMountConfig(
                name="output",
                mount_path="/work/output",
                empty_dir=True,
            ),
        ),
    )


def _request(
    run_id: str = "run-kubernetes-1",
    *,
    args: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    timeout_seconds: float = 20.0,
) -> RemoteSparkJobRequest:
    return RemoteSparkJobRequest(
        run_id=run_id,
        job_path="smoke.py",
        script_sha256="a" * 64,
        args=args
        if args is not None
        else ["--raw-dir", "/work/source", "--output-dir", "/work/output"],
        raw_dir="/work/source",
        silver_read_dir="/work/prod-silver",
        silver_output_dir="/work/output",
        timeout_seconds=timeout_seconds,
        metadata=metadata or {"scenario": "unit"},
    )


@dataclass
class FakeKubernetesApi:
    """In-memory Kubernetes API emulated behind the narrow kubectl argv surface."""

    namespace: str = NAMESPACE
    jobs: dict[str, dict[str, Any]] = field(default_factory=dict)
    pods: dict[str, dict[str, Any]] = field(default_factory=dict)
    configmaps: dict[str, dict[str, Any]] = field(default_factory=dict)
    roles: dict[str, dict[str, Any]] = field(default_factory=dict)
    rolebindings: dict[str, dict[str, Any]] = field(default_factory=dict)
    pod_logs: dict[str, str] = field(default_factory=dict)
    calls: list[list[str]] = field(default_factory=list)
    created_manifests: list[dict[str, Any]] = field(default_factory=list)
    created_jobs: int = 0
    auto_run_on_submit: bool = False
    auto_metrics_on_submit: dict[str, Any] | None = None
    delete_job_removes_pods: bool = True
    ignore_job_deletes: bool = False
    ignore_pod_deletes: bool = False
    ignore_configmap_deletes: bool = False
    hide_job_once: bool = False
    corrupt_job_json: bool = False
    fail_logs: bool = False
    next_get_error: str | None = None
    _uid_counter: int = 0

    def run(
        self,
        args: Sequence[str],
        *,
        input_text: str | None = None,
        timeout_seconds: float = 20.0,
    ) -> KubectlResult:
        del timeout_seconds
        argv = [str(item) for item in args]
        self.calls.append(argv)
        if argv[:1] != ["--namespace"] or len(argv) < 4:
            return KubectlResult(1, "", "all kubectl calls must include --namespace")
        if argv[1] != self.namespace:
            return KubectlResult(1, "", f"unexpected namespace {argv[1]!r}")
        rest = argv[2:]
        if rest[0] == "exec":
            raise AssertionError("pods/exec must not be used")
        if rest[0] == "create":
            return self._create(rest, input_text or "")
        if rest[0] == "patch":
            return self._patch(rest)
        if rest[0] == "get":
            return self._get(rest)
        if rest[0] == "delete":
            endpoint = rest[1].removeprefix("--raw=")
            resource, name = endpoint.rsplit("/", 2)[-2:]
            objects = {
                "jobs": self.jobs,
                "pods": self.pods,
                "configmaps": self.configmaps,
                "roles": self.roles,
                "rolebindings": self.rolebindings,
            }
            obj = objects[resource].get(name)
            if obj is None:
                return KubectlResult(1, "", "Error from server (NotFound)")
            options = json.loads(input_text or "")
            if options.get("preconditions") != {"uid": obj["metadata"]["uid"]}:
                return KubectlResult(1, "", "UID precondition failed")
            return self._delete(["delete", resource.removesuffix("s"), name])
        if rest[0] == "logs":
            return self._logs(rest)
        return KubectlResult(1, "", f"unsupported fake kubectl command: {argv}")

    def _patch(self, rest: list[str]) -> KubectlResult:
        if len(rest) < 3 or rest[1] != "job":
            return KubectlResult(1, "", f"unsupported fake patch target: {rest}")
        name = rest[2]
        job = self.jobs.get(name)
        if job is None:
            return KubectlResult(1, "", f'jobs.batch "{name}" not found')
        patch_type = self._flag_value(rest, "--type")
        if patch_type is None:
            for item in rest:
                if item.startswith("--type="):
                    patch_type = item.split("=", 1)[1]
                    break
        raw_patch = self._flag_value(rest, "-p")
        if patch_type != "json" or raw_patch is None:
            return KubectlResult(1, "", f"unsupported fake patch args: {rest}")
        ops = json.loads(raw_patch)
        for op in ops:
            if op["op"] == "test" and op["path"] == "/metadata/uid":
                if job["metadata"]["uid"] != op["value"]:
                    return KubectlResult(1, "", "Error from server (Invalid): test op failed")
            elif op["op"] == "replace" and op["path"] == "/spec/suspend":
                job.setdefault("spec", {})["suspend"] = op["value"]
            else:
                return KubectlResult(1, "", f"unsupported fake patch op: {op}")
        return KubectlResult(0, json.dumps(job), "")

    def _create(self, rest: list[str], input_text: str) -> KubectlResult:
        del rest
        manifest = json.loads(input_text)
        if manifest.get("kind") == "Job":
            metadata = manifest.setdefault("metadata", {})
            if metadata.setdefault("namespace", self.namespace) != self.namespace:
                return KubectlResult(1, "", "Job manifest namespace mismatch")
            name = str(metadata["name"])
            if name in self.jobs:
                return KubectlResult(
                    1,
                    "",
                    f'Error from server (AlreadyExists): jobs.batch "{name}" already exists',
                )
            self._uid_counter += 1
            metadata["uid"] = f"uid-{name}-{self._uid_counter}"
            manifest["status"] = {"active": 0}
            self.jobs[name] = copy.deepcopy(manifest)
            self.created_manifests.append(copy.deepcopy(manifest))
            self.created_jobs += 1
            self._create_pod_for_job(manifest)
            if self.auto_run_on_submit:
                self.make_running(name, logs="fake running spark log\n")
            if self.auto_metrics_on_submit is not None:
                annotations = metadata.get("annotations") or {}
                self.set_metrics(
                    name,
                    str(annotations.get(PAYLOAD_HASH_ANNOTATION, "")),
                    self.auto_metrics_on_submit,
                )
            return KubectlResult(0, json.dumps(self.jobs[name]), "")
        if manifest.get("kind") == "ConfigMap":
            metadata = manifest.setdefault("metadata", {})
            metadata["namespace"] = self.namespace
            name = str(metadata["name"])
            if name in self.configmaps:
                return KubectlResult(
                    1,
                    "",
                    f'Error from server (AlreadyExists): configmaps "{name}" already exists',
                )
            self._uid_counter += 1
            metadata["uid"] = f"uid-{name}-{self._uid_counter}"
            self.configmaps[name] = copy.deepcopy(manifest)
            return KubectlResult(0, json.dumps(self.configmaps[name]), "")
        if manifest.get("kind") in {"Role", "RoleBinding"}:
            metadata = manifest.setdefault("metadata", {})
            metadata["namespace"] = self.namespace
            name = str(metadata["name"])
            store = self.roles if manifest["kind"] == "Role" else self.rolebindings
            if name in store:
                return KubectlResult(
                    1,
                    "",
                    f'Error from server (AlreadyExists): {manifest["kind"].lower()} '
                    f'"{name}" already exists',
                )
            self._uid_counter += 1
            metadata["uid"] = f"uid-{name}-{self._uid_counter}"
            store[name] = copy.deepcopy(manifest)
            return KubectlResult(0, json.dumps(store[name]), "")
        return KubectlResult(1, "", f"unsupported fake Kubernetes kind {manifest.get('kind')!r}")

    def _create_pod_for_job(self, job: dict[str, Any]) -> None:
        name = str(job["metadata"]["name"])
        pod_name = f"{name}-pod"
        template = job["spec"]["template"]
        container = template["spec"]["containers"][0]
        self.pods[pod_name] = {
            "apiVersion": "v1",
            "kind": "Pod",
            "metadata": {
                "name": pod_name,
                "uid": f"uid-{pod_name}",
                "ownerReferences": [{"kind": "Job", "name": name, "uid": job["metadata"]["uid"]}],
                "namespace": self.namespace,
                "creationTimestamp": "2026-01-01T00:00:00Z",
                "labels": copy.deepcopy(template["metadata"]["labels"]),
            },
            "spec": {"containers": [{"name": container["name"]}]},
            "status": {
                "phase": "Pending",
                "containerStatuses": [
                    {
                        "name": container["name"],
                        "state": {"waiting": {"reason": "ContainerCreating"}},
                    }
                ],
            },
        }
        self.pod_logs.setdefault(pod_name, "")

    @staticmethod
    def _flag_value(rest: list[str], flag: str) -> str | None:
        if flag in rest:
            index = rest.index(flag)
            if index + 1 < len(rest):
                return rest[index + 1]
        return None

    @staticmethod
    def _positionals(rest: list[str]) -> list[str]:
        positionals: list[str] = []
        skip_next = False
        for item in rest:
            if skip_next:
                skip_next = False
                continue
            if item in {"-o", "-l"}:
                skip_next = True
                continue
            if item.startswith("-"):
                continue
            positionals.append(item)
        return positionals

    def _get(self, rest: list[str]) -> KubectlResult:
        if self.next_get_error is not None:
            error = self.next_get_error
            self.next_get_error = None
            return KubectlResult(1, "", error)
        ignore = "--ignore-not-found" in rest
        positionals = self._positionals(rest[1:])
        if not positionals:
            return KubectlResult(1, "", "missing resource for get")
        resource = positionals[0]
        if resource == "job":
            name = positionals[1]
            if self.hide_job_once:
                self.hide_job_once = False
                return KubectlResult(0, "", "")
            job = self.jobs.get(name)
            if job is None:
                if ignore:
                    return KubectlResult(0, "", "")
                return KubectlResult(1, "", f'jobs.batch "{name}" not found')
            if self.corrupt_job_json:
                return KubectlResult(0, "{not-json", "")
            return KubectlResult(0, json.dumps(job), "")
        if resource == "pods":
            selector = self._flag_value(rest, "-l") or ""
            items = []
            for pod in self.pods.values():
                labels = (pod.get("metadata") or {}).get("labels") or {}
                if selector:
                    key, _, expected = selector.partition("=")
                    if labels.get(key) != expected:
                        continue
                items.append(pod)
            return KubectlResult(
                0,
                json.dumps({"apiVersion": "v1", "kind": "List", "items": items}),
                "",
            )
        if resource == "configmap":
            name = positionals[1]
            configmap = self.configmaps.get(name)
            if configmap is None:
                if ignore:
                    return KubectlResult(0, "", "")
                return KubectlResult(1, "", f'configmaps "{name}" not found')
            return KubectlResult(0, json.dumps(configmap), "")
        if resource in {"role", "rolebinding"}:
            name = positionals[1]
            store = self.roles if resource == "role" else self.rolebindings
            item = store.get(name)
            if item is None:
                if ignore:
                    return KubectlResult(0, "", "")
                return KubectlResult(1, "", f'{resource}s "{name}" not found')
            return KubectlResult(0, json.dumps(item), "")
        return KubectlResult(1, "", f"unsupported get resource {resource!r}")

    def _delete(self, rest: list[str]) -> KubectlResult:
        ignore = "--ignore-not-found" in rest
        positionals = self._positionals(rest[1:])
        resource = positionals[0]
        names = positionals[1:]
        if resource == "job":
            for name in names:
                if name not in self.jobs:
                    if not ignore:
                        return KubectlResult(1, "", f'jobs.batch "{name}" not found')
                    continue
                if self.ignore_job_deletes:
                    continue
                job = self.jobs.pop(name)
                if self.delete_job_removes_pods:
                    job_uid = job["metadata"]["uid"]
                    for pod_name, pod in list(self.pods.items()):
                        owners = pod["metadata"].get("ownerReferences", [])
                        if any(owner.get("uid") == job_uid for owner in owners):
                            self.pods.pop(pod_name, None)
            return KubectlResult(0, "", "")
        if resource == "pod":
            for name in names:
                if name not in self.pods:
                    if not ignore:
                        return KubectlResult(1, "", f'pods "{name}" not found')
                    continue
                if not self.ignore_pod_deletes:
                    self.pods.pop(name, None)
            return KubectlResult(0, "", "")
        if resource == "configmap":
            for name in names:
                if name not in self.configmaps:
                    if not ignore:
                        return KubectlResult(1, "", f'configmaps "{name}" not found')
                    continue
                if not self.ignore_configmap_deletes:
                    self.configmaps.pop(name, None)
            return KubectlResult(0, "", "")
        if resource in {"role", "rolebinding"}:
            store = self.roles if resource == "role" else self.rolebindings
            for name in names:
                if name not in store:
                    if not ignore:
                        return KubectlResult(1, "", f'{resource}s "{name}" not found')
                    continue
                store.pop(name, None)
            return KubectlResult(0, "", "")
        return KubectlResult(1, "", f"unsupported delete resource {resource!r}")

    def _logs(self, rest: list[str]) -> KubectlResult:
        if self.fail_logs:
            return KubectlResult(1, "", "pod logs request failed")
        positionals = self._positionals(rest[1:])
        if not positionals:
            return KubectlResult(1, "", "missing pod name for logs")
        pod_name = positionals[0]
        if pod_name not in self.pods:
            return KubectlResult(1, "", f'pods "{pod_name}" not found')
        return KubectlResult(0, self.pod_logs.get(pod_name, ""), "")

    def make_running(self, job_name: str, *, logs: str = "") -> None:
        job = self.jobs[job_name]
        job["status"] = {
            "active": 1,
            "startTime": "2026-01-01T00:00:00Z",
            "conditions": [],
        }
        for pod_name, pod in self.pods.items():
            labels = (pod.get("metadata") or {}).get("labels") or {}
            if labels.get(POD_JOB_LABEL) != job_name:
                continue
            pod["status"]["phase"] = "Running"
            container_name = job["spec"]["template"]["spec"]["containers"][0]["name"]
            pod["status"]["containerStatuses"] = [
                {
                    "name": container_name,
                    "state": {"running": {"startedAt": "2026-01-01T00:00:00Z"}},
                }
            ]
            self.pod_logs[pod_name] = logs

    def complete_job(self, job_name: str) -> None:
        job = self.jobs[job_name]
        job["status"] = {
            "active": 0,
            "succeeded": 1,
            "startTime": "2026-01-01T00:00:00Z",
            "completionTime": "2026-01-01T00:00:05Z",
            "conditions": [
                {
                    "type": "Complete",
                    "status": "True",
                    "reason": "Completed",
                    "message": "Job completed",
                }
            ],
        }
        for pod in self.pods.values():
            labels = (pod.get("metadata") or {}).get("labels") or {}
            if labels.get(POD_JOB_LABEL) != job_name:
                continue
            pod["status"]["phase"] = "Succeeded"
            container_name = job["spec"]["template"]["spec"]["containers"][0]["name"]
            pod["status"]["containerStatuses"] = [
                {
                    "name": container_name,
                    "state": {"terminated": {"exitCode": 0, "reason": "Completed"}},
                }
            ]

    def fail_job(
        self,
        job_name: str,
        *,
        exit_code: int = 137,
        reason: str = "BackoffLimitExceeded",
        message: str = "Job has reached the specified backoff limit",
    ) -> None:
        job = self.jobs[job_name]
        job["status"] = {
            "active": 0,
            "failed": 1,
            "startTime": "2026-01-01T00:00:00Z",
            "conditions": [
                {
                    "type": "Failed",
                    "status": "True",
                    "reason": reason,
                    "message": message,
                }
            ],
        }
        for pod in self.pods.values():
            labels = (pod.get("metadata") or {}).get("labels") or {}
            if labels.get(POD_JOB_LABEL) != job_name:
                continue
            pod["status"]["phase"] = "Failed"
            container_name = job["spec"]["template"]["spec"]["containers"][0]["name"]
            pod["status"]["containerStatuses"] = [
                {
                    "name": container_name,
                    "state": {"terminated": {"exitCode": exit_code, "reason": reason}},
                }
            ]

    def set_metrics(
        self,
        job_name: str,
        payload_hash: str,
        metrics: dict[str, Any],
        *,
        raw: str | None = None,
    ) -> dict[str, Any]:
        body = build_metrics_configmap_body(
            raw if raw is not None else json.dumps(metrics, sort_keys=True),
            namespace=self.namespace,
            configmap_name=artifact_configmap_name(job_name),
            job_name=job_name,
            payload_hash=payload_hash,
            job_uid=self.jobs[job_name]["metadata"]["uid"],
        )
        body["metadata"]["resourceVersion"] = "1"
        body["metadata"]["uid"] = f"uid-{job_name}-metrics"
        self.configmaps[artifact_configmap_name(job_name)] = body
        return body

    def calls_since(self, start: int) -> list[list[str]]:
        return self.calls[start:]


def _backend(api: FakeKubernetesApi, **kwargs: Any) -> KubernetesSparkBackend:
    return KubernetesSparkBackend(
        namespace=NAMESPACE,
        spec=_spec(),
        kubectl=api,
        **kwargs,
    )


class _CreateResponseFailureApi(FakeKubernetesApi):
    """Apply the Job create, then fail the client response once."""

    def __init__(
        self,
        *,
        corrupt_response: bool = False,
        hide_recovery_lookup: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._corrupt_response = corrupt_response
        self._hide_recovery_lookup = hide_recovery_lookup
        self._fail_create_response = True

    def run(
        self,
        args: Sequence[str],
        *,
        input_text: str | None = None,
        timeout_seconds: float = 20.0,
    ) -> KubectlResult:
        result = super().run(
            args,
            input_text=input_text,
            timeout_seconds=timeout_seconds,
        )
        argv = [str(item) for item in args]
        if (
            self._fail_create_response
            and result.returncode == 0
            and argv[2:4] == ["create", "-f"]
        ):
            self._fail_create_response = False
            if self._hide_recovery_lookup:
                self.hide_job_once = True
            if self._corrupt_response:
                return KubectlResult(0, "{not-json", "")
            raise KubectlTransportError(
                "kubectl timed out after 20.0s for command: kubectl create -f -"
            )
        return result


class _RawMetricsApi(FakeKubernetesApi):
    """Attach raw metrics before completion so lifecycle bytes can be asserted."""

    def __init__(self, raw_metrics: str, *, complete: bool, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.raw_metrics = raw_metrics
        self.complete_on_submit = complete

    def _create(self, rest: list[str], input_text: str) -> KubectlResult:
        result = super()._create(rest, input_text)
        if result.returncode == 0:
            manifest = json.loads(input_text)
            if manifest.get("kind") == "Job":
                name = str(manifest["metadata"]["name"])
                annotations = manifest["metadata"].get("annotations") or {}
                payload_hash = str(annotations[PAYLOAD_HASH_ANNOTATION])
                self.make_running(name, logs="raw spark log\n")
                self.set_metrics(
                    name,
                    payload_hash,
                    json.loads(self.raw_metrics),
                    raw=self.raw_metrics,
                )
                if self.complete_on_submit:
                    self.complete_job(name)
        return result


class _FailSecondMetricsReadApi(FakeKubernetesApi):
    """Seed raw metrics on create, then fail the second pre-teardown ConfigMap GET."""

    def __init__(self, raw_metrics: str, *, complete: bool, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.raw_metrics = raw_metrics
        self.complete_on_submit = complete
        self.metrics_reads_before_teardown = 0
        self.fail_metrics_reads = False

    def arm_metrics_read_failure(self) -> None:
        self.metrics_reads_before_teardown = 0
        self.fail_metrics_reads = True

    def _create(self, rest: list[str], input_text: str) -> KubectlResult:
        result = super()._create(rest, input_text)
        if result.returncode == 0:
            manifest = json.loads(input_text)
            if manifest.get("kind") == "Job":
                name = str(manifest["metadata"]["name"])
                annotations = manifest["metadata"].get("annotations") or {}
                payload_hash = str(annotations[PAYLOAD_HASH_ANNOTATION])
                self.make_running(name, logs="raw spark log\n")
                self.set_metrics(
                    name,
                    payload_hash,
                    json.loads(self.raw_metrics),
                    raw=self.raw_metrics,
                )
                if self.complete_on_submit:
                    self.complete_job(name)
        return result

    def _get(self, rest: list[str]) -> KubectlResult:
        if self.fail_metrics_reads and rest[:2] == ["get", "configmap"]:
            self.metrics_reads_before_teardown += 1
            if self.metrics_reads_before_teardown == 2:
                return KubectlResult(1, "", "transient Forbidden on metrics fetch")
        return super()._get(rest)


class _FailSecondMetricsReadBackend(KubernetesSparkBackend):
    def __init__(self, api: _FailSecondMetricsReadApi) -> None:
        super().__init__(namespace=NAMESPACE, spec=_spec(), kubectl=api)
        self._api = api

    def submit(self, request: RemoteSparkJobRequest) -> RemoteSparkJobHandle:
        handle = super().submit(request)
        self._api.arm_metrics_read_failure()
        return handle

    def teardown(self, handle: RemoteSparkJobHandle) -> None:
        self._api.fail_metrics_reads = False
        super().teardown(handle)


class _EvidenceWriter(RemoteSparkShadowBackend):
    def __init__(self, evidence_dir: Path) -> None:
        self.evidence_dir = evidence_dir

    def _evidence_dir(self, ctx: ShadowContext) -> Path:
        del ctx
        return self.evidence_dir


def test_kubernetes_backend_conforms_to_remote_spark_protocol() -> None:
    assert isinstance(_backend(FakeKubernetesApi()), RemoteSparkBackend)


def test_submit_is_idempotent_uses_trusted_spec_and_never_overrides_from_metadata() -> None:
    api = FakeKubernetesApi()
    backend = _backend(api)
    request = _request(
        metadata={
            "image": "evil.example/spark:latest",
            "namespace": "evil-namespace",
            "serviceAccountName": "evil-sa",
            "command": ["sh", "-c", "curl evil"],
            "volumes": [{"name": "evil", "hostPath": {"path": "/"}}],
        }
    )

    first = backend.submit(request)
    second = backend.submit(request)

    assert first == second
    assert first.provider == KUBERNETES_PROVIDER_NAME
    assert first.job_name == request.job_name
    assert first.payload_hash == request.payload_hash
    assert api.created_jobs == 1
    assert len(api.created_manifests) == 1
    manifest = api.created_manifests[0]
    serialized = json.dumps(manifest)
    assert "evil" not in serialized
    assert manifest["metadata"]["namespace"] == NAMESPACE
    assert manifest["metadata"]["name"] == request.job_name
    annotations = manifest["metadata"]["annotations"]
    assert annotations[PAYLOAD_HASH_ANNOTATION] == request.payload_hash
    assert annotations[SCRIPT_SHA_ANNOTATION] == request.script_sha256
    assert annotations[MANAGED_ANNOTATION] == "true"
    assert manifest["spec"]["backoffLimit"] == 0
    pod = manifest["spec"]["template"]["spec"]
    assert pod["serviceAccountName"] == "dataops-harness-spark-runner"
    assert pod["automountServiceAccountToken"] is True
    assert pod["restartPolicy"] == "Never"
    assert pod["securityContext"]["runAsNonRoot"] is True
    container = pod["containers"][0]
    assert container["image"] == IMAGE
    assert container["imagePullPolicy"] == "Never"
    assert container["command"] == ["python", "-m", "src.adapters.kubernetes_spark_runner"]
    assert container["args"] == request.args
    assert container["workingDir"] == "/work/source"
    assert container["securityContext"]["allowPrivilegeEscalation"] is False
    assert container["securityContext"]["readOnlyRootFilesystem"] is True
    env = {item["name"]: item["value"] for item in container["env"] if "value" in item}
    uid_env = next(item for item in container["env"] if item["name"] == "REMOTE_SPARK_JOB_UID")
    assert uid_env["valueFrom"]["fieldRef"]["fieldPath"] == (
        "metadata.labels['batch.kubernetes.io/controller-uid']"
    )
    assert env["REMOTE_SPARK_JOB_NAME"] == request.job_name
    assert env["REMOTE_SPARK_PAYLOAD_HASH"] == request.payload_hash
    assert env["REMOTE_SPARK_NAMESPACE"] == NAMESPACE
    assert env["REMOTE_SPARK_ARTIFACT_CONFIGMAP"] == artifact_configmap_name(request.job_name)
    assert env["SPARK_DRIVER_MEMORY"] == "512m"
    volume_types = {name for volume in pod["volumes"] for name in volume}
    assert "hostPath" not in volume_types
    assert "configMap" in volume_types and "emptyDir" in volume_types
    assert all(call[0:2] == ["--namespace", NAMESPACE] for call in api.calls)
    assert all("exec" not in call for call in api.calls)


def test_submit_detects_existing_job_collision_without_overwriting() -> None:
    api = FakeKubernetesApi()
    backend = _backend(api)
    request = _request()
    api.jobs[request.job_name] = {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": request.job_name,
            "namespace": NAMESPACE,
            "uid": "existing-uid",
            "labels": {},
            "annotations": {
                MANAGED_ANNOTATION: "true",
                PAYLOAD_HASH_ANNOTATION: "f" * 64,
                "dataops-harness/remote-spark-run-id": request.run_id,
                SCRIPT_SHA_ANNOTATION: request.script_sha256,
            },
        },
        "spec": {},
        "status": {},
    }

    with pytest.raises(RemoteSparkTransportError, match="collision"):
        backend.submit(request)

    assert api.created_jobs == 0
    assert request.job_name in api.jobs
    assert (
        api.jobs[request.job_name]["metadata"]["annotations"][PAYLOAD_HASH_ANNOTATION] == "f" * 64
    )


def test_submit_handles_create_race_idempotently_for_same_payload() -> None:
    api = FakeKubernetesApi()
    backend = _backend(api)
    request = _request()
    existing = backend.submit(request)
    api.hide_job_once = True

    raced = backend.submit(request)

    assert raced.job_name == existing.job_name
    assert raced.job_id == existing.job_id
    assert api.created_jobs == 1


def test_submit_recovers_job_after_create_transport_timeout() -> None:
    api = _CreateResponseFailureApi()
    backend = _backend(api)
    request = _request("run-submit-timeout")

    handle = backend.submit(request)

    assert api.created_jobs == 1
    assert handle.job_name == request.job_name
    assert handle.job_id == api.jobs[request.job_name]["metadata"]["uid"]


def test_submit_recovers_job_after_corrupt_create_response() -> None:
    api = _CreateResponseFailureApi(corrupt_response=True)
    backend = _backend(api)
    request = _request("run-submit-corrupt-response")

    handle = backend.submit(request)

    assert api.created_jobs == 1
    assert handle.job_name == request.job_name
    assert handle.job_id == api.jobs[request.job_name]["metadata"]["uid"]


def test_submit_recovers_job_after_transient_recovery_lookup_miss() -> None:
    api = _CreateResponseFailureApi(hide_recovery_lookup=True)
    clock = _FakeClock()
    backend = _backend(
        api,
        clock=clock,
        sleep=clock.sleep,
        poll_interval_seconds=0.1,
    )
    request = _request("run-submit-recovery-lag")

    handle = backend.submit(request)

    assert api.created_jobs == 1
    assert handle.job_name == request.job_name
    assert handle.job_id == api.jobs[request.job_name]["metadata"]["uid"]
    assert clock.now > 0.0


def test_poll_maps_pending_running_success_failure_and_missing_job() -> None:
    api = FakeKubernetesApi()
    backend = _backend(api)
    request = _request()
    handle = backend.submit(request)

    assert backend.poll(handle).state is RemoteSparkJobState.PENDING
    api.make_running(request.job_name)
    running = backend.poll(handle)
    assert running.state is RemoteSparkJobState.RUNNING
    api.complete_job(request.job_name)
    succeeded = backend.poll(handle)
    assert succeeded.state is RemoteSparkJobState.SUCCEEDED
    assert succeeded.exit_code == 0
    assert succeeded.duration_ms == 5000.0

    failed_request = _request("run-kubernetes-failure")
    failed_handle = backend.submit(failed_request)
    api.fail_job(failed_request.job_name, exit_code=137)
    failed = backend.poll(failed_handle)
    assert failed.state is RemoteSparkJobState.FAILED
    assert failed.exit_code == 137
    assert failed.error == "Job has reached the specified backoff limit"

    missing_request = _request("run-kubernetes-missing")
    missing_handle = backend.submit(missing_request)
    api.jobs.pop(missing_request.job_name)
    api.pods.clear()
    with pytest.raises(RemoteSparkTransportError, match="not found"):
        backend.poll(missing_handle)
    cancelled = backend.cancel(missing_handle, reason="operator")
    assert cancelled.state is RemoteSparkJobState.CANCELLED
    assert backend.poll(missing_handle).state is RemoteSparkJobState.CANCELLED


def test_fetch_logs_and_metrics_before_teardown() -> None:
    api = FakeKubernetesApi()
    backend = _backend(api)
    request = _request()
    handle = backend.submit(request)
    api.make_running(request.job_name, logs="raw spark output\nline 2\n")

    assert backend.fetch_logs(handle) == "raw spark output\nline 2\n"
    with pytest.raises(RemoteSparkTransportError, match="was not produced"):
        backend.fetch_metrics(handle)

    metrics = {"scenario": "unit", "rows_written": 3, "nested": {"a": 1}}
    metrics_raw = '{ "scenario" : "unit", "rows_written": 3, "nested": {"a": 1} }'
    api.set_metrics(request.job_name, request.payload_hash, metrics, raw=metrics_raw)
    assert backend.fetch_metrics(handle) == metrics
    assert backend.fetch_metrics_raw(handle) == metrics_raw

    configmap = api.configmaps[artifact_configmap_name(request.job_name)]
    configmap["data"][METRICS_CONFIGMAP_KEY] = "{bad json"
    with pytest.raises(RemoteSparkTransportError, match="invalid JSON"):
        backend.fetch_metrics(handle)
    configmap["data"][METRICS_CONFIGMAP_KEY] = "[1, 2]"
    with pytest.raises(RemoteSparkTransportError, match="JSON object"):
        backend.fetch_metrics(handle)
    configmap["metadata"]["annotations"][PAYLOAD_HASH_ANNOTATION] = "other"
    configmap["data"][METRICS_CONFIGMAP_KEY] = json.dumps(metrics)
    with pytest.raises(RemoteSparkTransportError, match="different Job payload"):
        backend.fetch_metrics(handle)
    with pytest.raises(RemoteSparkTransportError, match="different Job payload"):
        backend.fetch_metrics_raw(handle)


def test_fetch_metrics_cache_survives_transient_lookup_error() -> None:
    api = FakeKubernetesApi()
    backend = _backend(api)
    request = _request("run-cache-transient")
    handle = backend.submit(request)
    metrics = {"rows_written": 3}
    raw_metrics = '{ "rows_written" : 3 }'
    api.set_metrics(request.job_name, request.payload_hash, metrics, raw=raw_metrics)
    assert backend.fetch_metrics(handle) == metrics

    api.next_get_error = "temporary apiserver timeout"
    with pytest.raises(RemoteSparkTransportError, match="temporary apiserver timeout"):
        backend.fetch_metrics(handle)

    api.configmaps.clear()
    assert backend.fetch_metrics(handle) == metrics
    assert backend.fetch_metrics_raw(handle) == raw_metrics


def test_fetch_metrics_cache_survives_foreign_configmap_but_stays_fail_closed() -> None:
    api = FakeKubernetesApi()
    backend = _backend(api)
    request = _request("run-cache-foreign")
    handle = backend.submit(request)
    metrics = {"rows_written": 4}
    raw_metrics = '{"rows_written": 4}'
    api.set_metrics(request.job_name, request.payload_hash, metrics, raw=raw_metrics)
    assert backend.fetch_metrics(handle) == metrics

    artifact_name = artifact_configmap_name(request.job_name)
    foreign = copy.deepcopy(api.configmaps[artifact_name])
    foreign["metadata"]["annotations"][JOB_UID_ANNOTATION] = "uid-foreign-job"
    api.configmaps[artifact_name] = foreign

    with pytest.raises(RemoteSparkTransportError, match="different Job payload"):
        backend.fetch_metrics(handle)
    with pytest.raises(RemoteSparkTransportError, match="different Job payload"):
        backend.fetch_metrics_raw(handle)

    api.configmaps.clear()
    assert backend.fetch_metrics(handle) == metrics
    assert backend.fetch_metrics_raw(handle) == raw_metrics


def test_cancel_captures_logs_before_deleting_and_preserves_metrics_until_teardown() -> None:
    api = FakeKubernetesApi(delete_job_removes_pods=True)
    backend = _backend(api)
    request = _request()
    handle = backend.submit(request)
    api.make_running(request.job_name, logs="partial timeout log\n")
    metrics = {"rows_written": 1}
    api.set_metrics(request.job_name, request.payload_hash, metrics)
    calls_before_cancel = len(api.calls)

    status = backend.cancel(handle, reason="timeout")

    assert status.state is RemoteSparkJobState.CANCELLED
    assert status.error == "timeout"
    assert status.exit_code == 143
    assert request.job_name not in api.jobs
    assert api.pods == {}
    cancel_calls = api.calls[calls_before_cancel:]
    logs_index = next(i for i, call in enumerate(cancel_calls) if call[2] == "logs")
    delete_index = next(i for i, call in enumerate(cancel_calls) if call[2] == "delete")
    assert logs_index < delete_index
    assert backend.fetch_logs(handle) == "partial timeout log\n"
    assert backend.fetch_metrics(handle) == metrics
    backend.teardown(handle)
    assert api.configmaps == {}


def test_teardown_deletes_job_leftover_pods_and_artifact_configmap_idempotently() -> None:
    api = FakeKubernetesApi(delete_job_removes_pods=False)
    backend = _backend(api)
    request = _request()
    handle = backend.submit(request)
    api.make_running(request.job_name, logs="logs\n")
    api.set_metrics(request.job_name, request.payload_hash, {"ok": True})

    backend.teardown(handle)
    backend.teardown(handle)

    assert api.jobs == {}
    assert api.pods == {}
    assert api.configmaps == {}
    assert all(call[0:2] == ["--namespace", NAMESPACE] for call in api.calls)
    assert all("exec" not in call for call in api.calls)
    assert len(api.calls) <= 30


def test_teardown_leaves_pods_with_a_different_owner_uid() -> None:
    api = FakeKubernetesApi(delete_job_removes_pods=False)
    backend = _backend(api)
    handle = backend.submit(_request())
    foreign_pod = copy.deepcopy(api.pods[f"{handle.job_name}-pod"])
    foreign_pod["metadata"]["name"] = "other-pod"
    foreign_pod["metadata"]["uid"] = "other-pod-uid"
    foreign_pod["metadata"]["ownerReferences"][0]["uid"] = "other-job-uid"
    api.pods["other-pod"] = foreign_pod

    backend.teardown(handle)

    assert api.jobs == {}
    assert api.pods == {"other-pod": foreign_pod}


def test_stale_handle_cannot_cancel_or_delete_same_name_replacement() -> None:
    api = FakeKubernetesApi()
    backend = _backend(api)
    request = _request()
    stale = backend.submit(request)
    backend.teardown(stale)
    replacement = backend.submit(request)
    assert replacement.job_name == stale.job_name
    assert replacement.job_id != stale.job_id

    begin = len(api.calls)
    with pytest.raises(RemoteSparkTransportError, match="no longer matches handle UID"):
        backend.cancel(stale)
    backend.teardown(stale)

    assert not any(call[2] == "delete" for call in api.calls[begin:])
    assert backend.poll(replacement).state is RemoteSparkJobState.PENDING


def test_teardown_cleans_stale_owned_resources_when_same_name_job_was_replaced() -> None:
    api = FakeKubernetesApi(delete_job_removes_pods=False)
    backend = _backend(api)
    request = _request("run-stale-replacement")
    stale = backend.submit(request)
    api.set_metrics(request.job_name, request.payload_hash, {"rows_written": 1})
    artifact_name = artifact_configmap_name(request.job_name)
    stale_pod_name = f"{request.job_name}-pod"
    assert stale_pod_name in api.pods

    replacement = copy.deepcopy(api.jobs.pop(request.job_name))
    replacement["metadata"]["uid"] = "uid-replacement-job"
    api.jobs[request.job_name] = replacement
    replacement_pod = copy.deepcopy(api.pods[stale_pod_name])
    replacement_pod_name = f"{request.job_name}-replacement-pod"
    replacement_pod["metadata"]["name"] = replacement_pod_name
    replacement_pod["metadata"]["uid"] = "uid-replacement-pod"
    replacement_pod["metadata"]["ownerReferences"][0]["uid"] = "uid-replacement-job"
    api.pods[replacement_pod_name] = replacement_pod
    begin = len(api.calls)

    backend.teardown(stale)

    delete_calls = [call for call in api.calls[begin:] if call[2] == "delete"]
    assert api.jobs[request.job_name]["metadata"]["uid"] == "uid-replacement-job"
    assert stale_pod_name not in api.pods
    assert replacement_pod_name in api.pods
    assert artifact_name not in api.configmaps
    assert not any("/jobs/" in call[3] for call in delete_calls)


def test_teardown_preserves_metrics_configmap_owned_by_replacement_job() -> None:
    api = FakeKubernetesApi()
    backend = _backend(api)
    request = _request("run-replacement-configmap")
    stale = backend.submit(request)
    artifact_name = artifact_configmap_name(request.job_name)
    api.set_metrics(request.job_name, request.payload_hash, {"rows": 1})
    replacement_configmap = copy.deepcopy(api.configmaps[artifact_name])
    replacement_configmap["metadata"]["annotations"][JOB_UID_ANNOTATION] = "uid-replacement-job"
    api.configmaps[artifact_name] = replacement_configmap

    backend.teardown(stale)

    assert request.job_name not in api.jobs
    assert api.pods == {}
    assert api.configmaps == {artifact_name: replacement_configmap}


def test_teardown_uses_bounded_polling_instead_of_blocking_delete_watches() -> None:
    api = FakeKubernetesApi(delete_job_removes_pods=False)
    backend = _backend(api)
    request = _request()
    handle = backend.submit(request)
    api.make_running(request.job_name)

    backend.teardown(handle)

    delete_calls = [call[2:] for call in api.calls if call[2] == "delete"]
    assert delete_calls
    for call in delete_calls:
        assert call[1].startswith("--raw=")
        assert call[2:] == ["-f", "-"]
    assert any(call[2:4] == ["get", "job"] for call in api.calls)
    assert any(call[2:5] == ["get", "pods", "-l"] for call in api.calls)
    assert not any(call[2] == "list" for call in api.calls)
    assert not any(call[2] == "watch" for call in api.calls)
    assert not any(arg == "--wait=true" for call in api.calls for arg in call)


def test_teardown_fails_when_job_pods_or_configmap_remain() -> None:
    api = FakeKubernetesApi(delete_job_removes_pods=False, ignore_pod_deletes=True)
    clock = _FakeClock()
    backend = _backend(
        api,
        clock=clock,
        sleep=clock.sleep,
        delete_timeout_seconds=0.5,
        poll_interval_seconds=0.1,
    )
    request = _request()
    handle = backend.submit(request)
    api.make_running(request.job_name)
    with pytest.raises(RemoteSparkTransportError, match="Pods.*remain|remain.*Pod"):
        backend.teardown(handle)

    api = FakeKubernetesApi(ignore_job_deletes=True)
    clock = _FakeClock()
    backend = _backend(
        api,
        clock=clock,
        sleep=clock.sleep,
        delete_timeout_seconds=0.5,
        poll_interval_seconds=0.1,
    )
    request = _request("run-stuck-job")
    handle = backend.submit(request)
    with pytest.raises(RemoteSparkTransportError, match="still present"):
        backend.teardown(handle)

    api = FakeKubernetesApi(ignore_configmap_deletes=True)
    clock = _FakeClock()
    backend = _backend(
        api,
        clock=clock,
        sleep=clock.sleep,
        delete_timeout_seconds=0.5,
        poll_interval_seconds=0.1,
    )
    request = _request("run-stuck-configmap")
    handle = backend.submit(request)
    api.set_metrics(request.job_name, request.payload_hash, {"ok": True})
    with pytest.raises(RemoteSparkTransportError, match="ConfigMap.*still present"):
        backend.teardown(handle)


def test_failed_teardown_preserves_cancel_log_cache_and_cancelled_state() -> None:
    api = FakeKubernetesApi(ignore_configmap_deletes=True)
    clock = _FakeClock()
    backend = _backend(
        api,
        clock=clock,
        sleep=clock.sleep,
        delete_timeout_seconds=0.5,
        poll_interval_seconds=0.1,
    )
    request = _request("run-cancel-log-cache")
    handle = backend.submit(request)
    api.make_running(request.job_name, logs="precious cancel logs\n")
    api.set_metrics(request.job_name, request.payload_hash, {"ok": True})
    backend.cancel(handle, reason="timeout")
    assert backend.fetch_logs(handle) == "precious cancel logs\n"

    with pytest.raises(RemoteSparkTransportError, match="ConfigMap.*still present"):
        backend.teardown(handle)

    assert backend.fetch_logs(handle) == "precious cancel logs\n"
    assert backend.poll(handle).state is RemoteSparkJobState.CANCELLED

    api.ignore_configmap_deletes = False
    backend.teardown(handle)

    with pytest.raises(RemoteSparkTransportError, match="No Kubernetes Pod found"):
        backend.fetch_logs(handle)
    with pytest.raises(RemoteSparkTransportError, match="was not found"):
        backend.poll(handle)


def test_transport_and_api_errors_map_to_remote_spark_transport_error() -> None:
    api = FakeKubernetesApi()
    api.next_get_error = "Forbidden: jobs.batch is forbidden"
    backend = _backend(api)
    with pytest.raises(RemoteSparkTransportError, match="Forbidden"):
        backend.submit(_request())

    api = FakeKubernetesApi()
    backend = _backend(api)
    request = _request()
    backend.submit(request)
    api.corrupt_job_json = True
    with pytest.raises(RemoteSparkTransportError, match="invalid JSON"):
        backend.submit(request)


def test_subprocess_kubectl_transport_maps_missing_binary_and_timeout(tmp_path: Path) -> None:
    missing = SubprocessKubectlTransport(executable=str(tmp_path / "missing-kubectl"))
    with pytest.raises(KubectlTransportError, match="Unable to execute kubectl"):
        missing.run(["--namespace", NAMESPACE, "get", "jobs"])

    sleeper = SubprocessKubectlTransport(executable=sys.executable)
    with pytest.raises(KubectlTransportError, match="timed out"):
        sleeper.run(["-c", "import time; time.sleep(2)"], timeout_seconds=0.05)


def test_subprocess_kubectl_transport_preserves_crlf_output() -> None:
    transport = SubprocessKubectlTransport(executable=sys.executable)
    result = transport.run(
        [
            "-c",
            (
                "import sys; sys.stdout.buffer.write(b'line1\\r\\nline2\\r\\n'); "
                "sys.stderr.buffer.write(b'warn\\r\\n')"
            ),
        ]
    )

    assert result.returncode == 0
    assert result.stdout == "line1\r\nline2\r\n"
    assert result.stderr == "warn\r\n"


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += max(seconds, 0.001)


@pytest.mark.skipif(sys.platform == "win32", reason="RemoteSparkShadowBackend requires fcntl")
def test_kubernetes_transport_works_with_remote_spark_lifecycle_timeout(tmp_path: Path) -> None:
    api = FakeKubernetesApi(
        auto_run_on_submit=True,
        auto_metrics_on_submit={"scenario": "timeout", "rows_written": 3},
        delete_job_removes_pods=True,
    )

    class RecordingBackend(KubernetesSparkBackend):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.events: list[str] = []

        def submit(self, request: RemoteSparkJobRequest):  # type: ignore[no-untyped-def]
            self.events.append("submit")
            return super().submit(request)

        def poll(self, handle):  # type: ignore[no-untyped-def]
            self.events.append("poll")
            return super().poll(handle)

        def cancel(self, handle, *, reason: str = ""):  # type: ignore[no-untyped-def]
            self.events.append("cancel")
            return super().cancel(handle, reason=reason)

        def fetch_logs(self, handle):  # type: ignore[no-untyped-def]
            self.events.append("fetch_logs")
            return super().fetch_logs(handle)

        def fetch_metrics(self, handle):  # type: ignore[no-untyped-def]
            self.events.append("fetch_metrics")
            return super().fetch_metrics(handle)

        def teardown(self, handle) -> None:  # type: ignore[no-untyped-def]
            self.events.append("teardown")
            super().teardown(handle)

    recording = RecordingBackend(
        namespace=NAMESPACE,
        spec=_spec(),
        kubectl=api,
    )
    clock = _FakeClock()
    project = ResolvedProject(repo_root=tmp_path)
    lifecycle = RemoteSparkShadowBackend(
        project,
        transport=recording,
        poll_interval_seconds=0.01,
        job_timeout_seconds=0.03,
        max_polls=100,
        clock=clock,
        sleep=clock.sleep,
    )
    evidence_dir = tmp_path / "evidence"
    ctx = ShadowContext(
        run_id="run-kubernetes-timeout",
        backend_name="remote_spark",
        worktree_dir=tmp_path,
        shadow_root=tmp_path / "shadow",
        metadata={"remote_spark_evidence_dir": str(evidence_dir)},
    )
    request = _request(run_id="run-kubernetes-timeout", timeout_seconds=0.03)

    result = lifecycle._run_remote_job(ctx, request)

    assert result.timed_out is True
    assert result.cancelled is True
    assert result.status.state is RemoteSparkJobState.TIMED_OUT
    assert result.artifacts.logs == "fake running spark log\n"
    assert result.artifacts.metrics == {"scenario": "timeout", "rows_written": 3}
    lifecycle_events = [event for event in recording.events if event != "poll"]
    assert lifecycle_events == [
        "submit",
        "cancel",
        "fetch_logs",
        "fetch_metrics",
        "teardown",
    ]
    assert api.jobs == {}
    assert api.pods == {}
    assert api.configmaps == {}
    evidence = json.loads(Path(result.artifacts.files["evidence"]).read_text(encoding="utf-8"))
    assert evidence["timed_out"] is True
    assert evidence["artifacts"]["logs"] == "fake running spark log\n"
    assert evidence["artifacts"]["metrics"]["rows_written"] == 3
    assert Path(result.artifacts.files["metrics"]).is_file()


@pytest.mark.skipif(sys.platform == "win32", reason="RemoteSparkShadowBackend requires fcntl")
def test_submit_timeout_recovery_allows_lifecycle_cleanup(tmp_path: Path) -> None:
    api = _CreateResponseFailureApi()
    backend = _backend(api)
    lifecycle = RemoteSparkShadowBackend(
        ResolvedProject(repo_root=tmp_path),
        transport=backend,
        poll_interval_seconds=0.0,
        max_polls=1,
    )
    ctx = ShadowContext(
        run_id="run-submit-timeout-cleanup",
        backend_name="remote_spark",
        worktree_dir=tmp_path,
        shadow_root=tmp_path / "shadow",
        metadata={"remote_spark_evidence_dir": str(tmp_path / "evidence")},
    )
    request = _request(run_id="run-submit-timeout-cleanup")

    result = lifecycle._run_remote_job(ctx, request)

    assert api.created_jobs == 1
    assert result.handle.job_id
    assert api.jobs == {}
    assert api.pods == {}


@pytest.mark.skipif(sys.platform == "win32", reason="RemoteSparkShadowBackend requires fcntl")
def test_lifecycle_success_preserves_exact_raw_metrics_bytes(tmp_path: Path) -> None:
    raw_metrics = (
        '{\r\n  "z_total": 1.0,   "a_name": "caf\u00e9",'
        ' "big": 9007199254740993\r\n}\r\n'
    )
    api = _RawMetricsApi(raw_metrics, complete=True)
    backend = _backend(api)
    lifecycle = RemoteSparkShadowBackend(
        ResolvedProject(repo_root=tmp_path),
        transport=backend,
        poll_interval_seconds=0.0,
    )
    ctx = ShadowContext(
        run_id="run-raw-metrics-success",
        backend_name="remote_spark",
        worktree_dir=tmp_path,
        shadow_root=tmp_path / "shadow",
        metadata={"remote_spark_evidence_dir": str(tmp_path / "evidence")},
    )
    request = _request(run_id="run-raw-metrics-success", timeout_seconds=5.0)

    result = lifecycle._run_remote_job(ctx, request)

    assert result.succeeded is True
    assert result.artifacts.metrics == json.loads(raw_metrics)
    assert Path(result.artifacts.files["metrics"]).read_bytes() == raw_metrics.encode("utf-8")


@pytest.mark.skipif(sys.platform == "win32", reason="RemoteSparkShadowBackend requires fcntl")
def test_lifecycle_timeout_preserves_exact_raw_metrics_bytes(tmp_path: Path) -> None:
    raw_metrics = '{"rows_written":1,  "regions":["DE","US"]}'
    api = _RawMetricsApi(raw_metrics, complete=False)
    backend = _backend(api)
    clock = _FakeClock()
    lifecycle = RemoteSparkShadowBackend(
        ResolvedProject(repo_root=tmp_path),
        transport=backend,
        poll_interval_seconds=0.01,
        job_timeout_seconds=0.03,
        max_polls=100,
        clock=clock,
        sleep=clock.sleep,
    )
    ctx = ShadowContext(
        run_id="run-raw-metrics-timeout",
        backend_name="remote_spark",
        worktree_dir=tmp_path,
        shadow_root=tmp_path / "shadow",
        metadata={"remote_spark_evidence_dir": str(tmp_path / "evidence")},
    )
    request = _request(run_id="run-raw-metrics-timeout", timeout_seconds=0.03)

    result = lifecycle._run_remote_job(ctx, request)

    assert result.timed_out is True
    assert result.cancelled is True
    assert Path(result.artifacts.files["metrics"]).read_bytes() == raw_metrics.encode("utf-8")


@pytest.mark.skipif(sys.platform == "win32", reason="RemoteSparkShadowBackend requires fcntl")
def test_lifecycle_timeout_uses_single_metrics_read_and_preserves_raw_evidence(
    tmp_path: Path,
) -> None:
    raw_metrics = '{\r\n  "rows_written": 3,\r\n  "z": 1\r\n}\r\n'
    api = _FailSecondMetricsReadApi(
        raw_metrics,
        complete=False,
        delete_job_removes_pods=True,
    )
    backend = _FailSecondMetricsReadBackend(api)
    clock = _FakeClock()
    lifecycle = RemoteSparkShadowBackend(
        ResolvedProject(repo_root=tmp_path),
        transport=backend,
        poll_interval_seconds=0.01,
        job_timeout_seconds=0.03,
        max_polls=100,
        clock=clock,
        sleep=clock.sleep,
    )
    ctx = ShadowContext(
        run_id="run-single-metrics-read-timeout",
        backend_name="remote_spark",
        worktree_dir=tmp_path,
        shadow_root=tmp_path / "shadow",
        metadata={"remote_spark_evidence_dir": str(tmp_path / "evidence")},
    )
    request = _request(run_id="run-single-metrics-read-timeout", timeout_seconds=0.03)

    result = lifecycle._run_remote_job(ctx, request)

    assert result.timed_out is True
    assert result.artifacts.metrics == json.loads(raw_metrics)
    assert result.artifacts.metrics_raw == raw_metrics
    assert Path(result.artifacts.files["metrics"]).read_bytes() == raw_metrics.encode("utf-8")
    assert api.metrics_reads_before_teardown == 1
    assert not any("metrics fetch failed" in reason for reason in result.failure_reasons)


@pytest.mark.skipif(sys.platform == "win32", reason="RemoteSparkShadowBackend requires fcntl")
def test_cancel_run_uses_single_metrics_read_and_preserves_raw_evidence(tmp_path: Path) -> None:
    raw_metrics = '{\r\n  "rows_written": 3,\r\n  "z": 1\r\n}\r\n'
    api = _FailSecondMetricsReadApi(raw_metrics, complete=False)
    backend = _FailSecondMetricsReadBackend(api)
    lifecycle = RemoteSparkShadowBackend(
        ResolvedProject(repo_root=tmp_path),
        transport=backend,
        poll_interval_seconds=0.0,
    )
    evidence_dir = tmp_path / "evidence"
    ctx = ShadowContext(
        run_id="run-single-metrics-read-cancel",
        backend_name="remote_spark",
        worktree_dir=tmp_path,
        shadow_root=tmp_path / "shadow",
        metadata={"remote_spark_evidence_dir": str(evidence_dir)},
    )
    request = _request(run_id="run-single-metrics-read-cancel")
    lifecycle.submit_job(ctx, request)

    statuses = lifecycle.cancel_run(ctx, reason="operator_cancel")

    assert len(statuses) == 1
    assert statuses[0].state is RemoteSparkJobState.CANCELLED
    records = json.loads((evidence_dir / "cancellations.json").read_text(encoding="utf-8"))
    assert len(records) == 1
    assert records[0]["metrics_error"] is None
    assert records[0]["teardown_error"] is None
    assert Path(records[0]["metrics_path"]).read_bytes() == raw_metrics.encode("utf-8")
    assert api.metrics_reads_before_teardown == 1


def test_result_evidence_preserves_log_bytes_without_newline_translation(tmp_path: Path) -> None:
    logs = "first line\r\nsecond line\nthird line\r\n"
    writer = _EvidenceWriter(tmp_path / "evidence")
    request = _request("run-log-bytes")
    handle = RemoteSparkJobHandle(
        job_name=request.job_name,
        job_id="uid-log-bytes",
        run_id=request.run_id,
        payload_hash=request.payload_hash,
    )
    result = RemoteSparkTerminalResult(
        request=request,
        handle=handle,
        status=RemoteSparkJobStatus(state=RemoteSparkJobState.SUCCEEDED),
        artifacts=RemoteSparkArtifacts(logs=logs, metrics={"rows_written": 1}),
    )
    ctx = ShadowContext(
        run_id=request.run_id,
        backend_name="remote_spark",
        worktree_dir=tmp_path,
        shadow_root=tmp_path / "shadow",
    )

    written = writer._write_result_evidence(ctx, result)

    assert Path(written.artifacts.files["logs"]).read_bytes() == logs.encode("utf-8")


def test_cancel_artifacts_preserve_log_bytes_without_newline_translation(tmp_path: Path) -> None:
    logs = "cancel line one\r\ncancel line two\n"
    writer = _EvidenceWriter(tmp_path / "evidence")
    request = _request("run-cancel-log-bytes")
    handle = RemoteSparkJobHandle(
        job_name=request.job_name,
        job_id="uid-cancel-log-bytes",
        run_id=request.run_id,
        payload_hash=request.payload_hash,
    )
    ctx = ShadowContext(
        run_id=request.run_id,
        backend_name="remote_spark",
        worktree_dir=tmp_path,
        shadow_root=tmp_path / "shadow",
    )

    artifacts = writer._write_cancel_artifacts(ctx, handle, logs, {"rows_written": 1})

    assert Path(artifacts["logs_path"]).read_bytes() == logs.encode("utf-8")


def test_runner_verifies_script_hash_runs_script_and_preserves_exact_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "source"
    root.mkdir()
    metrics_path = tmp_path / "runtime" / "spark_metrics.json"
    script = root / "smoke.py"
    script.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "payload = {'argv': sys.argv[1:], 'ok': True}\n"
        "if os.environ.get('SPARK_WRITE_METRICS', '1') == '1':\n"
        "    path = Path(os.environ['REMOTE_SPARK_METRICS_PATH'])\n"
        "    path.parent.mkdir(parents=True, exist_ok=True)\n"
        "    path.write_text(json.dumps(payload), encoding='utf-8')\n",
        encoding="utf-8",
    )
    sha = hashlib.sha256(script.read_bytes()).hexdigest()
    env = {
        "REMOTE_SPARK_JOB_PATH": "smoke.py",
        "REMOTE_SPARK_SCRIPT_SHA256": sha,
        "REMOTE_SPARK_METRICS_PATH": str(metrics_path),
        "REMOTE_SPARK_NAMESPACE": NAMESPACE,
        "REMOTE_SPARK_ARTIFACT_CONFIGMAP": "job-metrics",
        "REMOTE_SPARK_JOB_NAME": "job-k8s",
        "REMOTE_SPARK_JOB_UID": "job-test-uid",
        "REMOTE_SPARK_PAYLOAD_HASH": "b" * 64,
    }
    uploads: list[tuple[Path, dict[str, str]]] = []

    import src.adapters.kubernetes_spark_runner as runner_module

    def fake_upload(path: str | Path | None = None, *, env=None, raw_text=None) -> None:  # type: ignore[no-untyped-def]
        del raw_text
        uploads.append((Path(str(path)), dict(env or {})))

    monkeypatch.setattr(runner_module, "upload_metrics_from_env", fake_upload)

    assert run_kubernetes_spark_job(["--flag", "value"], env=env, root=root) == 0
    assert len(uploads) == 1
    assert uploads[0][0] == metrics_path
    written = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert written == {"argv": ["--flag", "value"], "ok": True}

    missing_env = dict(env)
    missing_env["SPARK_WRITE_METRICS"] = "0"
    with pytest.raises(KubernetesArtifactUploadError, match="did not produce"):
        run_kubernetes_spark_job([], env=missing_env, root=root)


def test_runner_uploads_exact_metrics_while_spark_script_is_still_running(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "source"
    root.mkdir()
    metrics_path = tmp_path / "runtime" / "spark_metrics.json"
    uploaded_marker = tmp_path / "uploaded"
    script_done = tmp_path / "script-done"
    raw_metrics = '{"rows_written": 3, "regions": ["DE", "US"]}'
    script = root / "slow_smoke.py"
    script.write_text(
        "import json, os, time\n"
        "from pathlib import Path\n"
        "path = Path(os.environ['REMOTE_SPARK_METRICS_PATH'])\n"
        "path.parent.mkdir(parents=True, exist_ok=True)\n"
        f"path.write_text({raw_metrics!r}, encoding='utf-8')\n"
        "deadline = time.monotonic() + 2.0\n"
        "while not Path(os.environ['SPARK_TEST_UPLOADED']).exists() and time.monotonic() < deadline:\n"
        "    time.sleep(0.01)\n"
        "Path(os.environ['SPARK_TEST_SCRIPT_DONE']).write_text('done', encoding='utf-8')\n",
        encoding="utf-8",
    )
    sha = hashlib.sha256(script.read_bytes()).hexdigest()
    env = {
        "REMOTE_SPARK_JOB_PATH": "slow_smoke.py",
        "REMOTE_SPARK_SCRIPT_SHA256": sha,
        "REMOTE_SPARK_METRICS_PATH": str(metrics_path),
        "REMOTE_SPARK_NAMESPACE": NAMESPACE,
        "REMOTE_SPARK_ARTIFACT_CONFIGMAP": "job-metrics",
        "REMOTE_SPARK_JOB_NAME": "job-k8s",
        "REMOTE_SPARK_JOB_UID": "job-test-uid",
        "REMOTE_SPARK_PAYLOAD_HASH": "b" * 64,
        "SPARK_TEST_UPLOADED": str(uploaded_marker),
        "SPARK_TEST_SCRIPT_DONE": str(script_done),
    }
    uploads: list[tuple[Path, bool, str]] = []

    import src.adapters.kubernetes_spark_runner as runner_module

    def fake_upload(path: str | Path | None = None, *, env=None, raw_text=None) -> None:  # type: ignore[no-untyped-def]
        del env, raw_text
        resolved = Path(str(path))
        uploads.append((resolved, script_done.exists(), resolved.read_text(encoding="utf-8")))
        uploaded_marker.write_text("uploaded", encoding="utf-8")

    monkeypatch.setattr(runner_module, "upload_metrics_from_env", fake_upload)

    assert run_kubernetes_spark_job([], env=env, root=root) == 0
    assert uploads == [(metrics_path, False, raw_metrics)]
    assert script_done.is_file()


def test_runner_preserves_crlf_metrics_bytes_in_finalize_upload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.adapters.kubernetes_spark_runner as runner_module

    root = tmp_path / "source"
    root.mkdir()
    metrics_path = tmp_path / "runtime" / "spark_metrics.json"
    raw_bytes = b'{\r\n  "rows_written": 1\r\n}\r\n'
    script = root / "crlf_job.py"
    script.write_text(
        "import os\n"
        "from pathlib import Path\n"
        "path = Path(os.environ['REMOTE_SPARK_METRICS_PATH'])\n"
        "path.parent.mkdir(parents=True, exist_ok=True)\n"
        f"path.write_bytes({raw_bytes!r})\n",
        encoding="utf-8",
    )
    env = {
        "REMOTE_SPARK_JOB_PATH": "crlf_job.py",
        "REMOTE_SPARK_SCRIPT_SHA256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "REMOTE_SPARK_METRICS_PATH": str(metrics_path),
        "REMOTE_SPARK_NAMESPACE": NAMESPACE,
        "REMOTE_SPARK_ARTIFACT_CONFIGMAP": "job-metrics",
        "REMOTE_SPARK_JOB_NAME": "job-k8s",
        "REMOTE_SPARK_JOB_UID": "job-test-uid",
        "REMOTE_SPARK_PAYLOAD_HASH": "b" * 64,
    }
    uploaded: list[str] = []

    def fake_upload_metrics_artifact(metrics_json: str, **kwargs: Any) -> None:
        del kwargs
        uploaded.append(metrics_json)

    monkeypatch.setattr(runner_module, "upload_metrics_artifact", fake_upload_metrics_artifact)

    assert run_kubernetes_spark_job([], env=env, root=root) == 0
    assert uploaded == [raw_bytes.decode("utf-8")]


def test_runner_preserves_crlf_metrics_bytes_in_inflight_upload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.adapters.kubernetes_spark_runner as runner_module

    root = tmp_path / "source"
    root.mkdir()
    metrics_path = tmp_path / "runtime" / "spark_metrics.json"
    uploaded_marker = tmp_path / "uploaded"
    raw_bytes = b'{\r\n  "rows_written": 1\r\n}\r\n'
    script = root / "slow_crlf_job.py"
    script.write_text(
        "import os, time\n"
        "from pathlib import Path\n"
        "path = Path(os.environ['REMOTE_SPARK_METRICS_PATH'])\n"
        "path.parent.mkdir(parents=True, exist_ok=True)\n"
        f"path.write_bytes({raw_bytes!r})\n"
        "deadline = time.monotonic() + 2.0\n"
        "while not Path(os.environ['SPARK_TEST_UPLOADED']).exists() and time.monotonic() < deadline:\n"
        "    time.sleep(0.01)\n",
        encoding="utf-8",
    )
    env = {
        "REMOTE_SPARK_JOB_PATH": "slow_crlf_job.py",
        "REMOTE_SPARK_SCRIPT_SHA256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "REMOTE_SPARK_METRICS_PATH": str(metrics_path),
        "REMOTE_SPARK_NAMESPACE": NAMESPACE,
        "REMOTE_SPARK_ARTIFACT_CONFIGMAP": "job-metrics",
        "REMOTE_SPARK_JOB_NAME": "job-k8s",
        "REMOTE_SPARK_JOB_UID": "job-test-uid",
        "REMOTE_SPARK_PAYLOAD_HASH": "b" * 64,
        "SPARK_TEST_UPLOADED": str(uploaded_marker),
    }
    uploaded: list[str] = []

    def fake_upload_metrics_artifact(metrics_json: str, **kwargs: Any) -> None:
        del kwargs
        uploaded.append(metrics_json)
        uploaded_marker.write_text("uploaded", encoding="utf-8")

    monkeypatch.setattr(runner_module, "upload_metrics_artifact", fake_upload_metrics_artifact)

    assert run_kubernetes_spark_job([], env=env, root=root) == 0
    assert uploaded == [raw_bytes.decode("utf-8")]


def test_metrics_monitor_preserves_crlf_bytes_in_poll_and_finalize(tmp_path: Path) -> None:
    import src.adapters.kubernetes_spark_runner as runner_module

    metrics_path = tmp_path / "spark_metrics.json"
    raw_text = '{\r\n  "rows_written": 1\r\n}\r\n'
    metrics_path.write_bytes(raw_text.encode("utf-8"))
    uploads: list[str] = []

    def fake_uploader(path: Path, env: Mapping[str, str], raw_text: str) -> None:
        del path
        del env
        uploads.append(raw_text)

    monitor = runner_module._MetricsArtifactMonitor(
        metrics_path,
        {},
        poll_interval_seconds=0.01,
        uploader=fake_uploader,
    )
    assert monitor._read_validated() == raw_text
    assert monitor.finalize() == raw_text
    assert uploads == [raw_text]


def test_runner_reuploads_final_metrics_after_content_cycles_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.adapters.kubernetes_spark_runner as runner_module

    root = tmp_path / "source"
    root.mkdir()
    state_dir = tmp_path / "upload-state"
    state_dir.mkdir()
    metrics_path = tmp_path / "runtime" / "spark_metrics.json"
    raw_a = '{"state": "A"}'
    raw_b = '{"state": "B"}'
    script = root / "cyclic_metrics_job.py"
    script.write_text(
        "import os, time\n"
        "from pathlib import Path\n"
        "metrics = Path(os.environ['REMOTE_SPARK_METRICS_PATH'])\n"
        "state = Path(os.environ['SPARK_TEST_UPLOAD_STATE'])\n"
        "raw_a = '{\"state\": \"A\"}'\n"
        "raw_b = '{\"state\": \"B\"}'\n"
        "def publish(raw):\n"
        "    tmp = metrics.with_name(metrics.name + '.tmp')\n"
        "    tmp.write_text(raw, encoding='utf-8')\n"
        "    tmp.replace(metrics)\n"
        "def wait_for(name):\n"
        "    deadline = time.monotonic() + 5.0\n"
        "    while not (state / name).exists():\n"
        "        if time.monotonic() >= deadline:\n"
        "            raise TimeoutError(name)\n"
        "        time.sleep(0.01)\n"
        "publish(raw_a)\n"
        "wait_for('uploaded_a')\n"
        "publish(raw_b)\n"
        "wait_for('uploaded_b')\n"
        "publish(raw_a)\n",
        encoding="utf-8",
    )
    env = {
        "REMOTE_SPARK_JOB_PATH": "cyclic_metrics_job.py",
        "REMOTE_SPARK_SCRIPT_SHA256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "REMOTE_SPARK_METRICS_PATH": str(metrics_path),
        "REMOTE_SPARK_NAMESPACE": NAMESPACE,
        "REMOTE_SPARK_ARTIFACT_CONFIGMAP": "job-metrics",
        "REMOTE_SPARK_JOB_NAME": "job-k8s",
        "REMOTE_SPARK_JOB_UID": "job-test-uid",
        "REMOTE_SPARK_PAYLOAD_HASH": "b" * 64,
        "SPARK_TEST_UPLOAD_STATE": str(state_dir),
    }
    uploads: list[str] = []

    def fake_upload(path: str | Path | None = None, *, env=None, raw_text=None) -> None:  # type: ignore[no-untyped-def]
        del env
        raw = (
            raw_text
            if raw_text is not None
            else Path(str(path)).read_bytes().decode("utf-8")
        )
        uploads.append(raw)
        if raw == raw_a:
            (state_dir / "uploaded_a").write_text("uploaded", encoding="utf-8")
        elif raw == raw_b:
            (state_dir / "uploaded_b").write_text("uploaded", encoding="utf-8")

    monkeypatch.setattr(runner_module, "upload_metrics_from_env", fake_upload)

    assert run_kubernetes_spark_job([], env=env, root=root) == 0

    assert uploads == [raw_a, raw_b, raw_a]
    assert metrics_path.read_bytes() == raw_a.encode("utf-8")


def test_metrics_monitor_uploads_validated_content_when_file_changes_during_upload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.adapters.kubernetes_spark_runner as runner_module

    metrics_path = tmp_path / "spark_metrics.json"
    raw_a = '{"state": "A"}'
    raw_b = '{"state": "B"}'
    metrics_path.write_text(raw_a, encoding="utf-8")
    uploads: list[str] = []

    def fake_upload(
        path: str | Path | None = None,
        *,
        env: Mapping[str, str] | None = None,
        raw_text: str | None = None,
    ) -> None:
        del env
        resolved = Path(str(path))
        if raw_text is None:
            resolved.write_text(raw_b, encoding="utf-8")
            content = resolved.read_bytes().decode("utf-8")
        else:
            content = raw_text
        uploads.append(content)

    monkeypatch.setattr(runner_module, "upload_metrics_from_env", fake_upload)
    monitor = runner_module._MetricsArtifactMonitor(
        metrics_path,
        {},
        poll_interval_seconds=0.01,
    )
    raw = monitor._read_validated()
    assert raw == raw_a
    assert monitor._upload_validated(raw, raise_on_error=True)

    metrics_path.write_text(raw_a, encoding="utf-8")
    assert monitor.finalize() == raw_a

    assert uploads == [raw_a]


def test_runner_retries_final_metrics_after_ambiguous_upload_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.adapters.kubernetes_spark_runner as runner_module

    root = tmp_path / "source"
    root.mkdir()
    state_dir = tmp_path / "upload-state"
    state_dir.mkdir()
    metrics_path = tmp_path / "runtime" / "spark_metrics.json"
    raw_a = '{"state": "A"}'
    raw_b = '{"state": "B"}'
    script = root / "ambiguous_upload_job.py"
    script.write_text(
        "import os, time\n"
        "from pathlib import Path\n"
        "metrics = Path(os.environ['REMOTE_SPARK_METRICS_PATH'])\n"
        "state = Path(os.environ['SPARK_TEST_UPLOAD_STATE'])\n"
        "raw_a = '{\"state\": \"A\"}'\n"
        "raw_b = '{\"state\": \"B\"}'\n"
        "def publish(raw):\n"
        "    tmp = metrics.with_name(metrics.name + '.tmp')\n"
        "    tmp.write_text(raw, encoding='utf-8')\n"
        "    tmp.replace(metrics)\n"
        "def wait_for(name):\n"
        "    deadline = time.monotonic() + 5.0\n"
        "    while not (state / name).exists():\n"
        "        if time.monotonic() >= deadline:\n"
        "            raise TimeoutError(name)\n"
        "        time.sleep(0.01)\n"
        "publish(raw_a)\n"
        "wait_for('uploaded_a')\n"
        "publish(raw_b)\n"
        "wait_for('attempted_b')\n"
        "publish(raw_a)\n",
        encoding="utf-8",
    )
    env = {
        "REMOTE_SPARK_JOB_PATH": "ambiguous_upload_job.py",
        "REMOTE_SPARK_SCRIPT_SHA256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "REMOTE_SPARK_METRICS_PATH": str(metrics_path),
        "REMOTE_SPARK_NAMESPACE": NAMESPACE,
        "REMOTE_SPARK_ARTIFACT_CONFIGMAP": "job-metrics",
        "REMOTE_SPARK_JOB_NAME": "job-k8s",
        "REMOTE_SPARK_JOB_UID": "job-test-uid",
        "REMOTE_SPARK_PAYLOAD_HASH": "b" * 64,
        "SPARK_TEST_UPLOAD_STATE": str(state_dir),
    }
    uploads: list[str] = []
    remote = {"value": ""}

    def fake_upload_metrics_artifact(metrics_json: str, **kwargs: Any) -> None:
        del kwargs
        uploads.append(metrics_json)
        remote["value"] = metrics_json
        if metrics_json == raw_a:
            if len(uploads) == 1:
                (state_dir / "uploaded_a").write_text("uploaded", encoding="utf-8")
            return
        if metrics_json == raw_b:
            (state_dir / "attempted_b").write_text("attempted", encoding="utf-8")
            raise runner_module.KubernetesArtifactUploadError(
                "simulated lost response after server applied B"
            )
        raise AssertionError(f"unexpected metrics upload: {metrics_json!r}")

    monkeypatch.setattr(runner_module, "upload_metrics_artifact", fake_upload_metrics_artifact)

    assert run_kubernetes_spark_job([], env=env, root=root) == 0

    assert uploads == [raw_a, raw_b, raw_a]
    assert remote["value"] == raw_a
    assert metrics_path.read_bytes() == raw_a.encode("utf-8")


def test_runner_uploads_valid_metrics_when_script_fails_immediately(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.adapters.kubernetes_spark_runner as runner_module

    root = tmp_path / "source"
    root.mkdir()
    metrics_path = tmp_path / "runtime" / "spark_metrics.json"
    raw_metrics = '{"rows_written": 3}'
    script = root / "failing_job.py"
    script.write_text(
        "import os\n"
        "from pathlib import Path\n"
        "path = Path(os.environ['REMOTE_SPARK_METRICS_PATH'])\n"
        "path.parent.mkdir(parents=True, exist_ok=True)\n"
        f"path.write_text({raw_metrics!r}, encoding='utf-8')\n"
        "raise RuntimeError('spark exploded after writing metrics')\n",
        encoding="utf-8",
    )
    env = {
        "REMOTE_SPARK_JOB_PATH": "failing_job.py",
        "REMOTE_SPARK_SCRIPT_SHA256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "REMOTE_SPARK_METRICS_PATH": str(metrics_path),
        "REMOTE_SPARK_NAMESPACE": NAMESPACE,
        "REMOTE_SPARK_ARTIFACT_CONFIGMAP": "job-metrics",
        "REMOTE_SPARK_JOB_NAME": "job-k8s",
        "REMOTE_SPARK_JOB_UID": "job-test-uid",
        "REMOTE_SPARK_PAYLOAD_HASH": "b" * 64,
    }
    uploaded: list[str] = []

    def fake_upload_metrics_artifact(metrics_json: str, **kwargs: Any) -> None:
        del kwargs
        uploaded.append(metrics_json)

    monkeypatch.setattr(runner_module, "upload_metrics_artifact", fake_upload_metrics_artifact)

    with pytest.raises(RuntimeError, match="exited with code 1"):
        run_kubernetes_spark_job([], env=env, root=root)
    assert uploaded == [raw_metrics]

    bad_script = root / "bad_metrics_job.py"
    bad_script.write_text(
        "import os\n"
        "from pathlib import Path\n"
        "path = Path(os.environ['REMOTE_SPARK_METRICS_PATH'])\n"
        "path.parent.mkdir(parents=True, exist_ok=True)\n"
        "path.write_text('{bad json', encoding='utf-8')\n"
        "raise KeyError('original script failure')\n",
        encoding="utf-8",
    )
    bad_env = dict(env)
    bad_env["REMOTE_SPARK_JOB_PATH"] = "bad_metrics_job.py"
    bad_env["REMOTE_SPARK_SCRIPT_SHA256"] = hashlib.sha256(bad_script.read_bytes()).hexdigest()
    uploaded.clear()

    with pytest.raises(RuntimeError, match="exited with code 1"):
        run_kubernetes_spark_job([], env=bad_env, root=root)
    assert uploaded == []


def test_runner_subprocess_strips_kubernetes_auth_and_arbitrary_secret_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.adapters.kubernetes_spark_runner as runner_module

    root = tmp_path / "source"
    root.mkdir()
    metrics_path = tmp_path / "runtime" / "spark_metrics.json"
    child_env_path = tmp_path / "child-env.json"
    script = root / "env_job.py"
    script.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        f"Path({str(child_env_path)!r}).write_text(\n"
        "    json.dumps({'env': dict(os.environ), 'argv': sys.argv[1:]}),\n"
        "    encoding='utf-8',\n"
        ")\n"
        "path = Path(os.environ['REMOTE_SPARK_METRICS_PATH'])\n"
        "path.parent.mkdir(parents=True, exist_ok=True)\n"
        "path.write_text(json.dumps({'rows_written': 1}), encoding='utf-8')\n",
        encoding="utf-8",
    )
    env = {
        "REMOTE_SPARK_JOB_PATH": "env_job.py",
        "REMOTE_SPARK_SCRIPT_SHA256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "REMOTE_SPARK_METRICS_PATH": str(metrics_path),
        "REMOTE_SPARK_NAMESPACE": NAMESPACE,
        "REMOTE_SPARK_ARTIFACT_CONFIGMAP": "job-metrics",
        "REMOTE_SPARK_JOB_NAME": "job-k8s",
        "REMOTE_SPARK_JOB_UID": "job-test-uid",
        "REMOTE_SPARK_PAYLOAD_HASH": "b" * 64,
        "KUBERNETES_SERVICE_HOST": "10.96.0.1",
        "KUBERNETES_SERVICE_PORT": "443",
        "KUBERNETES_PORT_443_TCP": "tcp://10.96.0.1:443",
        "TEST_SECRET_TOKEN": "leaked",
        "AWS_SECRET_ACCESS_KEY": "leaked",
        "SPARK_DRIVER_MEMORY": "512m",
        "PATH": "/usr/local/bin:/usr/bin",
    }
    uploaded: list[str] = []

    def fake_upload_metrics_artifact(metrics_json: str, **kwargs: Any) -> None:
        del kwargs
        uploaded.append(metrics_json)

    monkeypatch.setattr(runner_module, "upload_metrics_artifact", fake_upload_metrics_artifact)

    assert run_kubernetes_spark_job(["--flag"], env=env, root=root) == 0
    child = json.loads(child_env_path.read_text(encoding="utf-8"))
    child_env = child["env"]
    assert child["argv"] == ["--flag"]
    for blocked in (
        "KUBERNETES_SERVICE_HOST",
        "KUBERNETES_SERVICE_PORT",
        "KUBERNETES_PORT_443_TCP",
        "TEST_SECRET_TOKEN",
        "AWS_SECRET_ACCESS_KEY",
    ):
        assert blocked not in child_env
    assert child_env["SPARK_DRIVER_MEMORY"] == "512m"
    assert child_env["REMOTE_SPARK_METRICS_PATH"] == str(metrics_path)
    assert child_env["PATH"] == "/usr/local/bin:/usr/bin"
    assert uploaded == ['{"rows_written": 1}']


def test_verify_job_script_and_metrics_validation_fail_closed(tmp_path: Path) -> None:
    root = tmp_path / "source"
    root.mkdir()
    script = root / "job.py"
    script.write_text("print('ok')\n", encoding="utf-8")
    sha = hashlib.sha256(script.read_bytes()).hexdigest()
    assert verify_job_script("job.py", sha, root=root) == script.resolve()
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_job_script("job.py", "0" * 64, root=root)
    with pytest.raises(ValueError, match="relative"):
        verify_job_script(str(script), sha, root=root)
    with pytest.raises(ValueError, match="escapes"):
        verify_job_script("../escape.py", "", root=root)

    raw = '{ "rows_written" : 3 }'
    assert validate_metrics_json_text(raw) == raw
    with pytest.raises(KubernetesArtifactUploadError, match="invalid JSON"):
        validate_metrics_json_text("{bad")
    with pytest.raises(KubernetesArtifactUploadError, match="JSON object"):
        validate_metrics_json_text("[1]")
    with pytest.raises(KubernetesArtifactUploadError, match="limit"):
        validate_metrics_json_text("{" + " " * 900_000 + "}")

    body = build_metrics_configmap_body(
        raw,
        namespace=NAMESPACE,
        configmap_name="job-metrics",
        job_name="job-k8s",
        payload_hash="b" * 64,
        job_uid="job-test-uid",
    )
    assert body["data"][METRICS_CONFIGMAP_KEY] == raw
    assert body["metadata"]["labels"][POD_JOB_LABEL] == "job-k8s"
    assert body["metadata"]["annotations"][PAYLOAD_HASH_ANNOTATION] == "b" * 64
    assert body["metadata"]["annotations"][JOB_UID_ANNOTATION] == "job-test-uid"


def test_artifact_uploader_updates_precreated_configmap_with_exact_metrics() -> None:
    raw = '{ "rows_written" : 3, "countries" : ["DE", "US"] }'
    existing = json.dumps(
        {
            "metadata": {
                "resourceVersion": "7",
                "labels": {POD_JOB_LABEL: "job-k8s"},
                "annotations": {
                    MANAGED_ANNOTATION: "true",
                    PAYLOAD_HASH_ANNOTATION: "b" * 64,
                    JOB_UID_ANNOTATION: "job-test-uid",
                },
            }
        }
    ).encode("utf-8")
    responses = iter(
        [
            (200, existing),
            (200, b"{}"),
            (200, existing),
            (200, b"{}"),
        ]
    )
    calls: list[tuple[str, str, str | None, dict[str, str]]] = []

    def sender(method: str, url: str, body: str | None, headers: dict[str, str]):
        calls.append((method, url, body, dict(headers)))
        return next(responses)

    upload_metrics_artifact(
        raw,
        namespace=NAMESPACE,
        configmap_name="job-metrics",
        job_name="job-k8s",
        payload_hash="b" * 64,
        job_uid="job-test-uid",
        api_base_url="https://kubernetes.default.svc",
        sender=sender,
    )
    upload_metrics_artifact(
        raw,
        namespace=NAMESPACE,
        configmap_name="job-metrics",
        job_name="job-k8s",
        payload_hash="b" * 64,
        job_uid="job-test-uid",
        api_base_url="https://kubernetes.default.svc",
        sender=sender,
    )
    assert [call[0] for call in calls] == ["GET", "PUT", "GET", "PUT"]
    assert calls[0][1].endswith(f"/api/v1/namespaces/{NAMESPACE}/configmaps/job-metrics")
    assert calls[0][2] is None
    payload = json.loads(calls[1][2] or "{}")
    assert payload["data"][METRICS_CONFIGMAP_KEY] == raw
    put_payload = json.loads(calls[1][2] or "{}")
    assert put_payload["metadata"]["resourceVersion"] == "7"
    assert put_payload["data"][METRICS_CONFIGMAP_KEY] == raw

    def missing(method: str, url: str, body: str | None, headers: dict[str, str]):
        del method, url, body, headers
        return 404, b'{"message":"not found"}'

    with pytest.raises(KubernetesArtifactUploadError, match="404"):
        upload_metrics_artifact(
            raw,
            namespace=NAMESPACE,
            configmap_name="job-metrics",
            job_name="job-k8s",
            payload_hash="b" * 64,
            job_uid="job-test-uid",
            api_base_url="https://kubernetes.default.svc",
            sender=missing,
        )

    def forbidden(method: str, url: str, body: str | None, headers: dict[str, str]):
        del method, url, body, headers
        return 403, b'{"message":"forbidden"}'

    with pytest.raises(KubernetesArtifactUploadError, match="403"):
        upload_metrics_artifact(
            raw,
            namespace=NAMESPACE,
            configmap_name="job-metrics",
            job_name="job-k8s",
            payload_hash="b" * 64,
            job_uid="job-test-uid",
            api_base_url="https://kubernetes.default.svc",
            sender=forbidden,
        )


def test_submit_scopes_metrics_access_per_job_and_teardown_removes_it() -> None:
    api = FakeKubernetesApi()
    backend = _backend(api)
    request = _request("run-scoped-rbac")

    handle = backend.submit(request)

    artifact_name = artifact_configmap_name(request.job_name)
    role_name = artifact_role_name(request.job_name)
    assert artifact_name in api.configmaps
    precreated = api.configmaps[artifact_name]
    assert precreated["data"] == {}
    assert precreated["metadata"]["annotations"][MANAGED_ANNOTATION] == "true"
    assert precreated["metadata"]["annotations"][PAYLOAD_HASH_ANNOTATION] == request.payload_hash
    assert precreated["metadata"]["annotations"][JOB_UID_ANNOTATION] == handle.job_id
    assert precreated["metadata"]["labels"][POD_JOB_LABEL] == request.job_name

    role = api.roles[role_name]
    assert role["rules"] == [
        {
            "apiGroups": [""],
            "resources": ["configmaps"],
            "resourceNames": [artifact_name],
            "verbs": ["get", "update"],
        }
    ]
    assert "create" not in role["rules"][0]["verbs"]
    binding = api.rolebindings[role_name]
    assert binding["roleRef"]["name"] == role_name
    assert binding["subjects"] == [
        {
            "kind": "ServiceAccount",
            "name": "dataops-harness-spark-runner",
            "namespace": NAMESPACE,
        }
    ]

    backend.teardown(handle)

    assert api.jobs == {}
    assert api.pods == {}
    assert api.configmaps == {}
    assert api.roles == {}
    assert api.rolebindings == {}


def test_submit_creates_suspended_job_builds_scope_before_unsuspend_and_cleans_on_failure() -> None:
    api = FakeKubernetesApi()
    backend = _backend(api)
    request = _request("run-suspend-order")

    backend.submit(request)

    assert api.created_manifests[0]["spec"]["suspend"] is True
    assert api.jobs[request.job_name]["spec"]["suspend"] is False
    patch_idx = next(idx for idx, call in enumerate(api.calls) if call[2:4] == ["patch", "job"])
    create_indices = [
        idx
        for idx, call in enumerate(api.calls)
        if call[2:4] == ["create", "-f"]
    ]
    assert len(create_indices) == 4  # Job + Role + RoleBinding + ConfigMap
    assert max(create_indices) < patch_idx

    # If creating the Role fails after Job creation, the orphan suspended Job is torn down once.
    failing_api = FakeKubernetesApi()
    orig_run = failing_api.run
    submit_scope_calls = 0

    def fail_role_create(args: Sequence[str], *, input_text: str | None = None, timeout_seconds: float = 20.0):
        nonlocal submit_scope_calls
        argv = [str(item) for item in args]
        if argv[2:4] == ["create", "-f"] and input_text and '"kind": "Role"' in input_text:
            submit_scope_calls += 1
            return KubectlResult(1, "", "Forbidden: simulated role create failure")
        return orig_run(args, input_text=input_text, timeout_seconds=timeout_seconds)

    failing_api.run = fail_role_create  # type: ignore[method-assign]
    failing_backend = _backend(failing_api)
    with pytest.raises(RemoteSparkTransportError, match="simulated role create failure"):
        failing_backend.submit(_request("run-scope-fail"))
    assert submit_scope_calls == 1
    assert failing_api.jobs == {}
    assert failing_api.pods == {}
    assert failing_api.configmaps == {}
    assert failing_api.roles == {}
    assert failing_api.rolebindings == {}

    # Replacement UID during unsuspend must be rejected without mutating the replacement Job.
    race_api = FakeKubernetesApi()
    race_backend = _backend(race_api)
    race_req = _request("run-unsuspend-race")
    race_handle = race_backend.submit(race_req)
    replacement = copy.deepcopy(race_api.jobs[race_req.job_name])
    replacement["metadata"]["uid"] = "uid-replacement"
    replacement["spec"]["suspend"] = True
    race_api.jobs[race_req.job_name] = replacement
    with pytest.raises(RemoteSparkTransportError, match="replaced before unsuspend"):
        race_backend._unsuspend_job(race_handle)
    assert race_api.jobs[race_req.job_name]["spec"]["suspend"] is True


def test_pod_config_rejects_reserved_or_unsafe_spec_values() -> None:
    with pytest.raises(ValueError, match="override managed variable"):
        KubernetesSparkPodConfig(image=IMAGE, env={"REMOTE_SPARK_JOB_NAME": "x"})
    with pytest.raises(ValueError):
        KubernetesSparkPodConfig(image="bad image")
    with pytest.raises(ValueError, match="extra_forbidden|Extra inputs"):
        KubernetesSparkPodConfig.model_validate({"image": IMAGE, "hostNetwork": True})
    with pytest.raises(ValueError, match="exactly one"):
        KubernetesVolumeMountConfig(
            name="source",
            mount_path="/work/source",
            config_map_name="source",
            empty_dir=True,
        )
    with pytest.raises(ValueError, match="overlap"):
        KubernetesSparkPodConfig(
            image=IMAGE,
            volumes=(
                KubernetesVolumeMountConfig(name="a", mount_path="/work", empty_dir=True),
                KubernetesVolumeMountConfig(name="b", mount_path="/work/out", empty_dir=True),
            ),
        )
    with pytest.raises(ValueError, match="namespace"):
        KubernetesSparkBackend(namespace="Bad_Namespace", spec=_spec(), kubectl=FakeKubernetesApi())


def test_cancel_succeeded_job_returns_terminal_status_without_delete() -> None:
    api = FakeKubernetesApi()
    backend = _backend(api)
    request = _request()
    handle = backend.submit(request)
    api.complete_job(request.job_name)

    status = backend.cancel(handle, reason="late cancel")

    assert status.state is RemoteSparkJobState.SUCCEEDED
    assert request.job_name in api.jobs


@pytest.mark.skipif(sys.platform == "win32", reason="RemoteSparkShadowBackend requires fcntl")
def test_kubernetes_cancel_run_fetches_logs_metrics_then_tears_down(tmp_path: Path) -> None:
    api = FakeKubernetesApi()
    backend = _backend(api)
    project = ResolvedProject(repo_root=tmp_path)
    lifecycle = RemoteSparkShadowBackend(
        project,
        transport=backend,
        poll_interval_seconds=0.0,
    )
    evidence_dir = tmp_path / "evidence"
    ctx = ShadowContext(
        run_id="run-kubernetes-cancel",
        backend_name="remote_spark",
        worktree_dir=tmp_path,
        shadow_root=tmp_path / "shadow",
        metadata={"remote_spark_evidence_dir": str(evidence_dir)},
    )
    request = _request(run_id="run-kubernetes-cancel")
    lifecycle.submit_job(ctx, request)
    running_logs = "KIND_SPARK_HOLDING mode=cancel\n"
    api.make_running(request.job_name, logs=running_logs)
    metrics = {"rows_written": 3, "region_count": 2}
    raw_metrics = '{"rows_written": 3, "region_count": 2}'
    api.set_metrics(request.job_name, request.payload_hash, metrics, raw=raw_metrics)
    calls_before_cancel = len(api.calls)

    statuses = lifecycle.cancel_run(ctx, reason="operator_cancel")

    assert len(statuses) == 1
    assert statuses[0].state is RemoteSparkJobState.CANCELLED
    assert api.jobs == {}
    assert api.pods == {}
    assert api.configmaps == {}
    cancel_calls = api.calls[calls_before_cancel:]
    configmap_get = next(
        index for index, call in enumerate(cancel_calls) if call[2:4] == ["get", "configmap"]
    )
    configmap_delete = next(
        index
        for index, call in enumerate(cancel_calls)
        if call[2] == "delete" and "/configmaps/" in call[3]
    )
    assert configmap_get < configmap_delete
    record = json.loads((evidence_dir / "cancellations.json").read_text(encoding="utf-8"))[0]
    assert record["status"]["state"] == "cancelled"
    assert record["cancel_error"] is None
    assert record["logs_error"] is None
    assert record["metrics_error"] is None
    assert record["teardown_error"] is None
    assert Path(record["logs_path"]).read_text(encoding="utf-8") == running_logs
    assert json.loads(Path(record["metrics_path"]).read_text(encoding="utf-8")) == metrics
    assert Path(record["metrics_path"]).read_bytes() == raw_metrics.encode("utf-8")
    assert all(call[:2] == ["--namespace", NAMESPACE] for call in api.calls)


@pytest.mark.skipif(sys.platform == "win32", reason="RemoteSparkShadowBackend requires fcntl")
def test_cancel_run_retry_after_partial_teardown_reuses_cached_raw_metrics(
    tmp_path: Path,
) -> None:
    api = FakeKubernetesApi(
        delete_job_removes_pods=False,
        ignore_pod_deletes=True,
    )
    clock = _FakeClock()
    backend = _backend(
        api,
        clock=clock,
        sleep=clock.sleep,
        delete_timeout_seconds=0.5,
        poll_interval_seconds=0.1,
    )
    lifecycle = RemoteSparkShadowBackend(
        ResolvedProject(repo_root=tmp_path),
        transport=backend,
        poll_interval_seconds=0.0,
    )
    evidence_dir = tmp_path / "evidence"
    ctx = ShadowContext(
        run_id="run-kubernetes-cancel-retry",
        backend_name="remote_spark",
        worktree_dir=tmp_path,
        shadow_root=tmp_path / "shadow",
        metadata={"remote_spark_evidence_dir": str(evidence_dir)},
    )
    request = _request(run_id="run-kubernetes-cancel-retry")
    lifecycle.submit_job(ctx, request)
    api.make_running(request.job_name, logs="partial teardown cancel log\n")
    metrics = {"rows_written": 3, "region_count": 2}
    raw_metrics = '{\r\n  "rows_written": 3,\r\n  "region_count": 2\r\n}\r\n'
    api.set_metrics(request.job_name, request.payload_hash, metrics, raw=raw_metrics)

    first_statuses = lifecycle.cancel_run(ctx, reason="operator_cancel")

    assert len(first_statuses) == 1
    first_records = json.loads((evidence_dir / "cancellations.json").read_text(encoding="utf-8"))
    assert len(first_records) == 1
    assert first_records[0]["metrics_error"] is None
    assert first_records[0]["teardown_error"] is not None
    assert artifact_configmap_name(request.job_name) not in api.configmaps

    api.ignore_pod_deletes = False
    second_statuses = lifecycle.cancel_run(ctx, reason="operator_cancel_retry")

    assert len(second_statuses) == 1
    records = json.loads((evidence_dir / "cancellations.json").read_text(encoding="utf-8"))
    assert len(records) == 2
    retry_record = records[1]
    assert retry_record["cancel_error"] is None
    assert retry_record["logs_error"] is None
    assert retry_record["metrics_error"] is None
    assert retry_record["teardown_error"] is None
    assert Path(retry_record["metrics_path"]).read_bytes() == raw_metrics.encode("utf-8")
    assert api.jobs == {}
    assert api.pods == {}
    assert api.configmaps == {}
