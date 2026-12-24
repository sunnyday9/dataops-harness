from __future__ import annotations

import hashlib
import json
import os
import ssl
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from src.adapters.kubernetes_spark import (
    COMPONENT_LABEL,
    JOB_UID_ANNOTATION,
    MANAGED_ANNOTATION,
    MANAGED_LABEL,
    METRICS_CONFIGMAP_KEY,
    METRICS_MOUNT_PATH,
    NAME_LABEL,
    PAYLOAD_HASH_ANNOTATION,
    POD_JOB_LABEL,
)

MAX_METRICS_BYTES = 900_000
SA_TOKEN_PATH = Path("/var/run/secrets/kubernetes.io/serviceaccount/token")
SA_CA_PATH = Path("/var/run/secrets/kubernetes.io/serviceaccount/ca.crt")
HTTP_TIMEOUT_SECONDS = 15.0
METRICS_POLL_INTERVAL_SECONDS = 0.1

_SCRIPT_ENV_ALLOWLIST = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TZ",
        "TMPDIR",
        "TEMP",
        "TMP",
        "JAVA_HOME",
        "PYSPARK_PYTHON",
        "PYSPARK_DRIVER_PYTHON",
        "PYTHONPATH",
        "HADOOP_CONF_DIR",
        "HADOOP_HOME",
    }
)
_SCRIPT_ENV_PREFIX_ALLOWLIST = ("SPARK_", "REMOTE_SPARK_")

Sender = Callable[[str, str, str | None, Mapping[str, str]], tuple[int, bytes]]


class KubernetesArtifactUploadError(RuntimeError):
    """Raised when a Spark metrics artifact cannot be uploaded or validated."""


def _read_metrics_text(path: Path) -> str:
    """Read exact UTF-8 metrics text without universal-newline translation."""

    raw_bytes = path.read_bytes()
    try:
        return raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise KubernetesArtifactUploadError(
            f"spark_metrics.json is not valid UTF-8: {exc}"
        ) from exc


def _script_subprocess_env(env: Mapping[str, str]) -> dict[str, str]:
    """Return a minimal environment for the untrusted Spark job script."""

    resolved: dict[str, str] = {}
    for key, value in env.items():
        if not isinstance(key, str) or not isinstance(value, str):
            continue
        if key in _SCRIPT_ENV_ALLOWLIST or key.startswith(_SCRIPT_ENV_PREFIX_ALLOWLIST):
            resolved[key] = value
    return resolved


class _MetricsArtifactMonitor:
    """Upload valid Spark metrics files while the job script is still running."""

    def __init__(
        self,
        metrics_path: Path,
        env: Mapping[str, str],
        *,
        poll_interval_seconds: float = METRICS_POLL_INTERVAL_SECONDS,
        uploader: Callable[[Path, Mapping[str, str], str], None] | None = None,
    ) -> None:
        self._metrics_path = metrics_path
        self._env = dict(env)
        self._poll_interval = poll_interval_seconds
        self._uploader = uploader or (
            lambda path, resolved_env, raw_text: upload_metrics_from_env(
                path,
                env=resolved_env,
                raw_text=raw_text,
            )
        )
        self._job_name = self._env.get("REMOTE_SPARK_JOB_NAME", "")
        self._stop = threading.Event()
        self._upload_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._last_uploaded: str | None = None
        self._last_retry_error: str | None = None
        self._thread = threading.Thread(
            target=self._run,
            name="spark-metrics-upload",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=HTTP_TIMEOUT_SECONDS + 5.0)

    def _read_validated(self) -> str | None:
        try:
            raw = _read_metrics_text(self._metrics_path)
            return validate_metrics_json_text(raw)
        except (OSError, KubernetesArtifactUploadError):
            return None

    def _upload_validated(self, raw: str, *, raise_on_error: bool) -> bool:
        with self._upload_lock:
            with self._state_lock:
                if raw == self._last_uploaded:
                    return True
            try:
                self._uploader(self._metrics_path, self._env, raw)
            except Exception as exc:
                with self._state_lock:
                    self._last_uploaded = None
                if raise_on_error:
                    raise
                detail = str(exc)
                if detail != self._last_retry_error:
                    self._last_retry_error = detail
                    print(
                        f"KUBERNETES_SPARK_METRICS_UPLOAD_RETRY job={self._job_name}: {detail}",
                        flush=True,
                    )
                return False
            with self._state_lock:
                self._last_uploaded = raw
            self._last_retry_error = None
            print(
                f"KUBERNETES_SPARK_METRICS_UPLOADED job={self._job_name} "
                f"bytes={len(raw.encode('utf-8'))}",
                flush=True,
            )
            return True

    def _run(self) -> None:
        while not self._stop.wait(self._poll_interval):
            raw = self._read_validated()
            if raw is not None:
                self._upload_validated(raw, raise_on_error=False)

    def finalize(self) -> str:
        self.stop()
        if not self._metrics_path.is_file():
            raise KubernetesArtifactUploadError(
                f"Spark job script did not produce {self._metrics_path}."
            )
        raw = validate_metrics_json_text(_read_metrics_text(self._metrics_path))
        self._upload_validated(raw, raise_on_error=True)
        return raw


def validate_metrics_json_text(raw: str) -> str:
    """Validate that `raw` is a bounded JSON object and return it unchanged."""

    size = len(raw.encode("utf-8"))
    if size > MAX_METRICS_BYTES:
        raise KubernetesArtifactUploadError(
            f"spark_metrics.json is {size} bytes; limit is {MAX_METRICS_BYTES} bytes."
        )
    try:
        loaded = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise KubernetesArtifactUploadError(f"spark_metrics.json is invalid JSON: {exc}") from exc
    if not isinstance(loaded, dict):
        raise KubernetesArtifactUploadError("spark_metrics.json must contain a JSON object.")
    return raw


def build_metrics_configmap_body(
    metrics_json: str,
    *,
    namespace: str,
    configmap_name: str,
    job_name: str,
    payload_hash: str,
    job_uid: str,
) -> dict[str, Any]:
    """Build the ConfigMap manifest carrying the exact Spark metrics string."""

    validate_metrics_json_text(metrics_json)
    return {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {
            "name": configmap_name,
            "namespace": namespace,
            "labels": {
                NAME_LABEL: "dataops-harness",
                COMPONENT_LABEL: "remote-spark",
                MANAGED_LABEL: "dataops-harness",
                POD_JOB_LABEL: job_name,
            },
            "annotations": {
                MANAGED_ANNOTATION: "true",
                PAYLOAD_HASH_ANNOTATION: payload_hash,
                JOB_UID_ANNOTATION: job_uid,
            },
        },
        "data": {METRICS_CONFIGMAP_KEY: metrics_json},
    }


def _default_sender(*, ca_path: Path) -> Sender:
    context = (
        ssl.create_default_context(cafile=str(ca_path))
        if ca_path.is_file()
        else ssl.create_default_context()
    )

    def send(
        method: str,
        url: str,
        body: str | None,
        headers: Mapping[str, str],
    ) -> tuple[int, bytes]:
        data = body.encode("utf-8") if body is not None else None
        request = urllib.request.Request(url, data=data, method=method, headers=dict(headers))
        try:
            with urllib.request.urlopen(
                request,
                context=context,
                timeout=HTTP_TIMEOUT_SECONDS,
            ) as response:
                return int(response.status), response.read()
        except urllib.error.HTTPError as exc:
            return int(exc.code), exc.read()
        except OSError as exc:
            raise KubernetesArtifactUploadError(
                f"Kubernetes API {method} {url} failed: {exc}"
            ) from exc

    return send


def _response_detail(payload: bytes) -> str:
    text = payload.decode("utf-8", errors="replace").strip()
    compact = " ".join(text.split())
    return compact[:300]


def _required_env(env: Mapping[str, str], name: str) -> str:
    value = env.get(name, "").strip()
    if not value:
        raise KubernetesArtifactUploadError(f"Required environment variable {name} is missing.")
    return value


def upload_metrics_artifact(
    metrics_json: str,
    *,
    namespace: str,
    configmap_name: str,
    job_name: str,
    payload_hash: str,
    job_uid: str,
    api_base_url: str | None = None,
    token_path: Path = SA_TOKEN_PATH,
    ca_path: Path = SA_CA_PATH,
    token: str | None = None,
    sender: Sender | None = None,
) -> None:
    """Create or update the per-Job metrics ConfigMap through the Kubernetes API."""

    body = build_metrics_configmap_body(
        metrics_json,
        namespace=namespace,
        configmap_name=configmap_name,
        job_name=job_name,
        payload_hash=payload_hash,
        job_uid=job_uid,
    )
    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if sender is None:
        resolved_token = (
            token if token is not None else token_path.read_text(encoding="utf-8").strip()
        )
        headers["Authorization"] = f"Bearer {resolved_token}"
        resolved_sender = _default_sender(ca_path=ca_path)
    else:
        resolved_sender = sender

    if api_base_url is None:
        host = os.environ.get("KUBERNETES_SERVICE_HOST", "").strip()
        port = os.environ.get("KUBERNETES_SERVICE_PORT", "").strip() or "443"
        if not host:
            raise KubernetesArtifactUploadError(
                "KUBERNETES_SERVICE_HOST is missing; cannot locate the Kubernetes API."
            )
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        api_base_url = f"https://{host}:{port}"
    base = api_base_url.rstrip("/")
    safe_namespace = urllib.parse.quote(namespace, safe="")
    safe_name = urllib.parse.quote(configmap_name, safe="")
    item = f"{base}/api/v1/namespaces/{safe_namespace}/configmaps/{safe_name}"

    get_status, existing_payload = resolved_sender("GET", item, None, headers)
    if get_status != 200:
        raise KubernetesArtifactUploadError(
            f"GET pre-created metrics ConfigMap returned {get_status}: "
            f"{_response_detail(existing_payload)}"
        )
    try:
        existing = json.loads(existing_payload.decode("utf-8"))
        existing_metadata = existing["metadata"]
        existing_labels = existing_metadata.get("labels") or {}
        existing_annotations = existing_metadata.get("annotations") or {}
        resource_version = existing_metadata["resourceVersion"]
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, AttributeError) as exc:
        raise KubernetesArtifactUploadError(
            f"GET {item} did not return a ConfigMap with metadata.resourceVersion."
        ) from exc
    if (
        existing_labels.get(POD_JOB_LABEL) != job_name
        or existing_annotations.get(MANAGED_ANNOTATION) != "true"
        or existing_annotations.get(PAYLOAD_HASH_ANNOTATION) != payload_hash
        or existing_annotations.get(JOB_UID_ANNOTATION) != job_uid
    ):
        raise KubernetesArtifactUploadError(
            f"ConfigMap {configmap_name!r} is not owned by Spark job {job_name!r}."
        )
    body["metadata"]["resourceVersion"] = resource_version
    put_status, put_payload = resolved_sender(
        "PUT",
        item,
        json.dumps(body, sort_keys=True),
        headers,
    )
    if put_status not in (200, 201, 202):
        raise KubernetesArtifactUploadError(
            f"PUT {item} returned {put_status}: {_response_detail(put_payload)}"
        )


def upload_metrics_from_env(
    metrics_path: str | Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
    raw_text: str | None = None,
) -> None:
    """Upload exact `spark_metrics.json` text to the per-Job ConfigMap."""

    resolved_env = os.environ if env is None else env
    namespace = _required_env(resolved_env, "REMOTE_SPARK_NAMESPACE")
    configmap_name = _required_env(resolved_env, "REMOTE_SPARK_ARTIFACT_CONFIGMAP")
    job_name = _required_env(resolved_env, "REMOTE_SPARK_JOB_NAME")
    payload_hash = _required_env(resolved_env, "REMOTE_SPARK_PAYLOAD_HASH")
    job_uid = _required_env(resolved_env, "REMOTE_SPARK_JOB_UID")
    if raw_text is None:
        configured_path = resolved_env.get("REMOTE_SPARK_METRICS_PATH") or METRICS_MOUNT_PATH
        path = Path(metrics_path) if metrics_path is not None else Path(configured_path)
        if not path.is_file():
            raise KubernetesArtifactUploadError(f"Spark metrics file was not produced: {path}")
        raw = validate_metrics_json_text(_read_metrics_text(path))
    else:
        raw = validate_metrics_json_text(raw_text)
    upload_metrics_artifact(
        raw,
        namespace=namespace,
        configmap_name=configmap_name,
        job_name=job_name,
        payload_hash=payload_hash,
        job_uid=job_uid,
    )


def verify_job_script(
    job_path: str,
    expected_sha256: str = "",
    *,
    root: Path | None = None,
) -> Path:
    """Resolve a relative job script inside `root` and verify its optional SHA-256."""

    base = (root or Path.cwd()).resolve()
    if not job_path or "\x00" in job_path:
        raise ValueError("job_path must be a non-empty relative path.")
    raw_path = Path(job_path)
    if raw_path.is_absolute():
        raise ValueError("job_path must be relative to the container working directory.")
    target = (base / raw_path).resolve()
    if not target.is_relative_to(base):
        raise ValueError(f"job_path escapes the working directory: {job_path!r}")
    if not target.is_file():
        raise FileNotFoundError(f"Spark job script was not found: {target}")
    expected = expected_sha256.strip().lower()
    if expected:
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(
                f"Spark job script SHA-256 mismatch for {job_path!r}: "
                f"expected {expected}, found {actual}"
            )
    return target


def run_kubernetes_spark_job(
    job_args: list[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    root: Path | None = None,
) -> int:
    """Execute the mounted Spark script and upload its exact metrics artifact."""

    resolved_env = dict(os.environ if env is None else env)
    job_path = _required_env(resolved_env, "REMOTE_SPARK_JOB_PATH")
    expected_sha = resolved_env.get("REMOTE_SPARK_SCRIPT_SHA256", "")
    configured_metrics = resolved_env.get("REMOTE_SPARK_METRICS_PATH") or METRICS_MOUNT_PATH
    metrics_path = Path(configured_metrics)
    script = verify_job_script(job_path, expected_sha, root=root)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    if metrics_path.exists():
        metrics_path.unlink()

    started = time.monotonic()
    job_name = resolved_env.get("REMOTE_SPARK_JOB_NAME", "")
    print(f"KUBERNETES_SPARK_START job={job_name} script={job_path}", flush=True)
    monitor = _MetricsArtifactMonitor(metrics_path, resolved_env)
    child_env = _script_subprocess_env(resolved_env)
    monitor.start()
    try:
        try:
            completed = subprocess.run(
                [sys.executable, str(script), *(job_args or [])],
                env=child_env,
                cwd=str(Path.cwd()),
                check=False,
            )
            if completed.returncode != 0:
                raise RuntimeError(
                    f"Spark job script exited with code {completed.returncode}"
                )
        except BaseException:
            try:
                monitor.finalize()
            except Exception as exc:  # noqa: BLE001
                print(
                    f"KUBERNETES_SPARK_METRICS_FINALIZE_SKIPPED job={job_name}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
            raise
        raw = monitor.finalize()
    finally:
        monitor.stop()
    elapsed_ms = (time.monotonic() - started) * 1000.0
    print(
        f"KUBERNETES_SPARK_OK job={job_name} metrics_bytes={len(raw.encode('utf-8'))} "
        f"elapsed_ms={elapsed_ms:.1f}",
        flush=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        return run_kubernetes_spark_job(args)
    except Exception as exc:  # noqa: BLE001
        print(
            f"KUBERNETES_SPARK_ERROR {type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        traceback.print_exc()
        return 1


__all__ = [
    "MAX_METRICS_BYTES",
    "KubernetesArtifactUploadError",
    "build_metrics_configmap_body",
    "main",
    "run_kubernetes_spark_job",
    "upload_metrics_artifact",
    "upload_metrics_from_env",
    "validate_metrics_json_text",
    "verify_job_script",
]


if __name__ == "__main__":
    raise SystemExit(main())
