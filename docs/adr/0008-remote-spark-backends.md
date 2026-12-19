---
status: accepted
---

# Remote Spark Backends: Protocol, Kubernetes Jobs, and Namespace-Scoped Cleanup

DataOps-Harness v0.3.1 adds remote execution for Spark shadow verification behind the existing `ShadowBackend` and `ShadowOverlayVerifier` seams. `RemoteSparkBackend` defines a provider-neutral lifecycle, `RemoteSparkShadowBackend` drives that lifecycle for a Run, and `KubernetesSparkBackend` is the first provider. A remote Spark job runs one isolated Spark action as a namespace-scoped Kubernetes Job and returns Pod logs plus the exact bytes of `spark_metrics.json` without cluster-wide credentials or `pods/exec`.

## Remote Spark Boundary

The protocol separates orchestration from provider-specific compute:

- **Lifecycle contract.** `RemoteSparkBackend` exposes `submit(request)`, `poll(handle)`, `fetch_logs(handle)`, `fetch_metrics(handle)`, `cancel(handle, reason=...)`, and `teardown(handle)`. `RemoteSparkJobState` covers `pending`, `running`, `succeeded`, `failed`, `cancelled`, and `timed_out`; cancellation and timeout are terminal outcomes that still require artifact collection and cleanup.
- **Deterministic identity.** `RemoteSparkJobRequest` binds `run_id`, normalized `job_path`, `script_sha256`, arguments, input/output directories, timeout, metadata, and name prefix into a canonical payload hash. `remote_spark_job_name` derives a lowercase, DNS-label-safe name of at most 63 characters from the prefix, sanitized `run_id`, and a 12-hex-character payload hash (`dsh-<run>-<hash>`). Retrying the same request targets the same Job identity, while a same-name request with different payload data fails closed as a collision.
- **Run integration.** `RemoteSparkShadowBackend` implements `ShadowBackend` (`prepare_shadow`, `execute_subset`, `diff_against_prod`, `teardown`) and can be passed directly to `ShadowOverlayVerifier`. It builds isolated requests only for affected Spark jobs, honors lineage-derived upstream silver reads, applies the existing `DefaultIntegrityOracle`, and maps remote failures, timeouts, cancelled jobs, and transport errors into `ShadowExecutionResult` failure reasons. Terminal runs write `runs/<run_id>/remote_spark/<job_name>.log`, `<job_name>.metrics.json`, and `<job_name>.json`; explicit cancellation also records `cancellations.json`.
- **Security boundary.** Request metadata contributes only to payload identity and evidence; it can never set the Pod image, command, ServiceAccount, volumes, security context, or namespace. The operator supplies a frozen `KubernetesSparkPodConfig` and a transport with credentials. Kubernetes access goes through `KubectlTransport.run(argv, input_text, timeout)`, with namespace-scoped argv lists and Job manifests sent on stdin. There is no shell interpolation and no `pods/exec`.
- **Provider neutrality.** The protocol models and lifecycle are independent of Kubernetes so future providers can reuse the same submit, poll, logs, metrics, cancel, and teardown contract. `FakeRemoteSparkBackend` provides deterministic failure, timeout, cancel, and teardown behavior for protocol tests and the 100-cycle performance probe.

## Kubernetes Job Lifecycle

`KubernetesSparkBackend` translates the protocol into namespace-scoped Kubernetes resources:

1. **Trusted Job manifest.** The manifest uses the deterministic Job name and carries immutable labels and annotations for management (`dataops-harness/remote-spark-managed`), payload hash, Run ID, script hash, Job path, and owned-resource discovery. The container runs as non-root UID/GID `10001` with `runAsNonRoot: true`, `allowPrivilegeEscalation: false`, `readOnlyRootFilesystem: true`, all capabilities dropped, and the `RuntimeDefault` seccomp profile. Only `/tmp` and explicitly configured emptyDir mounts are writable; ConfigMap mounts are read-only and host paths are not representable. `restartPolicy` is `Never`, `backoffLimit` is `0`, and `activeDeadlineSeconds` is `ceil(timeout_seconds + active_deadline_grace_seconds)`.
2. **Idempotent submission and recovery.** Submitting a payload creates the Job through the namespace-scoped transport. If the deterministic name already exists, the backend verifies the management annotation, payload hash, Run ID, and script hash before adopting the handle; any mismatch fails closed without overwriting a foreign or conflicting Job. If `kubectl create` returns a non-zero status, times out, or returns an unparseable response after the API server may have accepted the manifest, `submit` performs bounded identity-verified lookup attempts (3 by default) on the deterministic name and adopts only a matching Job.
3. **Polling and status.** `poll` reads the Job and owned Pods, maps pending/running/succeeded/failed states, Pod exit codes, and Job duration, and raises a transport error when the Job disappears unexpectedly. The job handle carries the Kubernetes Job UID as `job_id`, binding every later operation to the submitted Job rather than just its name.
4. **Logs without exec.** `fetch_logs` reads each owned Pod with `kubectl logs <pod> -c <container>` (the `pods/log` subresource). The subprocess transport preserves stdout/stderr bytes and CRLF line endings. `cancel` captures and caches logs before requesting Job deletion so the subsequent `fetch_logs` call still returns evidence.
5. **Exact metrics artifacts.** The Pod runs `python -m src.adapters.kubernetes_spark_runner`, which verifies the script path stays inside the configured working directory, optionally checks `script_sha256`, executes the Spark action, and reads `spark_metrics.json` from `REMOTE_SPARK_METRICS_PATH` (default `/tmp/remote-spark/spark_metrics.json`). The runner requires a JSON object no larger than 900,000 bytes and preserves the exact raw UTF-8 bytes, including CRLF line endings. An in-flight `_MetricsArtifactMonitor` uploads valid metrics while the script is still running, passes the validated text directly to the uploader to avoid a second-read race, re-uploads when the final content changes or cycles (`A -> B -> A`), and invalidates its last-uploaded marker after ambiguous failures so `finalize()` resends authoritative content. If the script fails immediately after writing metrics, the runner performs a best-effort `finalize()` before re-raising the original error.
6. **Per-Job ConfigMap upload.** The runner posts `<job_name>-metrics` through `/api/v1/namespaces/<namespace>/configmaps` using the runner ServiceAccount token and CA, storing `data: {spark_metrics.json: "<raw>"}`. On `409 Conflict` it reads the existing ConfigMap, verifies the Job label, payload hash, and owning Job UID, and updates it with the current `resourceVersion`. Lifecycle `_resolve_metrics_artifact` reads and validates the ConfigMap once, caching parsed metrics and exact raw text together so a second transient fetch cannot discard evidence. A missing, corrupt, or foreign ConfigMap fails closed; the exact raw string is written to lifecycle `.metrics.json` files rather than being re-serialized.
7. **Cancel and timeout ordering.** Normal completion orders `fetch_logs -> fetch_metrics -> teardown` after the terminal poll. Explicit cancel and lifecycle timeout order `cancel -> fetch_logs -> fetch_metrics -> teardown`. `cancel` deletes only the Job using background cascade after caching logs so the metrics ConfigMap remains readable for artifact collection; timeout passes through the same evidence-preserving path before teardown.

## Cleanup Semantics

Kubernetes cleanup is ownership-based, idempotent, bounded, and fail-closed:

- **UID ownership.** Every handle binds the Job UID. Deletes send `DeleteOptions.preconditions.uid` for the resource UID. Before deleting a Job, the backend re-reads the deterministic name and skips deletion when the UID belongs to a replacement Job. Pod cleanup selects only Pods whose ownerReference UID matches the handle and enforces a Pod count cap. Metrics ConfigMap ownership requires the Job UID annotation, Job label, payload hash, and Run identity; a replacement Job's ConfigMap is preserved.
- **Ordered, independent steps.** `teardown` requests foreground deletion of the owned Job and polls with a bounded timeout (no blocking watches or `--wait`), deletes leftover owned Pods and waits for their disappearance, then deletes the owned metrics ConfigMap. Each step runs even if an earlier step fails, all errors are aggregated, and `NotFound` is treated as already clean. Remaining Jobs, Pods, or ConfigMaps raise `RemoteSparkTransportError` so the gate cannot report success with leaked resources.
- **Evidence-preserving retries.** A failed teardown does not clear the cancel log cache, raw metrics cache, or cancelled marker. Retrying `cancel_run` can reuse cached exact raw metrics when a partial teardown already removed the ConfigMap; a present but missing, corrupt, or foreign ConfigMap still fails closed, while a transient lookup error preserves the cached raw value for retry. Caches and cancelled state are cleared only after teardown completes successfully.
- **Run-level teardown.** `RemoteSparkShadowBackend.teardown` invokes `cancel_run`, tears down all remaining handles for the Run even when individual cleanup attempts fail, records failures under `remote_spark_teardown_errors`, and removes the shadow workspace copy after cleanup attempts.

## RBAC and Security Boundary

`deploy/k8s/spark-rbac.yaml` creates the `dataops-spark` namespace, two ServiceAccounts, and namespace-scoped `Role`/`RoleBinding` grants only:

| ServiceAccount | Namespace-scoped permissions |
| --- | --- |
| `dataops-harness-spark-controller` | `batch/jobs`: `create`, `get`, `delete`; core `pods`: `get`, `list`, `delete`; core `pods/log`: `get`; core `configmaps`: `get`, `delete` |
| `dataops-harness-spark-runner` | core `configmaps`: `create`, `get`, `update` |

The controller ServiceAccount sets `automountServiceAccountToken: false`; operators mint a short-lived token per session. The runner ServiceAccount mounts its token so the in-Pod runner can upload the metrics ConfigMap through the Kubernetes REST API. There are no `ClusterRole` or `ClusterRoleBinding` objects, no cluster-scoped queries, no access to Secrets, and no `pods/exec`. The kind gate validates both the manifest shape and live permissions with positive and negative `kubectl auth can-i --as` checks, including cross-namespace and cluster-scoped denials. Evidence and diagnostics redact Bearer tokens, authorization headers, and secret-like values, and the gate verifies the runtime token never reaches disk.

## Kind Live Gate and Performance

`tests/kind_kubernetes_spark_e2e.py` and the GitHub Actions job `kind-kubernetes-spark` exercise real Kubernetes Jobs and a real PySpark workload (CSV read, SQL `GROUP BY region`, parquet write) in three scenarios: `success`, `explicit_cancel`, and `timeout`. The gate validates RBAC, expected workload output (8 rows, 3 regions, 15850 amount cents), Pod log markers, exact raw `spark_metrics.json` bytes, capture ordering, and absence of Jobs, owned Pods, and metrics ConfigMaps after teardown. Submit-to-running and cleanup-to-absent each have a 30-second target and hard-fail above 60 seconds; measured baselines are recorded in `kind-kubernetes-spark-evidence.json`. The B1 fake-transport probe runs 100 submit/poll cycles in under 2 seconds.

## Alternatives Considered

- **`pods/exec` or direct Spark driver access from the harness.** Rejected because it requires cluster credentials and exec permissions in the controller and expands the attack surface. Namespace-scoped Jobs, `pods/log`, and a per-Job ConfigMap achieve artifact transfer with least-privilege RBAC.
- **Cluster-wide RBAC or a shared admin kubeconfig.** Rejected because a remote Spark run never needs cross-namespace or cluster-scoped resources. Namespace Roles plus a controller token with `automountServiceAccountToken: false` keep the blast radius inside `dataops-spark`.
- **Random or caller-supplied Job names.** Rejected because lost create responses and retries would leak duplicate Jobs or enable collisions. Deterministic names plus identity annotations make retry recovery safe and let conflicting payloads fail closed.
- **Name-only cleanup.** Rejected because deleting a same-name replacement Job or its ConfigMap could destroy another run's resources. UID preconditions, UID re-reads, ownerReference matching, and ConfigMap ownership annotations prevent collateral deletion.
- **Re-serializing metrics JSON in the lifecycle.** Rejected because canonicalization changes whitespace and line endings, breaking exact evidence bytes. The ConfigMap and lifecycle artifacts preserve raw UTF-8 text; logs are also written as bytes.
- **Blocking `kubectl delete --wait` or watch-based teardown.** Rejected because a hanging node or API stream can stall cleanup indefinitely. Bounded polling with hard timeouts keeps teardown observable and fail-closed.
- **Provider-specific logic inside `ShadowOverlayVerifier`.** Rejected so future remote Spark providers can implement the same protocol without changing the core verifier or Promotion path.

## Consequences

- Remote Spark execution requires an operator-built image with the runner, a configured `KubernetesSparkPodConfig`, and the namespace-scoped RBAC manifest. Kind and `kubectl` remain required for live verification; unit coverage uses the fake Kubernetes API.
- Metrics travel through a ConfigMap and are capped at 900,000 bytes for the JSON object, so `spark_metrics.json` is intentionally a compact summary rather than large data.
- Cleanup fails closed when ownership cannot be proven. Operators must investigate leftover resources instead of relaxing RBAC, switching to name-only deletion, or adding `pods/exec`.
- Changes to `remote_spark.py`, `kubernetes_spark.py`, or `kubernetes_spark_runner.py` are part of the formal skill drift watch and must update the sync marker and verification guidance.
- The approval plane, formal model counts, and `kind-approval` flow remain unchanged in v0.3.1; remote Spark adds a separate provider layer behind the existing ShadowBackend seam.
