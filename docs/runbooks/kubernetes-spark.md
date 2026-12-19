# Kubernetes Remote Spark Backend Runbook

This runbook covers the Kubernetes `RemoteSparkBackend` and the namespace-scoped kind live
gate shipped in v0.3.1: building the runtime image, applying least-privilege RBAC,
configuring trusted pod specs, driving the `RemoteSparkShadowBackend` lifecycle, collecting
Spark artifacts without `pods/exec`, and running or troubleshooting the GitHub Actions kind
job.

The implementation lives in
[kubernetes_spark.py](../../src/adapters/kubernetes_spark.py),
[kubernetes_spark_runner.py](../../src/adapters/kubernetes_spark_runner.py), and the shared
lifecycle in [remote_spark.py](../../src/adapters/remote_spark.py). The kind gate is
[kind_kubernetes_spark_e2e.py](../../tests/kind_kubernetes_spark_e2e.py); fake Kubernetes API
coverage is in [test_kubernetes_spark.py](../../tests/test_kubernetes_spark.py). See
[ADR-0008](../adr/0008-remote-spark-backends.md) for the remote Spark boundary, lifecycle,
and cleanup semantics, and the [v0.3.1 release notes](../releases/v0.3.1.md) for release
gates.

## Setup

Prerequisites: Linux/WSL or a GitHub Actions runner with Python 3.12, `uv`, Docker,
`kubectl`, and `kind` (tested with v0.33.0). Run commands from the repository root.

1. Sync dependencies: `uv sync --locked --python 3.12`.
2. Build the runtime image: `docker build --tag dataops-harness:0.3.1 .`.
3. Apply the namespace-scoped RBAC manifest: `kubectl apply -f deploy/k8s/spark-rbac.yaml`.
4. Configure trusted pod settings with `KubernetesSparkPodConfig`. Supply the operator-owned
   image, runner ServiceAccount, working directory, read-only source mounts, and writable
   emptyDir mounts required by the target repository; the kind fixture under
   `deploy/k8s/kind/kubernetes-spark-fixture` is a complete example.
5. Wire `KubernetesSparkBackend` into `RemoteSparkShadowBackend` and pass it to
   `ShadowOverlayVerifier`:

   ```python
   from src.adapters.kubernetes_spark import (
       KubernetesSparkBackend,
       KubernetesSparkPodConfig,
   )
   from src.adapters.remote_spark import RemoteSparkShadowBackend
   from src.core.shadow_verifier import ShadowOverlayVerifier

   transport = KubernetesSparkBackend(
       namespace="dataops-spark",
       spec=KubernetesSparkPodConfig(image="dataops-harness:0.3.1"),
   )
   backend = RemoteSparkShadowBackend(project, transport=transport)
   verifier = ShadowOverlayVerifier(
       project.repo_root,
       runs_dir,
       project=project,
       backend=backend,
   )
   ```

## What the backend does

- `KubernetesSparkBackend` implements the `RemoteSparkBackend` protocol from B1:
  `submit`, `poll`, `fetch_logs`, `fetch_metrics`, `cancel`, and `teardown`.
- The Job name is deterministic from `run_id` and the canonical payload hash
  (`remote_spark_job_name`). Submitting the same payload again returns the same handle without
  creating a second Job. An existing Job with the same name but a different payload hash, run ID,
  script hash, or management annotation fails closed as a collision instead of being overwritten.
- If `kubectl create` returns a non-zero status, times out, or returns an unparseable response
  after the API server may already have accepted the Job, `submit` reads the deterministic Job
  name back with a short bounded retry, verifies the managed, payload, run, and script
  annotations, and adopts that handle. If no matching Job exists, the original create failure is
  raised; foreign Jobs are never adopted or deleted.
- All Kubernetes I/O goes through the narrow `KubectlTransport.run(argv, input_text, timeout)`
  boundary. `SubprocessKubectlTransport` bounds every `kubectl` invocation with a hard timeout;
  every command includes `--namespace <namespace>`. There is no cluster-wide call, no `pods/exec`,
  and no shell interpolation of request fields (argv lists only, manifests go over stdin).
- The Job runs one Spark action in a real Pod (`python -m src.adapters.kubernetes_spark_runner`)
  using the operator-configured image and command. Request metadata never sets the image,
  command, service account, volumes, security context, or namespace; it contributes only to the
  payload identity hash.
- Pods run as UID/GID `10001` with `runAsNonRoot: true`, `allowPrivilegeEscalation: false`,
  `readOnlyRootFilesystem: true`, all capabilities dropped, and the `RuntimeDefault` seccomp
  profile. The container root filesystem is read-only; writable paths are the `/tmp` emptyDir
  (metrics and Spark scratch) and any trusted emptyDir mounts such as `/work/output`. Input data
  is mounted read-only from ConfigMaps. `restartPolicy` is `Never`, `backoffLimit` is `0`, and
  `activeDeadlineSeconds` is `ceil(timeout_seconds + active_deadline_grace_seconds)`.

## Namespace-scoped RBAC

Apply [spark-rbac.yaml](../../deploy/k8s/spark-rbac.yaml). It creates namespace `dataops-spark`,
two ServiceAccounts, and only namespace-scoped `Role`/`RoleBinding` resources:

| ServiceAccount | Role verbs |
| --- | --- |
| `dataops-harness-spark-controller` | `batch/jobs`: `create`, `get`, `delete`; core `pods`: `get`, `list`, `delete`; core `pods/log`: `get`; core `configmaps`: `get`, `delete` |
| `dataops-harness-spark-runner` | core `configmaps`: `create`, `get`, `update` |

The controller ServiceAccount sets `automountServiceAccountToken: false`; local operators mint a
short-lived token per session (`kubectl create token dataops-harness-spark-controller`). The
runner ServiceAccount mounts its token so the runner can upload the metrics ConfigMap through the
Kubernetes REST API. There are no `ClusterRole`, `ClusterRoleBinding`, `pods/exec`, Secrets, or
cross-namespace permissions. The kind gate asserts the manifest shape and verifies both positive
and negative permissions live with `kubectl auth can-i --as`.

## Trusted pod configuration

Configure pods with `KubernetesSparkPodConfig` (extra fields are rejected, and the spec is
frozen):

- `image`, `image_pull_policy`, `container_name`, `command`, `service_account_name`, optional
  `working_dir`, `metrics_path` (must be under `/tmp/`), and resource requests/limits.
- `volumes`: `KubernetesVolumeMountConfig` entries that are either read-only ConfigMap mounts or
  emptyDir mounts. Mounts default to `read_only: true`; set `read_only=False` explicitly on an
  emptyDir the Spark script must write to. Mount paths must be absolute, must not overlap each
  other or `/tmp`, and must not be `/`. Host paths are not representable.
- `env`: extra environment variables. Names reserved for the backend and runner are rejected so
  callers cannot spoof identity, namespace, metrics path, or artifact destination.
- `run_as_user` (default `10001`), `termination_grace_period_seconds` (0-300), and
  `active_deadline_grace_seconds` on the backend (default `30`).

The live kind fixture config mounts the repository fixture ConfigMap at `/work/source`,
a writable emptyDir at `/work/output` (`read_only=False`), sets `working_dir: /work/source`,
`PYTHONPATH: /app`, and `HOME=/tmp`.

## Artifact mechanism (no `pods/exec`)

- **Raw Pod logs**: `fetch_logs` calls `kubectl logs <pod> -c <container>` for each owned Pod
  (label `dataops-harness/remote-spark-job=<job_name>`). The subprocess transport disables
  universal-newline translation so CRLF line endings remain intact. `cancel` captures logs
  before issuing the Job delete and caches them for the subsequent `fetch_logs`.
- **`spark_metrics.json`**: the runner executes the configured Spark script, verifies the job
  path stays inside the container working directory, and optionally verifies `script_sha256`.
  After the script finishes, it requires the metrics file at `REMOTE_SPARK_METRICS_PATH`
  (default `/tmp/remote-spark/spark_metrics.json`), validates that it is a JSON object under
  900,000 bytes, and preserves the exact raw UTF-8 bytes, including CRLF line endings, without
  universal-newline normalization.
- **Upload**: an in-flight monitor uploads valid metrics while the script is still running, so
  cancel and timeout paths still have evidence. The monitor passes the exact validated content
  directly to the uploader rather than re-reading the file, and deduplicates only against the
  last successfully uploaded content, so `finalize()` re-uploads whenever the script's final
  file differs from the current remote value, including when metrics cycle `A -> B -> A`. Any
  upload failure invalidates the last-uploaded marker so retries and `finalize()` resend the
  authoritative content even when a response was lost after server-side apply. If the
  script raises after writing valid metrics, the runner performs a best-effort finalize/upload
  before re-raising the original script error; missing or invalid metrics never mask that error.
  The runner POSTs a per-Job ConfigMap `<job_name>-metrics` through the Kubernetes REST API
  (`/api/v1/namespaces/<ns>/configmaps`) using its ServiceAccount token and CA. On `409 Conflict`
  it GETs the existing ConfigMap, verifies the `dataops-harness/remote-spark-job` label, payload
  hash, and owning Job UID, and PUTs with the current `resourceVersion`. The ConfigMap stores the
  exact raw JSON text under `data: {spark_metrics.json: "..."}` and is validated again on fetch.
- **Lifecycle files**: terminal runs write `runs/<run_id>/remote_spark/<job_name>.log`,
  `<job_name>.metrics.json`, and `<job_name>.json` evidence. The `.metrics.json` file receives
  the exact raw bytes from the metrics ConfigMap when the transport exposes raw metrics (the
  Kubernetes backend does), rather than a re-serialized dictionary; transports without raw
  metrics fall back to canonical JSON. Lifecycle log artifacts are written as UTF-8 bytes so
  line endings are preserved on every platform, and the Kubernetes backend captures parsed and
  raw metrics from the same ConfigMap read so a transient second lookup cannot drop evidence.
  Cancellation through `cancel_run` writes the same log/metrics paths plus
  `runs/<run_id>/remote_spark/cancellations.json`.

Metrics larger than the ConfigMap headroom (1 MiB total, capped at 900,000 bytes for the JSON
value) fail closed; use small summaries in `spark_metrics.json` and keep large data in tables.

## Lifecycle, cancel, and timeout ordering

- Normal completion: poll until terminal, then `fetch_logs`, `fetch_metrics`, and `teardown`
  (recorded in that order in run evidence).
- Explicit cancel and timeout: `RemoteSparkShadowBackend.cancel_run` and the timeout branch in
  `_run_remote_job` both order operations as `cancel -> fetch_logs -> fetch_metrics -> teardown`.
  `KubernetesSparkBackend.cancel` deletes only the Job (background cascade, non-blocking) so the
  metrics ConfigMap remains readable until teardown; logs are cached from before deletion.
- `teardown` requests foreground deletion of the Job and polls until it disappears. It deletes
  leftover Pods whose owner UID matches the Job and the matching metrics ConfigMap. If a
  same-name Job was replaced (different UID), the replacement Job and its configmaps are left
  untouched, while the stale run's own Pods and ConfigMap are still deleted. Every deletion
  carries the resource UID as a precondition. Cleanup steps run independently so one failure
  does not skip the others, and all failures are aggregated. The backend verifies all three
  resources are absent and raises `RemoteSparkTransportError` on leftovers. Cancel logs, raw
  metrics, and the cancelled marker are cleared only after teardown succeeds, so a failed
  teardown can be retried without losing the captured evidence. If a partial teardown already
  removed the metrics ConfigMap, `fetch_metrics` parses the cached exact raw metrics for the
  same Job UID. A present but missing, corrupt, or foreign ConfigMap still fails closed, and a
  transient lookup error preserves the cached raw metrics for a later retry. The
  kind gate retries/asserts cleanup independently as the admin user.

## Build and load the image

The v0.3.1 image tag is `dataops-harness:0.3.1`.

```bash
docker build --tag dataops-harness:0.3.1 .
kind create cluster --name dataops-kubernetes-spark
kind load docker-image dataops-harness:0.3.1 --name dataops-kubernetes-spark
```

The gate requires `kind` (tested with v0.33.0), `kubectl`, `docker`, and `uv` on `PATH`. It
fails if the exact runtime image is not preloaded on every kind node (checked with
`crictl images` and a `ctr -n k8s.io images ls` fallback).

## Run the kind live gate

```bash
uv run python tests/kind_kubernetes_spark_e2e.py \
  --cluster dataops-kubernetes-spark \
  --image dataops-harness:0.3.1 \
  --rbac-manifest deploy/k8s/spark-rbac.yaml \
  --fixture-dir deploy/k8s/kind/kubernetes-spark-fixture \
  --artifact-dir "$PWD/.kind-kubernetes-spark-evidence" \
  --evidence-file "$PWD/.kind-kubernetes-spark-evidence/evidence.json"
```

What the gate independently exercises:

- Applies the real RBAC manifest, runs live `kubectl auth can-i` checks for both ServiceAccounts
  (including negative checks for cross-namespace, cluster-scoped, and `pods/exec` permissions),
  mints a restricted controller kubeconfig, and verifies effective permissions through it.
- Runs three real lifecycle scenarios with actual Kubernetes Jobs and a real PySpark workload
  (CSV read, SQL `GROUP BY region`, parquet write): `success`, `explicit_cancel`, and `timeout`.
  Expected workload output is validated from raw Pod logs and exact `spark_metrics.json`
  content: 8 input rows, 3 regions, and total `15850` amount cents, with markers for the Spark
  action, parquet write, metrics readiness, and holding state. The gate also asserts that each
  lifecycle `<job_name>.metrics.json` (or cancellation `metrics_path`) contains those exact
  ConfigMap bytes rather than re-serialized JSON.
- Verifies same-payload idempotent resubmission, cancel/timeout ordering
  (`cancel -> fetch_logs -> fetch_metrics -> teardown`), that a running Pod with the holding
  marker and uploaded metrics existed before cancel or timeout, and that the Job, owned Pods,
  and metrics ConfigMap are absent afterwards via both the lifecycle transport and the admin
  client.
- Measures `submit -> Pod Running` and `cleanup request -> Job/Pods absent`. Each target is
  under 30 seconds; each hard-fails above 60 seconds. The measured baseline is written into the
  evidence JSON and validated against the scenario measurements.
- Sanitizes all evidence and diagnostics (Bearer tokens, authorization lines, secret-like
  key/value pairs), checks that the runtime ServiceAccount token never appears on disk, and
  writes scenario log/metrics/evidence artifacts under `--artifact-dir`.

Useful flags: `--timeout-seconds` (default `75`, the timeout-scenario lifecycle deadline),
`--success-timeout-seconds` (default `120`), `--cancel-ready-timeout-seconds` (default `90`),
`--hold-seconds` (default `240`; must exceed `--timeout-seconds` so timeout and explicit cancel
hit a running, holding Pod), and `--poll-interval-seconds` (default `0.25`).

On failure the gate writes failure diagnostics to the artifact directory, performs an
emergency label-scoped cleanup (`dataops-harness` + `remote-spark` in the target namespace),
deletes the source ConfigMap, and still writes evidence with `status: "failed"`.

## GitHub Actions kind live gate

The `kind-kubernetes-spark` job in [.github/workflows/ci.yml](../../.github/workflows/ci.yml)
follows the `kind-approval` conventions:

1. Builds `dataops-harness:0.3.1`.
2. Creates the `dataops-kubernetes-spark` kind cluster (`helm/kind-action@v1.15.2`, kind
   `v0.33.0`, 120s wait) and loads the image into kind.
3. Runs `tests/kind_kubernetes_spark_e2e.py` with artifacts and evidence under `$RUNNER_TEMP`.
4. On failure, collects `kubectl` namespaces, Jobs, Pods, events, owned resource descriptions,
   Pod logs, and ConfigMaps.
5. Always uploads the sanitized evidence JSON and artifact directory, even when the gate fails.

The job does not weaken or replace any existing `verify`, `ablation`, or `kind-approval` job.

## Troubleshooting

| Symptom | Likely cause | Action |
| --- | --- | --- |
| Gate fails with `kind cluster ... returned no nodes` or command not found | `kind` is not on `PATH` or the cluster name is wrong. | Install kind v0.33.0, confirm `kind get clusters`, and pass `--cluster`. |
| Gate fails `not preloaded on kind nodes` | Image tag differs or `kind load docker-image` was skipped after a rebuild. | Rebuild `dataops-harness:0.3.1`, run `kind load docker-image dataops-harness:0.3.1 --name <cluster>`, and rerun. A `Never` pull policy fails closed. |
| `kubectl auth can-i` check fails | RBAC manifest was edited, applied to another namespace, or a ClusterRole was added. | Re-apply `deploy/k8s/spark-rbac.yaml`; keep rules equal to the least-privilege expectations in the table above and namespace `dataops-spark`. |
| Pod stays `Pending` | Namespace/service account missing, resource requests exceed kind node capacity, or image tag not loaded. | Run `kubectl -n dataops-spark describe pod -l dataops-harness/remote-spark-job`; check ServiceAccount, events, and image preload. |
| Pod exits before the action (`KUBERNETES_SPARK_ERROR`) | Script hash mismatch, job path escaped the working directory, Spark/JVM failure, or read-only path used for writes. | Read `kubectl -n dataops-spark logs <pod> -c spark`; keep script relative to the mounted ConfigMap, keep writes under `/tmp` or an emptyDir, and verify `script_sha256`. |
| `KubernetesArtifactUploadError` in Pod logs | Runner ServiceAccount lacks `configmaps` `create/get/update`, `REMOTE_SPARK_*` env missing, or metrics JSON invalid/oversized. | Check runner RoleBinding and namespace, confirm the script writes `REMOTE_SPARK_METRICS_PATH` as a JSON object, and keep it under 900,000 bytes. |
| Gate fails `Spark metrics ConfigMap ... was not produced` | Script did not finish the Spark action before cancel/timeout, or upload failed. | Inspect the captured Pod logs and diagnostic ConfigMap dump; increase `--hold-seconds` only if the action legitimately needs longer, and keep `--cancel-ready-timeout-seconds` above Spark startup + action time. |
| Gate fails `belongs to a different Job payload` | Stale ConfigMap from another payload with the same name, or an external editor changed labels/annotations. | Delete the stale `<job_name>-metrics` ConfigMap in `dataops-spark` and rerun; do not reuse a Job name for a different payload. |
| Submit reports `recovery identity check failed` or a create timeout | The API server accepted a Job but the client lost the response, or a same-name Job has conflicting annotations. | Inspect `kubectl -n dataops-spark get job <job_name> -o yaml`; a matching Job is adopted safely, while a conflicting Job must be investigated before retrying. |
| Cancel/timeout reports `Pods ... remain after teardown` or `Job ... still present` | Pod termination stuck on node, foreground delete timed out, or `pods delete` denied. | Verify controller RBAC `jobs delete` and `pods delete`, check `kubectl -n dataops-spark get pod -l dataops-harness/remote-spark-job`, and confirm kind nodes are healthy. Teardown intentionally fails closed. |
| Latency exceeds 30s target or 60s hard limit | Cold image/node, Spark startup contention, or slow cleanup. | Re-run on a healthy runner, check node CPU/memory and events. Above 60s is a hard gate failure; investigate rather than relaxing thresholds. |
| `fcntl` tests skipped on Windows | B1 lifecycle tests that use POSIX file locking are skipped on Windows. | Run the Linux suite in WSL, Docker, or GitHub Actions; local Windows unit runs still cover the fake Kubernetes API and gate helpers. |

## Security notes

- Keep cluster credentials out of request metadata, evidence, and logs. The gate uses an
  ephemeral token minted with `kubectl create token` and validates that it never reaches an
  artifact file.
- Treat the pod image, command, ServiceAccount, and volume specs as trusted operator
  configuration. Never feed request-controlled `metadata` into a Job manifest.
- Do not add `pods/exec`, `hostPath`, privileged containers, or cluster-wide RBAC to make
  artifact transfer easier; the per-Job ConfigMap and `kubectl logs` path already covers logs and
  metrics.
- Clean up `dataops-spark` resources (Jobs, owned Pods, `<job_name>-metrics` ConfigMaps) and
  delete the kind cluster after local verification.
