# Feishu Approval Cards Runbook

This runbook covers the Feishu approval plane exposed by `dataops-harness serve`: creating and
configuring a Feishu custom app, exposing the callback URL from GitHub Codespaces, starting the
approval daemon, running the Codespaces live smoke, and troubleshooting card and callback
failures.

The implementation lives in [feishu_approval.py](../../src/adapters/feishu_approval.py) and
[approval_http.py](../../src/adapters/approval_http.py). The repeatable PR gate is the local
signed emulator exercised by [test_feishu_adapter.py](../../tests/test_feishu_adapter.py); no
real Feishu credentials are required in CI.

## What the approval plane does

- When a Run enters `AWAITING_APPROVAL`, the background Feishu dispatcher polls `runs/` (every
  0.25 seconds by default) and posts one Card JSON 2.0 card with **Approve** and **Reject** buttons
  to the configured chat. `runs/<run_id>/feishu_notification.json` remembers the last card sent
  for that Run state so polling never sends duplicates. If the card action window expires while the
  Run is still `AWAITING_APPROVAL`, the dispatcher posts a fresh card with new signed actions and
  updates the marker.
- `dataops-harness serve` exposes these routes:
  - `GET /healthz`: liveness probe returning `{"status": "ok"}`.
  - `POST /feishu/events`: Feishu URL verification and event callbacks.
  - `POST /feishu/card`: Feishu card action callbacks.
  - `POST /approvals/{run_id}/decision`: generic signed decision-token callback.
- Both Feishu routes accept URL verification challenges and `card.action.trigger` payloads. The
  console mapping below is recommended, but either Feishu route can be used for either callback.
- Inbound Feishu callbacks support plaintext and AES-256-CBC encrypted payloads, SHA-256 request
  signature verification, and verification-token checks. When signature headers are present, the
  signature is verified over the raw body before payload decryption or parsing; unsigned non-URL
  callbacks are rejected with `401 missing_signature_headers`. Button values are signed with
  HMAC-SHA256 using `DATAOPS_HARNESS_APPROVAL_SECRET` and bind the Run, incident, approval packet
  hash, decision, nonce, issue time, and expiry time.
- An accepted click is translated into a signed approval decision token and applied through the
  existing idempotent decision path. Duplicate and late deliveries therefore cannot apply a
  decision twice.
- Callback attempts and outcomes are appended to `runs/feishu_callbacks.jsonl`. Applied decisions
  are recorded in `runs/<run_id>/approval_decisions.jsonl` with `channel: "feishu"`, actor, nonce,
  packet hash, and timestamp. Audit records never include raw request bodies or secret values.

## Prerequisites

- A Feishu account that can create a custom app in the Feishu Open Platform
  (`https://open.feishu.cn/app`) and publish it for the tenant.
- A Feishu group chat for approval notifications and a custom bot app that can send messages to
  that chat.
- A public HTTPS URL that forwards to the approval daemon. For Codespaces, use a temporary public
  forwarded port as described below.
- For the live smoke only: real Feishu app credentials supplied through environment variables or
  Codespaces secrets. Never commit them to the repository.

## Feishu app setup

1. Open `https://open.feishu.cn/app`, create a custom app (自建应用), and record the **App ID** and
   **App Secret**.
2. Add the **Bot** capability (机器人) to the app.
3. Under permissions, grant the bot permission to send messages as the bot, for example
   `im:message:send_as_bot`, and publish a version of the app. Have a tenant admin approve the
   published version if required.
4. Add the bot to the target approval chat. Obtain that group's `chat_id` (`oc_...`) from the
   Feishu Open Platform API Explorer or chat management API, and record it for
   `FEISHU_APPROVAL_CHAT_ID`.
5. Under **Events & Callbacks** (事件与回调), enable encryption and record the **Encrypt Key**
   (`FEISHU_ENCRYPT_KEY`) and **Verification Token** (`FEISHU_VERIFICATION_TOKEN`).
6. Subscribe to the card action event `card.action.trigger`.
7. Configure the callback URLs while the daemon is running with matching values:
   - Event subscription / URL verification URL: `https://<public-host>/feishu/events`
   - Card action callback URL: `https://<public-host>/feishu/card`

   Saving the URL makes Feishu send a `url_verification` challenge. The daemon validates the
   verification token (and request signature when present), decrypts the payload when encryption
   is enabled, and returns `{"challenge": "<value>"}`. If the daemon is not running or the token
   or encrypt key does not match, URL verification fails.

## Environment variables

Set these variables in the daemon process. Use high-entropy generated secrets and never paste
them into issues, PRs, shell history files, or committed configuration.

| Variable | Required | Purpose |
| --- | --- | --- |
| `DATAOPS_HARNESS_APPROVAL_SECRET` | Yes | Signs and verifies approval decision tokens and card button actions. Rotating it invalidates existing cards and pending tokens. |
| `FEISHU_APP_ID` | Yes | Feishu custom app identifier. |
| `FEISHU_APP_SECRET` | Yes | Feishu custom app secret (secret value). |
| `FEISHU_VERIFICATION_TOKEN` | Yes | Feishu callback verification token (secret value). |
| `FEISHU_ENCRYPT_KEY` | Yes | Feishu callback encryption key and request-signature key (secret value). |
| `FEISHU_APPROVAL_CHAT_ID` | Yes | Target group chat ID (`oc_...`) that receives cards and is allowed to submit actions. |
| `FEISHU_API_BASE_URL` | No | OpenAPI base URL; defaults to `https://open.feishu.cn`. Must be `http(s)` without credentials, query, or fragment. Set to a local emulator URL only for local tests. |
| `FEISHU_APPROVAL_ACTION_TTL_SECONDS` | No | Button action lifetime in seconds; default `3600`. Must be a positive integer. |

Configuration behavior:

- If no required Feishu variable is set, `serve` runs without the Feishu integration; `/healthz`
  and `/approvals/{run_id}/decision` still work, while `/feishu/events` and `/feishu/card` return
  `503 Feishu integration is not configured`.
- If some required Feishu variables are set and others are missing, `serve` fails closed at
  startup and lists only the missing variable names. Secret values are never printed.

Example environment setup (replace every placeholder with your own values):

```bash
export DATAOPS_HARNESS_APPROVAL_SECRET="<random-high-entropy-secret>"
export FEISHU_APP_ID="cli_<app-id>"
export FEISHU_APP_SECRET="<app-secret>"
export FEISHU_VERIFICATION_TOKEN="<verification-token>"
export FEISHU_ENCRYPT_KEY="<encrypt-key>"
export FEISHU_APPROVAL_CHAT_ID="oc_<chat-id>"
# Optional overrides:
# export FEISHU_API_BASE_URL="https://open.feishu.cn"
# export FEISHU_APPROVAL_ACTION_TTL_SECONDS="3600"
```

## Start the approval daemon

From the repository root in WSL or a Codespace:

```bash
export DATAOPS_HARNESS_APPROVAL_SECRET="<random-high-entropy-secret>"
export FEISHU_APP_ID="cli_<app-id>"
export FEISHU_APP_SECRET="<app-secret>"
export FEISHU_VERIFICATION_TOKEN="<verification-token>"
export FEISHU_ENCRYPT_KEY="<encrypt-key>"
export FEISHU_APPROVAL_CHAT_ID="oc_<chat-id>"

uv run dataops-harness serve \
  --host 0.0.0.0 \
  --port 8787 \
  --workspace workspace \
  --runs-dir runs
```

- `--workspace` points to the production checkout used by Approval promotion (for example local
  replay or GitHub PR promotion).
- `--runs-dir` points to the Run checkpoint directory scanned by the dispatcher.
- The daemon starts the Feishu dispatcher automatically before serving HTTP and stops it on exit.
- Verify the local liveness probe:

```bash
curl -fsS http://127.0.0.1:8787/healthz
# {"status": "ok"}
```

## Container and Kubernetes deployment

The approval daemon ships as a single container image and a Kubernetes Deployment plus Service.
The image runs as non-root UID/GID `10001` and expects `/data/runs` and `/data/workspace` to be
writable volumes; the Kubernetes Deployment enforces a read-only root filesystem and drops all
capabilities. See
[ADR-0007](../adr/0007-approval-plane.md) for the threat model and deployment constraints.

### Docker

Build the image from the repository root:

```bash
docker build --tag dataops-harness:0.3.1 .
```

Prepare writable host directories and run the daemon with both volumes mounted. Export
`DATAOPS_HARNESS_APPROVAL_SECRET` and, when Feishu is enabled, the same `FEISHU_*` variables
listed in [Environment variables](#environment-variables). Pass them by name with `--env` so
values never appear in the Dockerfile or container arguments:

```bash
mkdir -p runs workspace
docker run --rm --name dataops-harness-approval \
  -p 8787:8787 \
  -v "$PWD/runs:/data/runs" \
  -v "$PWD/workspace:/data/workspace" \
  --env DATAOPS_HARNESS_APPROVAL_SECRET \
  --env FEISHU_APP_ID \
  --env FEISHU_APP_SECRET \
  --env FEISHU_VERIFICATION_TOKEN \
  --env FEISHU_ENCRYPT_KEY \
  --env FEISHU_APPROVAL_CHAT_ID \
  dataops-harness:0.3.1
```

If the host directories are owned by a different UID, make them writable by `10001:10001`
before starting the container. Verify the health check:

```bash
curl -fsS http://127.0.0.1:8787/healthz
# {"status": "ok"}
```

The image `CMD` already runs `dataops-harness serve --host 0.0.0.0 --port 8787 --workspace
/data/workspace --runs-dir /data/runs --policies-config /app/configs/policies.yaml`.

### Kubernetes

`deploy/k8s/daemon.yaml` defines Deployment `dataops-harness-approval` and ClusterIP Service
`dataops-harness-approval`. It intentionally does not define PersistentVolumeClaims or Secrets so
each cluster can supply its own storage class and secret management.

Prerequisites:

1. Create the Secret `dataops-harness-approval-secrets` with the variables listed under
   [Environment variables](#environment-variables). The daemon reads secret values only from the
   environment; do not add literal values to the manifest.
2. Create PersistentVolumeClaims `dataops-harness-runs` and `dataops-harness-workspace` (or let a
   cluster provisioner bind them) before applying the Deployment.
3. Optional: create ConfigMap `dataops-harness-approval-config` with key `feishu-api-base-url` to
   override `FEISHU_API_BASE_URL` (for example `http://feishu-emulator:9000` in a kind test).

Example Secret and PVC creation without committing values:

```bash
kubectl create secret generic dataops-harness-approval-secrets \
  --from-literal=DATAOPS_HARNESS_APPROVAL_SECRET="$DATAOPS_HARNESS_APPROVAL_SECRET" \
  --from-literal=FEISHU_APP_ID="$FEISHU_APP_ID" \
  --from-literal=FEISHU_APP_SECRET="$FEISHU_APP_SECRET" \
  --from-literal=FEISHU_VERIFICATION_TOKEN="$FEISHU_VERIFICATION_TOKEN" \
  --from-literal=FEISHU_ENCRYPT_KEY="$FEISHU_ENCRYPT_KEY" \
  --from-literal=FEISHU_APPROVAL_CHAT_ID="$FEISHU_APPROVAL_CHAT_ID"

kubectl apply -f - <<'EOF'
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: dataops-harness-runs
spec:
  accessModes: [ReadWriteOnce]
  resources:
    requests:
      storage: 5Gi
---
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: dataops-harness-workspace
spec:
  accessModes: [ReadWriteOnce]
  resources:
    requests:
      storage: 10Gi
EOF
```

Then apply the unmodified Deployment and Service:

```bash
kubectl apply -f deploy/k8s/daemon.yaml
kubectl rollout status deployment/dataops-harness-approval --timeout=60s
```

The Deployment runs one replica with a `Recreate` strategy because the filesystem
`FileApprovalStore`, checkpoints, and git worktrees require a single writer. Do not scale it
horizontally.

Verify health and logs through the API server:

```bash
kubectl port-forward svc/dataops-harness-approval 8787:8787
curl -fsS http://127.0.0.1:8787/healthz
kubectl logs deployment/dataops-harness-approval --tail=100
```

The readiness probe polls `GET /healthz` every second with a one-second timeout so a healthy pod
becomes ready quickly. The Service is `ClusterIP`; expose it to Feishu only through your own
ingress or tunnel, and keep the public callback window short.

### Kind CI gate

GitHub Actions job `kind-approval` in [.github/workflows/ci.yml](../../.github/workflows/ci.yml)
is the live container gate. It builds `dataops-harness:0.3.1`, loads it into a kind cluster,
creates runtime-only Secret, ConfigMap, PersistentVolume, and PersistentVolumeClaim support
objects, deploys `deploy/k8s/kind/feishu-emulator.yaml`, applies `deploy/k8s/daemon.yaml`
unmodified, requires the pod to become ready in under 10 seconds, and drives a signed encrypted
Feishu callback through the emulator to approve a real paused Run. It also verifies replay
idempotency, an unsigned callback rejection, and callback latency (`p95 < 500 ms`,
`max < 1 s`), then uploads `kind-approval-evidence.json` as the `kind-approval-evidence` artifact.

Run the same harness locally when Docker, kind, and kubectl are available:

```bash
uv run python benchmarks/reset_env.py --seed 42 --orders 6000 --users 1000
uv run python tests/kind_approval_e2e.py \
  --cluster dataops-approval \
  --image dataops-harness:0.3.1 \
  --manifest deploy/k8s/daemon.yaml \
  --emulator-manifest deploy/k8s/kind/feishu-emulator.yaml \
  --fixture-dir /tmp/dataops-kind-e2e \
  --health-timeout 10 \
  --evidence-file /tmp/kind-approval-evidence.json
```

Use `--fixture-only` to build and inspect the paused Run fixture without a cluster.

## Trigger and verify a paused Run

1. Start a Fix Mode Run that reaches `AWAITING_APPROVAL` (see the CLI workflow in
   [README.md](../../README.md)). For an isolated local workspace, the sandbox can be seeded with:

   ```bash
   uv run python benchmarks/reset_env.py --seed 42 --orders 6000 --users 1000
   ```

   Then run `dataops-harness run` with Fix Mode until the shadow verification succeeds and
   `dataops-harness status <run_id>` reports `"status": "AWAITING_APPROVAL"` and
   `"has_approval_packet": true`.
2. While the daemon is running, it detects the paused Run within one polling interval and posts one
   card to `FEISHU_APPROVAL_CHAT_ID`. The card shows the incident, Run, proposed fix, patched files,
   approval packet prefix, and action expiry, with green **Approve** and red **Reject** buttons.
3. Click **Approve**:
   - The Run transitions to `RESOLVED`; local replay or GitHub PR promotion follows the repo's
     Project Manifest.
   - `runs/<run_id>/approval_decisions.jsonl` gains exactly one record with `decision: "approve"`,
     `channel: "feishu"`, the operator identity, packet hash, and nonce.
   - The response is a success toast and updated status card; `runs/feishu_callbacks.jsonl` records
     `outcome: "applied"` and `reason: "approve_applied"`.
   - Clicking **Approve** again returns an info toast and prior outcome with
     `outcome: "replayed"`; Run state, events, commits, and decision records do not change.
4. Click **Reject** on a paused Run instead:
   - The Run transitions to `RUNNING`, `rejection_count` increases by 1, and the turn budget gains 8
     extra turns within the policies cap.
   - A decision record is appended with `decision: "reject"` and
     `reason: "Rejected via Feishu approval card."`.
   - Duplicate or late clicks replay the prior result without adding events or decisions.
5. Confirm idempotency and auditing from the Run directory:

   ```bash
   uv run dataops-harness status <run_id> --runs-dir runs
   tail -n 5 runs/<run_id>/approval_decisions.jsonl
   tail -n 10 runs/feishu_callbacks.jsonl
   ```

### Callback outcome semantics

- **Approve / Reject applied**: `200` callback response with success toast and Card JSON 2.0 status
  card; state changes exactly once.
- **Duplicate click (same nonce and binding)**: `200` info toast/card with the previously applied
  outcome; audit `replayed`. Already-applied actions replay idempotently even after their expiry.
- **Expired un-applied action**: `200` warning toast/card; no Run state change; audit `expired`.
- **Business rejection**: wrong chat, missing operator, non-button action, malformed or forged
  action value, conflicting nonce, missing Run, or Run no longer awaiting approval returns `200`
  with an error toast/card, changes no state, and audits `rejected` with a reason.
- **Protocol failure**: malformed JSON (`400 invalid_json`), bad encrypted payload
  (`400 invalid_encrypted_payload`), missing signature headers (`401 missing_signature_headers`),
  invalid signature (`401 invalid_signature`), wrong verification token
  (`401 invalid_verification_token`), or unsupported schema (`400 unsupported_schema`) returns a
  JSON error and audits `rejected`. Signed callbacks are authenticated over the raw body before
  decryption, and unsigned non-URL callbacks are rejected with `401 missing_signature_headers`.
- **Unsupported non-card event**: `200 {"msg": "ignored"}` and audit `ignored`.

### Card dispatcher state

- Only Runs whose latest checkpoint status is `AWAITING_APPROVAL` and whose approval packet is
  readable receive cards.
- The dispatcher fingerprints `run_id`, `incident_id`, approval packet hash, turn,
  `rejection_count`, chat ID, and an approval-secret fingerprint. Rejecting and re-entering
  `AWAITING_APPROVAL` changes the fingerprint and sends a fresh card for the new review round.
- `runs/<run_id>/feishu_notification.json` stores the fingerprint, message ID, chat ID, and
  expiry. It never stores raw secrets. The marker prevents duplicate cards until its action window
  expires; after expiry the dispatcher sends a fresh card with a new UUID, nonces, and signatures
  while the Run remains `AWAITING_APPROVAL`.

## Local signed emulator verification (no real credentials)

The PR gate uses a local HTTP Feishu emulator that implements tenant token issuance, interactive
card sending, and signed+encrypted callbacks. Run:

```bash
uv run pytest tests/test_feishu_adapter.py -v -s
```

This test module covers:

- Config parsing, fail-closed partial configuration, and secret redaction.
- URL verification fixtures, SHA-256 request signatures, AES-256-CBC encryption/decryption, and
  tamper rejection.
- Signed card button values and Card JSON 2.0 structure with no secret leakage.
- OpenAPI tenant-token caching, one-time refresh on invalid token, and secret redaction in API
  errors.
- Dispatcher send-once, retry after failure, fingerprint changes, background polling, and stop.
- Real paused Run Approve and Reject via signed callbacks through the CLI daemon and local
  emulator, including replay and audit assertions.
- 200 sequential signed+encrypted `/feishu/card` callbacks with a performance gate of `p95 <
  500 ms` and `max < 1 s`.

For a manual local emulator, point `FEISHU_API_BASE_URL` at the emulator's `http://127.0.0.1:<port>`
URL instead of `https://open.feishu.cn`. Production deployments should leave the default.

## GitHub Codespaces live smoke (when credentials are available)

This is the optional live release smoke. CI and local verification do not require real Feishu
credentials.

1. Open the repository in a GitHub Codespace and prepare an isolated sandbox Run:

   ```bash
   export PATH="$HOME/.local/bin:$HOME/.local/opt/jdk-17/bin:$PATH"
   uv run python benchmarks/reset_env.py --seed 42 --orders 6000 --users 1000
   ```

2. Export the Feishu variables from Codespaces secrets or the shell as shown above. Do not commit
   them or echo them in logs.
3. Start the daemon listening on all interfaces so the forwarded port can reach it:

   ```bash
   uv run dataops-harness serve \
     --host 0.0.0.0 \
     --port 8787 \
     --workspace workspace \
     --runs-dir runs
   ```

4. In a second Codespaces terminal, make port `8787` public and derive its public base URL:

   ```bash
   gh codespace ports visibility 8787:public
   echo "https://${CODESPACE_NAME}-8787.${GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN}"
   ```

   Alternatively, use the **Ports** panel and set port `8787` visibility to **Public**. Verify the
   public health check:

   ```bash
   curl -fsS "https://${CODESPACE_NAME}-8787.${GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN}/healthz"
   ```

5. In the Feishu app console, set the callback URLs to:

   - `https://${CODESPACE_NAME}-8787.${GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN}/feishu/events`
   - `https://${CODESPACE_NAME}-8787.${GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN}/feishu/card`

   Save the configuration and confirm the URL verification challenge succeeds.
6. Start or resume a Fix Mode Run until it reaches `AWAITING_APPROVAL`. Wait for the approval card
   in the configured Feishu chat.
7. Live smoke pass predicates:
   - Exactly one card arrives with working Approve and Reject buttons.
   - Approve drives the real paused Run to `RESOLVED` (or Reject drives it to `RUNNING` with
     `rejection_count` incremented), and exactly one decision record with `channel: "feishu"` is
     written.
   - Clicking the same button again returns the replay toast/card and changes no Run state,
     decision record, or production commit.
   - A tampered or expired action changes no state and is audited in
     `runs/feishu_callbacks.jsonl`.
8. Record sanitized evidence in the PR or release issue (Run status JSON, decision record summary,
   and audit outcome summary). Never record app secrets, verification tokens, encrypt keys,
   approval secrets, or raw callback bodies.
9. Clean up after the smoke:

   ```bash
   gh codespace ports visibility 8787:private
   ```

   Stop the daemon with `Ctrl+C` and revert any temporary Feishu callback URL changes or rotated
   secrets.

## Troubleshooting

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `serve` exits with `Feishu configuration is incomplete; missing environment variables: ...` | Partial Feishu configuration. | Export every required variable named in the error or unset all of them to run without Feishu. |
| `/feishu/events` or `/feishu/card` returns `503 Feishu integration is not configured` | Daemon started without any required Feishu variables. | Export all required Feishu variables and restart `serve`. |
| URL verification or callback returns `401 invalid_verification_token` | Wrong verification token between Feishu console and `FEISHU_VERIFICATION_TOKEN`. | Copy the token from the app console again and restart. |
| Callback returns `401 invalid_signature` or `401 missing_signature_headers` | Encrypt key mismatch, proxy rewrote the raw body, or required signature headers were dropped. | Match `FEISHU_ENCRYPT_KEY` with the app, and preserve raw body and `X-Lark-*` headers through any proxy. |
| Callback returns `400 invalid_encrypted_payload` | Encrypt key mismatch or corrupted AES payload. | Match `FEISHU_ENCRYPT_KEY`; if Feishu encryption is disabled, plaintext JSON is accepted. |
| Card never posts to the chat | Bot not in chat, wrong `FEISHU_APPROVAL_CHAT_ID`, app version not published/approved, missing `im:message:send_as_bot`, or Run is not `AWAITING_APPROVAL`. | Check `dataops-harness status <run_id>`, verify the bot and chat ID, confirm app version approval, and inspect daemon logs. |
| Card posted once but not again after a new review round | Dispatcher fingerprint did not change, or new state is not `AWAITING_APPROVAL`. | Confirm the Run went through a new rejection/re-verification round and inspect `feishu_notification.json`. |
| Clicking a button returns expired warning | Action exceeded `FEISHU_APPROVAL_ACTION_TTL_SECONDS`. | The dispatcher reissues a fresh card while the Run remains `AWAITING_APPROVAL`; you can also use the CLI/HTTP signed decision path. Run state is unchanged. |
| Clicking a button returns rejected with chat mismatch | Card action was submitted from a chat other than `FEISHU_APPROVAL_CHAT_ID`. | Click in the configured approval chat and verify the chat ID. |
| Clicking a button returns rejected with decision conflict | Run is no longer `AWAITING_APPROVAL` or nonce state conflicts with an existing decision. | Inspect Run status and `approval_decisions.jsonl`; start a new Run if needed. |
| Public callback URL is unreachable from Feishu | Codespaces port is private, daemon bound to `127.0.0.1`, or Codespace is stopped. | Verify public `GET /healthz`, check port visibility, bind `--host 0.0.0.0`, and keep the Codespace running during the smoke. |
| `ImagePullBackOff` or `ErrImagePull` | Image `dataops-harness:0.3.1` is not present in the cluster or cannot be pulled. | For kind, run `kind load docker-image dataops-harness:0.3.1 --name dataops-approval`. For a remote registry, push the image, update `image`, and configure `imagePullSecrets`. |
| `CreateContainerConfigError` or `CrashLoopBackOff` at startup | Secret `dataops-harness-approval-secrets` is missing (configuration error), or only a partial set of `FEISHU_*` variables is injected so the daemon fails closed. | Inspect `kubectl logs deployment/dataops-harness-approval` and `kubectl describe pod`. Create or update the Secret with all required variable names and restart the Deployment. |
| Pod stays `Pending` | PersistentVolumeClaims `dataops-harness-runs` or `dataops-harness-workspace` are unbound, or no PersistentVolume or storage class matches. | Check `kubectl get pvc` and `kubectl describe pvc`. Create PVCs and a matching PersistentVolume or storage class before applying the Deployment. |
| `Permission denied` on `/data/runs`, `/data/workspace`, or `/tmp` | Volume ownership is not UID/GID `10001`, or a process tried to write to the read-only root filesystem. | Make the PVC or hostPath writable by `10001:10001` (for example `chown -R 10001:10001`) and keep all writes under `/data/runs`, `/data/workspace`, or `/tmp`. |
| Pod does not reach Ready or readiness probe fails | `/healthz` is not listening on `0.0.0.0:8787`, startup failed before serving, or the probe cannot connect on port `http`. | Check `kubectl describe pod` and `kubectl logs`, confirm the container args bind `0.0.0.0:8787`, and verify the readiness probe path `/healthz` and port name `http`. |

## Security notes

- Keep `DATAOPS_HARNESS_APPROVAL_SECRET`, `FEISHU_APP_SECRET`, `FEISHU_VERIFICATION_TOKEN`, and
  `FEISHU_ENCRYPT_KEY` in environment variables or secret stores only. The daemon redacts them from
  errors, logs, cards, markers, and audit records.
- Restrict the approval chat to intended operators. The daemon rejects actions from any other chat
  and requires an operator identity.
- Revert Codespaces port visibility to **Private** immediately after a live smoke. Public callback
  exposure is for a short verification window only.
- Card button values are signed; do not hand-edit them. A forged or tampered button is rejected and
  audited without changing Run state.
- Rotating `DATAOPS_HARNESS_APPROVAL_SECRET` invalidates existing cards and pending approval tokens;
  rerun verification and issue fresh cards after rotation.
