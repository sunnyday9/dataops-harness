#!/usr/bin/env python3
"""End-to-end verification helper for `src.cli serve` and signed approval decisions."""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.scenarios import get_scenario
from src.adapters.lineage_adapter import LineageAdapter
from src.adapters.model_adapter import FakeReplayModelAdapter, TurnResponse
from src.core.approval_tokens import (
    APPROVAL_SECRET_ENV,
    ApprovalTokenClaims,
    approval_packet_hash,
    mint_approval_token,
)
from src.core.context import IncidentInput, ToolCall, UserContext
from src.core.loop import HarnessLoop
from src.core.rca import RcaReport
from src.core.shadow_verifier import ShadowOverlayVerifier
from src.core.worktree import RunWorktreeManager
from src.hooks.base import HookPipeline
from src.hooks.stop_gate import StopGateHook
from src.tools.registry import ToolRegistry

_LISTEN_RE = re.compile(r"listening on http://(?P<host>[^:\s]+):(?P<port>\d+)")


def _clone_workspace(source_ws: Path, target_ws: Path) -> Path:
    if not source_ws.is_dir():
        raise FileNotFoundError(
            f"Seeded workspace missing at {source_ws}. Run benchmarks/reset_env.py first."
        )
    shutil.copytree(source_ws, target_ws, symlinks=False)
    return target_ws


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 120.0,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {"raw": raw}
        return int(exc.code), body


def _run_cli_json(args: list[str], env: dict[str, str]) -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, "-m", "src.cli", *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"CLI failed ({proc.returncode}) for {args}: {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def _create_paused_run(ws: Path, runs_dir: Path, run_id: str) -> dict[str, Any]:
    scenario = get_scenario("ops_hitl_reject_refix_promote")
    outcome = scenario.inject(ws)
    patch = scenario.reference_fix_patch(outcome)
    assert patch is not None

    wt = RunWorktreeManager.create(ws, runs_dir, run_id)
    oracle = scenario.build_oracle(outcome)
    verifier = ShadowOverlayVerifier(
        ws,
        runs_dir,
        lineage_adapter=LineageAdapter.from_workspace(wt),
        oracle=oracle,
    )
    stop_hook = StopGateHook(verifier=verifier, worktree_dir=wt, runs_dir=runs_dir)
    rca_json = RcaReport(
        incident_id=outcome.incident.incident_id,
        root_cause_summary="Removed accidental 2x multiplier in fct_daily_gmv.sql.",
        affected_assets=["fct_daily_gmv"],
        evidence=["assert_gmv_reconciliation failed after multiplier injection."],
        engine="dbt",
        proposed_fix_summary="Restore exact SUM(amount_usd) calculation.",
        patched_files=["dbt_project/models/marts/fct_daily_gmv.sql"],
        confidence="high",
    ).model_dump_json()

    loop = HarnessLoop(
        model_adapter=FakeReplayModelAdapter(
            [
                TurnResponse(
                    tool_calls=[
                        ToolCall(id="v-patch", name="apply_patch", arguments={"patch": patch})
                    ]
                ),
                TurnResponse(content=rca_json),
            ]
        ),
        tool_registry=ToolRegistry(wt, lineage_adapter=LineageAdapter.from_workspace(wt)),
        hooks=HookPipeline(stop_hooks=[stop_hook]),
        runs_dir=runs_dir,
    )
    state = loop.run(
        IncidentInput(
            incident_id=outcome.incident.incident_id,
            title=outcome.incident.title,
            summary=outcome.incident.summary,
            affected_assets=outcome.incident.affected_assets,
        ),
        UserContext(role="de", resolution_mode="fix"),
        run_id=run_id,
    )
    if state.status != "AWAITING_APPROVAL":
        raise RuntimeError(f"Expected AWAITING_APPROVAL, got {state.status}")
    packet = state.metadata["approval_packet"]
    return {
        "incident_id": outcome.incident.incident_id,
        "packet_hash": approval_packet_hash(packet),
    }


def _wait_for_daemon_url(log_path: Path, proc: subprocess.Popen[str], timeout: float = 15.0) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            content = log_path.read_text(encoding="utf-8", errors="replace")
            raise RuntimeError(f"Daemon exited early ({proc.returncode}): {content}")
        if log_path.is_file():
            text = log_path.read_text(encoding="utf-8", errors="replace")
            match = _LISTEN_RE.search(text)
            if match:
                return f"http://{match.group('host')}:{match.group('port')}"
        time.sleep(0.1)
    raise TimeoutError(f"Daemon did not report listening URL within {timeout}s.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify approval HTTP daemon and signed tokens.")
    parser.add_argument("--proof-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    proof_dir = args.proof_dir.resolve()
    proof_dir.mkdir(parents=True, exist_ok=True)
    isolated_root = Path(tempfile.mkdtemp(prefix="dataops-verify-approval-"))
    ws = isolated_root / "workspace"
    runs_dir = isolated_root / "runs"
    daemon_log = isolated_root / "daemon.log"
    secret = secrets.token_hex(32)
    env = os.environ.copy()
    env[APPROVAL_SECRET_ENV] = secret
    for feishu_var in (
        "FEISHU_APP_ID",
        "FEISHU_APP_SECRET",
        "FEISHU_VERIFICATION_TOKEN",
        "FEISHU_ENCRYPT_KEY",
    ):
        env.pop(feishu_var, None)

    daemon: subprocess.Popen[str] | None = None
    daemon_stopped = False
    try:
        _clone_workspace(REPO_ROOT / "workspace", ws)
        runs_dir.mkdir(parents=True, exist_ok=True)
        run_id = "verify-approval-http-run"
        paused = _create_paused_run(ws, runs_dir, run_id)
        initial_status = _run_cli_json(["status", run_id, "--runs-dir", str(runs_dir)], env)

        with daemon_log.open("w", encoding="utf-8") as log_handle:
            daemon = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "src.cli",
                    "serve",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "0",
                    "--workspace",
                    str(ws),
                    "--runs-dir",
                    str(runs_dir),
                ],
                cwd=REPO_ROOT,
                env=env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                text=True,
            )
            base_url = _wait_for_daemon_url(daemon_log, daemon)
            healthz_status, healthz_body = _http_json(f"{base_url}/healthz")
            bad_status, bad_body = _http_json(
                f"{base_url}/approvals/{run_id}/decision",
                method="POST",
                payload={"token": "v1.invalid.token"},
            )
            feishu_status, feishu_body = _http_json(
                f"{base_url}/feishu/events",
                method="POST",
                payload={"type": "url_verification", "challenge": "probe"},
            )
            now_ts = int(time.time())
            token = mint_approval_token(
                ApprovalTokenClaims(
                    run_id=run_id,
                    incident_id=paused["incident_id"],
                    approval_packet_hash=paused["packet_hash"],
                    decision="approve",
                    nonce=secrets.token_hex(12),
                    actor="verify-script",
                    channel="http",
                    issued_at=now_ts,
                    expires_at=now_ts + 300,
                ),
                secret=secret,
            )
            first_status, first_body = _http_json(
                f"{base_url}/approvals/{run_id}/decision",
                method="POST",
                payload={"token": token},
            )
            dup_status, dup_body = _http_json(
                f"{base_url}/approvals/{run_id}/decision",
                method="POST",
                payload={"token": token},
            )
            cli_status_after = _run_cli_json(["status", run_id, "--runs-dir", str(runs_dir)], env)
            decisions_file = runs_dir / run_id / "approval_decisions.jsonl"
            decision_count = (
                len([ln for ln in decisions_file.read_text(encoding="utf-8").splitlines() if ln])
                if decisions_file.is_file()
                else 0
            )
    finally:
        if daemon is not None and daemon.poll() is None:
            daemon.terminate()
            try:
                daemon.wait(timeout=10)
            except subprocess.TimeoutExpired:
                daemon.kill()
                daemon.wait(timeout=5)
        daemon_stopped = daemon is None or daemon.poll() is not None
        shutil.rmtree(isolated_root, ignore_errors=True)

    isolated_removed = not isolated_root.exists()
    result = {
        "feature": "signed-approval-and-daemon",
        "entry_point": "src.cli serve + POST /approvals/{run_id}/decision",
        "base_url": base_url,
        "initial_status": initial_status["status"],
        "healthz_status": healthz_status,
        "healthz_body": healthz_body,
        "bad_token_status": bad_status,
        "bad_token_error": bad_body.get("error"),
        "feishu_unconfigured_status": feishu_status,
        "feishu_unconfigured_error": feishu_body.get("error"),
        "first_decision_status": first_status,
        "first_replayed": first_body.get("replayed"),
        "first_outcome": first_body.get("outcome"),
        "duplicate_decision_status": dup_status,
        "duplicate_replayed": dup_body.get("replayed"),
        "cli_status_after": cli_status_after,
        "decision_record_count": decision_count,
        "daemon_stopped": daemon_stopped,
        "isolated_removed": isolated_removed,
        "skipped": ["live Feishu card delivery (unconfigured)"],
    }
    serialized = json.dumps(result, indent=2, ensure_ascii=False)
    secret_hits = serialized.count(secret) + serialized.count(token)
    result["secret_hits_in_proof"] = secret_hits
    passed = (
        healthz_status == 200
        and healthz_body == {"status": "ok"}
        and bad_status == 401
        and feishu_status == 503
        and first_status == 200
        and first_body.get("replayed") is False
        and dup_status == 200
        and dup_body.get("replayed") is True
        and cli_status_after["status"] == "RESOLVED"
        and decision_count == 1
        and daemon_stopped
        and isolated_removed
        and secret_hits == 0
    )
    result["passed"] = passed
    proof_path = proof_dir / "approval_surface.json"
    proof_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
