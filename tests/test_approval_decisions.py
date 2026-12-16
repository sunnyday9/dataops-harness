from __future__ import annotations

import json
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import pytest

from src.cli import main as cli_main
from src.core.approval_decisions import apply_approval_decision
from src.core.approval_store import ApprovalDecisionRecord, FileApprovalStore
from src.core.approval_tokens import (
    APPROVAL_SECRET_ENV,
    ApprovalTokenClaims,
    ApprovalTokenError,
    approval_packet_hash,
    mint_approval_token,
)
from src.core.context import CheckpointStore, IncidentInput, RunState, UserContext
from src.core.promotion import PromotionService
from src.core.rca import ApprovalPacket, RcaReport, ShadowVerificationResult

SECRET = "decision-test-secret"
NOW = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
ISSUED_AT = int(NOW.timestamp()) - 60
EXPIRES_AT = int(NOW.timestamp()) + 3600


def _create_paused_run(
    tmp_path: Path,
    *,
    run_id: str = "run-decision",
    incident_id: str = "INC-DECISION",
) -> tuple[Path, Path, ApprovalPacket]:
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True)
    (workspace / "dataops-harness.yaml").write_text(
        "version: 1\npromotion:\n  strategy: local_replay\n",
        encoding="utf-8",
    )
    (workspace / "models").mkdir()
    (workspace / "models" / "fct_orders.sql").write_text(
        "SELECT 1 AS order_id\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-b", "main"], cwd=workspace, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "test"], cwd=workspace, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=workspace,
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "add", "."], cwd=workspace, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "baseline"],
        cwd=workspace,
        check=True,
        capture_output=True,
    )

    packet = ApprovalPacket(
        run_id=run_id,
        incident_id=incident_id,
        rca_report=RcaReport(
            incident_id=incident_id,
            root_cause_summary="Accidental 2x multiplier doubled order revenue.",
            affected_assets=["fct_orders"],
            evidence=["assert_orders_reconciliation failed with 2x delta"],
            engine="dbt",
            proposed_fix_summary="Remove accidental 2x multiplier in fct_orders.sql.",
            patched_files=["models/fct_orders.sql"],
            confidence="high",
        ),
        unified_diff=(
            "--- a/models/fct_orders.sql\n"
            "+++ b/models/fct_orders.sql\n"
            "@@ -1 +1 @@\n"
            "-SELECT 1 * 2 AS order_id\n"
            "+SELECT 1 AS order_id\n"
        ),
        shadow_verification=ShadowVerificationResult(
            passed=True,
            run_id=run_id,
            worktree_path="",
            changed_files=["models/fct_orders.sql"],
            affected_dbt_models=["fct_orders"],
            dbt_run_ok=True,
            dbt_test_ok=True,
        ),
    )
    runs_dir = tmp_path / "runs"
    state = RunState(
        run_id=run_id,
        incident=IncidentInput(
            incident_id=incident_id,
            title="GMV doubled",
            summary="fct_orders revenue doubled",
            affected_assets=["fct_orders"],
        ),
        user_context=UserContext(role="de", resolution_mode="fix"),
        status="AWAITING_APPROVAL",
        max_turns=20,
        patched_files=["models/fct_orders.sql"],
        metadata={"approval_packet": packet.model_dump(mode="json")},
    )
    CheckpointStore(runs_dir, run_id).append("hitl_requested", state)
    return workspace, runs_dir, packet


def _mint_token(
    packet: ApprovalPacket,
    *,
    run_id: str = "run-decision",
    incident_id: str = "INC-DECISION",
    decision: str = "reject",
    nonce: str = "nonce-decide",
    actor: str = "reviewer@example.com",
    channel: str = "cli",
    reason: str | None = "Need stronger evidence for parity.",
    packet_hash: str | None = None,
    issued_at: int = ISSUED_AT,
    expires_at: int = EXPIRES_AT,
    secret: str = SECRET,
) -> str:
    claims = ApprovalTokenClaims(
        run_id=run_id,
        incident_id=incident_id,
        approval_packet_hash=packet_hash or approval_packet_hash(packet),
        decision=decision,  # type: ignore[arg-type]
        nonce=nonce,
        actor=actor,
        channel=channel,
        reason=reason,
        issued_at=issued_at,
        expires_at=expires_at,
    )
    return mint_approval_token(claims, secret=secret)


def _audit_lines(runs_dir: Path, run_id: str) -> list[dict[str, object]]:
    path = runs_dir / run_id / "approval_decisions.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_reject_token_reaches_outcome_persists_audit_and_replays_idempotently(
    tmp_path: Path,
) -> None:
    workspace, runs_dir, packet = _create_paused_run(tmp_path)
    service = PromotionService(workspace, runs_dir)
    token = _mint_token(packet, nonce="nonce-reject-1")

    result = apply_approval_decision(
        service,
        "run-decision",
        token,
        secret=SECRET,
        now=NOW,
    )
    assert result.replayed is False
    assert result.outcome.status == "RUNNING"
    assert result.outcome.promotion is None
    assert result.outcome.rejection_count == 1
    assert result.outcome.max_turns == 28

    record = result.record
    assert record.run_id == "run-decision"
    assert record.incident_id == "INC-DECISION"
    assert record.approval_packet_hash == approval_packet_hash(packet)
    assert record.nonce == "nonce-reject-1"
    assert record.decision == "reject"
    assert record.actor == "reviewer@example.com"
    assert record.channel == "cli"
    assert record.reason == "Need stronger evidence for parity."
    assert record.decided_at == NOW.isoformat()
    assert record.outcome["status"] == "RUNNING"
    assert record.outcome["rejection_count"] == 1
    assert record.outcome["max_turns"] == 28

    state = CheckpointStore(runs_dir, "run-decision").load_latest()
    assert state.status == "RUNNING"
    assert state.rejection_count == 1
    assert state.max_turns == 28
    assert len(state.metadata["rejections"]) == 1
    assert state.metadata["rejections"][0]["reason"] == "Need stronger evidence for parity."

    fresh_store = FileApprovalStore(runs_dir, "run-decision")
    stored = fresh_store.get_decision("nonce-reject-1")
    assert stored == record
    assert len(_audit_lines(runs_dir, "run-decision")) == 1

    events_before_replay = CheckpointStore(runs_dir, "run-decision").read_events()
    replay = apply_approval_decision(
        service,
        "run-decision",
        token,
        secret=SECRET,
        now=NOW,
    )
    assert replay.replayed is True
    assert replay.record == record
    assert replay.outcome == result.outcome
    assert CheckpointStore(runs_dir, "run-decision").read_events() == events_before_replay
    state_after_replay = CheckpointStore(runs_dir, "run-decision").load_latest()
    assert state_after_replay.rejection_count == 1
    assert state_after_replay.max_turns == 28
    assert len(_audit_lines(runs_dir, "run-decision")) == 1


def test_forged_expired_wrong_run_incident_and_packet_tokens_change_nothing(
    tmp_path: Path,
) -> None:
    workspace, runs_dir, packet = _create_paused_run(tmp_path)
    service = PromotionService(workspace, runs_dir)
    checkpoint_store = CheckpointStore(runs_dir, "run-decision")
    events_before = checkpoint_store.read_events()

    cases: list[tuple[str, str, str, str]] = [
        (
            "forged",
            _mint_token(packet, nonce="nonce-forged", secret="wrong-secret"),
            "nonce-forged",
            "signature",
        ),
        (
            "expired",
            _mint_token(
                packet,
                nonce="nonce-expired",
                issued_at=int(NOW.timestamp()) - 7200,
                expires_at=int(NOW.timestamp()) - 60,
            ),
            "nonce-expired",
            "expired",
        ),
        (
            "wrong-run",
            _mint_token(packet, run_id="other-run", nonce="nonce-wrong-run"),
            "nonce-wrong-run",
            "run",
        ),
        (
            "wrong-incident",
            _mint_token(packet, incident_id="INC-OTHER", nonce="nonce-wrong-incident"),
            "nonce-wrong-incident",
            "incident",
        ),
        (
            "wrong-packet",
            _mint_token(packet, nonce="nonce-wrong-packet", packet_hash="0" * 64),
            "nonce-wrong-packet",
            "packet",
        ),
        ("malformed", "v1.not-a-token", "nonce-malformed", "malformed"),
    ]
    for label, token, nonce, expected_error in cases:
        with pytest.raises(ApprovalTokenError) as exc_info:
            apply_approval_decision(
                service,
                "run-decision",
                token,
                secret=SECRET,
                now=NOW,
            )
        assert expected_error in str(exc_info.value).lower(), label
        assert checkpoint_store.read_events() == events_before
        state = checkpoint_store.load_latest()
        assert state.status == "AWAITING_APPROVAL"
        assert state.rejection_count == 0
        assert state.max_turns == 20
        assert _audit_lines(runs_dir, "run-decision") == []
        assert FileApprovalStore(runs_dir, "run-decision").get_decision(nonce) is None


def test_same_nonce_with_changed_claims_rejected_as_conflict(tmp_path: Path) -> None:
    workspace, runs_dir, packet = _create_paused_run(tmp_path)
    service = PromotionService(workspace, runs_dir)
    first_token = _mint_token(packet, nonce="nonce-conflict", actor="alice")
    first = apply_approval_decision(
        service,
        "run-decision",
        first_token,
        secret=SECRET,
        now=NOW,
    )
    assert first.replayed is False
    events_after_first = CheckpointStore(runs_dir, "run-decision").read_events()

    changed_actor = _mint_token(packet, nonce="nonce-conflict", actor="bob")
    with pytest.raises(ApprovalTokenError, match="conflict"):
        apply_approval_decision(
            service,
            "run-decision",
            changed_actor,
            secret=SECRET,
            now=NOW,
        )
    assert CheckpointStore(runs_dir, "run-decision").read_events() == events_after_first
    assert len(_audit_lines(runs_dir, "run-decision")) == 1

    changed_decision = _mint_token(
        packet,
        nonce="nonce-conflict",
        actor="alice",
        decision="approve",
        reason=None,
    )
    with pytest.raises(ApprovalTokenError, match="conflict"):
        apply_approval_decision(
            service,
            "run-decision",
            changed_decision,
            secret=SECRET,
            now=NOW,
        )
    assert CheckpointStore(runs_dir, "run-decision").read_events() == events_after_first
    assert len(_audit_lines(runs_dir, "run-decision")) == 1


def test_reject_token_without_reason_rejected_with_no_state_change(
    tmp_path: Path,
) -> None:
    workspace, runs_dir, packet = _create_paused_run(tmp_path)
    service = PromotionService(workspace, runs_dir)
    events_before = CheckpointStore(runs_dir, "run-decision").read_events()

    for nonce, reason in (("nonce-no-reason", None), ("nonce-blank-reason", "   ")):
        token = _mint_token(packet, nonce=nonce, reason=reason)
        with pytest.raises(ApprovalTokenError, match="reason"):
            apply_approval_decision(
                service,
                "run-decision",
                token,
                secret=SECRET,
                now=NOW,
            )
        assert CheckpointStore(runs_dir, "run-decision").read_events() == events_before
        state = CheckpointStore(runs_dir, "run-decision").load_latest()
        assert state.status == "AWAITING_APPROVAL"
        assert state.rejection_count == 0
        assert _audit_lines(runs_dir, "run-decision") == []


def test_concurrent_duplicate_token_application_rejects_once(tmp_path: Path) -> None:
    workspace, runs_dir, packet = _create_paused_run(tmp_path)
    service = PromotionService(workspace, runs_dir)
    token = _mint_token(packet, nonce="nonce-concurrent")
    barrier = threading.Barrier(2)

    def apply_once():
        barrier.wait()
        return apply_approval_decision(
            service,
            "run-decision",
            token,
            secret=SECRET,
            now=NOW,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(apply_once), pool.submit(apply_once)]
        results = [future.result() for future in futures]

    assert sorted(result.replayed for result in results) == [False, True]
    assert results[0].outcome == results[1].outcome
    assert results[0].record == results[1].record
    assert results[0].outcome.rejection_count == 1
    assert results[0].outcome.max_turns == 28

    events = CheckpointStore(runs_dir, "run-decision").read_events()
    rejected_events = [event for event in events if event["event_type"] == "hitl_rejected"]
    assert len(rejected_events) == 1
    state = CheckpointStore(runs_dir, "run-decision").load_latest()
    assert state.status == "RUNNING"
    assert state.rejection_count == 1
    assert state.max_turns == 28
    assert len(_audit_lines(runs_dir, "run-decision")) == 1
    stored = FileApprovalStore(runs_dir, "run-decision").get_decision("nonce-concurrent")
    assert isinstance(stored, ApprovalDecisionRecord)
    assert stored.outcome["rejection_count"] == 1


def test_cli_decision_applies_and_replays_reject_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace, runs_dir, packet = _create_paused_run(tmp_path)
    monkeypatch.setenv(APPROVAL_SECRET_ENV, SECRET)
    live_now = int(datetime.now(UTC).timestamp())
    token = _mint_token(
        packet,
        nonce="nonce-cli-reject",
        issued_at=live_now - 5,
        expires_at=live_now + 3600,
    )
    argv = [
        "decision",
        "run-decision",
        "--token",
        token,
        "--workspace",
        str(workspace),
        "--runs-dir",
        str(runs_dir),
    ]

    assert cli_main(argv) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["replayed"] is False
    assert first["record"]["decision"] == "reject"
    assert first["outcome"]["status"] == "RUNNING"
    assert first["outcome"]["rejection_count"] == 1
    assert first["outcome"]["max_turns"] == 28
    events_after_first = CheckpointStore(runs_dir, "run-decision").read_events()

    assert cli_main(argv) == 0
    replay = json.loads(capsys.readouterr().out)
    assert replay["replayed"] is True
    assert replay["outcome"] == first["outcome"]
    assert replay["record"] == first["record"]
    assert CheckpointStore(runs_dir, "run-decision").read_events() == events_after_first
    assert len(_audit_lines(runs_dir, "run-decision")) == 1
