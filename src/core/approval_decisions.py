"""Apply signed approval decision tokens to paused Runs idempotently."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from src.core.approval_store import (
    ApprovalDecisionIntent,
    ApprovalDecisionRecord,
    ApprovalStore,
    FileApprovalStore,
    exclusive_file_lock,
)
from src.core.approval_tokens import (
    ApprovalTokenClaims,
    ApprovalTokenError,
    approval_packet_hash,
    verify_approval_token,
)
from src.core.context import CheckpointStore, RunState, RunStatus
from src.core.promotion import PromotionResult, PromotionService
from src.core.rca import ApprovalPacket


class DecisionOutcome(BaseModel):
    """Outcome summary persisted for one applied approval decision."""

    status: RunStatus
    promotion: PromotionResult | None = None
    rejection_count: int | None = None
    max_turns: int | None = None


class ApprovalDecisionResult(BaseModel):
    """Result of applying or replaying a signed approval decision token."""

    replayed: bool
    record: ApprovalDecisionRecord
    outcome: DecisionOutcome


def _coerce_utc(reference: datetime | None) -> datetime:
    if reference is None:
        return datetime.now(UTC)
    if reference.tzinfo is None:
        return reference.replace(tzinfo=UTC)
    return reference.astimezone(UTC)


def _load_approval_packet(state: RunState, runs_dir: Path, run_id: str) -> ApprovalPacket:
    raw_packet = state.metadata.get("approval_packet")
    if isinstance(raw_packet, dict):
        return ApprovalPacket.model_validate(raw_packet)
    packet_file = runs_dir / run_id / "approval_packet.json"
    if packet_file.is_file():
        return ApprovalPacket.model_validate_json(packet_file.read_text(encoding="utf-8"))
    raise ValueError(f"ApprovalPacket not found for Run {run_id!r}.")


def _ensure_same_claims(
    record: ApprovalDecisionRecord | ApprovalDecisionIntent,
    claims: ApprovalTokenClaims,
    run_id: str,
) -> None:
    expected = {
        "run_id": run_id,
        "incident_id": claims.incident_id,
        "approval_packet_hash": claims.approval_packet_hash,
        "decision": claims.decision,
        "actor": claims.actor,
        "channel": claims.channel,
        "reason": claims.reason,
    }
    for field_name, expected_value in expected.items():
        if getattr(record, field_name) != expected_value:
            raise ApprovalTokenError(
                "approval token nonce conflict: existing decision record differs in "
                f"{field_name}"
            )


def _replay_result(record: ApprovalDecisionRecord) -> ApprovalDecisionResult:
    return ApprovalDecisionResult(
        replayed=True,
        record=record,
        outcome=DecisionOutcome.model_validate(record.outcome),
    )


def _get_pending_intent(
    store: ApprovalStore,
    nonce: str,
) -> ApprovalDecisionIntent | None:
    getter = getattr(store, "get_pending_intent", None)
    if not callable(getter):
        return None
    pending = getter(nonce)
    return pending if isinstance(pending, ApprovalDecisionIntent) else None


def _record_pending_intent(store: ApprovalStore, intent: ApprovalDecisionIntent) -> None:
    recorder = getattr(store, "record_pending_intent", None)
    if callable(recorder):
        recorder(intent)


def _clear_pending_intent(store: ApprovalStore, nonce: str) -> None:
    cleaner = getattr(store, "clear_pending_intent", None)
    if callable(cleaner):
        try:
            cleaner(nonce)
        except OSError:
            pass


def _pending_completed_outcome(
    claims: ApprovalTokenClaims,
    pending: ApprovalDecisionIntent,
    state: RunState,
) -> DecisionOutcome | None:
    if claims.decision == "approve":
        if state.status != "RESOLVED":
            return None
        raw_promotion = state.metadata.get("promotion")
        promotion: PromotionResult | None = None
        if isinstance(raw_promotion, dict):
            try:
                promotion = PromotionResult.model_validate(raw_promotion)
            except ValueError:
                promotion = None
        return DecisionOutcome(status=state.status, promotion=promotion)

    if state.status != "RUNNING":
        return None
    if pending.rejection_count_before is not None:
        if state.rejection_count <= pending.rejection_count_before:
            return None
    elif state.rejection_count <= 0:
        return None
    return DecisionOutcome(
        status=state.status,
        rejection_count=state.rejection_count,
        max_turns=state.max_turns,
    )


def _record_from_pending(
    pending: ApprovalDecisionIntent,
    outcome: DecisionOutcome,
) -> ApprovalDecisionRecord:
    return ApprovalDecisionRecord(
        run_id=pending.run_id,
        incident_id=pending.incident_id,
        approval_packet_hash=pending.approval_packet_hash,
        nonce=pending.nonce,
        decision=pending.decision,
        actor=pending.actor,
        channel=pending.channel,
        reason=pending.reason,
        decided_at=pending.decided_at,
        outcome=outcome.model_dump(mode="json"),
    )


def apply_approval_decision(
    service: PromotionService,
    run_id: str,
    token: str,
    *,
    secret: str | bytes,
    store: ApprovalStore | None = None,
    now: datetime | None = None,
) -> ApprovalDecisionResult:
    """Verify and apply an approval/rejection token exactly once per nonce."""
    claims = verify_approval_token(token, secret=secret, now=now)
    if claims.run_id != run_id:
        raise ApprovalTokenError(
            f"approval token run mismatch: token run_id {claims.run_id!r} does not match "
            f"Run {run_id!r}"
        )

    decision_store: ApprovalStore = (
        store if store is not None else FileApprovalStore(service.runs_dir, run_id)
    )
    existing = decision_store.get_decision(claims.nonce)
    if existing is not None:
        _ensure_same_claims(existing, claims, run_id)
        _clear_pending_intent(decision_store, claims.nonce)
        return _replay_result(existing)

    checkpoint_store = CheckpointStore(service.runs_dir, run_id)
    with exclusive_file_lock("run-approval-decision", checkpoint_store.state_path):
        existing = decision_store.get_decision(claims.nonce)
        if existing is not None:
            _ensure_same_claims(existing, claims, run_id)
            _clear_pending_intent(decision_store, claims.nonce)
            return _replay_result(existing)

        state = checkpoint_store.load_latest()
        if state.incident.incident_id != claims.incident_id:
            raise ApprovalTokenError(
                f"approval token incident mismatch: token incident_id "
                f"{claims.incident_id!r} does not match Run incident "
                f"{state.incident.incident_id!r}"
            )

        pending = _get_pending_intent(decision_store, claims.nonce)
        if pending is not None:
            _ensure_same_claims(pending, claims, run_id)
            completed_outcome = _pending_completed_outcome(claims, pending, state)
            if completed_outcome is not None:
                recovered = _record_from_pending(pending, completed_outcome)
                stored = decision_store.record_decision(recovered)
                _clear_pending_intent(decision_store, claims.nonce)
                if stored != recovered:
                    return _replay_result(stored)
                return _replay_result(stored)

        if state.status != "AWAITING_APPROVAL":
            raise ValueError(
                f"Run {run_id!r} cannot apply approval decision in status "
                f"{state.status!r}; expected 'AWAITING_APPROVAL'."
            )

        packet = _load_approval_packet(state, service.runs_dir, run_id)
        if approval_packet_hash(packet) != claims.approval_packet_hash:
            raise ApprovalTokenError("approval token approval packet mismatch")

        if pending is None:
            pending = ApprovalDecisionIntent(
                run_id=run_id,
                incident_id=claims.incident_id,
                approval_packet_hash=claims.approval_packet_hash,
                nonce=claims.nonce,
                decision=claims.decision,
                actor=claims.actor,
                channel=claims.channel,
                reason=claims.reason,
                decided_at=_coerce_utc(now).isoformat(),
                rejection_count_before=state.rejection_count,
                max_turns_before=state.max_turns,
            )
            _record_pending_intent(decision_store, pending)

        if claims.decision == "approve":
            promotion = service.approve(run_id)
            outcome = DecisionOutcome(status=promotion.status, promotion=promotion)
        else:
            if claims.reason is None or not claims.reason.strip():
                raise ApprovalTokenError(
                    "approval token reject decision requires a non-empty reason"
                )
            updated = service.reject(run_id, claims.reason, loop=None)
            outcome = DecisionOutcome(
                status=updated.status,
                rejection_count=updated.rejection_count,
                max_turns=updated.max_turns,
            )

        record = _record_from_pending(pending, outcome)
        stored = decision_store.record_decision(record)
        _clear_pending_intent(decision_store, claims.nonce)
        if stored != record:
            return _replay_result(stored)
        return ApprovalDecisionResult(replayed=False, record=stored, outcome=outcome)


__all__ = [
    "ApprovalDecisionResult",
    "DecisionOutcome",
    "apply_approval_decision",
]
