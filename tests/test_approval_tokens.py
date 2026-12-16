from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from src.core.approval_tokens import (
    APPROVAL_SECRET_ENV,
    ApprovalTokenClaims,
    ApprovalTokenError,
    approval_packet_hash,
    approval_secret_from_env,
    mint_approval_token,
    verify_approval_token,
)
from src.core.rca import ApprovalPacket, RcaReport, ShadowVerificationResult

SECRET = "unit-test-approval-secret"
OTHER_SECRET = "other-approval-secret"
NOW = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
ISSUED_AT = int(NOW.timestamp()) - 60
EXPIRES_AT = int(NOW.timestamp()) + 3600


def _claims(
    *,
    nonce: str = "nonce-1",
    decision: str = "approve",
    reason: str | None = "Looks good",
    run_id: str = "run-token",
    incident_id: str = "INC-TOKEN",
    packet_hash: str = "c" * 64,
    actor: str = "reviewer@example.com",
    channel: str = "cli",
    issued_at: int = ISSUED_AT,
    expires_at: int = EXPIRES_AT,
) -> ApprovalTokenClaims:
    return ApprovalTokenClaims(
        run_id=run_id,
        incident_id=incident_id,
        approval_packet_hash=packet_hash,
        decision=decision,  # type: ignore[arg-type]
        nonce=nonce,
        actor=actor,
        channel=channel,
        reason=reason,
        issued_at=issued_at,
        expires_at=expires_at,
    )


def _minimal_packet() -> ApprovalPacket:
    return ApprovalPacket(
        run_id="run-token",
        incident_id="INC-TOKEN",
        rca_report=RcaReport(
            incident_id="INC-TOKEN",
            root_cause_summary="Accidental multiplier doubled GMV.",
            affected_assets=["fct_daily_gmv"],
            evidence=["assert_gmv_reconciliation failed"],
            engine="dbt",
            proposed_fix_summary="Remove accidental 2x multiplier.",
            patched_files=["dbt_project/models/marts/fct_daily_gmv.sql"],
            confidence="high",
        ),
        unified_diff=(
            "--- a/dbt_project/models/marts/fct_daily_gmv.sql\n"
            "+++ b/dbt_project/models/marts/fct_daily_gmv.sql\n"
            "@@ -1 +1 @@\n"
            "-SELECT 1 * 2\n"
            "+SELECT 1\n"
        ),
        shadow_verification=ShadowVerificationResult(
            passed=True,
            run_id="run-token",
            worktree_path="",
            changed_files=["dbt_project/models/marts/fct_daily_gmv.sql"],
            dbt_run_ok=True,
            dbt_test_ok=True,
        ),
    )


def _sign_segment(segment: str, secret: str = SECRET, *, version: str = "v1") -> str:
    signature = hmac.new(
        secret.encode("utf-8"),
        f"{version}.{segment}".encode("ascii"),
        hashlib.sha256,
    ).digest()
    return base64.urlsafe_b64encode(signature).decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    return base64.urlsafe_b64decode(segment + "=" * (-len(segment) % 4))


def test_mint_and_verify_roundtrip_with_str_and_bytes_secret() -> None:
    claims = _claims()
    token = mint_approval_token(claims, secret=SECRET)
    assert token.startswith("v1.")
    assert len(token.split(".")) == 3

    payload_segment = token.split(".")[1]
    payload_bytes = _b64url_decode(payload_segment)
    loaded = json.loads(payload_bytes.decode("utf-8"))
    assert payload_segment.startswith(
        base64.urlsafe_b64encode(
            json.dumps(loaded, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
                "utf-8"
            )
        ).decode("ascii")
    )

    assert verify_approval_token(token, secret=SECRET, now=NOW) == claims
    assert verify_approval_token(token, secret=SECRET.encode("utf-8"), now=NOW) == claims


def test_malformed_tokens_rejected() -> None:
    valid = mint_approval_token(_claims(), secret=SECRET)
    _, payload, signature = valid.split(".")
    for bad in (
        "",
        "not-a-token",
        "v2." + payload + "." + signature,
        f"v1..{signature}",
        f"v1.{payload}.",
        f"{valid}.extra",
        "v1.!!!." + signature,
    ):
        with pytest.raises(ApprovalTokenError):
            verify_approval_token(bad, secret=SECRET, now=NOW)


def test_tampered_payload_and_signature_rejected() -> None:
    token = mint_approval_token(_claims(), secret=SECRET)
    version, payload, signature = token.split(".")

    tampered_payload_bytes = json.loads(_b64url_decode(payload))
    tampered_payload_bytes["actor"] = "attacker@example.com"
    tampered_payload = base64.urlsafe_b64encode(
        json.dumps(tampered_payload_bytes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).decode("ascii")
    with pytest.raises(ApprovalTokenError, match="signature"):
        verify_approval_token(
            f"{version}.{tampered_payload}.{signature}", secret=SECRET, now=NOW
        )

    tampered_signature = signature[:-2] + ("AA" if signature[-2:] != "AA" else "BB")
    with pytest.raises(ApprovalTokenError, match="signature"):
        verify_approval_token(
            f"{version}.{payload}.{tampered_signature}", secret=SECRET, now=NOW
        )


def test_signature_mismatch_and_malformed_payload_errors() -> None:
    token = mint_approval_token(_claims(), secret=SECRET)
    with pytest.raises(ApprovalTokenError, match="signature"):
        verify_approval_token(token, secret=OTHER_SECRET, now=NOW)

    # Valid signatures over non-JSON payload bytes reach the malformed payload path.
    bad_payload_segment = base64.urlsafe_b64encode(b"not-json").decode("ascii")
    bad_token = (
        f"v1.{bad_payload_segment}.{_sign_segment(bad_payload_segment)}"
    )
    with pytest.raises(ApprovalTokenError, match="payload"):
        verify_approval_token(bad_token, secret=SECRET, now=NOW)

    # Valid signature over a JSON object violating claims validation.
    invalid_claims_segment = base64.urlsafe_b64encode(
        json.dumps({"run_id": "run-token"}).encode("utf-8")
    ).decode("ascii")
    invalid_claims_token = (
        f"v1.{invalid_claims_segment}.{_sign_segment(invalid_claims_segment)}"
    )
    with pytest.raises(ApprovalTokenError, match="claims"):
        verify_approval_token(invalid_claims_token, secret=SECRET, now=NOW)


def test_expired_and_exact_expiry_boundary_rejected() -> None:
    issued = 1_700_000_000
    expires = issued + 300
    claims = _claims(issued_at=issued, expires_at=expires)
    token = mint_approval_token(claims, secret=SECRET)

    before = datetime.fromtimestamp(expires - 1, tz=UTC)
    assert verify_approval_token(token, secret=SECRET, now=before) == claims

    boundary = datetime.fromtimestamp(expires, tz=UTC)
    with pytest.raises(ApprovalTokenError, match="expired"):
        verify_approval_token(token, secret=SECRET, now=boundary)

    naive_boundary = datetime.fromtimestamp(expires, tz=UTC).replace(tzinfo=None)
    with pytest.raises(ApprovalTokenError, match="expired"):
        verify_approval_token(token, secret=SECRET, now=naive_boundary)

    naive_before = datetime.fromtimestamp(expires - 1, tz=UTC).replace(tzinfo=None)
    assert verify_approval_token(token, secret=SECRET, now=naive_before) == claims

    with pytest.raises(ApprovalTokenError, match="expired"):
        verify_approval_token(token, secret=SECRET, now=NOW)


def test_claims_require_expiry_after_issue_time() -> None:
    with pytest.raises(ValidationError):
        _claims(issued_at=1_700_000_000, expires_at=1_700_000_000)
    with pytest.raises(ValidationError):
        _claims(issued_at=1_700_000_010, expires_at=1_700_000_000)


def test_approval_secret_from_env_requires_non_blank_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ApprovalTokenError) as exc_info:
        approval_secret_from_env({})
    assert APPROVAL_SECRET_ENV in str(exc_info.value)

    with pytest.raises(ApprovalTokenError) as blank_exc:
        approval_secret_from_env({APPROVAL_SECRET_ENV: "   \t "})
    assert APPROVAL_SECRET_ENV in str(blank_exc.value)

    assert approval_secret_from_env({APPROVAL_SECRET_ENV: "env-secret"}) == b"env-secret"

    monkeypatch.delenv(APPROVAL_SECRET_ENV, raising=False)
    with pytest.raises(ApprovalTokenError) as missing_exc:
        approval_secret_from_env()
    assert APPROVAL_SECRET_ENV in str(missing_exc.value)

    monkeypatch.setenv(APPROVAL_SECRET_ENV, "monkeypatch-secret")
    assert approval_secret_from_env() == b"monkeypatch-secret"


def test_approval_packet_hash_stable_and_content_sensitive() -> None:
    packet = _minimal_packet()
    packet_dict = packet.model_dump(mode="json")

    digest = approval_packet_hash(packet)
    assert len(digest) == 64
    assert digest == approval_packet_hash(packet)
    assert digest == approval_packet_hash(packet_dict)

    # Canonical JSON is insensitive to dict insertion order.
    reordered = {key: packet_dict[key] for key in reversed(list(packet_dict))}
    assert approval_packet_hash(reordered) == digest

    changed = json.loads(json.dumps(packet_dict))
    changed["rca_report"]["proposed_fix_summary"] = "Different proposed fix summary."
    assert approval_packet_hash(changed) != digest

    changed_diff = json.loads(json.dumps(packet_dict))
    changed_diff["unified_diff"] += "+-- extra\n"
    assert approval_packet_hash(changed_diff) != digest


def test_perf_probe_5000_verifications_under_2_seconds() -> None:
    claims = _claims()
    token = mint_approval_token(claims, secret=SECRET)

    start = time.perf_counter()
    for _ in range(5_000):
        verified = verify_approval_token(token, secret=SECRET, now=NOW)
    elapsed = time.perf_counter() - start
    assert verified == claims
    assert elapsed < 2.0, f"5,000 verifications took {elapsed:.3f}s (limit 2.0s)"
