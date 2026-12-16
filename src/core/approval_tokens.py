"""Signed, expiring approval decision tokens for HiTL decisions."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import os
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, StringConstraints, ValidationError, field_validator, model_validator

from src.core.rca import ApprovalPacket

APPROVAL_SECRET_ENV = "DATAOPS_HARNESS_APPROVAL_SECRET"

_TOKEN_VERSION = "v1"

_NonBlankStr = Annotated[str, StringConstraints(strip_whitespace=False, min_length=1)]


class ApprovalTokenError(ValueError):
    """Raised when an approval decision token is malformed, forged, or expired."""


class ApprovalTokenClaims(BaseModel):
    """Payload carried by a signed approval decision token."""

    run_id: _NonBlankStr
    incident_id: _NonBlankStr
    approval_packet_hash: _NonBlankStr
    decision: Literal["approve", "reject"]
    nonce: _NonBlankStr
    actor: _NonBlankStr
    channel: _NonBlankStr
    reason: str | None = None
    issued_at: int
    expires_at: int

    @field_validator(
        "run_id",
        "incident_id",
        "approval_packet_hash",
        "nonce",
        "actor",
        "channel",
    )
    @classmethod
    def _require_non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must be a non-empty string")
        return value

    @model_validator(mode="after")
    def _require_valid_window(self) -> ApprovalTokenClaims:
        if self.expires_at <= self.issued_at:
            raise ValueError("expires_at must be greater than issued_at")
        return self


def _secret_bytes(secret: str | bytes) -> bytes:
    key = secret.encode("utf-8") if isinstance(secret, str) else bytes(secret)
    if not key:
        raise ApprovalTokenError("Approval token secret must not be empty.")
    return key


def _canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _b64url_decode(segment: str) -> bytes:
    if not segment:
        raise ValueError("empty base64url segment")
    if "=" in segment.rstrip("="):
        raise ValueError("misplaced base64url padding")
    padded = segment + "=" * (-len(segment) % 4)
    try:
        return base64.b64decode(padded, altchars=b"-_", validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("invalid base64url encoding") from exc


def approval_packet_hash(packet: ApprovalPacket | dict[str, Any]) -> str:
    """Return a stable SHA-256 hex digest of the approval packet contents."""
    payload = packet.model_dump(mode="json") if isinstance(packet, ApprovalPacket) else packet
    return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def mint_approval_token(claims: ApprovalTokenClaims, *, secret: str | bytes) -> str:
    """Mint a signed `v1.<payload>.<signature>` approval decision token."""
    key = _secret_bytes(secret)
    payload_b64 = base64.urlsafe_b64encode(
        _canonical_json_bytes(claims.model_dump(mode="json"))
    ).decode("ascii")
    signing_input = f"{_TOKEN_VERSION}.{payload_b64}".encode("ascii")
    signature = hmac.new(key, signing_input, hashlib.sha256).digest()
    signature_b64 = base64.urlsafe_b64encode(signature).decode("ascii")
    return f"{_TOKEN_VERSION}.{payload_b64}.{signature_b64}"


def verify_approval_token(
    token: str,
    *,
    secret: str | bytes,
    now: datetime | None = None,
) -> ApprovalTokenClaims:
    """Verify signature, payload shape, and expiry of an approval decision token."""
    key = _secret_bytes(secret)
    if not isinstance(token, str):
        raise ApprovalTokenError("approval token malformed: expected string")
    parts = token.split(".")
    if len(parts) != 3 or parts[0] != _TOKEN_VERSION or not parts[1] or not parts[2]:
        raise ApprovalTokenError("approval token malformed")
    version, payload_b64, signature_b64 = parts

    try:
        provided_signature = _b64url_decode(signature_b64)
    except ValueError as exc:
        raise ApprovalTokenError("approval token malformed signature encoding") from exc
    try:
        signing_input = f"{version}.{payload_b64}".encode("ascii")
    except UnicodeEncodeError as exc:
        raise ApprovalTokenError("approval token malformed") from exc
    expected_signature = hmac.new(key, signing_input, hashlib.sha256).digest()
    if not hmac.compare_digest(provided_signature, expected_signature):
        raise ApprovalTokenError("approval token signature mismatch")

    try:
        payload_bytes = _b64url_decode(payload_b64)
    except ValueError as exc:
        raise ApprovalTokenError("approval token payload malformed encoding") from exc
    try:
        loaded = json.loads(payload_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ApprovalTokenError("approval token payload malformed JSON") from exc
    if not isinstance(loaded, dict):
        raise ApprovalTokenError("approval token payload malformed: expected object")
    try:
        claims = ApprovalTokenClaims.model_validate(loaded)
    except ValidationError as exc:
        raise ApprovalTokenError(f"approval token claims malformed: {exc}") from exc

    reference = now if now is not None else datetime.now(UTC)
    if reference.tzinfo is None:
        reference = reference.replace(tzinfo=UTC)
    else:
        reference = reference.astimezone(UTC)
    if reference.timestamp() >= claims.expires_at:
        raise ApprovalTokenError("approval token expired")
    return claims


def approval_secret_from_env(env: Mapping[str, str] | None = None) -> bytes:
    """Read the approval token HMAC secret from the environment."""
    source = os.environ if env is None else env
    raw = source.get(APPROVAL_SECRET_ENV)
    if raw is None or not raw.strip():
        raise ApprovalTokenError(
            f"{APPROVAL_SECRET_ENV} is not set or is blank; cannot verify approval tokens."
        )
    return raw.encode("utf-8")


__all__ = [
    "APPROVAL_SECRET_ENV",
    "ApprovalTokenClaims",
    "ApprovalTokenError",
    "approval_packet_hash",
    "approval_secret_from_env",
    "mint_approval_token",
    "verify_approval_token",
]
