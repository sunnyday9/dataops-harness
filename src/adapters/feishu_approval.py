"""Feishu approval cards, signed callbacks, and protocol helpers.

The adapter implements the Feishu event v2 security protocol: SHA-256 request
signatures, AES-256-CBC encrypted payloads, URL verification challenges, and
card action callbacks. Button actions carry HMAC-signed values that are
translated into the signed approval decision token path and applied exactly
once through the durable approval decision store.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import http.client
import json
import logging
import math
import os
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from http import HTTPStatus
from pathlib import Path
from typing import Any, Literal, Protocol
from urllib.parse import urlsplit

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from pydantic import BaseModel, ValidationError, field_validator, model_validator

from src.adapters.github_pr import redact_url_credentials
from src.core.approval_decisions import ApprovalDecisionResult, apply_approval_decision
from src.core.approval_store import (
    FileApprovalStore,
    exclusive_file_lock,
)
from src.core.approval_tokens import (
    ApprovalTokenClaims,
    ApprovalTokenError,
    approval_packet_hash,
    mint_approval_token,
)
from src.core.context import CheckpointStore, RunState
from src.core.promotion import PromotionService
from src.core.rca import ApprovalPacket

logger = logging.getLogger(__name__)

FEISHU_APP_ID_ENV = "FEISHU_APP_ID"
FEISHU_APP_SECRET_ENV = "FEISHU_APP_SECRET"
FEISHU_VERIFICATION_TOKEN_ENV = "FEISHU_VERIFICATION_TOKEN"
FEISHU_ENCRYPT_KEY_ENV = "FEISHU_ENCRYPT_KEY"
FEISHU_APPROVAL_CHAT_ID_ENV = "FEISHU_APPROVAL_CHAT_ID"
FEISHU_API_BASE_URL_ENV = "FEISHU_API_BASE_URL"
FEISHU_ACTION_TTL_ENV = "FEISHU_APPROVAL_ACTION_TTL_SECONDS"

REQUIRED_FEISHU_ENV_VARS = (
    FEISHU_APP_ID_ENV,
    FEISHU_APP_SECRET_ENV,
    FEISHU_VERIFICATION_TOKEN_ENV,
    FEISHU_ENCRYPT_KEY_ENV,
    FEISHU_APPROVAL_CHAT_ID_ENV,
)

DEFAULT_FEISHU_API_BASE_URL = "https://open.feishu.cn"
DEFAULT_FEISHU_ACTION_TTL_SECONDS = 3600
DEFAULT_FEISHU_POLL_INTERVAL_SECONDS = 0.25
DEFAULT_FEISHU_SIGNATURE_MAX_AGE_SECONDS = 300.0
DEFAULT_FEISHU_SIGNATURE_REPLAY_TTL_SECONDS = 600.0
DEFAULT_FEISHU_SIGNATURE_REPLAY_MAX_ENTRIES = 4096
DEFAULT_FEISHU_API_RESPONSE_MAX_BYTES = 4 * 1024 * 1024
NOTIFICATION_FILENAME = "feishu_notification.json"
CALLBACK_AUDIT_FILENAME = "feishu_callbacks.jsonl"

_CARD_ACTION_EVENT = "card.action.trigger"
_SIGNATURE_HEADER_NAMES = (
    "x-lark-request-timestamp",
    "x-lark-request-nonce",
    "x-lark-signature",
)
_INVALID_TENANT_TOKEN_CODES = {99991661, 99991663, 99991668}
_MAX_AUDIT_FIELD_CHARS = 256
_MAX_CARD_TEXT_CHARS = 800


class FeishuConfigError(ValueError):
    """Raised when Feishu environment configuration is partial or invalid."""


class FeishuProtocolError(ValueError):
    """Raised when an inbound Feishu request fails protocol validation."""

    def __init__(self, status: int, message: str, *, code: str) -> None:
        super().__init__(message)
        self.status = int(status)
        self.message = message
        self.code = code


class FeishuActionError(ValueError):
    """Raised when a card action value is malformed, forged, or expired."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class FeishuActionExpiredError(FeishuActionError):
    """Raised when a signed card action value is past its expiry window."""


class FeishuApiError(RuntimeError):
    """Raised when a Feishu OpenAPI request fails without leaking secrets."""

    def __init__(self, message: str, *, code: str = "feishu_api_error") -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class FeishuConfig:
    """Environment-derived Feishu app and approval-chat configuration."""

    app_id: str
    app_secret: str = field(repr=False)
    verification_token: str = field(repr=False)
    encrypt_key: str = field(repr=False)
    approval_chat_id: str
    api_base_url: str = DEFAULT_FEISHU_API_BASE_URL
    action_ttl_seconds: int = DEFAULT_FEISHU_ACTION_TTL_SECONDS

    @classmethod
    def from_env_optional(
        cls,
        env: Mapping[str, str] | None = None,
    ) -> FeishuConfig | None:
        """Return config when Feishu is configured, or fail closed on partial env."""
        source = os.environ if env is None else env
        raw_values = {name: source.get(name) for name in REQUIRED_FEISHU_ENV_VARS}
        if not any(
            isinstance(raw, str) and raw.strip() for raw in raw_values.values()
        ):
            return None
        missing = [
            name
            for name in REQUIRED_FEISHU_ENV_VARS
            if not isinstance(raw_values.get(name), str)
            or not str(raw_values.get(name)).strip()
        ]
        if missing:
            raise FeishuConfigError(
                "Feishu configuration is incomplete; missing environment variables: "
                + ", ".join(missing)
            )
        values = {
            name: str(raw_values[name]).strip() for name in REQUIRED_FEISHU_ENV_VARS
        }

        raw_base = source.get(FEISHU_API_BASE_URL_ENV)
        api_base_url = (
            raw_base.strip()
            if isinstance(raw_base, str) and raw_base.strip()
            else DEFAULT_FEISHU_API_BASE_URL
        ).rstrip("/")
        parsed_base = urlsplit(api_base_url)
        if (
            parsed_base.scheme not in {"http", "https"}
            or not parsed_base.netloc
            or parsed_base.username is not None
            or parsed_base.password is not None
            or parsed_base.query
            or parsed_base.fragment
        ):
            raise FeishuConfigError(
                f"{FEISHU_API_BASE_URL_ENV} must be an http(s) URL without "
                "credentials, query, or fragment"
            )

        raw_ttl = source.get(FEISHU_ACTION_TTL_ENV)
        action_ttl_seconds = DEFAULT_FEISHU_ACTION_TTL_SECONDS
        if isinstance(raw_ttl, str) and raw_ttl.strip():
            try:
                action_ttl_seconds = int(raw_ttl.strip())
            except ValueError as exc:
                raise FeishuConfigError(
                    f"{FEISHU_ACTION_TTL_ENV} must be a positive integer"
                ) from exc
            if action_ttl_seconds <= 0:
                raise FeishuConfigError(
                    f"{FEISHU_ACTION_TTL_ENV} must be a positive integer"
                )

        return cls(
            app_id=values[FEISHU_APP_ID_ENV],
            app_secret=values[FEISHU_APP_SECRET_ENV],
            verification_token=values[FEISHU_VERIFICATION_TOKEN_ENV],
            encrypt_key=values[FEISHU_ENCRYPT_KEY_ENV],
            approval_chat_id=values[FEISHU_APPROVAL_CHAT_ID_ENV],
            api_base_url=api_base_url,
            action_ttl_seconds=action_ttl_seconds,
        )


@dataclass(frozen=True)
class FeishuResponse:
    """Serializable response returned by the Feishu callback adapter."""

    status: int
    payload: dict[str, Any]
    headers: Mapping[str, str] = field(default_factory=dict)


def _canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _secret_bytes(secret: str | bytes) -> bytes:
    value = secret.encode("utf-8") if isinstance(secret, str) else bytes(secret)
    if not value:
        raise ValueError("Approval secret must not be empty.")
    return value


def _redact_text(text: str, secrets: Iterable[str]) -> str:
    redacted = redact_url_credentials(text)
    for secret in secrets:
        if secret:
            redacted = redacted.replace(secret, "[REDACTED]")
    return redacted


def _first_nonblank(*values: Any) -> str | None:
    for value in values:
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _normalized_headers(headers: Mapping[str, str]) -> dict[str, str]:
    return {str(name).lower(): str(value) for name, value in headers.items()}


def _constant_time_text_equal(left: str, right: str) -> bool:
    return hmac.compare_digest(left.encode("utf-8"), right.encode("utf-8"))


class _FeishuSignatureReplayCache:
    """Bounded TTL cache of recently verified request (timestamp, nonce) pairs."""

    def __init__(
        self,
        *,
        ttl_seconds: float = DEFAULT_FEISHU_SIGNATURE_REPLAY_TTL_SECONDS,
        max_entries: int = DEFAULT_FEISHU_SIGNATURE_REPLAY_MAX_ENTRIES,
    ) -> None:
        if not math.isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive and finite.")
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1.")
        self._ttl_seconds = float(ttl_seconds)
        self._max_entries = int(max_entries)
        self._entries: OrderedDict[tuple[str, str], float] = OrderedDict()
        self._lock = threading.Lock()

    def record(self, timestamp: str, nonce: str, *, now: float) -> bool:
        """Record a request identity; return False when it was already seen."""
        key = (timestamp, nonce)
        with self._lock:
            for existing_key, expires_at in list(self._entries.items()):
                if expires_at <= now:
                    self._entries.pop(existing_key, None)
            if key in self._entries:
                return False
            self._entries[key] = now + self._ttl_seconds
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
            return True


_DEFAULT_SIGNATURE_REPLAY_CACHE = _FeishuSignatureReplayCache()


def _missing_signature_headers_error() -> FeishuProtocolError:
    return FeishuProtocolError(
        HTTPStatus.UNAUTHORIZED,
        "missing Feishu signature headers",
        code="missing_signature_headers",
    )


def feishu_request_signature(
    timestamp: str,
    nonce: str,
    encrypt_key: str,
    raw_body: bytes,
) -> str:
    """Compute the Feishu v2 request signature over the raw request body."""
    prefix = (timestamp + nonce + encrypt_key).encode("utf-8")
    return hashlib.sha256(prefix + raw_body).hexdigest()


def has_feishu_signature_headers(headers: Mapping[str, str]) -> bool:
    """Return True when any Feishu request-signature header is present."""
    normalized = _normalized_headers(headers)
    return any(name in normalized for name in _SIGNATURE_HEADER_NAMES)


def verify_feishu_request_signature(
    headers: Mapping[str, str],
    raw_body: bytes,
    encrypt_key: str,
    *,
    now: float | None = None,
    max_age_seconds: float = DEFAULT_FEISHU_SIGNATURE_MAX_AGE_SECONDS,
    replay_cache: _FeishuSignatureReplayCache | None = None,
) -> None:
    """Validate Feishu signature timing, replay state, and raw body digest."""
    if not math.isfinite(max_age_seconds) or max_age_seconds <= 0:
        raise ValueError("max_age_seconds must be positive and finite.")
    normalized = _normalized_headers(headers)
    values = [normalized.get(name) for name in _SIGNATURE_HEADER_NAMES]
    present_count = sum(1 for value in values if value is not None and value.strip())
    if present_count != len(_SIGNATURE_HEADER_NAMES):
        raise _missing_signature_headers_error()
    timestamp = str(values[0]).strip()
    nonce = str(values[1]).strip()
    provided = str(values[2]).strip().lower()
    expected = feishu_request_signature(timestamp, nonce, encrypt_key, raw_body)
    if not _constant_time_text_equal(provided, expected):
        raise FeishuProtocolError(
            HTTPStatus.UNAUTHORIZED,
            "invalid Feishu request signature",
            code="invalid_signature",
        )
    if not (1 <= len(timestamp) <= 16 and timestamp.isascii() and timestamp.isdigit()):
        raise FeishuProtocolError(
            HTTPStatus.UNAUTHORIZED,
            "invalid Feishu request timestamp",
            code="invalid_signature_timestamp",
        )
    current_time = time.time() if now is None else float(now)
    if not math.isfinite(current_time):
        raise ValueError("now must be finite.")
    if abs(current_time - int(timestamp)) > max_age_seconds:
        raise FeishuProtocolError(
            HTTPStatus.UNAUTHORIZED,
            "Feishu request timestamp is outside the allowed freshness window",
            code="invalid_signature_timestamp",
        )
    cache = (
        replay_cache
        if replay_cache is not None
        else _DEFAULT_SIGNATURE_REPLAY_CACHE
    )
    if not cache.record(timestamp, nonce, now=current_time):
        raise FeishuProtocolError(
            HTTPStatus.UNAUTHORIZED,
            "Feishu request nonce was already used",
            code="replayed_signature",
        )


def _aes_key(encrypt_key: str) -> bytes:
    if not encrypt_key:
        raise ValueError("Feishu encrypt key must not be empty.")
    return hashlib.sha256(encrypt_key.encode("utf-8")).digest()


def encrypt_feishu_payload(
    payload: Mapping[str, Any],
    encrypt_key: str,
    *,
    iv: bytes | None = None,
) -> str:
    """Encrypt a Feishu JSON payload using AES-256-CBC with PKCS7 padding."""
    if not isinstance(payload, Mapping):
        raise TypeError("Feishu payload must be a mapping.")
    resolved_iv = os.urandom(16) if iv is None else bytes(iv)
    if len(resolved_iv) != 16:
        raise ValueError("AES-CBC IV must be 16 bytes.")
    plaintext = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    pad_length = 16 - (len(plaintext) % 16)
    padded = plaintext + bytes([pad_length]) * pad_length
    cipher = Cipher(algorithms.AES(_aes_key(encrypt_key)), modes.CBC(resolved_iv))
    encryptor = cipher.encryptor()
    ciphertext = encryptor.update(padded) + encryptor.finalize()
    return base64.b64encode(resolved_iv + ciphertext).decode("ascii")


def decrypt_feishu_payload(encrypted: str, encrypt_key: str) -> dict[str, Any]:
    """Decrypt and validate a base64 Feishu encrypted payload."""
    if not isinstance(encrypted, str) or not encrypted.strip():
        raise FeishuProtocolError(
            HTTPStatus.BAD_REQUEST,
            "invalid encrypted Feishu payload",
            code="invalid_encrypted_payload",
        )
    try:
        raw = base64.b64decode(encrypted.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error, ValueError) as exc:
        raise FeishuProtocolError(
            HTTPStatus.BAD_REQUEST,
            "invalid encrypted Feishu payload",
            code="invalid_encrypted_payload",
        ) from exc
    if len(raw) < 32 or len(raw) % 16 != 0:
        raise FeishuProtocolError(
            HTTPStatus.BAD_REQUEST,
            "invalid encrypted Feishu payload",
            code="invalid_encrypted_payload",
        )
    iv = raw[:16]
    ciphertext = raw[16:]
    try:
        decryptor = Cipher(
            algorithms.AES(_aes_key(encrypt_key)),
            modes.CBC(iv),
        ).decryptor()
        padded = decryptor.update(ciphertext) + decryptor.finalize()
        pad_length = padded[-1]
        valid_length = 1 <= pad_length <= 16 and pad_length <= len(padded)
        expected_padding = bytes([pad_length]) * (pad_length if valid_length else 0)
        actual_padding = padded[-pad_length:] if valid_length else b""
        if not (
            valid_length
            and hmac.compare_digest(actual_padding, expected_padding)
        ):
            raise ValueError("invalid PKCS7 padding")
        plaintext = padded[:-pad_length].decode("utf-8")
        loaded = json.loads(plaintext)
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise FeishuProtocolError(
            HTTPStatus.BAD_REQUEST,
            "invalid encrypted Feishu payload",
            code="invalid_encrypted_payload",
        ) from exc
    if not isinstance(loaded, dict):
        raise FeishuProtocolError(
            HTTPStatus.BAD_REQUEST,
            "invalid encrypted Feishu payload",
            code="invalid_encrypted_payload",
        )
    return loaded


def build_signed_feishu_request(
    payload: Mapping[str, Any],
    encrypt_key: str,
    *,
    encrypt: bool = True,
    timestamp: str | None = None,
    nonce: str | None = None,
    iv: bytes | None = None,
) -> tuple[bytes, dict[str, str]]:
    """Build a raw body and Feishu signature headers for a local emulator."""
    resolved_timestamp = timestamp if timestamp is not None else str(int(time.time()))
    resolved_nonce = (
        nonce if nonce is not None else hashlib.sha256(os.urandom(32)).hexdigest()[:16]
    )
    outer: Mapping[str, Any] = (
        {"encrypt": encrypt_feishu_payload(payload, encrypt_key, iv=iv)}
        if encrypt
        else payload
    )
    raw_body = json.dumps(
        outer,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    signature = feishu_request_signature(
        resolved_timestamp,
        resolved_nonce,
        encrypt_key,
        raw_body,
    )
    return raw_body, {
        "Content-Type": "application/json; charset=utf-8",
        "X-Lark-Request-Timestamp": resolved_timestamp,
        "X-Lark-Request-Nonce": resolved_nonce,
        "X-Lark-Signature": signature,
    }


class FeishuApprovalAction(BaseModel):
    """Signed action value embedded in an approval card button."""

    version: Literal["v1"] = "v1"
    run_id: str
    incident_id: str
    approval_packet_hash: str
    decision: Literal["approve", "reject"]
    nonce: str
    issued_at: int
    expires_at: int
    signature: str

    @field_validator(
        "run_id",
        "incident_id",
        "approval_packet_hash",
        "nonce",
        "signature",
    )
    @classmethod
    def _require_non_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("must be a non-empty string")
        return value

    @field_validator("run_id")
    @classmethod
    def _validate_run_id(cls, value: str) -> str:
        if (
            value in {".", ".."}
            or any(ch in value for ch in ("/", "\\", "\x00"))
            or any(ord(ch) < 32 for ch in value)
        ):
            raise ValueError("invalid run_id")
        return value

    @model_validator(mode="after")
    def _validate_window(self) -> FeishuApprovalAction:
        if self.expires_at <= self.issued_at:
            raise ValueError("expires_at must be greater than issued_at")
        return self


def mint_feishu_action_value(
    *,
    run_id: str,
    incident_id: str,
    approval_packet_hash: str,
    decision: Literal["approve", "reject"],
    nonce: str,
    issued_at: int,
    expires_at: int,
    secret: str | bytes,
) -> dict[str, Any]:
    """Create an HMAC-SHA256 signed Feishu card button action value."""
    action = FeishuApprovalAction(
        version="v1",
        run_id=run_id,
        incident_id=incident_id,
        approval_packet_hash=approval_packet_hash,
        decision=decision,
        nonce=nonce,
        issued_at=int(issued_at),
        expires_at=int(expires_at),
        signature="0" * 64,
    )
    payload = action.model_dump(mode="json")
    payload.pop("signature", None)
    signature = hmac.new(
        _secret_bytes(secret),
        _canonical_json_bytes(payload),
        hashlib.sha256,
    ).hexdigest()
    return {**payload, "signature": signature}


def verify_feishu_action_value(
    value: Any,
    *,
    secret: str | bytes,
) -> FeishuApprovalAction:
    """Validate and verify a signed Feishu card button action value."""
    if not isinstance(value, Mapping):
        raise FeishuActionError(
            "invalid_action_value",
            "Approval action value is malformed.",
        )
    try:
        action = FeishuApprovalAction.model_validate(dict(value))
    except ValidationError as exc:
        raise FeishuActionError(
            "invalid_action_value",
            "Approval action value is malformed.",
        ) from exc
    unsigned = action.model_dump(mode="json")
    unsigned.pop("signature", None)
    expected = hmac.new(
        _secret_bytes(secret),
        _canonical_json_bytes(unsigned),
        hashlib.sha256,
    ).hexdigest()
    if not _constant_time_text_equal(action.signature.strip().lower(), expected):
        raise FeishuActionError(
            "invalid_action_signature",
            "Approval action signature is invalid.",
        )
    return action


def _safe_text(value: Any, limit: int = _MAX_CARD_TEXT_CHARS) -> str:
    if value is None:
        return ""
    collapsed = " ".join(str(value).split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: max(0, limit - 3)] + "..."


def _card_markdown(lines: Iterable[str], limit: int = 3000) -> str:
    content = "\n".join(line for line in lines if line)
    if not content:
        content = "No details available."
    if len(content) <= limit:
        return content
    return content[: max(0, limit - 3)] + "..."


def _format_timestamp(epoch_seconds: int) -> str:
    return datetime.fromtimestamp(int(epoch_seconds), tz=UTC).isoformat()


def build_feishu_approval_card(
    *,
    run_id: str,
    incident_id: str,
    approval_packet_hash: str,
    packet: ApprovalPacket,
    issued_at: int,
    expires_at: int,
    approve_nonce: str,
    reject_nonce: str,
    approval_secret: str | bytes,
) -> dict[str, Any]:
    """Build a Feishu Card JSON 2.0 message with signed approve/reject buttons."""
    approve_value = mint_feishu_action_value(
        run_id=run_id,
        incident_id=incident_id,
        approval_packet_hash=approval_packet_hash,
        decision="approve",
        nonce=approve_nonce,
        issued_at=issued_at,
        expires_at=expires_at,
        secret=approval_secret,
    )
    reject_value = mint_feishu_action_value(
        run_id=run_id,
        incident_id=incident_id,
        approval_packet_hash=approval_packet_hash,
        decision="reject",
        nonce=reject_nonce,
        issued_at=issued_at,
        expires_at=expires_at,
        secret=approval_secret,
    )
    rca = packet.rca_report
    patched_files = list(getattr(rca, "patched_files", []) or [])
    if not patched_files:
        patched_files = list(
            getattr(packet.shadow_verification, "changed_files", []) or []
        )
    rendered_files = ", ".join(_safe_text(name, 120) for name in patched_files[:6])
    if len(patched_files) > 6:
        rendered_files += f" (+{len(patched_files) - 6} more)"
    if not rendered_files:
        rendered_files = "(none)"

    content = _card_markdown(
        [
            f"**Incident:** {_safe_text(incident_id, 160)}",
            f"**Run:** {_safe_text(run_id, 160)}",
            f"**Proposed fix:** {_safe_text(rca.proposed_fix_summary, 700)}",
            f"**Patched files:** {rendered_files}",
            f"**Approval packet:** `{approval_packet_hash[:12]}`",
            f"**Action expires:** {_format_timestamp(expires_at)}",
            "",
            "Approve promotes the verified patch. Reject records feedback and grants 8 extra turns.",
        ]
    )
    return {
        "schema": "2.0",
        "config": {"update_multi": True},
        "header": {
            "title": {
                "tag": "plain_text",
                "content": f"Approval required - {_safe_text(run_id, 80)}",
            },
            "template": "orange",
        },
        "body": {
            "elements": [
                {"tag": "markdown", "content": content},
                {
                    "tag": "button",
                    "text": {"tag": "plain_text", "content": "Approve"},
                    "type": "primary",
                    "behaviors": [
                        {"type": "callback", "value": approve_value},
                    ],
                },
                {
                    "tag": "button",
                    "text": {"tag": "plain_text", "content": "Reject"},
                    "type": "danger",
                    "behaviors": [
                        {"type": "callback", "value": reject_value},
                    ],
                },
            ]
        },
    }


def build_feishu_status_card(
    *,
    title: str,
    template: str,
    lines: Iterable[str],
) -> dict[str, Any]:
    """Build a Feishu Card JSON 2.0 status card without action buttons."""
    return {
        "schema": "2.0",
        "config": {"update_multi": True},
        "header": {
            "title": {
                "tag": "plain_text",
                "content": _safe_text(title, 80),
            },
            "template": template,
        },
        "body": {
            "elements": [
                {"tag": "markdown", "content": _card_markdown(lines)},
            ]
        },
    }


def _callback_response(
    *,
    toast_type: str,
    toast_content: str,
    title: str,
    template: str,
    lines: Iterable[str],
) -> FeishuResponse:
    return FeishuResponse(
        status=int(HTTPStatus.OK),
        payload={
            "toast": {
                "type": toast_type,
                "content": _safe_text(toast_content, 180),
            },
            "card": {
                "type": "raw",
                "data": build_feishu_status_card(
                    title=title,
                    template=template,
                    lines=lines,
                ),
            },
        },
    )


def ensure_action_not_expired(action: FeishuApprovalAction, now_ts: int) -> None:
    """Raise when a signed card action is at or past its expiry boundary."""
    if now_ts >= action.expires_at:
        raise FeishuActionExpiredError(
            "action_expired",
            "Approval action has expired.",
        )


class FeishuCardSender(Protocol):
    """Boundary for sending an interactive Feishu card to a chat."""

    def send_card(
        self,
        chat_id: str,
        card: Mapping[str, Any],
        *,
        uuid: str | None = None,
    ) -> str: ...


class _RejectRedirectsHandler(urllib.request.HTTPRedirectHandler):
    """Reject every redirect so authorization headers never cross origins."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request:
        del newurl
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"Feishu API redirects are disabled (HTTP {code})",
            headers,
            fp,
        )


def _read_bounded_body(stream: Any, max_bytes: int) -> bytes:
    raw = stream.read(max_bytes + 1)
    if raw is None:
        return b""
    if len(raw) > max_bytes:
        raise FeishuApiError(
            f"Feishu API response exceeded maximum size of {max_bytes} bytes",
            code="response_too_large",
        )
    return bytes(raw)


class FeishuOpenApiClient:
    """Minimal Feishu OpenAPI client for tenant auth and card messages."""

    def __init__(
        self,
        config: FeishuConfig,
        *,
        timeout_seconds: float = 10.0,
        max_response_bytes: int = DEFAULT_FEISHU_API_RESPONSE_MAX_BYTES,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        if max_response_bytes <= 0:
            raise ValueError("max_response_bytes must be positive.")
        self.config = config
        self._base_url = config.api_base_url.rstrip("/")
        self._timeout = float(timeout_seconds)
        self._max_response_bytes = int(max_response_bytes)
        self._opener = urllib.request.build_opener(_RejectRedirectsHandler())
        self._token_lock = threading.Lock()
        self._tenant_token_value: str | None = None
        self._tenant_token_expires_at = 0.0

    def _redact(self, text: str) -> str:
        secrets = [
            self.config.app_secret,
            self.config.verification_token,
            self.config.encrypt_key,
        ]
        if self._tenant_token_value:
            secrets.append(self._tenant_token_value)
        return _redact_text(text, secrets)

    def _request_json(
        self,
        url: str,
        payload: Mapping[str, Any],
        headers: Mapping[str, str],
    ) -> tuple[int, dict[str, Any]]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request_headers = {
            "Content-Type": "application/json; charset=utf-8",
            **headers,
        }
        request = urllib.request.Request(
            url,
            data=body,
            headers=request_headers,
            method="POST",
        )
        try:
            with self._opener.open(request, timeout=self._timeout) as response:
                status = int(response.status)
                if 300 <= status < 400:
                    raise FeishuApiError(
                        f"Feishu API redirects are disabled (HTTP {status})",
                        code="redirect_blocked",
                    )
                raw = _read_bounded_body(response, self._max_response_bytes)
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            try:
                if 300 <= status < 400:
                    raise FeishuApiError(
                        f"Feishu API redirects are disabled (HTTP {status})",
                        code="redirect_blocked",
                    ) from exc
                raw = _read_bounded_body(exc, self._max_response_bytes)
            finally:
                exc.close()
        except (
            urllib.error.URLError,
            OSError,
            TimeoutError,
            http.client.HTTPException,
        ) as exc:
            raise FeishuApiError(
                f"Feishu API request failed: {type(exc).__name__}",
                code="network_error",
            ) from exc
        try:
            decoded = json.loads(raw.decode("utf-8")) if raw else {}
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise FeishuApiError(
                f"Feishu API returned invalid JSON (HTTP {status})",
                code="invalid_response",
            ) from exc
        if not isinstance(decoded, dict):
            raise FeishuApiError(
                f"Feishu API returned a non-object response (HTTP {status})",
                code="invalid_response",
            )
        return status, decoded

    def _api_message(self, status: int, payload: Mapping[str, Any]) -> str:
        parts = [f"HTTP {status}"]
        code = payload.get("code")
        if isinstance(code, int):
            parts.append(f"code {code}")
        message = payload.get("msg")
        if isinstance(message, str) and message.strip():
            parts.append(_safe_text(self._redact(message), 180))
        return ", ".join(parts)

    def _invalidate_tenant_token(self, rejected_token: str | None = None) -> None:
        with self._token_lock:
            if rejected_token is None or self._tenant_token_value == rejected_token:
                self._tenant_token_value = None
                self._tenant_token_expires_at = 0.0

    def _tenant_access_token(self, *, force_refresh: bool = False) -> str:
        with self._token_lock:
            now = time.time()
            if (
                not force_refresh
                and self._tenant_token_value
                and now < self._tenant_token_expires_at
            ):
                return self._tenant_token_value
            status, payload = self._request_json(
                f"{self._base_url}/open-apis/auth/v3/tenant_access_token/internal",
                {
                    "app_id": self.config.app_id,
                    "app_secret": self.config.app_secret,
                },
                {},
            )
            token = payload.get("tenant_access_token")
            if status != 200 or payload.get("code") != 0 or not isinstance(token, str) or not token:
                raise FeishuApiError(
                    "Feishu tenant token request failed "
                    f"({self._api_message(status, payload)})",
                    code="tenant_token_failed",
                )
            expire_raw = payload.get("expire", 7200)
            try:
                expire_seconds = float(expire_raw)
            except (TypeError, ValueError):
                expire_seconds = 7200.0
            if expire_seconds <= 0:
                expire_seconds = 60.0
            refresh_margin = min(60.0, expire_seconds * 0.1)
            self._tenant_token_value = token
            self._tenant_token_expires_at = now + max(1.0, expire_seconds - refresh_margin)
            return token

    def send_card(
        self,
        chat_id: str,
        card: Mapping[str, Any],
        *,
        uuid: str | None = None,
    ) -> str:
        """Send one interactive card and return the Feishu message_id."""
        if not isinstance(chat_id, str) or not chat_id.strip():
            raise ValueError("chat_id must be a non-empty string.")
        if not isinstance(card, Mapping):
            raise TypeError("card must be a mapping.")
        payload: dict[str, Any] = {
            "receive_id": chat_id,
            "msg_type": "interactive",
            "content": json.dumps(card, ensure_ascii=False, separators=(",", ":")),
        }
        if uuid is not None:
            if not isinstance(uuid, str) or not uuid.strip():
                raise ValueError("uuid must be a non-empty string when provided.")
            payload["uuid"] = uuid
        url = f"{self._base_url}/open-apis/im/v1/messages?receive_id_type=chat_id"
        last_error: FeishuApiError | None = None
        for attempt in range(2):
            token = self._tenant_access_token(force_refresh=attempt > 0)
            status, response = self._request_json(
                url,
                payload,
                {"Authorization": f"Bearer {token}"},
            )
            code = response.get("code")
            if attempt == 0 and (
                status == 401 or code in _INVALID_TENANT_TOKEN_CODES
            ):
                self._invalidate_tenant_token(token)
                last_error = FeishuApiError(
                    "Feishu card send failed "
                    f"({self._api_message(status, response)})",
                    code="card_send_failed",
                )
                continue
            if status != 200 or code != 0:
                raise FeishuApiError(
                    "Feishu card send failed "
                    f"({self._api_message(status, response)})",
                    code="card_send_failed",
                )
            data = response.get("data")
            message_id = data.get("message_id") if isinstance(data, dict) else None
            if not isinstance(message_id, str) or not message_id.strip():
                raise FeishuApiError(
                    "Feishu card send returned no message_id",
                    code="missing_message_id",
                )
            return message_id
        assert last_error is not None
        raise last_error


@dataclass(frozen=True)
class _CallbackContext:
    route: str
    event_type: str | None = None
    event_id: str | None = None
    run_id: str | None = None
    incident_id: str | None = None
    approval_packet_hash: str | None = None
    decision: str | None = None
    nonce: str | None = None
    actor: str | None = None
    chat_id: str | None = None
    message_id: str | None = None


def _clean_audit_value(value: Any) -> str | None:
    if value is None:
        return None
    cleaned = _safe_text(value, _MAX_AUDIT_FIELD_CHARS)
    return cleaned or None


class FeishuCallbackAuditLog:
    """Append-only audit trail for Feishu callback attempts and outcomes."""

    def __init__(self, runs_dir: Path) -> None:
        self.runs_dir = Path(runs_dir).resolve()
        self.path = self.runs_dir / CALLBACK_AUDIT_FILENAME

    def append(
        self,
        *,
        outcome: str,
        reason: str,
        route: str,
        context: _CallbackContext | None = None,
        phase: str = "response",
        now: datetime | None = None,
        detail: str | None = None,
    ) -> None:
        timestamp = datetime.now(UTC) if now is None else now
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=UTC)
        else:
            timestamp = timestamp.astimezone(UTC)
        record: dict[str, Any] = {
            "ts": timestamp.isoformat(),
            "route": _safe_text(route, 120),
            "phase": phase,
            "outcome": _safe_text(outcome, 64),
            "reason": _safe_text(reason, 120),
        }
        if context is not None:
            channel = "feishu" if context.event_type == _CARD_ACTION_EVENT else None
            for field_name, field_value in (
                ("event_type", context.event_type),
                ("event_id", context.event_id),
                ("run_id", context.run_id),
                ("incident_id", context.incident_id),
                ("approval_packet_hash", context.approval_packet_hash),
                ("decision", context.decision),
                ("nonce", context.nonce),
                ("actor", context.actor),
                ("channel", channel),
                ("chat_id", context.chat_id),
                ("message_id", context.message_id),
            ):
                cleaned = _clean_audit_value(field_value)
                if cleaned:
                    record[field_name] = cleaned
        if detail:
            cleaned_detail = _clean_audit_value(detail)
            if cleaned_detail:
                record["detail"] = cleaned_detail
        line = json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
        with exclusive_file_lock("feishu-callback-audit", self.path):
            self.runs_dir.mkdir(parents=True, exist_ok=True)
            needs_separator = False
            try:
                if self.path.stat().st_size > 0:
                    with self.path.open("rb") as probe:
                        probe.seek(-1, os.SEEK_END)
                        needs_separator = probe.read(1) != b"\n"
            except FileNotFoundError:
                pass
            with self.path.open("ab") as handle:
                if needs_separator:
                    handle.write(b"\n")
                handle.write(line.encode("utf-8"))
                handle.flush()
                os.fsync(handle.fileno())


def _is_safe_run_id(run_id: str) -> bool:
    return bool(
        run_id
        and run_id.strip()
        and run_id not in {".", ".."}
        and not any(ch in run_id for ch in ("/", "\\", "\x00"))
        and not any(ord(ch) < 32 for ch in run_id)
    )


def _load_approval_packet_for_run(
    runs_dir: Path,
    run_id: str,
    state: RunState,
) -> ApprovalPacket:
    raw_packet = state.metadata.get("approval_packet")
    if isinstance(raw_packet, dict):
        return ApprovalPacket.model_validate(raw_packet)
    packet_file = runs_dir / run_id / "approval_packet.json"
    if packet_file.is_file():
        return ApprovalPacket.model_validate_json(
            packet_file.read_text(encoding="utf-8")
        )
    raise FileNotFoundError(f"ApprovalPacket not found for Run {run_id!r}.")


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


def _read_notification_marker(path: Path) -> dict[str, Any] | None:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return loaded if isinstance(loaded, dict) else None


def _notification_marker_is_active(
    marker: Mapping[str, Any],
    now_ts: int,
) -> bool:
    expires_at = marker.get("expires_at")
    if isinstance(expires_at, bool) or not isinstance(expires_at, (int, float)):
        return False
    if isinstance(expires_at, float) and not math.isfinite(expires_at):
        return False
    return now_ts < expires_at


def _notification_fingerprint(
    *,
    run_id: str,
    incident_id: str,
    approval_packet_hash: str,
    turn: int,
    rejection_count: int,
    chat_id: str,
    approval_secret: str | bytes,
) -> str:
    payload = {
        "run_id": run_id,
        "incident_id": incident_id,
        "approval_packet_hash": approval_packet_hash,
        "turn": int(turn),
        "rejection_count": int(rejection_count),
        "chat_id": chat_id,
        "approval_secret_fingerprint": hashlib.sha256(
            _secret_bytes(approval_secret)
        ).hexdigest(),
    }
    return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def _approval_reason(decision: str) -> str:
    if decision == "approve":
        return "Approved via Feishu approval card."
    return "Rejected via Feishu approval card."


def _outcome_status_lines(
    record: Mapping[str, Any],
    outcome: Mapping[str, Any],
) -> list[str]:
    lines = [
        f"**Run:** {_safe_text(record.get('run_id'), 120)}",
        f"**Incident:** {_safe_text(record.get('incident_id'), 120)}",
        f"**Decision:** {_safe_text(record.get('decision'), 20)}",
        f"**Actor:** {_safe_text(record.get('actor'), 120)}",
        f"**Status:** {_safe_text(outcome.get('status'), 40)}",
    ]
    if record.get("decision") == "reject":
        lines.append(f"**Rejection count:** {outcome.get('rejection_count')}")
        lines.append(f"**Max turns:** {outcome.get('max_turns')}")
        reason = record.get("reason")
        if isinstance(reason, str) and reason.strip():
            lines.append(f"**Reason:** {_safe_text(reason, 300)}")
    promotion = outcome.get("promotion")
    if isinstance(promotion, Mapping):
        mode = promotion.get("promotion_mode")
        if mode:
            lines.append(f"**Promotion mode:** {_safe_text(mode, 40)}")
        commit_sha = promotion.get("commit_sha")
        if isinstance(commit_sha, str) and commit_sha:
            lines.append(f"**Commit:** `{_safe_text(commit_sha, 64)}`")
        lines.append(
            f"**dbt checks:** run={'ok' if promotion.get('dbt_run_ok') else 'failed'}, "
            f"test={'ok' if promotion.get('dbt_test_ok') else 'failed'}"
        )
        pr_url = promotion.get("pr_url")
        if isinstance(pr_url, str) and pr_url:
            lines.append(f"**PR:** {_safe_text(pr_url, 200)}")
    lines.append(f"**Decision nonce:** `{_safe_text(record.get('nonce'), 80)}`")
    return lines


def _applied_response(result: ApprovalDecisionResult) -> FeishuResponse:
    record = result.record.model_dump(mode="json")
    outcome = result.outcome.model_dump(mode="json")
    if result.record.decision == "approve":
        return _callback_response(
            toast_type="success",
            toast_content="Fix approved and promoted.",
            title=f"Approval approved - {result.record.run_id}",
            template="green",
            lines=_outcome_status_lines(record, outcome),
        )
    return _callback_response(
        toast_type="success",
        toast_content="Fix rejected; feedback recorded.",
        title=f"Fix rejected - {result.record.run_id}",
        template="red",
        lines=_outcome_status_lines(record, outcome),
    )


def _replay_response(
    record: Mapping[str, Any],
    outcome: Mapping[str, Any],
) -> FeishuResponse:
    return _callback_response(
        toast_type="info",
        toast_content="Approval action was already applied.",
        title=f"Already processed - {_safe_text(record.get('run_id'), 60)}",
        template="grey",
        lines=_outcome_status_lines(record, outcome),
    )


def _expired_response(action: FeishuApprovalAction) -> FeishuResponse:
    return _callback_response(
        toast_type="warning",
        toast_content="This approval action has expired.",
        title=f"Approval action expired - {_safe_text(action.run_id, 50)}",
        template="yellow",
        lines=[
            f"**Run:** {_safe_text(action.run_id, 120)}",
            f"**Decision:** {_safe_text(action.decision, 20)}",
            f"**Expired at:** {_format_timestamp(action.expires_at)}",
            "No Run state was changed.",
        ],
    )


class FeishuApprovalAdapter:
    """Validate Feishu callbacks and apply signed card actions exactly once."""

    def __init__(
        self,
        *,
        config: FeishuConfig,
        approval_secret: str | bytes,
        runs_dir: Path,
        resolve_service: Callable[[str], PromotionService],
        clock: Callable[[], float] = time.time,
        audit_log: FeishuCallbackAuditLog | None = None,
        signature_max_age_seconds: float = DEFAULT_FEISHU_SIGNATURE_MAX_AGE_SECONDS,
    ) -> None:
        if (
            not math.isfinite(signature_max_age_seconds)
            or signature_max_age_seconds <= 0
        ):
            raise ValueError("signature_max_age_seconds must be positive and finite.")
        self.config = config
        self._approval_secret = _secret_bytes(approval_secret)
        self.runs_dir = Path(runs_dir).resolve()
        self._resolve_service = resolve_service
        self._clock = clock
        self._signature_max_age_seconds = float(signature_max_age_seconds)
        self._signature_replay_cache = _FeishuSignatureReplayCache()
        self._audit = (
            audit_log
            if audit_log is not None
            else FeishuCallbackAuditLog(self.runs_dir)
        )

    def _redact_secrets(self, text: str) -> str:
        secrets = [
            self.config.app_secret,
            self.config.verification_token,
            self.config.encrypt_key,
        ]
        try:
            approval_secret_text = self._approval_secret.decode("utf-8")
        except UnicodeDecodeError:
            approval_secret_text = ""
        if approval_secret_text:
            secrets.append(approval_secret_text)
        return _redact_text(text, secrets)

    def _audit_response(
        self,
        *,
        outcome: str,
        reason: str,
        context: _CallbackContext,
        response: FeishuResponse,
        phase: str = "response",
        detail: str | None = None,
    ) -> FeishuResponse:
        self._audit.append(
            outcome=outcome,
            reason=reason,
            route=context.route,
            context=context,
            phase=phase,
            detail=detail,
        )
        return response

    def _protocol_failure(
        self,
        context: _CallbackContext,
        exc: FeishuProtocolError,
        *,
        phase: str,
    ) -> FeishuResponse:
        response = FeishuResponse(
            status=exc.status,
            payload={"error": exc.message, "code": exc.code},
        )
        return self._audit_response(
            outcome="rejected",
            reason=exc.code,
            context=context,
            response=response,
            phase=phase,
        )

    def _reject_business(
        self,
        context: _CallbackContext,
        *,
        reason: str,
        message: str,
        detail: str | None = None,
    ) -> FeishuResponse:
        lines = [f"**Reason:** {_safe_text(message, 220)}"]
        if context.run_id:
            lines.append(f"**Run:** {_safe_text(context.run_id, 120)}")
        lines.append("No Run state was changed.")
        response = _callback_response(
            toast_type="error",
            toast_content="Approval action rejected.",
            title="Approval action rejected",
            template="red",
            lines=lines,
        )
        return self._audit_response(
            outcome="rejected",
            reason=reason,
            context=context,
            response=response,
            detail=detail,
        )

    def _parse_outer_json(self, raw_body: bytes) -> dict[str, Any]:
        try:
            decoded = raw_body.decode("utf-8")
            loaded = json.loads(decoded)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
            raise FeishuProtocolError(
                HTTPStatus.BAD_REQUEST,
                "request body must be valid JSON",
                code="invalid_json",
            ) from exc
        if not isinstance(loaded, dict):
            raise FeishuProtocolError(
                HTTPStatus.BAD_REQUEST,
                "request body must be a JSON object",
                code="invalid_json",
            )
        return loaded

    def _decode_body(self, raw_body: bytes) -> dict[str, Any]:
        loaded = self._parse_outer_json(raw_body)
        if "encrypt" in loaded:
            encrypted = loaded.get("encrypt")
            if not isinstance(encrypted, str):
                raise FeishuProtocolError(
                    HTTPStatus.BAD_REQUEST,
                    "invalid Feishu encrypted payload",
                    code="invalid_encrypted_payload",
                )
            return decrypt_feishu_payload(encrypted, self.config.encrypt_key)
        return loaded

    def _token_matches(self, token: str | None) -> bool:
        return (
            isinstance(token, str)
            and bool(token.strip())
            and _constant_time_text_equal(
                token.strip(),
                self.config.verification_token,
            )
        )

    def _handle_url_verification(
        self,
        *,
        context: _CallbackContext,
        payload: Mapping[str, Any],
        token: str | None,
    ) -> FeishuResponse:
        if not self._token_matches(token):
            exc = FeishuProtocolError(
                HTTPStatus.UNAUTHORIZED,
                "invalid Feishu verification token",
                code="invalid_verification_token",
            )
            return self._protocol_failure(context, exc, phase="verification")
        challenge = payload.get("challenge")
        if not isinstance(challenge, str) or not challenge:
            exc = FeishuProtocolError(
                HTTPStatus.BAD_REQUEST,
                "missing Feishu verification challenge",
                code="invalid_verification_challenge",
            )
            return self._protocol_failure(context, exc, phase="verification")
        response = FeishuResponse(
            status=int(HTTPStatus.OK),
            payload={"challenge": challenge},
        )
        return self._audit_response(
            outcome="verified",
            reason="url_verification",
            context=context,
            response=response,
            phase="verification",
        )

    def handle(
        self,
        route: str,
        headers: Mapping[str, str],
        raw_body: bytes,
    ) -> FeishuResponse:
        """Validate and handle one Feishu event or card callback request."""
        path = urlsplit(route).path
        context = _CallbackContext(route=path)
        normalized_headers = _normalized_headers(headers)
        signature_present = has_feishu_signature_headers(normalized_headers)
        if signature_present:
            try:
                verify_feishu_request_signature(
                    normalized_headers,
                    raw_body,
                    self.config.encrypt_key,
                    now=float(self._clock()),
                    max_age_seconds=self._signature_max_age_seconds,
                    replay_cache=self._signature_replay_cache,
                )
            except FeishuProtocolError as exc:
                return self._protocol_failure(context, exc, phase="signature")

        try:
            outer = self._parse_outer_json(raw_body)
        except FeishuProtocolError as exc:
            return self._protocol_failure(context, exc, phase="decode")
        if "encrypt" in outer:
            if not signature_present:
                return self._protocol_failure(
                    context,
                    _missing_signature_headers_error(),
                    phase="signature",
                )
            encrypted = outer.get("encrypt")
            if not isinstance(encrypted, str):
                exc = FeishuProtocolError(
                    HTTPStatus.BAD_REQUEST,
                    "invalid Feishu encrypted payload",
                    code="invalid_encrypted_payload",
                )
                return self._protocol_failure(context, exc, phase="decode")
            try:
                payload = decrypt_feishu_payload(encrypted, self.config.encrypt_key)
            except FeishuProtocolError as exc:
                return self._protocol_failure(context, exc, phase="decode")
        else:
            payload = outer

        header = payload.get("header")
        header_map: Mapping[str, Any] = header if isinstance(header, Mapping) else {}
        event_type = _first_nonblank(header_map.get("event_type"), payload.get("type"))
        event_id = _first_nonblank(header_map.get("event_id"), payload.get("event_id"))
        token = _first_nonblank(header_map.get("token"), payload.get("token"))
        context = replace(context, event_type=event_type, event_id=event_id)

        if event_type == "url_verification":
            return self._handle_url_verification(
                context=context,
                payload=payload,
                token=token,
            )

        if not signature_present:
            return self._protocol_failure(
                context,
                _missing_signature_headers_error(),
                phase="signature",
            )

        if not self._token_matches(token):
            exc = FeishuProtocolError(
                HTTPStatus.UNAUTHORIZED,
                "invalid Feishu verification token",
                code="invalid_verification_token",
            )
            return self._protocol_failure(context, exc, phase="verification")

        if event_type is None:
            exc = FeishuProtocolError(
                HTTPStatus.BAD_REQUEST,
                "missing Feishu event type",
                code="invalid_event_payload",
            )
            return self._protocol_failure(context, exc, phase="event")

        if event_type != _CARD_ACTION_EVENT:
            response = FeishuResponse(
                status=int(HTTPStatus.OK),
                payload={"msg": "ignored"},
            )
            return self._audit_response(
                outcome="ignored",
                reason="unsupported_event_type",
                context=context,
                response=response,
                phase="event",
            )

        if payload.get("schema") != "2.0":
            exc = FeishuProtocolError(
                HTTPStatus.BAD_REQUEST,
                "unsupported Feishu event schema",
                code="unsupported_schema",
            )
            return self._protocol_failure(context, exc, phase="event")

        return self._handle_card_action(context, payload)

    def _handle_card_action(
        self,
        context: _CallbackContext,
        payload: Mapping[str, Any],
    ) -> FeishuResponse:
        event = payload.get("event")
        if not isinstance(event, Mapping):
            exc = FeishuProtocolError(
                HTTPStatus.BAD_REQUEST,
                "invalid Feishu card action payload",
                code="invalid_card_action",
            )
            return self._protocol_failure(context, exc, phase="event")
        action_raw = event.get("action")
        event_context = event.get("context")
        if not isinstance(action_raw, Mapping) or not isinstance(event_context, Mapping):
            exc = FeishuProtocolError(
                HTTPStatus.BAD_REQUEST,
                "invalid Feishu card action payload",
                code="invalid_card_action",
            )
            return self._protocol_failure(context, exc, phase="event")

        chat_id = _first_nonblank(event_context.get("open_chat_id"))
        message_id = _first_nonblank(event_context.get("open_message_id"))
        operator = event.get("operator")
        actor: str | None = None
        if isinstance(operator, Mapping):
            actor = _first_nonblank(
                operator.get("open_id"),
                operator.get("user_id"),
                operator.get("union_id"),
            )
        context = replace(
            context,
            actor=actor,
            chat_id=chat_id,
            message_id=message_id,
        )

        action_tag = _first_nonblank(action_raw.get("tag"))
        if action_tag != "button":
            return self._reject_business(
                context,
                reason="invalid_card_action_tag",
                message="Card action type is not supported.",
            )
        if chat_id != self.config.approval_chat_id:
            return self._reject_business(
                context,
                reason="chat_mismatch",
                message="Action was sent from an unexpected chat.",
            )
        if actor is None:
            return self._reject_business(
                context,
                reason="missing_actor",
                message="Action has no operator identity.",
            )

        action_value = action_raw.get("value")
        if isinstance(action_value, str):
            try:
                action_value = json.loads(action_value)
            except (ValueError, RecursionError):
                return self._reject_business(
                    context,
                    reason="invalid_action_value",
                    message="Approval action value is malformed.",
                )
        try:
            action = verify_feishu_action_value(
                action_value,
                secret=self._approval_secret,
            )
        except FeishuActionError as exc:
            return self._reject_business(
                context,
                reason=exc.code,
                message=exc.message,
            )

        context = replace(
            context,
            run_id=action.run_id,
            incident_id=action.incident_id,
            approval_packet_hash=action.approval_packet_hash,
            decision=action.decision,
            nonce=action.nonce,
        )
        expected_reason = _approval_reason(action.decision)
        store = FileApprovalStore(self.runs_dir, action.run_id)
        existing = store.get_decision(action.nonce)
        if existing is not None:
            if (
                existing.run_id != action.run_id
                or existing.incident_id != action.incident_id
                or existing.approval_packet_hash != action.approval_packet_hash
                or existing.decision != action.decision
                or existing.actor != actor
                or existing.channel != "feishu"
                or existing.reason != expected_reason
            ):
                return self._reject_business(
                    context,
                    reason="nonce_conflict",
                    message="Approval action conflicts with an existing decision.",
                )
            response = _replay_response(
                existing.model_dump(mode="json"),
                existing.outcome,
            )
            return self._audit_response(
                outcome="replayed",
                reason="already_applied",
                context=context,
                response=response,
            )

        now_ts = int(self._clock())
        try:
            ensure_action_not_expired(action, now_ts)
        except FeishuActionExpiredError:
            response = _expired_response(action)
            return self._audit_response(
                outcome="expired",
                reason="action_expired",
                context=context,
                response=response,
            )

        token = mint_approval_token(
            ApprovalTokenClaims(
                run_id=action.run_id,
                incident_id=action.incident_id,
                approval_packet_hash=action.approval_packet_hash,
                decision=action.decision,
                nonce=action.nonce,
                actor=actor,
                channel="feishu",
                reason=expected_reason,
                issued_at=now_ts,
                expires_at=action.expires_at,
            ),
            secret=self._approval_secret,
        )
        decision_now = datetime.fromtimestamp(now_ts, tz=UTC)
        try:
            service = self._resolve_service(action.run_id)
            result = apply_approval_decision(
                service,
                action.run_id,
                token,
                secret=self._approval_secret,
                now=decision_now,
            )
        except ApprovalTokenError as exc:
            return self._reject_business(
                context,
                reason="decision_unauthorized",
                message="Approval decision could not be verified.",
                detail=self._redact_secrets(str(exc)),
            )
        except FileNotFoundError:
            return self._reject_business(
                context,
                reason="run_not_found",
                message="Run was not found.",
            )
        except (ValueError, TimeoutError) as exc:
            return self._reject_business(
                context,
                reason="decision_conflict",
                message="Run can no longer accept this approval decision.",
                detail=self._redact_secrets(str(exc)),
            )
        except (RuntimeError, PermissionError, subprocess.SubprocessError) as exc:
            return self._reject_business(
                context,
                reason="decision_failed",
                message="Approval decision could not be applied.",
                detail=self._redact_secrets(str(exc)),
            )

        if result.replayed:
            response = _replay_response(
                result.record.model_dump(mode="json"),
                result.outcome.model_dump(mode="json"),
            )
            return self._audit_response(
                outcome="replayed",
                reason="concurrent_replay",
                context=context,
                response=response,
            )

        response = _applied_response(result)
        detail = f"status={result.outcome.status}"
        if result.outcome.rejection_count is not None:
            detail += f";rejection_count={result.outcome.rejection_count}"
        if result.outcome.max_turns is not None:
            detail += f";max_turns={result.outcome.max_turns}"
        return self._audit_response(
            outcome="applied",
            reason=f"{action.decision}_applied",
            context=context,
            response=response,
            detail=detail,
        )


class FeishuApprovalDispatcher:
    """Poll Runs and post one approval card per paused Run state."""

    def __init__(
        self,
        *,
        config: FeishuConfig,
        approval_secret: str | bytes,
        runs_dir: Path,
        sender: FeishuCardSender | None = None,
        poll_interval_seconds: float = DEFAULT_FEISHU_POLL_INTERVAL_SECONDS,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if (
            not math.isfinite(poll_interval_seconds)
            or poll_interval_seconds <= 0
        ):
            raise ValueError("poll_interval_seconds must be positive and finite.")
        self.config = config
        self._approval_secret = _secret_bytes(approval_secret)
        self.runs_dir = Path(runs_dir).resolve()
        self._sender: FeishuCardSender = (
            sender if sender is not None else FeishuOpenApiClient(config)
        )
        self.poll_interval_seconds = float(poll_interval_seconds)
        self._clock = clock
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._thread_lock = threading.Lock()

    def notify_run(self, run_id: str) -> bool:
        """Send a card for a paused Run; return True only when sent now."""
        if not _is_safe_run_id(run_id):
            raise ValueError("invalid run_id")
        store = CheckpointStore(self.runs_dir, run_id)
        try:
            state = store.load_latest()
        except (FileNotFoundError, ValueError):
            return False
        if state.status != "AWAITING_APPROVAL":
            return False
        try:
            packet = _load_approval_packet_for_run(self.runs_dir, run_id, state)
        except (FileNotFoundError, ValueError, OSError):
            logger.warning(
                "Feishu dispatcher skipped Run %s: approval packet unavailable",
                run_id,
            )
            return False

        packet_hash = approval_packet_hash(packet)
        chat_id = self.config.approval_chat_id
        fingerprint = _notification_fingerprint(
            run_id=run_id,
            incident_id=state.incident.incident_id,
            approval_packet_hash=packet_hash,
            turn=state.turn,
            rejection_count=state.rejection_count,
            chat_id=chat_id,
            approval_secret=self._approval_secret,
        )
        marker_path = self.runs_dir / run_id / NOTIFICATION_FILENAME
        with exclusive_file_lock("feishu-notification", marker_path):
            marker = _read_notification_marker(marker_path)
            now_ts = int(self._clock())
            if (
                marker is not None
                and marker.get("fingerprint") == fingerprint
                and isinstance(marker.get("message_id"), str)
                and bool(marker.get("message_id"))
                and _notification_marker_is_active(marker, now_ts)
            ):
                return False

            issued_at = now_ts
            expires_at = issued_at + self.config.action_ttl_seconds
            card_seed = hashlib.sha256(
                f"{fingerprint}:{issued_at}".encode()
            ).hexdigest()
            nonce_prefix = f"feishu-{card_seed[:40]}"
            card = build_feishu_approval_card(
                run_id=run_id,
                incident_id=state.incident.incident_id,
                approval_packet_hash=packet_hash,
                packet=packet,
                issued_at=issued_at,
                expires_at=expires_at,
                approve_nonce=f"{nonce_prefix}-approve",
                reject_nonce=f"{nonce_prefix}-reject",
                approval_secret=self._approval_secret,
            )
            uuid = f"dataops-{card_seed[:40]}"
            try:
                message_id = self._sender.send_card(chat_id, card, uuid=uuid)
                if not isinstance(message_id, str) or not message_id.strip():
                    raise FeishuApiError(
                        "Feishu card send returned no message_id",
                        code="missing_message_id",
                    )
            except (FeishuApiError, OSError, TypeError, ValueError) as exc:
                logger.warning(
                    "Feishu approval card send failed for Run %s: %s",
                    run_id,
                    type(exc).__name__,
                )
                return False

            marker_payload = {
                "schema": "v1",
                "fingerprint": fingerprint,
                "run_id": run_id,
                "incident_id": state.incident.incident_id,
                "approval_packet_hash": packet_hash,
                "turn": state.turn,
                "rejection_count": state.rejection_count,
                "chat_id": chat_id,
                "message_id": message_id,
                "sent_at": issued_at,
                "expires_at": expires_at,
            }
            try:
                _atomic_write_json(marker_path, marker_payload)
            except OSError as exc:
                logger.warning(
                    "Feishu approval marker write failed for Run %s: %s",
                    run_id,
                    type(exc).__name__,
                )
                return False
            return True

    def scan_once(self) -> int:
        """Scan the Runs directory once and return the number of cards sent."""
        if not self.runs_dir.is_dir():
            return 0
        try:
            entries = sorted(self.runs_dir.iterdir(), key=lambda path: path.name)
        except OSError as exc:
            logger.warning(
                "Feishu dispatcher could not scan Runs directory: %s",
                type(exc).__name__,
            )
            return 0
        sent = 0
        for entry in entries:
            if not entry.is_dir():
                continue
            if not (entry / "state.jsonl").is_file():
                continue
            if not _is_safe_run_id(entry.name):
                continue
            try:
                if self.notify_run(entry.name):
                    sent += 1
            except (OSError, RuntimeError, ValueError) as exc:
                logger.warning(
                    "Feishu dispatcher skipped Run %s: %s",
                    entry.name,
                    type(exc).__name__,
                )
        return sent

    def start(self) -> None:
        """Start the background polling thread once."""
        with self._thread_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            thread = threading.Thread(
                target=self._run_loop,
                name="feishu-approval-dispatcher",
                daemon=True,
            )
            self._thread = thread
            thread.start()

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.scan_once()
            except (OSError, RuntimeError, ValueError) as exc:
                logger.warning(
                    "Feishu dispatcher scan failed: %s",
                    type(exc).__name__,
                )
            if self._stop_event.wait(self.poll_interval_seconds):
                break

    def stop(self, *, timeout_seconds: float = 5.0) -> None:
        """Stop the background polling thread and wait briefly for it to exit."""
        with self._thread_lock:
            thread = self._thread
            self._thread = None
        self._stop_event.set()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=max(0.1, timeout_seconds))


__all__ = [
    "CALLBACK_AUDIT_FILENAME",
    "DEFAULT_FEISHU_ACTION_TTL_SECONDS",
    "DEFAULT_FEISHU_API_BASE_URL",
    "DEFAULT_FEISHU_API_RESPONSE_MAX_BYTES",
    "DEFAULT_FEISHU_POLL_INTERVAL_SECONDS",
    "FEISHU_ACTION_TTL_ENV",
    "FEISHU_API_BASE_URL_ENV",
    "FEISHU_APPROVAL_CHAT_ID_ENV",
    "FEISHU_APP_ID_ENV",
    "FEISHU_APP_SECRET_ENV",
    "FEISHU_ENCRYPT_KEY_ENV",
    "FEISHU_VERIFICATION_TOKEN_ENV",
    "NOTIFICATION_FILENAME",
    "REQUIRED_FEISHU_ENV_VARS",
    "FeishuActionError",
    "FeishuActionExpiredError",
    "FeishuApiError",
    "FeishuApprovalAction",
    "FeishuApprovalAdapter",
    "FeishuApprovalDispatcher",
    "FeishuCallbackAuditLog",
    "FeishuCardSender",
    "FeishuConfig",
    "FeishuConfigError",
    "FeishuOpenApiClient",
    "FeishuProtocolError",
    "FeishuResponse",
    "build_feishu_approval_card",
    "build_feishu_status_card",
    "build_signed_feishu_request",
    "decrypt_feishu_payload",
    "encrypt_feishu_payload",
    "ensure_action_not_expired",
    "feishu_request_signature",
    "has_feishu_signature_headers",
    "mint_feishu_action_value",
    "verify_feishu_action_value",
    "verify_feishu_request_signature",
]
