from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
from collections.abc import Callable
from typing import Any, Literal

from src.core.context import RunState, ToolCall, ToolResult
from src.core.policy import PoliciesConfig, load_policies
from src.hooks.base import PostToolDecision, PostToolUseHook

PiiCategory = Literal["EMAIL", "PHONE", "ID"]

_KEY_METADATA_KEY = "pii_hmac_key"

_ALREADY_REDACTED_EXACT_RE = re.compile(r"^<(EMAIL|PHONE|ID)_[0-9a-f]{8}>$")
_PLACEHOLDER_SPLIT_RE = re.compile(r"(<(?:EMAIL|PHONE|ID)_[0-9a-f]{8}>)")

_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9._%+-])"
)
# Match 18-digit PRC resident IDs, XXX-XX-XXXX SSNs, and synthetic NID-XXXXXX-XX IDs BEFORE phone numbers.
_PRC_ID_RE = re.compile(
    r"(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)"
)
_SSN_RE = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
_LAKEHOUSE_NID_RE = re.compile(
    r"(?<![A-Za-z0-9_-])NID-\d{4,12}-\d{2,6}(?![A-Za-z0-9_-])", re.IGNORECASE
)

_CN_MOBILE_RE = re.compile(
    r"(?<!\d)(?:\+?86[-.\s]?)?1[3-9]\d(?:\d{8}|[-.\s]\d{4}[-.\s]\d{4})(?!\d)"
)
_INTL_PHONE_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])(?:\+\d{1,3}[-.\s]?)?(?:\(\d{3}\)[-.\s]?|\d{3}[-.\s])\d{3}[-.\s]\d{4}(?![A-Za-z0-9_.-])"
)


def _classify_column_category(column_name: str) -> PiiCategory:
    lowered = column_name.lower()
    if "email" in lowered or "mail" in lowered:
        return "EMAIL"
    if "phone" in lowered or "mobile" in lowered or "tel" in lowered:
        return "PHONE"
    return "ID"


def redact_pii_text(text: str, replacer: Callable[[PiiCategory, str], str]) -> str:
    """Replace email, ID, and phone patterns using `replacer(category, match)`."""
    out = _EMAIL_RE.sub(lambda m: replacer("EMAIL", m.group(0)), text)
    out = _PRC_ID_RE.sub(lambda m: replacer("ID", m.group(0)), out)
    out = _SSN_RE.sub(lambda m: replacer("ID", m.group(0)), out)
    out = _LAKEHOUSE_NID_RE.sub(lambda m: replacer("ID", m.group(0)), out)
    out = _CN_MOBILE_RE.sub(lambda m: replacer("PHONE", m.group(0)), out)
    out = _INTL_PHONE_RE.sub(lambda m: replacer("PHONE", m.group(0)), out)
    return out


def _canonicalize_value(category: PiiCategory, raw_value: str) -> str:
    if category == "EMAIL":
        return raw_value.strip().lower()
    if category == "PHONE":
        digits = re.sub(r"\D+", "", raw_value)
        return digits if digits else raw_value.strip()
    return raw_value.strip().upper()


class PiiRedactorHook(PostToolUseHook):
    """Two-layer (column-tag + regex) Run-scoped Keyed Pseudonym PII redactor."""

    def __init__(self, policies: PoliciesConfig | None = None) -> None:
        self.policies = policies or load_policies()
        self._pii_columns = {c.lower() for c in self.policies.pii_columns}
        self._run_keys: dict[str, bytes] = {}

    def _get_or_create_run_key(self, state: RunState) -> bytes:
        legacy_key = state.metadata.pop(_KEY_METADATA_KEY, None)
        if isinstance(legacy_key, str) and legacy_key:
            self._run_keys.setdefault(state.run_id, legacy_key.encode("utf-8"))
        existing = self._run_keys.get(state.run_id)
        if existing is not None:
            return existing
        key = secrets.token_bytes(32)
        self._run_keys[state.run_id] = key
        return key

    def pseudonymize(
        self, state: RunState, category: PiiCategory, raw_value: str
    ) -> str:
        """Compute deterministic Run-scoped HMAC-SHA256 pseudonym token."""
        key_bytes = self._get_or_create_run_key(state)
        canonical = _canonicalize_value(category, raw_value)
        digest = hmac.new(
            key_bytes, f"{category}:{canonical}".encode(), hashlib.sha256
        ).hexdigest()[:8]
        return f"<{category}_{digest}>"

    def _redact_plain_segment(self, state: RunState, text: str) -> str:
        return redact_pii_text(
            text,
            lambda category, value: self.pseudonymize(state, category, value),
        )

    def redact_text(self, state: RunState, text: str) -> str:
        """Apply Layer-2 regex PII sweep while keeping existing pseudonyms idempotent."""
        if not text:
            return text
        parts = _PLACEHOLDER_SPLIT_RE.split(text)
        redacted_parts = [
            part
            if _ALREADY_REDACTED_EXACT_RE.match(part)
            else self._redact_plain_segment(state, part)
            for part in parts
        ]
        return "".join(redacted_parts)

    def _redact_structured_sql_json(
        self, state: RunState, raw_output: str
    ) -> str | None:
        stripped = raw_output.lstrip()
        if not stripped.startswith("{"):
            return None
        try:
            payload: Any = json.loads(raw_output)
        except json.JSONDecodeError:
            return None

        if not isinstance(payload, dict):
            return None
        columns = payload.get("columns")
        rows = payload.get("rows")
        if not isinstance(columns, list) or not isinstance(rows, list):
            return None

        changed = False
        col_categories: dict[int, PiiCategory] = {
            idx: _classify_column_category(str(col_name))
            for idx, col_name in enumerate(columns)
            if str(col_name).lower() in self._pii_columns
        }

        new_rows: list[Any] = []
        for row in rows:
            if not isinstance(row, list):
                redacted_row, row_changed = self._redact_json_value(state, row)
                if row_changed:
                    changed = True
                new_rows.append(redacted_row)
                continue
            updated_row: list[Any] = []
            for col_idx, cell in enumerate(row):
                redacted_val, val_changed = self._redact_json_value(
                    state, cell, forced_category=col_categories.get(col_idx)
                )
                if val_changed:
                    changed = True
                updated_row.append(redacted_val)
            new_rows.append(updated_row)

        redacted_payload: dict[Any, Any] = {}
        for key, value in payload.items():
            new_key: Any = key
            if isinstance(key, str):
                redacted_key = self.redact_text(state, key)
                if redacted_key != key:
                    new_key = redacted_key
                    changed = True
            if key == "rows":
                new_value = new_rows
            else:
                new_value, value_changed = self._redact_json_value(state, value)
                if value_changed:
                    changed = True
            redacted_payload[new_key] = new_value

        if not changed:
            return raw_output
        return json.dumps(redacted_payload, indent=2, ensure_ascii=False)

    def _redact_json_value(
        self,
        state: RunState,
        value: Any,
        *,
        forced_category: PiiCategory | None = None,
    ) -> tuple[Any, bool]:
        """Recursively redact nested SQL cells (lists, dicts/structs, and string leaves)."""
        if value is None:
            return value, False
        if isinstance(value, str):
            if forced_category is not None:
                text = value
                if text.strip() and not _ALREADY_REDACTED_EXACT_RE.match(text.strip()):
                    return self.pseudonymize(state, forced_category, text), True
                return value, False
            redacted = self.redact_text(state, value)
            return redacted, redacted != value
        if isinstance(value, list):
            changed = False
            out_list: list[Any] = []
            for item in value:
                new_item, item_changed = self._redact_json_value(
                    state, item, forced_category=forced_category
                )
                if item_changed:
                    changed = True
                out_list.append(new_item)
            return out_list, changed
        if isinstance(value, dict):
            changed = False
            out_dict: dict[Any, Any] = {}
            for k, v in value.items():
                key_cat = forced_category
                new_key: Any = k
                if isinstance(k, str):
                    if k.lower() in self._pii_columns:
                        key_cat = _classify_column_category(k)
                    redacted_key = self.redact_text(state, k)
                    if redacted_key != k:
                        new_key = redacted_key
                        changed = True
                new_v, v_changed = self._redact_json_value(
                    state, v, forced_category=key_cat
                )
                if v_changed:
                    changed = True
                out_dict[new_key] = new_v
            return out_dict, changed
        if forced_category is not None:
            text = str(value)
            if text.strip() and not _ALREADY_REDACTED_EXACT_RE.match(text.strip()):
                return self.pseudonymize(state, forced_category, text), True
            return value, False
        return value, False

    def on_post_tool_use(
        self, state: RunState, tool_call: ToolCall, result: ToolResult
    ) -> PostToolDecision:
        """Scrub structured SQL columns (Layer 1) and free-text outputs (Layer 2)."""
        raw_output = result.output
        if not raw_output:
            return PostToolDecision(action="allow")

        structured = self._redact_structured_sql_json(state, raw_output)
        redacted = structured if structured is not None else self.redact_text(state, raw_output)

        if redacted != raw_output:
            return PostToolDecision(action="modify", modified_output=redacted)
        return PostToolDecision(action="allow")
