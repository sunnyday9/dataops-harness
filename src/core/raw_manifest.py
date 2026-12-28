from __future__ import annotations

import csv
import io
import json
import os
import posixpath
import re
import stat
import unicodedata
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from src.core.context import PrincipalRole
from src.core.policy import PoliciesConfig
from src.hooks.pii_redactor import redact_pii_text

SampleVisibility = Literal["redacted_samples", "metadata_only", "none"]

_SUPPORTED_SUFFIXES = frozenset({".json", ".jsonl", ".csv"})
_TEMP_SUFFIXES = (".tmp", ".temp", ".part", ".swp", ".lock")
_NUMERIC_STR_RE = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_DATE_STR_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?"
)
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")
_DIGITS_RE = re.compile(r"\d+")
_LETTERS_RE = re.compile(r"[A-Za-z]+")
_RAW_MANIFEST_FILENAME = "raw_sample_manifest.json"
_MAX_REDACT_DEPTH = 16
_MAX_INCIDENT_ID_LEN = 120


class RawFileProfile(BaseModel):
    """Schema, type histogram, and bounded redacted samples for one raw file."""

    model_config = ConfigDict(frozen=True)

    rel_path: str
    size_bytes: int
    line_count: int
    columns: tuple[str, ...]
    type_histogram: dict[str, dict[str, int]]
    untrusted_sample_values: tuple[dict[str, str], ...] = ()


class RawSampleManifest(BaseModel):
    """Read-only, role-gated, PII-redacted summary of raw lakehouse files."""

    model_config = ConfigDict(frozen=True)

    generated_from: str = "lakehouse/raw"
    workspace_access_note: str = (
        "lakehouse/raw/ is not mounted in workspace/; do not read_file it."
    )
    visibility: SampleVisibility
    truncated: bool
    files: tuple[RawFileProfile, ...]


def _classify_value(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        stripped = value.strip()
        if _NUMERIC_STR_RE.fullmatch(stripped):
            return "numeric_str"
        if _DATE_STR_RE.fullmatch(stripped):
            return "date_str"
        return "str"
    return "other"


def _sanitize_control_chars(text: str) -> str:
    out: list[str] = []
    for ch in text:
        if ch in ("\r", "\n", "\t"):
            out.append(" ")
        elif unicodedata.category(ch) in {"Cc", "Cf", "Zl", "Zp"}:
            continue
        else:
            out.append(ch)
    return "".join(out)


def _sanitize_column_name(raw: str, max_chars: int) -> str:
    cleaned = _sanitize_control_chars(raw)
    redacted = redact_pii_text(
        cleaned,
        lambda category, _val: f"<REDACTED:{category}>",
    )
    return redacted[:max_chars]


def _is_pii_column(raw_col: str, pii_columns: frozenset[str]) -> bool:
    return (
        raw_col.strip().lower() in pii_columns
        or _sanitize_control_chars(raw_col).strip().lower() in pii_columns
    )


def _format_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _format_signature(text: str) -> str:
    return _LETTERS_RE.sub("a", _DIGITS_RE.sub("0", text))


def _redact_nested(
    value: Any,
    pii_columns: frozenset[str],
    max_value_chars: int,
    depth: int = 0,
) -> Any:
    if depth >= _MAX_REDACT_DEPTH:
        return "<REDACTED:NESTED>"
    if isinstance(value, dict):
        out_dict: dict[str, Any] = {}
        for k, v in value.items():
            raw_k = str(k)
            clean_k = _sanitize_column_name(raw_k, max_value_chars)
            if _is_pii_column(raw_k, pii_columns):
                out_dict[clean_k] = f"<REDACTED:{clean_k}>"
            else:
                out_dict[clean_k] = _redact_nested(v, pii_columns, max_value_chars, depth + 1)
        return out_dict
    if isinstance(value, list):
        return [
            _redact_nested(item, pii_columns, max_value_chars, depth + 1)
            for item in value
        ]
    if isinstance(value, str):
        sanitized = _sanitize_control_chars(value)
        stripped = sanitized.strip()
        if stripped.startswith(("{", "[")):
            try:
                parsed = json.loads(stripped)
            except (json.JSONDecodeError, ValueError, RecursionError):
                parsed = None
            if isinstance(parsed, (dict, list)):
                return _redact_nested(parsed, pii_columns, max_value_chars, depth + 1)
        return redact_pii_text(
            sanitized,
            lambda category, _val: f"<REDACTED:{category}>",
        )
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        text = str(value)
        redacted = redact_pii_text(
            text,
            lambda category, _val: f"<REDACTED:{category}>",
        )
        return redacted if redacted != text else value
    return value


def _redact_value(
    value: Any,
    pii_columns: frozenset[str],
    max_value_chars: int,
) -> str:
    redacted = _redact_nested(value, pii_columns, max_value_chars)
    if isinstance(redacted, (dict, list)):
        return json.dumps(redacted, ensure_ascii=False, separators=(",", ":"))[:max_value_chars]
    if isinstance(redacted, str):
        return redacted[:max_value_chars]
    return _format_scalar(redacted)[:max_value_chars]


def _redact_row(
    row: dict[str, Any],
    pii_columns: frozenset[str],
    max_value_chars: int,
) -> dict[str, str]:
    redacted: dict[str, str] = {}
    for col, value in row.items():
        raw_col = str(col)
        clean_col = _sanitize_column_name(raw_col, max_value_chars)
        if _is_pii_column(raw_col, pii_columns):
            cell = f"<REDACTED:{clean_col}>"[:max_value_chars]
        else:
            cell = _redact_value(value, pii_columns, max_value_chars)
        redacted[clean_col] = cell
    return redacted


def _is_skipped_name(name: str) -> bool:
    if name.startswith("."):
        return True
    lowered = name.lower()
    return lowered.endswith(_TEMP_SUFFIXES)


def _iter_raw_files(raw_dir: Path) -> list[tuple[Path, str]]:
    if raw_dir.is_symlink() or not raw_dir.is_dir():
        return []
    raw_root = raw_dir.resolve()
    found: list[tuple[Path, str]] = []

    def _walk(directory: Path) -> None:
        for entry in sorted(directory.iterdir(), key=lambda p: p.name):
            if _is_skipped_name(entry.name) or entry.is_symlink():
                continue
            try:
                entry_stat = entry.lstat()
            except OSError:
                continue
            if stat.S_ISDIR(entry_stat.st_mode):
                _walk(entry)
                continue
            if not stat.S_ISREG(entry_stat.st_mode):
                continue
            if entry.suffix.lower() not in _SUPPORTED_SUFFIXES:
                continue
            resolved = entry.resolve()
            if not resolved.is_relative_to(raw_root):
                continue
            found.append((entry, resolved.relative_to(raw_root).as_posix()))

    _walk(raw_dir)
    found.sort(key=lambda item: item[1])
    return found


def _read_bounded_file(path: Path, max_bytes: int) -> tuple[bytes, int, bool] | None:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return None
    try:
        file_stat = os.fstat(fd)
        if not stat.S_ISREG(file_stat.st_mode):
            return None
        size_bytes = file_stat.st_size
        was_truncated = size_bytes > max_bytes
        chunks: list[bytes] = []
        remaining = max_bytes
        while remaining > 0:
            chunk = os.read(fd, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks), size_bytes, was_truncated
    finally:
        os.close(fd)


def _parse_rows(
    suffix: str, text: str, was_truncated: bool
) -> tuple[list[str], list[dict[str, Any]], int, bool]:
    lines = text.splitlines()
    line_count = len(lines)
    if was_truncated and text and not text.endswith("\n") and len(lines) > 1:
        text = "\n".join(lines[:-1])
        lines = lines[:-1]

    if suffix == ".csv":
        try:
            reader = csv.DictReader(io.StringIO(text))
            columns = [str(name) for name in (reader.fieldnames or []) if name is not None]
            rows: list[dict[str, Any]] = []
            for row in reader:
                cleaned = {str(k): v for k, v in row.items() if k is not None}
                rows.append(cleaned)
            return columns, rows, line_count, False
        except csv.Error:
            return [], [], line_count, True

    stripped_text = text.strip()
    if stripped_text.startswith("["):
        try:
            whole = json.loads(text)
        except json.JSONDecodeError:
            whole = None
        if isinstance(whole, list):
            rows = [item for item in whole if isinstance(item, dict)]
            return [], rows, line_count, False

    rows = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            rows.append(parsed)
    if not rows and stripped_text:
        try:
            whole = json.loads(text)
        except json.JSONDecodeError:
            whole = None
        if isinstance(whole, list):
            rows = [item for item in whole if isinstance(item, dict)]
        elif isinstance(whole, dict):
            rows = [whole]

    return [], rows, line_count, False


def _select_samples(
    rows: list[dict[str, Any]],
    histograms: dict[str, dict[str, int]],
    pii_columns: frozenset[str],
    *,
    max_samples: int,
    max_value_chars: int,
) -> tuple[dict[str, str], ...]:
    if not rows or max_samples <= 0:
        return ()

    majority_kind: dict[str, str] = {}
    for col, counts in histograms.items():
        if counts:
            majority_kind[col] = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]

    minority_entries: list[tuple[int, list[tuple[str, str]]]] = []
    for idx, row in enumerate(rows):
        minority_pairs: list[tuple[str, str]] = []
        for col, val in row.items():
            clean_col = _sanitize_column_name(str(col), max_value_chars)
            kind = _classify_value(val)
            maj = majority_kind.get(clean_col)
            if (
                maj is not None
                and kind != maj
                and histograms[clean_col][kind] < histograms[clean_col][maj]
            ):
                minority_pairs.append((clean_col, kind))
        if minority_pairs:
            minority_entries.append((idx, minority_pairs))

    redacted_cache: dict[int, dict[str, str]] = {}

    def _get_redacted(idx: int) -> dict[str, str]:
        if idx not in redacted_cache:
            redacted_cache[idx] = _redact_row(rows[idx], pii_columns, max_value_chars)
        return redacted_cache[idx]

    selected: list[dict[str, str]] = []
    seen_rows: set[str] = set()
    seen_kind_pairs: set[tuple[str, str]] = set()
    seen_signatures: set[tuple[str, str]] = set()

    def _try_add(idx: int) -> bool:
        redacted = _get_redacted(idx)
        key = json.dumps(redacted, sort_keys=True, ensure_ascii=False)
        if key in seen_rows:
            return False
        seen_rows.add(key)
        selected.append(redacted)
        return True

    for idx, pairs in minority_entries:
        if len(selected) >= max_samples:
            break
        if any(pair not in seen_kind_pairs for pair in pairs) and _try_add(idx):
            seen_kind_pairs.update(pairs)
            redacted = _get_redacted(idx)
            for clean_col, _kind in pairs:
                seen_signatures.add((clean_col, _format_signature(redacted.get(clean_col, ""))))

    for idx, pairs in minority_entries:
        if len(selected) >= max_samples:
            break
        redacted = _get_redacted(idx)
        sigs = [
            (clean_col, _format_signature(redacted.get(clean_col, "")))
            for clean_col, _kind in pairs
        ]
        if any(sig not in seen_signatures for sig in sigs) and _try_add(idx):
            seen_signatures.update(sigs)

    for idx, _pairs in minority_entries:
        if len(selected) >= max_samples:
            break
        _try_add(idx)

    for idx in range(len(rows)):
        if len(selected) >= max_samples:
            break
        _try_add(idx)

    return tuple(selected)


def _profile_file(
    path: Path,
    rel_path: str,
    pii_columns: frozenset[str],
    *,
    include_samples: bool,
    max_bytes_per_file: int,
    max_samples_per_file: int,
    max_value_chars: int,
) -> tuple[RawFileProfile, bool] | None:
    read_result = _read_bounded_file(path, max_bytes_per_file)
    if read_result is None:
        return None
    raw_bytes, size_bytes, was_truncated = read_result
    text = raw_bytes.decode("utf-8", errors="replace")
    header_cols, rows, line_count, parse_truncated = _parse_rows(
        path.suffix.lower(), text, was_truncated
    )
    was_truncated = was_truncated or parse_truncated

    columns: list[str] = []
    seen_cols: set[str] = set()
    for raw_col in header_cols:
        clean_col = _sanitize_column_name(raw_col, max_value_chars)
        if clean_col not in seen_cols:
            seen_cols.add(clean_col)
            columns.append(clean_col)
    histograms: dict[str, dict[str, int]] = {}
    for row in rows:
        for col, val in row.items():
            clean_col = _sanitize_column_name(str(col), max_value_chars)
            if clean_col not in seen_cols:
                seen_cols.add(clean_col)
                columns.append(clean_col)
            kind = _classify_value(val)
            col_hist = histograms.setdefault(clean_col, {})
            col_hist[kind] = col_hist.get(kind, 0) + 1

    samples = (
        _select_samples(
            rows,
            histograms,
            pii_columns,
            max_samples=max_samples_per_file,
            max_value_chars=max_value_chars,
        )
        if include_samples
        else ()
    )
    profile = RawFileProfile(
        rel_path=rel_path,
        size_bytes=size_bytes,
        line_count=line_count,
        columns=tuple(columns),
        type_histogram=histograms,
        untrusted_sample_values=samples,
    )
    return profile, was_truncated


def _is_anomalous(profile: RawFileProfile) -> bool:
    return any(len(counts) > 1 for counts in profile.type_histogram.values())


def _trim_largest_sample(files: list[RawFileProfile], *, anomalous: bool) -> bool:
    candidates = [
        idx
        for idx, profile in enumerate(files)
        if _is_anomalous(profile) == anomalous and profile.untrusted_sample_values
    ]
    if not candidates:
        return False
    max_len = max(len(files[idx].untrusted_sample_values) for idx in candidates)
    for idx in reversed(candidates):
        if len(files[idx].untrusted_sample_values) == max_len:
            files[idx] = files[idx].model_copy(
                update={"untrusted_sample_values": files[idx].untrusted_sample_values[:-1]}
            )
            return True
    return False


def _clear_largest_uniform_histogram(files: list[RawFileProfile]) -> bool:
    candidates = [
        (len(json.dumps(profile.type_histogram)), idx)
        for idx, profile in enumerate(files)
        if not _is_anomalous(profile) and profile.type_histogram
    ]
    if not candidates:
        return False
    _, target_idx = max(candidates)
    files[target_idx] = files[target_idx].model_copy(update={"type_histogram": {}})
    return True


def _enforce_manifest_char_budget(
    manifest: RawSampleManifest, max_manifest_chars: int
) -> RawSampleManifest:
    if len(manifest.model_dump_json().encode("utf-8")) <= max_manifest_chars:
        return manifest

    files = list(manifest.files)
    manifest = manifest.model_copy(update={"truncated": True, "files": tuple(files)})
    while len(manifest.model_dump_json().encode("utf-8")) > max_manifest_chars:
        if not (
            _trim_largest_sample(files, anomalous=False)
            or _clear_largest_uniform_histogram(files)
            or _trim_largest_sample(files, anomalous=True)
        ):
            if not files:
                break
            drop_idx = next(
                (idx for idx in range(len(files) - 1, -1, -1) if not _is_anomalous(files[idx])),
                len(files) - 1,
            )
            files.pop(drop_idx)
        manifest = manifest.model_copy(update={"truncated": True, "files": tuple(files)})
    return manifest


def build_raw_sample_manifest(
    raw_dir: Path,
    policies: PoliciesConfig,
    *,
    role: PrincipalRole,
    max_files: int = 12,
    max_bytes_per_file: int = 2_000_000,
    max_samples_per_file: int = 5,
    max_value_chars: int = 80,
    max_manifest_chars: int = 3650,
) -> RawSampleManifest | None:
    """Build a bounded, role-gated, PII-redacted manifest for `raw_dir`."""
    role_policy = policies.roles.get(role)
    if role_policy is None or role_policy.sql_scope != "all_layers":
        return None
    visibility: SampleVisibility = (
        "metadata_only"
        if role_policy.sql_mode == "aggregate_or_metadata_only"
        else "redacted_samples"
    )
    candidates = _iter_raw_files(raw_dir)
    if not candidates:
        return None

    truncated = len(candidates) > max_files
    pii_columns = frozenset(c.strip().lower() for c in policies.pii_columns)
    profiles: list[RawFileProfile] = []
    for path, rel_path in candidates[:max_files]:
        result = _profile_file(
            path,
            rel_path,
            pii_columns,
            include_samples=(visibility == "redacted_samples"),
            max_bytes_per_file=max_bytes_per_file,
            max_samples_per_file=max_samples_per_file,
            max_value_chars=max_value_chars,
        )
        if result is None:
            continue
        profile, file_truncated = result
        if file_truncated:
            truncated = True
        profiles.append(profile)

    if not profiles:
        return None

    manifest = RawSampleManifest(
        visibility=visibility,
        truncated=truncated,
        files=tuple(profiles),
    )
    return _enforce_manifest_char_budget(manifest, max_manifest_chars)


def _sanitize_incident_id(incident_id: str) -> str:
    cleaned = _SAFE_ID_RE.sub("_", incident_id).replace("..", "_").strip("._")
    return cleaned[:_MAX_INCIDENT_ID_LEN].strip("._") or "incident"


def write_raw_sample_manifest(
    raw_dir: Path,
    incidents_dir: Path,
    incident_id: str,
    policies: PoliciesConfig,
    *,
    role: PrincipalRole,
) -> Path | None:
    """Write `<incidents_dir>/<safe_id>/raw_sample_manifest.json` when visible for `role`."""
    manifest = build_raw_sample_manifest(raw_dir, policies, role=role)
    if manifest is None:
        return None
    if incidents_dir.is_symlink():
        return None

    incidents_root = incidents_dir.resolve()
    safe_id = _sanitize_incident_id(incident_id)
    target_dir = incidents_root / safe_id
    if target_dir.is_symlink():
        return None
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / _RAW_MANIFEST_FILENAME
    if target_path.is_symlink() or not target_path.resolve().is_relative_to(incidents_root):
        return None
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(target_path, flags, 0o644)
    except OSError:
        return None
    try:
        payload = (manifest.model_dump_json() + "\n").encode("utf-8")
        view = memoryview(payload)
        written = 0
        while written < len(view):
            written += os.write(fd, view[written:])
    finally:
        os.close(fd)
    return target_path


def targets_raw_lakehouse_path(raw_path: str, rel_path: str | None = None) -> bool:
    """Return True when `raw_path` or `rel_path` targets `lakehouse/raw` (exact segments)."""
    candidates = [raw_path]
    if rel_path is not None:
        candidates.append(rel_path)
    for cand in candidates:
        cleaned = cand.strip().replace("\\", "/")
        if not cleaned:
            continue
        norm = posixpath.normpath(cleaned).lower()
        while norm.startswith("./"):
            norm = norm[2:]
        while norm.startswith("../"):
            norm = norm[3:]
        norm = norm.lstrip("/")
        if norm in {"lakehouse/raw", "workspace/lakehouse/raw"} or norm.startswith(
            ("lakehouse/raw/", "workspace/lakehouse/raw/")
        ):
            return True
    return False


def format_raw_manifest_hint(rel: str) -> str:
    """Format the read-only raw manifest hint shown when raw data is inaccessible."""
    return (
        "Hint: lakehouse/raw/ is not mounted in workspace/; "
        f'inspect read-only raw schema/samples with read_file(path="{rel}").'
    )


def find_raw_manifest_hint(workspace_dir: Path) -> str | None:
    """Return a one-line `read_file` hint for an existing workspace raw manifest."""
    ws_root = workspace_dir.resolve()
    incidents_dir = ws_root / "incidents"
    if incidents_dir.is_symlink() or not incidents_dir.is_dir():
        return None
    for entry in sorted(incidents_dir.iterdir(), key=lambda p: p.name):
        if entry.is_symlink() or not entry.is_dir():
            continue
        if not entry.resolve().is_relative_to(ws_root):
            continue
        candidate = entry / _RAW_MANIFEST_FILENAME
        if candidate.is_symlink() or not candidate.is_file():
            continue
        resolved = candidate.resolve()
        if not resolved.is_relative_to(ws_root):
            continue
        rel = resolved.relative_to(ws_root).as_posix()
        return format_raw_manifest_hint(rel)
    return None
