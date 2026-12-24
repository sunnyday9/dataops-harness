"""ClickHouse adapter, pre-execution cost guard, and isolated ShadowBackend."""

from __future__ import annotations

import hashlib
import http.client
import io
import json
import math
import os
import re
import shutil
import subprocess
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote, urlencode, urlsplit

import yaml
from pydantic import BaseModel, Field

from src.adapters._dbt_utils import (
    discover_mart_diff_targets,
    match_materialized_targets,
    resolve_dbt_executable,
    resolve_dbt_subdir,
    run_dbt_subset_commands,
)
from src.adapters._shadow_models import ShadowContext, ShadowExecutionResult
from src.adapters.base import (
    AffectedSubgraph,
    DataDiffSummary,
    LineageAdapterBase,
    SqlQueryResult,
    StorageAdapter,
)
from src.adapters.postgres_adapter import _expand_env_vars, _load_profiles_yaml_preserving_jinja
from src.core.project import ResolvedProject, _read_dbt_project_yml

ClickHouseDbtExecutor = Callable[
    [Path, Path, str, list[str]],
    subprocess.CompletedProcess[str],
]
ClickHouseQueryFn = Callable[..., dict[str, Any]]

_CH_IDENT_SANITIZE_RE = re.compile(r"[^a-z0-9_]+")
_CH_SHADOW_BASE_MAX_LEN = 48
_CH_PROTECTED_DBS = frozenset({"default", "system", "information_schema"})
_HOOK_MUTATION_RE = re.compile(
    r"\b(?:DROP|TRUNCATE|DELETE|ALTER|INSERT|CREATE|RENAME|OPTIMIZE|EXCHANGE)\b",
    re.IGNORECASE,
)
_CH_RESPONSE_LIMIT = 32 * 1024 * 1024
_CH_READ_CHUNK_BYTES = 16 * 1024
_SELECT_PREFIX_RE = re.compile(r"^(?:SELECT|WITH|FROM)\b", re.IGNORECASE)
_TABLE_PREFIX_RE = re.compile(r"^TABLE\b\s+", re.IGNORECASE)
_EXPLAIN_ANALYZE_RE = re.compile(r"^EXPLAIN\b(?:\s+|/\*.*?\*/)+ANALYZE\b", re.IGNORECASE | re.DOTALL)
_HARD_EXECUTION_LIMIT_SECONDS = 300.0
_DEFAULT_EXECUTION_TIMEOUT_SECONDS = 180.0
_DEFAULT_TEARDOWN_TIMEOUT_SECONDS = 30.0
_PASSWORD_ENV_KEY = "DATAOPS_CLICKHOUSE_PASSWORD"


class ClickHouseError(RuntimeError):
    """Raised when a ClickHouse HTTP request or shadow operation fails."""


class ClickHouseCostGuardError(ClickHouseError):
    """Raised before execution when a query or shadow run exceeds its scan budget."""


class ClickHouseConnectionInfo(BaseModel):
    """Resolved ClickHouse HTTP connection settings without persisting secrets to checkpoints."""

    host: str
    port: int = 8123
    user: str = "default"
    password: str = Field(default="", repr=False)
    secure: bool = False
    prod_database: str = "default"
    profile_name: str | None = None
    target_name: str | None = None

    @property
    def url(self) -> str:
        scheme = "https" if self.secure else "http"
        return f"{scheme}://{self.host}:{self.port}/{self.prod_database}"


class ClickHouseCostEstimate(BaseModel):
    """Estimated rows and uncompressed bytes reported before executing a query."""

    rows: int = 0
    bytes: int | None = None
    tables: list[tuple[str, str]] = Field(default_factory=list)


class ClickHouseCostGuard(BaseModel):
    """Pre-execution scan budget enforced on estimated rows and/or uncompressed bytes."""

    max_rows: int | None = Field(default=None, gt=0)
    max_bytes: int | None = Field(default=None, gt=0)

    @property
    def enabled(self) -> bool:
        return self.max_rows is not None or self.max_bytes is not None

    def check(self, estimate: ClickHouseCostEstimate, *, label: str = "query") -> None:
        """Raise `ClickHouseCostGuardError` when `estimate` exceeds configured thresholds."""
        if self.max_rows is not None and estimate.rows > self.max_rows:
            raise ClickHouseCostGuardError(
                f"ClickHouse cost guard rejected {label} before execution: "
                f"estimated rows {estimate.rows} exceeds limit {self.max_rows}."
            )
        if self.max_bytes is not None:
            if estimate.bytes is not None and estimate.bytes > self.max_bytes:
                raise ClickHouseCostGuardError(
                    f"ClickHouse cost guard rejected {label} before execution: "
                    f"estimated bytes {estimate.bytes} exceeds limit {self.max_bytes}."
                )
            if estimate.rows > 0 and (estimate.bytes is None or estimate.bytes <= 0):
                raise ClickHouseCostGuardError(
                    f"ClickHouse cost guard rejected {label} before execution: "
                    f"unable to estimate scan bytes while max_bytes={self.max_bytes} is configured."
                )


def _quote_ch_ident(name: str) -> str:
    if not name or re.search(r"[\x00-\x1f\x7f]", name):
        raise ValueError(f"Invalid ClickHouse identifier: {name!r}")
    return "`" + name.replace("`", "``") + "`"


def _sql_string_literal(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace("'", "\\'")
    return f"'{escaped}'"


def _redact_secret(text: str, secret: str) -> str:
    if not text or not secret:
        return text
    parts: list[str] = []
    for ch in secret:
        options = [re.escape(ch)]
        json_char = json.dumps(ch)[1:-1]
        if json_char != ch:
            if re.fullmatch(r"\\u[0-9A-Fa-f]{4}", json_char):
                options.append(rf"\\u(?i:{json_char[2:]})")
            else:
                options.append(re.escape(json_char))
        if ch == "/":
            options.append(r"\\/")
        elif ch == "'":
            options.append(r"\\'")
        elif ch == " ":
            options.append(r"\+")
        encoded = quote(ch, safe="")
        if encoded != ch:
            options.append(
                re.sub(r"%([0-9A-Fa-f]{2})", lambda m: f"(?i:%{m.group(1)})", re.escape(encoded))
            )
        deduped = list(dict.fromkeys(options))
        parts.append(deduped[0] if len(deduped) == 1 else "(?:" + "|".join(deduped) + ")")
    pattern = re.compile("".join(parts))
    replacement = "" if secret in "[REDACTED]" else "[REDACTED]"
    return pattern.sub(lambda _: replacement, text)


def _reject_non_finite_json(value: str) -> Any:
    raise ValueError(f"Non-finite JSON constant is not allowed: {value}")


def _parse_finite_float(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite JSON float is not allowed: {raw}")
    return value


class _DeadlineRawIO(io.RawIOBase):
    def __init__(self, owner: _DeadlineSocket) -> None:
        self._owner = owner

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        return self._owner.recv_into(buffer)

    def close(self) -> None:
        if not self.closed:
            super().close()
            self._owner.close()


class _DeadlineSocket:
    def __init__(self, sock: Any, deadline: float) -> None:
        self._sock = sock
        self._deadline = deadline
        self._refs = 1
        self._closed = False

    def _remaining(self) -> float:
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("ClickHouse HTTP request exceeded deadline.")
        self._sock.settimeout(remaining)
        return remaining

    def _check_after(self) -> None:
        if time.monotonic() >= self._deadline:
            raise TimeoutError("ClickHouse HTTP request exceeded deadline.")

    def recv_into(self, buffer: Any) -> int:
        self._remaining()
        received = self._sock.recv_into(buffer)
        self._check_after()
        return received

    def sendall(self, data: Any) -> None:
        view = memoryview(data)
        while view:
            self._remaining()
            sent = self._sock.send(view)
            self._check_after()
            if sent == 0:
                raise OSError("Socket connection broken while sending request.")
            view = view[sent:]

    def send(self, data: Any) -> int:
        self._remaining()
        sent = self._sock.send(data)
        self._check_after()
        return sent

    def makefile(self, mode: str = "rb", buffering: int = -1) -> io.BufferedReader:
        if mode != "rb":
            raise ValueError(f"Unsupported makefile mode: {mode!r}")
        self._refs += 1
        return io.BufferedReader(
            _DeadlineRawIO(self), buffering if buffering > 0 else io.DEFAULT_BUFFER_SIZE
        )

    def close(self) -> None:
        if self._closed or self._refs <= 0:
            return
        self._refs -= 1
        if self._refs == 0:
            self._closed = True
            self._sock.close()

    def force_close(self) -> None:
        if not self._closed:
            self._closed = True
            self._refs = 0
            self._sock.close()


def _read_bounded(
    response: http.client.HTTPResponse,
    *,
    limit: int,
    deadline: float,
    limit_message: str,
) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while not response.isclosed():
        if time.monotonic() >= deadline:
            raise TimeoutError("ClickHouse response body exceeded deadline.")
        want = min(_CH_READ_CHUNK_BYTES, limit + 1 - total)
        chunk = response.read1(want)
        if not chunk:
            if not response.chunked and response.length not in (None, 0):
                raise http.client.IncompleteRead(b"".join(chunks), response.length)
            break
        total += len(chunk)
        if total > limit:
            raise ClickHouseError(limit_message)
        chunks.append(chunk)
        if not response.chunked and response.length == 0:
            break
    if time.monotonic() >= deadline:
        raise TimeoutError("ClickHouse response body exceeded deadline.")
    return b"".join(chunks)


def _sanitize_connection_metadata(info: ClickHouseConnectionInfo) -> dict[str, Any]:
    return {
        "host": info.host,
        "port": info.port,
        "secure": info.secure,
        "prod_database": info.prod_database,
    }


def _is_protected_or_prod_database(db_name: str, prod_database: str) -> bool:
    lowered = db_name.strip().lower()
    prod_lower = prod_database.strip().lower()
    return (
        not lowered
        or lowered in _CH_PROTECTED_DBS
        or lowered == prod_lower
        or (bool(prod_lower) and lowered.startswith(f"{prod_lower}_"))
    )


def build_shadow_database_name(
    run_id: str,
    prefix: str = "shadow_",
    max_length: int = _CH_SHADOW_BASE_MAX_LEN,
) -> str:
    """Build a valid, collision-resistant ClickHouse database name within `max_length`."""
    clean_prefix = _CH_IDENT_SANITIZE_RE.sub("_", prefix.strip().lower()).strip("_") or "shadow"
    clean_prefix = f"{clean_prefix}_"
    clean_id = _CH_IDENT_SANITIZE_RE.sub("_", run_id.strip().lower()).strip("_") or "run"
    raw = f"{clean_prefix}{clean_id}"
    if not (raw[0].isalpha() or raw[0] == "_"):
        raw = f"s_{raw}"
    if clean_id == run_id and len(raw) <= max_length and raw == raw.lower():
        return raw
    digest = hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:8]
    keep = max(1, max_length - len(digest) - 1)
    truncated = raw[:keep].rstrip("_") or "shadow"
    return f"{truncated}_{digest}"


def _parse_clickhouse_url(raw_url: str, *, fallback_database: str = "default") -> ClickHouseConnectionInfo:
    parsed = urlsplit(raw_url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("ClickHouse connection URL must use http:// or https:// with a host.")
    try:
        port = parsed.port
    except ValueError:
        raise ValueError("ClickHouse connection URL includes an invalid port.") from None
    secure = parsed.scheme == "https"
    resolved_port = port if port is not None else (8443 if secure else 8123)
    user = unquote(parsed.username) if parsed.username is not None else "default"
    password = unquote(parsed.password) if parsed.password is not None else ""
    path_db = parsed.path.strip("/")
    if "/" in path_db:
        raise ValueError("ClickHouse connection URL path must contain at most one database name.")
    prod_db = unquote(path_db) if path_db else fallback_database
    return ClickHouseConnectionInfo(
        host=parsed.hostname,
        port=resolved_port,
        user=user or "default",
        password=password,
        secure=secure,
        prod_database=prod_db or "default",
    )


def _load_clickhouse_profile_target(
    project: ResolvedProject,
) -> tuple[dict[str, Any] | None, str | None, str | None]:
    search_dirs: list[Path] = []
    if project.dbt_project_dir is not None:
        search_dirs.append(project.dbt_project_dir)
    if project.repo_root not in search_dirs:
        search_dirs.append(project.repo_root)

    dbt_cfg = _read_dbt_project_yml(project.dbt_project_dir, project.repo_root)
    profile_name = str(dbt_cfg.get("profile") or "").strip() or None

    for base_dir in search_dirs:
        cand = (base_dir / "profiles.yml").resolve()
        if not cand.is_file() or not cand.is_relative_to(project.repo_root.resolve()):
            continue
        loaded = _load_profiles_yaml_preserving_jinja(cand)
        if not loaded:
            continue
        entry = loaded.get(profile_name) if profile_name else None
        chosen_profile = profile_name
        if not isinstance(entry, dict):
            for key, val in loaded.items():
                if key != "config" and isinstance(val, dict) and isinstance(val.get("outputs"), dict):
                    entry = val
                    chosen_profile = key
                    break
        if not isinstance(entry, dict):
            continue
        outputs = entry.get("outputs")
        if not isinstance(outputs, dict) or not outputs:
            continue
        raw_target = entry.get("target")
        if isinstance(raw_target, str):
            try:
                raw_target = _expand_env_vars(raw_target)
            except ValueError:
                raw_target = None
        target_name = str(raw_target or "").strip() or None
        target_cfg = outputs.get(target_name) if target_name else None
        if not isinstance(target_cfg, dict):
            if isinstance(outputs.get("dev"), dict):
                target_name = "dev"
                target_cfg = outputs["dev"]
            else:
                for cand_name, cand_val in outputs.items():
                    if isinstance(cand_val, dict):
                        target_name = str(cand_name)
                        target_cfg = cand_val
                        break
        if isinstance(target_cfg, dict):
            return target_cfg, chosen_profile, target_name
    return None, profile_name, None


def _connection_from_profile_target(
    target_cfg: dict[str, Any],
    *,
    profile_name: str | None,
    target_name: str | None,
    fallback_database: str,
) -> ClickHouseConnectionInfo:
    host = str(_expand_env_vars(target_cfg.get("host") or "localhost")).strip()
    raw_secure = _expand_env_vars(target_cfg.get("secure", False))
    secure = str(raw_secure).strip().lower() in {"1", "true", "yes"}
    default_port = 8443 if secure else 8123
    raw_port_cfg = target_cfg.get("port")
    expanded_port = (
        "" if raw_port_cfg is None else str(_expand_env_vars(raw_port_cfg)).strip()
    )
    port = int(expanded_port) if expanded_port else default_port
    user = str(_expand_env_vars(target_cfg.get("user") or "default")).strip() or "default"
    raw_pw = target_cfg.get("password")
    password = "" if raw_pw is None else str(_expand_env_vars(raw_pw))
    raw_db = target_cfg.get("schema") or target_cfg.get("database") or fallback_database
    prod_db = str(_expand_env_vars(raw_db)).strip() or fallback_database
    return ClickHouseConnectionInfo(
        host=host,
        port=port,
        user=user,
        password=password,
        secure=secure,
        prod_database=prod_db,
        profile_name=profile_name,
        target_name=target_name,
    )


def resolve_clickhouse_connection(
    project: ResolvedProject,
    *,
    url: str | None = None,
    prod_database: str | None = None,
) -> ClickHouseConnectionInfo:
    """Resolve ClickHouse connection settings from explicit args, env vars, or `profiles.yml`."""
    target_cfg, profile_name, target_name = _load_clickhouse_profile_target(project)
    is_ch_target = (
        isinstance(target_cfg, dict)
        and str(target_cfg.get("type") or "").strip().lower() == "clickhouse"
    )
    raw_url = url.strip() if isinstance(url, str) and url.strip() else None
    if raw_url is None and project.manifest.shadow.connection_env:
        env_var_name = project.manifest.shadow.connection_env.strip()
        env_val = os.environ.get(env_var_name, "").strip()
        if not env_val:
            raise ValueError(
                f"ClickHouse connection environment variable {env_var_name!r} "
                "declared in dataops-harness.yaml is unset or empty."
            )
        raw_url = env_val
    if raw_url is None:
        default_env_url = os.environ.get("DATAOPS_CLICKHOUSE_URL", "").strip()
        if default_env_url:
            raw_url = default_env_url

    fallback_db = (prod_database or "").strip()
    url_has_db = bool(raw_url and urlsplit(raw_url).path.strip("/"))
    if not fallback_db and not url_has_db and is_ch_target:
        raw_profile_db = target_cfg.get("schema") or target_cfg.get("database")
        if raw_profile_db:
            fallback_db = str(_expand_env_vars(raw_profile_db)).strip()
    if not fallback_db:
        fallback_db = "default"

    if raw_url is not None:
        info = _parse_clickhouse_url(raw_url, fallback_database=fallback_db)
        if prod_database and prod_database.strip():
            info = info.model_copy(update={"prod_database": prod_database.strip()})
        return info.model_copy(update={"profile_name": profile_name, "target_name": target_name})

    if is_ch_target:
        assert target_cfg is not None
        return _connection_from_profile_target(
            target_cfg,
            profile_name=profile_name,
            target_name=target_name,
            fallback_database=fallback_db,
        )

    raise ValueError(
        "ClickHouse connection URL is not configured; set shadow.connection_env, "
        "DATAOPS_CLICKHOUSE_URL, or a type: clickhouse target in profiles.yml."
    )


def resolve_clickhouse_cost_guard(
    project: ResolvedProject,
    override: ClickHouseCostGuard | None = None,
) -> ClickHouseCostGuard:
    """Resolve `ClickHouseCostGuard` from an explicit override or `dataops-harness.yaml`."""
    if override is not None:
        return override
    shadow_cfg = project.manifest.shadow
    return ClickHouseCostGuard(
        max_rows=shadow_cfg.max_scan_rows,
        max_bytes=shadow_cfg.max_scan_bytes,
    )


def _strip_leading_comments(sql_text: str) -> str:
    idx = 0
    length = len(sql_text)
    while idx < length:
        ch = sql_text[idx]
        if ch == "\ufeff" or ch.isspace():
            idx += 1
            continue
        if sql_text.startswith("--", idx) or sql_text.startswith("//", idx) or ch == "#":
            newline = sql_text.find("\n", idx)
            if newline == -1:
                return ""
            idx = newline + 1
            continue
        if sql_text.startswith("/*", idx):
            depth = 1
            idx += 2
            while idx < length and depth > 0:
                if sql_text.startswith("/*", idx):
                    depth += 1
                    idx += 2
                elif sql_text.startswith("*/", idx):
                    depth -= 1
                    idx += 2
                else:
                    idx += 1
            if depth > 0:
                raise ClickHouseCostGuardError(
                    "ClickHouse cost guard rejected query before execution: unclosed block comment."
                )
            continue
        break
    return sql_text[idx:]


def _scan_clickhouse_tokens(sql_text: str) -> tuple[int, list[tuple[int, int, str, int]]]:
    """Return `(last_meaningful_end, top_level_words)` ignoring comments and trailing semicolons."""
    idx = 0
    length = len(sql_text)
    paren_depth = 0
    last_end = 0
    top_words: list[tuple[int, int, str, int]] = []
    while idx < length:
        ch = sql_text[idx]
        if ch == "\ufeff" or ch.isspace():
            idx += 1
            continue
        if ch == ";":
            if paren_depth > 0:
                last_end = idx + 1
            idx += 1
            continue
        if sql_text.startswith("--", idx) or sql_text.startswith("//", idx) or ch == "#":
            newline = sql_text.find("\n", idx)
            idx = length if newline == -1 else newline + 1
            continue
        if sql_text.startswith("/*", idx):
            depth = 1
            idx += 2
            while idx < length and depth > 0:
                if sql_text.startswith("/*", idx):
                    depth += 1
                    idx += 2
                elif sql_text.startswith("*/", idx):
                    depth -= 1
                    idx += 2
                else:
                    idx += 1
            if depth > 0:
                raise ClickHouseCostGuardError(
                    "ClickHouse cost guard rejected query before execution: unclosed block comment."
                )
            continue
        if ch in {"'", '"', "`"}:
            quote_ch = ch
            start = idx
            idx += 1
            while idx < length:
                cur = sql_text[idx]
                if cur == "\\" and quote_ch != "`" and idx + 1 < length:
                    idx += 2
                    continue
                if cur == quote_ch:
                    if idx + 1 < length and sql_text[idx + 1] == quote_ch:
                        idx += 2
                        continue
                    idx += 1
                    break
                idx += 1
            last_end = idx
            if paren_depth == 0:
                top_words.append((start, idx, sql_text[start:idx], len(top_words)))
            continue
        if ch == "(":
            paren_depth += 1
            idx += 1
            last_end = idx
            continue
        if ch == ")":
            paren_depth = max(0, paren_depth - 1)
            idx += 1
            last_end = idx
            continue
        if ch.isalnum() or ch == "_":
            start = idx
            idx += 1
            while idx < length and (sql_text[idx].isalnum() or sql_text[idx] == "_"):
                idx += 1
            last_end = idx
            if paren_depth == 0:
                top_words.append((start, idx, sql_text[start:idx], len(top_words)))
            continue
        idx += 1
        last_end = idx
    return last_end, top_words


def _normalize_sql_for_explain(sql_text: str) -> str:
    last_end, top_words = _scan_clickhouse_tokens(sql_text)
    trimmed = sql_text[:last_end].rstrip()
    if (
        len(top_words) >= 2
        and top_words[-2][2].upper() == "FORMAT"
        and top_words[-1][1] == last_end
        and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", top_words[-1][2])
    ):
        between = sql_text[top_words[-2][1] : top_words[-1][0]]
        prev_gap = sql_text[top_words[-3][1] : top_words[-2][0]] if len(top_words) >= 3 else ""
        prev_word = top_words[-3][2].upper() if len(top_words) >= 3 else ""
        disallowed_prev = {"BY", "SELECT", "GROUP", "ORDER", "HAVING", "WHERE", "ON", "AS", "FROM"}
        if (
            "," not in between
            and _strip_leading_comments(between) == ""
            and "," not in prev_gap
            and prev_word not in disallowed_prev
        ):
            trimmed = sql_text[: top_words[-2][0]].rstrip()
    return trimmed


def _prepare_estimatable_sql(sql_text: str) -> str | None:
    cleaned = _strip_leading_comments(sql_text)
    if not cleaned:
        return None
    analyze_match = _EXPLAIN_ANALYZE_RE.match(cleaned)
    if analyze_match is not None:
        return _prepare_estimatable_sql(cleaned[analyze_match.end() :])
    table_match = _TABLE_PREFIX_RE.match(cleaned)
    if table_match is not None:
        target = _normalize_sql_for_explain(cleaned[table_match.end() :])
        return f"SELECT * FROM {target}" if target else None
    if cleaned.startswith("(") or _SELECT_PREFIX_RE.match(cleaned):
        return _normalize_sql_for_explain(cleaned)
    return None


def _is_estimatable_query(sql_text: str) -> bool:
    return _prepare_estimatable_sql(sql_text) is not None


def _default_http_query(
    info: ClickHouseConnectionInfo,
    sql_text: str,
    *,
    database: str | None = None,
    settings: dict[str, str | int] | None = None,
    timeout_seconds: float = 30.0,
) -> dict[str, Any]:
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("ClickHouse request timeout must be positive and finite.")
    if re.search(r"[\r\n\x00]", info.user) or re.search(r"[\r\n\x00]", info.password):
        raise ClickHouseError(
            "ClickHouse credentials contain control characters not permitted in HTTP headers."
        )
    params: dict[str, str] = {"default_format": "JSON"}
    if database:
        params["database"] = database
    for key, val in (settings or {}).items():
        params[key] = str(val)
    endpoint = f"/?{urlencode(params)}"
    headers = {
        "Content-Type": "text/plain; charset=utf-8",
        "X-ClickHouse-User": info.user,
        "Accept": "application/json",
    }
    if info.password:
        headers["X-ClickHouse-Key"] = info.password
    deadline = time.monotonic() + timeout_seconds
    connect = http.client.HTTPSConnection if info.secure else http.client.HTTPConnection
    conn = connect(info.host, info.port, timeout=timeout_seconds)
    deadline_sock: _DeadlineSocket | None = None
    try:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("ClickHouse HTTP request exceeded deadline.")
        conn.timeout = remaining
        conn.connect()
        if conn.sock is not None:
            deadline_sock = _DeadlineSocket(conn.sock, deadline)
            conn.sock = deadline_sock
        conn.request("POST", endpoint, body=sql_text.encode("utf-8"), headers=headers)
        with conn.getresponse() as resp:
            raw = _read_bounded(
                resp,
                limit=_CH_RESPONSE_LIMIT,
                deadline=deadline,
                limit_message="ClickHouse HTTP response exceeded 32 MiB.",
            )
            if not (200 <= resp.status < 300):
                decoded = raw.decode("utf-8", errors="replace")
                detail = _redact_secret(decoded, info.password).strip()[:800]
                raise ClickHouseError(f"ClickHouse HTTP {resp.status}: {detail}")
    except TimeoutError as exc:
        raise ClickHouseError(
            f"ClickHouse request timed out after {timeout_seconds:.1f}s."
        ) from exc
    except ValueError as exc:
        raise ClickHouseError(
            _redact_secret(f"ClickHouse HTTP request error: {exc}", info.password)
        ) from exc
    except (OSError, http.client.HTTPException) as exc:
        raise ClickHouseError(
            _redact_secret(f"ClickHouse HTTP transport error: {exc}", info.password)
        ) from exc
    finally:
        conn.close()
        if deadline_sock is not None:
            deadline_sock.force_close()

    if not raw.strip():
        return {"meta": [], "data": [], "rows": 0}
    try:
        payload = json.loads(
            raw,
            parse_constant=_reject_non_finite_json,
            parse_float=_parse_finite_float,
        )
    except ValueError as exc:
        raise ClickHouseError("ClickHouse returned invalid JSON.") from exc
    if not isinstance(payload, dict):
        raise ClickHouseError("ClickHouse JSON response must be an object.")
    return payload


def _estimate_query_cost(
    info: ClickHouseConnectionInfo,
    query_fn: ClickHouseQueryFn,
    sql_text: str,
    *,
    database: str,
    include_bytes: bool,
    timeout_seconds: float,
) -> ClickHouseCostEstimate:
    prepared = _prepare_estimatable_sql(sql_text)
    cleaned = prepared if prepared is not None else _normalize_sql_for_explain(sql_text)
    explain_resp = query_fn(
        info,
        f"EXPLAIN ESTIMATE {cleaned}",
        database=database,
        settings={"readonly": 1, "max_execution_time": max(1, math.ceil(timeout_seconds))},
        timeout_seconds=timeout_seconds,
    )
    rows_total = 0
    tables: list[tuple[str, str]] = []
    table_counts: dict[tuple[str, str], int] = {}
    for entry in explain_resp.get("data") or []:
        if not isinstance(entry, dict):
            continue
        rows_total += int(entry.get("rows") or 0)
        db_name = str(entry.get("database") or "").strip()
        tbl_name = str(entry.get("table") or "").strip()
        if db_name and tbl_name:
            pair = (db_name, tbl_name)
            if pair not in table_counts:
                tables.append(pair)
                table_counts[pair] = 0
            table_counts[pair] += 1

    bytes_total: int | None = None
    if include_bytes:
        if not tables:
            bytes_total = None if rows_total > 0 else 0
        else:
            pairs_sql = ", ".join(
                f"({_sql_string_literal(db)}, {_sql_string_literal(tbl)})" for db, tbl in tables
            )
            parts_resp = query_fn(
                info,
                "SELECT database, table, coalesce(sum(data_uncompressed_bytes), 0) AS bytes "
                f"FROM system.parts WHERE active = 1 AND (database, table) IN ({pairs_sql}) "
                "GROUP BY database, table",
                database="system",
                settings={"readonly": 1, "max_execution_time": max(1, math.ceil(timeout_seconds))},
                timeout_seconds=timeout_seconds,
            )
            data = [row for row in (parts_resp.get("data") or []) if isinstance(row, dict)]
            if data and all("database" in row and "table" in row for row in data):
                bytes_by_table = {
                    (str(row["database"]), str(row["table"])): int(row.get("bytes") or 0)
                    for row in data
                }
                bytes_total = sum(
                    bytes_by_table.get(pair, 0) * count for pair, count in table_counts.items()
                )
            elif data:
                raw_bytes = int(data[0].get("bytes") or 0)
                multiplier = sum(table_counts.values()) if len(table_counts) == 1 else 1
                bytes_total = raw_bytes * multiplier
            else:
                bytes_total = 0

    return ClickHouseCostEstimate(rows=rows_total, bytes=bytes_total, tables=tables)


def _list_clickhouse_relations(
    info: ClickHouseConnectionInfo,
    query_fn: ClickHouseQueryFn,
    database: str,
    *,
    timeout_seconds: float,
) -> list[tuple[str, str]]:
    resp = query_fn(
        info,
        "SELECT name, engine FROM system.tables "
        f"WHERE database = {_sql_string_literal(database)} "
        "ORDER BY name",
        database="system",
        settings={"readonly": 1, "max_execution_time": max(1, math.ceil(timeout_seconds))},
        timeout_seconds=timeout_seconds,
    )
    return [
        (str(row["name"]), str(row.get("engine") or ""))
        for row in (resp.get("data") or [])
        if isinstance(row, dict) and row.get("name")
    ]


def _describe_clickhouse_relation(
    info: ClickHouseConnectionInfo,
    query_fn: ClickHouseQueryFn,
    database: str,
    table_name: str,
    *,
    timeout_seconds: float,
) -> list[tuple[str, str]]:
    resp = query_fn(
        info,
        "SELECT name, type FROM system.columns "
        f"WHERE database = {_sql_string_literal(database)} "
        f"AND table = {_sql_string_literal(table_name)} "
        "ORDER BY position",
        database="system",
        settings={"readonly": 1, "max_execution_time": max(1, math.ceil(timeout_seconds))},
        timeout_seconds=timeout_seconds,
    )
    return [
        (str(row["name"]), str(row.get("type") or ""))
        for row in (resp.get("data") or [])
        if isinstance(row, dict) and row.get("name")
    ]


def _resolve_ch_column(columns: Sequence[str], target: str) -> str | None:
    if target in columns:
        return target
    target_ci = target.lower()
    for col in columns:
        if col.lower() == target_ci:
            return col
    return None


def _extract_rows_from_json(resp: dict[str, Any]) -> tuple[list[str], list[list[Any]]]:
    meta = resp.get("meta") or []
    columns = [str(col["name"]) for col in meta if isinstance(col, dict) and "name" in col]
    rows: list[list[Any]] = []
    for item in resp.get("data") or []:
        if isinstance(item, dict):
            if not columns:
                columns = list(item.keys())
            rows.append([item.get(col) for col in columns])
        elif isinstance(item, list):
            rows.append(list(item))
    return columns, rows


def compare_clickhouse_relations(
    info: ClickHouseConnectionInfo,
    query_fn: ClickHouseQueryFn,
    prod_database: str,
    shadow_database: str,
    table_name: str,
    key_column: str,
    *,
    shadow_table_name: str | None = None,
    timeout_seconds: float = 30.0,
) -> DataDiffSummary:
    """Compare prod vs. shadow ClickHouse relations using NULL-safe, multiset-exact SQL."""
    effective_shadow_table = shadow_table_name or table_name
    prod_desc = _describe_clickhouse_relation(
        info, query_fn, prod_database, table_name, timeout_seconds=timeout_seconds
    )
    shadow_desc = _describe_clickhouse_relation(
        info, query_fn, shadow_database, effective_shadow_table, timeout_seconds=timeout_seconds
    )
    if not prod_desc or not shadow_desc:
        raise KeyError(
            f"Table {table_name!r} missing from database {prod_database!r} or {shadow_database!r}"
        )
    prod_cols = [name for name, _type in prod_desc]
    shadow_cols = [name for name, _type in shadow_desc]
    prod_key = _resolve_ch_column(prod_cols, key_column)
    shadow_key = _resolve_ch_column(shadow_cols, key_column)
    if prod_key is None or shadow_key is None:
        raise KeyError(f"Key column {key_column!r} missing from table {table_name!r}")

    prod_ref = f"{_quote_ch_ident(prod_database)}.{_quote_ch_ident(table_name)}"
    shadow_ref = f"{_quote_ch_ident(shadow_database)}.{_quote_ch_ident(effective_shadow_table)}"
    pkey = _quote_ch_ident(prod_key)
    skey = _quote_ch_ident(shadow_key)
    readonly_settings: dict[str, str | int] = {
        "readonly": 1,
        "max_execution_time": max(1, math.ceil(timeout_seconds)),
    }

    prod_count_resp = query_fn(
        info,
        f"SELECT count() AS cnt FROM {prod_ref}",
        database=prod_database,
        settings=readonly_settings,
        timeout_seconds=timeout_seconds,
    )
    shadow_count_resp = query_fn(
        info,
        f"SELECT count() AS cnt FROM {shadow_ref}",
        database=shadow_database,
        settings=readonly_settings,
        timeout_seconds=timeout_seconds,
    )
    prod_count = int((prod_count_resp.get("data") or [{}])[0].get("cnt") or 0)
    shadow_count = int((shadow_count_resp.get("data") or [{}])[0].get("cnt") or 0)

    key_presence_sql = (
        "SELECT k_null, key_str, max(in_shadow) AS hs, max(in_prod) AS hp "
        "FROM ("
        f"SELECT isNull({skey}) AS k_null, ifNull(toString({skey}), '') AS key_str, "
        f"toUInt8(1) AS in_shadow, toUInt8(0) AS in_prod FROM {shadow_ref} "
        "UNION ALL "
        f"SELECT isNull({pkey}) AS k_null, ifNull(toString({pkey}), '') AS key_str, "
        f"toUInt8(0) AS in_shadow, toUInt8(1) AS in_prod FROM {prod_ref}"
        ") GROUP BY k_null, key_str "
        "ORDER BY k_null, key_str"
    )
    presence_resp = query_fn(
        info,
        key_presence_sql,
        database=prod_database,
        settings=readonly_settings,
        timeout_seconds=timeout_seconds,
    )
    added_keys: list[str] = []
    removed_keys: list[str] = []
    shared_keys: set[tuple[int, str]] = set()
    for row in presence_resp.get("data") or []:
        if not isinstance(row, dict):
            continue
        k_null = int(row.get("k_null") or 0)
        key_str = str(row.get("key_str") or "")
        display = "<NULL>" if k_null else key_str
        hs = int(row.get("hs") or 0)
        hp = int(row.get("hp") or 0)
        if hs == 1 and hp == 0:
            added_keys.append(display)
        elif hs == 0 and hp == 1:
            removed_keys.append(display)
        elif hs == 1 and hp == 1:
            shared_keys.add((k_null, key_str))

    schema_changed = prod_desc != shadow_desc
    changed_keys: list[str] = []
    if schema_changed:
        changed_keys = sorted("<NULL>" if k_null else key_str for k_null, key_str in shared_keys)
    elif prod_cols and shared_keys:
        col_list = ", ".join(_quote_ch_ident(col) for col in prod_cols)
        row_diff_sql = (
            "SELECT k_null, key_str "
            "FROM ("
            f"SELECT isNull({skey}) AS k_null, ifNull(toString({skey}), '') AS key_str, "
            f"toJSONString(tuple({col_list})) AS row_sig, toInt64(1) AS side FROM {shadow_ref} "
            "UNION ALL "
            f"SELECT isNull({pkey}) AS k_null, ifNull(toString({pkey}), '') AS key_str, "
            f"toJSONString(tuple({col_list})) AS row_sig, toInt64(-1) AS side FROM {prod_ref}"
            ") GROUP BY k_null, key_str, row_sig "
            "HAVING sum(side) != 0 "
            "ORDER BY k_null, key_str"
        )
        diff_resp = query_fn(
            info,
            row_diff_sql,
            database=prod_database,
            settings=readonly_settings,
            timeout_seconds=timeout_seconds,
        )
        seen_changed: set[tuple[int, str]] = set()
        for row in diff_resp.get("data") or []:
            if not isinstance(row, dict):
                continue
            key_pair = (int(row.get("k_null") or 0), str(row.get("key_str") or ""))
            if key_pair in shared_keys and key_pair not in seen_changed:
                seen_changed.add(key_pair)
                changed_keys.append("<NULL>" if key_pair[0] else key_pair[1])

    is_identical = (
        not (schema_changed or added_keys or removed_keys or changed_keys)
        and prod_count == shadow_count
    )
    return DataDiffSummary(
        table_name=table_name,
        key_column=prod_key,
        prod_row_count=prod_count,
        shadow_row_count=shadow_count,
        added_keys=added_keys,
        removed_keys=removed_keys,
        changed_keys=changed_keys,
        is_identical=is_identical,
    )


class ClickHouseAdapter(StorageAdapter):
    """Read-only SQL probing with pre-execution cost guard and ClickHouse table diffing."""

    def __init__(
        self,
        url: str | None = None,
        *,
        prod_database: str | None = None,
        cost_guard: ClickHouseCostGuard | None = None,
        query_timeout_seconds: float = 30.0,
        project: ResolvedProject | None = None,
        query_fn: ClickHouseQueryFn | None = None,
    ) -> None:
        self._url = url.strip() if isinstance(url, str) and url.strip() else None
        cleaned_db = (
            prod_database.strip()
            if isinstance(prod_database, str) and prod_database.strip()
            else None
        )
        self._explicit_prod_database = cleaned_db
        self.prod_database = cleaned_db or "default"
        self.cost_guard = cost_guard or ClickHouseCostGuard()
        timeout_val = float(query_timeout_seconds)
        if not math.isfinite(timeout_val) or timeout_val <= 0:
            raise ValueError("query_timeout_seconds must be positive and finite.")
        self.query_timeout_seconds = max(1.0, timeout_val)
        self._project = project
        self._query_fn: ClickHouseQueryFn = query_fn or _default_http_query
        self._info: ClickHouseConnectionInfo | None = None

    @classmethod
    def from_project(
        cls,
        project: ResolvedProject,
        *,
        url: str | None = None,
        prod_database: str | None = None,
        cost_guard: ClickHouseCostGuard | None = None,
        query_timeout_seconds: float = 30.0,
        lazy: bool = True,
        query_fn: ClickHouseQueryFn | None = None,
    ) -> ClickHouseAdapter:
        resolved_guard = resolve_clickhouse_cost_guard(project, override=cost_guard)
        if lazy:
            try:
                info = resolve_clickhouse_connection(project, url=url, prod_database=prod_database)
            except ValueError:
                return cls(
                    url=url,
                    prod_database=prod_database,
                    cost_guard=resolved_guard,
                    query_timeout_seconds=query_timeout_seconds,
                    project=project,
                    query_fn=query_fn,
                )
        else:
            info = resolve_clickhouse_connection(project, url=url, prod_database=prod_database)
        adapter = cls(
            url=url,
            prod_database=info.prod_database,
            cost_guard=resolved_guard,
            query_timeout_seconds=query_timeout_seconds,
            project=project,
            query_fn=query_fn,
        )
        adapter._info = info
        return adapter

    def _resolve_info(self) -> ClickHouseConnectionInfo:
        if self._info is not None:
            return self._info
        if self._url:
            info = _parse_clickhouse_url(self._url, fallback_database=self.prod_database)
            self._info = info
            self.prod_database = info.prod_database
            return info
        if self._project is not None:
            info = resolve_clickhouse_connection(
                self._project, prod_database=self._explicit_prod_database
            )
            self._info = info
            self.prod_database = info.prod_database
            return info
        raise ValueError("ClickHouse connection URL is not configured.")

    def execute_readonly(self, sql_text: str) -> SqlQueryResult:
        """Estimate and guard scan cost, then execute a read-only ClickHouse query."""
        info = self._resolve_info()
        if self.cost_guard.enabled and _is_estimatable_query(sql_text):
            estimate = _estimate_query_cost(
                info,
                self._query_fn,
                sql_text,
                database=info.prod_database,
                include_bytes=self.cost_guard.max_bytes is not None,
                timeout_seconds=self.query_timeout_seconds,
            )
            self.cost_guard.check(estimate, label="ClickHouse query")

        settings: dict[str, str | int] = {
            "readonly": 1,
            "max_execution_time": max(1, math.ceil(self.query_timeout_seconds)),
        }
        if self.cost_guard.max_rows is not None:
            settings["max_rows_to_read"] = self.cost_guard.max_rows
            settings["read_overflow_mode"] = "throw"
        if self.cost_guard.max_bytes is not None:
            settings["max_bytes_to_read"] = self.cost_guard.max_bytes
            settings["read_overflow_mode"] = "throw"

        start_ns = time.monotonic_ns()
        resp = self._query_fn(
            info,
            sql_text,
            database=info.prod_database,
            settings=settings,
            timeout_seconds=self.query_timeout_seconds,
        )
        duration_ms = round((time.monotonic_ns() - start_ns) / 1_000_000.0, 2)
        columns, rows = _extract_rows_from_json(resp)
        return SqlQueryResult(
            sql=sql_text,
            columns=columns,
            rows=rows,
            row_count=len(rows),
            duration_ms=duration_ms,
        )

    def data_diff_databases(
        self,
        prod_database: str,
        shadow_database: str,
        table_name: str,
        key_column: str,
    ) -> DataDiffSummary:
        info = self._resolve_info()
        return compare_clickhouse_relations(
            info,
            self._query_fn,
            prod_database,
            shadow_database,
            table_name,
            key_column,
            timeout_seconds=self.query_timeout_seconds,
        )

    def data_diff(
        self,
        prod_db: Path,
        shadow_db: Path,
        table_name: str,
        key_column: str,
    ) -> DataDiffSummary:
        return self.data_diff_databases(str(prod_db), str(shadow_db), table_name, key_column)


def _collect_dbt_child_databases(target_dir: Path, shadow_db: str) -> list[str]:
    manifest_path = target_dir / "manifest.json"
    if not manifest_path.is_file():
        return []
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    nodes = payload.get("nodes") if isinstance(payload, dict) else None
    if not isinstance(nodes, dict):
        return []
    prefix = f"{shadow_db}_"
    found: list[str] = []
    seen: set[str] = set()
    for node in nodes.values():
        if not isinstance(node, dict):
            continue
        if node.get("resource_type") == "operation":
            continue
        cfg = node.get("config")
        if isinstance(cfg, dict) and cfg.get("enabled") is False:
            continue
        raw_schema = str(node.get("schema") or "").strip()
        if raw_schema.startswith(prefix) and raw_schema not in seen:
            seen.add(raw_schema)
            found.append(raw_schema)
    return found


_HOOK_COMMENT_RE = re.compile(r"/\*.*?\*/|--[^\n]*|//[^\n]*|#[^\n]*", re.DOTALL)
_MACRO_CALL_RE = re.compile(r"\{\{[-+\s]*([A-Za-z_][A-Za-z0-9_]*)\s*\(")


def _extract_hook_sqls(cfg: dict[str, Any]) -> list[str]:
    sqls: list[str] = []
    for key in ("pre-hook", "pre_hook", "post-hook", "post_hook"):
        raw_hooks = cfg.get(key)
        if not raw_hooks:
            continue
        items = raw_hooks if isinstance(raw_hooks, list) else [raw_hooks]
        for item in items:
            if isinstance(item, str) and item.strip():
                sqls.append(item)
            elif isinstance(item, dict):
                hook_sql = item.get("sql")
                if isinstance(hook_sql, str) and hook_sql.strip():
                    sqls.append(hook_sql)
    return sqls


def _expand_direct_macro_sqls(payload: dict[str, Any], seed_sql: str) -> list[str]:
    macros = payload.get("macros")
    if not isinstance(macros, dict) or not seed_sql:
        return [seed_sql]
    by_name: dict[str, list[str]] = {}
    for macro_obj in macros.values():
        if not isinstance(macro_obj, dict):
            continue
        name = str(macro_obj.get("name") or "").strip()
        body = macro_obj.get("macro_sql")
        if name and isinstance(body, str) and body.strip():
            by_name.setdefault(name, []).append(body)
    expanded: list[str] = [seed_sql]
    visited: set[str] = set()
    queue: list[str] = [seed_sql]
    while queue:
        current = queue.pop()
        for match in _MACRO_CALL_RE.finditer(current):
            macro_name = match.group(1)
            if macro_name in visited:
                continue
            visited.add(macro_name)
            for body in by_name.get(macro_name, []):
                expanded.append(body)
                queue.append(body)
    return expanded


def _hook_targets_protected_or_prod(hook_sql: str, prod_db: str) -> str | None:
    stripped = _HOOK_COMMENT_RE.sub(" ", hook_sql)
    if not _HOOK_MUTATION_RE.search(stripped):
        return None
    normalized = re.sub(r"\s*\.\s*", ".", stripped)
    prod_escaped = re.escape(prod_db) if prod_db else ""
    if prod_escaped:
        # Match prod_db or prod_db_<suffix>, bare or backtick/double-quoted, with dot or DATABASE DDL.
        prod_ident = rf'(?:`({prod_escaped}(?:_[^`]+)?)`|"({prod_escaped}(?:_[^"]+)?)"|\b({prod_escaped}(?:_[A-Za-z0-9_]+)?)\b)'
        dot_match = re.search(rf"{prod_ident}\.", normalized, re.IGNORECASE)
        if dot_match is not None:
            return next(g for g in dot_match.groups() if g)
        db_match = re.search(
            rf"\bDATABASE\s+(?:IF\s+EXISTS\s+)?{prod_ident}",
            normalized,
            re.IGNORECASE,
        )
        if db_match is not None:
            return next(g for g in db_match.groups() if g)
    for candidate in sorted(_CH_PROTECTED_DBS):
        escaped = re.escape(candidate)
        cand_ident = rf'(?:`{escaped}`|"{escaped}"|\b{escaped}\b)'
        if re.search(rf"{cand_ident}\.", normalized, re.IGNORECASE) or re.search(
            rf"\bDATABASE\s+(?:IF\s+EXISTS\s+)?{cand_ident}",
            normalized,
            re.IGNORECASE,
        ):
            return candidate
    return None


def _validate_dbt_manifest_isolation(
    target_dir: Path,
    shadow_db: str,
    prod_db: str,
) -> list[str]:
    manifest_path = target_dir / "manifest.json"
    if not manifest_path.is_file():
        return [
            (
                "Shadow isolation violation: dbt manifest.json is missing; "
                "refusing to run dbt without isolation verification."
            )
        ]
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [
            f"Shadow isolation violation: dbt manifest.json is unreadable or invalid JSON ({exc})."
        ]
    nodes = payload.get("nodes") if isinstance(payload, dict) else None
    if not isinstance(nodes, dict):
        return [
            "Shadow isolation violation: dbt manifest.json is missing a valid 'nodes' object."
        ]
    shadow_prefix = f"{shadow_db}_"
    violations: list[str] = []
    for node_id, node in sorted(nodes.items()):
        if not isinstance(node, dict):
            continue
        resource_type = node.get("resource_type")
        cfg = node.get("config") if isinstance(node.get("config"), dict) else {}
        if cfg.get("enabled") is False:
            continue
        label = str(node.get("name") or node_id)
        if resource_type in {"model", "seed", "snapshot"}:
            if str(cfg.get("materialized") or "").strip().lower() == "ephemeral":
                continue
            compiled_db = str(node.get("schema") or "").strip()
            inside_shadow = compiled_db == shadow_db or compiled_db.startswith(shadow_prefix)
            if not inside_shadow or _is_protected_or_prod_database(compiled_db, prod_db):
                violations.append(
                    f"Shadow isolation violation: dbt {resource_type} {label!r} "
                    f"targets non-shadow database {compiled_db!r} "
                    f"(expected {shadow_db!r} or '{shadow_db}_*')."
                )
        elif resource_type == "test" and cfg.get("store_failures"):
            compiled_db = str(node.get("schema") or "").strip()
            inside_shadow = compiled_db == shadow_db or compiled_db.startswith(shadow_prefix)
            if not inside_shadow or _is_protected_or_prod_database(compiled_db, prod_db):
                violations.append(
                    f"Shadow isolation violation: dbt test {label!r} stores failures in "
                    f"non-shadow database {compiled_db!r} "
                    f"(expected {shadow_db!r} or '{shadow_db}_*')."
                )
        hook_candidates = _extract_hook_sqls(cfg)
        if resource_type == "operation":
            raw_code = node.get("raw_code")
            if isinstance(raw_code, str) and raw_code.strip():
                hook_candidates.append(raw_code)
        for hook_sql in hook_candidates:
            for expanded_sql in _expand_direct_macro_sqls(payload, hook_sql):
                hit_db = _hook_targets_protected_or_prod(expanded_sql, prod_db)
                if hit_db is not None:
                    violations.append(
                        f"Shadow isolation violation: dbt {resource_type} {label!r} hook mutates "
                        f"protected/production database {hit_db!r}."
                    )
                    break
    return violations


def _estimate_database_scan_cost(
    info: ClickHouseConnectionInfo,
    query_fn: ClickHouseQueryFn,
    database: str,
    tables: Sequence[str],
    *,
    timeout_seconds: float,
) -> ClickHouseCostEstimate:
    if not tables:
        return ClickHouseCostEstimate(rows=0, bytes=0, tables=[])
    tbl_sql = ", ".join(_sql_string_literal(name) for name in tables)
    resp = query_fn(
        info,
        "SELECT coalesce(sum(rows), 0) AS rows, "
        "coalesce(sum(data_uncompressed_bytes), 0) AS bytes "
        "FROM system.parts "
        f"WHERE active = 1 AND database = {_sql_string_literal(database)} "
        f"AND table IN ({tbl_sql})",
        database="system",
        settings={"readonly": 1, "max_execution_time": max(1, math.ceil(timeout_seconds))},
        timeout_seconds=timeout_seconds,
    )
    data = resp.get("data") or []
    row = data[0] if data and isinstance(data[0], dict) else {}
    return ClickHouseCostEstimate(
        rows=int(row.get("rows") or 0),
        bytes=int(row.get("bytes") or 0),
        tables=[(database, name) for name in tables],
    )


class ClickHouseShadowBackend:
    """Isolated database-per-Run `shadow_<run_id>` Shadow Backend for dbt-clickhouse repos."""

    backend_name: str = "clickhouse"
    preserve_artifacts: bool = False

    def __init__(
        self,
        project: ResolvedProject,
        *,
        lineage_adapter: LineageAdapterBase | None = None,
        dbt_executor: ClickHouseDbtExecutor | None = None,
        url: str | None = None,
        prod_database: str | None = None,
        schema_prefix: str | None = None,
        cost_guard: ClickHouseCostGuard | None = None,
        execution_timeout_seconds: float = _DEFAULT_EXECUTION_TIMEOUT_SECONDS,
        teardown_timeout_seconds: float = _DEFAULT_TEARDOWN_TIMEOUT_SECONDS,
        query_fn: ClickHouseQueryFn | None = None,
    ) -> None:
        if (
            not math.isfinite(execution_timeout_seconds)
            or execution_timeout_seconds <= 0
            or execution_timeout_seconds > _HARD_EXECUTION_LIMIT_SECONDS
        ):
            raise ValueError(
                f"execution_timeout_seconds must be finite and in (0, {_HARD_EXECUTION_LIMIT_SECONDS}]."
            )
        if not math.isfinite(teardown_timeout_seconds) or teardown_timeout_seconds <= 0:
            raise ValueError("teardown_timeout_seconds must be positive and finite.")
        self.project = project
        self.lineage_adapter = lineage_adapter
        self._custom_dbt_executor = dbt_executor
        self._explicit_url = url
        self._explicit_prod_database = prod_database
        self.schema_prefix = schema_prefix or project.manifest.shadow.schema_prefix or "shadow_"
        self.cost_guard = resolve_clickhouse_cost_guard(project, override=cost_guard)
        self.execution_timeout_seconds = float(execution_timeout_seconds)
        self.teardown_timeout_seconds = float(teardown_timeout_seconds)
        self._query_fn: ClickHouseQueryFn = query_fn or _default_http_query

    def _connection_info(self) -> ClickHouseConnectionInfo:
        return resolve_clickhouse_connection(
            self.project,
            url=self._explicit_url,
            prod_database=self._explicit_prod_database,
        )

    def _effective_dbt_rel(self) -> str | None:
        return self.project.dbt_project_rel if self.project.dbt_project_dir is not None else None

    def _remaining_timeout(self, deadline: float, label: str) -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ClickHouseError(f"ClickHouse {label} exceeded timeout budget.")
        return remaining

    def _run_dbt_cli(
        self,
        dbt_dir: Path,
        profiles_dir: Path,
        shadow_db: str,
        info: ClickHouseConnectionInfo,
        args: list[str],
        *,
        target_dir: Path | None = None,
        log_dir: Path | None = None,
        timeout_seconds: float = _DEFAULT_EXECUTION_TIMEOUT_SECONDS,
    ) -> subprocess.CompletedProcess[str]:
        if self._custom_dbt_executor is not None:
            return self._custom_dbt_executor(dbt_dir, profiles_dir, shadow_db, args)
        dbt_exe = resolve_dbt_executable()
        env = os.environ.copy()
        env["DATAOPS_SHADOW_DATABASE"] = shadow_db
        env[_PASSWORD_ENV_KEY] = info.password
        if target_dir is not None:
            env["DBT_TARGET_PATH"] = str(target_dir)
        if log_dir is not None:
            env["DBT_LOG_PATH"] = str(log_dir)
        proc = subprocess.run(
            [dbt_exe, "--no-version-check", *args, "--profiles-dir", str(profiles_dir)],
            cwd=str(dbt_dir),
            env=env,
            text=True,
            capture_output=True,
            timeout=timeout_seconds,
            check=False,
        )
        return subprocess.CompletedProcess(
            args=proc.args,
            returncode=proc.returncode,
            stdout=_redact_secret(proc.stdout, info.password),
            stderr=_redact_secret(proc.stderr, info.password),
        )

    def _write_shadow_profiles_yml(
        self,
        ctx: ShadowContext,
        dbt_dir: Path,
        info: ClickHouseConnectionInfo,
    ) -> Path:
        assert ctx.shadow_schema is not None
        dbt_cfg = _read_dbt_project_yml(dbt_dir, ctx.worktree_dir)
        profile_name = (
            str(dbt_cfg.get("profile") or info.profile_name or "default").strip() or "default"
        )
        profiles_dir = ctx.shadow_root / "_dbt_profiles"
        profiles_dir.mkdir(parents=True, exist_ok=True)
        output_cfg: dict[str, Any] = {
            "type": "clickhouse",
            "host": info.host,
            "port": info.port,
            "user": info.user,
            "password": f"{{{{ env_var('{_PASSWORD_ENV_KEY}', '') }}}}",
            "schema": ctx.shadow_schema,
            "secure": info.secure,
            "threads": 2,
        }
        custom_settings: dict[str, Any] = {}
        if self.cost_guard.max_rows is not None:
            custom_settings["max_rows_to_read"] = self.cost_guard.max_rows
            custom_settings["read_overflow_mode"] = "throw"
        if self.cost_guard.max_bytes is not None:
            custom_settings["max_bytes_to_read"] = self.cost_guard.max_bytes
            custom_settings["read_overflow_mode"] = "throw"
        if custom_settings:
            output_cfg["custom_settings"] = custom_settings
        payload = {
            profile_name: {
                "target": "shadow",
                "outputs": {"shadow": output_cfg},
            }
        }
        (profiles_dir / "profiles.yml").write_text(
            yaml.safe_dump(payload, sort_keys=False),
            encoding="utf-8",
        )
        return profiles_dir

    def execute_readonly_sql(self, ctx: ShadowContext, sql_text: str) -> list[list[Any]]:
        """Execute one read-only query against the Run's shadow ClickHouse database."""
        if not ctx.shadow_schema:
            raise ValueError("ClickHouseShadowBackend context is missing shadow_schema.")
        info = self._connection_info()
        try:
            resp = self._query_fn(
                info,
                sql_text,
                database=ctx.shadow_schema,
                settings={
                    "readonly": 1,
                    "max_execution_time": max(1, math.ceil(self.execution_timeout_seconds)),
                },
                timeout_seconds=self.execution_timeout_seconds,
            )
        except ClickHouseError as exc:
            detail = str(exc).lower()
            if (
                "unknown_table" in detail
                or "unknown table" in detail
                or "doesn't exist" in detail
                or "does not exist" in detail
            ):
                raise LookupError(_redact_secret(str(exc), info.password)) from exc
            raise
        _columns, rows = _extract_rows_from_json(resp)
        return rows

    def prepare_shadow(self, run_id: str, worktree_dir: Path, runs_dir: Path) -> ShadowContext:
        info = self._connection_info()
        shadow_db = build_shadow_database_name(run_id, prefix=self.schema_prefix)
        if _is_protected_or_prod_database(shadow_db, info.prod_database):
            raise ValueError(
                f"Refusing to provision protected or production database as shadow: {shadow_db!r}"
            )
        shadow_root = runs_dir.resolve() / run_id / "shadow"
        if shadow_root.exists():
            shutil.rmtree(shadow_root)
        shadow_root.mkdir(parents=True, exist_ok=True)

        cloned_relations: list[str] = []
        skipped_broken_views: list[str] = []
        child_databases: list[str] = []
        cloned_schema_pairs: list[list[str]] = []
        created_dbs: list[str] = []
        shadow_prefix_clean = (
            _CH_IDENT_SANITIZE_RE.sub("_", self.schema_prefix.strip().lower()).strip("_")
            or "shadow"
        ) + "_"

        def _clone_db_relations(src_db: str, dst_db: str) -> list[str]:
            cloned: list[str] = []
            relations = _list_clickhouse_relations(
                info,
                self._query_fn,
                src_db,
                timeout_seconds=self.execution_timeout_seconds,
            )
            for rel_name, engine in relations:
                src_ref = f"{_quote_ch_ident(src_db)}.{_quote_ch_ident(rel_name)}"
                dst_ref = f"{_quote_ch_ident(dst_db)}.{_quote_ch_ident(rel_name)}"
                try:
                    self._query_fn(
                        info,
                        f"CREATE TABLE {dst_ref} ENGINE = MergeTree ORDER BY tuple() "
                        f"AS SELECT * FROM {src_ref}",
                        database=dst_db,
                        timeout_seconds=self.execution_timeout_seconds,
                    )
                    cloned.append(rel_name)
                except ClickHouseError:
                    if "view" not in engine.lower():
                        raise
                    skipped_broken_views.append(rel_name)
            return cloned

        try:
            self._query_fn(
                info,
                f"DROP DATABASE IF EXISTS {_quote_ch_ident(shadow_db)} SYNC",
                timeout_seconds=self.teardown_timeout_seconds,
            )
            created_dbs.append(shadow_db)
            self._query_fn(
                info,
                f"CREATE DATABASE {_quote_ch_ident(shadow_db)} ENGINE = Atomic",
                timeout_seconds=self.teardown_timeout_seconds,
            )
            cloned_relations = _clone_db_relations(info.prod_database, shadow_db)
            cloned_schema_pairs.append([info.prod_database, shadow_db])

            prod_child_prefix = f"{info.prod_database}_"
            dbs_resp = self._query_fn(
                info,
                "SELECT name FROM system.databases "
                f"WHERE startsWith(name, {_sql_string_literal(prod_child_prefix)}) "
                "ORDER BY name",
                database="system",
                settings={"readonly": 1, "max_execution_time": 10},
                timeout_seconds=min(self.execution_timeout_seconds, 15.0),
            )
            for row in dbs_resp.get("data") or []:
                if not isinstance(row, dict) or not row.get("name"):
                    continue
                prod_child = str(row["name"])
                lower_child = prod_child.lower()
                if (
                    lower_child in _CH_PROTECTED_DBS
                    or prod_child == shadow_db
                    or lower_child.startswith(shadow_prefix_clean)
                ):
                    continue
                suffix = prod_child[len(prod_child_prefix) :]
                if not suffix:
                    continue
                shadow_child = f"{shadow_db}_{suffix}"
                if (
                    _is_protected_or_prod_database(shadow_child, info.prod_database)
                    or shadow_child.lower() == lower_child
                    or shadow_child in created_dbs
                ):
                    continue
                self._query_fn(
                    info,
                    f"DROP DATABASE IF EXISTS {_quote_ch_ident(shadow_child)} SYNC",
                    timeout_seconds=self.teardown_timeout_seconds,
                )
                created_dbs.append(shadow_child)
                self._query_fn(
                    info,
                    f"CREATE DATABASE {_quote_ch_ident(shadow_child)} ENGINE = Atomic",
                    timeout_seconds=self.teardown_timeout_seconds,
                )
                _clone_db_relations(prod_child, shadow_child)
                cloned_schema_pairs.append([prod_child, shadow_child])
                child_databases.append(shadow_child)
        except Exception:
            for db_name in reversed(created_dbs):
                if not _is_protected_or_prod_database(db_name, info.prod_database):
                    try:
                        self._query_fn(
                            info,
                            f"DROP DATABASE IF EXISTS {_quote_ch_ident(db_name)} SYNC",
                            timeout_seconds=self.teardown_timeout_seconds,
                        )
                    except ClickHouseError:
                        pass
            raise

        metadata: dict[str, Any] = {
            "cloned_relations": cloned_relations,
            "cloned_schema_pairs": cloned_schema_pairs,
            "dbt_started": False,
            **_sanitize_connection_metadata(info),
        }
        if child_databases:
            metadata["child_databases"] = child_databases
        if skipped_broken_views:
            metadata["skipped_broken_views"] = skipped_broken_views
        return ShadowContext(
            run_id=run_id,
            backend_name=self.backend_name,
            worktree_dir=worktree_dir.resolve(),
            shadow_root=shadow_root,
            shadow_schema=shadow_db,
            metadata=metadata,
        )

    def execute_subset(
        self,
        ctx: ShadowContext,
        *,
        changed_files: list[str],
        affected: AffectedSubgraph,
        full_refresh: bool = True,
    ) -> ShadowExecutionResult:
        if not ctx.shadow_schema:
            return ShadowExecutionResult(
                failure_reasons=["ClickHouseShadowBackend context is missing shadow_schema."]
            )
        info = self._connection_info()
        prod_db = str(ctx.metadata.get("prod_database") or info.prod_database)
        shadow_db = ctx.shadow_schema
        deadline = time.monotonic() + self.execution_timeout_seconds

        if self.cost_guard.enabled:
            dbs_to_estimate: list[str] = [shadow_db]
            for pair in ctx.metadata.get("cloned_schema_pairs") or []:
                if isinstance(pair, (list, tuple)) and len(pair) == 2 and pair[1]:
                    cand = str(pair[1])
                    if cand not in dbs_to_estimate:
                        dbs_to_estimate.append(cand)
            for child in ctx.metadata.get("child_databases") or []:
                if child:
                    cand = str(child)
                    if cand not in dbs_to_estimate:
                        dbs_to_estimate.append(cand)

            total_rows = 0
            total_bytes = 0
            all_tables: list[tuple[str, str]] = []
            try:
                for db_name in dbs_to_estimate:
                    if db_name == shadow_db:
                        db_tables = [
                            str(name) for name in (ctx.metadata.get("cloned_relations") or []) if name
                        ]
                        if not db_tables:
                            db_tables = [
                                name
                                for name, _engine in _list_clickhouse_relations(
                                    info,
                                    self._query_fn,
                                    db_name,
                                    timeout_seconds=self._remaining_timeout(
                                        deadline, "cost guard table list"
                                    ),
                                )
                            ]
                    else:
                        db_tables = [
                            name
                            for name, _engine in _list_clickhouse_relations(
                                info,
                                self._query_fn,
                                db_name,
                                timeout_seconds=self._remaining_timeout(
                                    deadline, "cost guard table list"
                                ),
                            )
                        ]
                    if not db_tables:
                        continue
                    db_est = _estimate_database_scan_cost(
                        info,
                        self._query_fn,
                        db_name,
                        db_tables,
                        timeout_seconds=self._remaining_timeout(deadline, "cost guard estimate"),
                    )
                    total_rows += db_est.rows
                    total_bytes += db_est.bytes or 0
                    all_tables.extend(db_est.tables)
                if not all_tables:
                    return ShadowExecutionResult(
                        failure_reasons=[
                            (
                                "ClickHouse cost guard rejected ClickHouse shadow execution before "
                                "execution: no cloned relations available to estimate scan cost."
                            )
                        ]
                    )
                combined_estimate = ClickHouseCostEstimate(
                    rows=total_rows,
                    bytes=total_bytes,
                    tables=all_tables,
                )
                self.cost_guard.check(combined_estimate, label="ClickHouse shadow execution")
            except ClickHouseCostGuardError as exc:
                return ShadowExecutionResult(failure_reasons=[str(exc)])

        _rel, resolved_dbt_dir = resolve_dbt_subdir(ctx.worktree_dir, self._effective_dbt_rel())
        profiles_dir = self._write_shadow_profiles_yml(ctx, resolved_dbt_dir, info)
        target_dir = ctx.shadow_root / "_dbt_target"
        log_dir = ctx.shadow_root / "_dbt_logs"
        target_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        dbt_started = False

        try:
            if (
                self._custom_dbt_executor is None
                and (resolved_dbt_dir / "dbt_project.yml").is_file()
            ):
                parse_proc = self._run_dbt_cli(
                    resolved_dbt_dir,
                    profiles_dir,
                    shadow_db,
                    info,
                    ["parse"],
                    target_dir=target_dir,
                    log_dir=log_dir,
                    timeout_seconds=self._remaining_timeout(deadline, "dbt parse"),
                )
                if parse_proc.returncode != 0:
                    return ShadowExecutionResult(
                        dbt_stdout=parse_proc.stdout,
                        dbt_stderr=parse_proc.stderr,
                        failure_reasons=[
                            (
                                f"dbt parse failed (exit {parse_proc.returncode}); "
                                "refusing to run dbt without manifest isolation verification."
                            )
                        ],
                    )
                violations = _validate_dbt_manifest_isolation(target_dir, shadow_db, prod_db)
                if violations:
                    return ShadowExecutionResult(
                        dbt_stdout=parse_proc.stdout,
                        dbt_stderr=parse_proc.stderr,
                        failure_reasons=violations,
                    )
            elif (target_dir / "manifest.json").is_file():
                violations = _validate_dbt_manifest_isolation(target_dir, shadow_db, prod_db)
                if violations:
                    return ShadowExecutionResult(failure_reasons=violations)

            dbt_started = True
            ctx.metadata["dbt_started"] = True
            outcome = run_dbt_subset_commands(
                code_workspace=ctx.worktree_dir,
                changed_files=changed_files,
                affected_dbt_models=affected.dbt_models,
                full_refresh=full_refresh,
                dbt_project_rel=self._effective_dbt_rel(),
                spark_runs=[],
                silver_overrides=dict(ctx.silver_overrides),
                has_custom_executor=self._custom_dbt_executor is not None,
                exec_dbt=lambda dbt_dir, cmd_args: self._run_dbt_cli(
                    dbt_dir,
                    profiles_dir,
                    shadow_db,
                    info,
                    cmd_args,
                    target_dir=target_dir,
                    log_dir=log_dir,
                    timeout_seconds=self._remaining_timeout(deadline, "dbt subset"),
                ),
            )
        except (ClickHouseError, subprocess.TimeoutExpired) as exc:
            return ShadowExecutionResult(
                failure_reasons=[_redact_secret(str(exc), info.password)]
            )
        finally:
            if dbt_started:
                existing_children = [
                    str(item) for item in (ctx.metadata.get("child_databases") or []) if item
                ]
                discovered_children = _collect_dbt_child_databases(target_dir, shadow_db)
                merged_children = list(dict.fromkeys([*existing_children, *discovered_children]))
                if merged_children:
                    ctx.metadata["child_databases"] = merged_children

        assert outcome is not None
        _ran, dbt_run_ok, dbt_test_ok, stdout, stderr, failure_reasons = outcome
        return ShadowExecutionResult(
            silver_overrides=dict(ctx.silver_overrides),
            dbt_run_ok=dbt_run_ok,
            dbt_test_ok=dbt_test_ok,
            dbt_stdout=_redact_secret(stdout, info.password),
            dbt_stderr=_redact_secret(stderr, info.password),
            failure_reasons=[_redact_secret(r, info.password) for r in failure_reasons],
        )

    def _infer_shared_table_key(
        self,
        info: ClickHouseConnectionInfo,
        database: str,
        table_name: str,
    ) -> str | None:
        resp = self._query_fn(
            info,
            "SELECT sorting_key FROM system.tables "
            f"WHERE database = {_sql_string_literal(database)} "
            f"AND name = {_sql_string_literal(table_name)} LIMIT 1",
            database="system",
            settings={"readonly": 1, "max_execution_time": 10},
            timeout_seconds=10.0,
        )
        rows = resp.get("data") or []
        if rows and isinstance(rows[0], dict):
            sorting_key = str(rows[0].get("sorting_key") or "").strip()
            if sorting_key:
                first = sorting_key.split(",", 1)[0].strip().strip("`")
                if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", first):
                    return first
        cols = [
            name
            for name, _type in _describe_clickhouse_relation(
                info,
                self._query_fn,
                database,
                table_name,
                timeout_seconds=10.0,
            )
        ]
        for col in cols:
            if col == "id" or col.endswith(("_id", "_date")):
                return col
        return cols[0] if cols else None

    def diff_against_prod(self, ctx: ShadowContext) -> list[DataDiffSummary]:
        if not ctx.shadow_schema:
            return []
        info = self._connection_info()
        prod_db = str(ctx.metadata.get("prod_database") or info.prod_database)
        shadow_db = ctx.shadow_schema
        mart_targets = discover_mart_diff_targets(self.lineage_adapter)

        schema_pairs: list[tuple[str, str]] = []
        seen_pairs: set[tuple[str, str]] = set()

        def _add_pair(p_db: str, s_db: str) -> None:
            pair = (p_db, s_db)
            if p_db and s_db and pair not in seen_pairs:
                seen_pairs.add(pair)
                schema_pairs.append(pair)

        _add_pair(prod_db, shadow_db)
        for pair in ctx.metadata.get("cloned_schema_pairs") or []:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                _add_pair(str(pair[0]), str(pair[1]))
        child_prefix = f"{shadow_db}_"
        manifest_children = _collect_dbt_child_databases(
            ctx.shadow_root / "_dbt_target", shadow_db
        )
        for s_child in list(
            dict.fromkeys(
                [
                    *(str(item) for item in (ctx.metadata.get("child_databases") or []) if item),
                    *manifest_children,
                ]
            )
        ):
            if not s_child.startswith(child_prefix):
                continue
            suffix = s_child[len(child_prefix) :]
            if suffix:
                _add_pair(f"{prod_db}_{suffix}", s_child)

        diffs: list[DataDiffSummary] = []
        for pair_prod_db, pair_shadow_db in schema_pairs:
            prod_tables_ci = {
                name.lower(): name
                for name, _engine in _list_clickhouse_relations(
                    info,
                    self._query_fn,
                    pair_prod_db,
                    timeout_seconds=self.execution_timeout_seconds,
                )
            }
            shadow_tables_ci = {
                name.lower(): name
                for name, _engine in _list_clickhouse_relations(
                    info,
                    self._query_fn,
                    pair_shadow_db,
                    timeout_seconds=self.execution_timeout_seconds,
                )
            }
            shared_ci = {k: v for k, v in prod_tables_ci.items() if k in shadow_tables_ci}
            if not shared_ci:
                continue

            targets = [
                (tbl, key_col)
                for tbl, key_col in match_materialized_targets(
                    mart_targets, shared_ci, self.lineage_adapter
                )
                if tbl.lower() in shared_ci
            ]
            seen_target_lower = {tbl.lower() for tbl, _key in targets}
            for lower_name, tbl_name in sorted(shared_ci.items()):
                if lower_name in seen_target_lower:
                    continue
                inferred = self._infer_shared_table_key(info, pair_prod_db, tbl_name)
                if inferred:
                    targets.append((tbl_name, inferred))
                    seen_target_lower.add(lower_name)

            for table_name, key_col in targets:
                lower_tbl = table_name.lower()
                prod_tbl_name = prod_tables_ci.get(lower_tbl, table_name)
                shadow_tbl_name = shadow_tables_ci.get(lower_tbl, table_name)
                diffs.append(
                    compare_clickhouse_relations(
                        info,
                        self._query_fn,
                        pair_prod_db,
                        pair_shadow_db,
                        prod_tbl_name,
                        key_col,
                        shadow_table_name=shadow_tbl_name,
                        timeout_seconds=min(self.execution_timeout_seconds, 30.0),
                    )
                )
        return diffs

    def teardown(self, ctx: ShadowContext) -> None:
        drop_errors: list[str] = []
        if ctx.shadow_schema:
            info = self._connection_info()
            prod_db = str(ctx.metadata.get("prod_database") or info.prod_database)
            target_db = ctx.shadow_schema
            recorded_children = [
                str(item) for item in (ctx.metadata.get("child_databases") or []) if item
            ]
            manifest_children = (
                []
                if ctx.metadata.get("dbt_started") is False
                else _collect_dbt_child_databases(ctx.shadow_root / "_dbt_target", target_db)
            )
            dbs_to_drop = list(
                dict.fromkeys([target_db, *recorded_children, *manifest_children])
            )
            deadline = time.monotonic() + self.teardown_timeout_seconds
            for db_name in dbs_to_drop:
                if _is_protected_or_prod_database(db_name, prod_db):
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    drop_errors.append(
                        f"{db_name}: ClickHouse teardown exceeded timeout budget "
                        f"({self.teardown_timeout_seconds:.1f}s)."
                    )
                    continue
                try:
                    self._query_fn(
                        info,
                        f"DROP DATABASE IF EXISTS {_quote_ch_ident(db_name)} SYNC",
                        timeout_seconds=remaining,
                    )
                except (ClickHouseError, ValueError) as exc:
                    drop_errors.append(f"{db_name}: {_redact_secret(str(exc), info.password)}")
            if not drop_errors and time.monotonic() >= deadline:
                drop_errors.append(
                    f"ClickHouse teardown exceeded timeout budget "
                    f"({self.teardown_timeout_seconds:.1f}s)."
                )
        if drop_errors:
            raise ClickHouseError("ClickHouse teardown failed: " + "; ".join(drop_errors))
        if ctx.shadow_root.exists():
            shutil.rmtree(ctx.shadow_root, ignore_errors=True)


__all__ = [
    "ClickHouseAdapter",
    "ClickHouseConnectionInfo",
    "ClickHouseCostEstimate",
    "ClickHouseCostGuard",
    "ClickHouseCostGuardError",
    "ClickHouseDbtExecutor",
    "ClickHouseError",
    "ClickHouseQueryFn",
    "ClickHouseShadowBackend",
    "build_shadow_database_name",
    "compare_clickhouse_relations",
    "resolve_clickhouse_connection",
    "resolve_clickhouse_cost_guard",
]
