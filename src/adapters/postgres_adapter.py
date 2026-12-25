from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from collections.abc import Callable, Sequence
from datetime import date, datetime, timedelta
from datetime import time as dt_time
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg
import yaml
from psycopg import sql
from psycopg.types.range import Range
from pydantic import BaseModel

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
from src.core.project import ResolvedProject, _read_dbt_project_yml, _safe_load_dbt_yaml

PostgresDbtExecutor = Callable[
    [Path, Path, str, list[str]],
    subprocess.CompletedProcess[str],
]

_ENV_VAR_CALL_RE = re.compile(
    r"\{\{\s*env_var\(\s*(['\"])([^'\"]+)\1"
    r"(?:\s*,\s*(?:(['\"])([^'\"]*)\3|([^\s),]+)))?\s*\)"
    r"((?:\s*\|\s*[a-zA-Z_][a-zA-Z0-9_]*(?:\([^)]*\))?)*)\s*\}\}"
)
_UNQUOTED_JINJA_KV_RE = re.compile(
    r"^([ \t]*(?:-\s+)?[^:#\n]+?:\s*)(\{\{.*?\}\}[ \t]*)(?:#.*)?$",
    re.MULTILINE,
)
_PG_IDENT_SANITIZE_RE = re.compile(r"[^a-z0-9_]+")
_PG_MAX_IDENT_LEN = 63
_PG_SHADOW_BASE_MAX_LEN = 38
_PG_PROTECTED_SCHEMAS = frozenset({"public", "pg_catalog", "information_schema", "pg_toast"})
_JSON_SCALAR_TYPES = (
    bool,
    int,
    float,
    str,
    Decimal,
    date,
    datetime,
    dt_time,
    timedelta,
    UUID,
)


class PostgresConnectionInfo(BaseModel):
    """Resolved PostgreSQL DSN and profile defaults without writing secrets to checkpoints."""

    dsn: str
    prod_schema: str = "public"
    profile_name: str | None = None
    target_name: str | None = None


def build_shadow_schema_name(
    run_id: str,
    prefix: str = "shadow_",
    max_length: int = _PG_SHADOW_BASE_MAX_LEN,
) -> str:
    """Build a valid, collision-resistant PostgreSQL schema name within `max_length`."""
    clean_prefix = _PG_IDENT_SANITIZE_RE.sub("_", prefix.strip().lower()).strip("_") or "shadow"
    clean_prefix = f"{clean_prefix}_"
    clean_id = _PG_IDENT_SANITIZE_RE.sub("_", run_id.strip().lower()).strip("_") or "run"
    raw = f"{clean_prefix}{clean_id}"
    if not (raw[0].isalpha() or raw[0] == "_"):
        raw = f"s_{raw}"
    if clean_id == run_id and len(raw) <= max_length and raw == raw.lower():
        return raw
    digest = hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:8]
    keep = max(1, max_length - len(digest) - 1)
    truncated = raw[:keep].rstrip("_") or "shadow"
    return f"{truncated}_{digest}"


def _apply_jinja_filters(val: str, filter_chain: str) -> str:
    if not filter_chain:
        return val
    result = val
    for raw_part in filter_chain.split("|"):
        token = raw_part.strip().split("(", 1)[0].strip().lower()
        if not token:
            continue
        if token == "trim":
            result = result.strip()
        elif token == "lower":
            result = result.lower()
        elif token == "upper":
            result = result.upper()
        elif token in {"int", "as_number"}:
            try:
                num = float(result.strip())
                if token == "as_number" and not num.is_integer():
                    result = str(num)
                else:
                    result = str(int(num))
            except ValueError:
                pass
        elif token == "float":
            try:
                result = str(float(result.strip()))
            except ValueError:
                pass
    return result


def _expand_env_vars(value: Any) -> Any:
    if not isinstance(value, str):
        return value

    def _replace(match: re.Match[str]) -> str:
        var_name = match.group(2)
        quoted_default = match.group(4)
        unquoted_default = match.group(5)
        filter_chain = match.group(6) or ""
        env_val = os.environ.get(var_name)
        if env_val is not None and env_val != "":
            return _apply_jinja_filters(env_val, filter_chain)
        if quoted_default is not None:
            return _apply_jinja_filters(quoted_default, filter_chain)
        if unquoted_default is not None:
            return _apply_jinja_filters(unquoted_default, filter_chain)
        raise ValueError(
            f"Required dbt PostgreSQL environment variable {var_name!r} is unset or empty."
        )

    return _ENV_VAR_CALL_RE.sub(_replace, value)


def _load_profiles_yaml_preserving_jinja(yml_path: Path) -> dict[str, Any]:
    raw_text = yml_path.read_text(encoding="utf-8")
    try:
        loaded = yaml.safe_load(raw_text)
        return loaded if isinstance(loaded, dict) else {}
    except yaml.YAMLError:
        quoted = _UNQUOTED_JINJA_KV_RE.sub(
            lambda m: f"{m.group(1)}{json.dumps(m.group(2).strip())}",
            raw_text,
        )
        try:
            loaded = yaml.safe_load(quoted)
            if isinstance(loaded, dict):
                return loaded
        except yaml.YAMLError:
            pass
        return _safe_load_dbt_yaml(yml_path)


def _load_postgres_profile_target(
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


def _build_dsn_from_profile_target(target_cfg: dict[str, Any]) -> str:
    params: dict[str, Any] = {
        "host": _expand_env_vars(target_cfg.get("host") or "localhost"),
        "port": str(_expand_env_vars(target_cfg.get("port") or 5432)),
        "user": _expand_env_vars(target_cfg.get("user") or "postgres"),
        "dbname": _expand_env_vars(target_cfg.get("dbname") or target_cfg.get("database") or "postgres"),
    }
    raw_password = target_cfg.get("password")
    if raw_password is None:
        raw_password = target_cfg.get("pass")
    if raw_password is not None:
        params["password"] = str(_expand_env_vars(raw_password))
    sslmode = target_cfg.get("sslmode")
    if sslmode is not None:
        params["sslmode"] = str(_expand_env_vars(sslmode))
    return psycopg.conninfo.make_conninfo(**params)


def resolve_postgres_connection(
    project: ResolvedProject,
    *,
    dsn: str | None = None,
    prod_schema: str | None = None,
) -> PostgresConnectionInfo:
    """Resolve PostgreSQL DSN and production schema from explicit args, env, or `profiles.yml`."""
    target_cfg, profile_name, target_name = _load_postgres_profile_target(project)

    is_postgres_target = (
        isinstance(target_cfg, dict)
        and str(target_cfg.get("type") or "").strip().lower() in {"postgres", "postgresql"}
    )

    resolved_schema = (prod_schema or "").strip()
    if not resolved_schema and is_postgres_target and target_cfg.get("schema"):
        resolved_schema = str(_expand_env_vars(target_cfg["schema"])).strip()
    if not resolved_schema:
        resolved_schema = "public"

    resolved_dsn = dsn.strip() if isinstance(dsn, str) and dsn.strip() else None
    if resolved_dsn is None and project.manifest.shadow.connection_env:
        env_var_name = project.manifest.shadow.connection_env.strip()
        env_val = os.environ.get(env_var_name, "").strip()
        if not env_val:
            raise ValueError(
                f"PostgreSQL connection environment variable {env_var_name!r} "
                "declared in dataops-harness.yaml is unset or empty."
            )
        resolved_dsn = env_val

    if resolved_dsn is None:
        default_env_dsn = os.environ.get("DATAOPS_POSTGRES_URL", "").strip()
        if default_env_dsn:
            resolved_dsn = default_env_dsn

    if resolved_dsn is None and is_postgres_target:
        resolved_dsn = _build_dsn_from_profile_target(target_cfg)

    if not resolved_dsn:
        raise ValueError(
            "PostgreSQL connection DSN is not configured; set shadow.connection_env, "
            "DATAOPS_POSTGRES_URL, or a type: postgres target in profiles.yml."
        )

    return PostgresConnectionInfo(
        dsn=resolved_dsn,
        prod_schema=resolved_schema,
        profile_name=profile_name,
        target_name=target_name,
    )


def _sanitize_dsn_metadata(dsn: str) -> dict[str, Any]:
    try:
        parsed = psycopg.conninfo.conninfo_to_dict(dsn)
    except psycopg.Error:
        return {}
    safe: dict[str, Any] = {}
    for key in ("host", "port", "dbname", "sslmode"):
        val = parsed.get(key)
        if val is not None and str(val).strip():
            safe[key] = int(val) if key == "port" and str(val).isdigit() else str(val)
    return safe


def _dsn_to_dbt_output_config(
    dsn: str,
    *,
    shadow_schema: str,
    threads: int = 2,
) -> dict[str, Any]:
    parsed = psycopg.conninfo.conninfo_to_dict(dsn)
    raw_port = parsed.get("port")
    port = int(raw_port) if raw_port is not None and str(raw_port).isdigit() else 5432
    cfg: dict[str, Any] = {
        "type": "postgres",
        "host": str(parsed.get("host") or "localhost"),
        "port": port,
        "user": str(parsed.get("user") or "postgres"),
        "pass": "{{ env_var('DATAOPS_POSTGRES_PASSWORD', '') }}",
        "dbname": str(parsed.get("dbname") or "postgres"),
        "schema": shadow_schema,
        "threads": threads,
    }
    if parsed.get("sslmode"):
        cfg["sslmode"] = str(parsed["sslmode"])
    return cfg


def _dbt_password_from_dsn(dsn: str) -> str:
    """Extract a PostgreSQL password for subprocess-only env injection."""

    try:
        parsed = psycopg.conninfo.conninfo_to_dict(dsn)
    except psycopg.Error:
        return ""
    raw_password = parsed.get("password")
    return str(raw_password) if raw_password is not None and str(raw_password) != "" else ""


def _set_posix_mode(path: Path, mode: int) -> None:
    if os.name == "posix":
        os.chmod(path, mode)


def _format_pg_range(val: Range[Any]) -> str:
    if val.isempty:
        return "empty"
    left = "[" if val.lower_inc else "("
    right = "]" if val.upper_inc else ")"
    lower = "" if val.lower is None else str(_normalize_cell_value(val.lower))
    upper = "" if val.upper is None else str(_normalize_cell_value(val.upper))
    return f"{left}{lower},{upper}{right}"


def _normalize_cell_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, memoryview):
        return value.tobytes().hex()
    if isinstance(value, bytes):
        return value.hex()
    if isinstance(value, Range):
        return _format_pg_range(value)
    if isinstance(value, (list, tuple)):
        return [_normalize_cell_value(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _normalize_cell_value(v) for k, v in value.items()}
    if isinstance(value, _JSON_SCALAR_TYPES):
        return value
    return str(value)


def _list_postgres_relations(cur: Any, schema_name: str) -> list[tuple[str, str]]:
    cur.execute(
        """
        SELECT c.relname, c.relkind::text
        FROM pg_catalog.pg_class c
        JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
        WHERE n.nspname = %s
          AND c.relkind IN ('r', 'p', 'm', 'v')
          AND NOT c.relispartition
        ORDER BY CASE c.relkind
            WHEN 'r' THEN 0
            WHEN 'p' THEN 1
            WHEN 'm' THEN 2
            ELSE 3
        END, c.relname
        """,
        (schema_name,),
    )
    return [(str(r[0]), str(r[1])) for r in cur.fetchall()]


def _describe_postgres_relation(
    cur: Any,
    schema_name: str,
    table_name: str,
) -> list[tuple[str, str, str]]:
    cur.execute(
        """
        SELECT
            a.attname,
            pg_catalog.format_type(a.atttypid, a.atttypmod) AS formatted_type,
            t.typname
        FROM pg_catalog.pg_attribute a
        JOIN pg_catalog.pg_class c ON c.oid = a.attrelid
        JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
        JOIN pg_catalog.pg_type t ON t.oid = a.atttypid
        WHERE n.nspname = %s
          AND c.relname = %s
          AND c.relkind IN ('r', 'p', 'm', 'v')
          AND a.attnum > 0
          AND NOT a.attisdropped
        ORDER BY a.attnum
        """,
        (schema_name, table_name),
    )
    return [(str(r[0]), str(r[1]), str(r[2])) for r in cur.fetchall()]


def _resolve_pg_column(columns: Sequence[str], target: str) -> str | None:
    if target in columns:
        return target
    target_ci = target.lower()
    for col in columns:
        if col.lower() == target_ci:
            return col
    return None


def _execute_with_text_fallback(
    con: Any,
    cur: Any,
    primary_stmt: Any,
    fallback_stmt: Any,
) -> list[Any]:
    in_tx = not bool(getattr(con, "autocommit", False))
    if in_tx:
        cur.execute("SAVEPOINT pg_diff_sp")
        try:
            cur.execute(primary_stmt)
            rows = list(cur.fetchall())
            cur.execute("RELEASE SAVEPOINT pg_diff_sp")
            return rows
        except (psycopg.errors.UndefinedFunction, psycopg.errors.DatatypeMismatch):
            cur.execute("ROLLBACK TO SAVEPOINT pg_diff_sp")
            cur.execute("RELEASE SAVEPOINT pg_diff_sp")
            cur.execute(fallback_stmt)
            return list(cur.fetchall())
    try:
        cur.execute(primary_stmt)
        return list(cur.fetchall())
    except (psycopg.errors.UndefinedFunction, psycopg.errors.DatatypeMismatch):
        cur.execute(fallback_stmt)
        return list(cur.fetchall())


def compare_postgres_relations(
    con: Any,
    prod_schema: str,
    shadow_schema: str,
    table_name: str,
    key_column: str,
) -> DataDiffSummary:
    """Compare prod vs. shadow relations in PostgreSQL using NULL-safe, multiset-aware SQL."""
    prod_ref = sql.Identifier(prod_schema, table_name)
    shadow_ref = sql.Identifier(shadow_schema, table_name)

    with con.cursor() as cur:
        prod_desc = _describe_postgres_relation(cur, prod_schema, table_name)
        shadow_desc = _describe_postgres_relation(cur, shadow_schema, table_name)
        if not prod_desc or not shadow_desc:
            raise KeyError(
                f"Table {table_name!r} missing from schema {prod_schema!r} or {shadow_schema!r}"
            )
        prod_cols = [col for col, *_rest in prod_desc]
        shadow_cols = [col for col, *_rest in shadow_desc]
        prod_key = _resolve_pg_column(prod_cols, key_column)
        shadow_key = _resolve_pg_column(shadow_cols, key_column)
        if prod_key is None or shadow_key is None:
            raise KeyError(f"Key column {key_column!r} missing from table {table_name!r}")
        prod_key_ident = sql.Identifier(prod_key)
        shadow_key_ident = sql.Identifier(shadow_key)

        cur.execute(sql.SQL("SELECT COUNT(*) FROM {tbl}").format(tbl=prod_ref))
        prod_count = int(cur.fetchone()[0])
        cur.execute(sql.SQL("SELECT COUNT(*) FROM {tbl}").format(tbl=shadow_ref))
        shadow_count = int(cur.fetchone()[0])

        added_rows = _execute_with_text_fallback(
            con,
            cur,
            sql.SQL(
                "SELECT DISTINCT CAST(s.{skey} AS TEXT) "
                "FROM {shadow} s "
                "WHERE NOT EXISTS ("
                "SELECT 1 FROM {prod} p WHERE s.{skey} IS NOT DISTINCT FROM p.{pkey}"
                ") ORDER BY 1"
            ).format(
                skey=shadow_key_ident,
                pkey=prod_key_ident,
                shadow=shadow_ref,
                prod=prod_ref,
            ),
            sql.SQL(
                "SELECT DISTINCT CAST(s.{skey} AS TEXT) "
                "FROM {shadow} s "
                "WHERE NOT EXISTS ("
                "SELECT 1 FROM {prod} p "
                "WHERE CAST(s.{skey} AS TEXT) IS NOT DISTINCT FROM CAST(p.{pkey} AS TEXT)"
                ") ORDER BY 1"
            ).format(
                skey=shadow_key_ident,
                pkey=prod_key_ident,
                shadow=shadow_ref,
                prod=prod_ref,
            ),
        )
        added_keys = [str(r[0]) for r in added_rows]

        removed_rows = _execute_with_text_fallback(
            con,
            cur,
            sql.SQL(
                "SELECT DISTINCT CAST(p.{pkey} AS TEXT) "
                "FROM {prod} p "
                "WHERE NOT EXISTS ("
                "SELECT 1 FROM {shadow} s WHERE p.{pkey} IS NOT DISTINCT FROM s.{skey}"
                ") ORDER BY 1"
            ).format(
                pkey=prod_key_ident,
                skey=shadow_key_ident,
                shadow=shadow_ref,
                prod=prod_ref,
            ),
            sql.SQL(
                "SELECT DISTINCT CAST(p.{pkey} AS TEXT) "
                "FROM {prod} p "
                "WHERE NOT EXISTS ("
                "SELECT 1 FROM {shadow} s "
                "WHERE CAST(p.{pkey} AS TEXT) IS NOT DISTINCT FROM CAST(s.{skey} AS TEXT)"
                ") ORDER BY 1"
            ).format(
                pkey=prod_key_ident,
                skey=shadow_key_ident,
                shadow=shadow_ref,
                prod=prod_ref,
            ),
        )
        removed_keys = [str(r[0]) for r in removed_rows]

        schema_changed = prod_desc != shadow_desc
        changed_keys: list[str] = []
        if schema_changed:
            changed_rows = _execute_with_text_fallback(
                con,
                cur,
                sql.SQL(
                    "SELECT DISTINCT CAST(s.{skey} AS TEXT) "
                    "FROM {shadow} s "
                    "WHERE EXISTS ("
                    "SELECT 1 FROM {prod} p WHERE s.{skey} IS NOT DISTINCT FROM p.{pkey}"
                    ") ORDER BY 1"
                ).format(
                    skey=shadow_key_ident,
                    pkey=prod_key_ident,
                    shadow=shadow_ref,
                    prod=prod_ref,
                ),
                sql.SQL(
                    "SELECT DISTINCT CAST(s.{skey} AS TEXT) "
                    "FROM {shadow} s "
                    "WHERE EXISTS ("
                    "SELECT 1 FROM {prod} p "
                    "WHERE CAST(s.{skey} AS TEXT) IS NOT DISTINCT FROM CAST(p.{pkey} AS TEXT)"
                    ") ORDER BY 1"
                ).format(
                    skey=shadow_key_ident,
                    pkey=prod_key_ident,
                    shadow=shadow_ref,
                    prod=prod_ref,
                ),
            )
            changed_keys = [str(r[0]) for r in changed_rows]
        elif prod_cols:
            raw_cols = sql.SQL(", ").join(sql.Identifier(c) for c in prod_cols)
            text_cols = sql.SQL(", ").join(
                sql.SQL("CAST({col} AS TEXT) AS {col}").format(col=sql.Identifier(c))
                for c in prod_cols
            )
            diff_template = (
                "WITH "
                "shadow_only AS (SELECT {cols} FROM {shadow} EXCEPT ALL SELECT {cols} FROM {prod}), "
                "prod_only AS (SELECT {cols} FROM {prod} EXCEPT ALL SELECT {cols} FROM {shadow}), "
                "diff_rows AS (SELECT * FROM shadow_only UNION ALL SELECT * FROM prod_only) "
                "SELECT DISTINCT CAST(d.{pkey} AS TEXT) FROM diff_rows d "
                "WHERE EXISTS (SELECT 1 FROM {prod} p WHERE {join_p}) "
                "AND EXISTS (SELECT 1 FROM {shadow} s WHERE {join_s}) "
                "ORDER BY 1"
            )
            native_p = sql.SQL("d.{pkey} IS NOT DISTINCT FROM p.{pkey}").format(pkey=prod_key_ident)
            native_s = sql.SQL("d.{pkey} IS NOT DISTINCT FROM s.{skey}").format(
                pkey=prod_key_ident,
                skey=shadow_key_ident,
            )
            text_p = sql.SQL(
                "CAST(d.{pkey} AS TEXT) IS NOT DISTINCT FROM CAST(p.{pkey} AS TEXT)"
            ).format(pkey=prod_key_ident)
            text_s = sql.SQL(
                "CAST(d.{pkey} AS TEXT) IS NOT DISTINCT FROM CAST(s.{skey} AS TEXT)"
            ).format(pkey=prod_key_ident, skey=shadow_key_ident)
            changed_rows = _execute_with_text_fallback(
                con,
                cur,
                sql.SQL(diff_template).format(
                    cols=raw_cols,
                    shadow=shadow_ref,
                    prod=prod_ref,
                    pkey=prod_key_ident,
                    join_p=native_p,
                    join_s=native_s,
                ),
                sql.SQL(diff_template).format(
                    cols=text_cols,
                    shadow=shadow_ref,
                    prod=prod_ref,
                    pkey=prod_key_ident,
                    join_p=text_p,
                    join_s=text_s,
                ),
            )
            changed_keys = [str(r[0]) for r in changed_rows]

    is_identical = (
        not (added_keys or removed_keys or changed_keys) and prod_count == shadow_count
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


class PostgresAdapter(StorageAdapter):
    """Read-only SQL probing and schema-scoped table diffing against PostgreSQL."""

    def __init__(
        self,
        dsn: str | None = None,
        *,
        prod_schema: str | None = None,
        statement_timeout_ms: int = 30_000,
        project: ResolvedProject | None = None,
        connect_fn: Callable[[str], Any] | None = None,
    ) -> None:
        self._dsn = dsn.strip() if isinstance(dsn, str) and dsn.strip() else None
        cleaned_schema = (
            prod_schema.strip()
            if isinstance(prod_schema, str) and prod_schema.strip()
            else None
        )
        self._explicit_prod_schema = cleaned_schema
        self.prod_schema = cleaned_schema or "public"
        self.statement_timeout_ms = max(1, int(statement_timeout_ms))
        self._project = project
        self._connect_fn = connect_fn or psycopg.connect

    @classmethod
    def from_project(
        cls,
        project: ResolvedProject,
        *,
        dsn: str | None = None,
        prod_schema: str | None = None,
        statement_timeout_ms: int = 30_000,
        lazy: bool = True,
        connect_fn: Callable[[str], Any] | None = None,
    ) -> PostgresAdapter:
        """Construct a `PostgresAdapter` from project manifest, env vars, or `profiles.yml`."""
        if lazy:
            try:
                info = resolve_postgres_connection(project, dsn=dsn, prod_schema=prod_schema)
            except ValueError:
                return cls(
                    dsn=dsn,
                    prod_schema=prod_schema,
                    statement_timeout_ms=statement_timeout_ms,
                    project=project,
                    connect_fn=connect_fn,
                )
        else:
            info = resolve_postgres_connection(project, dsn=dsn, prod_schema=prod_schema)
        return cls(
            dsn=info.dsn,
            prod_schema=info.prod_schema,
            statement_timeout_ms=statement_timeout_ms,
            project=project,
            connect_fn=connect_fn,
        )

    def _resolve_connection(self) -> tuple[str, str]:
        if self._dsn:
            return self._dsn, self.prod_schema
        if self._project is not None:
            info = resolve_postgres_connection(
                self._project, prod_schema=self._explicit_prod_schema
            )
            self._dsn = info.dsn
            self.prod_schema = info.prod_schema
            return info.dsn, info.prod_schema
        raise ValueError("PostgreSQL connection DSN is not configured.")

    def _open_readonly(self) -> tuple[Any, str]:
        dsn, prod_schema = self._resolve_connection()
        con = self._connect_fn(dsn)
        try:
            con.autocommit = False
            with con.cursor() as cur:
                cur.execute("SET TRANSACTION READ ONLY")
                cur.execute(
                    sql.SQL("SET LOCAL statement_timeout = {}").format(
                        sql.Literal(self.statement_timeout_ms)
                    )
                )
                cur.execute(
                    sql.SQL("SET LOCAL search_path TO {}, public").format(
                        sql.Identifier(prod_schema)
                    )
                )
        except Exception:
            try:
                con.rollback()
            finally:
                con.close()
            raise
        return con, prod_schema

    def execute_readonly(self, sql_text: str) -> SqlQueryResult:
        """Execute one SQL query inside a server-enforced `READ ONLY` transaction."""
        start_ns = time.monotonic_ns()
        con, _schema = self._open_readonly()
        try:
            with con.cursor() as cur:
                cur.execute(sql_text)
                if cur.description is None:
                    columns: list[str] = []
                    rows: list[list[Any]] = []
                else:
                    columns = [str(desc[0]) for desc in cur.description]
                    rows = [
                        [_normalize_cell_value(cell) for cell in row]
                        for row in cur.fetchall()
                    ]
        finally:
            try:
                con.rollback()
            finally:
                con.close()

        duration_ms = round((time.monotonic_ns() - start_ns) / 1_000_000.0, 2)
        return SqlQueryResult(
            sql=sql_text,
            columns=columns,
            rows=rows,
            row_count=len(rows),
            duration_ms=duration_ms,
        )

    def data_diff_schemas(
        self,
        prod_schema: str,
        shadow_schema: str,
        table_name: str,
        key_column: str,
    ) -> DataDiffSummary:
        """Compare `table_name` across two PostgreSQL schemas in a read-only transaction."""
        con, _schema = self._open_readonly()
        try:
            return compare_postgres_relations(
                con, prod_schema, shadow_schema, table_name, key_column
            )
        finally:
            try:
                con.rollback()
            finally:
                con.close()

    def data_diff(
        self,
        prod_db: Path,
        shadow_db: Path,
        table_name: str,
        key_column: str,
    ) -> DataDiffSummary:
        """Satisfy `StorageAdapter.data_diff` by treating `prod_db`/`shadow_db` as schema names."""
        return self.data_diff_schemas(str(prod_db), str(shadow_db), table_name, key_column)


def _is_protected_or_prod_schema(schema_name: str, prod_schema: str) -> bool:
    lowered = schema_name.strip().lower()
    prod_lower = prod_schema.strip().lower()
    return (
        not lowered
        or lowered in _PG_PROTECTED_SCHEMAS
        or lowered == prod_lower
        or (bool(prod_lower) and lowered.startswith(f"{prod_lower}_"))
        or lowered.startswith("pg_")
    )


def _clone_schema_relations(
    cur: Any, src_schema: str, dst_schema: str
) -> tuple[list[str], list[str]]:
    relations = _list_postgres_relations(cur, src_schema)
    cloned: list[str] = []
    skipped_broken_views: list[str] = []
    for rel_name, rel_kind in relations:
        try:
            cur.execute(
                sql.SQL("CREATE TABLE {} AS SELECT * FROM {}").format(
                    sql.Identifier(dst_schema, rel_name),
                    sql.Identifier(src_schema, rel_name),
                )
            )
            cloned.append(rel_name)
        except psycopg.Error:
            if rel_kind != "v":
                raise
            skipped_broken_views.append(rel_name)
    return cloned, skipped_broken_views


def _collect_dbt_child_schemas(target_dir: Path, shadow_schema: str) -> list[str]:
    manifest_path = target_dir / "manifest.json"
    if not manifest_path.is_file():
        return []
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(payload, dict):
        return []
    nodes = payload.get("nodes")
    if not isinstance(nodes, dict):
        return []
    prefix = f"{shadow_schema}_"
    found: list[str] = []
    seen: set[str] = set()
    for node in nodes.values():
        if not isinstance(node, dict):
            continue
        raw_schema = str(node.get("schema") or "").strip()
        if raw_schema.startswith(prefix):
            schema_name = raw_schema[:_PG_MAX_IDENT_LEN]
            if schema_name not in seen:
                seen.add(schema_name)
                found.append(schema_name)
    return found


def _validate_dbt_manifest_isolation(
    target_dir: Path,
    shadow_schema: str,
    prod_schema: str,
) -> list[str]:
    manifest_path = target_dir / "manifest.json"
    if not manifest_path.is_file():
        return []
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(payload, dict):
        return []
    nodes = payload.get("nodes")
    if not isinstance(nodes, dict):
        return []

    shadow_lower = shadow_schema.lower()
    shadow_prefix = f"{shadow_lower}_"
    violations: list[str] = []
    for node_id, node in sorted(nodes.items()):
        if not isinstance(node, dict):
            continue
        if node.get("resource_type") not in {"model", "seed", "snapshot"}:
            continue
        cfg = node.get("config")
        if isinstance(cfg, dict):
            if cfg.get("enabled") is False:
                continue
            if str(cfg.get("materialized") or "").strip().lower() == "ephemeral":
                continue
        compiled_schema = str(node.get("schema") or "").strip()
        compiled_lower = compiled_schema.lower()
        inside_shadow = compiled_lower == shadow_lower or compiled_lower.startswith(shadow_prefix)
        if not inside_shadow or _is_protected_or_prod_schema(compiled_schema, prod_schema):
            label = str(node.get("name") or node_id)
            violations.append(
                f"Shadow isolation violation: dbt {node.get('resource_type')} {label!r} "
                f"targets non-shadow schema {compiled_schema!r} "
                f"(expected {shadow_schema!r} or '{shadow_schema}_*')."
            )
    return violations


class PostgresShadowBackend:
    """Isolated schema-per-Run `shadow_<run_id>` Shadow Backend for dbt-postgres repos."""

    backend_name: str = "postgres"
    preserve_artifacts: bool = False

    def __init__(
        self,
        project: ResolvedProject,
        *,
        lineage_adapter: LineageAdapterBase | None = None,
        dbt_executor: PostgresDbtExecutor | None = None,
        dsn: str | None = None,
        prod_schema: str | None = None,
        schema_prefix: str | None = None,
        connect_fn: Callable[[str], Any] | None = None,
    ) -> None:
        self.project = project
        self.lineage_adapter = lineage_adapter
        self._custom_dbt_executor = dbt_executor
        self._explicit_dsn = dsn
        self._explicit_prod_schema = prod_schema
        self.schema_prefix = schema_prefix or project.manifest.shadow.schema_prefix or "shadow_"
        self._connect_fn = connect_fn or psycopg.connect

    def _connection_info(self) -> PostgresConnectionInfo:
        return resolve_postgres_connection(
            self.project,
            dsn=self._explicit_dsn,
            prod_schema=self._explicit_prod_schema,
        )

    def _effective_dbt_rel(self) -> str | None:
        return self.project.dbt_project_rel if self.project.dbt_project_dir is not None else None

    def _run_dbt_cli(
        self,
        dbt_dir: Path,
        profiles_dir: Path,
        shadow_schema: str,
        args: list[str],
        *,
        target_dir: Path | None = None,
        log_dir: Path | None = None,
    ) -> subprocess.CompletedProcess[str]:
        if self._custom_dbt_executor is not None:
            return self._custom_dbt_executor(dbt_dir, profiles_dir, shadow_schema, args)
        dbt_exe = resolve_dbt_executable()
        env = os.environ.copy()
        env["DATAOPS_SHADOW_SCHEMA"] = shadow_schema
        dsn_password = _dbt_password_from_dsn(self._connection_info().dsn)
        if dsn_password:
            env["DATAOPS_POSTGRES_PASSWORD"] = dsn_password
        elif env.get("PGPASSWORD"):
            env["DATAOPS_POSTGRES_PASSWORD"] = env["PGPASSWORD"]
        else:
            env.pop("DATAOPS_POSTGRES_PASSWORD", None)
        if target_dir is not None:
            env["DBT_TARGET_PATH"] = str(target_dir)
        if log_dir is not None:
            env["DBT_LOG_PATH"] = str(log_dir)
        return subprocess.run(
            [dbt_exe, "--no-version-check", *args, "--profiles-dir", str(profiles_dir)],
            cwd=str(dbt_dir),
            env=env,
            text=True,
            capture_output=True,
            timeout=120,
            check=False,
        )

    def prepare_shadow(self, run_id: str, worktree_dir: Path, runs_dir: Path) -> ShadowContext:
        info = self._connection_info()
        shadow_schema = build_shadow_schema_name(run_id, prefix=self.schema_prefix)
        if _is_protected_or_prod_schema(shadow_schema, info.prod_schema):
            raise ValueError(
                f"Refusing to provision protected or production schema as shadow: {shadow_schema!r}"
            )
        shadow_root = runs_dir.resolve() / run_id / "shadow"
        if shadow_root.exists():
            shutil.rmtree(shadow_root)
        shadow_root.mkdir(parents=True, exist_ok=True)

        cloned_relations: list[str] = []
        skipped_broken_views: list[str] = []
        cloned_schema_pairs: list[list[str]] = []
        child_schemas: list[str] = []
        created_schemas: list[str] = []
        shadow_prefix_clean = (
            _PG_IDENT_SANITIZE_RE.sub("_", self.schema_prefix.strip().lower()).strip("_")
            or "shadow"
        ) + "_"
        resolved_prod_schema = info.prod_schema

        con = self._connect_fn(info.dsn)
        try:
            con.autocommit = True
            with con.cursor() as cur:
                cur.execute(
                    "SELECT nspname FROM pg_namespace WHERE nspname = %s LIMIT 1",
                    (info.prod_schema,),
                )
                if cur.fetchone() is None:
                    cur.execute(
                        "SELECT nspname FROM pg_namespace WHERE LOWER(nspname) = LOWER(%s) LIMIT 1",
                        (info.prod_schema,),
                    )
                    row = cur.fetchone()
                    if row and row[0]:
                        resolved_prod_schema = str(row[0])

                if _is_protected_or_prod_schema(shadow_schema, resolved_prod_schema):
                    raise ValueError(
                        "Refusing to provision protected or production schema as shadow: "
                        f"{shadow_schema!r}"
                    )

                try:
                    cur.execute(
                        sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(
                            sql.Identifier(shadow_schema)
                        )
                    )
                    cur.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(shadow_schema)))
                    created_schemas.append(shadow_schema)
                    cloned_relations, skipped_broken_views = _clone_schema_relations(
                        cur, resolved_prod_schema, shadow_schema
                    )
                    cloned_schema_pairs.append([resolved_prod_schema, shadow_schema])

                    prod_child_prefix = f"{resolved_prod_schema}_"
                    cur.execute(
                        """
                        SELECT nspname
                        FROM pg_namespace
                        WHERE LEFT(nspname, CHAR_LENGTH(%s)) = %s
                        ORDER BY nspname
                        """,
                        (prod_child_prefix, prod_child_prefix),
                    )
                    for (raw_child_schema,) in cur.fetchall():
                        prod_child = str(raw_child_schema)
                        lower_child = prod_child.lower()
                        if (
                            lower_child in _PG_PROTECTED_SCHEMAS
                            or lower_child == shadow_schema
                            or lower_child.startswith(("pg_", shadow_prefix_clean))
                        ):
                            continue
                        suffix = prod_child[len(prod_child_prefix) :]
                        if not suffix:
                            continue
                        shadow_child = f"{shadow_schema}_{suffix}"[:_PG_MAX_IDENT_LEN]
                        if (
                            _is_protected_or_prod_schema(shadow_child, resolved_prod_schema)
                            or shadow_child.lower() == lower_child
                            or shadow_child.lower() in {s.lower() for s in created_schemas}
                        ):
                            continue
                        cur.execute(
                            sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(
                                sql.Identifier(shadow_child)
                            )
                        )
                        cur.execute(
                            sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(shadow_child))
                        )
                        created_schemas.append(shadow_child)
                        _child_cloned, child_skipped = _clone_schema_relations(
                            cur, prod_child, shadow_child
                        )
                        skipped_broken_views.extend(child_skipped)
                        cloned_schema_pairs.append([prod_child, shadow_child])
                        child_schemas.append(shadow_child)
                except Exception:
                    for schema_name in reversed(created_schemas):
                        if not _is_protected_or_prod_schema(schema_name, resolved_prod_schema):
                            cur.execute(
                                sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(
                                    sql.Identifier(schema_name)
                                )
                            )
                    raise
        finally:
            con.close()

        metadata: dict[str, Any] = {
            "prod_schema": resolved_prod_schema,
            "cloned_relations": cloned_relations,
            "cloned_schema_pairs": cloned_schema_pairs,
            **_sanitize_dsn_metadata(info.dsn),
        }
        if child_schemas:
            metadata["child_schemas"] = child_schemas
        if skipped_broken_views:
            metadata["skipped_broken_views"] = skipped_broken_views

        return ShadowContext(
            run_id=run_id,
            backend_name=self.backend_name,
            worktree_dir=worktree_dir.resolve(),
            shadow_root=shadow_root,
            shadow_schema=shadow_schema,
            metadata=metadata,
        )

    def _write_shadow_profiles_yml(
        self,
        ctx: ShadowContext,
        dbt_dir: Path,
        info: PostgresConnectionInfo,
    ) -> Path:
        assert ctx.shadow_schema is not None
        dbt_cfg = _read_dbt_project_yml(dbt_dir, ctx.worktree_dir)
        profile_name = str(dbt_cfg.get("profile") or info.profile_name or "default").strip() or "default"
        # Always force a non-prod target name so prod-gated generate_schema_name macros stay isolated.
        target_name = "shadow"

        profiles_dir = ctx.shadow_root / "_dbt_profiles"
        profiles_file = profiles_dir / "profiles.yml"
        dir_existed = profiles_dir.exists()
        payload = {
            profile_name: {
                "target": target_name,
                "outputs": {
                    target_name: _dsn_to_dbt_output_config(
                        info.dsn, shadow_schema=ctx.shadow_schema
                    )
                },
            }
        }
        try:
            profiles_dir.mkdir(parents=True, exist_ok=True)
            _set_posix_mode(profiles_dir, 0o700)
            profiles_file.write_text(
                yaml.safe_dump(payload, sort_keys=False),
                encoding="utf-8",
            )
            _set_posix_mode(profiles_file, 0o600)
        except Exception:
            try:
                profiles_file.unlink(missing_ok=True)
            except OSError:
                pass
            if not dir_existed:
                shutil.rmtree(profiles_dir, ignore_errors=True)
            raise
        return profiles_dir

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
                failure_reasons=["PostgresShadowBackend context is missing shadow_schema."]
            )
        info = self._connection_info()
        prod_schema = str(ctx.metadata.get("prod_schema") or info.prod_schema)
        _rel, resolved_dbt_dir = resolve_dbt_subdir(ctx.worktree_dir, self._effective_dbt_rel())
        profiles_dir = self._write_shadow_profiles_yml(ctx, resolved_dbt_dir, info)
        target_dir = ctx.shadow_root / "_dbt_target"
        log_dir = ctx.shadow_root / "_dbt_logs"
        target_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)

        shadow_schema = ctx.shadow_schema
        try:
            if (
                self._custom_dbt_executor is None
                and (resolved_dbt_dir / "dbt_project.yml").is_file()
            ):
                parse_proc = self._run_dbt_cli(
                    resolved_dbt_dir,
                    profiles_dir,
                    shadow_schema,
                    ["parse"],
                    target_dir=target_dir,
                    log_dir=log_dir,
                )
                if parse_proc.returncode == 0:
                    violations = _validate_dbt_manifest_isolation(
                        target_dir, shadow_schema, prod_schema
                    )
                    if violations:
                        return ShadowExecutionResult(
                            spark_runs=[],
                            silver_overrides=dict(ctx.silver_overrides),
                            dbt_run_ok=False,
                            dbt_test_ok=False,
                            dbt_stdout=parse_proc.stdout,
                            dbt_stderr=parse_proc.stderr,
                            failure_reasons=violations,
                        )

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
                    shadow_schema,
                    cmd_args,
                    target_dir=target_dir,
                    log_dir=log_dir,
                ),
            )
        finally:
            existing_children = [
                str(item) for item in (ctx.metadata.get("child_schemas") or []) if item
            ]
            discovered_children = _collect_dbt_child_schemas(target_dir, shadow_schema)
            merged_children = list(dict.fromkeys([*existing_children, *discovered_children]))
            if merged_children:
                ctx.metadata["child_schemas"] = merged_children
        assert outcome is not None
        _ran, dbt_run_ok, dbt_test_ok, stdout, stderr, failure_reasons = outcome
        return ShadowExecutionResult(
            spark_runs=[],
            silver_overrides=dict(ctx.silver_overrides),
            dbt_run_ok=dbt_run_ok,
            dbt_test_ok=dbt_test_ok,
            dbt_stdout=stdout,
            dbt_stderr=stderr,
            failure_reasons=failure_reasons,
        )

    def execute_readonly_sql(self, ctx: ShadowContext, sql_text: str) -> list[list[Any]]:
        """Execute one read-only query against the Run's shadow PostgreSQL schema."""
        if not ctx.shadow_schema:
            raise ValueError("PostgresShadowBackend context is missing shadow_schema.")
        info = self._connection_info()
        con = self._connect_fn(info.dsn)
        try:
            con.autocommit = False
            with con.cursor() as cur:
                cur.execute("SET TRANSACTION READ ONLY")
                cur.execute(
                    sql.SQL("SET LOCAL search_path TO {}").format(
                        sql.Identifier(ctx.shadow_schema)
                    )
                )
                cur.execute(sql_text)
                rows = cur.fetchall() if cur.description is not None else []
        except psycopg.errors.UndefinedTable as exc:
            raise LookupError(str(exc)) from exc
        finally:
            try:
                con.rollback()
            finally:
                con.close()
        return [[_normalize_cell_value(cell) for cell in row] for row in rows]

    def _infer_shared_table_key(
        self, cur: Any, schema_name: str, table_name: str
    ) -> str | None:
        cur.execute(
            """
            SELECT kcu.column_name
            FROM information_schema.table_constraints tc
            JOIN information_schema.key_column_usage kcu
              ON tc.constraint_name = kcu.constraint_name
             AND tc.table_schema = kcu.table_schema
             AND tc.table_name = kcu.table_name
            WHERE tc.table_schema = %s
              AND tc.table_name = %s
              AND tc.constraint_type = 'PRIMARY KEY'
            ORDER BY kcu.ordinal_position
            LIMIT 1
            """,
            (schema_name, table_name),
        )
        pk_row = cur.fetchone()
        if pk_row and pk_row[0]:
            return str(pk_row[0])

        cols = [col for col, *_rest in _describe_postgres_relation(cur, schema_name, table_name)]
        for col in cols:
            if col == "id" or col.endswith(("_id", "_date")):
                return col
        return cols[0] if cols else None

    def diff_against_prod(self, ctx: ShadowContext) -> list[DataDiffSummary]:
        if not ctx.shadow_schema:
            return []
        info = self._connection_info()
        prod_schema = str(ctx.metadata.get("prod_schema") or info.prod_schema)
        adapter = PostgresAdapter(
            info.dsn,
            prod_schema=prod_schema,
            project=self.project,
            connect_fn=self._connect_fn,
        )
        con, _ = adapter._open_readonly()
        try:
            diffs: list[DataDiffSummary] = []
            mart_targets = discover_mart_diff_targets(self.lineage_adapter)
            all_nodes_fn = getattr(self.lineage_adapter, "all_nodes", None) if self.lineage_adapter else None
            all_nodes = all_nodes_fn() if callable(all_nodes_fn) else {}
            if not isinstance(all_nodes, dict):
                all_nodes = {}
            all_mart_names = [
                node.name
                for node in all_nodes.values()
                if getattr(node, "engine", None) == "dbt" and getattr(node, "layer", None) == "mart"
            ]

            with con.cursor() as cur:
                cur.execute(
                    "SELECT nspname FROM pg_namespace WHERE LOWER(nspname) = LOWER(%s) LIMIT 1",
                    (prod_schema,),
                )
                row = cur.fetchone()
                if row and row[0]:
                    prod_schema = str(row[0])

                schema_pairs: list[tuple[str, str]] = []
                seen_pairs: set[tuple[str, str]] = set()

                def _add_pair(p_schema: str, s_schema: str) -> None:
                    key = (p_schema, s_schema)
                    if p_schema and s_schema and key not in seen_pairs:
                        seen_pairs.add(key)
                        schema_pairs.append(key)

                _add_pair(prod_schema, ctx.shadow_schema)
                for pair in ctx.metadata.get("cloned_schema_pairs") or []:
                    if isinstance(pair, (list, tuple)) and len(pair) == 2:
                        _add_pair(str(pair[0]), str(pair[1]))
                child_prefix = f"{ctx.shadow_schema}_"
                manifest_raw_children: list[str] = []
                manifest_file = ctx.shadow_root / "_dbt_target" / "manifest.json"
                if manifest_file.is_file():
                    try:
                        m_payload = json.loads(manifest_file.read_text(encoding="utf-8"))
                        for m_node in (m_payload.get("nodes") or {}).values():
                            if isinstance(m_node, dict):
                                m_sch = str(m_node.get("schema") or "").strip()
                                if m_sch.startswith(child_prefix):
                                    manifest_raw_children.append(m_sch)
                    except (OSError, json.JSONDecodeError):
                        pass

                for s_child_raw in list(
                    dict.fromkeys(
                        [
                            *(str(item) for item in (ctx.metadata.get("child_schemas") or []) if item),
                            *manifest_raw_children,
                        ]
                    )
                ):
                    if not s_child_raw.startswith(child_prefix):
                        continue
                    suffix = s_child_raw[len(child_prefix) :]
                    if not suffix:
                        continue
                    s_child_norm = s_child_raw[:_PG_MAX_IDENT_LEN]
                    prefixed_prod = f"{prod_schema}_{suffix}"[:_PG_MAX_IDENT_LEN]
                    _add_pair(prefixed_prod, s_child_norm)
                    bare_prod = suffix[:_PG_MAX_IDENT_LEN]
                    if (
                        bare_prod.lower() != prod_schema.lower()
                        and not _is_protected_or_prod_schema(bare_prod, prod_schema)
                        and not bare_prod.lower().startswith("shadow_")
                    ):
                        cur.execute(
                            "SELECT nspname FROM pg_namespace WHERE LOWER(nspname) = LOWER(%s) LIMIT 1",
                            (bare_prod,),
                        )
                        bare_row = cur.fetchone()
                        if bare_row and bare_row[0]:
                            _add_pair(str(bare_row[0]), s_child_norm)

                for pair_prod_schema, pair_shadow_schema in schema_pairs:
                    prod_tables_ci = {
                        rel_name.lower(): rel_name
                        for rel_name, _kind in _list_postgres_relations(cur, pair_prod_schema)
                    }
                    shadow_tables_ci = {
                        rel_name.lower(): rel_name
                        for rel_name, _kind in _list_postgres_relations(cur, pair_shadow_schema)
                    }

                    shared_ci = {
                        k: v for k, v in prod_tables_ci.items() if k in shadow_tables_ci
                    }
                    if not shared_ci:
                        continue

                    targets = match_materialized_targets(
                        mart_targets,
                        shared_ci,
                        self.lineage_adapter,
                    )
                    filtered_targets = [
                        (tbl, key_col)
                        for tbl, key_col in targets
                        if tbl.lower() in shared_ci
                    ]
                    covered_ci = {tbl.lower() for tbl, _key_col in filtered_targets}

                    if all_mart_names:
                        extra_pairs = match_materialized_targets(
                            [(name, "__infer__") for name in sorted(set(all_mart_names))],
                            shared_ci,
                            self.lineage_adapter,
                        )
                        for resolved_tbl, _placeholder in extra_pairs:
                            if resolved_tbl.lower() in shared_ci and resolved_tbl.lower() not in covered_ci:
                                inferred_key = self._infer_shared_table_key(
                                    cur, pair_prod_schema, shared_ci[resolved_tbl.lower()]
                                )
                                if inferred_key:
                                    filtered_targets.append((shared_ci[resolved_tbl.lower()], inferred_key))
                                    covered_ci.add(resolved_tbl.lower())

                    if not filtered_targets:
                        for _lower_name, tbl_name in sorted(shared_ci.items()):
                            inferred_key = self._infer_shared_table_key(
                                cur, pair_prod_schema, tbl_name
                            )
                            if inferred_key:
                                filtered_targets.append((tbl_name, inferred_key))

                    for table_name, key_col in filtered_targets:
                        cur.execute("SAVEPOINT diff_table_sp")
                        try:
                            diffs.append(
                                compare_postgres_relations(
                                    con,
                                    pair_prod_schema,
                                    pair_shadow_schema,
                                    table_name,
                                    key_col,
                                )
                            )
                            cur.execute("RELEASE SAVEPOINT diff_table_sp")
                        except (KeyError, psycopg.Error):
                            cur.execute("ROLLBACK TO SAVEPOINT diff_table_sp")
                            cur.execute("RELEASE SAVEPOINT diff_table_sp")
            return diffs
        finally:
            try:
                con.rollback()
            finally:
                con.close()

    def teardown(self, ctx: ShadowContext) -> None:
        try:
            if ctx.shadow_schema:
                info = self._connection_info()
                prod_schema = str(ctx.metadata.get("prod_schema") or info.prod_schema)
                target_schema = ctx.shadow_schema
                recorded_children = [
                    str(item) for item in (ctx.metadata.get("child_schemas") or []) if item
                ]
                manifest_children = _collect_dbt_child_schemas(
                    ctx.shadow_root / "_dbt_target", target_schema
                )
                schemas_to_drop = list(
                    dict.fromkeys([target_schema, *recorded_children, *manifest_children])
                )
                con = self._connect_fn(info.dsn)
                try:
                    con.autocommit = True
                    with con.cursor() as cur:
                        for name in schemas_to_drop:
                            if _is_protected_or_prod_schema(name, prod_schema):
                                continue
                            cur.execute(
                                sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(
                                    sql.Identifier(name)
                                )
                            )
                finally:
                    con.close()
        finally:
            if ctx.shadow_root.exists():
                shutil.rmtree(ctx.shadow_root, ignore_errors=True)


__all__ = [
    "PostgresAdapter",
    "PostgresConnectionInfo",
    "PostgresDbtExecutor",
    "PostgresShadowBackend",
    "build_shadow_schema_name",
    "compare_postgres_relations",
    "resolve_postgres_connection",
]
