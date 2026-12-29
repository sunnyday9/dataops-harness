from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import duckdb
import psycopg

from src.adapters.base import LakehousePaths, LineageAdapterBase, StorageAdapter
from src.adapters.clickhouse_adapter import ClickHouseAdapter
from src.adapters.duckdb_adapter import DuckDBAdapter
from src.adapters.model_adapter import ToolDefinition
from src.adapters.postgres_adapter import PostgresAdapter
from src.adapters.spark_adapter import discover_java_home
from src.core.context import ToolCall, ToolResult
from src.core.raw_manifest import find_raw_manifest_hint, targets_raw_lakehouse_path
from src.core.worktree import (
    can_retry_with_unidiff_zero,
    extract_raw_patch_paths,
    format_patch_error,
    is_retryable_patch_apply_error,
    normalize_and_recount_unified_diff,
)

ALLOWED_GIT_SUBCOMMANDS = frozenset({"log", "diff", "blame", "show"})
_SPARK_SUBPROCESS_ENV_VARS = (
    "PATH",
    "HOME",
    "USER",
    "LANG",
    "LC_ALL",
    "TMPDIR",
    "TEMP",
    "TMP",
    "SPARK_HOME",
    "SPARK_LOCAL_IP",
    "SPARK_LOCAL_DIRS",
    "SPARK_CONF_DIR",
    "HADOOP_CONF_DIR",
    "PYTHONPATH",
    "SPARK_DRIVER_MEMORY",
    "SPARK_EVENT_LOG_DIR",
    "SPARK_DRIVER_EXTRA_JAVA_OPTIONS",
)
BLOCKED_GIT_FLAGS = (
    "--exec",
    "--upload-pack",
    "--receive-pack",
    "--ext-diff",
    "--no-index",
    "--output",
    "--git-dir",
    "--work-tree",
    "--config",
    "--textconv",
    "--paginate",
    "--pager",
    "--exec-path",
    "--html-path",
    "--man-path",
    "--info-path",
)
MAX_READ_LINES = 200
MAX_READ_OUTPUT_BYTES = 256 * 1024
MAX_GREP_MATCHES = 200
MAX_GREP_FILE_BYTES = 2 * 1024 * 1024
MAX_GREP_PATTERN_LENGTH = 512
MAX_GREP_OUTPUT_BYTES = 256 * 1024
MAX_GIT_OUTPUT_BYTES = 256 * 1024
MAX_PATCH_BYTES = 1024 * 1024
GIT_SUBPROCESS_TIMEOUT_SECONDS = 30.0
SKIP_GREP_DIRS = frozenset(
    {
        ".git",
        "lakehouse",
        "target",
        "logs",
        "spark_events",
        "spark-events",
        "event_logs",
        "event-logs",
        "spark_event_logs",
        "spark-event-logs",
        "dbt_packages",
        "__pycache__",
        ".venv",
    }
)


def _cap_output_bytes(
    text: str,
    max_bytes: int,
    *,
    marker: str = "\n... (output truncated)",
) -> str:
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    marker_bytes = marker.encode("utf-8")
    if len(marker_bytes) >= max_bytes:
        return marker_bytes[:max_bytes].decode("utf-8", errors="ignore")
    budget = max_bytes - len(marker_bytes)
    prefix = raw[:budget].decode("utf-8", errors="ignore")
    return prefix + marker


def _has_catastrophic_quantifier(pattern: str) -> bool:
    group_stack: list[bool] = []
    index = 0
    length = len(pattern)
    while index < length:
        ch = pattern[index]
        if ch == chr(92):
            index += 2
            continue
        if ch == "[":
            index += 1
            if index < length and pattern[index] == "^":
                index += 1
            if index < length and pattern[index] == "]":
                index += 1
            while index < length:
                if pattern[index] == chr(92):
                    index += 2
                    continue
                if pattern[index] == "]":
                    index += 1
                    break
                index += 1
            continue
        if ch == "(":
            group_stack.append(False)
            index += 1
            continue
        if ch in "*+":
            if group_stack:
                group_stack[-1] = True
            index += 1
            continue
        if ch == "{":
            end = pattern.find("}", index + 1)
            if end != -1 and re.fullmatch(r"\{\d+(?:,\d*)?\}", pattern[index : end + 1]):
                if group_stack:
                    group_stack[-1] = True
                index = end + 1
                continue
            index += 1
            continue
        if ch == ")":
            inner_has_quantifier = group_stack.pop() if group_stack else False
            next_index = index + 1
            group_is_quantified = False
            if next_index < length and pattern[next_index] in "*+":
                group_is_quantified = True
            elif next_index < length and pattern[next_index] == "{":
                end = pattern.find("}", next_index + 1)
                if end != -1 and re.fullmatch(
                    r"\{\d+(?:,\d*)?\}",
                    pattern[next_index : end + 1],
                ):
                    group_is_quantified = True
            if group_is_quantified and inner_has_quantifier:
                return True
            if inner_has_quantifier and group_stack:
                group_stack[-1] = True
            index += 1
            continue
        index += 1
    return False


def _render_sql_result_json(data: dict[str, Any], *, ensure_ascii: bool) -> str:
    rows = data.get("rows")
    if not isinstance(rows, list) or not rows:
        return json.dumps(data, ensure_ascii=ensure_ascii, separators=(",", ":"))
    meta_parts = [
        f"{json.dumps(key, ensure_ascii=ensure_ascii)}:"
        f"{json.dumps(value, ensure_ascii=ensure_ascii, separators=(',', ':'))}"
        for key, value in data.items()
        if key != "rows"
    ]
    prefix = "{" + (",".join(meta_parts) + "," if meta_parts else "") + '"rows":[\n'
    row_lines = ",\n".join(
        json.dumps(row, ensure_ascii=ensure_ascii, separators=(",", ":")) for row in rows
    )
    return f"{prefix}{row_lines}\n]}}"


def _format_sql_result_json(res: Any) -> str:
    data = res.model_dump(mode="json")
    rendered = _render_sql_result_json(data, ensure_ascii=False)
    try:
        rendered.encode("utf-8")
    except UnicodeEncodeError:
        return _render_sql_result_json(data, ensure_ascii=True)
    return rendered


class ToolRegistry:
    """Registry exposing strictly the six orthogonal atomic tools (Q2 Option A)."""

    def __init__(
        self,
        workspace_dir: Path,
        skills_dir: Path | None = None,
        lineage_adapter: LineageAdapterBase | None = None,
        duckdb_adapter: StorageAdapter | None = None,
        lakehouse_paths: LakehousePaths | None = None,
        *,
        storage_adapter: StorageAdapter | None = None,
    ) -> None:
        self.workspace_dir = workspace_dir.resolve()
        self.skills_dir = skills_dir.resolve() if skills_dir else None
        self.lineage_adapter = lineage_adapter
        resolved_storage = storage_adapter if storage_adapter is not None else duckdb_adapter
        self.storage_adapter = resolved_storage
        self.duckdb_adapter = resolved_storage
        self.lakehouse_paths = lakehouse_paths

    def definitions(self) -> list[ToolDefinition]:
        """Return the fixed 6-tool JSON-schema list kept identical across turns."""
        return [
            ToolDefinition(
                name="read_file",
                description=(
                    "Read a line range (max 200 lines per call) from a file inside "
                    "workspace/ or read-only skills/*.md playbooks."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer", "minimum": 1, "default": 1},
                        "end_line": {"type": "integer", "minimum": 1, "default": 200},
                    },
                    "required": ["path"],
                },
            ),
            ToolDefinition(
                name="grep_search",
                description=(
                    "Regex search inside workspace/ files. To search spill files, "
                    "set path to .scratch/ or a path inside it."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "path": {"type": "string", "default": "."},
                    },
                    "required": ["pattern"],
                },
            ),
            ToolDefinition(
                name="query_lineage",
                description=(
                    "Query N-hop upstream/downstream cross-engine lineage, columns, "
                    "and dbt tests for a table or model."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "table_name": {"type": "string"},
                        "direction": {
                            "type": "string",
                            "enum": ["upstream", "downstream", "both"],
                            "default": "both",
                        },
                        "depth": {"type": "integer", "minimum": 1, "maximum": 10, "default": 3},
                    },
                    "required": ["table_name"],
                },
            ),
            ToolDefinition(
                name="run_sql_readonly",
                description=(
                    "Execute read-only SQL against the lakehouse (configured storage adapter "
                    "by default: duckdb, postgres, or clickhouse; spark for EXPLAIN FORMATTED "
                    "or DESCRIBE HISTORY)."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "sql": {"type": "string"},
                        "engine": {
                            "type": "string",
                            "enum": ["duckdb", "postgres", "clickhouse", "spark"],
                            "default": "duckdb",
                        },
                    },
                    "required": ["sql"],
                },
            ),
            ToolDefinition(
                name="git_inspect",
                description="Inspect sandbox git history with read-only subcommands (log, diff, blame, show).",
                input_schema={
                    "type": "object",
                    "properties": {
                        "subcommand": {
                            "type": "string",
                            "enum": ["log", "diff", "blame", "show"],
                        },
                        "args": {
                            "type": "array",
                            "items": {"type": "string"},
                            "default": [],
                        },
                    },
                    "required": ["subcommand"],
                },
            ),
            ToolDefinition(
                name="apply_patch",
                description=(
                    "Apply a standard unified diff strictly inside workspace/. "
                    "Do not use '*** Begin Patch'. Every hunk header must include line numbers, "
                    "e.g.:\n--- a/file.py\n+++ b/file.py\n@@ -10,3 +10,3 @@\n context\n-old\n+new"
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "patch": {"type": "string"},
                    },
                    "required": ["patch"],
                },
            ),
        ]

    def _resolve_jailed_path(self, raw_path: str, *, allow_skills: bool) -> Path:
        cleaned = raw_path.strip()
        if not cleaned:
            raise PermissionError("Empty path is not permitted.")
        candidate = Path(cleaned)

        if allow_skills and self.skills_dir is not None and not candidate.is_absolute():
            normalized = cleaned.replace("\\", "/").lstrip("./")
            if normalized == "skills" or normalized.startswith("skills/"):
                skills_root = self.skills_dir
                rel_after_skills = (
                    normalized[len("skills/") :] if normalized.startswith("skills/") else ""
                )
                target = (skills_root / rel_after_skills).resolve()
                if not target.is_relative_to(skills_root):
                    raise PermissionError(f"Path escapes skills/: {raw_path}")
                return target

        resolved = (
            candidate.resolve()
            if candidate.is_absolute()
            else (self.workspace_dir / candidate).resolve()
        )
        if not resolved.is_relative_to(self.workspace_dir):
            raise PermissionError(f"Path escapes workspace/: {raw_path}")
        return resolved

    def _tool_read_file(self, args: dict[str, Any]) -> ToolResult:
        raw_path = str(args.get("path") or "")
        target = self._resolve_jailed_path(raw_path, allow_skills=True)
        if not target.is_file():
            output = f"File not found: {raw_path}"
            rel = (
                target.relative_to(self.workspace_dir).as_posix()
                if target.is_relative_to(self.workspace_dir)
                else None
            )
            if targets_raw_lakehouse_path(raw_path, rel):
                hint = find_raw_manifest_hint(self.workspace_dir)
                if hint is not None:
                    output = f"{output}\n{hint}"
            return ToolResult(
                tool_call_id="",
                name="read_file",
                output=output,
                is_error=True,
            )
        start_line = max(int(args.get("start_line") or 1), 1)
        requested_end = int(args.get("end_line") or (start_line + MAX_READ_LINES - 1))
        end_line = min(max(requested_end, start_line), start_line + MAX_READ_LINES - 1)

        slice_lines: list[str] = []
        slice_bytes = 0
        total = 0
        with target.open("rb") as handle:
            while True:
                line_no = total + 1
                if start_line <= line_no <= end_line and slice_bytes < MAX_READ_OUTPUT_BYTES:
                    remaining_budget = MAX_READ_OUTPUT_BYTES - slice_bytes
                    raw_line = handle.readline(remaining_budget + 1)
                    if not raw_line:
                        break
                    total += 1
                    truncated_line = False
                    if not raw_line.endswith(b"\n") and len(raw_line) > remaining_budget:
                        truncated_line = True
                        while True:
                            chunk = handle.readline(65536)
                            if not chunk or chunk.endswith(b"\n"):
                                break
                    text_line = raw_line[:remaining_budget].rstrip(b"\r\n").decode(
                        "utf-8", errors="replace"
                    )
                    if truncated_line:
                        text_line += " ... (line truncated)"
                    slice_lines.append(text_line)
                    slice_bytes += len(text_line.encode("utf-8")) + 1
                elif line_no < start_line:
                    saw_any = False
                    while True:
                        chunk = handle.readline(65536)
                        if not chunk:
                            break
                        saw_any = True
                        if chunk.endswith(b"\n"):
                            break
                    if not saw_any:
                        break
                    total += 1
                else:
                    raw_chunk = handle.read(65536)
                    if not raw_chunk:
                        break
                    # Count lines across the remainder in bounded chunks.
                    buf = raw_chunk
                    last_byte = buf[-1]
                    total += buf.count(b"\n")
                    while True:
                        raw_chunk = handle.read(65536)
                        if not raw_chunk:
                            break
                        total += raw_chunk.count(b"\n")
                        last_byte = raw_chunk[-1]
                    if last_byte != ord("\n"):
                        total += 1
                    break
        formatted = [
            f"{idx}: {line}"
            for idx, line in enumerate(slice_lines, start=start_line)
        ]
        header = f"# {raw_path} (lines {start_line}-{min(end_line, total)} of {total})"
        return ToolResult(
            tool_call_id="",
            name="read_file",
            output=_cap_output_bytes("\n".join([header, *formatted]), MAX_READ_OUTPUT_BYTES),
        )

    def _tool_grep_search(self, args: dict[str, Any]) -> ToolResult:
        pattern = str(args.get("pattern") or "")
        raw_root = str(args.get("path") or ".")
        if not pattern:
            return ToolResult(
                tool_call_id="",
                name="grep_search",
                output="Pattern must not be empty.",
                is_error=True,
            )
        if len(pattern) > MAX_GREP_PATTERN_LENGTH:
            return ToolResult(
                tool_call_id="",
                name="grep_search",
                output=(
                    f"Pattern is too long ({len(pattern)} chars); "
                    f"maximum is {MAX_GREP_PATTERN_LENGTH}."
                ),
                is_error=True,
            )
        if _has_catastrophic_quantifier(pattern):
            return ToolResult(
                tool_call_id="",
                name="grep_search",
                output="Pattern contains nested quantifiers that risk catastrophic backtracking.",
                is_error=True,
            )
        regex = re.compile(pattern)
        root = self._resolve_jailed_path(raw_root, allow_skills=False)
        scratch_root = self.workspace_dir / ".scratch"
        cleaned_root = raw_root.strip()
        lexical_root = Path(os.path.abspath(self.workspace_dir / cleaned_root))
        skip_dirs = SKIP_GREP_DIRS
        if not (
            ".." not in Path(cleaned_root).parts
            and lexical_root.is_relative_to(scratch_root)
            and root.is_relative_to(scratch_root)
        ):
            skip_dirs = skip_dirs | {".scratch"}
        if root.is_file():
            files = [root]
        elif root.is_dir():
            files = self._iter_pruned_grep_files(root, skip_dirs=skip_dirs)
        else:
            files = iter(())

        matches: list[str] = []
        output_bytes = 0
        for file_path in files:
            if file_path.is_symlink() or not file_path.is_file():
                continue
            try:
                resolved_file = file_path.resolve()
            except OSError:
                continue
            if not resolved_file.is_relative_to(self.workspace_dir):
                continue
            if root.is_dir() and resolved_file.name.lower() == "raw_sample_manifest.json":
                continue
            rel = file_path.relative_to(self.workspace_dir)
            if any(part in skip_dirs for part in rel.parts):
                continue
            try:
                if file_path.stat().st_size > MAX_GREP_FILE_BYTES:
                    continue
            except OSError:
                continue
            try:
                text = file_path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            for line_no, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    entry = f"{rel.as_posix()}:{line_no}: {line}"
                    matches.append(entry)
                    output_bytes += len(entry.encode("utf-8")) + 1
                    if len(matches) >= MAX_GREP_MATCHES:
                        matches.append("... (truncated at 200 matches)")
                        return ToolResult(
                            tool_call_id="",
                            name="grep_search",
                            output=_cap_output_bytes(
                                "\n".join(matches), MAX_GREP_OUTPUT_BYTES
                            ),
                        )
                    if output_bytes > MAX_GREP_OUTPUT_BYTES:
                        return ToolResult(
                            tool_call_id="",
                            name="grep_search",
                            output=_cap_output_bytes(
                                "\n".join(matches), MAX_GREP_OUTPUT_BYTES
                            ),
                        )

        return ToolResult(
            tool_call_id="",
            name="grep_search",
            output=(
                _cap_output_bytes("\n".join(matches), MAX_GREP_OUTPUT_BYTES)
                if matches
                else "No matches found."
            ),
        )

    @staticmethod
    def _iter_pruned_grep_files(
        root: Path,
        *,
        skip_dirs: frozenset[str],
    ) -> Iterator[Path]:
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            current = Path(dirpath)
            dirnames[:] = sorted(
                name
                for name in dirnames
                if name not in skip_dirs and not (current / name).is_symlink()
            )
            for name in sorted(filenames):
                yield current / name

    def _tool_query_lineage(self, args: dict[str, Any]) -> ToolResult:
        if self.lineage_adapter is None:
            return ToolResult(
                tool_call_id="",
                name="query_lineage",
                output="LineageAdapter is not configured.",
                is_error=True,
            )
        table_name = str(args.get("table_name") or "")
        direction: Literal["upstream", "downstream", "both"] = args.get(
            "direction", "both"
        )
        depth = int(args.get("depth") or 3)
        subgraph = self.lineage_adapter.query_lineage(
            table_name=table_name, direction=direction, depth=depth
        )
        return ToolResult(
            tool_call_id="",
            name="query_lineage",
            output=subgraph.model_dump_json(indent=2),
        )

    def _tool_run_sql_readonly(self, args: dict[str, Any]) -> ToolResult:
        sql = str(args.get("sql") or "")
        raw_engine = args.get("engine")
        engine = "" if raw_engine is None else str(raw_engine).strip().lower()
        if not engine or engine == "duckdb":
            adapter = self.storage_adapter
            if adapter is None or (engine == "duckdb" and not isinstance(adapter, DuckDBAdapter)):
                return ToolResult(
                    tool_call_id="",
                    name="run_sql_readonly",
                    output="DuckDBAdapter is not configured.",
                    is_error=True,
                )
            res = adapter.execute_readonly(sql)
            return ToolResult(
                tool_call_id="",
                name="run_sql_readonly",
                output=_format_sql_result_json(res),
            )
        if engine == "clickhouse":
            adapter = self.storage_adapter
            if not isinstance(adapter, ClickHouseAdapter):
                return ToolResult(
                    tool_call_id="",
                    name="run_sql_readonly",
                    output="ClickHouseAdapter is not configured.",
                    is_error=True,
                )
            res = adapter.execute_readonly(sql)
            return ToolResult(
                tool_call_id="",
                name="run_sql_readonly",
                output=_format_sql_result_json(res),
            )
        if engine == "postgres":
            adapter = self.storage_adapter
            if not isinstance(adapter, PostgresAdapter):
                return ToolResult(
                    tool_call_id="",
                    name="run_sql_readonly",
                    output="PostgresAdapter is not configured.",
                    is_error=True,
                )
            res = adapter.execute_readonly(sql)
            return ToolResult(
                tool_call_id="",
                name="run_sql_readonly",
                output=_format_sql_result_json(res),
            )
        if engine == "spark":
            return self._run_spark_readonly_sql(sql)
        return ToolResult(
            tool_call_id="",
            name="run_sql_readonly",
            output=f"Unsupported SQL engine: {engine}",
            is_error=True,
        )

    def _run_spark_readonly_sql(self, sql: str) -> ToolResult:
        paths = (
            self.lakehouse_paths
            or getattr(self.duckdb_adapter, "paths", None)
            or LakehousePaths.from_workspace(self.workspace_dir)
        )
        # Always load spark_config.py from the trusted production repo definition,
        # never from the agent-writable worktree copy.
        spark_jobs_dir = paths.spark_jobs_dir.resolve()
        prod_silver_dir = paths.prod_silver_dir
        if not prod_silver_dir.is_dir():
            return ToolResult(
                tool_call_id="",
                name="run_sql_readonly",
                output=f"Production silver directory not found: {prod_silver_dir}",
                is_error=True,
            )
        java_home = discover_java_home()
        json_prefix = "__DATAOPS_SPARK_SQL_JSON__"
        helper_code = (
            "import json, re, sys\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, str(Path(sys.argv[1])))\n"
            "from spark_config import build_spark_session\n"
            "silver_dir = Path(sys.argv[2])\n"
            "sql_text = sys.argv[3]\n"
            "json_prefix = sys.argv[4]\n"
            "spark = build_spark_session('readonly_probe')\n"
            "try:\n"
            "    delta_paths = {}\n"
            "    for p in sorted(silver_dir.iterdir()):\n"
            "        if p.is_dir() and (p / '_delta_log').is_dir():\n"
            "            delta_paths[p.name.lower()] = str(p.resolve())\n"
            "            spark.read.format('delta').load(str(p)).createOrReplaceTempView(p.name)\n"
            "    m = re.match(r'^\\s*DESCRIBE\\s+(HISTORY|DETAIL)\\s+([A-Za-z_][A-Za-z0-9_]*)\\s*;?\\s*$', sql_text, re.IGNORECASE)\n"
            "    if m and m.group(2).lower() in delta_paths:\n"
            "        sql_text = f'DESCRIBE {m.group(1).upper()} delta.`{delta_paths[m.group(2).lower()]}`'\n"
            "    df = spark.sql(sql_text)\n"
            "    rows = [list(r) for r in df.limit(50).collect()]\n"
            "    print(json_prefix + json.dumps({'columns': df.columns, 'rows': rows, 'row_count': len(rows)}, default=str))\n"
            "finally:\n"
            "    spark.stop()\n"
        )
        env = {
            key: os.environ[key]
            for key in _SPARK_SUBPROCESS_ENV_VARS
            if key in os.environ
        }
        env["JAVA_HOME"] = str(java_home)
        env["PATH"] = f"{java_home / 'bin'}:{env.get('PATH', '')}"
        env["PYSPARK_PYTHON"] = sys.executable
        env["PYSPARK_DRIVER_PYTHON"] = sys.executable
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                helper_code,
                str(spark_jobs_dir),
                str(prod_silver_dir),
                sql,
                json_prefix,
            ],
            cwd=str(spark_jobs_dir),
            env=env,
            text=True,
            capture_output=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0:
            return ToolResult(
                tool_call_id="",
                name="run_sql_readonly",
                output=proc.stderr.strip() or proc.stdout.strip(),
                is_error=True,
            )
        # Strip Apache Ivy / Spark JVM stdout chatter emitted before the sentinel-prefixed JSON line.
        json_output = next(
            (
                line[len(json_prefix) :]
                for line in reversed(proc.stdout.splitlines())
                if line.startswith(json_prefix)
            ),
            proc.stdout.strip(),
        )
        return ToolResult(
            tool_call_id="",
            name="run_sql_readonly",
            output=json_output,
        )

    def _tool_git_inspect(self, args: dict[str, Any]) -> ToolResult:
        subcommand = str(args.get("subcommand") or "")
        if subcommand not in ALLOWED_GIT_SUBCOMMANDS:
            return ToolResult(
                tool_call_id="",
                name="git_inspect",
                output=f"Disallowed git subcommand: {subcommand!r}",
                is_error=True,
                blocked=True,
            )
        extra_args = [str(a) for a in (args.get("args") or [])]
        for flag in extra_args:
            lowered = flag.lower()
            is_short_bad = (
                len(flag) >= 2
                and flag[0] == "-"
                and flag[1] != "-"
                and flag[1] in {"c", "C", "o"}
            )
            is_long_bad = any(
                lowered == bad or lowered.startswith(f"{bad}=") for bad in BLOCKED_GIT_FLAGS
            )
            is_bad_path = (
                flag.startswith(("/", "~"))
                or flag == ".."
                or "../" in flag
                or "/.." in flag
                or "..\\" in flag
            )
            if is_short_bad or is_long_bad or is_bad_path:
                return ToolResult(
                    tool_call_id="",
                    name="git_inspect",
                    output=f"Disallowed git flag or host path argument: {flag!r}",
                    is_error=True,
                    blocked=True,
                )

        proc = subprocess.run(
            ["git", subcommand, *extra_args],
            cwd=str(self.workspace_dir),
            text=True,
            capture_output=True,
            check=False,
            timeout=GIT_SUBPROCESS_TIMEOUT_SECONDS,
        )
        output = proc.stdout if proc.returncode == 0 else (proc.stderr or proc.stdout)
        return ToolResult(
            tool_call_id="",
            name="git_inspect",
            output=_cap_output_bytes(
                output.strip() or "(empty git output)", MAX_GIT_OUTPUT_BYTES
            ),
            is_error=proc.returncode != 0,
        )

    def _extract_patch_targets(self, patch_text: str) -> list[str]:
        raw_paths = extract_raw_patch_paths(patch_text)
        targets: list[str] = []
        for raw_target in raw_paths:
            resolved = self._resolve_jailed_path(raw_target, allow_skills=False)
            rel_norm = raw_target.strip().replace("\\", "/")
            while rel_norm.startswith("./"):
                rel_norm = rel_norm[2:]
            parts = PurePosixPath(rel_norm).parts
            if rel_norm and not rel_norm.startswith("/") and ".." not in parts:
                cur = self.workspace_dir
                for part in parts:
                    cur = cur / part
                    if cur.is_symlink():
                        raise PermissionError(
                            f"Symbolic link target in apply_patch is forbidden: {raw_target}"
                        )
            rel = resolved.relative_to(self.workspace_dir).as_posix()
            if rel == ".git" or rel.startswith(".git/"):
                raise PermissionError(f"Patching .git/ is forbidden: {raw_target}")
            if rel not in targets:
                targets.append(rel)
        return targets

    def _tool_apply_patch(self, args: dict[str, Any]) -> ToolResult:
        patch_text = str(args.get("patch") or "")
        if not patch_text.strip():
            return ToolResult(
                tool_call_id="",
                name="apply_patch",
                output="Patch text must not be empty.",
                is_error=True,
            )
        if len(patch_text.encode("utf-8")) > MAX_PATCH_BYTES:
            return ToolResult(
                tool_call_id="",
                name="apply_patch",
                output=f"Patch exceeds maximum size of {MAX_PATCH_BYTES} bytes.",
                is_error=True,
            )
        try:
            validated = normalize_and_recount_unified_diff(
                patch_text, validate_targets=self._extract_patch_targets
            )
        except ValueError as exc:
            return ToolResult(
                tool_call_id="",
                name="apply_patch",
                output=format_patch_error(patch_text, exc),
                is_error=True,
            )

        targets = list(validated.targets)
        patch_bytes = validated.patch_text.encode("utf-8")
        check_proc = subprocess.run(
            ["git", "apply", "--check", "-"],
            cwd=str(self.workspace_dir),
            input=patch_bytes,
            capture_output=True,
            check=False,
            timeout=GIT_SUBPROCESS_TIMEOUT_SECONDS,
        )
        apply_args: tuple[str, ...] = ()
        if check_proc.returncode != 0:
            check_err = check_proc.stderr.decode("utf-8", errors="replace").strip()
            can_retry = (
                is_retryable_patch_apply_error(check_err)
                and can_retry_with_unidiff_zero(validated.patch_text)
            )
            if can_retry:
                retry_proc = subprocess.run(
                    ["git", "apply", "--unidiff-zero", "--check", "-"],
                    cwd=str(self.workspace_dir),
                    input=patch_bytes,
                    capture_output=True,
                    check=False,
                    timeout=GIT_SUBPROCESS_TIMEOUT_SECONDS,
                )
                if retry_proc.returncode == 0:
                    apply_args = ("--unidiff-zero",)
                else:
                    retry_err = retry_proc.stderr.decode("utf-8", errors="replace").strip()
                    check_err = retry_err or check_err
            if not apply_args:
                return ToolResult(
                    tool_call_id="",
                    name="apply_patch",
                    output=format_patch_error(
                        validated.patch_text, f"git apply --check failed:\n{check_err}"
                    ),
                    is_error=True,
                )

        apply_proc = subprocess.run(
            ["git", "apply", *apply_args, "-"],
            cwd=str(self.workspace_dir),
            input=patch_bytes,
            capture_output=True,
            check=False,
            timeout=GIT_SUBPROCESS_TIMEOUT_SECONDS,
        )
        if apply_proc.returncode != 0:
            apply_err = apply_proc.stderr.decode("utf-8", errors="replace").strip()
            return ToolResult(
                tool_call_id="",
                name="apply_patch",
                output=f"git apply failed:\n{apply_err}",
                is_error=True,
            )

        output = f"Applied patch to: {', '.join(targets)}"
        if validated.stripped_end_patch_trailer:
            output += (
                "\nNote: stripped standalone trailing '*** End Patch' line; "
                "omit Codex markers in unified diffs."
            )
        return ToolResult(
            tool_call_id="",
            name="apply_patch",
            output=output,
            metadata={"patched_files": targets},
        )

    def execute(self, tool_call: ToolCall) -> ToolResult:
        """Dispatch one of the six registered orthogonal tools."""
        handlers = {
            "read_file": self._tool_read_file,
            "grep_search": self._tool_grep_search,
            "query_lineage": self._tool_query_lineage,
            "run_sql_readonly": self._tool_run_sql_readonly,
            "git_inspect": self._tool_git_inspect,
            "apply_patch": self._tool_apply_patch,
        }
        handler = handlers.get(tool_call.name)
        if handler is None:
            return ToolResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                output=f"Unknown tool: {tool_call.name!r}",
                is_error=True,
            )
        try:
            result = handler(tool_call.arguments)
            return result.model_copy(update={"tool_call_id": tool_call.id})
        except PermissionError as exc:
            return ToolResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                output=f"Permission denied: {exc}",
                is_error=True,
                blocked=True,
            )
        except (
            ValueError,
            KeyError,
            OSError,
            re.error,
            subprocess.SubprocessError,
            duckdb.Error,
            psycopg.Error,
            RuntimeError,
        ) as exc:
            output = f"{type(exc).__name__}: {exc}"
            if (
                tool_call.name == "run_sql_readonly"
                and isinstance(exc, duckdb.PermissionException)
                and "file system operations are disabled" in str(exc).lower()
            ):
                hint = find_raw_manifest_hint(self.workspace_dir)
                if hint is not None:
                    output = f"{output}\n{hint}"
            return ToolResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                output=output,
                is_error=True,
            )
