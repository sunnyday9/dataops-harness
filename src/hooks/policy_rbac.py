from __future__ import annotations

import posixpath
import re
from pathlib import Path
from typing import Any

from sqlglot import exp

from src.core.context import RunState, ToolCall
from src.core.policy import PoliciesConfig, RolePolicy, load_policies, normalize_sql_dialect
from src.core.raw_manifest import targets_raw_lakehouse_path
from src.core.worktree import extract_raw_patch_paths, format_patch_error
from src.hooks.base import PreToolDecision, PreToolUseHook
from src.hooks.sql_guard import (
    extract_referenced_tables,
    func_name,
    is_blocked_escape_func,
    is_explain_analyze,
    is_explain_statement,
    parse_single_statement,
    unwrap_explain,
)

_SPARK_LOG_SEGMENTS = frozenset(
    {
        "spark_events",
        "spark-events",
        "event_logs",
        "event-logs",
        "event_log",
        "event-log",
        "spark_event_logs",
        "spark-event-logs",
    }
)
_SPARK_LOG_FILENAME_RE = re.compile(r"(?:spark[-_]?events?|event[-_]?logs?)", re.IGNORECASE)


def _strip_dot_slash_prefix(path: str) -> str:
    while path.startswith("./"):
        path = path[2:]
    return path


def _normalize_patch_entry(entry: str) -> str:
    return _strip_dot_slash_prefix(entry.strip().replace("\\", "/"))


def _patch_target_allowed(rel_path: str, allow_patch_paths: list[str]) -> bool:
    for raw_entry in allow_patch_paths:
        entry = _normalize_patch_entry(raw_entry)
        if not entry:
            continue
        if entry.endswith("/"):
            if rel_path.startswith(entry):
                return True
        elif rel_path == entry or rel_path.startswith(f"{entry}/"):
            return True
    return False


def _is_direct_agg(agg: exp.AggFunc, select_expr: exp.Select) -> bool:
    parent = agg.parent
    while parent is not None and parent is not select_expr:
        if isinstance(parent, (exp.Window, exp.Select, exp.Subquery, exp.CTE)):
            return False
        parent = parent.parent
    return parent is select_expr


def _is_direct_star(star: exp.Star, select_expr: exp.Select) -> bool:
    parent = star.parent
    while parent is not None and parent is not select_expr:
        if isinstance(parent, (exp.AggFunc, exp.Select, exp.Subquery, exp.CTE)):
            return False
        parent = parent.parent
    return parent is select_expr


def _is_inside_direct_agg_or_subquery(col: exp.Column, select_expr: exp.Select) -> bool:
    parent = col.parent
    while parent is not None and parent is not select_expr:
        if isinstance(parent, (exp.Select, exp.Subquery, exp.CTE)):
            return True
        if isinstance(parent, exp.AggFunc) and _is_direct_agg(parent, select_expr):
            return True
        parent = parent.parent
    return False


def _col_signature(col: exp.Column) -> str:
    return col.name.lower() if col.name else ""


_DISALLOWED_AGG_MODE_FUNCS = frozenset(
    {
        "list",
        "array_agg",
        "array_unique_agg",
        "collect_list",
        "collect_set",
        "string_agg",
        "group_concat",
        "first",
        "last",
        "any_value",
        "arg_min",
        "arg_max",
        "arg_min_null",
        "arg_max_null",
        "min_by",
        "max_by",
        "histogram",
        "map",
        "map_agg",
        "object_agg",
        "struct_pack",
        "json_group_array",
        "json_group_object",
        "json_agg",
        "jsonb_agg",
        "json_object_agg",
        "jsonb_object_agg",
        "j_s_o_n_array_agg",
        "j_s_o_n_object_agg",
        "xmlagg",
        "grouparray",
        "groupuniqarray",
        "grouparraysample",
        "grouparraylast",
        "grouparraymovingavg",
        "grouparraymovingsum",
        "grouparrayif",
        "any",
        "anylast",
        "anyheavy",
        "argmin",
        "argmax",
        "topk",
        "topkweighted",
        "grouparraysorted",
        "grouparraysortedornull",
        "singlevalueornull",
        "anyrespectnulls",
    }
)
_NORMALIZED_DISALLOWED_AGG_MODE_FUNCS = frozenset(
    name.replace("_", "") for name in _DISALLOWED_AGG_MODE_FUNCS
)

_ROW_SERIALIZE_FUNCS = frozenset(
    {
        "to_json",
        "row_to_json",
        "json",
        "json_object",
        "json_array",
        "json_group_array",
        "json_group_object",
        "struct_pack",
        "to_struct",
        "format",
        "printf",
        "concat",
        "concat_ws",
        "substr",
        "substring",
        "left",
        "right",
        "replace",
        "reverse",
        "regexp_extract",
        "array_to_string",
        "string_agg",
        "group_concat",
        "to_hex",
        "hex",
        "base64",
        "encode",
    }
)


def _is_null_check(col: exp.Column) -> bool:
    return (
        isinstance(col.parent, exp.Is)
        and col.arg_key == "this"
        and isinstance(col.parent.expression, exp.Null)
    )


def _is_count_arg(col: exp.Column) -> bool:
    parent = col.parent
    if isinstance(parent, exp.Count) and col.arg_key == "this":
        return True
    return (
        isinstance(parent, exp.Distinct)
        and isinstance(parent.parent, exp.Count)
        and parent.arg_key == "this"
    )


def _is_tainted_raw_expr(expr: exp.Expression, tainted_cols: set[str]) -> bool:
    return any(
        _col_signature(col) in tainted_cols
        and not _is_count_arg(col)
        and not _is_null_check(col)
        for col in expr.find_all(exp.Column)
    )


def _nearest_enclosing_select(node: exp.Expression) -> exp.Select | None:
    cur = node.parent
    while cur is not None:
        if isinstance(cur, exp.Select):
            return cur
        cur = cur.parent
    return None


def _collect_direct_source_refs(sel: exp.Select) -> tuple[set[str], set[str]]:
    explicit_aliases: set[str] = set()
    table_names: set[str] = set()
    containers: list[exp.Expression] = []
    if sel.args.get("from_") is not None:
        containers.append(sel.args["from_"])
    containers.extend(sel.args.get("joins") or [])
    for container in containers:
        src = container.this
        if isinstance(src, exp.Table):
            if src.name:
                table_names.add(src.name.lower())
            alias_node = src.args.get("alias")
            if isinstance(alias_node, exp.TableAlias) and alias_node.name and not alias_node.columns:
                explicit_aliases.add(alias_node.name.lower())
        elif isinstance(src, exp.Subquery):
            alias_node = src.args.get("alias")
            if isinstance(alias_node, exp.TableAlias) and alias_node.name and not alias_node.columns:
                explicit_aliases.add(alias_node.name.lower())
    return explicit_aliases, table_names


def _check_whole_row_refs(role: str, stmt: exp.Expression) -> str | None:
    for sel in stmt.find_all(exp.Select):
        explicit_aliases, table_names = _collect_direct_source_refs(sel)
        if not explicit_aliases and not table_names:
            continue
        for col in sel.find_all(exp.Column):
            if _nearest_enclosing_select(col) is not sel:
                continue
            if col.table or isinstance(col.this, exp.Star):
                continue
            if _is_count_arg(col) or _is_null_check(col):
                continue
            name = col.name.lower()
            parent = col.parent
            if name in explicit_aliases:
                if isinstance(parent, exp.Select) and col.arg_key == "expressions":
                    continue
                return (
                    f"Role {role!r} cannot pass row alias {name!r} to "
                    f"{parent.__class__.__name__} when PII policies are active."
                )
            if name in table_names and (
                isinstance(
                    parent,
                    (exp.Cast, exp.Like, exp.ILike, exp.Glob, exp.RegexpLike, exp.DPipe, exp.Predicate, exp.Anonymous),
                )
                or (isinstance(parent, exp.Func) and func_name(parent) in _ROW_SERIALIZE_FUNCS)
            ):
                return (
                    f"Role {role!r} cannot serialize or probe whole row {name!r} via "
                    f"{parent.__class__.__name__} when PII policies are active."
                )
    return None


def _iter_branch_selects(expr: exp.Expression | None) -> list[exp.Select]:
    if isinstance(expr, exp.Select):
        return [expr]
    if isinstance(expr, exp.SetOperation):
        return [*_iter_branch_selects(expr.this), *_iter_branch_selects(expr.expression)]
    return []


def _extract_alias_col_names(container: exp.Expression) -> list[str]:
    alias_node = container.args.get("alias")
    if isinstance(alias_node, exp.TableAlias):
        return [col.name.lower() for col in (alias_node.columns or []) if col.name]
    return []


def _collect_tainted_pii_aliases(stmt: exp.Expression, pii_cols: set[str]) -> set[str]:
    """Propagate PII taint through CTE chains, header column aliases, and derived subqueries."""
    tainted = set(pii_cols)
    targets: list[tuple[list[exp.Select], list[str]]] = []

    for cte in stmt.find_all(exp.CTE):
        targets.append((_iter_branch_selects(cte.this), _extract_alias_col_names(cte)))
    for sub in stmt.find_all(exp.Subquery):
        targets.append((_iter_branch_selects(sub.this), _extract_alias_col_names(sub)))

    seen_select_ids = {id(sel) for sels, _cols in targets for sel in sels}
    extra_selects: list[exp.Select] = []
    for node in [*stmt.find_all(exp.CTE), *stmt.find_all(exp.Subquery)]:
        for sel in node.find_all(exp.Select):
            if id(sel) not in seen_select_ids:
                seen_select_ids.add(id(sel))
                extra_selects.append(sel)
    if extra_selects:
        targets.append((extra_selects, []))

    changed = True
    while changed:
        changed = False
        for selects, col_aliases in targets:
            for sel in selects:
                for idx, proj in enumerate(sel.expressions):
                    if col_aliases and (
                        isinstance(proj, exp.Star)
                        or (isinstance(proj, exp.Column) and isinstance(proj.this, exp.Star))
                    ):
                        for alias_name in col_aliases:
                            if alias_name and alias_name not in tainted:
                                tainted.add(alias_name)
                                changed = True
                    referenced = {
                        _col_signature(col) for col in proj.find_all(exp.Column) if col.name
                    }
                    if referenced & tainted:
                        candidates: list[str] = []
                        if proj.alias:
                            candidates.append(proj.alias.lower())
                        elif isinstance(proj, exp.Column):
                            candidates.append(_col_signature(proj))
                        if idx < len(col_aliases):
                            candidates.append(col_aliases[idx])
                        for out_name in candidates:
                            if out_name and out_name not in tainted:
                                tainted.add(out_name)
                                changed = True
    return tainted


class PolicyRbacHook(PreToolUseHook):
    """Principal-role RBAC enforcement across patches, Spark event logs, and SQL scopes."""

    def __init__(
        self,
        policies: PoliciesConfig | None = None,
        workspace_dir: Path | None = None,
        *,
        dialect: str | None = None,
    ) -> None:
        self.policies = policies or load_policies()
        self.workspace_dir = workspace_dir.resolve() if workspace_dir is not None else None
        self.dialect = normalize_sql_dialect(dialect or self.policies.sql_guard.sql_dialect)

    def _resolve_relative_path(self, raw_path: str, *, allow_dot: bool = False) -> str:
        cleaned = raw_path.strip()
        if not cleaned:
            raise PermissionError("Empty path is not permitted.")

        slash_normalized = cleaned.replace("\\", "/")
        candidate = Path(cleaned)
        if candidate.is_absolute():
            if self.workspace_dir is None:
                raise PermissionError(f"Absolute path outside workspace is not allowed: {raw_path!r}")
            resolved = candidate.resolve()
            if not resolved.is_relative_to(self.workspace_dir):
                raise PermissionError(f"Path escapes workspace/: {raw_path!r}")
            rel = resolved.relative_to(self.workspace_dir).as_posix()
            return "." if rel == "." else rel

        norm = posixpath.normpath(slash_normalized)
        if norm == ".." or norm.startswith("../"):
            raise PermissionError(f"Path traversal outside workspace/ is forbidden: {raw_path!r}")
        if norm == ".":
            if allow_dot:
                return "."
            raise PermissionError("Target path must reference a concrete file inside workspace/.")
        return _strip_dot_slash_prefix(norm)

    @staticmethod
    def _targets_spark_event_log(raw_path: str, rel_path: str | None) -> bool:
        candidates = [raw_path.replace("\\", "/")]
        if rel_path is not None:
            candidates.append(rel_path)

        for cand in candidates:
            parts = [p.lower() for p in cand.split("/") if p and p != "."]
            if any(part in _SPARK_LOG_SEGMENTS for part in parts):
                return True
            if "logs" in parts:
                idx = parts.index("logs")
                trailing = parts[idx + 1 :]
                if any("spark" in seg or "event" in seg for seg in trailing):
                    return True
                if not trailing:
                    return True
            if any(_SPARK_LOG_FILENAME_RE.search(part) for part in parts):
                return True
        return False

    @staticmethod
    def _targets_raw_sample_manifest(raw_path: str, rel_path: str | None) -> bool:
        candidates = [raw_path.replace("\\", "/")]
        if rel_path is not None:
            candidates.append(rel_path)
        for cand in candidates:
            parts = [p.strip().lower() for p in cand.split("/") if p and p != "."]
            if "raw_sample_manifest.json" in parts:
                return True
        return False

    @staticmethod
    def _targets_incidents_dir(raw_path: str, rel_path: str | None) -> bool:
        candidates = [raw_path.replace("\\", "/")]
        if rel_path is not None:
            candidates.append(rel_path)
        for cand in candidates:
            parts = [p.strip().lower() for p in cand.split("/") if p and p != "."]
            if "incidents" in parts:
                return True
        return False

    def _check_read_or_grep(
        self,
        role: str,
        role_policy: RolePolicy,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> PreToolDecision:
        raw_path = str(arguments.get("path") or ("." if tool_name == "grep_search" else ""))
        allow_dot = tool_name == "grep_search"

        # Read-only skills/*.md playbooks are readable by all roles via `read_file`.
        slash_rel = _strip_dot_slash_prefix(raw_path.strip().replace("\\", "/"))
        if tool_name == "read_file" and (
            slash_rel == "skills" or slash_rel.startswith("skills/")
        ):
            norm_skill = posixpath.normpath(slash_rel)
            if norm_skill != "skills" and not norm_skill.startswith("skills/"):
                return PreToolDecision(
                    action="block", reason=f"Invalid skills path traversal: {raw_path!r}"
                )
            if self.workspace_dir is not None:
                ws_resolved = self.workspace_dir.resolve()
                resolved_skill = (ws_resolved / norm_skill).resolve()
                if not resolved_skill.is_relative_to(ws_resolved):
                    return PreToolDecision(
                        action="block",
                        reason=f"Invalid skills symlink escape: {raw_path!r}",
                    )
                skill_rel = (
                    "."
                    if resolved_skill == ws_resolved
                    else resolved_skill.relative_to(ws_resolved).as_posix()
                )
                if role_policy.sql_scope != "all_layers" and self._targets_raw_sample_manifest(
                    raw_path, skill_rel
                ):
                    return PreToolDecision(
                        action="block",
                        reason=(
                            f"Role {role!r} with sql_scope={role_policy.sql_scope!r} is not "
                            f"allowed to read raw sample manifest ({raw_path!r})."
                        ),
                    )
                if role_policy.sql_scope != "all_layers" and targets_raw_lakehouse_path(
                    raw_path, skill_rel
                ):
                    return PreToolDecision(
                        action="block",
                        reason=(
                            f"Role {role!r} with sql_scope={role_policy.sql_scope!r} is not "
                            f"allowed to access raw lakehouse paths ({raw_path!r})."
                        ),
                    )
                if not role_policy.allow_read_spark_event_logs and self._targets_spark_event_log(
                    skill_rel, None
                ):
                    return PreToolDecision(
                        action="block",
                        reason=f"Role {role!r} is not allowed to read Spark event logs ({raw_path!r}).",
                    )
            return PreToolDecision(action="allow")

        if role_policy.allow_read_spark_event_logs and role_policy.sql_scope == "all_layers":
            if self.workspace_dir is not None:
                try:
                    rel_allowed = self._resolve_relative_path(raw_path, allow_dot=allow_dot)
                except PermissionError:
                    rel_allowed = None
                if rel_allowed is not None:
                    ws_resolved = self.workspace_dir.resolve()
                    cand_allowed = (
                        ws_resolved if rel_allowed == "." else (ws_resolved / rel_allowed)
                    ).resolve()
                    if not cand_allowed.is_relative_to(ws_resolved):
                        return PreToolDecision(
                            action="block",
                            reason=f"Path escapes workspace via symlink: {raw_path!r}",
                        )
            return PreToolDecision(action="allow")

        rel_path: str | None = None
        if not Path(raw_path.strip()).is_absolute():
            try:
                rel_path = self._resolve_relative_path(raw_path, allow_dot=allow_dot)
            except PermissionError as exc:
                return PreToolDecision(action="block", reason=str(exc))
        elif self.workspace_dir is not None:
            try:
                rel_path = self._resolve_relative_path(raw_path, allow_dot=allow_dot)
            except PermissionError as exc:
                if role_policy.sql_scope != "all_layers" and (
                    self._targets_raw_sample_manifest(raw_path, None)
                    or (tool_name == "grep_search" and self._targets_incidents_dir(raw_path, None))
                ):
                    return PreToolDecision(
                        action="block",
                        reason=(
                            f"Role {role!r} with sql_scope={role_policy.sql_scope!r} is not "
                            f"allowed to read raw sample manifest ({raw_path!r})."
                        ),
                    )
                # Even an external path like /tmp/spark-events/... is reported clearly.
                if not role_policy.allow_read_spark_event_logs and self._targets_spark_event_log(
                    raw_path, None
                ):
                    return PreToolDecision(
                        action="block",
                        reason=f"Role {role!r} is not allowed to read Spark event logs ({raw_path!r}).",
                    )
                return PreToolDecision(action="block", reason=str(exc))

        resolved_rel: str | None = None
        if self.workspace_dir is not None and rel_path is not None:
            ws_resolved = self.workspace_dir.resolve()
            candidate = (ws_resolved if rel_path == "." else (ws_resolved / rel_path)).resolve()
            if not candidate.is_relative_to(ws_resolved):
                if not role_policy.allow_read_spark_event_logs and self._targets_spark_event_log(
                    candidate.as_posix(), None
                ):
                    return PreToolDecision(
                        action="block",
                        reason=f"Role {role!r} is not allowed to read Spark event logs ({raw_path!r}).",
                    )
                return PreToolDecision(
                    action="block",
                    reason=f"Path escapes workspace via symlink: {raw_path!r}",
                )
            resolved_rel = (
                "."
                if candidate == ws_resolved
                else candidate.relative_to(ws_resolved).as_posix()
            )

        raw_check = (
            rel_path
            if Path(raw_path.strip()).is_absolute() and rel_path is not None
            else raw_path
        )
        if role_policy.sql_scope != "all_layers" and (
            self._targets_raw_sample_manifest(raw_check, rel_path)
            or (resolved_rel is not None and self._targets_raw_sample_manifest(resolved_rel, None))
            or (
                tool_name == "grep_search"
                and (
                    self._targets_incidents_dir(raw_check, rel_path)
                    or (
                        resolved_rel is not None
                        and self._targets_incidents_dir(resolved_rel, None)
                    )
                )
            )
        ):
            return PreToolDecision(
                action="block",
                reason=(
                    f"Role {role!r} with sql_scope={role_policy.sql_scope!r} is not "
                    f"allowed to read raw sample manifest ({raw_path!r})."
                ),
            )
        if role_policy.sql_scope != "all_layers" and (
            targets_raw_lakehouse_path(raw_check, rel_path)
            or (resolved_rel is not None and targets_raw_lakehouse_path(resolved_rel, None))
        ):
            return PreToolDecision(
                action="block",
                reason=(
                    f"Role {role!r} with sql_scope={role_policy.sql_scope!r} is not "
                    f"allowed to access raw lakehouse paths ({raw_path!r})."
                ),
            )
        if not role_policy.allow_read_spark_event_logs and (
            self._targets_spark_event_log(raw_check, rel_path)
            or (resolved_rel is not None and self._targets_spark_event_log(resolved_rel, None))
        ):
            return PreToolDecision(
                action="block",
                reason=f"Role {role!r} is not allowed to read Spark event logs ({raw_path!r}).",
            )
        return PreToolDecision(action="allow")

    def _extract_patch_targets(self, patch_text: str) -> list[str]:
        raw_paths = extract_raw_patch_paths(patch_text)
        targets: list[str] = []
        for raw_target in raw_paths:
            rel = self._resolve_relative_path(raw_target, allow_dot=False)
            if self.workspace_dir is not None:
                ws_resolved = self.workspace_dir.resolve()
                resolved_target = (ws_resolved / rel).resolve()
                if not resolved_target.is_relative_to(ws_resolved):
                    raise PermissionError(
                        f"Patch target escapes workspace via symlink: {raw_target!r}"
                    )
            if rel == ".git" or rel.startswith(".git/"):
                raise PermissionError(f"Patching .git/ is forbidden: {raw_target!r}")
            if rel not in targets:
                targets.append(rel)
        return targets

    @staticmethod
    def _targets_manifest_or_incidents_git_arg(arg: str) -> bool:
        stripped_magic = re.sub(r"^:\([^)]*\)", "", arg.strip())
        for candidate in (arg, stripped_magic):
            parts = [
                part.strip().lower()
                for part in re.split(r"[/\\:=]", candidate)
                if part.strip() and part.strip() != "."
            ]
            if "raw_sample_manifest.json" in parts or "incidents" in parts:
                return True
        return False

    @staticmethod
    def _targets_raw_lakehouse_git_arg(arg: str) -> bool:
        if targets_raw_lakehouse_path(arg):
            return True
        if ":" not in arg:
            return False
        return any(
            targets_raw_lakehouse_path(arg.split(":", idx)[idx])
            for idx in (1, 2)
            if arg.count(":") >= idx
        )

    def _check_git_inspect(
        self, role: str, role_policy: RolePolicy, arguments: dict[str, Any]
    ) -> PreToolDecision:
        extra_args = [str(a) for a in (arguments.get("args") or [])]
        for arg in extra_args:
            lowered = arg.lower()
            if (
                arg in {"-c", "-C", "-o", "--no-index"}
                or lowered.startswith(("-o", "--output", "--no-index", "--git-dir", "--work-tree"))
            ):
                return PreToolDecision(
                    action="block", reason=f"Disallowed git_inspect flag: {arg!r}"
                )
            if arg.startswith(("/", "~")) or arg == ".." or "../" in arg or "/.." in arg or "..\\" in arg:
                return PreToolDecision(
                    action="block",
                    reason=f"git_inspect path outside workspace is forbidden: {arg!r}",
                )
            if role_policy.sql_scope != "all_layers" and self._targets_manifest_or_incidents_git_arg(
                arg
            ):
                return PreToolDecision(
                    action="block",
                    reason=(
                        f"Role {role!r} with sql_scope={role_policy.sql_scope!r} cannot "
                        f"inspect raw sample manifest or incidents via git ({arg!r})."
                    ),
                )
            if role_policy.sql_scope != "all_layers" and self._targets_raw_lakehouse_git_arg(arg):
                return PreToolDecision(
                    action="block",
                    reason=(
                        f"Role {role!r} with sql_scope={role_policy.sql_scope!r} cannot "
                        f"inspect raw lakehouse paths via git ({arg!r})."
                    ),
                )
            if not role_policy.allow_read_spark_event_logs and self._targets_spark_event_log(
                arg, None
            ):
                return PreToolDecision(
                    action="block",
                    reason=f"Role {role!r} cannot inspect Spark event logs via git ({arg!r}).",
                )
        return PreToolDecision(action="allow")

    def _check_apply_patch(
        self,
        state: RunState,
        role: str,
        role_policy: RolePolicy,
        arguments: dict[str, Any],
    ) -> PreToolDecision:
        effective_mode = state.user_context.resolution_mode or role_policy.resolution_mode
        if role_policy.resolution_mode == "diagnosis_only" or effective_mode == "diagnosis_only":
            return PreToolDecision(
                action="block",
                reason=(
                    f"Role {role!r} runs in 'diagnosis_only' mode and cannot invoke apply_patch."
                ),
            )
        if not role_policy.allow_patch_paths:
            return PreToolDecision(
                action="block",
                reason=f"Role {role!r} has no writable patch paths configured.",
            )

        patch_text = str(arguments.get("patch") or "")
        if not patch_text.strip():
            return PreToolDecision(action="block", reason="Patch text must not be empty.")

        try:
            targets = self._extract_patch_targets(patch_text)
        except PermissionError as exc:
            return PreToolDecision(action="block", reason=str(exc))
        except ValueError as exc:
            return PreToolDecision(action="block", reason=format_patch_error(patch_text, exc))

        for rel in targets:
            if not _patch_target_allowed(rel, role_policy.allow_patch_paths):
                return PreToolDecision(
                    action="block",
                    reason=(
                        f"Role {role!r} may only patch {role_policy.allow_patch_paths}, "
                        f"cannot patch {rel!r}."
                    ),
                )
        return PreToolDecision(action="allow")

    def _check_pii_column_usage(
        self,
        role: str,
        stmt: exp.Expression,
        pii_cols: set[str],
        *,
        allow_bare_pii: bool,
        dialect: str = "duckdb",
    ) -> str | None:
        if not pii_cols or isinstance(stmt, exp.Describe):
            return None
        if is_explain_statement(stmt):
            if not is_explain_analyze(stmt):
                return None
            try:
                inner = unwrap_explain(stmt, dialect=dialect)
            except ValueError as exc:
                return str(exc)
            return self._check_pii_column_usage(
                role, inner, pii_cols, allow_bare_pii=allow_bare_pii, dialect=dialect
            )

        if any(True for _ in stmt.find_all(exp.Columns)):
            return (
                f"Role {role!r} cannot use dynamic COLUMNS(...) selector when PII "
                "policies are active."
            )

        tainted_cols = _collect_tainted_pii_aliases(stmt, pii_cols)

        for join in stmt.find_all(exp.Join):
            for ident in join.args.get("using") or []:
                col_name = ident.name.lower() if ident.name else ""
                if col_name in tainted_cols:
                    return (
                        f"Role {role!r} cannot join on PII column {col_name!r} via USING."
                    )

        for container in [*stmt.find_all(exp.CTE), *stmt.find_all(exp.Subquery)]:
            col_aliases = _extract_alias_col_names(container)
            if not col_aliases:
                continue
            for sel in _iter_branch_selects(container.this):
                for idx, proj in enumerate(sel.expressions):
                    if isinstance(proj, exp.Star) or (
                        isinstance(proj, exp.Column) and isinstance(proj.this, exp.Star)
                    ):
                        return (
                            f"Role {role!r} cannot rename SELECT * columns via table "
                            "column aliases when PII policies are active."
                        )
                    if (
                        idx < len(col_aliases)
                        and col_aliases[idx] not in pii_cols
                        and _is_tainted_raw_expr(proj, tainted_cols)
                    ):
                        return (
                            f"Role {role!r} cannot alias PII column to non-PII name "
                            f"{col_aliases[idx]!r}; preserve the PII column name so "
                            "output redaction applies."
                        )

        if reason := _check_whole_row_refs(role, stmt):
            return reason

        for set_op in stmt.find_all(exp.SetOperation):
            for sel in _iter_branch_selects(set_op):
                for proj in sel.expressions:
                    if _is_tainted_raw_expr(proj, tainted_cols):
                        return (
                            f"Role {role!r} cannot project PII columns inside "
                            "UNION/INTERSECT/EXCEPT."
                        )

        for sel in stmt.find_all(exp.Select):
            order_node = sel.args.get("order")
            if order_node is None:
                continue
            for ordered_item in order_node.expressions:
                if isinstance(ordered_item.this, exp.Literal) and not ordered_item.this.is_string:
                    try:
                        pos = int(ordered_item.this.this) - 1
                    except ValueError:
                        continue
                    if 0 <= pos < len(sel.expressions) and _is_tainted_raw_expr(
                        sel.expressions[pos], tainted_cols
                    ):
                        return (
                            f"Role {role!r} cannot ORDER BY PII column position {pos + 1}."
                        )

        for col in stmt.find_all(exp.Column):
            sig = _col_signature(col)
            if sig not in tainted_cols:
                continue
            if _is_count_arg(col) or _is_null_check(col):
                continue
            parent = col.parent
            if allow_bare_pii:
                if isinstance(parent, exp.Select) and col.arg_key == "expressions":
                    continue
                if (
                    isinstance(parent, exp.Alias)
                    and col.arg_key == "this"
                    and isinstance(parent.parent, exp.Select)
                    and parent.arg_key == "expressions"
                ):
                    if parent.alias.lower() in pii_cols:
                        continue
                    return (
                        f"Role {role!r} cannot alias PII column {sig!r} to non-PII name "
                        f"{parent.alias!r}; preserve the PII column name so output "
                        "redaction applies."
                    )
                if isinstance(parent, exp.Group) and col.arg_key == "expressions":
                    continue
            return (
                f"Role {role!r} cannot transform, compare, filter, or order by PII column "
                f"{sig!r} via {parent.__class__.__name__}; only direct PII projections "
                "(when allowed), COUNT(col), COUNT(DISTINCT col), and IS [NOT] NULL are permitted."
            )

        return None

    def _check_aggregate_only_stmt(
        self, role: str, stmt: exp.Expression, pii_cols: set[str], *, dialect: str = "duckdb"
    ) -> str | None:
        if isinstance(stmt, exp.Describe):
            return None
        if is_explain_statement(stmt):
            try:
                inner = unwrap_explain(stmt, dialect=dialect)
            except ValueError as exc:
                return str(exc)
            if is_explain_analyze(stmt):
                return self._check_aggregate_only_stmt(role, inner, pii_cols, dialect=dialect)
            if not isinstance(inner, (exp.Select, exp.SetOperation, exp.Describe)):
                return f"Role {role!r} cannot EXPLAIN non-query statement."
            return None

        tainted_cols = _collect_tainted_pii_aliases(stmt, pii_cols)

        if isinstance(stmt, exp.SetOperation):
            if reason := self._check_aggregate_only_stmt(
                role, stmt.this, tainted_cols, dialect=dialect
            ):
                return reason
            return self._check_aggregate_only_stmt(
                role, stmt.expression, tainted_cols, dialect=dialect
            )

        if not isinstance(stmt, exp.Select):
            return (
                f"Role {role!r} is restricted to aggregate or metadata-only SQL "
                f"(disallowed: {type(stmt).__name__.upper()})."
            )

        order_node = stmt.args.get("order")

        # Validate scalar/comparison subqueries in projections, HAVING, or ORDER BY.
        for container in [*stmt.expressions, stmt.args.get("having"), order_node]:
            if container is None:
                continue
            for sub in container.find_all(exp.Subquery):
                inner_q = sub.this
                if (
                    isinstance(inner_q, (exp.Select, exp.SetOperation))
                    and (
                        reason := self._check_aggregate_only_stmt(
                            role, inner_q, tainted_cols, dialect=dialect
                        )
                    )
                ):
                    return reason

        # Reject row/value-returning aggregates and PII inside non-COUNT aggregates anywhere,
        # including FROM/JOIN subqueries and CTE bodies.
        for fn_node in stmt.find_all(exp.Func):
            fn = func_name(fn_node)
            if fn.replace("_", "") in _NORMALIZED_DISALLOWED_AGG_MODE_FUNCS:
                return (
                    f"Role {role!r} cannot use row/value-extracting function {fn!r} "
                    "in aggregate_or_metadata_only mode."
                )
            if isinstance(fn_node, exp.AggFunc) and not isinstance(fn_node, exp.Count):
                for col in fn_node.find_all(exp.Column):
                    sig = _col_signature(col)
                    if sig in tainted_cols:
                        return (
                            f"Role {role!r} cannot extract PII column {sig!r} via "
                            f"{fn.upper()} in aggregate_or_metadata_only mode."
                        )

        if order_node is not None:
            for ordered_item in order_node.expressions:
                inner_order = ordered_item.this
                for col in inner_order.find_all(exp.Column):
                    col_name = _col_signature(col)
                    if col_name in tainted_cols:
                        return (
                            f"Role {role!r} cannot ORDER BY PII column {col_name!r} "
                            "in aggregate_or_metadata_only mode."
                        )

        group_node = stmt.args.get("group")
        group_cols: set[str] = set()
        if group_node is not None:
            for g_expr in group_node.expressions:
                if isinstance(g_expr, exp.Literal) and not g_expr.is_string:
                    try:
                        pos = int(g_expr.this) - 1
                    except ValueError:
                        pos = -1
                    if 0 <= pos < len(stmt.expressions):
                        target_proj = stmt.expressions[pos]
                        for col in target_proj.find_all(exp.Column):
                            c_name = _col_signature(col)
                            if c_name in tainted_cols:
                                return (
                                    f"Role {role!r} cannot GROUP BY PII column "
                                    f"{c_name!r} in aggregate_or_metadata_only mode."
                                )
                            if c_name:
                                group_cols.add(c_name)
                        if target_proj.alias:
                            group_cols.add(target_proj.alias.lower())
                for col in g_expr.find_all(exp.Column):
                    col_name = _col_signature(col)
                    if col_name in tainted_cols:
                        return (
                            f"Role {role!r} cannot GROUP BY PII column {col_name!r} "
                            "in aggregate_or_metadata_only mode."
                        )
                    if col_name:
                        group_cols.add(col_name)

        if not stmt.args.get("from_") and not stmt.args.get("joins"):
            return None

        has_direct_agg = False
        for expr in stmt.expressions:
            for node in expr.walk():
                if isinstance(node, exp.Star) and _is_direct_star(node, stmt):
                    return (
                        f"Role {role!r} cannot select raw rows (`*`) in "
                        "aggregate_or_metadata_only mode."
                    )
                if isinstance(node, exp.AggFunc) and _is_direct_agg(node, stmt):
                    has_direct_agg = True
                if (
                    isinstance(node, exp.Column)
                    and not _is_inside_direct_agg_or_subquery(node, stmt)
                ):
                    col_name = _col_signature(node)
                    if col_name in tainted_cols:
                        return (
                            f"Role {role!r} cannot project PII column {col_name!r} "
                            "in aggregate_or_metadata_only mode."
                        )
                    if col_name not in group_cols:
                        return (
                            f"Role {role!r} cannot select unaggregated column {col_name!r} "
                            "in aggregate_or_metadata_only mode."
                        )

        if not has_direct_agg:
            return (
                f"Role {role!r} requires an aggregate function (COUNT/SUM/AVG/MIN/MAX) "
                "or EXPLAIN/DESCRIBE in aggregate_or_metadata_only mode."
            )
        return None

    def _check_sql(
        self, role: str, role_policy: RolePolicy, arguments: dict[str, Any]
    ) -> PreToolDecision:
        sql = str(arguments.get("sql") or "")
        engine_arg = str(arguments.get("engine") or "").strip().lower()
        effective_dialect = "spark" if engine_arg == "spark" else self.dialect
        try:
            stmt = parse_single_statement(sql, dialect=effective_dialect)
        except ValueError as exc:
            return PreToolDecision(action="block", reason=str(exc))

        if role_policy.sql_scope == "mart_only":
            # Prevent file-scan functions or direct path reads bypassing allowed Mart table scope.
            try:
                inspect_stmt = (
                    unwrap_explain(stmt, dialect=effective_dialect)
                    if is_explain_statement(stmt)
                    else stmt
                )
            except ValueError as exc:
                return PreToolDecision(action="block", reason=str(exc))

            for node in inspect_stmt.walk():
                if isinstance(node, exp.Table) and isinstance(node.this, exp.Literal):
                    return PreToolDecision(
                        action="block",
                        reason=f"Role {role!r} with sql_scope='mart_only' cannot scan raw files.",
                    )
                if isinstance(node, exp.Func):
                    fn = func_name(node)
                    if (
                        fn.startswith(("read_", "parquet_"))
                        or fn.endswith("_scan")
                        or is_blocked_escape_func(fn)
                    ):
                        return PreToolDecision(
                            action="block",
                            reason=(
                                f"Role {role!r} with sql_scope='mart_only' cannot call "
                                f"restricted function {fn!r}."
                            ),
                        )

            allowed_tables = {t.lower() for t in role_policy.allowed_tables}
            tables = extract_referenced_tables(stmt, dialect=effective_dialect)
            disallowed = [
                ".".join(part for part in (cat, db, tbl) if part)
                for cat, db, tbl in tables
                if tbl not in allowed_tables
                and ".".join(part for part in (db, tbl) if part) not in allowed_tables
                and ".".join(part for part in (cat, db, tbl) if part) not in allowed_tables
            ]
            if disallowed:
                return PreToolDecision(
                    action="block",
                    reason=(
                        f"Role {role!r} with sql_scope='mart_only' may only query "
                        f"{sorted(allowed_tables)}; blocked: {disallowed}."
                    ),
                )

        pii_cols = {c.lower() for c in self.policies.pii_columns}
        if reason := self._check_pii_column_usage(
            role,
            stmt,
            pii_cols,
            allow_bare_pii=role_policy.sql_mode != "aggregate_or_metadata_only",
            dialect=effective_dialect,
        ):
            return PreToolDecision(action="block", reason=reason)

        if (
            role_policy.sql_mode == "aggregate_or_metadata_only"
            and (
                reason := self._check_aggregate_only_stmt(
                    role, stmt, pii_cols, dialect=effective_dialect
                )
            )
        ):
            return PreToolDecision(action="block", reason=reason)

        return PreToolDecision(action="allow")

    def on_pre_tool_use(self, state: RunState, tool_call: ToolCall) -> PreToolDecision:
        """Enforce principal-role RBAC rules before executing a tool."""
        role = state.user_context.role
        role_policy = self.policies.roles.get(role)
        if role_policy is None:
            return PreToolDecision(
                action="block", reason=f"Unknown principal role: {role!r}"
            )

        if tool_call.name in {"read_file", "grep_search"}:
            return self._check_read_or_grep(
                role, role_policy, tool_call.name, tool_call.arguments
            )
        if tool_call.name == "apply_patch":
            return self._check_apply_patch(state, role, role_policy, tool_call.arguments)
        if tool_call.name == "git_inspect":
            return self._check_git_inspect(role, role_policy, tool_call.arguments)
        if tool_call.name == "run_sql_readonly":
            return self._check_sql(role, role_policy, tool_call.arguments)
        return PreToolDecision(action="allow")
