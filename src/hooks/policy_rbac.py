from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass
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


@dataclass(frozen=True)
class _RelationSchema:
    known: bool
    cols: tuple[tuple[str, bool], ...]
    pii_names: frozenset[str]

    @property
    def has_pii_or_unknown(self) -> bool:
        return not self.known or bool(self.pii_names)

    def has_known_non_pii_col(self, name: str) -> bool:
        return self.known and any(col_name == name and not is_pii for col_name, is_pii in self.cols)

    def is_pii_col(self, name: str) -> bool:
        if self.known:
            return any(col_name == name and is_pii for col_name, is_pii in self.cols)
        return name in self.pii_names


def _unknown_schema(pii_cols: frozenset[str]) -> _RelationSchema:
    return _RelationSchema(known=False, cols=(), pii_names=pii_cols)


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


class _PiiScope:
    def __init__(
        self,
        ctes: dict[str, _RelationSchema] | None = None,
        sources: dict[str, _RelationSchema] | None = None,
        source_schemas: list[_RelationSchema] | None = None,
        outer_sources: tuple[dict[str, _RelationSchema], ...] = (),
        outer_source_schemas: tuple[tuple[_RelationSchema, ...], ...] = (),
        row_refs: dict[str, _RelationSchema] | None = None,
        qualified_row_refs: dict[tuple[str, str], _RelationSchema] | None = None,
    ) -> None:
        self.ctes = dict(ctes or {})
        self.sources = dict(sources or {})
        self.source_schemas = list(source_schemas or [])
        self.outer_sources = outer_sources
        self.outer_source_schemas = outer_source_schemas
        self.row_refs = dict(row_refs or {})
        self.qualified_row_refs = dict(qualified_row_refs or {})

    def child_for_subquery(self) -> _PiiScope:
        return _PiiScope(
            ctes=self.ctes,
            sources={},
            source_schemas=[],
            outer_sources=(self.sources, *self.outer_sources),
            outer_source_schemas=(tuple(self.source_schemas), *self.outer_source_schemas),
            row_refs=self.row_refs,
            qualified_row_refs=self.qualified_row_refs,
        )

    def copy(self) -> _PiiScope:
        return _PiiScope(
            ctes=self.ctes,
            sources=self.sources,
            source_schemas=self.source_schemas,
            outer_sources=self.outer_sources,
            outer_source_schemas=self.outer_source_schemas,
            row_refs=self.row_refs,
            qualified_row_refs=self.qualified_row_refs,
        )

    def has_source(self, name: str) -> bool:
        if name in self.sources:
            return True
        return any(name in outer for outer in self.outer_sources)

    def lookup_source(self, name: str) -> _RelationSchema | None:
        if name in self.sources:
            return self.sources[name]
        for outer in self.outer_sources:
            if name in outer:
                return outer[name]
        return None

    def register_source(
        self, name: str, schema: _RelationSchema, *, db: str = "", table_name: str = ""
    ) -> None:
        self.source_schemas.append(schema)
        if name:
            self.sources[name] = schema
            self.row_refs[name] = schema
        if db and table_name:
            self.qualified_row_refs[(db, table_name)] = schema
        if table_name:
            self.row_refs.setdefault(table_name, schema)

    def is_pii_column(self, col: exp.Column, pii_cols: frozenset[str]) -> bool:
        col_name = _col_signature(col)
        if not col_name:
            return False
        if col.table:
            src = self.lookup_source(col.table.lower())
            if src is None:
                return col_name in pii_cols
            return src.is_pii_col(col_name)
        for src_list in (self.source_schemas, *self.outer_source_schemas):
            if any(src.is_pii_col(col_name) for src in src_list):
                return True
            if (
                src_list
                and all(src.known for src in src_list)
                and any(n == col_name for src in src_list for n, _ in src.cols)
            ):
                return False
        return col_name in pii_cols

    def is_unsafe_whole_row_ref(self, col: exp.Column) -> bool:
        col_name = col.name.lower() if col.name else ""
        if not col_name:
            return False
        if col.table:
            tbl = col.table.lower()
            if (tbl, col_name) in self.qualified_row_refs:
                return self.qualified_row_refs[(tbl, col_name)].has_pii_or_unknown
            if not self.has_source(tbl) and col_name in self.row_refs:
                return self.row_refs[col_name].has_pii_or_unknown
            return False
        if col_name not in self.row_refs:
            return False
        if any(src.has_known_non_pii_col(col_name) for src in self.source_schemas) and not any(
            src.is_pii_col(col_name) for src in self.source_schemas
        ):
            return False
        return self.row_refs[col_name].has_pii_or_unknown


class _PiiScopeChecker:
    def __init__(
        self, role: str, pii_cols: frozenset[str], *, allow_bare_pii: bool, dialect: str
    ) -> None:
        self.role = role
        self.pii_cols = pii_cols
        self.allow_bare_pii = allow_bare_pii
        self.dialect = dialect

    def check(self, stmt: exp.Expression) -> str | None:
        if not self.pii_cols or isinstance(stmt, exp.Describe):
            return None
        if is_explain_statement(stmt):
            try:
                inner = unwrap_explain(stmt, dialect=self.dialect)
            except ValueError as exc:
                return str(exc)
            return self.check(inner)
        if any(True for _ in stmt.find_all(exp.Columns)):
            return (
                f"Role {self.role!r} cannot use dynamic COLUMNS(...) selector when PII "
                "policies are active."
            )
        if any(True for _ in stmt.find_all(exp.Pivot)):
            return (
                f"Role {self.role!r} cannot use PIVOT or UNPIVOT when PII "
                "policies are active."
            )
        if any(True for _ in stmt.find_all(exp.PositionalColumn)):
            return (
                f"Role {self.role!r} cannot use positional column references (#N) when PII "
                "policies are active."
            )
        _schema, reason = self._check_query(
            stmt, _PiiScope(), allow_bare=self.allow_bare_pii, allow_star_pii=True
        )
        return reason

    def _apply_col_aliases(
        self, schema: _RelationSchema, col_aliases: list[str]
    ) -> tuple[_RelationSchema, str | None]:
        if not col_aliases:
            return schema, None
        if not schema.known:
            return _unknown_schema(self.pii_cols), (
                f"Role {self.role!r} cannot rename columns via table column aliases on a "
                "relation with unknown or PII schema."
            )
        renamed: list[tuple[str, bool]] = []
        for idx, (orig_name, is_pii) in enumerate(schema.cols):
            out_name = col_aliases[idx] if idx < len(col_aliases) else orig_name
            if is_pii and out_name not in self.pii_cols:
                return _unknown_schema(self.pii_cols), (
                    f"Role {self.role!r} cannot alias PII column to non-PII name "
                    f"{out_name!r}; preserve the PII column name so output redaction applies."
                )
            renamed.append((out_name, is_pii or out_name in self.pii_cols))
        for extra in col_aliases[len(schema.cols):]:
            renamed.append((extra, extra in self.pii_cols))
        pii_names = frozenset(n for n, is_pii in renamed if is_pii)
        return _RelationSchema(known=True, cols=tuple(renamed), pii_names=pii_names), None

    def _check_query(
        self,
        node: exp.Expression,
        outer_scope: _PiiScope,
        *,
        allow_bare: bool,
        allow_star_pii: bool = True,
    ) -> tuple[_RelationSchema, str | None]:
        if isinstance(node, exp.Subquery):
            scope = outer_scope.copy()
            if (with_node := node.args.get("with_")) and (
                reason := self._register_ctes(
                    with_node, scope, allow_bare=allow_bare, allow_star_pii=allow_star_pii
                )
            ):
                return _unknown_schema(self.pii_cols), reason
            schema, reason = self._check_query(
                node.this, scope, allow_bare=allow_bare, allow_star_pii=allow_star_pii
            )
            if reason:
                return schema, reason
            if node.args.get("joins"):
                return _unknown_schema(self.pii_cols), (
                    f"Role {self.role!r} cannot use parenthesized joins when PII "
                    "policies are active."
                )
            for key, clause in node.args.items():
                if key in {"this", "with_", "alias", "joins"} or clause is None:
                    continue
                if key == "order" and isinstance(clause, exp.Order) and (
                    reason := self._check_positional_refs(
                        [item.this for item in clause.expressions],
                        schema,
                        clause_name="ORDER BY",
                    )
                ):
                    return _unknown_schema(self.pii_cols), reason
                items = clause if isinstance(clause, list) else [clause]
                for item in items:
                    if isinstance(item, exp.Expression) and (
                        reason := self._walk_expr(item, scope)
                    ):
                        return _unknown_schema(self.pii_cols), reason
            return self._apply_col_aliases(schema, _extract_alias_col_names(node))
        if isinstance(node, exp.Values):
            width = 0
            if node.expressions and isinstance(node.expressions[0], exp.Tuple):
                width = len(node.expressions[0].expressions)
            cols = tuple((f"col{i}", False) for i in range(width))
            for child in node.iter_expressions():
                if reason := self._walk_expr(child, outer_scope):
                    return _unknown_schema(self.pii_cols), reason
            return _RelationSchema(known=True, cols=cols, pii_names=frozenset()), None
        if isinstance(node, exp.SetOperation):
            return self._check_set_operation(node, outer_scope, allow_bare=allow_bare, allow_star_pii=allow_star_pii)
        if isinstance(node, exp.Select):
            return self._check_select(node, outer_scope, allow_bare=allow_bare, allow_star_pii=allow_star_pii)
        if reason := self._walk_expr(node, outer_scope):
            return _unknown_schema(self.pii_cols), reason
        return _unknown_schema(self.pii_cols), None

    def _register_ctes(
        self,
        with_node: exp.With,
        scope: _PiiScope,
        *,
        allow_bare: bool,
        allow_star_pii: bool,
    ) -> str | None:
        is_recursive = bool(with_node.args.get("recursive"))
        for cte in with_node.expressions:
            cte_name = cte.alias.lower() if cte.alias else ""
            col_aliases = _extract_alias_col_names(cte)
            cte_body = cte.this
            if is_recursive and isinstance(cte_body, exp.SetOperation):
                anchor_schema, reason = self._check_query(
                    cte_body.this, scope, allow_bare=allow_bare, allow_star_pii=allow_star_pii
                )
                if reason:
                    return reason
                anchor_schema, reason = self._apply_col_aliases(anchor_schema, col_aliases)
                if reason:
                    return reason
                rec_scope = scope.copy()
                if cte_name:
                    rec_scope.ctes[cte_name] = anchor_schema
                rec_schema, reason = self._check_query(
                    cte_body.expression, rec_scope, allow_bare=allow_bare, allow_star_pii=allow_star_pii
                )
                if reason:
                    return reason
                if anchor_schema.has_pii_or_unknown or rec_schema.has_pii_or_unknown:
                    return (
                        f"Role {self.role!r} cannot combine relations with unknown or PII "
                        "schema in UNION/INTERSECT/EXCEPT."
                    )
                schema = anchor_schema
            else:
                schema, reason = self._check_query(
                    cte_body, scope, allow_bare=allow_bare, allow_star_pii=allow_star_pii
                )
                if reason:
                    return reason
                schema, reason = self._apply_col_aliases(schema, col_aliases)
                if reason:
                    return reason
            if cte_name:
                scope.ctes[cte_name] = schema
        return None

    def _check_table_sample(
        self, sample_node: exp.TableSample, scope: _PiiScope, schema: _RelationSchema | None = None
    ) -> str | None:
        bucket_field = sample_node.args.get("bucket_field")
        if bucket_field is not None:
            b_name = bucket_field.name.lower() if bucket_field.name else ""
            if b_name and (
                b_name in self.pii_cols
                or (schema is not None and schema.is_pii_col(b_name))
                or any(s.is_pii_col(b_name) for s in scope.source_schemas)
            ):
                return f"Role {self.role!r} cannot sample on PII column {b_name!r}."
        for child in sample_node.iter_expressions():
            if reason := self._walk_expr(child, scope):
                return reason
        return None

    def _check_source_extras(
        self, src: exp.Expression, schema: _RelationSchema, prior_scope: _PiiScope
    ) -> str | None:
        child_scope = prior_scope.child_for_subquery()
        if (sample_node := src.args.get("sample")) is not None and (
            isinstance(sample_node, exp.TableSample)
            and (reason := self._check_table_sample(sample_node, child_scope, schema))
        ):
            return reason
        for arg_key, arg_val in src.args.items():
            if arg_key in {"this", "db", "catalog", "alias", "sample", "expressions", "with_"} or arg_val is None:
                continue
            items = arg_val if isinstance(arg_val, list) else [arg_val]
            for item in items:
                if isinstance(item, exp.Expression) and (
                    reason := self._walk_expr(item, child_scope)
                ):
                    return reason
        return None

    def _check_source(
        self,
        src: exp.Expression,
        prior_scope: _PiiScope,
        *,
        allow_bare: bool,
        allow_star_pii: bool,
    ) -> tuple[str, str, str, _RelationSchema, str | None]:
        if isinstance(src, exp.Table):
            tbl_name = src.name.lower() if src.name else ""
            db_name = src.db.lower() if src.db else ""
            alias_node = src.args.get("alias")
            alias_name = (
                alias_node.name.lower()
                if isinstance(alias_node, exp.TableAlias) and alias_node.name
                else tbl_name
            )
            schema = (
                prior_scope.ctes[tbl_name]
                if not db_name and tbl_name in prior_scope.ctes
                else _unknown_schema(self.pii_cols)
            )
            schema, reason = self._apply_col_aliases(schema, _extract_alias_col_names(src))
            if reason:
                return alias_name, db_name, tbl_name, schema, reason
            if reason := self._check_source_extras(src, schema, prior_scope):
                return alias_name, db_name, tbl_name, schema, reason
            return alias_name, db_name, tbl_name, schema, None
        if isinstance(src, (exp.Subquery, exp.Values)):
            schema, reason = self._check_query(
                src,
                prior_scope.child_for_subquery(),
                allow_bare=allow_bare,
                allow_star_pii=allow_star_pii,
            )
            if not reason and isinstance(src, exp.Values):
                schema, reason = self._apply_col_aliases(schema, _extract_alias_col_names(src))
            alias_node = src.args.get("alias")
            alias_name = (
                alias_node.name.lower()
                if isinstance(alias_node, exp.TableAlias) and alias_node.name
                else ""
            )
            if not reason:
                reason = self._check_source_extras(src, schema, prior_scope)
            return alias_name, "", "", schema, reason
        if reason := self._walk_expr(src, prior_scope.child_for_subquery()):
            return "", "", "", _unknown_schema(self.pii_cols), reason
        return "", "", "", _unknown_schema(self.pii_cols), None

    def _check_set_operation(
        self,
        node: exp.SetOperation,
        outer_scope: _PiiScope,
        *,
        allow_bare: bool,
        allow_star_pii: bool,
    ) -> tuple[_RelationSchema, str | None]:
        scope = outer_scope.copy()
        if (with_node := node.args.get("with_")) and (
            reason := self._register_ctes(
                with_node, scope, allow_bare=allow_bare, allow_star_pii=allow_star_pii
            )
        ):
            return _unknown_schema(self.pii_cols), reason
        left_schema, reason = self._check_query(
            node.this, scope, allow_bare=allow_bare, allow_star_pii=allow_star_pii
        )
        if reason:
            return left_schema, reason
        right_schema, reason = self._check_query(
            node.expression, scope, allow_bare=allow_bare, allow_star_pii=allow_star_pii
        )
        if reason:
            return right_schema, reason
        if left_schema.has_pii_or_unknown or right_schema.has_pii_or_unknown:
            return _unknown_schema(self.pii_cols), (
                f"Role {self.role!r} cannot combine relations with unknown or PII schema "
                "in UNION/INTERSECT/EXCEPT."
            )
        if node.args.get("joins"):
            return _unknown_schema(self.pii_cols), (
                f"Role {self.role!r} cannot attach joins directly to a set operation "
                "when PII policies are active."
            )
        for key, clause in node.args.items():
            if (
                key in {"with_", "this", "expression", "distinct", "by_name", "side", "kind", "joins"}
                or clause is None
            ):
                continue
            if key == "order" and isinstance(clause, exp.Order) and (
                reason := self._check_positional_refs(
                    [item.this for item in clause.expressions],
                    left_schema,
                    clause_name="ORDER BY",
                )
            ):
                return _unknown_schema(self.pii_cols), reason
            items = clause if isinstance(clause, list) else [clause]
            for item in items:
                if isinstance(item, exp.Expression) and (
                    reason := self._walk_expr(item, scope)
                ):
                    return _unknown_schema(self.pii_cols), reason
        return left_schema, None

    @staticmethod
    def _proj_non_count_stars(proj: exp.Expression) -> list[exp.Star]:
        return [
            star
            for star in proj.find_all(exp.Star)
            if not isinstance(star.parent, exp.Count)
        ]

    @classmethod
    def _has_wrapped_or_modified_star(cls, proj: exp.Expression) -> bool:
        stars = cls._proj_non_count_stars(proj)
        if not stars:
            return False
        if len(stars) > 1:
            return True
        star = stars[0]
        if any(v for v in star.args.values()):
            return True
        return not (
            proj is star
            or (isinstance(proj, exp.Column) and proj.this is star)
        )

    def _summarize_select_projections(
        self, sel: exp.Select, scope: _PiiScope
    ) -> _RelationSchema:
        has_risky_coalesced_join = any(
            join.args.get("using")
            or str(join.args.get("method") or "").upper() == "NATURAL"
            or str(join.args.get("kind") or "").upper() in {"SEMI", "ANTI"}
            for join in (sel.args.get("joins") or [])
        )
        cols: list[tuple[str, bool]] = []
        known = True
        for proj in sel.expressions:
            if self._has_wrapped_or_modified_star(proj) or (
                has_risky_coalesced_join and self._proj_non_count_stars(proj)
            ):
                known = False
            elif isinstance(proj, exp.Star):
                if not scope.source_schemas or any(not s.known for s in scope.source_schemas):
                    known = False
                else:
                    for src in scope.source_schemas:
                        cols.extend(src.cols)
            elif isinstance(proj, exp.Column) and isinstance(proj.this, exp.Star):
                tbl = proj.table.lower() if proj.table else ""
                src = scope.lookup_source(tbl) if tbl else None
                if src is None or not src.known:
                    known = False
                else:
                    cols.extend(src.cols)
            elif isinstance(proj, exp.Alias):
                out_name = proj.alias.lower() if proj.alias else ""
                is_pii = self._expr_has_raw_pii(proj.this, scope) or out_name in self.pii_cols
                if isinstance(proj.this, exp.Column) and not isinstance(proj.this.this, exp.Star):
                    is_pii = is_pii or scope.is_pii_column(proj.this, self.pii_cols)
                cols.append((out_name, is_pii))
            elif isinstance(proj, exp.Column) and not isinstance(proj.this, exp.Star):
                out_name = proj.name.lower() if proj.name else ""
                is_pii = scope.is_pii_column(proj, self.pii_cols) or out_name in self.pii_cols
                cols.append((out_name, is_pii))
            else:
                cols.append(("", self._expr_has_raw_pii(proj, scope)))
        if not known:
            return _unknown_schema(self.pii_cols)
        pii_names = frozenset(n for n, is_pii in cols if is_pii)
        return _RelationSchema(known=True, cols=tuple(cols), pii_names=pii_names)

    def _expr_has_raw_pii(self, expr: exp.Expression, scope: _PiiScope) -> bool:
        return any(
            not isinstance(col.this, exp.Star)
            and scope.is_pii_column(col, self.pii_cols)
            and not _is_count_arg(col)
            and not _is_null_check(col)
            for col in expr.find_all(exp.Column)
        )

    def _check_positional_refs(
        self,
        targets: list[exp.Expression],
        out_schema: _RelationSchema,
        *,
        clause_name: str,
    ) -> str | None:
        expanded_pii = [is_pii for _, is_pii in out_schema.cols] if out_schema.known else []
        for raw_target in targets:
            target = raw_target
            while isinstance(target, (exp.Paren, exp.Collate)):
                target = target.this
            if isinstance(target, exp.Var) and target.name.upper() == "ALL":
                if not out_schema.has_pii_or_unknown:
                    continue
                return (
                    f"Role {self.role!r} cannot use {clause_name} ALL on a projection "
                    "with unknown or PII schema."
                )
            if isinstance(target, exp.Literal) and not target.is_string:
                try:
                    pos = int(target.this) - 1
                except ValueError:
                    continue
                if not out_schema.known:
                    return (
                        f"Role {self.role!r} cannot use {clause_name} column position {pos + 1} "
                        "over SELECT * with modifiers, USING/NATURAL joins, or unknown/PII schema."
                    )
                if 0 <= pos < len(expanded_pii) and expanded_pii[pos]:
                    return (
                        f"Role {self.role!r} cannot use {clause_name} PII column position {pos + 1}."
                    )
        return None

    def _check_select(
        self,
        sel: exp.Select,
        outer_scope: _PiiScope,
        *,
        allow_bare: bool,
        allow_star_pii: bool,
    ) -> tuple[_RelationSchema, str | None]:
        scope = outer_scope.copy()
        if (with_node := sel.args.get("with_")) and (
            reason := self._register_ctes(
                with_node, scope, allow_bare=allow_bare, allow_star_pii=allow_star_pii
            )
        ):
            return _unknown_schema(self.pii_cols), reason

        # Process FROM and JOIN sources left-to-right so LATERAL sees preceding siblings.
        if (from_node := sel.args.get("from_")) is not None:
            alias_name, db_name, tbl_name, src_schema, reason = self._check_source(
                from_node.this, scope, allow_bare=allow_bare, allow_star_pii=allow_star_pii
            )
            if reason:
                return _unknown_schema(self.pii_cols), reason
            scope.register_source(alias_name, src_schema, db=db_name, table_name=tbl_name)

        join_conditions: list[exp.Expression] = []
        for join in sel.args.get("joins") or []:
            alias_name, db_name, tbl_name, src_schema, reason = self._check_source(
                join.this, scope, allow_bare=allow_bare, allow_star_pii=allow_star_pii
            )
            if reason:
                return _unknown_schema(self.pii_cols), reason
            if alias_name and alias_name in scope.sources:
                return _unknown_schema(self.pii_cols), (
                    f"Role {self.role!r} cannot reuse source alias {alias_name!r} "
                    "in the same SELECT when PII policies are active."
                )
            method = str(join.args.get("method") or "").upper()
            if method == "NATURAL" and (
                src_schema.has_pii_or_unknown
                or any(s.has_pii_or_unknown for s in scope.source_schemas)
            ):
                return _unknown_schema(self.pii_cols), (
                    f"Role {self.role!r} cannot use NATURAL JOIN on relations with "
                    "unknown or PII schema."
                )
            scope.register_source(alias_name, src_schema, db=db_name, table_name=tbl_name)
            for ident in join.args.get("using") or []:
                col_name = ident.name.lower() if ident.name else ""
                if col_name and (
                    col_name in self.pii_cols
                    or any(s.is_pii_col(col_name) for s in scope.source_schemas)
                ):
                    return _unknown_schema(self.pii_cols), (
                        f"Role {self.role!r} cannot join on PII column {col_name!r} via USING."
                    )
            if (on_expr := join.args.get("on")) is not None:
                join_conditions.append(on_expr)
            if (match_cond := join.args.get("match_condition")) is not None:
                join_conditions.append(match_cond)

        for proj in sel.expressions:
            if reason := self._walk_expr(proj, scope, allow_bare=allow_bare):
                return _unknown_schema(self.pii_cols), reason
        for on_expr in join_conditions:
            if reason := self._walk_expr(on_expr, scope):
                return _unknown_schema(self.pii_cols), reason
        out_schema = self._summarize_select_projections(sel, scope)
        if not allow_star_pii and out_schema.has_pii_or_unknown:
            return _unknown_schema(self.pii_cols), (
                f"Role {self.role!r} cannot project PII or unknown columns from "
                "a scalar or predicate subquery."
            )
        for key, clause in sel.args.items():
            if key in {"with_", "from_", "joins", "expressions"} or clause is None:
                continue
            if key == "order" and isinstance(clause, exp.Order) and (
                reason := self._check_positional_refs(
                    [item.this for item in clause.expressions],
                    out_schema,
                    clause_name="ORDER BY",
                )
            ):
                return _unknown_schema(self.pii_cols), reason
            if key == "distinct" and isinstance(clause, exp.Distinct) and (
                on_node := clause.args.get("on")
            ) is not None:
                on_targets = (
                    list(on_node.expressions) if isinstance(on_node, exp.Tuple) else [on_node]
                )
                if reason := self._check_positional_refs(
                    on_targets, out_schema, clause_name="DISTINCT ON"
                ):
                    return _unknown_schema(self.pii_cols), reason
            items = clause if isinstance(clause, list) else [clause]
            for item in items:
                if isinstance(item, exp.Expression) and (
                    reason := self._walk_expr(
                        item, scope, allow_bare=allow_bare and key == "group"
                    )
                ):
                    return _unknown_schema(self.pii_cols), reason

        return out_schema, None

    def _walk_expr(
        self, node: exp.Expression, scope: _PiiScope, *, allow_bare: bool = False
    ) -> str | None:
        if isinstance(node, exp.Columns):
            return (
                f"Role {self.role!r} cannot use dynamic COLUMNS(...) selector when PII "
                "policies are active."
            )
        if isinstance(node, exp.TableSample):
            return self._check_table_sample(node, scope)
        if isinstance(node, (exp.Select, exp.SetOperation, exp.Subquery, exp.Values)):
            cur = node.parent
            while isinstance(cur, (exp.Paren, exp.Subquery)):
                cur = cur.parent
            in_exists = isinstance(cur, exp.Exists)
            _schema, reason = self._check_query(
                node,
                scope.child_for_subquery(),
                allow_bare=False,
                allow_star_pii=in_exists,
            )
            return reason
        if isinstance(node, exp.Column) and not isinstance(node.this, exp.Star):
            return self._check_column(node, scope, allow_bare=allow_bare)
        for child in node.iter_expressions():
            if reason := self._walk_expr(child, scope, allow_bare=allow_bare):
                return reason
        return None

    def _check_column(
        self, col: exp.Column, scope: _PiiScope, *, allow_bare: bool
    ) -> str | None:
        if _is_count_arg(col) or _is_null_check(col):
            return None
        if scope.is_unsafe_whole_row_ref(col):
            return (
                f"Role {self.role!r} cannot reference whole row {col.sql(dialect=self.dialect)!r} "
                "when PII policies are active."
            )
        if not scope.is_pii_column(col, self.pii_cols):
            return None
        sig = _col_signature(col)
        parent = col.parent
        if allow_bare:
            if isinstance(parent, exp.Select) and col.arg_key == "expressions":
                return None
            if (
                isinstance(parent, exp.Alias)
                and col.arg_key == "this"
                and isinstance(parent.parent, exp.Select)
                and parent.arg_key == "expressions"
            ):
                if parent.alias.lower() in self.pii_cols:
                    return None
                return (
                    f"Role {self.role!r} cannot alias PII column {sig!r} to non-PII name "
                    f"{parent.alias!r}; preserve the PII column name so output "
                    "redaction applies."
                )
            if isinstance(parent, exp.Group) and col.arg_key == "expressions":
                return None
        return (
            f"Role {self.role!r} cannot transform, compare, filter, or order by PII column "
            f"{sig!r} via {parent.__class__.__name__}; only direct PII projections "
            "(when allowed), COUNT(col), COUNT(DISTINCT col), and IS [NOT] NULL are permitted."
        )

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
        return _PiiScopeChecker(
            role,
            frozenset(pii_cols),
            allow_bare_pii=allow_bare_pii,
            dialect=dialect,
        ).check(stmt)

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

        tainted_cols = set(pii_cols)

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
