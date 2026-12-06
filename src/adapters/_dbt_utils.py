from __future__ import annotations

import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from src.adapters.base import LineageAdapterBase, LineageNode
from src.core.project import _read_dbt_project_yml, discover_project

_INCREMENTAL_BLOCK_RE = re.compile(
    r"\{%[-\s]*if\s+is_incremental\(\)\s*[-\s]*%\}(.*?)\{%[-\s]*endif\s*[-\s]*%\}",
    re.DOTALL | re.IGNORECASE,
)


def resolve_dbt_executable() -> str:
    """Resolve the active environment's `dbt` binary before falling back to PATH."""
    venv_dbt = Path(sys.executable).parent / "dbt"
    return str(venv_dbt) if venv_dbt.exists() else (shutil.which("dbt") or "dbt")


def extract_incremental_blocks(text: str) -> list[str]:
    """Return normalized body snippets for every `{% if is_incremental() %}` block."""
    return [" ".join(match.group(1).split()) for match in _INCREMENTAL_BLOCK_RE.finditer(text)]


def resolve_dbt_subdir(root: Path, dbt_project_rel: str | None = None) -> tuple[str, Path]:
    if dbt_project_rel is not None:
        cleaned = dbt_project_rel.strip("/").replace("\\", "/")
        return cleaned, ((root / cleaned).resolve() if cleaned else root.resolve())
    if (root / "dbt_project.yml").is_file():
        return "", root.resolve()
    if root.is_dir():
        try:
            project = discover_project(root)
            if project.dbt_project_dir is not None:
                return project.dbt_project_rel, project.dbt_project_dir
        except FileNotFoundError:
            pass
    if (root / "dbt_project").is_dir():
        return "dbt_project", (root / "dbt_project").resolve()
    return "", root.resolve()


def normalize_dbt_rel_paths(raw: Any, defaults: Sequence[str]) -> list[str]:
    entries = raw if isinstance(raw, list) else defaults
    normalized: list[str] = []
    seen: set[str] = set()
    for item in entries:
        raw_cleaned = str(item).strip().replace("\\", "/")
        if not raw_cleaned or raw_cleaned.startswith(("/", "~")):
            continue
        while raw_cleaned.startswith("./"):
            raw_cleaned = raw_cleaned[2:]
        if raw_cleaned in ("", "."):
            cleaned = ""
        else:
            cleaned = raw_cleaned.strip("/")
            if not cleaned or any(seg == ".." for seg in cleaned.split("/")):
                continue
        if cleaned not in seen:
            normalized.append(cleaned)
            seen.add(cleaned)
    return normalized or list(defaults)


def read_dbt_subpaths(dbt_dir: Path) -> dict[str, list[str]]:
    dbt_cfg = _read_dbt_project_yml(dbt_dir)
    raw_models = dbt_cfg.get("model-paths")
    if not isinstance(raw_models, list):
        raw_models = dbt_cfg.get("source-paths")
    return {
        "model-paths": normalize_dbt_rel_paths(raw_models, ["models"]),
        "test-paths": normalize_dbt_rel_paths(dbt_cfg.get("test-paths"), ["tests"]),
        "macro-paths": normalize_dbt_rel_paths(dbt_cfg.get("macro-paths"), ["macros"]),
        "seed-paths": normalize_dbt_rel_paths(dbt_cfg.get("seed-paths"), ["seeds"]),
        "snapshot-paths": normalize_dbt_rel_paths(dbt_cfg.get("snapshot-paths"), ["snapshots"]),
    }


def is_dbt_model_sql(
    norm_path: str,
    dbt_project_rel: str | None,
    model_paths: Sequence[str] | None = None,
    excluded_subpaths: Sequence[str] = (),
) -> bool:
    if not norm_path.endswith(".sql"):
        return False
    if dbt_project_rel is not None:
        cleaned = dbt_project_rel.strip("/").replace("\\", "/")
        prefix = f"{cleaned}/" if cleaned else ""
        if model_paths is not None:
            if any(norm_path.startswith(f"{prefix}{mp}/") for mp in model_paths if mp):
                return True
            if "" in model_paths:
                if prefix and not norm_path.startswith(prefix):
                    return False
                rel_in_dbt = norm_path[len(prefix) :]
                if not rel_in_dbt:
                    return False
                blocked = (
                    "tests/",
                    "data_tests/",
                    "macros/",
                    "target/",
                    "logs/",
                    "seeds/",
                    "snapshots/",
                    "dbt_packages/",
                    *(f"{sub.strip('/')}/" for sub in excluded_subpaths if sub.strip("/")),
                )
                return not rel_in_dbt.startswith(blocked)
            return False
        if not norm_path.startswith(prefix):
            return False
        rel_in_dbt = norm_path[len(prefix) :]
        return not rel_in_dbt.startswith(("tests/", "macros/", "target/", "logs/"))
    return norm_path.startswith("models/") or "/models/" in norm_path


def infer_key_column(node: LineageNode) -> str | None:
    for test in node.tests:
        if test.test_type == "unique" and test.column_name:
            return test.column_name
    if node.partition_columns:
        return node.partition_columns[0]
    for col in node.columns:
        if col == "id" or col.endswith(("_id", "_date")):
            return col
    return node.columns[0] if node.columns else None


def discover_mart_diff_targets(lineage: LineageAdapterBase | None) -> list[tuple[str, str]]:
    if lineage is None:
        return []
    all_nodes_fn = getattr(lineage, "all_nodes", None)
    if not callable(all_nodes_fn):
        return []
    nodes = all_nodes_fn()
    if not isinstance(nodes, dict):
        return []
    targets: list[tuple[str, str]] = []
    for name in sorted(nodes):
        node = nodes[name]
        if node.engine == "dbt" and node.layer == "mart":
            key_col = infer_key_column(node)
            if key_col:
                targets.append((node.name, key_col))
    return targets


def match_materialized_targets(
    targets: list[tuple[str, str]],
    materialized_ci: dict[str, str],
    lineage_adapter: LineageAdapterBase | None,
) -> list[tuple[str, str]]:
    """Map discovered mart targets to concrete materialized table names via aliases."""
    if not targets or lineage_adapter is None:
        return targets
    aliases_fn = getattr(lineage_adapter, "all_aliases", None)
    alias_map = aliases_fn() if callable(aliases_fn) else {}
    if not isinstance(alias_map, dict) or not alias_map:
        return targets

    canonical_to_bare: dict[str, list[str]] = {}
    for alias_name, canonical in alias_map.items():
        if "." not in alias_name and alias_name.lower() != canonical.lower():
            canonical_to_bare.setdefault(canonical.lower(), []).append(alias_name)

    resolved: list[tuple[str, str]] = []
    for model_name, key_col in targets:
        if model_name.lower() in materialized_ci:
            resolved.append((materialized_ci[model_name.lower()], key_col))
            continue
        matched = next(
            (
                materialized_ci[cand.lower()]
                for cand in canonical_to_bare.get(model_name.lower(), [])
                if cand.lower() in materialized_ci
            ),
            None,
        )
        resolved.append((matched or model_name, key_col))
    return resolved


def run_dbt_subset_commands(
    *,
    code_workspace: Path,
    changed_files: Sequence[str],
    affected_dbt_models: Sequence[str],
    full_refresh: bool,
    dbt_project_rel: str | None,
    spark_runs: list[dict[str, Any]],
    silver_overrides: dict[str, Path],
    has_custom_executor: bool,
    exec_dbt: Callable[[Path, list[str]], subprocess.CompletedProcess[str]],
    allow_spark_only_skip: bool = False,
) -> tuple[bool, bool, bool, str, str, list[str]] | None:
    """Plan and run dbt seed/run/test subset commands via an adapter-specific executor.

    Returns `None` only when `allow_spark_only_skip` omits dbt execution; otherwise returns
    `(ran_dbt, dbt_run_ok, dbt_test_ok, combined_stdout, combined_stderr, failure_reasons)`.
    """
    resolved_dbt_rel, resolved_dbt_dir = resolve_dbt_subdir(code_workspace, dbt_project_rel)
    has_dbt_project = (resolved_dbt_dir / "dbt_project.yml").is_file()
    dbt_prefix = f"{resolved_dbt_rel}/" if resolved_dbt_rel else ""
    subpaths = read_dbt_subpaths(resolved_dbt_dir)
    test_prefixes = tuple(f"{dbt_prefix}{p}/" for p in subpaths["test-paths"] if p)
    macro_prefixes = tuple(f"{dbt_prefix}{p}/" for p in subpaths["macro-paths"] if p)
    seed_prefixes = tuple(f"{dbt_prefix}{p}/" for p in subpaths["seed-paths"] if p)
    snapshot_prefixes = tuple(f"{dbt_prefix}{p}/" for p in subpaths["snapshot-paths"] if p)
    model_prefixes = tuple(f"{dbt_prefix}{p}/" for p in subpaths["model-paths"] if p)
    non_model_subpaths = (
        subpaths["test-paths"]
        + subpaths["macro-paths"]
        + subpaths["seed-paths"]
        + subpaths["snapshot-paths"]
    )
    all_dbt_prefixes = (
        model_prefixes + test_prefixes + macro_prefixes + seed_prefixes + snapshot_prefixes
    )
    dbt_config_files = (f"{dbt_prefix}dbt_project.yml", f"{dbt_prefix}profiles.yml")
    norm_changed = [path.replace("\\", "/").lstrip("./") for path in changed_files]

    def _is_model_path(norm_path: str) -> bool:
        return is_dbt_model_sql(
            norm_path,
            resolved_dbt_rel,
            model_paths=subpaths["model-paths"],
            excluded_subpaths=non_model_subpaths,
        )

    touches_dbt = bool(affected_dbt_models) or any(
        (path.startswith(dbt_prefix) if dbt_prefix else False)
        or path.startswith(all_dbt_prefixes)
        or path in dbt_config_files
        or _is_model_path(path)
        for path in norm_changed
    )
    if not has_dbt_project and not touches_dbt and not has_custom_executor:
        if allow_spark_only_skip:
            return None
        ok = bool(spark_runs)
        return (
            False,
            ok,
            ok,
            "",
            "",
            [] if ok else ["Patched files do not map to any Spark job or dbt asset."],
        )
    if not touches_dbt and not spark_runs:
        return (
            False,
            False,
            False,
            "",
            "",
            ["Patched files do not map to any Spark job or dbt asset."],
        )

    del silver_overrides
    touches_seeds = any(path.startswith(seed_prefixes) for path in norm_changed)
    seed_stdout = ""
    seed_stderr = ""
    if touches_seeds:
        seed_args = ["seed", "--full-refresh"] if full_refresh else ["seed"]
        seed_proc = exec_dbt(resolved_dbt_dir, seed_args)
        seed_stdout = seed_proc.stdout
        seed_stderr = seed_proc.stderr
        if seed_proc.returncode != 0:
            err_msg = (seed_proc.stderr or seed_proc.stdout).strip()[-800:]
            return (
                True,
                False,
                False,
                seed_stdout,
                seed_stderr,
                [f"dbt seed failed (rc={seed_proc.returncode}): {err_msg}"],
            )

    requires_full_dbt = any(
        path.startswith(macro_prefixes + test_prefixes)
        or path.endswith((".yml", ".yaml", "profiles.yml", "dbt_project.yml", "spark_config.py"))
        for path in norm_changed
    ) or ((bool(spark_runs) or touches_seeds) and not affected_dbt_models)

    inferred_models: list[str] = []
    affected_set = set(affected_dbt_models)
    for path in norm_changed:
        if _is_model_path(path):
            stem = Path(path).stem
            if stem not in affected_set:
                selector = f"{stem}+"
                if selector not in inferred_models:
                    inferred_models.append(selector)

    select_targets = list(dict.fromkeys([*affected_dbt_models, *inferred_models]))
    run_args = ["run"]
    if full_refresh:
        run_args.append("--full-refresh")
    if not requires_full_dbt and select_targets:
        run_args.extend(["--select", *select_targets])
    run_proc = exec_dbt(resolved_dbt_dir, run_args)
    if run_proc.returncode != 0:
        err_msg = (run_proc.stderr or run_proc.stdout).strip()[-800:]
        return (
            True,
            False,
            False,
            "\n".join(part for part in (seed_stdout, run_proc.stdout) if part),
            "\n".join(part for part in (seed_stderr, run_proc.stderr) if part),
            [f"dbt run failed (rc={run_proc.returncode}): {err_msg}"],
        )

    test_proc = exec_dbt(resolved_dbt_dir, ["test"])
    dbt_test_ok = test_proc.returncode == 0
    combined_stdout = "\n".join(part for part in (seed_stdout, run_proc.stdout, test_proc.stdout) if part)
    combined_stderr = "\n".join(part for part in (seed_stderr, run_proc.stderr, test_proc.stderr) if part)
    failure_reasons: list[str] = []
    if not dbt_test_ok:
        err_msg = (test_proc.stderr or test_proc.stdout).strip()[-800:]
        failure_reasons.append(f"dbt test failed (rc={test_proc.returncode}): {err_msg}")
    return True, True, dbt_test_ok, combined_stdout, combined_stderr, failure_reasons
