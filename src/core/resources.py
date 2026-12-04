from __future__ import annotations

import site
import sys
import sysconfig
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _resolve_bundled_dir(subdir: str, marker_file: str) -> Path:
    candidates: list[Path] = [_REPO_ROOT / subdir]
    data_root = sysconfig.get_path("data")
    if data_root:
        candidates.append(Path(data_root) / "share" / "dataops-harness" / subdir)
    for base in (sys.prefix, sys.base_prefix):
        if base:
            candidates.append(Path(base) / "share" / "dataops-harness" / subdir)
    user_base = site.getuserbase()
    if user_base:
        candidates.append(Path(user_base) / "share" / "dataops-harness" / subdir)

    for candidate in candidates:
        resolved = candidate.resolve()
        if (resolved / marker_file).is_file():
            return resolved
    return _REPO_ROOT / subdir


def default_configs_dir() -> Path:
    """Return the default configuration directory from the repo root or installed wheel data."""
    return _resolve_bundled_dir("configs", "policies.yaml")


def default_policies_path() -> Path:
    """Return the default `policies.yaml` path."""
    return default_configs_dir() / "policies.yaml"


def default_models_path() -> Path:
    """Return the default `models.yaml` path."""
    return default_configs_dir() / "models.yaml"


def default_skills_dir() -> Path:
    """Return the default `skills/` directory from the repo root or installed wheel data."""
    return _resolve_bundled_dir("skills", "GLOBAL_PLAYBOOK.md")
