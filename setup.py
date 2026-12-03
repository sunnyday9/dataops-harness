from __future__ import annotations

from pathlib import Path

from setuptools import setup

ROOT = Path(__file__).resolve().parent
CONFIG_FILES = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "configs").glob("*.yaml"))
SKILL_FILES = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "skills").glob("*.md"))

setup(
    data_files=[
        ("share/dataops-harness/configs", CONFIG_FILES),
        ("share/dataops-harness/skills", SKILL_FILES),
    ],
)
