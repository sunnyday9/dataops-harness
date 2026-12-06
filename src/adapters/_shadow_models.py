from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class ShadowContext(BaseModel):
    """Per-Run isolation state prepared by a `ShadowBackend` before subset execution."""

    run_id: str
    backend_name: str
    worktree_dir: Path
    shadow_root: Path
    shadow_silver_dir: Path | None = None
    shadow_duckdb_path: Path | None = None
    shadow_schema: str | None = None
    spark_events_dir: Path | None = None
    silver_overrides: dict[str, Path] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ShadowExecutionResult(BaseModel):
    """Unified execution outcome returned by a `ShadowBackend` or production replay."""

    spark_runs: list[dict[str, Any]] = Field(default_factory=list)
    silver_overrides: dict[str, Path] = Field(default_factory=dict)
    dbt_run_ok: bool = False
    dbt_test_ok: bool = False
    dbt_stdout: str = ""
    dbt_stderr: str = ""
    failure_reasons: list[str] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failure_reasons
