from __future__ import annotations

import json
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from src.adapters.alert_ingestion import (
    ingest_and_converge,
    ingest_dbt_run_results,
    ingest_openlineage_alerts,
    ingest_text_alert,
)
from src.adapters.base import LakehousePaths, StorageAdapter
from src.adapters.clickhouse_adapter import ClickHouseAdapter
from src.adapters.duckdb_adapter import DuckDBAdapter
from src.adapters.lineage_adapter import LineageAdapter
from src.adapters.model_adapter import (
    ModelAdapter,
    ProviderConfig,
    TurnResponse,
    build_model_adapter,
    load_model_configs,
)
from src.adapters.postgres_adapter import PostgresAdapter
from src.core.aggregator import _SEVERITY_RANK, AggregatedIncident, RawAlert
from src.core.context import (
    CheckpointStore,
    IncidentInput,
    PrincipalRole,
    ResolutionMode,
    RunState,
    RunStatus,
    UserContext,
)
from src.core.loop import HarnessLoop
from src.core.playbooks import DEFAULT_SKILLS_DIR, build_static_system_prompt
from src.core.policy import PoliciesConfig, load_policies, resolve_policies
from src.core.project import ResolvedProject, discover_project
from src.core.resources import default_models_path
from src.core.shadow_verifier import DefaultIntegrityOracle, ShadowOverlayVerifier
from src.core.telemetry import JsonlTraceExporter
from src.core.worktree import RunWorktreeManager
from src.hooks.anti_thrash import AntiThrashHook
from src.hooks.base import HookPipeline, PostToolUseHook, PreToolUseHook, StopHook
from src.hooks.compactor import ContextCompactorHook
from src.hooks.pii_redactor import PiiRedactorHook
from src.hooks.policy_rbac import PolicyRbacHook
from src.hooks.sql_guard import SqlGuardHook
from src.hooks.stop_gate import StopGateHook
from src.tools.registry import ToolRegistry

DEFAULT_MODELS_CONFIG_PATH = default_models_path()


class RunRuntimeConfig(BaseModel):
    """Serializable runtime configuration persisted per Run for closed-loop resume."""

    workspace: Path
    runs_dir: Path
    provider: str | None = None
    role: PrincipalRole = "de"
    resolution_mode: ResolutionMode | None = None
    models_config: Path | None = None
    policies_config: Path | None = None
    skills_dir: Path | None = None
    replay_script_path: Path | None = None
    replay_offset_base: int = 0
    dbt_manifest_path: Path | None = None
    openlineage_paths: list[Path] = Field(default_factory=list)
    allow_manifestless_fix: bool = False
    max_turns: int = 20

    @field_validator("max_turns")
    @classmethod
    def _validate_max_turns(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("max_turns must be a positive integer.")
        return value

    def resolved(self) -> RunRuntimeConfig:
        """Return a copy with all configured filesystem paths resolved."""
        return self.model_copy(
            update={
                "workspace": self.workspace.resolve(),
                "runs_dir": self.runs_dir.resolve(),
                "models_config": (
                    self.models_config.resolve() if self.models_config is not None else None
                ),
                "policies_config": (
                    self.policies_config.resolve()
                    if self.policies_config is not None
                    else None
                ),
                "skills_dir": (
                    self.skills_dir.resolve() if self.skills_dir is not None else None
                ),
                "replay_script_path": (
                    self.replay_script_path.resolve()
                    if self.replay_script_path is not None
                    else None
                ),
                "dbt_manifest_path": (
                    self.dbt_manifest_path.resolve()
                    if self.dbt_manifest_path is not None
                    else None
                ),
                "openlineage_paths": [Path(p).resolve() for p in self.openlineage_paths],
            }
        )


class RunLaunchRequest(BaseModel):
    """Validated CLI/runner boundary request for launching a fresh troubleshooting Run."""

    workspace: Path = Path(".")
    runs_dir: Path = Path("runs")
    provider: str | None = None
    role: PrincipalRole = "de"
    resolution_mode: ResolutionMode | None = None
    models_config: Path | None = None
    policies_config: Path | None = None
    skills_dir: Path | None = None
    replay_script_path: Path | None = None
    allow_manifestless_fix: bool = False
    max_turns: int = 20
    alerts: list[str] = Field(default_factory=list)
    openlineage_paths: list[Path] = Field(default_factory=list)
    dbt_run_results_path: Path | None = None
    dbt_manifest_path: Path | None = None
    asset: str | None = None
    user_id: str = "cli-user"
    run_id: str | None = None

    @field_validator("max_turns")
    @classmethod
    def _validate_max_turns(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("max_turns must be a positive integer.")
        return value

    def to_runtime_config(
        self,
        *,
        provider: str | None = None,
        resolution_mode: ResolutionMode | None = None,
        openlineage_paths: Sequence[Path] | None = None,
    ) -> RunRuntimeConfig:
        """Project launch inputs into a resolved `RunRuntimeConfig`."""
        return RunRuntimeConfig(
            workspace=self.workspace,
            runs_dir=self.runs_dir,
            provider=provider if provider is not None else self.provider,
            role=self.role,
            resolution_mode=(
                resolution_mode if resolution_mode is not None else self.resolution_mode
            ),
            models_config=self.models_config,
            policies_config=self.policies_config,
            skills_dir=self.skills_dir,
            replay_script_path=self.replay_script_path,
            dbt_manifest_path=self.dbt_manifest_path,
            openlineage_paths=(
                list(openlineage_paths)
                if openlineage_paths is not None
                else list(self.openlineage_paths)
            ),
            allow_manifestless_fix=self.allow_manifestless_fix,
            max_turns=self.max_turns,
        ).resolved()


@dataclass(slots=True)
class AssembledRunRuntime:
    """Wired runtime collaborators for executing or resuming a single `HarnessLoop`."""

    project: ResolvedProject
    lineage: LineageAdapter
    policies: PoliciesConfig
    loop: HarnessLoop
    worktree_dir: Path | None
    tool_workspace: Path
    effective_mode: ResolutionMode
    resolved_provider: str


class RunExecutionSummary(BaseModel):
    """Structured JSON summary emitted by `dataops-harness run`."""

    run_id: str
    status: RunStatus
    incident_id: str
    role: PrincipalRole
    resolution_mode: ResolutionMode
    turn: int
    max_turns: int
    rejection_count: int
    patched_files: list[str] = Field(default_factory=list)
    has_approval_packet: bool = False
    affected_assets: list[str] = Field(default_factory=list)
    shared_ancestors: list[str] = Field(default_factory=list)
    rca_report_path: str | None = None
    rca_report: dict[str, Any] | None = None
    trace_path: str
    runtime_path: str
    final_output: str | None = None


def runtime_file_path(runs_dir: Path, run_id: str) -> Path:
    """Return the canonical path for persisted per-Run runtime configuration."""
    return runs_dir.resolve() / run_id / "runtime.json"


def write_rca_report_artifact(runs_dir: Path, state: RunState) -> Path | None:
    """Persist `state.metadata['rca_report']` to `runs/<run_id>/rca_report.json` if present."""
    raw_rca = state.metadata.get("rca_report")
    if not isinstance(raw_rca, dict):
        return None
    rca_path = runs_dir.resolve() / state.run_id / "rca_report.json"
    rca_path.parent.mkdir(parents=True, exist_ok=True)
    rca_path.write_text(
        json.dumps(raw_rca, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return rca_path


def load_persisted_runtime_config(
    runs_dir: Path,
    run_id: str,
    *,
    state: RunState | None = None,
) -> RunRuntimeConfig | None:
    """Load `RunRuntimeConfig` from `runs/<run_id>/runtime.json` or checkpoint metadata."""
    rt_path = runtime_file_path(runs_dir, run_id)
    if rt_path.is_file():
        return RunRuntimeConfig.model_validate_json(rt_path.read_text(encoding="utf-8"))
    if state is not None and isinstance(state.metadata.get("runtime"), dict):
        return RunRuntimeConfig.model_validate(state.metadata["runtime"])
    return None


def _load_resume_persisted_config(runs_dir: Path, run_id: str) -> RunRuntimeConfig | None:
    store = CheckpointStore(runs_dir, run_id)
    state: RunState | None = None
    if store.state_path.is_file():
        try:
            state = store.load_latest()
        except ValueError:
            state = None
    return load_persisted_runtime_config(runs_dir, run_id, state=state)


def resolve_resume_workspace(
    workspace: Path | None,
    runs_dir: Path,
    run_id: str,
) -> Path:
    """Resolve production workspace path from explicit CLI arg, persisted runtime, or default."""
    if workspace is not None:
        return workspace.resolve()
    persisted = _load_resume_persisted_config(runs_dir, run_id)
    if persisted is not None:
        return persisted.workspace.resolve()
    return Path("workspace").resolve()


def resolve_resume_policies_config(
    policies_config: Path | None,
    runs_dir: Path,
    run_id: str,
) -> Path | None:
    """Resolve policies YAML path from explicit CLI override or persisted Run runtime."""
    if policies_config is not None:
        return policies_config.resolve()
    persisted = _load_resume_persisted_config(runs_dir, run_id)
    if persisted is not None and persisted.policies_config is not None:
        return persisted.policies_config.resolve()
    return None


def resolve_resume_promotion_context(
    workspace: Path | None,
    policies_config: Path | None,
    runs_dir: Path,
    run_id: str,
) -> tuple[Path, PoliciesConfig | None, ResolvedProject | None, LineageAdapter | None]:
    """Resolve workspace, policies, project, and lineage for `PromotionService` on resume."""
    resolved_ws = resolve_resume_workspace(workspace, runs_dir, run_id)
    eff_policies_path = resolve_resume_policies_config(policies_config, runs_dir, run_id)
    persisted = _load_resume_persisted_config(runs_dir, run_id)
    policies = load_policies(eff_policies_path) if eff_policies_path is not None else None
    if persisted is not None and (
        persisted.dbt_manifest_path is not None or persisted.openlineage_paths
    ):
        project = discover_project(
            resolved_ws,
            extra_dbt_manifest_path=persisted.dbt_manifest_path,
            extra_openlineage_paths=persisted.openlineage_paths,
        )
        lineage = LineageAdapter.from_project(project)
        return resolved_ws, policies, project, lineage
    return resolved_ws, policies, None, None


def commit_resume_runtime_overrides(
    runs_dir: Path,
    run_id: str,
    *,
    replay_script_path: Path | None,
    pre_reject_turn: int,
    provider: str | None = None,
    policies_config: Path | None = None,
) -> None:
    """Persist updated replay script offset and CLI overrides after a successful resume."""
    resolved_runs_dir = runs_dir.resolve()
    persisted = _load_resume_persisted_config(resolved_runs_dir, run_id)
    if persisted is None:
        return
    updates: dict[str, Any] = {}
    if replay_script_path is not None:
        resolved_replay = replay_script_path.resolve()
        persisted_replay = (
            persisted.replay_script_path.resolve()
            if persisted.replay_script_path is not None
            else None
        )
        if persisted_replay is None or resolved_replay != persisted_replay:
            updates["replay_script_path"] = resolved_replay
            updates["replay_offset_base"] = max(0, pre_reject_turn)
    if provider is not None:
        updates["provider"] = provider
    if policies_config is not None:
        updates["policies_config"] = policies_config.resolve()
    if not updates:
        return
    updated_cfg = persisted.model_copy(update=updates).resolved()
    rt_path = runtime_file_path(resolved_runs_dir, run_id)
    rt_path.parent.mkdir(parents=True, exist_ok=True)
    rt_path.write_text(updated_cfg.model_dump_json(indent=2) + "\n", encoding="utf-8")


def _is_existing_alert_file(raw_value: str) -> Path | None:
    stripped = raw_value.strip()
    if not stripped or any(ch in stripped for ch in ("\n", "\r", "\0")):
        return None
    if stripped[0] in {"{", "["}:
        return None
    cand = Path(raw_value)
    try:
        return cand if cand.is_file() else None
    except OSError:
        return None


def _is_openlineage_event_dict(obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    return "eventType" in obj or (
        isinstance(obj.get("job"), dict) and isinstance(obj.get("run"), dict)
    )


def classify_alert_input(
    raw_value: str,
) -> tuple[Literal["dbt_run_results", "openlineage", "text"], Any]:
    """Classify a CLI `--alert` value (file path or inline string) by signal format."""
    alert_file = _is_existing_alert_file(raw_value)
    payload_text = alert_file.read_text(encoding="utf-8") if alert_file is not None else raw_value
    stripped = payload_text.strip()
    if not stripped:
        raise ValueError("Alert input must not be empty.")

    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
        if len(lines) >= 1:
            parsed_lines: list[dict[str, Any]] = []
            valid_jsonl = True
            for line in lines:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    valid_jsonl = False
                    break
                if not isinstance(item, dict):
                    valid_jsonl = False
                    break
                parsed_lines.append(item)
            if valid_jsonl and any(_is_openlineage_event_dict(item) for item in parsed_lines):
                return "openlineage", parsed_lines
        return "text", stripped

    if isinstance(parsed, dict):
        if isinstance(parsed.get("results"), list):
            return "dbt_run_results", parsed
        if _is_openlineage_event_dict(parsed):
            return "openlineage", parsed
    elif isinstance(parsed, list) and all(
        _is_openlineage_event_dict(item) for item in parsed
    ):
        return "openlineage", parsed

    return "text", stripped


def ingest_cli_incidents(
    *,
    project: ResolvedProject,
    lineage: LineageAdapter,
    policies: PoliciesConfig,
    alerts: Sequence[str] = (),
    openlineage_paths: Sequence[Path] = (),
    dbt_run_results_path: Path | None = None,
    dbt_manifest_path: Path | None = None,
    asset: str | None = None,
) -> tuple[list[RawAlert], list[AggregatedIncident], IncidentInput]:
    """Normalize heterogeneous CLI alert inputs/discovered artifacts and pick root `IncidentInput`.

    When multiple disconnected `AggregatedIncident` clusters emerge, deterministically selects the
    highest-severity incident, breaking ties by earliest `window_start`, largest alert bundle, and
    `incident_id`.
    """
    resolved_manifest = (
        dbt_manifest_path.resolve()
        if dbt_manifest_path is not None
        else project.dbt_manifest_path
    )
    structured_alerts: list[RawAlert] = []
    text_inputs: list[str] = []

    for ol_path in openlineage_paths:
        structured_alerts.extend(ingest_openlineage_alerts(ol_path.resolve()))

    if dbt_run_results_path is not None:
        structured_alerts.extend(
            ingest_dbt_run_results(
                dbt_run_results_path.resolve(),
                manifest=resolved_manifest,
                lineage=lineage,
            )
        )

    for raw_alert in alerts:
        kind, payload = classify_alert_input(raw_alert)
        if kind == "dbt_run_results":
            structured_alerts.extend(
                ingest_dbt_run_results(
                    payload,
                    manifest=resolved_manifest,
                    lineage=lineage,
                )
            )
        elif kind == "openlineage":
            structured_alerts.extend(ingest_openlineage_alerts(payload))
        else:
            text_inputs.append(str(payload))

    has_explicit_inputs = bool(alerts or openlineage_paths or dbt_run_results_path is not None)
    if not has_explicit_inputs:
        if (
            project.dbt_run_results_path is not None
            and project.dbt_run_results_path.is_file()
        ):
            structured_alerts.extend(
                ingest_dbt_run_results(
                    project.dbt_run_results_path,
                    manifest=resolved_manifest,
                    lineage=lineage,
                )
            )
        for ol_path in project.openlineage_paths:
            structured_alerts.extend(ingest_openlineage_alerts(ol_path))

    if text_inputs:
        anchor_ts = max(
            (alert.timestamp for alert in structured_alerts),
            default=datetime.now(UTC),
        )
        for text_msg in text_inputs:
            structured_alerts.extend(
                ingest_text_alert(
                    text_msg,
                    asset=asset,
                    lineage=lineage,
                    timestamp=anchor_ts,
                )
            )

    if not structured_alerts:
        raise ValueError(
            "No failure alerts found from CLI inputs or repository artifacts; "
            "pass --alert, --openlineage, or --dbt-run-results with failure signals."
        )

    all_alerts, incidents = ingest_and_converge(
        lineage=lineage,
        raw_alerts=structured_alerts,
        window_seconds=policies.aggregator.window_seconds,
    )
    if not incidents:
        raise ValueError("Alert convergence produced zero Incidents.")

    root_incident = min(
        incidents,
        key=lambda inc: (
            -_SEVERITY_RANK.get(inc.severity.lower(), 1),
            inc.window_start,
            -len(inc.alerts),
            inc.incident_id,
        ),
    )
    return all_alerts, incidents, root_incident.to_incident_input()


def load_replay_responses(script_path: Path) -> list[TurnResponse]:
    """Load and validate a scripted `TurnResponse` list or `{'turns': [...]}` JSON file."""
    resolved = script_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Replay script file not found: {script_path}")
    try:
        raw = json.loads(resolved.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in replay script {script_path}: {exc}") from exc

    if isinstance(raw, dict) and "turns" in raw:
        items = raw["turns"]
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError(
            f"Replay script {script_path} must be a JSON array or object with 'turns' list."
        )
    if not isinstance(items, list):
        raise TypeError(f"Replay script 'turns' in {script_path} must be a JSON list.")
    return [TurnResponse.model_validate(item) for item in items]


def resolve_effective_mode(
    policies: PoliciesConfig,
    role: PrincipalRole,
    requested_mode: ResolutionMode | None,
) -> ResolutionMode:
    """Clamp requested resolution mode against role and repository manifest ceilings."""
    role_policy = policies.roles[role]
    if role_policy.resolution_mode == "diagnosis_only":
        return "diagnosis_only"
    if requested_mode is None:
        return role_policy.resolution_mode
    return requested_mode


def _resolve_provider_and_adapter(
    config: RunRuntimeConfig,
    *,
    replay_offset: int = 0,
) -> tuple[str, ProviderConfig, ModelAdapter]:
    models_cfg_path = (
        config.models_config.resolve()
        if config.models_config is not None
        else DEFAULT_MODELS_CONFIG_PATH
    )
    default_name, providers = load_model_configs(models_cfg_path)
    selected = config.provider or default_name
    if selected not in providers:
        raise ValueError(f"Unknown model provider {selected!r} in {models_cfg_path}")

    provider_cfg = providers[selected]
    replay_responses: list[TurnResponse] | None = None
    if config.replay_script_path is not None:
        replay_responses = load_replay_responses(config.replay_script_path)[replay_offset:]
        if provider_cfg.api_protocol == "fake_replay" and not replay_responses:
            raise ValueError(
                f"Replay script {config.replay_script_path} has no remaining turns "
                f"at offset {replay_offset}; pass a fresh --replay-script on resume."
            )
    elif provider_cfg.api_protocol == "fake_replay":
        raise ValueError(
            f"Provider {selected!r} requires --replay-script when executing via CLI."
        )

    adapter = build_model_adapter(
        provider_name=selected,
        config_path=models_cfg_path,
        replay_responses=replay_responses,
    )
    return selected, provider_cfg, adapter


def assemble_run_runtime(
    config: RunRuntimeConfig,
    *,
    run_id: str,
    existing_worktree: Path | None = None,
    replay_offset: int = 0,
    trace_exporter: JsonlTraceExporter | None = None,
    pre_resolved: tuple[ResolvedProject, LineageAdapter, PoliciesConfig] | None = None,
) -> AssembledRunRuntime:
    """Assemble full adapters, governance hooks, tools, worktree, and `HarnessLoop`."""
    resolved_cfg = config.resolved()
    if pre_resolved is not None:
        project, lineage, policies = pre_resolved
    else:
        project = discover_project(
            resolved_cfg.workspace,
            extra_dbt_manifest_path=resolved_cfg.dbt_manifest_path,
            extra_openlineage_paths=resolved_cfg.openlineage_paths,
        )
        lineage = LineageAdapter.from_project(project)
        base_policies = load_policies(resolved_cfg.policies_config)
        policies = resolve_policies(
            project,
            base_policies=base_policies,
            lineage=lineage,
            allow_manifestless_fix=resolved_cfg.allow_manifestless_fix,
        )

    policies = policies.model_copy(deep=True)
    policies.limits.max_turns = resolved_cfg.max_turns

    effective_mode = resolve_effective_mode(
        policies, resolved_cfg.role, resolved_cfg.resolution_mode
    )
    resolved_provider, _provider_cfg, model_adapter = _resolve_provider_and_adapter(
        resolved_cfg, replay_offset=replay_offset
    )
    resolved_skills_dir = resolved_cfg.skills_dir or DEFAULT_SKILLS_DIR.resolve()
    static_prompt = build_static_system_prompt(resolved_skills_dir)

    paths = LakehousePaths.from_project(project)
    use_clickhouse = project.manifest.shadow.backend == "clickhouse" or (
        project.sql_dialect == "clickhouse"
        and project.manifest.shadow.backend in (None, "none")
    )
    use_postgres = project.manifest.shadow.backend == "postgres" or (
        project.sql_dialect == "postgres"
        and project.manifest.shadow.backend in (None, "none")
    )
    storage_adapter: StorageAdapter
    if use_clickhouse:
        storage_adapter = ClickHouseAdapter.from_project(project, lazy=True)
        sql_guard_dialect: str | None = "clickhouse"
    elif use_postgres:
        storage_adapter = PostgresAdapter.from_project(project, lazy=True)
        sql_guard_dialect = "postgres"
    else:
        storage_adapter = DuckDBAdapter(paths)
        sql_guard_dialect = (
            "duckdb" if project.manifest.shadow.backend == "duckdb" else None
        )

    worktree_dir: Path | None = None
    stop_hooks: list[StopHook] = []
    if effective_mode == "fix":
        if existing_worktree is not None:
            wt = existing_worktree.resolve()
            if not wt.is_dir():
                raise FileNotFoundError(
                    f"Expected existing Run worktree for {run_id!r} at: {wt}"
                )
            worktree_dir = wt
        else:
            worktree_dir = RunWorktreeManager.create(
                project.repo_root, resolved_cfg.runs_dir, run_id
            )
        tool_workspace = worktree_dir
        verifier = ShadowOverlayVerifier(
            project.repo_root,
            resolved_cfg.runs_dir,
            lineage_adapter=lineage,
            oracle=DefaultIntegrityOracle(),
            project=project,
        )
        stop_hooks.append(
            StopGateHook(
                verifier=verifier,
                worktree_dir=worktree_dir,
                runs_dir=resolved_cfg.runs_dir,
            )
        )
    else:
        tool_workspace = project.repo_root
        stop_hooks.append(StopGateHook(runs_dir=resolved_cfg.runs_dir))

    tool_registry = ToolRegistry(
        workspace_dir=tool_workspace,
        skills_dir=resolved_skills_dir,
        lineage_adapter=lineage,
        storage_adapter=storage_adapter,
        lakehouse_paths=paths,
    )

    pre_hooks: list[PreToolUseHook] = [
        PolicyRbacHook(
            policies=policies,
            workspace_dir=tool_workspace,
            dialect=sql_guard_dialect,
        ),
        SqlGuardHook(
            policies=policies,
            workspace_dir=tool_workspace,
            dialect=sql_guard_dialect,
            lakehouse_dir=paths.raw_dir.parent,
        ),
    ]
    post_hooks: list[PostToolUseHook] = [
        PiiRedactorHook(policies=policies),
        ContextCompactorHook(workspace_root=tool_workspace, policies=policies),
        AntiThrashHook(policies=policies),
    ]
    hooks = HookPipeline(
        pre_tool_hooks=pre_hooks,
        post_tool_hooks=post_hooks,
        stop_hooks=stop_hooks,
    )

    loop = HarnessLoop(
        model_adapter=model_adapter,
        tool_registry=tool_registry,
        hooks=hooks,
        runs_dir=resolved_cfg.runs_dir,
        static_system_prompt=static_prompt,
        policies=policies,
        trace_exporter=trace_exporter,
    )
    return AssembledRunRuntime(
        project=project,
        lineage=lineage,
        policies=policies,
        loop=loop,
        worktree_dir=worktree_dir,
        tool_workspace=tool_workspace,
        effective_mode=effective_mode,
        resolved_provider=resolved_provider,
    )


def _collect_cli_openlineage_paths(
    *,
    alerts: Sequence[str],
    explicit_paths: Sequence[Path],
    runs_dir: Path,
    run_id: str,
) -> tuple[list[Path], Path | None, bool, bytes | None]:
    combined: list[Path] = []
    seen: set[Path] = set()
    for p in explicit_paths:
        resolved = p.resolve()
        if resolved not in seen:
            combined.append(resolved)
            seen.add(resolved)

    inline_events: list[dict[str, Any]] = []
    for raw_alert in alerts:
        kind, payload = classify_alert_input(raw_alert)
        if kind != "openlineage":
            continue
        alert_file = _is_existing_alert_file(raw_alert)
        if alert_file is not None:
            resolved_alert = alert_file.resolve()
            if resolved_alert not in seen:
                combined.append(resolved_alert)
                seen.add(resolved_alert)
        elif isinstance(payload, list):
            inline_events.extend(payload)
        elif isinstance(payload, dict):
            inline_events.append(payload)

    inline_file: Path | None = None
    prior_inline_bytes: bytes | None = None
    run_dir_existed = (runs_dir / run_id).exists()
    if inline_events:
        run_dir = runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        inline_file = run_dir / "ingested_openlineage.json"
        if inline_file.is_file():
            prior_inline_bytes = inline_file.read_bytes()
        inline_file.write_text(
            json.dumps(inline_events, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        resolved_inline = inline_file.resolve()
        if resolved_inline not in seen:
            combined.append(resolved_inline)
            seen.add(resolved_inline)

    return combined, inline_file, run_dir_existed, prior_inline_bytes


def run_cli_request(request: RunLaunchRequest) -> RunExecutionSummary:
    """Discover project, converge incidents, assemble full runtime, and execute a Run."""
    resolved_runs_dir = request.runs_dir.resolve()
    resolved_run_id = request.run_id or f"run-{uuid.uuid4().hex[:12]}"
    resolved_workspace = request.workspace.resolve()

    (
        effective_ol_paths,
        inline_ol_file,
        run_dir_existed,
        prior_inline_bytes,
    ) = _collect_cli_openlineage_paths(
        alerts=request.alerts,
        explicit_paths=request.openlineage_paths,
        runs_dir=resolved_runs_dir,
        run_id=resolved_run_id,
    )
    try:
        project = discover_project(
            resolved_workspace,
            extra_dbt_manifest_path=request.dbt_manifest_path,
            extra_openlineage_paths=effective_ol_paths,
        )
        lineage = LineageAdapter.from_project(project)
        base_policies = load_policies(
            request.policies_config.resolve() if request.policies_config is not None else None
        )
        policies = resolve_policies(
            project,
            base_policies=base_policies,
            lineage=lineage,
            allow_manifestless_fix=request.allow_manifestless_fix,
        )
        _alerts, _incidents, incident_input = ingest_cli_incidents(
            project=project,
            lineage=lineage,
            policies=policies,
            alerts=request.alerts,
            openlineage_paths=request.openlineage_paths,
            dbt_run_results_path=request.dbt_run_results_path,
            dbt_manifest_path=request.dbt_manifest_path,
            asset=request.asset,
        )
        launch_cfg = request.to_runtime_config(openlineage_paths=effective_ol_paths)
        runtime = assemble_run_runtime(
            launch_cfg,
            run_id=resolved_run_id,
            replay_offset=0,
            pre_resolved=(project, lineage, policies),
        )
    except Exception:
        if inline_ol_file is not None:
            if prior_inline_bytes is not None:
                inline_ol_file.write_bytes(prior_inline_bytes)
            elif inline_ol_file.exists():
                inline_ol_file.unlink()
            if not run_dir_existed:
                run_dir = resolved_runs_dir / resolved_run_id
                if run_dir.is_dir() and not any(run_dir.iterdir()):
                    run_dir.rmdir()
        raise

    persisted_cfg = request.to_runtime_config(
        provider=runtime.resolved_provider,
        resolution_mode=runtime.effective_mode,
        openlineage_paths=effective_ol_paths,
    )
    rt_path = runtime_file_path(resolved_runs_dir, resolved_run_id)
    rt_path.parent.mkdir(parents=True, exist_ok=True)
    rt_path.write_text(persisted_cfg.model_dump_json(indent=2) + "\n", encoding="utf-8")

    initial_metadata: dict[str, Any] = {
        "runtime": persisted_cfg.model_dump(mode="json"),
    }
    if runtime.worktree_dir is not None:
        initial_metadata["worktree_path"] = str(runtime.worktree_dir)

    state = runtime.loop.run(
        incident_input,
        UserContext(
            user_id=request.user_id,
            role=request.role,
            resolution_mode=runtime.effective_mode,
        ),
        run_id=resolved_run_id,
        max_turns=request.max_turns,
        initial_metadata=initial_metadata,
    )

    rca_path = write_rca_report_artifact(resolved_runs_dir, state)
    trace_path = JsonlTraceExporter(resolved_runs_dir, resolved_run_id).traces_path
    raw_rca = state.metadata.get("rca_report")
    return RunExecutionSummary(
        run_id=state.run_id,
        status=state.status,
        incident_id=state.incident.incident_id,
        role=state.user_context.role,
        resolution_mode=state.user_context.resolution_mode or runtime.effective_mode,
        turn=state.turn,
        max_turns=state.max_turns,
        rejection_count=state.rejection_count,
        patched_files=list(state.patched_files),
        has_approval_packet="approval_packet" in state.metadata,
        affected_assets=list(state.incident.affected_assets),
        shared_ancestors=list(state.incident.shared_ancestors),
        rca_report_path=str(rca_path) if rca_path is not None else None,
        rca_report=raw_rca if isinstance(raw_rca, dict) else None,
        trace_path=str(trace_path),
        runtime_path=str(rt_path),
        final_output=state.final_output,
    )


def reconstruct_loop_for_resume(
    run_id: str,
    *,
    workspace: Path | None = None,
    runs_dir: Path = Path("runs"),
    provider: str | None = None,
    models_config: Path | None = None,
    policies_config: Path | None = None,
    skills_dir: Path | None = None,
    replay_script_path: Path | None = None,
) -> HarnessLoop | None:
    """Reconstruct a full `HarnessLoop` for closed-loop `resume --reject` execution.

    Returns `None` when the Run is not `AWAITING_APPROVAL` or for legacy metadata-only
    checkpoints where no replay script, no explicit `--provider` override, and a `fake_replay`
    default provider apply.
    """
    resolved_runs_dir = runs_dir.resolve()
    state = CheckpointStore(resolved_runs_dir, run_id).load_latest()
    if state.status != "AWAITING_APPROVAL":
        return None

    persisted = load_persisted_runtime_config(resolved_runs_dir, run_id, state=state)
    eff_workspace = (
        workspace.resolve()
        if workspace is not None
        else (persisted.workspace.resolve() if persisted is not None else Path("workspace").resolve())
    )
    eff_models_cfg = (
        models_config.resolve()
        if models_config is not None
        else (persisted.models_config.resolve() if persisted and persisted.models_config else None)
    )
    eff_policies_cfg = (
        policies_config.resolve()
        if policies_config is not None
        else (persisted.policies_config.resolve() if persisted and persisted.policies_config else None)
    )
    eff_skills_dir = (
        skills_dir.resolve()
        if skills_dir is not None
        else (persisted.skills_dir.resolve() if persisted and persisted.skills_dir else None)
    )
    persisted_replay = (
        persisted.replay_script_path.resolve()
        if persisted and persisted.replay_script_path
        else None
    )
    eff_replay = (
        replay_script_path.resolve()
        if replay_script_path is not None
        else persisted_replay
    )
    persisted_offset_base = persisted.replay_offset_base if persisted is not None else 0
    if replay_script_path is None or (
        persisted_replay is not None and replay_script_path.resolve() == persisted_replay
    ):
        eff_replay_offset = max(0, state.turn - persisted_offset_base)
    else:
        eff_replay_offset = 0
    eff_provider = (
        provider
        if provider is not None
        else (persisted.provider if persisted is not None else None)
    )
    eff_mode: ResolutionMode | None = state.user_context.resolution_mode or (
        persisted.resolution_mode if persisted is not None else None
    )
    eff_allow_manifestless = (
        persisted.allow_manifestless_fix if persisted is not None else eff_mode == "fix"
    )
    eff_dbt_manifest = (
        persisted.dbt_manifest_path.resolve()
        if persisted and persisted.dbt_manifest_path
        else None
    )
    eff_ol_paths = (
        [p.resolve() for p in persisted.openlineage_paths]
        if persisted is not None
        else []
    )
    if persisted is not None:
        eff_max_turns = persisted.max_turns
    else:
        base_pol = load_policies(eff_policies_cfg)
        ext_applied = (
            state.rejection_count * base_pol.limits.rejection_turn_extension
            + int(state.metadata.get("extra_turns", 0) or 0)
        )
        eff_max_turns = max(1, state.max_turns - ext_applied)

    models_path = eff_models_cfg or DEFAULT_MODELS_CONFIG_PATH
    default_name, providers = load_model_configs(models_path)
    resolved_provider = eff_provider or default_name
    if resolved_provider not in providers:
        raise ValueError(f"Unknown model provider {resolved_provider!r} in {models_path}")
    provider_cfg = providers[resolved_provider]

    if provider_cfg.api_protocol == "fake_replay" and eff_replay is None:
        if provider is not None:
            raise ValueError(
                "Provider 'fake_replay' requires --replay-script when resuming via CLI."
            )
        return None

    existing_wt: Path | None = None
    if eff_mode == "fix":
        wt_raw = state.metadata.get("worktree_path")
        if isinstance(wt_raw, str) and wt_raw.strip():
            existing_wt = Path(wt_raw).resolve()
        else:
            existing_wt = RunWorktreeManager.worktree_path(resolved_runs_dir, run_id)

    cfg = RunRuntimeConfig(
        workspace=eff_workspace,
        runs_dir=resolved_runs_dir,
        provider=resolved_provider,
        role=state.user_context.role,
        resolution_mode=eff_mode,
        models_config=eff_models_cfg,
        policies_config=eff_policies_cfg,
        skills_dir=eff_skills_dir,
        replay_script_path=eff_replay,
        dbt_manifest_path=eff_dbt_manifest,
        openlineage_paths=eff_ol_paths,
        allow_manifestless_fix=eff_allow_manifestless,
        max_turns=eff_max_turns,
    ).resolved()
    runtime = assemble_run_runtime(
        cfg,
        run_id=run_id,
        existing_worktree=existing_wt,
        replay_offset=eff_replay_offset,
    )
    return runtime.loop
