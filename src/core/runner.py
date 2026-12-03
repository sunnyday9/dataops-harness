from __future__ import annotations

import json
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.adapters.alert_ingestion import (
    ingest_and_converge,
    ingest_dbt_run_results,
    ingest_openlineage_alerts,
    ingest_text_alert,
)
from src.adapters.base import LakehousePaths
from src.adapters.duckdb_adapter import DuckDBAdapter
from src.adapters.lineage_adapter import LineageAdapter
from src.adapters.model_adapter import (
    ModelAdapter,
    ProviderConfig,
    TurnResponse,
    build_model_adapter,
    load_model_configs,
)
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

DEFAULT_MODELS_CONFIG_PATH = (
    Path(__file__).resolve().parent.parent.parent / "configs" / "models.yaml"
)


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
    allow_manifestless_fix: bool = False
    max_turns: int = 20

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

    def to_runtime_config(
        self,
        *,
        provider: str | None = None,
        resolution_mode: ResolutionMode | None = None,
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
    """Load `RunRuntimeConfig` from checkpoint metadata or `runs/<run_id>/runtime.json`."""
    if state is not None and isinstance(state.metadata.get("runtime"), dict):
        return RunRuntimeConfig.model_validate(state.metadata["runtime"])
    rt_path = runtime_file_path(runs_dir, run_id)
    if rt_path.is_file():
        return RunRuntimeConfig.model_validate_json(rt_path.read_text(encoding="utf-8"))
    return None


def resolve_resume_workspace(
    workspace: Path | None,
    runs_dir: Path,
    run_id: str,
) -> Path:
    """Resolve production workspace path from explicit CLI arg, persisted runtime, or default."""
    if workspace is not None:
        return workspace.resolve()
    store = CheckpointStore(runs_dir, run_id)
    state: RunState | None = None
    if store.state_path.is_file():
        try:
            state = store.load_latest()
        except ValueError:
            state = None
    persisted = load_persisted_runtime_config(runs_dir, run_id, state=state)
    if persisted is not None:
        return persisted.workspace.resolve()
    return Path("workspace").resolve()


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
    cand = Path(raw_value)
    payload_text = (
        cand.read_text(encoding="utf-8") if raw_value.strip() and cand.is_file() else raw_value
    )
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
    elif isinstance(parsed, list) and parsed and all(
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
        project = discover_project(resolved_cfg.workspace)
        lineage = LineageAdapter.from_project(project)
        base_policies = load_policies(resolved_cfg.policies_config)
        policies = resolve_policies(
            project,
            base_policies=base_policies,
            lineage=lineage,
            allow_manifestless_fix=resolved_cfg.allow_manifestless_fix,
        )

    effective_mode = resolve_effective_mode(
        policies, resolved_cfg.role, resolved_cfg.resolution_mode
    )
    resolved_provider, _provider_cfg, model_adapter = _resolve_provider_and_adapter(
        resolved_cfg, replay_offset=replay_offset
    )

    paths = LakehousePaths.from_project(project)
    duckdb_adapter = DuckDBAdapter(paths)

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

    resolved_skills_dir = resolved_cfg.skills_dir or DEFAULT_SKILLS_DIR.resolve()
    tool_registry = ToolRegistry(
        workspace_dir=tool_workspace,
        skills_dir=resolved_skills_dir,
        lineage_adapter=lineage,
        duckdb_adapter=duckdb_adapter,
    )

    pre_hooks: list[PreToolUseHook] = [
        PolicyRbacHook(policies=policies, workspace_dir=tool_workspace),
        SqlGuardHook(
            policies=policies,
            workspace_dir=tool_workspace,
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

    static_prompt = build_static_system_prompt(resolved_skills_dir)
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


def run_cli_request(request: RunLaunchRequest) -> RunExecutionSummary:
    """Discover project, converge incidents, assemble full runtime, and execute a Run."""
    resolved_runs_dir = request.runs_dir.resolve()
    resolved_run_id = request.run_id or f"run-{uuid.uuid4().hex[:12]}"
    resolved_workspace = request.workspace.resolve()

    project = discover_project(resolved_workspace)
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

    launch_cfg = request.to_runtime_config()
    runtime = assemble_run_runtime(
        launch_cfg,
        run_id=resolved_run_id,
        replay_offset=0,
        pre_resolved=(project, lineage, policies),
    )

    persisted_cfg = request.to_runtime_config(
        provider=runtime.resolved_provider,
        resolution_mode=runtime.effective_mode,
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
    eff_replay = (
        replay_script_path.resolve()
        if replay_script_path is not None
        else (
            persisted.replay_script_path.resolve()
            if persisted and persisted.replay_script_path
            else None
        )
    )
    eff_provider = (
        provider
        if provider is not None
        else (persisted.provider if persisted is not None else None)
    )
    eff_mode: ResolutionMode | None = state.user_context.resolution_mode or (
        persisted.resolution_mode if persisted is not None else None
    )
    eff_allow_manifestless = persisted.allow_manifestless_fix if persisted is not None else False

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
        allow_manifestless_fix=eff_allow_manifestless,
        max_turns=state.max_turns,
    ).resolved()
    runtime = assemble_run_runtime(
        cfg,
        run_id=run_id,
        existing_worktree=existing_wt,
        replay_offset=state.turn,
    )
    return runtime.loop
