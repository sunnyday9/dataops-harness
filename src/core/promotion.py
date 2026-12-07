from __future__ import annotations

import os
import posixpath
import shutil
import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.adapters.base import LineageAdapterBase
from src.adapters.github_pr import (
    GhCliPullRequestClient,
    PullRequestClient,
    build_incident_branch_name,
    parse_github_repo_slug,
    redact_url_credentials,
    render_promotion_pr_body,
    render_promotion_pr_title,
    repo_promotion_lock,
    run_hitl_lock,
)
from src.adapters.lineage_adapter import LineageAdapter
from src.adapters.shadow_backend import (
    DbtExecutor,
    ProductionReplayBackend,
    ShadowBackend,
    capture_incremental_blocks,
    create_shadow_backend,
)
from src.adapters.spark_adapter import SparkJobRunner
from src.core.context import CheckpointStore, Message, RunState, RunStatus
from src.core.loop import HarnessLoop
from src.core.policy import PoliciesConfig, load_policies
from src.core.project import PromotionStrategy, ResolvedProject, discover_project
from src.core.rca import ApprovalPacket
from src.core.telemetry import JsonlTraceExporter, get_or_create_trace_id, start_span
from src.core.worktree import (
    RunWorktreeManager,
    extract_raw_patch_paths,
    normalize_unified_diff_headers,
)


class PromotionResult(BaseModel):
    """Summary of production patch application, commit, replay, or GitHub PR promotion."""

    run_id: str
    status: RunStatus
    commit_sha: str
    applied_files: list[str] = Field(default_factory=list)
    spark_runs: list[dict[str, Any]] = Field(default_factory=list)
    dbt_run_ok: bool = False
    dbt_test_ok: bool = False
    promotion_mode: Literal["local_replay", "github_pr"] = "local_replay"
    branch_name: str | None = None
    base_branch: str | None = None
    pr_number: int | None = None
    pr_url: str | None = None
    pr_action: Literal["created", "updated"] | None = None


def resolve_promotion_strategy(
    project: ResolvedProject,
    prod_workspace: Path,
    *,
    override_strategy: PromotionStrategy | None = None,
) -> Literal["local_replay", "github_pr"]:
    """Resolve effective Promotion strategy from override, manifest, and git remote."""
    if override_strategy == "local_replay":
        return "local_replay"
    if override_strategy == "github_pr":
        return "github_pr"

    configured = project.manifest.promotion.strategy
    if configured == "local_replay":
        return "local_replay"
    if configured == "github_pr":
        return "github_pr"

    if project.manifest.promotion.github_repo:
        return "github_pr"

    remote = project.manifest.promotion.remote
    proc = subprocess.run(
        ["git", "-C", str(prod_workspace.resolve()), "remote", "get-url", remote],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and parse_github_repo_slug(proc.stdout.strip()) is not None:
        return "github_pr"
    return "local_replay"


def _validate_lexical_patch_paths(raw_paths: Sequence[str]) -> list[str]:
    """Validate patch target paths lexically without resolving against a diverged checkout."""
    contained: list[str] = []
    for raw in raw_paths:
        if "\x00" in raw:
            raise ValueError(f"Patch target escapes production workspace: {raw!r}")
        cleaned = raw.strip().replace("\\", "/")
        if (
            not cleaned
            or cleaned.startswith(("/", "~"))
            or (
                len(cleaned) >= 2
                and cleaned[1] == ":"
                and cleaned[0].isascii()
                and cleaned[0].isalpha()
            )
            or PurePosixPath(cleaned).is_absolute()
            or PureWindowsPath(cleaned).is_absolute()
            or Path(cleaned).is_absolute()
        ):
            raise ValueError(f"Patch target escapes production workspace: {raw!r}")

        raw_parts = [part for part in cleaned.split("/") if part]
        if ".." in raw_parts:
            raise ValueError(f"Patch target escapes production workspace: {raw!r}")

        norm = posixpath.normpath(cleaned)
        norm_parts = [part for part in norm.split("/") if part]
        if norm in {"", ".", ".."} or norm.startswith(("/", "../")) or ".." in norm_parts:
            raise ValueError(f"Patch target escapes production workspace: {raw!r}")
        if (
            norm == ".git"
            or norm.startswith(".git/")
            or any(part.lower() == ".git" for part in norm_parts)
        ):
            raise ValueError(f"Invalid patch target inside production workspace: {raw!r}")

        if norm not in contained:
            contained.append(norm)
    return contained


def _verify_staged_checkout_safety(
    checkout_root: Path,
    patch_paths: Sequence[str],
) -> None:
    """Reject staged symlink/submodule modes and symlink directory escapes inside `checkout_root`."""
    if not patch_paths:
        return

    ls_proc = subprocess.run(
        ["git", "-C", str(checkout_root), "ls-files", "-s", "-z", "--", *patch_paths],
        capture_output=True,
        check=False,
    )
    if ls_proc.returncode != 0:
        err = ls_proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            redact_url_credentials(f"Failed to inspect staged git index entries: {err}")
        )
    for raw_entry in ls_proc.stdout.split(b"\0"):
        if not raw_entry:
            continue
        entry = raw_entry.decode("utf-8", errors="replace")
        meta, _sep, staged_path = entry.partition("\t")
        mode = meta.split(None, 1)[0] if meta.strip() else ""
        if mode not in {"100644", "100755"}:
            raise PermissionError(
                f"Symbolic link or submodule staged at {staged_path!r} (mode {mode}) is forbidden."
            )

    resolved_root = checkout_root.resolve()
    for rel_path in patch_paths:
        parts = PurePosixPath(rel_path).parts
        cur = checkout_root
        for part in parts[:-1]:
            cur = cur / part
            if cur.is_symlink():
                raise PermissionError(
                    f"Symlink parent directory {cur.relative_to(checkout_root).as_posix()!r} "
                    f"for patch target {rel_path!r} is forbidden."
                )
        target = checkout_root / rel_path
        if target.is_symlink():
            raise PermissionError(
                f"Symbolic link target {rel_path!r} inside checkout is forbidden."
            )
        if target.exists():
            if not target.resolve().is_relative_to(resolved_root):
                raise PermissionError(
                    f"Patch target {rel_path!r} resolves outside checkout root."
                )
            continue

        probe = target.parent
        while probe != checkout_root and not probe.exists() and not probe.is_symlink():
            probe = probe.parent
        if probe.is_symlink():
            raise PermissionError(
                f"Symbolic link ancestor for patch target {rel_path!r} is forbidden."
            )
        if probe != checkout_root and not probe.resolve().is_relative_to(resolved_root):
            raise PermissionError(
                f"Patch target ancestor for {rel_path!r} resolves outside checkout root."
            )


def _list_untracked_files(repo_root: Path) -> set[str]:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "ls-files", "--others", "--exclude-standard", "-z"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return set()
    return {
        posixpath.normpath(tok.decode("utf-8", errors="replace").replace("\\", "/"))
        for tok in proc.stdout.split(b"\0")
        if tok
    }


def _list_dirty_paths(repo_root: Path) -> set[str]:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain=v1", "-z", "--untracked-files=all"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return set()
    tokens = [tok.decode("utf-8", errors="replace") for tok in proc.stdout.split(b"\0") if tok]
    dirty: set[str] = set()
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if len(tok) > 3:
            status_code = tok[:2]
            path_part = posixpath.normpath(tok[3:].replace("\\", "/"))
            dirty.add(path_part)
            if (status_code[0] in ("R", "C") or status_code[1] in ("R", "C")) and (
                idx + 1 < len(tokens)
            ):
                orig = posixpath.normpath(tokens[idx + 1].replace("\\", "/"))
                dirty.add(orig)
                idx += 1
        idx += 1
    return dirty


def _run_git(
    cwd: Path,
    *args: str,
    input_text: str | None = None,
    env: dict[str, str] | None = None,
    error_context: str,
) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        input=input_text.encode("utf-8") if input_text is not None else None,
        env=env,
        capture_output=True,
        check=False,
    )
    stdout = proc.stdout.decode("utf-8", errors="replace")
    stderr = proc.stderr.decode("utf-8", errors="replace")
    if proc.returncode != 0:
        detail = stderr.strip() or stdout.strip() or f"exit code {proc.returncode}"
        raise RuntimeError(redact_url_credentials(f"{error_context}: {detail}"))
    return stdout.strip()


def _resolve_base_branch(
    prod_workspace: Path,
    *,
    remote: str,
    configured_base: str | None,
) -> str:
    if configured_base is not None:
        return configured_base

    ls_heads = _run_git(
        prod_workspace,
        "ls-remote",
        "--heads",
        remote,
        error_context=f"Failed to list heads on remote {remote!r}",
    )
    remote_heads: set[str] = set()
    for line in ls_heads.splitlines():
        parts = line.split("\t", 1)
        if len(parts) == 2 and parts[1].startswith("refs/heads/"):
            remote_heads.add(parts[1].removeprefix("refs/heads/").strip())
    if not remote_heads:
        raise ValueError(
            f"Remote {remote!r} has no head branches; set promotion.base_branch explicitly."
        )

    sym_local = subprocess.run(
        [
            "git",
            "-C",
            str(prod_workspace),
            "symbolic-ref",
            "--quiet",
            "--short",
            f"refs/remotes/{remote}/HEAD",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if sym_local.returncode == 0:
        cand = sym_local.stdout.strip().removeprefix(f"{remote}/")
        if cand in remote_heads:
            return cand

    sym_remote = subprocess.run(
        ["git", "-C", str(prod_workspace), "ls-remote", "--symref", remote, "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if sym_remote.returncode == 0:
        for line in sym_remote.stdout.splitlines():
            if line.startswith("ref: refs/heads/") and line.endswith("\tHEAD"):
                cand = line.split("\t", 1)[0].removeprefix("ref: refs/heads/").strip()
                if cand in remote_heads:
                    return cand

    cur_branch = subprocess.run(
        ["git", "-C", str(prod_workspace), "symbolic-ref", "--quiet", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if cur_branch.returncode == 0:
        cand = cur_branch.stdout.strip()
        if cand in remote_heads:
            return cand

    for default_cand in ("main", "master"):
        if default_cand in remote_heads:
            return default_cand

    if len(remote_heads) == 1:
        return next(iter(remote_heads))

    raise ValueError(
        f"Could not resolve base branch for remote {remote!r}; "
        "set promotion.base_branch in dataops-harness.yaml."
    )


class PromotionService:
    """Handle HiTL approval Promotion to production and bounded Rejection resume."""

    def __init__(
        self,
        prod_workspace: Path,
        runs_dir: Path,
        *,
        policies: PoliciesConfig | None = None,
        lineage_adapter: LineageAdapterBase | None = None,
        spark_runner: SparkJobRunner | None = None,
        dbt_executor: DbtExecutor | None = None,
        project: ResolvedProject | None = None,
        shadow_backend: ShadowBackend | None = None,
        pr_client: PullRequestClient | None = None,
        promotion_strategy: PromotionStrategy | None = None,
    ) -> None:
        self.prod_workspace = prod_workspace.resolve()
        self.runs_dir = runs_dir.resolve()
        self.policies = policies or load_policies()
        self.lineage_adapter = lineage_adapter
        self._custom_spark_runner = spark_runner
        self._custom_dbt_executor = dbt_executor
        self._project = project
        self._shadow_backend = shadow_backend
        self._pr_client = pr_client
        self._promotion_strategy = promotion_strategy

    def _load_approval_packet(self, state: RunState) -> ApprovalPacket:
        raw_packet = state.metadata.get("approval_packet")
        if isinstance(raw_packet, dict):
            return ApprovalPacket.model_validate(raw_packet)
        packet_file = self.runs_dir / state.run_id / "approval_packet.json"
        if packet_file.is_file():
            return ApprovalPacket.model_validate_json(packet_file.read_text(encoding="utf-8"))
        raise ValueError(f"ApprovalPacket not found for Run {state.run_id!r}.")

    def approve(self, run_id: str, *, cleanup_worktree: bool = True) -> PromotionResult:
        """Promote an approved Run patch via local replay or GitHub Pull Request."""
        store = CheckpointStore(self.runs_dir, run_id)
        state = store.load_latest()
        exporter = JsonlTraceExporter(self.runs_dir, run_id)
        trace_id = get_or_create_trace_id(state, exporter=exporter)

        with start_span(
            exporter,
            trace_id=trace_id,
            name="dataops.hitl.promote",
            kind="INTERNAL",
            attributes={
                "run_id": run_id,
                "status": state.status,
                "rejection_count": state.rejection_count,
                "dbt_run_ok": False,
                "dbt_test_ok": False,
            },
        ) as promote_span:
            try:
                result = self._execute_approve(
                    run_id, store, state, cleanup_worktree=cleanup_worktree, trace_id=trace_id
                )
                attrs: dict[str, Any] = {
                    "status": result.status,
                    "commit_sha": result.commit_sha,
                    "dbt_run_ok": result.dbt_run_ok,
                    "dbt_test_ok": result.dbt_test_ok,
                    "promotion_mode": result.promotion_mode,
                }
                if result.branch_name is not None:
                    attrs["branch_name"] = result.branch_name
                if result.pr_number is not None:
                    attrs["pr_number"] = result.pr_number
                if result.pr_action is not None:
                    attrs["pr_action"] = result.pr_action
                promote_span.update_attributes(attrs)
                return result
            except Exception as exc:
                safe_err = redact_url_credentials(str(exc))
                promote_span.set_attribute("error", safe_err)
                promote_span.set_status("ERROR", safe_err)
                raise

    def _validate_ready_state(
        self,
        run_id: str,
        state: RunState,
    ) -> tuple[ApprovalPacket, str, list[str], list[str], list[str]]:
        if state.status != "AWAITING_APPROVAL":
            raise ValueError(
                f"Run {run_id!r} cannot be approved in status {state.status!r}; "
                "expected 'AWAITING_APPROVAL'."
            )

        packet = self._load_approval_packet(state)
        shadow = packet.shadow_verification
        if not shadow.passed:
            raise ValueError(f"Cannot promote Run {run_id!r}: shadow verification is not green.")
        diff_text = packet.unified_diff
        if not diff_text.strip():
            raise ValueError(f"Cannot promote Run {run_id!r}: unified diff is empty.")

        normalized_diff = diff_text if diff_text.endswith("\n") else diff_text + "\n"
        patch_paths = _validate_lexical_patch_paths(extract_raw_patch_paths(normalized_diff))
        normalized_diff = normalize_unified_diff_headers(normalized_diff)
        normalized_paths = _validate_lexical_patch_paths(extract_raw_patch_paths(normalized_diff))
        if set(normalized_paths) != set(patch_paths):
            raise PermissionError(
                "Patch target paths changed unexpectedly during diff header normalization."
            )
        validated_shadow_files = (
            _validate_lexical_patch_paths(shadow.changed_files)
            if shadow.changed_files
            else []
        )
        changed_files = validated_shadow_files or list(patch_paths)
        all_patch_paths = list(dict.fromkeys([*changed_files, *patch_paths]))
        return packet, normalized_diff, patch_paths, changed_files, all_patch_paths

    def _execute_approve(
        self,
        run_id: str,
        store: CheckpointStore,
        state: RunState,
        *,
        cleanup_worktree: bool,
        trace_id: str | None = None,
    ) -> PromotionResult:
        project = self._project or discover_project(self.prod_workspace)
        strategy = resolve_promotion_strategy(
            project,
            self.prod_workspace,
            override_strategy=self._promotion_strategy,
        )
        lock_timeout = project.manifest.promotion.lock_timeout_seconds
        with run_hitl_lock(self.runs_dir, run_id, timeout_seconds=lock_timeout):
            state = store.load_latest()
            if trace_id and not state.metadata.get("trace_id"):
                state.metadata["trace_id"] = trace_id
            self._validate_ready_state(run_id, state)

            if strategy == "github_pr":
                return self._approve_github_pr(
                    run_id=run_id,
                    store=store,
                    state=state,
                    project=project,
                    cleanup_worktree=cleanup_worktree,
                    trace_id=trace_id,
                )

            return self._approve_local_replay(
                run_id=run_id,
                store=store,
                project=project,
                cleanup_worktree=cleanup_worktree,
                trace_id=trace_id,
            )

    def _approve_local_replay(
        self,
        *,
        run_id: str,
        store: CheckpointStore,
        project: ResolvedProject,
        cleanup_worktree: bool,
        trace_id: str | None = None,
    ) -> PromotionResult:
        lineage = self.lineage_adapter or LineageAdapter.from_project(project)
        backend = self._shadow_backend or create_shadow_backend(
            project,
            lineage_adapter=lineage,
            spark_runner=self._custom_spark_runner,
            dbt_executor=self._custom_dbt_executor,
        )
        replay_backend = backend if isinstance(backend, ProductionReplayBackend) else None
        if replay_backend is None:
            raise ValueError(
                f"Shadow backend {backend.backend_name!r} does not support local in-place replay Promotion."
            )

        dbt_rel = project.dbt_project_rel if project.dbt_project_dir is not None else None
        lock_cm = getattr(replay_backend, "production_write_lock", None)
        active_lock = (
            lock_cm()
            if callable(lock_cm)
            else repo_promotion_lock(
                self.prod_workspace,
                timeout_seconds=project.manifest.promotion.lock_timeout_seconds,
            )
        )
        with active_lock:
            state = store.load_latest()
            if trace_id and not state.metadata.get("trace_id"):
                state.metadata["trace_id"] = trace_id
            packet, normalized_diff, _patch_paths, changed_files, all_patch_paths = (
                self._validate_ready_state(run_id, state)
            )
            shadow = packet.shadow_verification

            before_inc_blocks = capture_incremental_blocks(
                self.prod_workspace, changed_files, dbt_project_rel=dbt_rel
            )
            affected = lineage.affected_downstream(changed_files)
            pre_head = subprocess.run(
                ["git", "-C", str(self.prod_workspace), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()

            diff_bytes = normalized_diff.encode("utf-8")
            check_proc = subprocess.run(
                ["git", "-C", str(self.prod_workspace), "apply", "--check", "-"],
                input=diff_bytes,
                capture_output=True,
                check=False,
            )
            if check_proc.returncode != 0:
                check_err = check_proc.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"Production git apply --check failed: {check_err}")

            pre_untracked = _list_untracked_files(self.prod_workspace)
            pre_dirty = _list_dirty_paths(self.prod_workspace)
            newly_created_files = [
                rel
                for rel in dict.fromkeys([*changed_files, *all_patch_paths])
                if not (self.prod_workspace / rel).exists()
                and not (self.prod_workspace / rel).is_symlink()
            ]
            snapshot = replay_backend.snapshot_production(
                run_id, self.runs_dir, affected=affected
            )
            try:
                apply_proc = subprocess.run(
                    ["git", "-C", str(self.prod_workspace), "apply", "-"],
                    input=diff_bytes,
                    capture_output=True,
                    check=False,
                )
                if apply_proc.returncode != 0:
                    apply_err = apply_proc.stderr.decode("utf-8", errors="replace").strip()
                    raise RuntimeError(f"Production git apply failed: {apply_err}")

                newly_dirty = _list_dirty_paths(self.prod_workspace) - pre_dirty
                unexpected_dirty = sorted(newly_dirty - set(all_patch_paths))
                if unexpected_dirty:
                    raise PermissionError(
                        f"Production patch modified unexpected workspace path(s): {unexpected_dirty}"
                    )

                _run_git(
                    self.prod_workspace,
                    "add",
                    "-A",
                    "--",
                    *all_patch_paths,
                    error_context="Production git add failed",
                )
                _verify_staged_checkout_safety(self.prod_workspace, all_patch_paths)

                commit_msg = (
                    f"fix(dataops): resolve {state.incident.incident_id} (run {run_id})"
                )
                commit_proc = subprocess.run(
                    [
                        "git",
                        "-C",
                        str(self.prod_workspace),
                        "-c",
                        "user.name=DataOps-Harness",
                        "-c",
                        "user.email=harness@dataops.local",
                        "commit",
                        "-m",
                        commit_msg,
                    ],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                if commit_proc.returncode != 0:
                    raise RuntimeError(
                        "Production git commit failed: "
                        f"{commit_proc.stderr.strip() or commit_proc.stdout.strip()}"
                    )

                commit_sha = subprocess.run(
                    ["git", "-C", str(self.prod_workspace), "rev-parse", "HEAD"],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout.strip()

                after_inc_blocks = capture_incremental_blocks(
                    self.prod_workspace, changed_files, dbt_project_rel=dbt_rel
                )
                incremental_changed = before_inc_blocks != after_inc_blocks

                exec_res = replay_backend.replay_production(
                    changed_files=changed_files,
                    affected=affected,
                    full_refresh=not incremental_changed,
                    run_id=run_id,
                    runs_dir=self.runs_dir,
                )
                if not exec_res.passed:
                    raise RuntimeError(
                        "Production post-commit verification failed: "
                        + "; ".join(exec_res.failure_reasons or ["backend reported failure"])
                    )
            except Exception:
                subprocess.run(
                    ["git", "-C", str(self.prod_workspace), "reset", "--hard", pre_head],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                new_untracked = _list_untracked_files(self.prod_workspace) - pre_untracked
                newly_created_set = set(newly_created_files)
                for created_rel in dict.fromkeys([*newly_created_files, *sorted(new_untracked)]):
                    created_path = self.prod_workspace / created_rel
                    if created_path.is_file() or created_path.is_symlink():
                        created_path.unlink()
                    elif created_path.is_dir() and created_rel in newly_created_set:
                        shutil.rmtree(created_path)
                    else:
                        continue
                    parent = created_path.parent
                    while parent != self.prod_workspace:
                        try:
                            parent.rmdir()
                        except OSError:
                            break
                        parent = parent.parent
                try:
                    replay_backend.restore_production(snapshot)
                finally:
                    replay_backend.cleanup_snapshot(snapshot)
                raise

            replay_backend.cleanup_snapshot(snapshot)

            result = PromotionResult(
                run_id=run_id,
                status="RESOLVED",
                commit_sha=commit_sha,
                applied_files=changed_files,
                spark_runs=exec_res.spark_runs,
                dbt_run_ok=exec_res.dbt_run_ok,
                dbt_test_ok=exec_res.dbt_test_ok,
                promotion_mode="local_replay",
            )
            state.status = "RESOLVED"
            state.metadata["promotion"] = result.model_dump(mode="json")
            store.append("run_promoted", state, detail={"commit_sha": commit_sha})

            if cleanup_worktree:
                wt_raw = state.metadata.get("worktree_path") or shadow.worktree_path
                if wt_raw:
                    RunWorktreeManager.cleanup(self.prod_workspace, Path(wt_raw))

            return result

    def _approve_github_pr(
        self,
        *,
        run_id: str,
        store: CheckpointStore,
        state: RunState,
        project: ResolvedProject,
        cleanup_worktree: bool,
        trace_id: str | None = None,
    ) -> PromotionResult:
        promo_cfg = project.manifest.promotion
        remote = promo_cfg.remote
        remote_url_proc = subprocess.run(
            ["git", "-C", str(self.prod_workspace), "remote", "get-url", remote],
            capture_output=True,
            text=True,
            check=False,
        )
        if remote_url_proc.returncode != 0:
            detail = remote_url_proc.stderr.strip() or remote_url_proc.stdout.strip()
            raise ValueError(
                redact_url_credentials(
                    f"Git remote {remote!r} is not configured in {self.prod_workspace}: {detail}"
                )
            )
        remote_url = remote_url_proc.stdout.strip()

        repo_slug = promo_cfg.github_repo or parse_github_repo_slug(remote_url)
        if not repo_slug:
            if self._pr_client is None:
                safe_remote_url = redact_url_credentials(remote_url)
                raise ValueError(
                    f"Cannot resolve GitHub 'owner/repo' slug from remote {remote!r} "
                    f"({safe_remote_url!r}); set promotion.github_repo in dataops-harness.yaml."
                )
            repo_slug = self.prod_workspace.name or "local-repo"

        base_branch = _resolve_base_branch(
            self.prod_workspace,
            remote=remote,
            configured_base=promo_cfg.base_branch,
        )
        branch_name = build_incident_branch_name(
            state.incident.incident_id,
            prefix=promo_cfg.branch_prefix,
        )
        if branch_name == base_branch:
            raise ValueError(
                f"Incident branch {branch_name!r} matches base branch {base_branch!r}."
            )
        ref_check = subprocess.run(
            [
                "git",
                "-C",
                str(self.prod_workspace),
                "check-ref-format",
                f"refs/heads/{branch_name}",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if ref_check.returncode != 0:
            raise ValueError(f"Generated invalid promotion branch name: {branch_name!r}")

        client = self._pr_client or GhCliPullRequestClient()

        with repo_promotion_lock(
            self.prod_workspace,
            timeout_seconds=promo_cfg.lock_timeout_seconds,
        ):
            state = store.load_latest()
            if trace_id and not state.metadata.get("trace_id"):
                state.metadata["trace_id"] = trace_id
            packet, normalized_diff, _patch_paths, changed_files, all_patch_paths = (
                self._validate_ready_state(run_id, state)
            )
            shadow = packet.shadow_verification
            commit_msg = f"fix(dataops): resolve {state.incident.incident_id} (run {run_id})"

            _run_git(
                self.prod_workspace,
                "fetch",
                "--no-tags",
                remote,
                f"refs/heads/{base_branch}",
                error_context=f"Failed to fetch base branch {base_branch!r} from {remote!r}",
            )
            base_sha = _run_git(
                self.prod_workspace,
                "rev-parse",
                "FETCH_HEAD",
                error_context="Failed to resolve FETCH_HEAD for base branch",
            )

            ls_remote_out = _run_git(
                self.prod_workspace,
                "ls-remote",
                "--heads",
                remote,
                f"refs/heads/{branch_name}",
                error_context=f"Failed to probe remote branch {branch_name!r} on {remote!r}",
            )
            remote_branch_sha: str | None = None
            remote_tree_sha: str | None = None
            target_ref = f"refs/heads/{branch_name}"
            for line in ls_remote_out.splitlines():
                parts = line.split("\t", 1)
                if len(parts) == 2 and parts[1].strip() == target_ref:
                    remote_branch_sha = parts[0].strip()
                    break

            if remote_branch_sha is not None:
                _run_git(
                    self.prod_workspace,
                    "fetch",
                    "--no-tags",
                    remote,
                    target_ref,
                    error_context=f"Failed to fetch remote branch {branch_name!r}",
                )
                _run_git(
                    self.prod_workspace,
                    "rev-parse",
                    "--verify",
                    f"{remote_branch_sha}^{{commit}}",
                    error_context=f"Failed to verify fetched commit for {branch_name!r}",
                )
                remote_tree_sha = _run_git(
                    self.prod_workspace,
                    "rev-parse",
                    f"{remote_branch_sha}^{{tree}}",
                    error_context=f"Failed to resolve tree for {branch_name!r}",
                )

            promo_wt = (self.runs_dir / run_id / ".promo_worktree").resolve()
            if promo_wt.exists():
                RunWorktreeManager.cleanup(self.prod_workspace, promo_wt)
            promo_wt.parent.mkdir(parents=True, exist_ok=True)
            _run_git(
                self.prod_workspace,
                "worktree",
                "add",
                "--detach",
                str(promo_wt),
                base_sha,
                error_context=f"Failed to create ephemeral promotion worktree at {base_sha}",
            )

            try:
                pre_wt_dirty = _list_dirty_paths(promo_wt)
                _run_git(
                    promo_wt,
                    "apply",
                    "--check",
                    "-",
                    input_text=normalized_diff,
                    error_context="Promotion git apply --check failed",
                )
                _run_git(
                    promo_wt,
                    "apply",
                    "-",
                    input_text=normalized_diff,
                    error_context="Promotion git apply failed",
                )
                wt_newly_dirty = _list_dirty_paths(promo_wt) - pre_wt_dirty
                wt_unexpected = sorted(wt_newly_dirty - set(all_patch_paths))
                if wt_unexpected:
                    raise PermissionError(
                        f"Promotion patch modified unexpected path(s): {wt_unexpected}"
                    )
                _run_git(
                    promo_wt,
                    "add",
                    "-A",
                    "--",
                    *all_patch_paths,
                    error_context="Promotion git add failed",
                )
                _verify_staged_checkout_safety(promo_wt, all_patch_paths)
                _run_git(
                    promo_wt,
                    "-c",
                    "user.name=DataOps-Harness",
                    "-c",
                    "user.email=harness@dataops.local",
                    "commit",
                    "-m",
                    commit_msg,
                    error_context="Promotion git commit failed",
                )
                base_commit_sha = _run_git(
                    promo_wt,
                    "rev-parse",
                    "HEAD",
                    error_context="Failed to resolve promotion commit SHA",
                )
                target_tree_sha = _run_git(
                    promo_wt,
                    "rev-parse",
                    "HEAD^{tree}",
                    error_context="Failed to resolve promotion tree SHA",
                )

                existing_pr = client.find_open_pr(
                    repo_slug=repo_slug,
                    head_branch=branch_name,
                    base_branch=base_branch,
                )
                pushed_sha = self._push_idempotent_branch(
                    promo_wt=promo_wt,
                    remote=remote,
                    branch_name=branch_name,
                    base_sha=base_sha,
                    base_commit_sha=base_commit_sha,
                    target_tree_sha=target_tree_sha,
                    remote_branch_sha=remote_branch_sha,
                    remote_tree_sha=remote_tree_sha,
                    commit_msg=commit_msg,
                    has_open_pr=(existing_pr is not None),
                    all_patch_paths=all_patch_paths,
                )
            finally:
                RunWorktreeManager.cleanup(self.prod_workspace, promo_wt)

            title = render_promotion_pr_title(state, packet)
            if existing_pr is not None:
                body = render_promotion_pr_body(
                    state,
                    packet,
                    commit_sha=pushed_sha,
                    branch_name=branch_name,
                    base_branch=base_branch,
                    prior_body=existing_pr.body,
                )
                pr_record = client.update_pr(
                    repo_slug=repo_slug,
                    pr_number=existing_pr.number,
                    title=title,
                    body=body,
                )
                pr_action: Literal["created", "updated"] = "updated"
            else:
                body = render_promotion_pr_body(
                    state,
                    packet,
                    commit_sha=pushed_sha,
                    branch_name=branch_name,
                    base_branch=base_branch,
                    prior_body=None,
                )
                pr_record = client.create_pr(
                    repo_slug=repo_slug,
                    head_branch=branch_name,
                    base_branch=base_branch,
                    title=title,
                    body=body,
                    draft=promo_cfg.draft,
                    labels=promo_cfg.labels,
                )
                pr_action = "created"

            result = PromotionResult(
                run_id=run_id,
                status="RESOLVED",
                commit_sha=pushed_sha,
                applied_files=changed_files,
                promotion_mode="github_pr",
                branch_name=branch_name,
                base_branch=base_branch,
                pr_number=pr_record.number,
                pr_url=pr_record.url,
                pr_action=pr_action,
            )
            state.status = "RESOLVED"
            state.metadata["promotion"] = result.model_dump(mode="json")
            store.append(
                "run_promoted",
                state,
                detail={
                    "commit_sha": pushed_sha,
                    "promotion_mode": "github_pr",
                    "branch_name": branch_name,
                    "base_branch": base_branch,
                    "pr_number": pr_record.number,
                    "pr_url": pr_record.url,
                    "pr_action": pr_action,
                },
            )

            if cleanup_worktree:
                wt_raw = state.metadata.get("worktree_path") or shadow.worktree_path
                if wt_raw:
                    RunWorktreeManager.cleanup(self.prod_workspace, Path(wt_raw))

            return result

    @staticmethod
    def _push_idempotent_branch(
        *,
        promo_wt: Path,
        remote: str,
        branch_name: str,
        base_sha: str,
        base_commit_sha: str,
        target_tree_sha: str,
        remote_branch_sha: str | None,
        remote_tree_sha: str | None,
        commit_msg: str,
        has_open_pr: bool,
        all_patch_paths: Sequence[str],
    ) -> str:
        target_ref = f"refs/heads/{branch_name}"
        if remote_branch_sha is None:
            _run_git(
                promo_wt,
                "push",
                remote,
                f"{base_commit_sha}:{target_ref}",
                error_context=f"Failed to push new branch {branch_name!r} to {remote!r}",
            )
            return base_commit_sha

        is_ancestor_proc = subprocess.run(
            ["git", "-C", str(promo_wt), "merge-base", "--is-ancestor", base_sha, remote_branch_sha],
            capture_output=True,
            text=True,
            check=False,
        )
        is_base_ancestor = is_ancestor_proc.returncode == 0
        if has_open_pr:
            log_out = _run_git(
                promo_wt,
                "log",
                "--format=%H\t%ce",
                f"{base_sha}..{remote_branch_sha}",
                error_context=f"Failed to inspect commit history for {branch_name!r}",
            )
            human_commits: list[str] = []
            for raw_line in log_out.splitlines():
                if not raw_line.strip():
                    continue
                c_sha, _sep, c_email = raw_line.partition("\t")
                if c_sha.strip() and c_email.strip().lower() != "harness@dataops.local":
                    human_commits.append(c_sha.strip())

            if human_commits:
                if all_patch_paths:
                    diff_same = subprocess.run(
                        [
                            "git",
                            "-C",
                            str(promo_wt),
                            "diff",
                            "--quiet",
                            base_commit_sha,
                            remote_branch_sha,
                            "--",
                            *all_patch_paths,
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if diff_same.returncode == 0:
                        return remote_branch_sha
                    if diff_same.returncode not in (0, 1):
                        raise RuntimeError(
                            redact_url_credentials(
                                f"Failed to compare PR changes on {branch_name!r}: "
                                f"{diff_same.stderr.strip()}"
                            )
                        )

                human_touched_paths: set[str] = set()
                for h_sha in human_commits:
                    tree_proc = subprocess.run(
                        [
                            "git",
                            "-C",
                            str(promo_wt),
                            "diff-tree",
                            "--no-commit-id",
                            "--name-only",
                            "-r",
                            "-m",
                            "--first-parent",
                            "-z",
                            h_sha,
                        ],
                        capture_output=True,
                        check=False,
                    )
                    if tree_proc.returncode != 0:
                        err = tree_proc.stderr.decode("utf-8", errors="replace").strip()
                        raise RuntimeError(
                            redact_url_credentials(
                                f"Failed to inspect human commit {h_sha} on {branch_name!r}: {err}"
                            )
                        )
                    for tok in tree_proc.stdout.split(b"\0"):
                        if tok:
                            human_touched_paths.add(
                                posixpath.normpath(
                                    tok.decode("utf-8", errors="replace").replace("\\", "/")
                                )
                            )

                overlap = sorted(set(all_patch_paths) & human_touched_paths)
                if overlap:
                    raise RuntimeError(
                        f"Refusing to overwrite human commit(s) on open PR branch "
                        f"{branch_name!r} touching {overlap}"
                    )

                _run_git(
                    promo_wt,
                    "checkout",
                    "--force",
                    "--detach",
                    remote_branch_sha,
                    error_context=f"Failed to check out PR head {remote_branch_sha}",
                )
                for rel in all_patch_paths:
                    exists_in_base = subprocess.run(
                        [
                            "git",
                            "-C",
                            str(promo_wt),
                            "cat-file",
                            "-e",
                            f"{base_commit_sha}:{rel}",
                        ],
                        capture_output=True,
                        check=False,
                    )
                    if exists_in_base.returncode == 0:
                        _run_git(
                            promo_wt,
                            "checkout",
                            base_commit_sha,
                            "--",
                            rel,
                            error_context=f"Failed to stage updated file {rel!r} onto PR branch",
                        )
                    else:
                        _run_git(
                            promo_wt,
                            "rm",
                            "-f",
                            "--ignore-unmatch",
                            "--",
                            rel,
                            error_context=f"Failed to remove deleted file {rel!r} from PR branch",
                        )
                _verify_staged_checkout_safety(promo_wt, all_patch_paths)
                _run_git(
                    promo_wt,
                    "-c",
                    "user.name=DataOps-Harness",
                    "-c",
                    "user.email=harness@dataops.local",
                    "commit",
                    "-m",
                    commit_msg,
                    error_context=f"Failed to commit update onto PR branch {branch_name!r}",
                )
                ff_sha = _run_git(
                    promo_wt,
                    "rev-parse",
                    "HEAD",
                    error_context=f"Failed to resolve updated commit SHA on {branch_name!r}",
                )
                _run_git(
                    promo_wt,
                    "push",
                    remote,
                    f"{ff_sha}:{target_ref}",
                    error_context=f"Failed to push fast-forward update to {branch_name!r}",
                )
                return ff_sha

            if is_base_ancestor:
                if target_tree_sha == remote_tree_sha:
                    return remote_branch_sha
                commit_env = os.environ.copy()
                commit_env["GIT_AUTHOR_NAME"] = "DataOps-Harness"
                commit_env["GIT_AUTHOR_EMAIL"] = "harness@dataops.local"
                commit_env["GIT_COMMITTER_NAME"] = "DataOps-Harness"
                commit_env["GIT_COMMITTER_EMAIL"] = "harness@dataops.local"
                ff_sha = _run_git(
                    promo_wt,
                    "commit-tree",
                    target_tree_sha,
                    "-p",
                    remote_branch_sha,
                    "-m",
                    commit_msg,
                    env=commit_env,
                    error_context=f"Failed to create fast-forward commit on {branch_name!r}",
                )
                _run_git(
                    promo_wt,
                    "push",
                    remote,
                    f"{ff_sha}:{target_ref}",
                    error_context=f"Failed to push fast-forward update to {branch_name!r}",
                )
                return ff_sha

        if not has_open_pr and target_tree_sha == remote_tree_sha:
            rev_list = _run_git(
                promo_wt,
                "rev-list",
                "--parents",
                "-n",
                "1",
                remote_branch_sha,
                error_context=f"Failed to inspect parent commits for {branch_name!r}",
            )
            tokens = rev_list.split()
            if tokens[1:] == [base_sha]:
                return remote_branch_sha

        _run_git(
            promo_wt,
            "push",
            f"--force-with-lease={target_ref}:{remote_branch_sha}",
            remote,
            f"{base_commit_sha}:{target_ref}",
            error_context=f"Failed to force-with-lease update {branch_name!r}",
        )
        return base_commit_sha

    def reject(
        self,
        run_id: str,
        reason: str,
        *,
        loop: HarnessLoop | None = None,
    ) -> RunState:
        """Record a reviewer rejection, grant +8 turns (max 2), and optionally resume loop."""
        cleaned_reason = reason.strip()
        if not cleaned_reason:
            raise ValueError("Rejection reason must not be empty.")

        store = CheckpointStore(self.runs_dir, run_id)
        state = store.load_latest()
        exporter = JsonlTraceExporter(self.runs_dir, run_id)
        trace_id = get_or_create_trace_id(state, exporter=exporter)

        with start_span(
            exporter,
            trace_id=trace_id,
            name="dataops.hitl.reject",
            kind="INTERNAL",
            attributes={
                "run_id": run_id,
                "status": state.status,
                "rejection_count": state.rejection_count,
                "reason": cleaned_reason,
            },
        ) as reject_span:
            try:
                updated = self._execute_reject(
                    run_id, cleaned_reason, store, state, loop=loop
                )
                reject_span.update_attributes(
                    {
                        "status": updated.status,
                        "rejection_count": updated.rejection_count,
                        "reason": cleaned_reason,
                    }
                )
                return updated
            except Exception as exc:
                reject_span.set_attribute("error", str(exc))
                reject_span.set_status("ERROR", str(exc))
                raise

    def _execute_reject(
        self,
        run_id: str,
        cleaned_reason: str,
        store: CheckpointStore,
        state: RunState,
        *,
        loop: HarnessLoop | None,
    ) -> RunState:
        project = self._project or discover_project(self.prod_workspace)
        lock_timeout = project.manifest.promotion.lock_timeout_seconds
        initial_trace_id = str(state.metadata.get("trace_id") or "")
        limits = self.policies.limits
        ext = limits.rejection_turn_extension
        feedback = ""

        with run_hitl_lock(self.runs_dir, run_id, timeout_seconds=lock_timeout):
            state = store.load_latest()
            if initial_trace_id and not state.metadata.get("trace_id"):
                state.metadata["trace_id"] = initial_trace_id
            if state.status != "AWAITING_APPROVAL":
                raise ValueError(
                    f"Run {run_id!r} cannot be rejected in status {state.status!r}; "
                    "expected 'AWAITING_APPROVAL'."
                )

            if state.rejection_count >= limits.max_rejections:
                raise ValueError(
                    f"Run {run_id!r} reached max rejections ({limits.max_rejections})."
                )

            state.rejection_count += 1
            rejections = state.metadata.setdefault("rejections", [])
            rejections.append(
                {
                    "attempt": state.rejection_count,
                    "reason": cleaned_reason,
                    "ts": datetime.now(UTC).isoformat(),
                }
            )

            feedback = (
                f"[HiTL REJECTION {state.rejection_count}/{limits.max_rejections}] "
                f"Reviewer rejected proposed fix: {cleaned_reason}\n"
                f"Granted +{ext} extra turns; revise your investigation and shadow patch cleanly."
            )

            state.status = "RUNNING"
            if loop is not None:
                store.append(
                    "hitl_rejected",
                    state,
                    detail={"attempt": state.rejection_count, "reason": cleaned_reason},
                )
            else:
                state.max_turns += ext
                state.messages.append(Message(role="user", content=feedback))
                store.append(
                    "hitl_rejected",
                    state,
                    detail={
                        "attempt": state.rejection_count,
                        "reason": cleaned_reason,
                        "extra_turns": ext,
                    },
                )

        if loop is not None:
            return loop.resume(
                run_id,
                extra_message=feedback,
                extra_turns=ext,
                is_rejection_extension=True,
            )
        return state
