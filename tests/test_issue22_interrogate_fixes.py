from __future__ import annotations

import json
import os
import subprocess
import threading
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from src.adapters.base import (
    AffectedSubgraph,
    LineageAdapterBase,
    LineageEdge,
    LineageNode,
    LineageSubgraph,
)
from src.adapters.github_pr import (
    GITHUB_PR_BODY_MAX_CHARS,
    GhCliPullRequestClient,
    PullRequestRecord,
    build_incident_branch_name,
    redact_url_credentials,
    render_promotion_pr_body,
)
from src.adapters.shadow_backend import ProductionSnapshot, ShadowExecutionResult
from src.cli import main as cli_main
from src.core.aggregator import AggregatedIncident, AlertStormAggregator, RawAlert
from src.core.context import CheckpointStore, IncidentInput, RunState, ToolCall, UserContext
from src.core.policy import load_policies
from src.core.project import ManifestPromotionConfig
from src.core.promotion import PromotionService
from src.core.rca import ApprovalPacket, RcaReport, ShadowVerificationResult
from src.core.runner import RunRuntimeConfig, runtime_file_path
from src.core.worktree import RunWorktreeManager, extract_raw_patch_paths
from src.hooks.base import HookPipeline
from src.hooks.policy_rbac import PolicyRbacHook
from src.tools.registry import ToolRegistry


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


class _InMemoryPRClient:
    def __init__(self, on_create: Callable[[], None] | None = None) -> None:
        self.prs: list[PullRequestRecord] = []
        self.on_create = on_create

    def find_open_pr(
        self,
        *,
        repo_slug: str,
        head_branch: str,
        base_branch: str,
    ) -> PullRequestRecord | None:
        del repo_slug
        matches = [
            pr
            for pr in self.prs
            if pr.head_branch == head_branch
            and pr.base_branch == base_branch
            and pr.state == "OPEN"
        ]
        return min(matches, key=lambda pr: pr.number) if matches else None

    def create_pr(
        self,
        *,
        repo_slug: str,
        head_branch: str,
        base_branch: str,
        title: str,
        body: str,
        draft: bool = False,
        labels: list[str] | tuple[str, ...] = (),
    ) -> PullRequestRecord:
        del draft, labels
        if self.on_create is not None:
            self.on_create()
        rec = PullRequestRecord(
            number=len(self.prs) + 1,
            url=f"https://github.com/{repo_slug}/pull/{len(self.prs) + 1}",
            title=title,
            body=body,
            head_branch=head_branch,
            base_branch=base_branch,
            state="OPEN",
        )
        self.prs.append(rec)
        return rec

    def update_pr(
        self,
        *,
        repo_slug: str,
        pr_number: int,
        title: str,
        body: str,
    ) -> PullRequestRecord:
        del repo_slug
        for idx, pr in enumerate(self.prs):
            if pr.number == pr_number:
                updated = pr.model_copy(update={"title": title, "body": body})
                self.prs[idx] = updated
                return updated
        raise RuntimeError(f"PR #{pr_number} not found")


class _FakeReplayBackend:
    backend_name = "duckdb"

    def __init__(self, *, passed: bool = True) -> None:
        self.passed = passed

    def snapshot_production(self, run_id: str, runs_dir: Path, *, affected: Any) -> ProductionSnapshot:
        del affected
        return ProductionSnapshot(run_id=run_id, backend_name="duckdb")

    def replay_production(
        self,
        *,
        changed_files: list[str],
        affected: Any,
        full_refresh: bool = True,
        run_id: str,
        runs_dir: Path,
    ) -> ShadowExecutionResult:
        del changed_files, affected, full_refresh, run_id, runs_dir
        return ShadowExecutionResult(
            dbt_run_ok=self.passed,
            dbt_test_ok=self.passed,
            failure_reasons=[] if self.passed else ["simulated replay failure"],
        )

    def restore_production(self, snapshot: ProductionSnapshot) -> None:
        del snapshot

    def cleanup_snapshot(self, snapshot: ProductionSnapshot) -> None:
        del snapshot


class _TinyLineage(LineageAdapterBase):
    def query_lineage(
        self,
        table_name: str,
        direction: str = "both",
        depth: int = 3,
    ) -> LineageSubgraph:
        all_nodes = {
            "stg_orders": LineageNode(
                name="stg_orders",
                layer="silver",
                engine="dbt",
                upstream=[],
                downstream=["fct_orders", "mart_ltv"],
            ),
            "fct_orders": LineageNode(
                name="fct_orders",
                layer="mart",
                engine="dbt",
                upstream=["stg_orders"],
                downstream=[],
            ),
            "mart_ltv": LineageNode(
                name="mart_ltv",
                layer="mart",
                engine="dbt",
                upstream=["stg_orders"],
                downstream=[],
            ),
        }
        edges = [
            LineageEdge(source="stg_orders", target="fct_orders", engine="dbt"),
            LineageEdge(source="stg_orders", target="mart_ltv", engine="dbt"),
        ]
        if table_name == "fct_orders":
            keep = {"stg_orders", "fct_orders"} if direction != "downstream" else {"fct_orders"}
        elif table_name == "mart_ltv":
            keep = {"stg_orders", "mart_ltv"} if direction != "downstream" else {"mart_ltv"}
        else:
            keep = {"stg_orders", "fct_orders", "mart_ltv"} if direction != "upstream" else {"stg_orders"}
        return LineageSubgraph(
            root=table_name,
            direction=direction,  # type: ignore[arg-type]
            depth=depth,
            nodes={k: v for k, v in all_nodes.items() if k in keep},
            edges=[e for e in edges if e.source in keep and e.target in keep],
        )

    def shared_ancestors(self, table_names: list[str]) -> list[str]:
        if set(table_names) <= {"fct_orders", "mart_ltv"}:
            return ["stg_orders"]
        return []

    def lowest_common_ancestors(self, table_names: list[str]) -> list[str]:
        return self.shared_ancestors(table_names)

    def affected_downstream(self, changed_paths: list[str]) -> AffectedSubgraph:
        return AffectedSubgraph(
            changed_paths=changed_paths,
            spark_jobs=[],
            dbt_models=[],
            affected_assets=[],
        )


def _init_repo(
    base: Path,
    name: str = "repo",
    *,
    with_bare: bool = True,
    manifest_yaml: str | None = None,
) -> tuple[Path, Path | None]:
    bare: Path | None = None
    if with_bare:
        bare = base / f"{name}.git"
        subprocess.run(
            ["git", "init", "--bare", "-b", "main", str(bare)],
            check=True,
            capture_output=True,
        )
    repo = base / name
    (repo / "models" / "marts").mkdir(parents=True)
    (repo / "models" / "marts" / "fct_orders.sql").write_text(
        "SELECT 1 AS order_id, 10.0 * 2.0 AS amount_usd\n",
        encoding="utf-8",
    )
    if manifest_yaml is not None:
        (repo / "dataops-harness.yaml").write_text(manifest_yaml, encoding="utf-8")
    elif with_bare:
        (repo / "dataops-harness.yaml").write_text(
            "version: 1\npromotion:\n  strategy: github_pr\n  github_repo: acme/test\n",
            encoding="utf-8",
        )
    else:
        (repo / "dataops-harness.yaml").write_text(
            "version: 1\npromotion:\n  strategy: local_replay\nshadow:\n  backend: duckdb\n",
            encoding="utf-8",
        )
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    _git(repo, "config", "user.name", "Tester")
    _git(repo, "config", "user.email", "tester@example.com")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial commit")
    if bare is not None:
        _git(repo, "remote", "add", "origin", str(bare))
        _git(repo, "push", "-u", "origin", "main")
        _git(repo, "remote", "set-head", "origin", "main")
    return repo, bare


def _record_awaiting(
    runs_dir: Path,
    run_id: str,
    incident_id: str,
    diff: str,
    changed_files: list[str],
    *,
    alerts: list[dict[str, Any]] | None = None,
    evidence: list[str] | None = None,
    workspace: Path | None = None,
) -> RunState:
    pkt = ApprovalPacket(
        run_id=run_id,
        incident_id=incident_id,
        rca_report=RcaReport(
            incident_id=incident_id,
            root_cause_summary="Root cause summary for interrogate regression test",
            affected_assets=["fct_orders"],
            evidence=evidence or ["reconciliation failed"],
            engine="dbt",
            proposed_fix_summary="Fix model query",
            patched_files=changed_files,
            confidence="high",
        ),
        unified_diff=diff,
        shadow_verification=ShadowVerificationResult(
            passed=True,
            run_id=run_id,
            worktree_path="",
            backend_name="duckdb",
            changed_files=changed_files,
            affected_dbt_models=["fct_orders"],
            dbt_run_ok=True,
            dbt_test_ok=True,
        ),
    )
    st = RunState(
        run_id=run_id,
        incident=IncidentInput(
            incident_id=incident_id,
            title=f"Incident {incident_id}",
            summary="Summary",
            alerts=alerts or [],
            affected_assets=["fct_orders"],
        ),
        user_context=UserContext(role="de", resolution_mode="fix"),
        status="AWAITING_APPROVAL",
        patched_files=changed_files,
        metadata={"approval_packet": pkt.model_dump(mode="json")},
    )
    CheckpointStore(runs_dir, run_id).append("hitl_requested", st)
    if workspace is not None:
        runtime_file_path(runs_dir, run_id).write_text(
            RunRuntimeConfig(
                workspace=workspace,
                runs_dir=runs_dir,
                resolution_mode="fix",
            )
            .resolved()
            .model_dump_json(indent=2),
            encoding="utf-8",
        )
    return st


def test_f1a_quoted_non_ab_p1_prefix_blocked_by_rbac_and_symlink_guard(tmp_path: Path) -> None:
    """F1A: Quoted non-a/b -p1 headers cannot bypass PolicyRbacHook or symlink protections."""
    ws = tmp_path / "ws_rbac"
    (ws / "spark_jobs").mkdir(parents=True)
    (ws / "dbt_project" / "models" / "marts").mkdir(parents=True)
    fct = ws / "dbt_project" / "models" / "marts" / "fct.sql"
    fct.write_text("SELECT 1\n", encoding="utf-8")
    (ws / "spark_jobs" / "job.py").write_text("print(1)\n", encoding="utf-8")
    os.symlink("dbt_project/models/marts/fct.sql", ws / "tracked_sym")
    subprocess.run(["git", "init", "-b", "main"], cwd=ws, check=True, capture_output=True)
    _git(ws, "config", "user.name", "Tester")
    _git(ws, "config", "user.email", "tester@example.com")
    _git(ws, "add", ".")
    _git(ws, "commit", "-m", "init")

    policies = load_policies()
    hooks = HookPipeline(pre_tool_hooks=[PolicyRbacHook(policies=policies, workspace_dir=ws)])
    reg = ToolRegistry(workspace_dir=ws)
    sre_state = RunState(
        run_id="r-sre",
        incident=IncidentInput(incident_id="INC-RBAC", title="T", summary="S"),
        user_context=UserContext(role="sre", resolution_mode="fix"),
    )
    bypass_patch = (
        '--- "spark_jobs/dbt_project/models/marts/fct.sql"\n'
        '+++ "spark_jobs/dbt_project/models/marts/fct.sql"\n'
        "@@ -1 +1 @@\n"
        "-SELECT 1\n"
        "+SELECT 999\n"
        '--- "spark_jobs/tracked_sym"\n'
        '+++ "spark_jobs/tracked_sym"\n'
        "@@ -1 +1 @@\n"
        "-dbt_project/models/marts/fct.sql\n"
        "\\ No newline at end of file\n"
        "+/etc/passwd\n"
        "\\ No newline at end of file\n"
    )
    tc = ToolCall(id="c1", name="apply_patch", arguments={"patch": bypass_patch})
    dec, eff_tc = hooks.run_pre_tool(sre_state, tc)
    res = reg.execute(eff_tc) if dec.action == "allow" else None

    assert dec.action == "deny" or (res is not None and res.is_error)
    assert fct.read_text(encoding="utf-8") == "SELECT 1\n"
    assert os.readlink(ws / "tracked_sym") == "dbt_project/models/marts/fct.sql"

    # Direct symlink retargeting without explicit mode 120000 header must also be blocked.
    direct_sym_patch = (
        "--- a/tracked_sym\n"
        "+++ b/tracked_sym\n"
        "@@ -1 +1 @@\n"
        "-dbt_project/models/marts/fct.sql\n"
        "\\ No newline at end of file\n"
        "+/etc/passwd\n"
        "\\ No newline at end of file\n"
    )
    direct_res = reg.execute(
        ToolCall(id="c2", name="apply_patch", arguments={"patch": direct_sym_patch})
    )
    assert direct_res.is_error is True
    assert direct_res.blocked is True
    assert os.readlink(ws / "tracked_sym") == "dbt_project/models/marts/fct.sql"


def test_f1b_local_replay_decoy_file_cannot_bypass_symlink_guard(tmp_path: Path) -> None:
    """F1B: Non-a/b -p1 prefix targeting tracked symlink via decoy path fails without mutation."""
    repo, _ = _init_repo(tmp_path, "repo_sym", with_bare=False)
    (repo / "models" / "tracked_sym").write_text("decoy\n", encoding="utf-8")
    os.symlink("models/marts/fct_orders.sql", repo / "tracked_sym")
    _git(repo, "add", "models/tracked_sym", "tracked_sym")
    _git(repo, "commit", "-m", "add decoy and symlink")

    runs_dir = tmp_path / "runs_sym"
    sym_diff = (
        "--- a/models/marts/fct_orders.sql\n"
        "+++ b/models/marts/fct_orders.sql\n"
        "@@ -1 +1 @@\n"
        "-SELECT 1 AS order_id, 10.0 * 2.0 AS amount_usd\n"
        "+SELECT 1 AS order_id, 10.0 AS amount_usd\n"
        "--- models/tracked_sym\n"
        "+++ models/tracked_sym\n"
        "@@ -1 +1 @@\n"
        "-models/marts/fct_orders.sql\n"
        "\\ No newline at end of file\n"
        "+/etc/passwd\n"
        "\\ No newline at end of file\n"
    )
    _record_awaiting(
        runs_dir,
        "r-sym",
        "inc-sym",
        sym_diff,
        ["models/marts/fct_orders.sql"],
        workspace=repo,
    )
    svc = PromotionService(repo, runs_dir, shadow_backend=_FakeReplayBackend())  # type: ignore[arg-type]
    with pytest.raises((PermissionError, RuntimeError, ValueError)):
        svc.approve("r-sym")

    assert os.readlink(repo / "tracked_sym") == "models/marts/fct_orders.sql"
    assert _git(repo, "status", "--porcelain") == ""


def test_f1c_local_replay_rollback_cli_error_and_noprefix_github_pr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """F1C: Rollback cleans prefixed untracked files, CLI handles SubprocessError, --no-prefix PR works."""
    repo_lr, _ = _init_repo(tmp_path, "repo_lr", with_bare=False)
    runs_lr = tmp_path / "runs_lr"
    leak_diff = (
        "--- a/models/marts/fct_orders.sql\n"
        "+++ b/models/marts/fct_orders.sql\n"
        "@@ -1 +1 @@\n"
        "-SELECT 1 AS order_id, 10.0 * 2.0 AS amount_usd\n"
        "+SELECT 1 AS order_id, 10.0 AS amount_usd\n"
        "--- /dev/null\n"
        "+++ y/models/leaked_untracked.sql\n"
        "@@ -0,0 +1 @@\n"
        "+SELECT 'leaked'\n"
    )
    _record_awaiting(
        runs_lr,
        "r-leak",
        "inc-leak",
        leak_diff,
        ["models/marts/fct_orders.sql"],
        workspace=repo_lr,
    )
    svc_lr = PromotionService(
        repo_lr, runs_lr, shadow_backend=_FakeReplayBackend(passed=False)  # type: ignore[arg-type]
    )
    with pytest.raises((RuntimeError, PermissionError, ValueError, subprocess.CalledProcessError)):
        svc_lr.approve("r-leak")

    assert not (repo_lr / "models" / "leaked_untracked.sql").exists()
    assert not (repo_lr / "y" / "models" / "leaked_untracked.sql").exists()
    assert _git(repo_lr, "status", "--porcelain") == ""

    # CLI must catch SubprocessError cleanly and return 1 (and redact URL credentials).
    repo_cli, _ = _init_repo(tmp_path, "repo_cli", with_bare=False)
    runs_cli = tmp_path / "runs_cli"
    _record_awaiting(
        runs_cli,
        "r-cli",
        "inc-cli",
        leak_diff,
        ["models/marts/fct_orders.sql"],
        workspace=repo_cli,
    )
    assert cli_main(["resume", "r-cli", "--approve", "--runs-dir", str(runs_cli)]) == 1
    _ = capsys.readouterr()

    def _boom_approve(self: PromotionService, run_id: str, *, cleanup_worktree: bool = True) -> Any:
        del self, run_id, cleanup_worktree
        raise subprocess.CalledProcessError(
            128,
            ["git", "push"],
            stderr="fatal: auth failed for https://alice:ghp_SECRET123@github.com/acme/repo.git",
        )

    monkeypatch.setattr(PromotionService, "approve", _boom_approve)
    assert cli_main(["resume", "r-cli", "--approve", "--runs-dir", str(runs_cli)]) == 1
    captured = capsys.readouterr()
    assert "ghp_SECRET123" not in captured.err

    # Undo monkeypatch before running github_pr --no-prefix check.
    monkeypatch.undo()
    repo_np, bare_np = _init_repo(tmp_path, "repo_np", with_bare=True)
    runs_np = tmp_path / "runs_np"
    no_prefix_diff = (
        "diff --git models/marts/fct_orders.sql models/marts/fct_orders.sql\n"
        "--- models/marts/fct_orders.sql\n"
        "+++ models/marts/fct_orders.sql\n"
        "@@ -1 +1 @@\n"
        "-SELECT 1 AS order_id, 10.0 * 2.0 AS amount_usd\n"
        "+SELECT 1 AS order_id, 10.0 AS amount_usd\n"
    )
    _record_awaiting(runs_np, "r-np", "inc-noprefix", no_prefix_diff, ["models/marts/fct_orders.sql"])
    client_np = _InMemoryPRClient()
    res_np = PromotionService(repo_np, runs_np, pr_client=client_np).approve("r-np")  # type: ignore[arg-type]
    assert res_np.status == "RESOLVED"
    assert res_np.pr_action == "created"
    assert bare_np is not None
    pushed_sql = _git(bare_np, "show", "refs/heads/dataops-harness/inc-noprefix:models/marts/fct_orders.sql")
    assert pushed_sql.strip() == "SELECT 1 AS order_id, 10.0 AS amount_usd"


def test_f2_concurrent_approve_and_reject_serialize_exclusively(tmp_path: Path) -> None:
    """F2: approve() and reject() serialize under run_hitl_lock without status corruption."""
    diff = (
        "--- a/models/marts/fct_orders.sql\n"
        "+++ b/models/marts/fct_orders.sql\n"
        "@@ -1 +1 @@\n"
        "-SELECT 1 AS order_id, 10.0 * 2.0 AS amount_usd\n"
        "+SELECT 1 AS order_id, 10.0 AS amount_usd\n"
    )

    # F2A-1: Sync reject triggered inside create_pr on the same thread must raise ValueError.
    repo1, _ = _init_repo(tmp_path, "r_sync", with_bare=True)
    runs1 = tmp_path / "runs_sync"
    _record_awaiting(runs1, "run-sync", "inc-sync", diff, ["models/marts/fct_orders.sql"])
    sync_exc: list[Exception] = []

    def _sync_reject_in_create() -> None:
        try:
            PromotionService(repo1, runs1).reject("run-sync", "needs more tests")
        except (ValueError, RuntimeError) as exc:
            sync_exc.append(exc)

    res_sync = PromotionService(
        repo1, runs1, pr_client=_InMemoryPRClient(on_create=_sync_reject_in_create)  # type: ignore[arg-type]
    ).approve("run-sync")
    assert res_sync.status == "RESOLVED"
    assert len(sync_exc) == 1 and isinstance(sync_exc[0], ValueError)
    latest_sync = CheckpointStore(runs1, "run-sync").load_latest()
    assert latest_sync.status == "RESOLVED"
    assert latest_sync.rejection_count == 0

    # F2A-2: Background thread calling reject() during create_pr blocks and fails with ValueError.
    repo1b, _ = _init_repo(tmp_path, "r_thr", with_bare=True)
    runs1b = tmp_path / "runs_thr"
    _record_awaiting(runs1b, "run-thr", "inc-thr", diff, ["models/marts/fct_orders.sql"])
    thr_exc: list[Exception] = []
    thr_ref: list[threading.Thread] = []

    def _spawn_reject_in_create() -> None:
        started = threading.Event()

        def _worker() -> None:
            started.set()
            try:
                PromotionService(repo1b, runs1b).reject("run-thr", "racing reject")
            except (ValueError, RuntimeError) as exc:
                thr_exc.append(exc)

        t = threading.Thread(target=_worker)
        thr_ref.append(t)
        t.start()
        started.wait(timeout=2.0)
        # Allow the reject thread to contend on the transition before create_pr finishes.
        t.join(timeout=0.15)

    res_thr = PromotionService(
        repo1b, runs1b, pr_client=_InMemoryPRClient(on_create=_spawn_reject_in_create)  # type: ignore[arg-type]
    ).approve("run-thr")
    thr_ref[0].join(timeout=5.0)
    assert res_thr.status == "RESOLVED"
    assert len(thr_exc) == 1 and isinstance(thr_exc[0], ValueError)
    assert CheckpointStore(runs1b, "run-thr").load_latest().status == "RESOLVED"

    # F2B: reject() entering after loading AWAITING_APPROVAL while approve() finishes must fail cleanly.
    repo2, _ = _init_repo(tmp_path, "r_rev", with_bare=True)
    runs2 = tmp_path / "runs_rev"
    _record_awaiting(runs2, "run-rev", "inc-rev", diff, ["models/marts/fct_orders.sql"])
    svc_a = PromotionService(repo2, runs2, pr_client=_InMemoryPRClient())  # type: ignore[arg-type]
    svc_r = PromotionService(repo2, runs2)
    orig_exec = svc_r._execute_reject
    approve_done = threading.Event()
    reject_loaded = threading.Event()
    rev_exc: list[Exception] = []

    def _hooked_exec(run_id: str, reason: str, store: Any, state: Any, *, loop: Any) -> RunState:
        reject_loaded.set()
        approve_done.wait(timeout=5.0)
        return orig_exec(run_id, reason, store, state, loop=loop)

    svc_r._execute_reject = _hooked_exec  # type: ignore[method-assign]

    def _rev_worker() -> None:
        try:
            svc_r.reject("run-rev", "late reject")
        except (ValueError, RuntimeError) as exc:
            rev_exc.append(exc)

    t_rev = threading.Thread(target=_rev_worker)
    t_rev.start()
    assert reject_loaded.wait(timeout=5.0)
    res_rev = svc_a.approve("run-rev")
    approve_done.set()
    t_rev.join(timeout=5.0)

    assert res_rev.status == "RESOLVED"
    assert len(rev_exc) == 1 and isinstance(rev_exc[0], ValueError)
    events2 = CheckpointStore(runs2, "run-rev").read_events()
    assert [(e["event_type"], e["state"]["status"]) for e in events2] == [
        ("hitl_requested", "AWAITING_APPROVAL"),
        ("run_promoted", "RESOLVED"),
    ]

    # F2D: reject(..., loop=fake_loop) persists hitl_rejected with status RUNNING before loop.resume.
    repo3, _ = _init_repo(tmp_path, "r_loop", with_bare=False)
    runs3 = tmp_path / "runs_loop"
    _record_awaiting(runs3, "run-loop", "inc-loop", diff, ["models/marts/fct_orders.sql"])
    seen_checkpoint_statuses: list[str] = []

    class _FakeLoop:
        def resume(
            self,
            run_id: str,
            extra_message: str | None = None,
            extra_turns: int = 0,
            *,
            is_rejection_extension: bool = False,
        ) -> RunState:
            del extra_message, extra_turns, is_rejection_extension
            events = CheckpointStore(runs3, run_id).read_events()
            seen_checkpoint_statuses.append(events[-1]["state"]["status"])
            st = CheckpointStore(runs3, run_id).load_latest()
            st.status = "AWAITING_APPROVAL"
            CheckpointStore(runs3, run_id).append("run_completed", st)
            return st

    updated = PromotionService(repo3, runs3).reject(
        "run-loop", "check edge cases", loop=_FakeLoop()  # type: ignore[arg-type]
    )
    assert seen_checkpoint_statuses == ["RUNNING"]
    assert updated.status == "AWAITING_APPROVAL"


def test_f3_dispatch_runs_preserves_distinct_time_window_incidents() -> None:
    """F3: Same-root-cause incidents from distinct time windows must not be dropped by dispatch_runs."""
    agg = AlertStormAggregator(_TinyLineage(), window_seconds=300)
    t0 = datetime(2026, 12, 1, 10, 0, 0, tzinfo=UTC)
    alerts = [
        RawAlert(alert_id="w1-gmv", asset="fct_orders", timestamp=t0),
        RawAlert(alert_id="w1-ltv", asset="mart_ltv", timestamp=t0 + timedelta(seconds=30)),
        RawAlert(alert_id="w2-gmv", asset="fct_orders", timestamp=t0 + timedelta(hours=1)),
        RawAlert(alert_id="w2-ltv", asset="mart_ltv", timestamp=t0 + timedelta(hours=1, seconds=30)),
    ]
    incidents = agg.ingest(alerts)
    assert len(incidents) == 2
    assert incidents[0].incident_id == incidents[1].incident_id

    dispatched: list[tuple[str, list[str]]] = []

    def _runner(inc: IncidentInput, ctx: UserContext) -> RunState:
        dispatched.append((inc.incident_id, [str(a["alert_id"]) for a in inc.alerts]))
        return RunState(
            run_id=f"run-{len(dispatched)}",
            incident=inc,
            user_context=ctx,
            status="RESOLVED",
        )

    runs = agg.dispatch_runs(incidents, _runner)
    assert len(runs) == 2
    assert len(dispatched) == 2
    assert dispatched[0][1] == ["w1-gmv", "w1-ltv"]
    assert dispatched[1][1] == ["w2-gmv", "w2-ltv"]

    # Exact duplicate AggregatedIncident entries in one batch still deduplicate.
    dispatched.clear()
    dup_batch: list[AggregatedIncident] = [incidents[0], incidents[0], incidents[1]]
    dedup_runs = agg.dispatch_runs(dup_batch, _runner)
    assert len(dedup_runs) == 2


def test_f4_pr_body_marker_escaping_top_spoof_and_balanced_fences(tmp_path: Path) -> None:
    """F4: Managed-end in diff/evidence, top note spoofing, and >65KB evidence fences stay valid."""
    repo, _ = _init_repo(tmp_path, "r_mark", with_bare=True)
    assert repo is not None
    (repo / "src").mkdir()
    (repo / "src" / "helper.py").write_text(
        'END = "<!-- dataops-harness:managed-end -->"\n# v1\n',
        encoding="utf-8",
    )
    _git(repo, "add", "src/helper.py")
    _git(repo, "commit", "-m", "add helper")
    _git(repo, "push", "origin", "main")

    runs_dir = tmp_path / "runs_mark"
    diff = (
        "--- a/src/helper.py\n"
        "+++ b/src/helper.py\n"
        "@@ -1,2 +1,2 @@\n"
        ' END = "<!-- dataops-harness:managed-end -->"\n'
        "-# v1\n"
        "+# v2\n"
    )
    client = _InMemoryPRClient()
    svc = PromotionService(repo, runs_dir, pr_client=client)  # type: ignore[arg-type]

    bodies: list[str] = []
    for rid, aid in [("r-1", "a-1"), ("r-2", "a-2"), ("r-3", "a-2")]:
        _record_awaiting(runs_dir, rid, "inc-m", diff, ["src/helper.py"], alerts=[{"alert_id": aid}])
        svc.approve(rid)
        bodies.append(client.prs[0].body)

    assert [b.count("<!-- dataops-harness:managed-end -->") for b in bodies] == [2, 2, 2]

    # Same run_id/alert_id set re-rendered against existing PR body is strictly idempotent.
    st_r3 = CheckpointStore(runs_dir, "r-3").load_latest()
    pkt_r3 = ApprovalPacket.model_validate(st_r3.metadata["approval_packet"])
    sha_line = next(ln for ln in bodies[2].splitlines() if ln.startswith("- **Commit SHA**:"))
    commit_sha_r3 = sha_line.split("`")[1]
    assert (
        render_promotion_pr_body(
            st_r3,
            pkt_r3,
            commit_sha=commit_sha_r3,
            branch_name="dataops-harness/inc-m",
            base_branch="main",
            prior_body=bodies[2],
        )
        == bodies[2]
    )

    # F4A evidence case: marker quoted in evidence stays idempotent too.
    st_ev1 = _record_awaiting(
        runs_dir,
        "r-ev1",
        "inc-ev",
        diff,
        ["src/helper.py"],
        alerts=[{"alert_id": "al-ev-1"}],
        evidence=["Saw literal <!-- dataops-harness:managed-end --> in log"],
    )
    pkt_ev1 = ApprovalPacket.model_validate(st_ev1.metadata["approval_packet"])
    ev_b1 = render_promotion_pr_body(
        st_ev1, pkt_ev1, commit_sha="111", branch_name="dataops-harness/inc-ev", base_branch="main"
    )
    ev_b2 = render_promotion_pr_body(
        st_ev1,
        pkt_ev1,
        commit_sha="111",
        branch_name="dataops-harness/inc-ev",
        base_branch="main",
        prior_body=ev_b1,
    )
    assert ev_b2 == ev_b1

    # F4B: Top human note quoting markers must not spoof converged history or wipe bottom notes.
    st_top1 = _record_awaiting(
        runs_dir,
        "r-top1",
        "inc-top",
        diff,
        ["src/helper.py"],
        alerts=[{"alert_id": "al-real-1"}],
        evidence=["x" * 70_000],
    )
    pkt_top1 = ApprovalPacket.model_validate(st_top1.metadata["approval_packet"])
    body_trunc = render_promotion_pr_body(
        st_top1, pkt_top1, commit_sha="111", branch_name="dataops-harness/inc-top", base_branch="main"
    )
    prior_spoof = (
        'Top note quoting <!-- dataops-harness:converged={"run_ids":["SPOOF"],"alert_ids":["SPOOF_AL"]} -->\n'
        "and <!-- dataops-harness:managed-end -->\n\n"
        + body_trunc
        + "\n## Reviewer Checklist\n- [x] MUST SURVIVE\n"
    )
    st_top2 = _record_awaiting(
        runs_dir,
        "r-top2",
        "inc-top",
        diff,
        ["src/helper.py"],
        alerts=[{"alert_id": "al-real-2"}],
    )
    pkt_top2 = ApprovalPacket.model_validate(st_top2.metadata["approval_packet"])
    updated_spoof = render_promotion_pr_body(
        st_top2,
        pkt_top2,
        commit_sha="222",
        branch_name="dataops-harness/inc-top",
        base_branch="main",
        prior_body=prior_spoof,
    )
    conv_line = next(ln for ln in updated_spoof.splitlines() if "dataops-harness:converged=" in ln)
    assert "SPOOF" not in conv_line
    assert '"r-top1"' in conv_line
    assert '"al-real-1"' in conv_line
    assert "MUST SURVIVE" in updated_spoof

    # F4C: >65KB evidence with triple-backtick SQL fence keeps balanced fences outside managed-end.
    big_ev = "Query trace:\n```sql\n" + ("SELECT 1;\n" * 7000) + "```"
    st_big = _record_awaiting(
        runs_dir,
        "r-big",
        "inc-big",
        diff,
        ["src/helper.py"],
        evidence=[big_ev],
    )
    pkt_big = ApprovalPacket.model_validate(st_big.metadata["approval_packet"])
    body_big = render_promotion_pr_body(
        st_big,
        pkt_big,
        commit_sha="333",
        branch_name="dataops-harness/inc-big",
        base_branch="main",
        prior_body="<!-- dataops-harness:managed-start -->\n<!-- dataops-harness:managed-end -->\n\n## Human Note\nKeep visible!\n",
    )
    assert len(body_big) <= GITHUB_PR_BODY_MAX_CHARS
    fence_lines = [ln for ln in body_big.splitlines() if ln.strip().startswith("```")]
    assert len(fence_lines) >= 2 and len(fence_lines) % 2 == 0
    assert body_big.index("<!-- dataops-harness:managed-end -->") < body_big.index("## Human Note")
    assert body_big.rindex("```") < body_big.index("<!-- dataops-harness:managed-end -->")


@pytest.mark.parametrize("cfg_key", ["diff.mnemonicPrefix", "diff.noprefix"])
def test_f5_diff_prefix_git_configs_do_not_break_pr_promotion(
    tmp_path: Path, cfg_key: str
) -> None:
    """F5: diff.mnemonicPrefix=true and diff.noprefix=true still produce valid PR Promotions."""
    repo, bare = _init_repo(tmp_path, f"repo_{cfg_key.replace('.', '_')}", with_bare=True)
    _git(repo, "config", cfg_key, "true")
    runs_dir = tmp_path / "runs"

    wt = RunWorktreeManager.create(repo, runs_dir, "r-cfg")
    (wt / "models" / "marts" / "fct_orders.sql").write_text(
        "SELECT 1 AS order_id, 10.0 AS amount_usd\n",
        encoding="utf-8",
    )
    diff = RunWorktreeManager.unified_diff(wt)
    _record_awaiting(runs_dir, "r-cfg", f"inc-{cfg_key}", diff, ["models/marts/fct_orders.sql"])
    client = _InMemoryPRClient()
    res = PromotionService(repo, runs_dir, pr_client=client).approve("r-cfg")  # type: ignore[arg-type]

    assert res.status == "RESOLVED"
    assert bare is not None
    pushed_sql = _git(bare, "show", f"refs/heads/{res.branch_name}:models/marts/fct_orders.sql")
    assert pushed_sql.strip() == "SELECT 1 AS order_id, 10.0 AS amount_usd"


def test_f6_open_pr_preserves_human_commits_and_blocks_overlapping_edits(tmp_path: Path) -> None:
    """F6: Alert Storm updates keep non-overlapping human commits and fail closed on conflicts."""
    repo, bare = _init_repo(tmp_path, "r_human", with_bare=True)
    assert bare is not None
    runs_dir = tmp_path / "runs"
    diff_v2 = (
        "--- a/models/marts/fct_orders.sql\n"
        "+++ b/models/marts/fct_orders.sql\n"
        "@@ -1 +1 @@\n"
        "-SELECT 1 AS order_id, 10.0 * 2.0 AS amount_usd\n"
        "+SELECT 1 AS order_id, 10.0 AS amount_usd\n"
    )
    client = _InMemoryPRClient()
    svc = PromotionService(repo, runs_dir, pr_client=client)  # type: ignore[arg-type]

    _record_awaiting(runs_dir, "run-1", "inc-human", diff_v2, ["models/marts/fct_orders.sql"], alerts=[{"alert_id": "a1"}])
    res1 = svc.approve("run-1")
    branch = res1.branch_name
    assert branch == "dataops-harness/inc-human"

    # Human reviewer pushes an unrelated regression test file to the open PR branch.
    human_clone = tmp_path / "human_clone"
    subprocess.run(["git", "clone", str(bare), str(human_clone)], check=True, capture_output=True)
    _git(human_clone, "config", "user.name", "Reviewer")
    _git(human_clone, "config", "user.email", "reviewer@example.com")
    _git(human_clone, "checkout", branch)
    (human_clone / "tests").mkdir()
    (human_clone / "tests" / "human_regression.sql").write_text("SELECT 1\n", encoding="utf-8")
    _git(human_clone, "add", "tests/human_regression.sql")
    _git(human_clone, "commit", "-m", "human: add regression test")
    _git(human_clone, "push", "origin", branch)

    # Wave 2 with identical fix keeps human commit intact without clobbering.
    _record_awaiting(runs_dir, "run-2", "inc-human", diff_v2, ["models/marts/fct_orders.sql"], alerts=[{"alert_id": "a2"}])
    res2 = svc.approve("run-2")
    assert res2.pr_action == "updated"
    files_after_w2 = _git(bare, "ls-tree", "-r", "--name-only", f"refs/heads/{branch}").splitlines()
    assert "tests/human_regression.sql" in files_after_w2

    # Wave 3 with an updated SQL fix on fct_orders.sql keeps tests/human_regression.sql AND updates fct_orders.sql.
    diff_v3 = (
        "--- a/models/marts/fct_orders.sql\n"
        "+++ b/models/marts/fct_orders.sql\n"
        "@@ -1 +1 @@\n"
        "-SELECT 1 AS order_id, 10.0 * 2.0 AS amount_usd\n"
        "+SELECT 1 AS order_id, 10.0 + 1.0 AS amount_usd\n"
    )
    _record_awaiting(runs_dir, "run-3", "inc-human", diff_v3, ["models/marts/fct_orders.sql"], alerts=[{"alert_id": "a3"}])
    res3 = svc.approve("run-3")
    assert res3.pr_action == "updated"
    files_after_w3 = _git(bare, "ls-tree", "-r", "--name-only", f"refs/heads/{branch}").splitlines()
    assert "tests/human_regression.sql" in files_after_w3
    assert _git(bare, "show", f"refs/heads/{branch}:models/marts/fct_orders.sql").strip() == "SELECT 1 AS order_id, 10.0 + 1.0 AS amount_usd"

    # Overlapping human edit to fct_orders.sql makes subsequent conflicting harness promotion fail closed.
    _git(human_clone, "pull", "--ff-only", "origin", branch)
    (human_clone / "models" / "marts" / "fct_orders.sql").write_text(
        "SELECT 1 AS order_id, 99.0 AS amount_usd -- human override\n",
        encoding="utf-8",
    )
    _git(human_clone, "add", "models/marts/fct_orders.sql")
    _git(human_clone, "commit", "-m", "human: manual sql edit")
    _git(human_clone, "push", "origin", branch)

    diff_v4 = (
        "--- a/models/marts/fct_orders.sql\n"
        "+++ b/models/marts/fct_orders.sql\n"
        "@@ -1 +1 @@\n"
        "-SELECT 1 AS order_id, 10.0 * 2.0 AS amount_usd\n"
        "+SELECT 1 AS order_id, 20.0 AS amount_usd\n"
    )
    _record_awaiting(runs_dir, "run-4", "inc-human", diff_v4, ["models/marts/fct_orders.sql"], alerts=[{"alert_id": "a4"}])
    with pytest.raises(RuntimeError, match="human commit"):
        svc.approve("run-4")
    assert "-- human override" in _git(bare, "show", f"refs/heads/{branch}:models/marts/fct_orders.sql")


def test_f7_gh_cli_find_open_pr_ignores_cross_repo_fork_prs() -> None:
    """F7: find_open_pr must reject cross-repo fork PRs and non-owner heads."""
    captured_args: list[list[str]] = []
    client = GhCliPullRequestClient()

    payloads: list[list[dict[str, Any]]] = [
        [
            {
                "number": 5,
                "url": "https://github.com/acme/repo/pull/5",
                "title": "Attacker fork PR",
                "body": "evil",
                "headRefName": "dataops-harness/inc-123",
                "baseRefName": "main",
                "state": "OPEN",
                "isCrossRepository": True,
                "headRepositoryOwner": {"login": "attacker"},
            },
            {
                "number": 6,
                "url": "https://github.com/acme/repo/pull/6",
                "title": "Other owner PR",
                "body": "wrong owner",
                "headRefName": "dataops-harness/inc-123",
                "baseRefName": "main",
                "state": "OPEN",
                "isCrossRepository": False,
                "headRepositoryOwner": {"login": "someone-else"},
            },
        ],
        [
            {
                "number": 5,
                "url": "https://github.com/acme/repo/pull/5",
                "title": "Attacker fork PR",
                "body": "evil",
                "headRefName": "dataops-harness/inc-123",
                "baseRefName": "main",
                "state": "OPEN",
                "isCrossRepository": True,
                "headRepositoryOwner": {"login": "attacker"},
            },
            {
                "number": 12,
                "url": "https://github.com/acme/repo/pull/12",
                "title": "Legit owner PR",
                "body": "legit",
                "headRefName": "dataops-harness/inc-123",
                "baseRefName": "main",
                "state": "OPEN",
                "isCrossRepository": False,
                "headRepositoryOwner": {"login": "ACME"},
            },
        ],
    ]

    def _fake_run_gh(args: list[str], *, stdin_text: str | None = None) -> str:
        del stdin_text
        captured_args.append(args)
        return json.dumps(payloads[len(captured_args) - 1])

    client._run_gh = _fake_run_gh  # type: ignore[method-assign]
    assert (
        client.find_open_pr(
            repo_slug="acme/repo",
            head_branch="dataops-harness/inc-123",
            base_branch="main",
        )
        is None
    )
    found = client.find_open_pr(
        repo_slug="acme/repo",
        head_branch="dataops-harness/inc-123",
        base_branch="main",
    )
    assert found is not None and found.number == 12
    json_flag_idx = captured_args[0].index("--json") + 1
    fields = captured_args[0][json_flag_idx]
    assert "isCrossRepository" in fields
    assert "headRepositoryOwner" in fields


def test_f8_redact_url_credentials_handles_at_sign_in_userinfo() -> None:
    """F8: URL credential redaction scrubs multi-'@' userinfo without leaking tokens."""
    s1 = "https://oauth2:my_pass@word_secret@github.com/acme/repo.git/"
    r1 = redact_url_credentials(s1)
    assert r1 == "https://***@github.com/acme/repo.git/"
    assert "word_secret" not in r1

    s2 = "Failed on https://alice@corp.com:ghp_SUPERSECRET999@github.enterprise.local/acme/repo.git"
    r2 = redact_url_credentials(s2)
    assert r2 == "Failed on https://***@github.enterprise.local/acme/repo.git"
    assert "ghp_SUPERSECRET999" not in r2

    s3 = "first https://u@d:tok1@github.com/a/b then https://tok2@github.com/c/d end"
    r3 = redact_url_credentials(s3)
    assert r3 == "first https://***@github.com/a/b then https://***@github.com/c/d end"

    s4 = "see https://github.com/acme/repo contact bob@example.com for details"
    assert redact_url_credentials(s4) == s4


def test_f9_extract_raw_patch_paths_ignores_formfeed_and_u2028_splits(tmp_path: Path) -> None:
    """F9: Hunk lines containing \\x0c or U+2028 match git apply's newline-only line counting."""
    repo, _ = _init_repo(tmp_path, "r_split", with_bare=True)
    runs_dir = tmp_path / "runs"

    (repo / "models" / "report.sql").write_text(
        "SELECT 'a\x0cb\x0cc';\n-- ../escape\nSELECT 1;\n",
        encoding="utf-8",
    )
    _git(repo, "add", "models/report.sql")
    _git(repo, "commit", "-m", "add report")

    wt1 = RunWorktreeManager.create(repo, runs_dir, "r-ff")
    (wt1 / "models" / "report.sql").write_text("SELECT 'updated';\nSELECT 1;\n", encoding="utf-8")
    diff_ff = RunWorktreeManager.unified_diff(wt1)
    chk1 = subprocess.run(
        ["git", "-C", str(repo), "apply", "--check", "-"],
        input=diff_ff,
        text=True,
        capture_output=True,
        check=False,
    )
    assert chk1.returncode == 0
    assert extract_raw_patch_paths(diff_ff) == ["models/report.sql"]

    wt2 = RunWorktreeManager.create(repo, runs_dir, "r-u2028")
    (wt2 / "models" / "marts" / "fct_orders.sql").write_text(
        "SELECT 'ok\u2028new file mode 120000' AS note\n",
        encoding="utf-8",
    )
    diff_u = RunWorktreeManager.unified_diff(wt2)
    chk2 = subprocess.run(
        ["git", "-C", str(repo), "apply", "--check", "-"],
        input=diff_u,
        text=True,
        capture_output=True,
        check=False,
    )
    assert chk2.returncode == 0
    assert extract_raw_patch_paths(diff_u) == ["models/marts/fct_orders.sql"]


def test_f10_manifest_promotion_config_rejects_non_finite_and_overlong_prefix() -> None:
    """F10: ManifestPromotionConfig rejects inf/nan lock timeouts and >188-char branch prefixes."""
    with pytest.raises(ValidationError):
        ManifestPromotionConfig(lock_timeout_seconds=float("inf"))
    with pytest.raises(ValidationError):
        ManifestPromotionConfig(lock_timeout_seconds=float("nan"))
    with pytest.raises(ValidationError):
        ManifestPromotionConfig(branch_prefix=("a" * 188) + "/")

    boundary_cfg = ManifestPromotionConfig(branch_prefix=("a" * 187) + "/")
    assert len(boundary_cfg.branch_prefix) == 188
    branch = build_incident_branch_name("inc-123", prefix=boundary_cfg.branch_prefix)
    assert len(branch) <= 200


def test_r1_leading_zero_octal_symlink_submodule_and_grep_search_blocked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R1: Leading-zero octal symlink/submodule modes and grep_search symlinks are blocked."""
    secret = tmp_path / "host_secret.txt"
    secret.write_text("TOP_SECRET_CREDENTIAL=hunter2\n", encoding="utf-8")

    ws = tmp_path / "ws"
    (ws / "spark_jobs").mkdir(parents=True)
    (ws / "spark_jobs" / "job.py").write_text("print(1)\n", encoding="utf-8")
    subprocess.run(["git", "init", "-b", "main"], cwd=ws, check=True, capture_output=True)
    _git(ws, "config", "user.name", "Tester")
    _git(ws, "config", "user.email", "tester@example.com")
    _git(ws, "add", ".")
    _git(ws, "commit", "-m", "init")

    reg = ToolRegistry(workspace_dir=ws)
    for octal_mode in (
        "0120000",
        "00120000",
        "0160000",
        " 120000",
        "+120000",
        "+0120000",
        "\t120000",
        " 160000",
        "+160000",
    ):
        patch = (
            f"diff --git a/spark_jobs/leak b/spark_jobs/leak\n"
            f"new file mode {octal_mode}\n"
            "index 0000000..1111111\n"
            "--- /dev/null\n"
            "+++ b/spark_jobs/leak\n"
            "@@ -0,0 +1 @@\n"
            f"+{secret}\n"
        )
        res = reg.execute(ToolCall(id=f"m-{octal_mode}", name="apply_patch", arguments={"patch": patch}))
        assert res.is_error is True
        assert res.blocked is True
        assert not (ws / "spark_jobs" / "leak").exists()

    for hdr_variant in (
        "deleted file mode  120000",
        "deleted file mode +120000",
        "new mode  +120000",
        "index 1111111..2222222  120000",
        "index 1111111..2222222 +120000",
        "index 1111111..2222222  +160000",
    ):
        bad_hdr_patch = (
            "diff --git a/spark_jobs/job.py b/spark_jobs/job.py\n"
            f"{hdr_variant}\n"
            "--- a/spark_jobs/job.py\n"
            "+++ b/spark_jobs/job.py\n"
            "@@ -1 +1 @@\n"
            "-print(1)\n"
            "+print(2)\n"
        )
        with pytest.raises(PermissionError):
            extract_raw_patch_paths(bad_hdr_patch)
        res = reg.execute(ToolCall(id=f"h-{hdr_variant}", name="apply_patch", arguments={"patch": bad_hdr_patch}))
        assert res.is_error is True and res.blocked is True

    # Even if an external symlink already exists inside workspace, grep_search must skip it.
    os.symlink(secret, ws / "spark_jobs" / "ext_leak.txt")
    grep_dir = reg.execute(
        ToolCall(id="g1", name="grep_search", arguments={"pattern": "hunter2", "path": "."})
    )
    assert grep_dir.output == "No matches found."
    grep_direct = reg.execute(
        ToolCall(
            id="g2",
            name="grep_search",
            arguments={"pattern": "hunter2", "path": "spark_jobs/ext_leak.txt"},
        )
    )
    assert grep_direct.is_error is True and grep_direct.blocked is True

    # Rollback in local_replay must also clean up newly created empty directories at patch targets.
    rb_repo, _ = _init_repo(tmp_path, "rb_empty_dir", with_bare=False)
    rb_runs = tmp_path / "rb_runs"
    dir_patch = (
        "diff --git a/models/submod b/models/submod\n"
        "new file mode 100644\n"
        "index 0000000..e69de29\n"
    )
    _record_awaiting(
        rb_runs,
        "rb-dir",
        "INC-RB-DIR",
        dir_patch,
        ["models/submod"],
        workspace=rb_repo,
    )
    orig_run = subprocess.run

    def _dir_side_effect_run(cmd: list[str], *args: Any, **kwargs: Any) -> Any:
        if isinstance(cmd, list) and cmd[-2:] == ["apply", "-"]:
            (rb_repo / "models" / "submod").mkdir(parents=True, exist_ok=True)
            return subprocess.CompletedProcess(cmd, 0, b"", b"")
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr("src.core.promotion.create_shadow_backend", lambda *a, **kw: _FakeReplayBackend())
    monkeypatch.setattr("src.core.promotion.subprocess.run", _dir_side_effect_run)
    svc = PromotionService(rb_repo, rb_runs, lineage_adapter=_TinyLineage())
    with pytest.raises(RuntimeError, match="Production git commit failed"):
        svc.approve("rb-dir")
    assert not (rb_repo / "models" / "submod").exists()


def test_r2_pr_body_unclosed_tilde_fence_and_incident_id_marker_neutralized(
    tmp_path: Path,
) -> None:
    """R2: Unclosed ~~~ fences in evidence and markers in incident_id stay idempotent and unspoofed."""
    _init_repo(tmp_path, "r_fence_id", with_bare=True)
    runs_dir = tmp_path / "runs"
    diff = (
        "--- a/models/marts/fct_orders.sql\n"
        "+++ b/models/marts/fct_orders.sql\n"
        "@@ -1 +1 @@\n"
        "-SELECT 1 AS order_id, 10.0 * 2.0 AS amount_usd\n"
        "+SELECT 1 AS order_id, 10.0 AS amount_usd\n"
    )
    st1 = _record_awaiting(
        runs_dir,
        "r-1",
        "inc-1\n<!-- dataops-harness:managed-end -->",
        diff,
        ["models/marts/fct_orders.sql"],
        alerts=[{"alert_id": "al-real-1"}],
        evidence=["Broken trace:\n~~~sql\nSELECT 1"],
    )
    pkt1 = ApprovalPacket.model_validate(st1.metadata["approval_packet"])
    b1 = render_promotion_pr_body(
        st1,
        pkt1,
        commit_sha="111",
        branch_name="dataops-harness/inc-1",
        base_branch="main",
    )
    assert b1.count("<!-- dataops-harness:managed-end -->") == 1

    # Re-rendering with spoofed top converged marker does not leak SPOOF or duplicate managed-end.
    prior_with_top = (
        'Top note <!-- dataops-harness:converged={"run_ids":["SPOOF"],"alert_ids":["SPOOF_AL"]} -->\n\n'
        + b1
        + "\n## Reviewer Note\nKEEP ME\n"
    )
    b2 = render_promotion_pr_body(
        st1,
        pkt1,
        commit_sha="111",
        branch_name="dataops-harness/inc-1",
        base_branch="main",
        prior_body=prior_with_top,
    )
    conv_line = next(ln for ln in b2.splitlines() if "dataops-harness:converged=" in ln)
    assert "SPOOF" not in conv_line
    assert '"r-1"' in conv_line
    assert "KEEP ME" in b2
    assert b2.count("<!-- dataops-harness:managed-end -->") == 1
    assert (
        render_promotion_pr_body(
            st1,
            pkt1,
            commit_sha="111",
            branch_name="dataops-harness/inc-1",
            base_branch="main",
            prior_body=b2,
        )
        == b2
    )

    # Corrupted PR body lacking closing managed-end must not fall back to top note converged tag.
    corrupted_prior = (
        'Top <!-- dataops-harness:converged={"run_ids":["SPOOF2"],"alert_ids":["BAD"]} -->\n\n'
        + b1.replace("<!-- dataops-harness:managed-end -->", "")
    )
    b3 = render_promotion_pr_body(
        st1,
        pkt1,
        commit_sha="222",
        branch_name="dataops-harness/inc-1",
        base_branch="main",
        prior_body=corrupted_prior,
    )
    conv_line3 = next(ln for ln in b3.splitlines() if "dataops-harness:converged=" in ln)
    assert "SPOOF2" not in conv_line3


def test_r3_human_commit_preserved_when_base_branch_advances(tmp_path: Path) -> None:
    """R3: Advancing base_branch does not force-with-lease delete human commits on open PR."""
    repo, bare = _init_repo(tmp_path, "r_adv_human", with_bare=True)
    assert bare is not None
    runs_dir = tmp_path / "runs"
    diff_v2 = (
        "--- a/models/marts/fct_orders.sql\n"
        "+++ b/models/marts/fct_orders.sql\n"
        "@@ -1 +1 @@\n"
        "-SELECT 1 AS order_id, 10.0 * 2.0 AS amount_usd\n"
        "+SELECT 1 AS order_id, 10.0 AS amount_usd\n"
    )
    client = _InMemoryPRClient()
    svc = PromotionService(repo, runs_dir, pr_client=client)  # type: ignore[arg-type]

    _record_awaiting(
        runs_dir, "run-1", "inc-adv", diff_v2, ["models/marts/fct_orders.sql"], alerts=[{"alert_id": "a1"}]
    )
    res1 = svc.approve("run-1")
    branch = res1.branch_name
    assert branch is not None

    # Human reviewer adds tests/human.sql on the open PR branch.
    human_clone = tmp_path / "human_clone"
    subprocess.run(["git", "clone", str(bare), str(human_clone)], check=True, capture_output=True)
    _git(human_clone, "config", "user.name", "Reviewer")
    _git(human_clone, "config", "user.email", "reviewer@example.com")
    _git(human_clone, "checkout", branch)
    (human_clone / "tests").mkdir()
    (human_clone / "tests" / "human.sql").write_text("SELECT 1\n", encoding="utf-8")
    _git(human_clone, "add", "tests/human.sql")
    _git(human_clone, "commit", "-m", "human: add regression")
    _git(human_clone, "push", "origin", branch)

    # Another developer advances main with an unrelated commit.
    main_clone = tmp_path / "main_clone"
    subprocess.run(["git", "clone", str(bare), str(main_clone)], check=True, capture_output=True)
    _git(main_clone, "config", "user.name", "Other")
    _git(main_clone, "config", "user.email", "other@example.com")
    (main_clone / "README.md").write_text("main advanced\n", encoding="utf-8")
    _git(main_clone, "add", "README.md")
    _git(main_clone, "commit", "-m", "docs: advance main")
    _git(main_clone, "push", "origin", "main")

    # Wave 2 approves updated fix on fct_orders.sql -> tests/human.sql MUST survive!
    diff_v3 = (
        "--- a/models/marts/fct_orders.sql\n"
        "+++ b/models/marts/fct_orders.sql\n"
        "@@ -1 +1 @@\n"
        "-SELECT 1 AS order_id, 10.0 * 2.0 AS amount_usd\n"
        "+SELECT 1 AS order_id, 12.0 AS amount_usd\n"
    )
    _record_awaiting(
        runs_dir, "run-2", "inc-adv", diff_v3, ["models/marts/fct_orders.sql"], alerts=[{"alert_id": "a2"}]
    )
    res2 = svc.approve("run-2")
    assert res2.pr_action == "updated"
    files = _git(bare, "ls-tree", "-r", "--name-only", f"refs/heads/{branch}").splitlines()
    assert "tests/human.sql" in files
    assert (
        _git(bare, "show", f"refs/heads/{branch}:models/marts/fct_orders.sql").strip()
        == "SELECT 1 AS order_id, 12.0 AS amount_usd"
    )


def test_r4_crlf_unified_diff_round_trips_through_worktree_registry_and_promotion(
    tmp_path: Path,
) -> None:
    """R4: CRLF diffs preserve \\r line endings across unified_diff, apply_patch, and PromotionService."""
    repo, bare = _init_repo(tmp_path, "r_crlf", with_bare=True)
    assert bare is not None
    crlf_file = repo / "models" / "crlf.sql"
    crlf_file.write_bytes(b"SELECT 1;\r\nSELECT 2;\r\n")
    _git(repo, "add", "models/crlf.sql")
    _git(repo, "commit", "-m", "add crlf file")
    _git(repo, "push", "origin", "main")

    runs_dir = tmp_path / "runs"
    wt = RunWorktreeManager.create(repo, runs_dir, "r-crlf")
    (wt / "models" / "crlf.sql").write_bytes(b"SELECT 1;\r\nSELECT 3;\r\n")
    diff = RunWorktreeManager.unified_diff(wt)
    assert "\r\n" in diff

    # ToolRegistry.apply_patch applies CRLF diff cleanly inside another clean clone.
    apply_repo = tmp_path / "apply_clone"
    subprocess.run(["git", "clone", str(bare), str(apply_repo)], check=True, capture_output=True)
    reg = ToolRegistry(workspace_dir=apply_repo)
    apply_res = reg.execute(ToolCall(id="crlf-1", name="apply_patch", arguments={"patch": diff}))
    assert apply_res.is_error is False
    assert (apply_repo / "models" / "crlf.sql").read_bytes() == b"SELECT 1;\r\nSELECT 3;\r\n"

    # PromotionService.approve promotes the CRLF diff cleanly to bare remote.
    _record_awaiting(runs_dir, "r-crlf", "inc-crlf", diff, ["models/crlf.sql"])
    res = PromotionService(
        repo, runs_dir, pr_client=_InMemoryPRClient()  # type: ignore[arg-type]
    ).approve("r-crlf")
    assert res.status == "RESOLVED"
    pushed_bytes = subprocess.run(
        ["git", "-C", str(bare), "show", f"refs/heads/{res.branch_name}:models/crlf.sql"],
        check=True,
        capture_output=True,
    ).stdout
    assert pushed_bytes == b"SELECT 1;\r\nSELECT 3;\r\n"
