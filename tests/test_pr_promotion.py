from __future__ import annotations

import difflib
import json
import os
import stat
import subprocess
import sys
import textwrap
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from src.adapters.base import AffectedSubgraph, DataDiffSummary
from src.adapters.github_pr import (
    GITHUB_PR_BODY_MAX_CHARS,
    GhCliPullRequestClient,
    PullRequestRecord,
    build_incident_branch_name,
    parse_github_repo_slug,
    redact_url_credentials,
    render_promotion_pr_body,
    render_promotion_pr_title,
    repo_promotion_lock,
)
from src.adapters.lineage_adapter import LineageAdapter
from src.adapters.shadow_backend import ShadowContext, ShadowExecutionResult
from src.cli import main as cli_main
from src.core.aggregator import AggregatedIncident, AlertStormAggregator, RawAlert
from src.core.context import CheckpointStore, IncidentInput, RunState, UserContext
from src.core.project import ManifestPromotionConfig, discover_project
from src.core.promotion import PromotionService, resolve_promotion_strategy
from src.core.rca import ApprovalPacket, OracleVerdict, RcaReport, ShadowVerificationResult
from src.core.runner import RunRuntimeConfig, runtime_file_path
from src.core.telemetry import JsonlTraceExporter
from src.core.worktree import RunWorktreeManager, extract_raw_patch_paths
from src.tools.registry import ToolRegistry


class InMemoryPullRequestClient:
    """Thread-safe in-memory `PullRequestClient` double for E2E promotion tests."""

    def __init__(self, *, fail_on_create: bool = False) -> None:
        self.fail_on_create = fail_on_create
        self.prs: list[PullRequestRecord] = []
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._next_number = 1

    def find_open_pr(
        self,
        *,
        repo_slug: str,
        head_branch: str,
        base_branch: str,
    ) -> PullRequestRecord | None:
        self.calls.append(
            (
                "find_open_pr",
                {
                    "repo_slug": repo_slug,
                    "head_branch": head_branch,
                    "base_branch": base_branch,
                },
            )
        )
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
        self.calls.append(
            (
                "create_pr",
                {
                    "repo_slug": repo_slug,
                    "head_branch": head_branch,
                    "base_branch": base_branch,
                    "title": title,
                    "draft": draft,
                    "labels": list(labels),
                },
            )
        )
        if self.fail_on_create:
            raise RuntimeError("Simulated GitHub API outage during gh pr create")
        num = self._next_number
        self._next_number += 1
        rec = PullRequestRecord(
            number=num,
            url=f"https://github.com/{repo_slug}/pull/{num}",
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
        self.calls.append(
            (
                "update_pr",
                {
                    "repo_slug": repo_slug,
                    "pr_number": pr_number,
                    "title": title,
                },
            )
        )
        for idx, existing in enumerate(self.prs):
            if existing.number == pr_number:
                updated = existing.model_copy(update={"title": title, "body": body})
                self.prs[idx] = updated
                return updated
        raise RuntimeError(f"PR #{pr_number} not found")


class _NonReplayShadowBackend:
    """Minimal non-replay `ShadowBackend` confirming PR Promotion needs no local replay."""

    backend_name = "remote_warehouse"
    preserve_artifacts = False

    def prepare_shadow(self, run_id: str, worktree_dir: Path, runs_dir: Path) -> ShadowContext:
        return ShadowContext(
            run_id=run_id,
            backend_name=self.backend_name,
            worktree_dir=worktree_dir,
            shadow_root=runs_dir / run_id / "shadow",
        )

    def execute_subset(
        self,
        ctx: ShadowContext,
        *,
        changed_files: list[str],
        affected: AffectedSubgraph,
        full_refresh: bool = True,
    ) -> ShadowExecutionResult:
        del ctx, changed_files, affected, full_refresh
        return ShadowExecutionResult(dbt_run_ok=True, dbt_test_ok=True)

    def diff_against_prod(self, ctx: ShadowContext) -> list[DataDiffSummary]:
        del ctx
        return []

    def teardown(self, ctx: ShadowContext) -> None:
        del ctx


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_repo_with_bare_remote(
    tmp_path: Path,
    *,
    name: str = "ext_repo",
    manifest_yaml: str | None = None,
    base_branch: str = "main",
    set_origin_head: bool = True,
) -> tuple[Path, Path]:
    bare = tmp_path / f"{name}.git"
    subprocess.run(
        ["git", "init", "--bare", "-b", base_branch, str(bare)],
        check=True,
        capture_output=True,
        text=True,
    )
    repo = tmp_path / name
    (repo / "models" / "marts").mkdir(parents=True)
    (repo / "models" / "marts" / "fct_orders.sql").write_text(
        "SELECT 1 AS order_id, 10.0 * 2.0 AS amount_usd\n",
        encoding="utf-8",
    )
    if manifest_yaml is not None:
        (repo / "dataops-harness.yaml").write_text(manifest_yaml, encoding="utf-8")

    subprocess.run(
        ["git", "init", "-b", base_branch],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    _git(repo, "config", "user.name", "Tester")
    _git(repo, "config", "user.email", "tester@example.com")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial commit")
    _git(repo, "remote", "add", "origin", str(bare))
    _git(repo, "push", "-u", "origin", base_branch)
    if set_origin_head:
        _git(repo, "remote", "set-head", "origin", base_branch)
    return repo, bare


def _build_unified_diff_for_file(rel_path: str, old_text: str, new_text: str) -> str:
    return "".join(
        difflib.unified_diff(
            old_text.splitlines(keepends=True),
            new_text.splitlines(keepends=True),
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
        )
    )


def _record_awaiting_run(
    repo: Path,
    runs_dir: Path,
    *,
    run_id: str,
    incident_id: str,
    rel_path: str = "models/marts/fct_orders.sql",
    old_text: str = "SELECT 1 AS order_id, 10.0 * 2.0 AS amount_usd\n",
    new_text: str = "SELECT 1 AS order_id, 10.0 AS amount_usd\n",
    alerts: list[dict[str, Any]] | None = None,
    shadow_passed: bool = True,
    override_diff: str | None = None,
    create_worktree: bool = True,
) -> RunState:
    wt_path = ""
    if create_worktree:
        wt = RunWorktreeManager.create(repo, runs_dir, run_id)
        (wt / rel_path).parent.mkdir(parents=True, exist_ok=True)
        (wt / rel_path).write_text(new_text, encoding="utf-8")
        wt_path = str(wt)
    unified_diff = (
        override_diff
        if override_diff is not None
        else _build_unified_diff_for_file(rel_path, old_text, new_text)
    )
    rca = RcaReport(
        incident_id=incident_id,
        root_cause_summary="Accidental 2.0 multiplier doubled order revenue.",
        affected_assets=["fct_orders"],
        evidence=["assert_orders_reconciliation failed with 2x delta"],
        engine="dbt",
        proposed_fix_summary="Remove * 2.0 multiplier in fct_orders.sql",
        patched_files=[rel_path],
        confidence="high",
    )
    shadow = ShadowVerificationResult(
        passed=shadow_passed,
        run_id=run_id,
        worktree_path=wt_path,
        backend_name="remote_warehouse",
        changed_files=[rel_path],
        affected_dbt_models=["fct_orders"],
        dbt_run_ok=shadow_passed,
        dbt_test_ok=shadow_passed,
        data_diffs=[
            DataDiffSummary(
                table_name="fct_orders",
                key_column="order_id",
                prod_row_count=100,
                shadow_row_count=100,
                added_keys=[],
                removed_keys=[],
                changed_keys=["1", "2"],
                is_identical=False,
            )
        ],
        oracle_verdict=OracleVerdict(passed=shadow_passed, oracle_name="default"),
    )
    packet = ApprovalPacket(
        run_id=run_id,
        incident_id=incident_id,
        rca_report=rca,
        unified_diff=unified_diff,
        shadow_verification=shadow,
    )
    state = RunState(
        run_id=run_id,
        incident=IncidentInput(
            incident_id=incident_id,
            title=f"Alert storm for {incident_id}",
            summary="Revenue doubled in fct_orders",
            alerts=alerts or [],
            affected_assets=["fct_orders"],
            shared_ancestors=["int_orders_usd"],
        ),
        user_context=UserContext(role="de", resolution_mode="fix"),
        status="AWAITING_APPROVAL",
        patched_files=[rel_path],
        metadata={
            **({"worktree_path": wt_path} if wt_path else {}),
            "approval_packet": packet.model_dump(mode="json"),
        },
    )
    CheckpointStore(runs_dir, run_id).append("hitl_requested", state)
    return state


def test_manifest_promotion_config_validation_and_discovery(tmp_path: Path) -> None:
    """ManifestPromotionConfig validates strict git refs, labels, and manifest YAML loading."""
    default_cfg = ManifestPromotionConfig()
    assert default_cfg.strategy == "auto"
    assert default_cfg.remote == "origin"
    assert default_cfg.base_branch is None
    assert default_cfg.branch_prefix == "dataops-harness/"
    assert default_cfg.github_repo is None
    assert default_cfg.draft is False
    assert default_cfg.labels == []
    assert default_cfg.lock_timeout_seconds == 30.0

    normalized = ManifestPromotionConfig(
        strategy="github_pr",
        remote="  upstream  ",
        base_branch="  release/v2  ",
        branch_prefix="  team/fixes  ",
        github_repo="  acme/analytics_repo  ",
        draft=True,
        labels=["  bug  ", "dataops", "bug"],
        lock_timeout_seconds=12.5,
    )
    assert normalized.remote == "upstream"
    assert normalized.base_branch == "release/v2"
    assert normalized.branch_prefix == "team/fixes/"
    assert normalized.github_repo == "acme/analytics_repo"
    assert normalized.labels == ["bug", "dataops"]

    assert ManifestPromotionConfig(branch_prefix="team/fixes//").branch_prefix == "team/fixes/"

    with pytest.raises(ValidationError):
        ManifestPromotionConfig(unknown_key="nope")  # type: ignore[call-arg]

    for bad_prefix in (
        "",
        "   ",
        "/",
        "//",
        "/leading",
        "a..b/",
        "a//b/",
        "a b/",
        "a\tb/",
        "a\x00b/",
        ".hidden/",
        "foo./",
        "foo.lock/",
        "-bad/",
        "foo@{1}/",
        "a~b/",
    ):
        with pytest.raises(ValidationError):
            ManifestPromotionConfig(branch_prefix=bad_prefix)

    for bad_remote in ("", "  ", "-c", "bad remote", "a..b", "/tmp/bare", ".hidden", "r.lock"):
        with pytest.raises(ValidationError):
            ManifestPromotionConfig(remote=bad_remote)

    for bad_repo in ("", "   ", "only-owner", "a/b/c", "https://github.com/a/b", "a/.."):
        with pytest.raises(ValidationError):
            ManifestPromotionConfig(github_repo=bad_repo)

    with pytest.raises(ValidationError):
        ManifestPromotionConfig(labels=["ok", "   "])
    with pytest.raises(ValidationError):
        ManifestPromotionConfig(lock_timeout_seconds=0.0)

    repo = tmp_path / "manifest_repo"
    repo.mkdir()
    (repo / "dataops-harness.yaml").write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "promotion": {
                    "strategy": "github_pr",
                    "remote": "upstream",
                    "base_branch": "develop",
                    "branch_prefix": "auto/incidents",
                    "github_repo": "acme/lakehouse",
                    "draft": True,
                    "labels": ["dataops-harness", "auto-fix"],
                    "lock_timeout_seconds": 15.0,
                },
            }
        ),
        encoding="utf-8",
    )
    proj = discover_project(repo)
    assert proj.manifest.promotion.strategy == "github_pr"
    assert proj.manifest.promotion.remote == "upstream"
    assert proj.manifest.promotion.base_branch == "develop"
    assert proj.manifest.promotion.branch_prefix == "auto/incidents/"
    assert proj.manifest.promotion.github_repo == "acme/lakehouse"
    assert proj.manifest.promotion.draft is True
    assert proj.manifest.promotion.labels == ["dataops-harness", "auto-fix"]
    assert proj.manifest.promotion.lock_timeout_seconds == 15.0


def test_parse_github_repo_slug_and_incident_branch_names() -> None:
    """Slug parser and branch builder handle standard URLs, unsafe IDs, and git ref rules."""
    assert parse_github_repo_slug("https://github.com/owner/repo") == "owner/repo"
    assert parse_github_repo_slug("https://github.com/owner/repo.git") == "owner/repo"
    assert parse_github_repo_slug("https://user:ghp_tok@github.com/owner/repo.git") == "owner/repo"
    assert parse_github_repo_slug("git@github.com:owner/repo.git") == "owner/repo"
    assert parse_github_repo_slug("git@github.com:owner/repo") == "owner/repo"
    assert parse_github_repo_slug("ssh://git@github.com/owner/repo.git") == "owner/repo"
    assert parse_github_repo_slug("ssh://git@github.com:22/Owner.Org/My_Repo.git/") == "Owner.Org/My_Repo"

    for non_gh in (
        "",
        "   ",
        "https://gitlab.com/owner/repo.git",
        "git@bitbucket.org:owner/repo.git",
        "/tmp/bare-repo.git",
        "file:///tmp/bare-repo.git",
        "https://github.com/owner",
        "https://github.com/owner/repo/issues/1",
    ):
        assert parse_github_repo_slug(non_gh) is None

    assert build_incident_branch_name("inc-abc1234567") == "dataops-harness/inc-abc1234567"
    assert (
        build_incident_branch_name("INC_2026.01-a", prefix="team/fix/")
        == "team/fix/INC_2026.01-a"
    )

    unsafe_a = build_incident_branch_name("a/b")
    unsafe_b = build_incident_branch_name("a:b")
    assert unsafe_a != unsafe_b
    for unsafe_id in (
        "INC: 1/../foo bar@1",
        ".leadingdot",
        "trailingdot.",
        "inc.lock",
        "@{bad}~^?*:[\\",
        "x" * 240,
    ):
        branch = build_incident_branch_name(unsafe_id)
        assert len(branch) <= 200
        assert ".." not in branch
        assert not branch.endswith((".", ".lock"))
        proc = subprocess.run(
            ["git", "check-ref-format", f"refs/heads/{branch}"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Invalid branch {branch!r}: {proc.stderr}"

    with pytest.raises(ValueError):
        build_incident_branch_name("   ")
    with pytest.raises(ValueError):
        build_incident_branch_name("inc-1", prefix="no-slash")


def test_resolve_promotion_strategy_matrix(tmp_path: Path) -> None:
    """Strategy resolution honors override, manifest strategy, github_repo, and remote URL."""
    repo, _ = _init_repo_with_bare_remote(tmp_path, name="strat_repo")
    proj = discover_project(repo)
    assert resolve_promotion_strategy(proj, repo) == "local_replay"
    assert resolve_promotion_strategy(proj, repo, override_strategy="github_pr") == "github_pr"

    # Non-GitHub bare remote + github_repo set => github_pr under auto.
    (repo / "dataops-harness.yaml").write_text(
        "version: 1\npromotion:\n  github_repo: acme/warehouse\n",
        encoding="utf-8",
    )
    proj_repo_slug = discover_project(repo)
    assert resolve_promotion_strategy(proj_repo_slug, repo) == "github_pr"
    assert (
        resolve_promotion_strategy(proj_repo_slug, repo, override_strategy="local_replay")
        == "local_replay"
    )

    # Manifest explicit strategy=local_replay overrides github_repo and remote.
    (repo / "dataops-harness.yaml").write_text(
        "version: 1\npromotion:\n  strategy: local_replay\n  github_repo: acme/warehouse\n",
        encoding="utf-8",
    )
    assert resolve_promotion_strategy(discover_project(repo), repo) == "local_replay"

    # Auto with GitHub HTTPS remote URL => github_pr without explicit github_repo.
    (repo / "dataops-harness.yaml").write_text("version: 1\n", encoding="utf-8")
    _git(repo, "remote", "set-url", "origin", "https://github.com/acme/orders.git")
    assert resolve_promotion_strategy(discover_project(repo), repo) == "github_pr"


def test_render_pr_title_body_convergence_history_and_65kb_cap(tmp_path: Path) -> None:
    """PR body renders convergence metadata, RCA, Data Diff table, and enforces 65KB diff cap."""
    runs_dir = tmp_path / "runs"
    repo, _ = _init_repo_with_bare_remote(tmp_path, name="render_repo")
    st1 = _record_awaiting_run(
        repo,
        runs_dir,
        run_id="run-1",
        incident_id="inc-render123",
        alerts=[{"alert_id": "al-1"}, {"alert_id": "al-2"}],
        create_worktree=False,
    )
    pkt1 = ApprovalPacket.model_validate(st1.metadata["approval_packet"])
    title = render_promotion_pr_title(st1, pkt1)
    assert "\n" not in title
    assert "inc-render123" in title

    body1 = render_promotion_pr_body(
        st1,
        pkt1,
        commit_sha="1111111",
        branch_name="dataops-harness/inc-render123",
        base_branch="main",
    )
    assert "<!-- dataops-harness:incident=inc-render123 -->" in body1
    assert "<!-- dataops-harness:converged=" in body1
    assert "`run-1`" in body1 and "`al-1`" in body1 and "`al-2`" in body1
    assert "## RCA Report" in body1
    assert "`remote_warehouse`" in body1
    assert "| `fct_orders` | `order_id` | 100 | 100 | 0 | 0 | 2 | `False` |" in body1
    assert "```diff" in body1

    # Second run with overlapping alert ID merges cleanly without duplicates.
    st2 = _record_awaiting_run(
        repo,
        runs_dir,
        run_id="run-2",
        incident_id="inc-render123",
        alerts=[{"alert_id": "al-2"}, {"alert_id": "al-3"}],
        create_worktree=False,
    )
    pkt2 = ApprovalPacket.model_validate(st2.metadata["approval_packet"])
    body2 = render_promotion_pr_body(
        st2,
        pkt2,
        commit_sha="2222222",
        branch_name="dataops-harness/inc-render123",
        base_branch="main",
        prior_body=body1,
    )
    assert '"run_ids":["run-1","run-2"]' in body2
    assert '"alert_ids":["al-1","al-2","al-3"]' in body2
    # Idempotent re-render of run-2 against body2 does not duplicate IDs.
    body2_repeat = render_promotion_pr_body(
        st2,
        pkt2,
        commit_sha="2222222",
        branch_name="dataops-harness/inc-render123",
        base_branch="main",
        prior_body=body2,
    )
    assert '"run_ids":["run-1","run-2"]' in body2_repeat
    assert '"alert_ids":["al-1","al-2","al-3"]' in body2_repeat

    # Oversized diff (> 65,536 chars) truncates only the diff block and keeps structural markers.
    huge_diff = "--- a/models/marts/fct_orders.sql\n+++ b/models/marts/fct_orders.sql\n@@ -1 +1 @@\n+" + (
        "x" * 70_000
    )
    huge_pkt = pkt2.model_copy(update={"unified_diff": huge_diff})
    capped = render_promotion_pr_body(
        st2,
        huge_pkt,
        commit_sha="3333333",
        branch_name="dataops-harness/inc-render123",
        base_branch="main",
        prior_body=body1,
    )
    assert len(capped) <= GITHUB_PR_BODY_MAX_CHARS
    assert "<!-- dataops-harness:incident=inc-render123 -->" in capped
    assert '"run_ids":["run-1","run-2"]' in capped
    assert "| `fct_orders` | `order_id` |" in capped
    assert "diff truncated to fit GitHub 65,536-character PR body limit" in capped
    assert capped.rstrip().endswith("```\n<!-- dataops-harness:managed-end -->")


def _install_fake_gh_binary(tmp_path: Path, state_file: Path) -> Path:
    bin_dir = tmp_path / "fake_bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    gh_path = bin_dir / "gh"
    script = textwrap.dedent(
        f"""\
        #!{sys.executable}
        import json
        import sys
        from pathlib import Path

        state_path = Path({str(state_file)!r})
        data = json.loads(state_path.read_text(encoding="utf-8"))
        args = sys.argv[1:]
        data["invocations"].append(args)

        def save():
            state_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

        if data.get("fail_mode"):
            save()
            sys.stderr.write("simulated gh failure\\n")
            sys.exit(1)

        if data.get("bad_json"):
            save()
            sys.stdout.write("{{not-valid-json")
            sys.exit(0)

        def opt(flag):
            return args[args.index(flag) + 1] if flag in args else None

        if args[:2] == ["pr", "list"]:
            head = opt("--head")
            base = opt("--base")
            matches = [
                pr for pr in data["prs"]
                if (head is None or pr["headRefName"] == head)
                and (base is None or pr["baseRefName"] == base)
                and pr["state"] == "OPEN"
            ]
            save()
            sys.stdout.write(json.dumps(matches))
            sys.exit(0)

        if args[:2] == ["pr", "create"]:
            body = sys.stdin.read() if opt("--body-file") == "-" else ""
            repo = opt("--repo")
            num = data["next_num"]
            data["next_num"] += 1
            labels = [args[i + 1] for i, tok in enumerate(args) if tok == "--label"]
            rec = {{
                "number": num,
                "url": f"https://github.com/{{repo}}/pull/{{num}}",
                "title": opt("--title"),
                "body": body,
                "headRefName": opt("--head"),
                "baseRefName": opt("--base"),
                "state": "OPEN",
                "draft": "--draft" in args,
                "labels": labels,
                "isCrossRepository": False,
                "headRepositoryOwner": {{
                    "login": repo.split("/", 1)[0] if repo and "/" in repo else "",
                }},
            }}
            data["prs"].append(rec)
            save()
            sys.stdout.write(rec["url"] + "\\n")
            sys.exit(0)

        if args[:2] == ["pr", "edit"]:
            pr_num = int(args[2])
            body = sys.stdin.read() if opt("--body-file") == "-" else None
            title = opt("--title")
            for pr in data["prs"]:
                if pr["number"] == pr_num:
                    if title is not None:
                        pr["title"] = title
                    if body is not None:
                        pr["body"] = body
                    save()
                    sys.exit(0)
            sys.stderr.write("PR not found\\n")
            sys.exit(1)

        if args[:2] == ["pr", "view"]:
            ref = args[2]
            for pr in data["prs"]:
                if ref == pr["url"] or ref == str(pr["number"]):
                    save()
                    sys.stdout.write(json.dumps(pr))
                    sys.exit(0)
            sys.stderr.write("PR not found\\n")
            sys.exit(1)

        sys.stderr.write(f"unsupported args: {{args}}\\n")
        sys.exit(2)
        """
    )
    gh_path.write_text(script, encoding="utf-8")
    gh_path.chmod(gh_path.stat().st_mode | stat.S_IEXEC)
    state_file.write_text(
        json.dumps({"next_num": 1, "prs": [], "invocations": []}),
        encoding="utf-8",
    )
    return gh_path


def test_gh_cli_pull_request_client_subprocess_and_error_handling(tmp_path: Path) -> None:
    """GhCliPullRequestClient runs exact gh CLI subcommands, reads back PRs, and fails loudly."""
    state_file = tmp_path / "gh_state.json"
    gh_bin = _install_fake_gh_binary(tmp_path, state_file)
    client = GhCliPullRequestClient(gh_executable=str(gh_bin))

    assert (
        client.find_open_pr(
            repo_slug="acme/shop",
            head_branch="dataops-harness/inc-1",
            base_branch="main",
        )
        is None
    )

    created = client.create_pr(
        repo_slug="acme/shop",
        head_branch="dataops-harness/inc-1",
        base_branch="main",
        title="fix(dataops): inc-1",
        body="Body line 1\nBody line 2\n",
        draft=True,
        labels=["dataops", "auto-fix"],
    )
    assert created.number == 1
    assert created.url == "https://github.com/acme/shop/pull/1"
    assert created.body == "Body line 1\nBody line 2\n"

    # Inject a lower-number mismatch and higher-number match to test exact filtering + lowest pick.
    raw_state = json.loads(state_file.read_text(encoding="utf-8"))
    raw_state["prs"].append(
        {
            "number": 9,
            "url": "https://github.com/acme/shop/pull/9",
            "title": "dup",
            "body": "",
            "headRefName": "dataops-harness/inc-1",
            "baseRefName": "main",
            "state": "OPEN",
        }
    )
    state_file.write_text(json.dumps(raw_state), encoding="utf-8")
    found = client.find_open_pr(
        repo_slug="acme/shop",
        head_branch="dataops-harness/inc-1",
        base_branch="main",
    )
    assert found is not None and found.number == 1

    updated = client.update_pr(
        repo_slug="acme/shop",
        pr_number=1,
        title="fix(dataops): inc-1 revised",
        body="Updated PR body",
    )
    assert updated.title == "fix(dataops): inc-1 revised"
    assert updated.body == "Updated PR body"

    # Subprocess non-zero failure raises RuntimeError with stderr details.
    raw_state = json.loads(state_file.read_text(encoding="utf-8"))
    raw_state["fail_mode"] = True
    state_file.write_text(json.dumps(raw_state), encoding="utf-8")
    with pytest.raises(RuntimeError, match="simulated gh failure"):
        client.find_open_pr(repo_slug="acme/shop", head_branch="h", base_branch="main")

    # Malformed JSON raises RuntimeError.
    raw_state["fail_mode"] = False
    raw_state["bad_json"] = True
    state_file.write_text(json.dumps(raw_state), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Malformed JSON"):
        client.find_open_pr(repo_slug="acme/shop", head_branch="h", base_branch="main")


def test_repo_promotion_lock_reentrancy_and_process_timeout(tmp_path: Path) -> None:
    """repo_promotion_lock is re-entrant per thread, shared across worktrees, and times out."""
    repo, _ = _init_repo_with_bare_remote(tmp_path, name="lock_repo")
    runs_dir = tmp_path / "runs"
    wt = RunWorktreeManager.create(repo, runs_dir, "run-lock")

    with repo_promotion_lock(repo) as outer_lock, repo_promotion_lock(wt) as inner_lock:
        assert outer_lock == inner_lock
        assert outer_lock.is_file()

    # Cross-process exclusive lock contention raises TimeoutError.
    holder_script = textwrap.dedent(
        """\
        import sys, time
        from pathlib import Path
        from src.adapters.github_pr import repo_promotion_lock
        repo = Path(sys.argv[1])
        ready = Path(sys.argv[2])
        with repo_promotion_lock(repo, timeout_seconds=5.0):
            ready.write_text("locked", encoding="utf-8")
            time.sleep(1.5)
        """
    )
    ready_file = tmp_path / "lock_ready"
    proc = subprocess.Popen(
        [sys.executable, "-c", holder_script, str(repo), str(ready_file)],
        cwd=str(Path(__file__).resolve().parent.parent),
    )
    try:
        while not ready_file.is_file():
            assert proc.poll() is None
        with (
            pytest.raises(TimeoutError, match="exclusive repository promotion lock"),
            repo_promotion_lock(repo, timeout_seconds=0.15),
        ):
            pass
    finally:
        proc.wait(timeout=10)
    assert proc.returncode == 0


def test_github_pr_promotion_bare_remote_e2e_and_cli_external_repo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """External repo CLI `resume --approve` opens a PR without touching checkout or untracked files."""
    manifest_yaml = yaml.safe_dump(
        {
            "version": 1,
            "name": "billing-ext",
            "promotion": {
                "strategy": "github_pr",
                "github_repo": "acme/billing-ext",
                "draft": True,
                "labels": ["auto-fix", "dataops"],
            },
        }
    )
    repo, bare = _init_repo_with_bare_remote(tmp_path, name="billing_ext", manifest_yaml=manifest_yaml)
    # Leave production checkout on a local WIP branch with an untracked file.
    _git(repo, "checkout", "-b", "local-wip")
    untracked = repo / "notes.txt"
    untracked.write_text("keep me untouched\n", encoding="utf-8")
    head_before = _git(repo, "rev-parse", "HEAD")

    runs_dir = tmp_path / "runs"
    run_id = "run-cli-pr"
    _record_awaiting_run(
        repo,
        runs_dir,
        run_id=run_id,
        incident_id="inc-billing99",
        alerts=[{"alert_id": "al-billing-1"}],
    )
    rt_path = runtime_file_path(runs_dir, run_id)
    rt_path.write_text(
        RunRuntimeConfig(workspace=repo, runs_dir=runs_dir, resolution_mode="fix")
        .resolved()
        .model_dump_json(indent=2),
        encoding="utf-8",
    )

    state_file = tmp_path / "gh_cli_state.json"
    gh_bin = _install_fake_gh_binary(tmp_path, state_file)
    monkeypatch.setenv("PATH", f"{gh_bin.parent}:{os.environ.get('PATH', '')}")

    # Verify `cli_main(["resume", ..., "--approve"])` resolves persisted workspace + manifest.
    rc = cli_main(
        [
            "resume",
            run_id,
            "--approve",
            "--runs-dir",
            str(runs_dir),
        ]
    )
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["status"] == "RESOLVED"
    assert cli_out["promotion_mode"] == "github_pr"
    assert cli_out["branch_name"] == "dataops-harness/inc-billing99"
    assert cli_out["base_branch"] == "main"
    assert cli_out["pr_number"] == 1
    assert cli_out["pr_url"] == "https://github.com/acme/billing-ext/pull/1"
    assert cli_out["pr_action"] == "created"
    assert cli_out["dbt_run_ok"] is False
    assert cli_out["dbt_test_ok"] is False

    # Production checkout, branch, HEAD, SQL file, and untracked file remain untouched!
    assert _git(repo, "symbolic-ref", "--short", "HEAD") == "local-wip"
    assert _git(repo, "rev-parse", "HEAD") == head_before
    assert "* 2.0" in (repo / "models" / "marts" / "fct_orders.sql").read_text(encoding="utf-8")
    assert untracked.read_text(encoding="utf-8") == "keep me untouched\n"
    assert not (runs_dir / run_id / "worktree").exists()
    assert not (runs_dir / run_id / ".promo_worktree").exists()

    # Bare remote contains the pushed remediation commit with fixed SQL.
    pushed_sql = _git(bare, "show", "refs/heads/dataops-harness/inc-billing99:models/marts/fct_orders.sql")
    assert "* 2.0" not in pushed_sql
    assert "10.0 AS amount_usd" in pushed_sql

    # Fake gh received --draft and --label flags and recorded full PR body.
    gh_state = json.loads(state_file.read_text(encoding="utf-8"))
    assert len(gh_state["prs"]) == 1
    assert gh_state["prs"][0]["draft"] is True
    assert gh_state["prs"][0]["labels"] == ["auto-fix", "dataops"]
    assert "<!-- dataops-harness:incident=inc-billing99 -->" in gh_state["prs"][0]["body"]

    # OTel span records promotion metadata.
    spans = JsonlTraceExporter(runs_dir, run_id).read_spans()
    promo_span = next(sp for sp in spans if sp.name == "dataops.hitl.promote")
    assert promo_span.attributes["promotion_mode"] == "github_pr"
    assert promo_span.attributes["branch_name"] == "dataops-harness/inc-billing99"
    assert promo_span.attributes["pr_number"] == 1
    assert promo_span.attributes["pr_action"] == "created"


def test_alert_storm_root_cause_pr_convergence_identical_revised_and_base_advanced(
    tmp_path: Path,
) -> None:
    """Alert Storms sharing root cause converge to one PR across identical, revised, and rebased fixes."""
    # 1. Verify root-cause aggregator produces identical incident_id across delayed storms.
    lineage_repo = tmp_path / "lin"
    (lineage_repo / "spark_jobs").mkdir(parents=True)
    (lineage_repo / "spark_jobs" / "lineage.yaml").write_text(
        textwrap.dedent(
            """\
            assets:
              int_orders_usd:
                engine: dbt
                layer: intermediate
                upstream: []
              fct_daily_gmv:
                engine: dbt
                layer: mart
                upstream: [int_orders_usd]
              dim_user_ltv:
                engine: dbt
                layer: mart
                upstream: [int_orders_usd]
            """
        ),
        encoding="utf-8",
    )
    agg = AlertStormAggregator(LineageAdapter.from_workspace(lineage_repo))
    t0 = datetime(2026, 12, 1, 10, 0, 0, tzinfo=UTC)
    storm1 = agg.ingest(
        [
            RawAlert(alert_id="s1-gmv", asset="fct_daily_gmv", timestamp=t0),
            RawAlert(alert_id="s1-ltv", asset="dim_user_ltv", timestamp=t0 + timedelta(seconds=30)),
        ]
    )
    storm2 = agg.ingest(
        [
            RawAlert(
                alert_id="s2-gmv",
                asset="fct_daily_gmv",
                timestamp=t0 + timedelta(hours=1),
            ),
            RawAlert(
                alert_id="s2-ltv",
                asset="dim_user_ltv",
                timestamp=t0 + timedelta(hours=1, seconds=20),
            ),
        ]
    )
    storm3_direct = agg.ingest(
        [
            RawAlert(
                alert_id="s3-direct-root",
                asset="int_orders_usd",
                timestamp=t0 + timedelta(hours=2),
            )
        ]
    )
    assert len(storm1) == 1 and len(storm2) == 1 and len(storm3_direct) == 1
    assert storm1[0].root_cause_candidates == ["int_orders_usd"]
    assert storm2[0].root_cause_candidates == ["int_orders_usd"]
    assert storm3_direct[0].root_cause_candidates == ["int_orders_usd"]
    assert storm1[0].incident_id == storm2[0].incident_id == storm3_direct[0].incident_id
    incident_id = storm1[0].incident_id

    # 2. Drive PR promotion across Storm 1, Storm 2a (identical tree), Storm 2b (revised fix), Storm 3 (base advanced).
    manifest_yaml = "version: 1\npromotion:\n  strategy: github_pr\n  github_repo: acme/core\n"
    repo, bare = _init_repo_with_bare_remote(
        tmp_path, name="storm_repo", manifest_yaml=manifest_yaml, set_origin_head=False
    )
    runs_dir = tmp_path / "runs"
    pr_client = InMemoryPullRequestClient()
    svc = PromotionService(
        repo,
        runs_dir,
        shadow_backend=_NonReplayShadowBackend(),
        pr_client=pr_client,  # type: ignore[arg-type]
    )

    _record_awaiting_run(
        repo,
        runs_dir,
        run_id="run-storm-1",
        incident_id=incident_id,
        alerts=[{"alert_id": "s1-gmv"}, {"alert_id": "s1-ltv"}],
    )
    res1 = svc.approve("run-storm-1")
    assert res1.pr_action == "created" and res1.pr_number == 1
    branch_ref = f"refs/heads/{res1.branch_name}"
    sha_after_1 = _git(bare, "rev-parse", branch_ref)
    assert res1.commit_sha == sha_after_1

    # Storm 2a: identical fix -> reuses remote branch SHA without pushing a redundant commit.
    _record_awaiting_run(
        repo,
        runs_dir,
        run_id="run-storm-2a",
        incident_id=incident_id,
        alerts=[{"alert_id": "s2-gmv"}, {"alert_id": "s2-ltv"}],
    )
    res2a = svc.approve("run-storm-2a")
    assert res2a.pr_action == "updated" and res2a.pr_number == 1
    assert res2a.commit_sha == sha_after_1
    assert _git(bare, "rev-parse", branch_ref) == sha_after_1
    assert '"run_ids":["run-storm-1","run-storm-2a"]' in pr_client.prs[0].body
    assert '"alert_ids":["s1-gmv","s1-ltv","s2-gmv","s2-ltv"]' in pr_client.prs[0].body

    # Storm 2b: revised fix on same base -> fast-forward commit on top of sha_after_1.
    _record_awaiting_run(
        repo,
        runs_dir,
        run_id="run-storm-2b",
        incident_id=incident_id,
        new_text="SELECT 1 AS order_id, ROUND(10.0, 2) AS amount_usd\n",
        alerts=[{"alert_id": "s2b-gmv"}],
    )
    res2b = svc.approve("run-storm-2b")
    assert res2b.pr_action == "updated" and res2b.pr_number == 1
    sha_after_2b = _git(bare, "rev-parse", branch_ref)
    assert sha_after_2b != sha_after_1
    assert _git(bare, "rev-parse", f"{branch_ref}^") == sha_after_1
    assert len(pr_client.prs) == 1

    # Storm 3: base branch advances on remote -> force-with-lease onto new base SHA.
    adv_clone = tmp_path / "adv_clone"
    subprocess.run(
        ["git", "clone", str(bare), str(adv_clone)],
        check=True,
        capture_output=True,
        text=True,
    )
    _git(adv_clone, "config", "user.name", "Other")
    _git(adv_clone, "config", "user.email", "other@example.com")
    (adv_clone / "README.md").write_text("unrelated main advance\n", encoding="utf-8")
    _git(adv_clone, "add", "README.md")
    _git(adv_clone, "commit", "-m", "advance main")
    _git(adv_clone, "push", "origin", "main")
    new_main_sha = _git(bare, "rev-parse", "refs/heads/main")

    _record_awaiting_run(
        repo,
        runs_dir,
        run_id="run-storm-3",
        incident_id=incident_id,
        new_text="SELECT 1 AS order_id, COALESCE(10.0, 0.0) AS amount_usd\n",
        alerts=[{"alert_id": "s3-gmv"}],
    )
    res3 = svc.approve("run-storm-3")
    assert res3.pr_action == "updated" and res3.pr_number == 1
    sha_after_3 = _git(bare, "rev-parse", branch_ref)
    assert _git(bare, "rev-parse", f"{branch_ref}^") == new_main_sha
    assert _git(bare, "show", f"{sha_after_3}:README.md") == "unrelated main advance"
    assert '"run_ids":["run-storm-1","run-storm-2a","run-storm-2b","run-storm-3"]' in pr_client.prs[0].body


def test_pr_promotion_failure_safety_patch_escape_and_concurrent_approvals(
    tmp_path: Path,
) -> None:
    """Escaping diffs fail safely, transient PR errors keep AWAITING_APPROVAL, and locks serialize."""
    manifest_yaml = "version: 1\npromotion:\n  strategy: github_pr\n  github_repo: acme/safe\n"
    repo, bare = _init_repo_with_bare_remote(tmp_path, name="safe_repo", manifest_yaml=manifest_yaml)
    runs_dir = tmp_path / "runs"
    head_before = _git(repo, "rev-parse", "HEAD")

    # 1. Path escape rejected before any remote or PR mutation.
    bad_diff = (
        "--- a/../outside.sql\n"
        "+++ b/../outside.sql\n"
        "@@ -1 +1 @@\n-old\n+new\n"
    )
    _record_awaiting_run(
        repo,
        runs_dir,
        run_id="run-escape",
        incident_id="inc-escape",
        override_diff=bad_diff,
        create_worktree=False,
    )
    pr_client = InMemoryPullRequestClient(fail_on_create=True)
    svc_fail = PromotionService(repo, runs_dir, pr_client=pr_client)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="escapes production workspace"):
        svc_fail.approve("run-escape")
    assert pr_client.calls == []

    # 2. PR API failure preserves AWAITING_APPROVAL, cleans .promo_worktree, and allows idempotent retry.
    _record_awaiting_run(repo, runs_dir, run_id="run-retry", incident_id="inc-retry1")
    with pytest.raises(RuntimeError, match="Simulated GitHub API outage"):
        svc_fail.approve("run-retry", cleanup_worktree=False)
    assert CheckpointStore(runs_dir, "run-retry").load_latest().status == "AWAITING_APPROVAL"
    assert not (runs_dir / "run-retry" / ".promo_worktree").exists()
    assert _git(repo, "rev-parse", "HEAD") == head_before
    pushed_sha_before_retry = _git(bare, "rev-parse", "refs/heads/dataops-harness/inc-retry1")

    pr_client.fail_on_create = False
    retry_res = svc_fail.approve("run-retry")
    assert retry_res.status == "RESOLVED"
    assert retry_res.commit_sha == pushed_sha_before_retry
    assert retry_res.pr_action == "created"
    assert len(pr_client.prs) == 1

    # 3. Concurrent approvals for the same incident serialize cleanly without duplicate PRs.
    _record_awaiting_run(repo, runs_dir, run_id="run-conc-1", incident_id="inc-conc")
    _record_awaiting_run(repo, runs_dir, run_id="run-conc-2", incident_id="inc-conc")
    conc_client = InMemoryPullRequestClient()
    svc_conc = PromotionService(repo, runs_dir, pr_client=conc_client)  # type: ignore[arg-type]

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(svc_conc.approve, "run-conc-1")
        f2 = pool.submit(svc_conc.approve, "run-conc-2")
        r1 = f1.result()
        r2 = f2.result()

    assert len(conc_client.prs) == 1
    assert sorted([r1.pr_action or "", r2.pr_action or ""]) == ["created", "updated"]
    assert r1.pr_number == r2.pr_number == 1


def test_local_replay_retention_and_adr0004_six_tools_unchanged(tmp_path: Path) -> None:
    """Auto strategy stays local_replay without GitHub remote/slug, and ToolRegistry keeps 6 tools."""
    repo = tmp_path / "local_only"
    (repo / "models").mkdir(parents=True)
    (repo / "models" / "m.sql").write_text("SELECT 1\n", encoding="utf-8")
    (repo / "dataops-harness.yaml").write_text(
        "version: 1\nshadow:\n  backend: duckdb\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "t@e.com")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init")

    assert resolve_promotion_strategy(discover_project(repo), repo) == "local_replay"
    assert [t.name for t in ToolRegistry(repo).definitions()] == [
        "read_file",
        "grep_search",
        "query_lineage",
        "run_sql_readonly",
        "git_inspect",
        "apply_patch",
    ]


def test_patch_parser_hunk_sql_comments_and_spaces_e2e(tmp_path: Path) -> None:
    """Hunk SQL comment removals and spaced filenames parse safely and promote E2E."""
    sql_patch = (
        "diff --git a/models/my orders.sql b/models/my orders.sql\n"
        "index 1111111..2222222 100644\n"
        "--- a/models/my orders.sql\n"
        "+++ b/models/my orders.sql\n"
        "@@ -1,3 +1,1 @@\n"
        "--- old comment\n"
        "--- ../escape\n"
        " SELECT 1 AS order_id\n"
    )
    assert extract_raw_patch_paths(sql_patch) == ["models/my orders.sql"]

    rename_patch = (
        "diff --git a/models/old name.sql b/models/new name.sql\n"
        "similarity index 100%\n"
        "rename from models/old name.sql\n"
        "rename to models/new name.sql\n"
    )
    assert extract_raw_patch_paths(rename_patch) == [
        "models/old name.sql",
        "models/new name.sql",
    ]

    empty_spaced_patch = (
        "diff --git a/models/empty name.sql b/models/empty name.sql\n"
        "new file mode 100644\n"
        "index 0000000..e69de29\n"
    )
    assert extract_raw_patch_paths(empty_spaced_patch) == ["models/empty name.sql"]

    c_quoted_patch = (
        'diff --git "a/models/my\\torders.sql" "b/models/my\\torders.sql"\n'
        '--- "a/models/my\\torders.sql"\n'
        '+++ "b/models/my\\torders.sql"\n'
        "@@ -1 +1 @@\n"
        "-SELECT 0\n"
        "+SELECT 1\n"
    )
    assert extract_raw_patch_paths(c_quoted_patch) == ["models/my\torders.sql"]

    # E2E PR promotion on a file with spaces and SQL comment removals.
    manifest_yaml = "version: 1\npromotion:\n  strategy: github_pr\n  github_repo: acme/spaces\n"
    repo, bare = _init_repo_with_bare_remote(
        tmp_path, name="spaces_repo", manifest_yaml=manifest_yaml
    )
    old_sql = "-- old comment\n-- ../escape\nSELECT 1 AS order_id\n"
    new_sql = "SELECT 1 AS order_id\n"
    spaced_rel = "models/my orders.sql"
    (repo / spaced_rel).write_text(old_sql, encoding="utf-8")
    _git(repo, "add", spaced_rel)
    _git(repo, "commit", "-m", "add spaced sql")
    _git(repo, "push", "origin", "main")

    runs_dir = tmp_path / "runs"
    _record_awaiting_run(
        repo,
        runs_dir,
        run_id="run-spaces",
        incident_id="inc-spaces",
        rel_path=spaced_rel,
        old_text=old_sql,
        new_text=new_sql,
    )
    pr_client = InMemoryPullRequestClient()
    svc = PromotionService(repo, runs_dir, pr_client=pr_client)  # type: ignore[arg-type]
    res = svc.approve("run-spaces")
    assert res.status == "RESOLVED"
    assert res.applied_files == [spaced_rel]
    pushed_sql = _git(bare, "show", f"refs/heads/{res.branch_name}:{spaced_rel}")
    assert pushed_sql == new_sql.rstrip("\n")


def test_symlink_submodule_rejection_and_diverged_prod_checkout(tmp_path: Path) -> None:
    """Reject symlink/submodule patches and tolerate diverged prod checkouts or dangling symlinks."""
    bad_patches = [
        (
            "diff --git a/models/sym b/models/sym\n"
            "index 1111111..2222222 120000\n"
            "--- a/models/sym\n"
            "+++ b/models/sym\n"
            "@@ -1 +1 @@\n"
            "-old_target\n"
            "+/etc/passwd\n"
        ),
        (
            "diff --git a/models/sub b/models/sub\n"
            "new file mode 160000\n"
            "index 0000000..1111111\n"
            "--- /dev/null\n"
            "+++ b/models/sub\n"
            "@@ -0,0 +1 @@\n"
            "+Subproject commit 1111111111111111111111111111111111111111\n"
        ),
        (
            "diff --git a/models/sub b/models/sub\n"
            "index 1111111..2222222 160000\n"
            "--- a/models/sub\n"
            "+++ b/models/sub\n"
            "@@ -1 +1 @@\n"
            "-Subproject commit 1111111111111111111111111111111111111111\n"
            "+Subproject commit 2222222222222222222222222222222222222222\n"
        ),
    ]
    for patch_text in bad_patches:
        with pytest.raises(PermissionError, match="Symbolic link or submodule"):
            extract_raw_patch_paths(patch_text)

    # Even if a crafted diff strips `index ... 120000`, staging an existing symlink is blocked.
    manifest_yaml = "version: 1\npromotion:\n  strategy: github_pr\n  github_repo: acme/sym\n"
    repo, bare = _init_repo_with_bare_remote(tmp_path, name="sym_repo", manifest_yaml=manifest_yaml)
    sym_path = repo / "models" / "tracked_sym"
    os.symlink("marts/fct_orders.sql", sym_path)
    _git(repo, "add", "models/tracked_sym")
    _git(repo, "commit", "-m", "add tracked symlink")
    _git(repo, "push", "origin", "main")

    runs_dir = tmp_path / "runs"
    stripped_sym_diff = (
        "--- a/models/tracked_sym\n"
        "+++ b/models/tracked_sym\n"
        "@@ -1 +1 @@\n"
        "-marts/fct_orders.sql\n"
        "\\ No newline at end of file\n"
        "+/etc/passwd\n"
        "\\ No newline at end of file\n"
    )
    _record_awaiting_run(
        repo,
        runs_dir,
        run_id="run-sym-mod",
        incident_id="inc-sym-mod",
        rel_path="models/tracked_sym",
        override_diff=stripped_sym_diff,
        create_worktree=False,
    )
    pr_client = InMemoryPullRequestClient()
    svc = PromotionService(repo, runs_dir, pr_client=pr_client)  # type: ignore[arg-type]
    with pytest.raises(PermissionError, match="Symbolic link"):
        svc.approve("run-sym-mod")
    assert pr_client.calls == []
    assert CheckpointStore(runs_dir, "run-sym-mod").load_latest().status == "AWAITING_APPROVAL"

    # Diverged prod_workspace: local branch deletes a file on main and holds a dangling symlink,
    # yet PR promotion targeting the file on main succeeds cleanly without touching prod_workspace.
    main_only_rel = "models/marts/only_on_main.sql"
    old_main_sql = "SELECT 100 AS v\n"
    new_main_sql = "SELECT 200 AS v\n"
    (repo / main_only_rel).write_text(old_main_sql, encoding="utf-8")
    _git(repo, "add", main_only_rel)
    _git(repo, "commit", "-m", "add main-only model")
    _git(repo, "push", "origin", "main")

    _git(repo, "checkout", "-b", "diverged-local")
    (repo / main_only_rel).unlink()
    _git(repo, "rm", main_only_rel)
    _git(repo, "commit", "-m", "remove locally on diverged branch")
    os.symlink("/nonexistent/outside_target", repo / "models" / "dangling_link")

    _record_awaiting_run(
        repo,
        runs_dir,
        run_id="run-diverged",
        incident_id="inc-diverged",
        rel_path=main_only_rel,
        old_text=old_main_sql,
        new_text=new_main_sql,
        create_worktree=False,
    )
    res_div = svc.approve("run-diverged")
    assert res_div.status == "RESOLVED"
    assert _git(bare, "show", f"refs/heads/{res_div.branch_name}:{main_only_rel}") == new_main_sql.rstrip("\n")
    assert not (repo / main_only_rel).exists()
    assert (repo / "models" / "dangling_link").is_symlink()


def test_credentialed_remote_url_redacted_across_errors_traces_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Credentialed remote URLs are redacted in ValueError, RuntimeError, traces.jsonl, and CLI stderr."""
    secret = "ghp_SUPERSECRET"
    cred_url = f"https://oauth2:{secret}@github.enterprise.local/acme/repo.git"
    assert redact_url_credentials(cred_url) == "https://***@github.enterprise.local/acme/repo.git"

    manifest_yaml = "version: 1\npromotion:\n  strategy: github_pr\n"
    repo, _ = _init_repo_with_bare_remote(
        tmp_path, name="cred_repo", manifest_yaml=manifest_yaml, set_origin_head=False
    )
    _git(repo, "remote", "set-url", "origin", cred_url)

    runs_dir = tmp_path / "runs"
    _record_awaiting_run(
        repo,
        runs_dir,
        run_id="run-cred-val",
        incident_id="inc-cred-val",
        create_worktree=False,
    )
    rt_path = runtime_file_path(runs_dir, "run-cred-val")
    rt_path.write_text(
        RunRuntimeConfig(workspace=repo, runs_dir=runs_dir, resolution_mode="fix")
        .resolved()
        .model_dump_json(indent=2),
        encoding="utf-8",
    )

    svc = PromotionService(repo, runs_dir)
    with pytest.raises(ValueError) as exc_info:
        svc.approve("run-cred-val")
    assert secret not in str(exc_info.value)
    assert "https://***@github.enterprise.local/acme/repo.git" in str(exc_info.value)

    rc = cli_main(["resume", "run-cred-val", "--approve", "--runs-dir", str(runs_dir)])
    assert rc == 1
    stderr = capsys.readouterr().err
    assert secret not in stderr
    assert "https://***@github.enterprise.local/acme/repo.git" in stderr

    traces_text = JsonlTraceExporter(runs_dir, "run-cred-val").traces_path.read_text(
        encoding="utf-8"
    )
    assert secret not in traces_text
    assert "***@" in traces_text

    # Unreachable credentialed remote failing inside _run_git also redacts credentials.
    (repo / "dataops-harness.yaml").write_text(
        "version: 1\npromotion:\n  strategy: github_pr\n  github_repo: acme/repo\n  base_branch: main\n",
        encoding="utf-8",
    )
    _git(repo, "remote", "set-url", "origin", f"https://oauth2:{secret}@127.0.0.1:1/acme/repo.git")
    _record_awaiting_run(
        repo,
        runs_dir,
        run_id="run-cred-git",
        incident_id="inc-cred-git",
        create_worktree=False,
    )
    svc_git = PromotionService(
        repo,
        runs_dir,
        pr_client=InMemoryPullRequestClient(),  # type: ignore[arg-type]
    )
    with pytest.raises(RuntimeError) as git_exc:
        svc_git.approve("run-cred-git")
    assert secret not in str(git_exc.value)
    assert secret not in JsonlTraceExporter(runs_dir, "run-cred-git").traces_path.read_text(
        encoding="utf-8"
    )

    # GhCliPullRequestClient redacts credentialed URLs surfaced in gh stderr.
    bad_gh = tmp_path / "bad_gh"
    bad_gh.write_text(
        f"#!{sys.executable}\nimport sys\nsys.stderr.write('remote https://x-access-token:{secret}@github.com/acme/repo.git rejected\\n')\nsys.exit(1)\n",
        encoding="utf-8",
    )
    bad_gh.chmod(bad_gh.stat().st_mode | stat.S_IEXEC)
    gh_client = GhCliPullRequestClient(gh_executable=str(bad_gh))
    with pytest.raises(RuntimeError) as gh_exc:
        gh_client.find_open_pr(repo_slug="acme/repo", head_branch="h", base_branch="main")
    assert secret not in str(gh_exc.value)
    assert "https://***@github.com/acme/repo.git" in str(gh_exc.value)
    monkeypatch.undo()


def test_concurrent_approve_same_run_id_serializes_atomically(tmp_path: Path) -> None:
    """Two concurrent approve() calls on the exact same run_id allow strictly one promotion."""
    manifest_yaml = "version: 1\npromotion:\n  strategy: github_pr\n  github_repo: acme/race\n"
    repo, _ = _init_repo_with_bare_remote(tmp_path, name="race_repo", manifest_yaml=manifest_yaml)
    runs_dir = tmp_path / "runs"
    _record_awaiting_run(repo, runs_dir, run_id="run-same-conc", incident_id="inc-same-conc")

    class _SlowCreateClient(InMemoryPullRequestClient):
        def create_pr(self, **kwargs: Any) -> PullRequestRecord:
            time.sleep(0.05)
            return super().create_pr(**kwargs)

    pr_client = _SlowCreateClient()
    svc = PromotionService(repo, runs_dir, pr_client=pr_client)  # type: ignore[arg-type]

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(svc.approve, "run-same-conc")
        f2 = pool.submit(svc.approve, "run-same-conc")
        outcomes: list[Any] = []
        errors: list[Exception] = []
        for fut in (f1, f2):
            try:
                outcomes.append(fut.result())
            except ValueError as exc:
                errors.append(exc)

    assert len(outcomes) == 1
    assert outcomes[0].status == "RESOLVED"
    assert len(errors) == 1
    assert isinstance(errors[0], ValueError)
    assert "expected 'AWAITING_APPROVAL'" in str(errors[0])

    assert len(pr_client.prs) == 1
    assert [name for name, _payload in pr_client.calls] == ["find_open_pr", "create_pr"]
    events = CheckpointStore(runs_dir, "run-same-conc").read_events()
    promoted_events = [ev for ev in events if ev.get("event_type") == "run_promoted"]
    assert len(promoted_events) == 1


def test_pr_rendering_dynamic_fence_oversized_evidence_newlines_and_human_notes(
    tmp_path: Path,
) -> None:
    """Dynamic backtick fences, >65KB evidence truncation, newline escaping, and human notes hold."""
    runs_dir = tmp_path / "runs"
    repo, _ = _init_repo_with_bare_remote(tmp_path, name="fence_repo")
    nested_fence_diff = (
        "--- a/docs/fix.md\n"
        "+++ b/docs/fix.md\n"
        "@@ -1 +1,3 @@\n"
        "+```python\n"
        "+print('hello')\n"
        "+```\n"
    )
    st = _record_awaiting_run(
        repo,
        runs_dir,
        run_id="run-fence",
        incident_id="inc-line1\n-->\nevil",
        override_diff=nested_fence_diff,
        create_worktree=False,
    )
    pkt = ApprovalPacket.model_validate(st.metadata["approval_packet"])

    title = render_promotion_pr_title(st, pkt)
    assert "\n" not in title and "\r" not in title
    assert "inc-line1 - - > evil" not in title  # sanity: normalized incident id
    assert "inc-line1 --> evil" in title

    body_with_nested = render_promotion_pr_body(
        st,
        pkt,
        commit_sha="aaaa111",
        branch_name="dataops-harness/inc-fence",
        base_branch="main",
    )
    assert "<!-- dataops-harness:managed-start -->" in body_with_nested
    assert "<!-- dataops-harness:managed-end -->" in body_with_nested
    assert "````diff\n" in body_with_nested
    assert "\n````\n<!-- dataops-harness:managed-end -->" in body_with_nested
    assert body_with_nested.count("````") == 2
    incident_line = next(
        line
        for line in body_with_nested.splitlines()
        if line.startswith("<!-- dataops-harness:incident=")
    )
    assert incident_line.endswith("-->")
    assert "- -\\u003e" in incident_line

    # Human notes outside managed-start/managed-end survive updates idempotently.
    human_edited = (
        "## Pre-check Note\n- [x] Backfill scheduled\n\n"
        + body_with_nested
        + "\n## Reviewer Checklist\n- [x] Confirmed mart reconciliation\n"
    )
    st_next = _record_awaiting_run(
        repo,
        runs_dir,
        run_id="run-fence-2",
        incident_id="inc-line1\n-->\nevil",
        override_diff=nested_fence_diff,
        create_worktree=False,
    )
    pkt_next = ApprovalPacket.model_validate(st_next.metadata["approval_packet"])
    updated_body = render_promotion_pr_body(
        st_next,
        pkt_next,
        commit_sha="bbbb222",
        branch_name="dataops-harness/inc-fence",
        base_branch="main",
        prior_body=human_edited,
    )
    assert "## Pre-check Note" in updated_body
    assert "## Reviewer Checklist" in updated_body
    assert "- [x] Confirmed mart reconciliation" in updated_body
    assert updated_body.index("<!-- dataops-harness:managed-end -->") < updated_body.index(
        "## Reviewer Checklist"
    )
    # Idempotent second render preserves exact human notes once without duplication.
    updated_repeat = render_promotion_pr_body(
        st_next,
        pkt_next,
        commit_sha="bbbb222",
        branch_name="dataops-harness/inc-fence",
        base_branch="main",
        prior_body=updated_body,
    )
    assert updated_repeat == updated_body

    # Legacy PR body lacking managed-start/managed-end still preserves human notes outside diff.
    legacy_prior = (
        "## Legacy Reviewer Intro\nKeep me!\n\n"
        + body_with_nested.replace("<!-- dataops-harness:managed-start -->\n", "").replace(
            "\n<!-- dataops-harness:managed-end -->", ""
        )
        + "\n## Legacy Footer Note\n- [x] Approved by DE\n"
    )
    migrated_body = render_promotion_pr_body(
        st_next,
        pkt_next,
        commit_sha="bbbb222",
        branch_name="dataops-harness/inc-fence",
        base_branch="main",
        prior_body=legacy_prior,
    )
    assert "## Legacy Reviewer Intro" in migrated_body
    assert "## Legacy Footer Note" in migrated_body
    assert migrated_body.count("<!-- dataops-harness:incident=") == 1

    # >65KB rca.evidence triggers metadata truncation before opening any diff block, keeping fences balanced.
    huge_rca = pkt_next.rca_report.model_copy(update={"evidence": ["x" * 70_000]})
    huge_meta_pkt = pkt_next.model_copy(update={"rca_report": huge_rca})
    truncated_meta_body = render_promotion_pr_body(
        st_next,
        huge_meta_pkt,
        commit_sha="cccc333",
        branch_name="dataops-harness/inc-fence",
        base_branch="main",
        prior_body=updated_body,
    )
    assert len(truncated_meta_body) <= GITHUB_PR_BODY_MAX_CHARS
    assert "<!-- dataops-harness:managed-start -->" in truncated_meta_body
    assert "<!-- dataops-harness:incident=" in truncated_meta_body
    assert "<!-- dataops-harness:converged=" in truncated_meta_body
    assert "<!-- dataops-harness:managed-end -->" in truncated_meta_body
    assert "## Reviewer Checklist" in truncated_meta_body
    assert "````diff" not in truncated_meta_body
    assert "```diff" not in truncated_meta_body
    assert truncated_meta_body.count("```") == 0


def test_closed_pr_branch_reset_vs_crash_retry_and_unsorted_alert_ids(tmp_path: Path) -> None:
    """Closed PR resets branch to 1 commit ahead of base; crash-retry reuses pushed commit; alert_ids sort."""
    manifest_yaml = "version: 1\npromotion:\n  strategy: github_pr\n  github_repo: acme/closed\n"
    repo, bare = _init_repo_with_bare_remote(tmp_path, name="closed_repo", manifest_yaml=manifest_yaml)
    base_sha = _git(bare, "rev-parse", "refs/heads/main")
    runs_dir = tmp_path / "runs"

    pr_client = InMemoryPullRequestClient()
    svc = PromotionService(repo, runs_dir, pr_client=pr_client)  # type: ignore[arg-type]

    # 1. Open PR #1 with two commits (initial + fast-forward revision).
    _record_awaiting_run(
        repo,
        runs_dir,
        run_id="run-open-1",
        incident_id="inc-closed-flow",
    )
    res1 = svc.approve("run-open-1")
    assert res1.pr_number == 1 and res1.pr_action == "created"

    _record_awaiting_run(
        repo,
        runs_dir,
        run_id="run-open-2",
        incident_id="inc-closed-flow",
        new_text="SELECT 1 AS order_id, ROUND(10.0, 2) AS amount_usd\n",
    )
    res2 = svc.approve("run-open-2")
    assert res2.pr_number == 1 and res2.pr_action == "updated"
    branch_ref = f"refs/heads/{res2.branch_name}"
    assert int(_git(bare, "rev-list", "--count", f"{base_sha}..{branch_ref}")) == 2

    # 2. Close PR #1, then approve a new run for the same branch -> resets via lease to 1 commit on base_sha.
    pr_client.prs[0] = pr_client.prs[0].model_copy(update={"state": "CLOSED"})
    _record_awaiting_run(
        repo,
        runs_dir,
        run_id="run-reopen-3",
        incident_id="inc-closed-flow",
        new_text="SELECT 1 AS order_id, ROUND(10.0, 2) AS amount_usd\n",
    )
    res3 = svc.approve("run-reopen-3")
    assert res3.pr_number == 2 and res3.pr_action == "created"
    assert int(_git(bare, "rev-list", "--count", f"{base_sha}..{branch_ref}")) == 1
    assert _git(bare, "rev-parse", f"{branch_ref}^") == base_sha

    # 3. Crash-retry idempotency: create_pr fails after pushing 1-parent commit on base_sha;
    #    retrying approve() reuses the pushed commit without invoking git push again.
    crash_client = InMemoryPullRequestClient(fail_on_create=True)
    svc_crash = PromotionService(repo, runs_dir, pr_client=crash_client)  # type: ignore[arg-type]
    _record_awaiting_run(
        repo,
        runs_dir,
        run_id="run-crash-1",
        incident_id="inc-crash-reuse",
    )
    with pytest.raises(RuntimeError, match="Simulated GitHub API outage"):
        svc_crash.approve("run-crash-1", cleanup_worktree=False)
    crash_branch_ref = "refs/heads/dataops-harness/inc-crash-reuse"
    pushed_sha = _git(bare, "rev-parse", crash_branch_ref)
    assert _git(bare, "rev-parse", f"{crash_branch_ref}^") == base_sha

    # Block any git push via pre-receive hook to prove retry does not push again.
    hook_path = bare / "hooks" / "pre-receive"
    hook_path.write_text(
        f"#!{sys.executable}\nimport sys\nsys.stderr.write('push forbidden on retry\\n')\nsys.exit(1)\n",
        encoding="utf-8",
    )
    hook_path.chmod(hook_path.stat().st_mode | stat.S_IEXEC)

    crash_client.fail_on_create = False
    retry_res = svc_crash.approve("run-crash-1")
    assert retry_res.status == "RESOLVED"
    assert retry_res.pr_action == "created"
    assert retry_res.commit_sha == pushed_sha

    # 4. Direct AggregatedIncident unsorted/duplicate alert_ids fallback is order-independent.
    t0 = datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)
    alert_a = RawAlert(alert_id="a-1", asset="unknown_a", timestamp=t0)
    alert_z = RawAlert(alert_id="z-9", asset="unknown_z", timestamp=t0)
    inc_a = AggregatedIncident(
        alert_ids=["z-9", "a-1", "m-5"],
        alerts=[alert_z, alert_a],
        affected_assets=[],
        root_cause_candidates=[],
        window_start=t0,
        window_end=t0,
    )
    inc_b = AggregatedIncident(
        alert_ids=["m-5", "a-1", "z-9", "a-1"],
        alerts=[alert_a, alert_z],
        affected_assets=[],
        root_cause_candidates=[],
        window_start=t0,
        window_end=t0,
    )
    assert inc_a.incident_id == inc_b.incident_id
