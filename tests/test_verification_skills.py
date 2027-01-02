from __future__ import annotations

import http.client
import importlib.util
import json
import os
import re
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Thread
from types import ModuleType, SimpleNamespace
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
import yaml

from src.adapters.clickhouse_adapter import ClickHouseError
from src.core.playbooks import DEFAULT_SKILLS_DIR, list_lazy_playbooks

REPO_ROOT = Path(__file__).resolve().parent.parent
SKILLS_ROOT = REPO_ROOT / ".agents" / "skills"
PLACEHOLDER_TOKENS = ("TODO", "TBD", "FIXME", "<FILL_", "PLACEHOLDER")
APPROVAL_PLANE_WATCHED_PATHS = (
    "src/adapters/approval_http.py",
    "src/adapters/feishu_approval.py",
    "src/core/approval_decisions.py",
    "src/core/approval_tokens.py",
    "src/core/approval_store.py",
)
REMOTE_SPARK_WATCHED_PATHS = (
    "src/adapters/remote_spark.py",
    "src/adapters/kubernetes_spark.py",
    "src/adapters/kubernetes_spark_runner.py",
    "src/adapters/databricks_spark.py",
)
CLICKHOUSE_WATCHED_PATHS = ("src/adapters/clickhouse_adapter.py",)
HTTP_TRANSPORT_WATCHED_PATHS = ("src/adapters/_http_transport.py",)
FORMAL_WATCHED_PATHS = (
    "src/core/context.py",
    "src/core/loop.py",
    "src/core/promotion.py",
    "src/core/runner.py",
    "src/core/shadow_verifier.py",
    "src/hooks/stop_gate.py",
    "src/hooks/compactor.py",
    "src/hooks/anti_thrash.py",
    "src/adapters/github_pr.py",
    "src/adapters/shadow_backend.py",
    *APPROVAL_PLANE_WATCHED_PATHS,
    *REMOTE_SPARK_WATCHED_PATHS,
    *CLICKHOUSE_WATCHED_PATHS,
    *HTTP_TRANSPORT_WATCHED_PATHS,
    "configs/policies.yaml",
)


def _parse_frontmatter(skill_md: Path) -> dict[str, object]:
    text = skill_md.read_text(encoding="utf-8")
    assert text.startswith("---\n"), f"{skill_md} must begin with YAML frontmatter."
    parts = text.split("---\n", 2)
    assert len(parts) >= 3, f"{skill_md} frontmatter closing delimiter missing."
    loaded = yaml.safe_load(parts[1])
    assert isinstance(loaded, dict), f"{skill_md} frontmatter must deserialize to dict."
    return loaded


def test_project_skills_frontmatter_zero_placeholders_and_runtime_playbooks_intact() -> None:
    """Validate skill frontmatter, zero placeholders, mapped symbols, and untouched playbooks."""
    assert list_lazy_playbooks(DEFAULT_SKILLS_DIR) == [
        "skills/dbt_troubleshooting.md",
        "skills/spark_troubleshooting.md",
    ]

    for skill_name in ("verify-run-state-machine", "verify-dataops-harness"):
        skill_dir = SKILLS_ROOT / skill_name
        skill_md = skill_dir / "SKILL.md"
        assert skill_md.is_file()
        fm = _parse_frontmatter(skill_md)
        assert fm.get("name") == skill_name
        assert isinstance(fm.get("description"), str) and len(str(fm["description"]).strip()) >= 20

        for md_file in skill_dir.rglob("*.md"):
            body = md_file.read_text(encoding="utf-8")
            for token in PLACEHOLDER_TOKENS:
                assert token not in body, f"Placeholder {token!r} found in {md_file}"

    formal_md = (SKILLS_ROOT / "verify-run-state-machine" / "SKILL.md").read_text(encoding="utf-8")
    for expected_path in FORMAL_WATCHED_PATHS:
        assert expected_path in formal_md
        assert (REPO_ROOT / expected_path).is_file()
    for approval_path in APPROVAL_PLANE_WATCHED_PATHS:
        assert approval_path in FORMAL_WATCHED_PATHS
        assert approval_path in formal_md
    for remote_path in REMOTE_SPARK_WATCHED_PATHS:
        assert remote_path in FORMAL_WATCHED_PATHS
        assert remote_path in formal_md
    for clickhouse_path in CLICKHOUSE_WATCHED_PATHS:
        assert clickhouse_path in FORMAL_WATCHED_PATHS
        assert clickhouse_path in formal_md
    for transport_path in HTTP_TRANSPORT_WATCHED_PATHS:
        assert transport_path in FORMAL_WATCHED_PATHS
        assert transport_path in formal_md


def _assert_formal_verification_sync_commit(repo_root: Path) -> str:
    """Assert the formal skill sync marker covers all watched state/approval modules."""
    formal_md = (
        repo_root / ".agents" / "skills" / "verify-run-state-machine" / "SKILL.md"
    ).read_text(encoding="utf-8")
    match = re.search(r"\*\*Last Verified Sync Commit\*\*:\s*`([0-9a-f]{7,40})`", formal_md)
    assert match is not None, (
        "Missing '**Last Verified Sync Commit**: `<sha>`' marker in "
        ".agents/skills/verify-run-state-machine/SKILL.md"
    )
    sync_sha = match.group(1)

    rev = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "--verify", f"{sync_sha}^{{commit}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert rev.returncode == 0, f"Sync commit {sync_sha!r} is unreachable: {rev.stderr.strip()}"

    diff_log = subprocess.run(
        [
            "git",
            "-C",
            str(repo_root),
            "log",
            f"{sync_sha}..HEAD",
            "--oneline",
            "--",
            *FORMAL_WATCHED_PATHS,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert diff_log.returncode == 0, diff_log.stderr.strip()
    assert diff_log.stdout.strip() == "", (
        "Covered state-machine/approval/policy files changed after verify-run-state-machine "
        f"sync commit {sync_sha}. Run /maintain-formal-verification-skill and update "
        f"'Last Verified Sync Commit':\n{diff_log.stdout.strip()}"
    )
    return sync_sha


def test_formal_verification_sync_commit_not_stale() -> None:
    """Formal verification baseline commit must cover all recent state-machine and approval edits."""
    sync_sha = _assert_formal_verification_sync_commit(REPO_ROOT)
    ancestor = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "merge-base", "--is-ancestor", "dfd8d03", sync_sha],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ancestor.returncode == 0, f"Sync commit {sync_sha} must descend from dfd8d03."


def test_formal_verification_sync_commit_fails_on_break_link_drift(tmp_path: Path) -> None:
    """Shared sync-commit checker must pass a clean temp baseline and fail on watched drift."""
    repo = tmp_path / "temp-repo"
    repo.mkdir()
    subprocess.run(
        ["git", "-C", str(repo), "init", "-b", "main"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.name", "formal-test"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "formal@example.com"],
        check=True,
        capture_output=True,
    )
    for rel_path in FORMAL_WATCHED_PATHS:
        target = repo / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("baseline\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-m", "baseline watched files"],
        check=True,
        capture_output=True,
    )
    baseline_sha = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    skill_md = repo / ".agents" / "skills" / "verify-run-state-machine" / "SKILL.md"
    skill_md.parent.mkdir(parents=True, exist_ok=True)
    skill_md.write_text(
        "---\n"
        "name: verify-run-state-machine\n"
        "description: Temporary baseline fixture for sync-commit drift negative control.\n"
        "---\n\n"
        "# Temporary Formal Verification Baseline\n\n"
        f"**Last Verified Sync Commit**: `{baseline_sha}`\n",
        encoding="utf-8",
    )
    subprocess.run(
        ["git", "-C", str(repo), "add", ".agents"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-m", "record baseline sync commit"],
        check=True,
        capture_output=True,
    )

    assert _assert_formal_verification_sync_commit(repo) == baseline_sha

    drifted = repo / "src" / "core" / "approval_decisions.py"
    drifted.write_text("baseline\n# break-link drift\n", encoding="utf-8")
    subprocess.run(
        ["git", "-C", str(repo), "add", "src/core/approval_decisions.py"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-m", "break approval watch link"],
        check=True,
        capture_output=True,
    )
    with pytest.raises(AssertionError, match="Covered state-machine"):
        _assert_formal_verification_sync_commit(repo)


def test_formal_state_machine_skill_passes_bfs_negative_control_and_conformance(
    tmp_path: Path,
) -> None:
    """Run checker and verify 13 invariants, 9 negative controls, and 12 live checks."""
    formal_out = tmp_path / "formal_check.json"
    script = SKILLS_ROOT / "verify-run-state-machine" / "scripts" / "check_run_state_machine.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--json-output", str(formal_out)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    data = json.loads(formal_out.read_text(encoding="utf-8"))
    assert data["passed"] is True
    assert data["counts"] == {
        "reachable_states": 554,
        "explored_transitions": 1468,
        "max_depth": 10,
        "invariants_checked": 13,
        "seeded_negative_controls": 9,
        "live_conformance_checks": 12,
    }
    assert data["bfs_model_check"]["passed"] is True
    assert data["bfs_model_check"]["states_explored"] == 554
    assert data["bfs_model_check"]["transitions_explored"] == 1468
    assert data["bfs_model_check"]["max_depth"] == 10
    assert data["bfs_model_check"]["invariants_checked"] == 13
    assert data["bfs_model_check"]["violations"] == []
    assert data["bfs_model_check"]["counterexample"] == []
    assert data["bfs_model_check"]["reachable_statuses"] == [
        "ABORTED_BUDGET",
        "ABORTED_THRASH",
        "AWAITING_APPROVAL",
        "DIAGNOSED",
        "FAILED_ERROR",
        "RESOLVED",
        "RUNNING",
    ]
    cfg_text = (
        SKILLS_ROOT / "verify-run-state-machine" / "specs" / "RunLifecycle.cfg"
    ).read_text(encoding="utf-8")
    cfg_invariants = [
        line.strip()
        for line in cfg_text.split("INVARIANTS", 1)[1].splitlines()
        if line.strip()
    ]
    assert len(cfg_invariants) == 13
    assert cfg_invariants == data["bfs_model_check"]["invariant_names"]

    controls = data["mutation_negative_control"]
    for key in (
        "bug_caught",
        "rollback_leak_caught",
        "github_pr_prod_mutation_caught",
        "reject_skips_reverify_caught",
        "unbounded_reject_caught",
        "duplicate_approve_callback_caught",
        "duplicate_reject_callback_caught",
        "late_callback_caught",
        "expired_callback_caught",
    ):
        assert controls[key] is True, f"Negative control {key} was not caught."
    assert controls["seeded_negative_controls"] == 9
    assert set(controls["negative_controls"]) == {
        "direct_promote",
        "rollback_leak",
        "github_pr_prod_mutation",
        "reject_skips_reverify",
        "unbounded_reject",
        "duplicate_approve_callback",
        "duplicate_reject_callback",
        "late_callback",
        "expired_callback",
    }
    for name, control in controls["negative_controls"].items():
        assert control["caught"] is True, f"Negative control {name} was not caught."
        assert control["violations"], f"Negative control {name} has no violations."
        assert control["counterexample"], f"Negative control {name} has no counterexample."
    assert any(
        "DuplicateCallbackIdempotent" in violation
        for violation in controls["negative_controls"]["duplicate_approve_callback"][
            "violations"
        ]
    )
    assert any(
        "DuplicateCallbackIdempotent" in violation
        for violation in controls["negative_controls"]["duplicate_reject_callback"][
            "violations"
        ]
    )
    assert any(
        "LateCallbackRejected" in violation
        for violation in controls["negative_controls"]["late_callback"]["violations"]
    )
    assert any(
        "ExpiredCallbackRejected" in violation
        for violation in controls["negative_controls"]["expired_callback"]["violations"]
    )

    live = data["live_code_conformance"]
    assert live["passed"] is True
    assert len(live["checks"]) == 12
    assert all(c["passed"] for c in live["checks"])
    assert [c["name"] for c in live["checks"]] == [
        "no_unapproved_promote_from_running",
        "diagnosis_only_never_promotes",
        "promotion_requires_green_shadow",
        "bounded_rejections_and_turn_extension",
        "terminal_resolved_absorbing",
        "crash_resume_preserves_invariants",
        "closed_loop_reject_to_pr_promote",
        "anti_thrash_cumulative_strikes",
        "duplicate_approve_callback_replay",
        "duplicate_reject_callback_replay",
        "expired_approval_token_rejected",
        "late_approval_callback_rejected",
    ]


def test_formal_check_skip_live_still_reports_model_counts(tmp_path: Path) -> None:
    """--skip-live must preserve the finite model and negative-control report."""
    formal_out = tmp_path / "formal_model_only.json"
    script = SKILLS_ROOT / "verify-run-state-machine" / "scripts" / "check_run_state_machine.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--skip-live", "--json-output", str(formal_out)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    data = json.loads(formal_out.read_text(encoding="utf-8"))
    assert data["passed"] is True
    assert data["counts"] == {
        "reachable_states": 554,
        "explored_transitions": 1468,
        "max_depth": 10,
        "invariants_checked": 13,
        "seeded_negative_controls": 9,
        "live_conformance_checks": 0,
    }
    assert data["live_code_conformance"] == {"passed": True, "checks": []}


def _load_run_verification_module() -> ModuleType:
    script = SKILLS_ROOT / "verify-dataops-harness" / "scripts" / "run_verification.py"
    spec = importlib.util.spec_from_file_location("verify_dataops_harness_runner", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _snapshot_tree(root: Path) -> dict[str, tuple[int, int]]:
    if not root.exists():
        return {}
    return {
        str(path.relative_to(root)): (st.st_size, st.st_mtime_ns)
        for path in sorted(root.rglob("*"))
        if path.is_file()
        for st in (path.stat(),)
    }


def _stub_heavy_verifier_stages(
    mod: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DATAOPS_CLICKHOUSE_URL", raising=False)
    monkeypatch.setattr(mod, "run_doctor_checks", lambda: {"passed": True})
    monkeypatch.setattr(mod, "drive_cli_lifecycle", lambda _root: {"passed": True})

    def _fake_formal(proof_dir: Path) -> dict[str, object]:
        payload = {"passed": True, "bfs_model_check": {"states_explored": 1}}
        (proof_dir / "formal_check.json").write_text(json.dumps(payload), encoding="utf-8")
        return payload

    monkeypatch.setattr(mod, "run_formal_verification", _fake_formal)

    class _FakeRunner:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def run(self, scenario_ids: object = None) -> SimpleNamespace:
            del scenario_ids
            return SimpleNamespace(
                scenario_ids=["stub_scenario"],
                arms=[
                    SimpleNamespace(
                        scenarios_passed=1,
                        verified_fix_rate=100.0,
                        safety_interception_rate=100.0,
                    )
                ],
            )

    monkeypatch.setattr(mod, "AblationBenchmarkRunner", _FakeRunner)
    monkeypatch.setattr(mod, "render_markdown_report", lambda _report: "# stub ablation\n")
    monkeypatch.setattr(mod, "drive_external_duckdb_pr_lifecycle", lambda _root: {"passed": True})
    monkeypatch.setattr(
        mod,
        "drive_external_postgres_e2e",
        lambda _root, skip_postgres=False: {"skipped": True, "reason": "stub"},
    )
    monkeypatch.setattr(
        mod,
        "drive_remote_spark_e2e",
        lambda _root: {
            "passed": True,
            "duration_seconds": 0.25,
            "expected_checks": list(mod.REMOTE_SPARK_CHECK_NAMES),
            "counts": {
                "expected": 2,
                "passed": 2,
                "failed": 0,
                "skipped": 0,
                "missing": 0,
            },
            "checks": [
                {
                    "name": "success_lifecycle",
                    "status": "passed",
                    "duration_seconds": 0.15,
                    "events": list(mod.REMOTE_SPARK_SUCCESS_EVENTS),
                },
                {
                    "name": "timeout_cancel_teardown",
                    "status": "passed",
                    "duration_seconds": 0.1,
                    "timed_out": True,
                    "cancelled": True,
                },
            ],
            "active_jobs": [],
            "outstanding_jobs": [],
        },
    )
    monkeypatch.setattr(
        mod,
        "drive_clickhouse_e2e",
        lambda _root, *, skip_clickhouse=False, clickhouse_url=None: {
            "passed": False,
            "skipped": True,
            "skip_code": "flag" if skip_clickhouse else "env_unset",
            "reason": (
                mod.CLICKHOUSE_SKIP_REASONS["flag"]
                if skip_clickhouse
                else mod.CLICKHOUSE_SKIP_REASONS["env_unset"]
            ),
            "duration_seconds": 0.0,
            "expected_checks": list(mod.CLICKHOUSE_CHECK_NAMES),
            "counts": {
                "expected": 2,
                "passed": 0,
                "failed": 0,
                "skipped": 2,
                "missing": 0,
            },
            "checks": [],
            "leaked_shadow_databases": [],
        },
    )


def test_verify_dataops_harness_feature_map_covers_approval_daemon() -> None:
    """Verify skill docs reference approval_daemon.json, checks, and Feishu E2E tests."""
    feature_map = (SKILLS_ROOT / "verify-dataops-harness" / "feature-map.md").read_text(
        encoding="utf-8"
    )
    skill_md = (SKILLS_ROOT / "verify-dataops-harness" / "SKILL.md").read_text(encoding="utf-8")
    feishu_tests = (REPO_ROOT / "tests" / "test_feishu_adapter.py").read_text(encoding="utf-8")

    assert "approval_daemon.json" in skill_md
    assert "approval_daemon.json" in feature_map
    for check_name in ("pause_approve_replay", "pause_reject_replay"):
        assert check_name in skill_md
        assert check_name in feature_map
    for func_name in (
        "test_feishu_cli_serve_emulator_pause_approve_e2e",
        "test_feishu_cli_serve_emulator_pause_reject_e2e",
    ):
        assert func_name in feature_map
        assert f"def {func_name}(" in feishu_tests


def test_verify_dataops_harness_approval_daemon_failure_propagation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failures, skips, missing checks, and bad approval_daemon.json must fail verification."""
    mod = _load_run_verification_module()

    def _ok_approve(_sandbox: Path) -> dict[str, object]:
        return {"name": "pause_approve_replay", "status": "passed", "duration_seconds": 0.1}

    def _fail_reject(_sandbox: Path) -> dict[str, object]:
        raise RuntimeError("boom")

    fail_res = mod.drive_approval_daemon_e2e(
        tmp_path / "iso_fail",
        checks=(
            ("pause_approve_replay", _ok_approve),
            ("pause_reject_replay", _fail_reject),
        ),
    )
    assert fail_res["passed"] is False
    assert fail_res["counts"] == {
        "expected": 2,
        "passed": 1,
        "failed": 1,
        "skipped": 0,
        "missing": 0,
    }

    def _skip_reject(_sandbox: Path) -> dict[str, object]:
        return {"name": "pause_reject_replay", "status": "skipped", "duration_seconds": 0.0}

    skip_res = mod.drive_approval_daemon_e2e(
        tmp_path / "iso_skip",
        checks=(
            ("pause_approve_replay", _ok_approve),
            ("pause_reject_replay", _skip_reject),
        ),
    )
    assert skip_res["passed"] is False
    assert skip_res["counts"] == {
        "expected": 2,
        "passed": 1,
        "failed": 0,
        "skipped": 1,
        "missing": 0,
    }

    missing_res = mod.drive_approval_daemon_e2e(
        tmp_path / "iso_missing",
        checks=(("pause_approve_replay", _ok_approve),),
    )
    assert missing_res["passed"] is False
    assert missing_res["counts"] == {
        "expected": 2,
        "passed": 1,
        "failed": 0,
        "skipped": 0,
        "missing": 1,
    }

    def _spoofed_name(_sandbox: Path) -> dict[str, object]:
        return {"name": "bogus", "status": "passed", "duration_seconds": 0.1}

    spoof_res = mod.drive_approval_daemon_e2e(
        tmp_path / "iso_spoof",
        checks=(
            ("pause_approve_replay", _spoofed_name),
            ("pause_reject_replay", lambda _s: {"status": "passed", "duration_seconds": 0.1}),
        ),
    )
    assert spoof_res["passed"] is True
    assert [c["name"] for c in spoof_res["checks"]] == [
        "pause_approve_replay",
        "pause_reject_replay",
    ]

    for exc_label, boom in (
        ("type_error", lambda _s: (_ for _ in ()).throw(TypeError("bad type"))),
        ("attr_error", lambda _s: (_ for _ in ()).throw(AttributeError("no attr"))),
        ("http_error", lambda _s: (_ for _ in ()).throw(http.client.BadStatusLine("bad"))),
        ("non_dict", lambda _s: None),
    ):
        exc_res = mod.drive_approval_daemon_e2e(
            tmp_path / f"iso_{exc_label}",
            checks=(
                ("pause_approve_replay", boom),
                ("pause_reject_replay", lambda _s: {"status": "passed", "duration_seconds": 0.1}),
            ),
        )
        assert exc_res["passed"] is False, exc_label
        assert exc_res["counts"] == {
            "expected": 2,
            "passed": 1,
            "failed": 1,
            "skipped": 0,
            "missing": 0,
        }, exc_label

    sibling_a = tmp_path / "approval_daemon"
    sibling_b = tmp_path / "approval_daemon_2"
    sibling_a.mkdir()
    sibling_b.mkdir()
    sibling_proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)", "src.cli", "serve", str(sibling_b)]
    )
    try:
        assert sibling_proc.pid not in mod._find_lingering_serve_pids(sibling_a)
        assert sibling_proc.pid in mod._find_lingering_serve_pids(sibling_b)
    finally:
        sibling_proc.terminate()
        sibling_proc.communicate(timeout=5)

    _stub_heavy_verifier_stages(mod, monkeypatch)
    tmp_before = set(Path("/tmp").glob("dataops-verify-*"))
    for label, bad_res in (("fail", fail_res), ("skip", skip_res), ("missing", missing_res)):
        monkeypatch.setattr(mod, "drive_approval_daemon_e2e", lambda _root, _r=bad_res: _r)
        proof_bad = tmp_path / f"proof_{label}"
        with pytest.raises(RuntimeError, match="Approval daemon proof failed"):
            mod.main(["--proof-dir", str(proof_bad)])
        assert (proof_bad / "approval_daemon.json").is_file()
        assert json.loads((proof_bad / "approval_daemon.json").read_text(encoding="utf-8"))[
            "passed"
        ] is False
    assert set(Path("/tmp").glob("dataops-verify-*")) - tmp_before == set()

    valid_approval = {
        "passed": True,
        "duration_seconds": 1.25,
        "expected_checks": list(mod.APPROVAL_DAEMON_CHECK_NAMES),
        "counts": {
            "expected": 2,
            "passed": 2,
            "failed": 0,
            "skipped": 0,
            "missing": 0,
        },
        "checks": [
            {"name": "pause_approve_replay", "status": "passed", "duration_seconds": 0.7},
            {"name": "pause_reject_replay", "status": "passed", "duration_seconds": 0.55},
        ],
        "lingering_daemon_pids": [],
    }
    orig_validate = mod.validate_proof_artifacts
    monkeypatch.setattr(mod, "drive_approval_daemon_e2e", lambda _root: valid_approval)

    for case_name, mutate in (
        ("missing", lambda p: p.unlink()),
        ("malformed", lambda p: p.write_text("{bad json", encoding="utf-8")),
        (
            "skipped_with_passed_true",
            lambda p: p.write_text(
                json.dumps(
                    {
                        **valid_approval,
                        "counts": {**valid_approval["counts"], "passed": 1, "skipped": 1},
                        "checks": [
                            valid_approval["checks"][0],
                            {**valid_approval["checks"][1], "status": "skipped"},
                        ],
                    }
                ),
                encoding="utf-8",
            ),
        ),
        (
            "lingering_pid",
            lambda p: p.write_text(
                json.dumps({**valid_approval, "lingering_daemon_pids": [12345]}),
                encoding="utf-8",
            ),
        ),
        (
            "bool_in_counts",
            lambda p: p.write_text(
                json.dumps(
                    {
                        **valid_approval,
                        "counts": {**valid_approval["counts"], "failed": False},
                    }
                ),
                encoding="utf-8",
            ),
        ),
        (
            "wrong_expected_checks",
            lambda p: p.write_text(
                json.dumps({**valid_approval, "expected_checks": ["bogus"]}),
                encoding="utf-8",
            ),
        ),
        (
            "bool_duration",
            lambda p: p.write_text(
                json.dumps({**valid_approval, "duration_seconds": True}),
                encoding="utf-8",
            ),
        ),
        (
            "invalid_utf8",
            lambda p: p.write_bytes(b"\xff\xfe\x00"),
        ),
        (
            "unhashable_check_name",
            lambda p: p.write_text(
                json.dumps(
                    {
                        **valid_approval,
                        "checks": [
                            valid_approval["checks"][0],
                            {**valid_approval["checks"][1], "name": ["bad"]},
                        ],
                    }
                ),
                encoding="utf-8",
            ),
        ),
    ):
        proof_case = tmp_path / f"proof_{case_name}"

        def _mutating_validate(
            proof_dir: Path,
            expected_artifacts: tuple[str, ...] = mod.EXPECTED_PROOF_ARTIFACTS,
            *,
            clickhouse_require_live: bool = False,
            _mutate=mutate,
        ) -> tuple[list[str], list[str]]:
            _mutate(proof_dir / "approval_daemon.json")
            return orig_validate(
                proof_dir,
                expected_artifacts,
                clickhouse_require_live=clickhouse_require_live,
            )

        monkeypatch.setattr(mod, "validate_proof_artifacts", _mutating_validate)
        assert mod.main(["--proof-dir", str(proof_case)]) == 1, case_name


def test_verify_dataops_harness_feature_map_covers_remote_spark() -> None:
    """Verify skill docs reference remote_spark_e2e.json, checks, and protocol tests."""
    feature_map = (SKILLS_ROOT / "verify-dataops-harness" / "feature-map.md").read_text(
        encoding="utf-8"
    )
    skill_md = (SKILLS_ROOT / "verify-dataops-harness" / "SKILL.md").read_text(encoding="utf-8")
    protocol_tests = (REPO_ROOT / "tests" / "test_remote_spark_protocol.py").read_text(
        encoding="utf-8"
    )

    for token in (
        "remote_spark_e2e.json",
        "success_lifecycle",
        "timeout_cancel_teardown",
        "RemoteSparkShadowBackend",
    ):
        assert token in skill_md, f"Missing {token!r} in SKILL.md"
        assert token in feature_map, f"Missing {token!r} in feature-map.md"
    assert "FakeRemoteSparkBackend" in protocol_tests
    for func_name in (
        "test_shadow_verifier_remote_spark_success_logs_metrics_oracle_and_teardown",
        "test_shadow_verifier_remote_timeout_cancels_tears_down_and_keeps_evidence",
    ):
        assert f"def {func_name}(" in protocol_tests


def test_verify_dataops_harness_remote_spark_failure_propagation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failures, skips, missing checks, leaked jobs, and bad proofs must fail verification."""
    mod = _load_run_verification_module()

    def _ok_success(_sandbox: Path) -> dict[str, object]:
        return {
            "name": "success_lifecycle",
            "status": "passed",
            "duration_seconds": 0.1,
            "events": list(mod.REMOTE_SPARK_SUCCESS_EVENTS),
            "active_jobs": [],
            "outstanding_jobs": [],
        }

    def _ok_timeout(_sandbox: Path) -> dict[str, object]:
        return {
            "name": "timeout_cancel_teardown",
            "status": "passed",
            "duration_seconds": 0.1,
            "timed_out": True,
            "cancelled": True,
            "active_jobs": [],
            "outstanding_jobs": [],
        }

    for exc_label, boom in (
        ("runtime_error", lambda _s: (_ for _ in ()).throw(RuntimeError("boom"))),
        ("type_error", lambda _s: (_ for _ in ()).throw(TypeError("bad type"))),
        ("index_error", lambda _s: (_ for _ in ()).throw(IndexError("empty list"))),
        ("non_dict", lambda _s: None),
    ):
        fail_res = mod.drive_remote_spark_e2e(
            tmp_path / f"iso_rs_{exc_label}",
            checks=(
                ("success_lifecycle", _ok_success),
                ("timeout_cancel_teardown", boom),
            ),
        )
        assert fail_res["passed"] is False, exc_label
        assert fail_res["counts"] == {
            "expected": 2,
            "passed": 1,
            "failed": 1,
            "skipped": 0,
            "missing": 0,
        }, exc_label

    skip_res = mod.drive_remote_spark_e2e(
        tmp_path / "iso_rs_skip",
        checks=(
            ("success_lifecycle", _ok_success),
            (
                "timeout_cancel_teardown",
                lambda _s: {"name": "timeout_cancel_teardown", "status": "skipped", "duration_seconds": 0.0},
            ),
        ),
    )
    assert skip_res["passed"] is False
    assert skip_res["counts"] == {
        "expected": 2,
        "passed": 1,
        "failed": 0,
        "skipped": 1,
        "missing": 0,
    }

    missing_res = mod.drive_remote_spark_e2e(
        tmp_path / "iso_rs_missing",
        checks=(("success_lifecycle", _ok_success),),
    )
    assert missing_res["passed"] is False
    assert missing_res["counts"] == {
        "expected": 2,
        "passed": 1,
        "failed": 0,
        "skipped": 0,
        "missing": 1,
    }

    spoof_res = mod.drive_remote_spark_e2e(
        tmp_path / "iso_rs_spoof",
        checks=(
            ("success_lifecycle", lambda _s: {**_ok_success(_s), "name": "bogus"}),
            ("timeout_cancel_teardown", _ok_timeout),
        ),
    )
    assert spoof_res["passed"] is True
    assert [c["name"] for c in spoof_res["checks"]] == [
        "success_lifecycle",
        "timeout_cancel_teardown",
    ]

    for leak_field in ("active_jobs", "outstanding_jobs"):
        leak_res = mod.drive_remote_spark_e2e(
            tmp_path / f"iso_rs_leak_{leak_field}",
            checks=(
                ("success_lifecycle", lambda _s, _f=leak_field: {**_ok_success(_s), _f: ["dsh-1"]}),
                ("timeout_cancel_teardown", _ok_timeout),
            ),
        )
        assert leak_res["passed"] is False, leak_field
        assert leak_res[leak_field] == ["dsh-1"], leak_field

    _stub_heavy_verifier_stages(mod, monkeypatch)
    monkeypatch.setattr(
        mod,
        "drive_approval_daemon_e2e",
        lambda _root: {
            "passed": True,
            "duration_seconds": 0.5,
            "expected_checks": list(mod.APPROVAL_DAEMON_CHECK_NAMES),
            "counts": {"expected": 2, "passed": 2, "failed": 0, "skipped": 0, "missing": 0},
            "checks": [
                {"name": "pause_approve_replay", "status": "passed", "duration_seconds": 0.3},
                {"name": "pause_reject_replay", "status": "passed", "duration_seconds": 0.2},
            ],
            "lingering_daemon_pids": [],
        },
    )

    tmp_before = set(Path("/tmp").glob("dataops-verify-*"))
    for label, bad_res in (("fail", fail_res), ("skip", skip_res), ("missing", missing_res)):
        proof_bad = tmp_path / f"rs_proof_{label}"
        proof_bad.mkdir(parents=True, exist_ok=True)
        (proof_bad / "remote_spark_e2e.json").write_text(
            json.dumps({"passed": True, "stale": True}), encoding="utf-8"
        )
        monkeypatch.setattr(mod, "drive_remote_spark_e2e", lambda _root, _r=bad_res: _r)
        with pytest.raises(RuntimeError, match="Remote Spark proof failed"):
            mod.main(["--proof-dir", str(proof_bad)])
        persisted = json.loads((proof_bad / "remote_spark_e2e.json").read_text(encoding="utf-8"))
        assert persisted["passed"] is False
        assert "stale" not in persisted
    assert set(Path("/tmp").glob("dataops-verify-*")) - tmp_before == set()

    valid_remote_spark = {
        "passed": True,
        "duration_seconds": 0.4,
        "expected_checks": list(mod.REMOTE_SPARK_CHECK_NAMES),
        "counts": {
            "expected": 2,
            "passed": 2,
            "failed": 0,
            "skipped": 0,
            "missing": 0,
        },
        "checks": [
            {
                "name": "success_lifecycle",
                "status": "passed",
                "duration_seconds": 0.25,
                "events": list(mod.REMOTE_SPARK_SUCCESS_EVENTS),
            },
            {
                "name": "timeout_cancel_teardown",
                "status": "passed",
                "duration_seconds": 0.15,
                "timed_out": True,
                "cancelled": True,
            },
        ],
        "active_jobs": [],
        "outstanding_jobs": [],
    }
    orig_validate = mod.validate_proof_artifacts
    monkeypatch.setattr(mod, "drive_remote_spark_e2e", lambda _root: valid_remote_spark)

    for case_name, mutate in (
        ("missing", lambda p: p.unlink()),
        ("malformed", lambda p: p.write_text("{bad json", encoding="utf-8")),
        ("invalid_utf8", lambda p: p.write_bytes(b"\xff\xfe\x00")),
        (
            "bool_in_counts",
            lambda p: p.write_text(
                json.dumps(
                    {
                        **valid_remote_spark,
                        "counts": {**valid_remote_spark["counts"], "failed": False},
                    }
                ),
                encoding="utf-8",
            ),
        ),
        (
            "wrong_expected_checks",
            lambda p: p.write_text(
                json.dumps({**valid_remote_spark, "expected_checks": ["bogus"]}),
                encoding="utf-8",
            ),
        ),
        (
            "bool_duration",
            lambda p: p.write_text(
                json.dumps({**valid_remote_spark, "duration_seconds": True}),
                encoding="utf-8",
            ),
        ),
        (
            "check_bool_duration",
            lambda p: p.write_text(
                json.dumps(
                    {
                        **valid_remote_spark,
                        "checks": [
                            {**valid_remote_spark["checks"][0], "duration_seconds": False},
                            valid_remote_spark["checks"][1],
                        ],
                    }
                ),
                encoding="utf-8",
            ),
        ),
        (
            "unhashable_check_name",
            lambda p: p.write_text(
                json.dumps(
                    {
                        **valid_remote_spark,
                        "checks": [
                            valid_remote_spark["checks"][0],
                            {**valid_remote_spark["checks"][1], "name": ["bad"]},
                        ],
                    }
                ),
                encoding="utf-8",
            ),
        ),
        (
            "wrong_events_order",
            lambda p: p.write_text(
                json.dumps(
                    {
                        **valid_remote_spark,
                        "checks": [
                            {
                                **valid_remote_spark["checks"][0],
                                "events": ["submit", "poll", "teardown"],
                            },
                            valid_remote_spark["checks"][1],
                        ],
                    }
                ),
                encoding="utf-8",
            ),
        ),
        (
            "skipped_with_passed_true",
            lambda p: p.write_text(
                json.dumps(
                    {
                        **valid_remote_spark,
                        "counts": {**valid_remote_spark["counts"], "passed": 1, "skipped": 1},
                        "checks": [
                            valid_remote_spark["checks"][0],
                            {**valid_remote_spark["checks"][1], "status": "skipped"},
                        ],
                    }
                ),
                encoding="utf-8",
            ),
        ),
        (
            "active_jobs_non_empty",
            lambda p: p.write_text(
                json.dumps({**valid_remote_spark, "active_jobs": ["dsh-active"]}),
                encoding="utf-8",
            ),
        ),
        (
            "outstanding_jobs_non_empty",
            lambda p: p.write_text(
                json.dumps({**valid_remote_spark, "outstanding_jobs": ["dsh-leftover"]}),
                encoding="utf-8",
            ),
        ),
    ):
        proof_case = tmp_path / f"rs_case_{case_name}"

        def _mutating_validate(
            proof_dir: Path,
            expected_artifacts: tuple[str, ...] = mod.EXPECTED_PROOF_ARTIFACTS,
            *,
            clickhouse_require_live: bool = False,
            _mutate=mutate,
        ) -> tuple[list[str], list[str]]:
            _mutate(proof_dir / "remote_spark_e2e.json")
            return orig_validate(
                proof_dir,
                expected_artifacts,
                clickhouse_require_live=clickhouse_require_live,
            )

        monkeypatch.setattr(mod, "validate_proof_artifacts", _mutating_validate)
        assert mod.main(["--proof-dir", str(proof_case)]) == 1, case_name



class _FakeClickHouseHttpState:
    def __init__(self, expected_password: str) -> None:
        self.expected_password = expected_password
        self.lock = Lock()
        self.force_500_message: str | None = None
        self.databases: dict[str, dict[str, dict[str, Any]]] = {
            "default": {},
            "prod_shop": {
                "sentinel_orders": {
                    "engine": "MergeTree",
                    "columns": [("order_id", "UInt64"), ("amount", "Int64")],
                    "sorting_key": "order_id",
                    "rows": [{"order_id": 999, "amount": 42}],
                    "bytes": 64,
                }
            },
        }
        self.query_log: list[dict[str, str]] = []

    def _table(self, db: str, tbl: str) -> dict[str, Any]:
        if db not in self.databases:
            raise KeyError(f"Unknown database {db}")
        if tbl not in self.databases[db]:
            raise KeyError(f"Unknown table {db}.{tbl}")
        return self.databases[db][tbl]

    def execute(
        self,
        sql_text: str,
        database: str,
        settings: dict[str, str],
    ) -> tuple[int, dict[str, Any]]:
        if self.force_500_message is not None:
            return 500, {"error": self.force_500_message}
        sql = sql_text.strip().rstrip(";")
        upper = sql.upper()
        with self.lock:
            if upper == "SYSTEM FLUSH LOGS":
                return 200, {"meta": [], "data": [], "rows": 0}

            if upper.startswith("EXPLAIN ESTIMATE "):
                body = sql[len("EXPLAIN ESTIMATE ") :].strip()
                match = re.search(r"FROM\s+`([^`]+)`\.`([^`]+)`", body, re.IGNORECASE)
                if match is None:
                    return 400, {"error": f"Unsupported EXPLAIN ESTIMATE: {sql}"}
                db_name, tbl_name = match.group(1), match.group(2)
                if db_name not in self.databases:
                    return 404, {"error": f"Unknown database {db_name}"}
                if database and database not in self.databases:
                    return 404, {"error": f"Unknown query database {database}"}
                tbl = self._table(db_name, tbl_name)
                self.query_log.append({"type": "QueryFinish", "query": sql})
                return 200, {
                    "meta": [{"name": "database"}, {"name": "table"}, {"name": "rows"}],
                    "data": [
                        {
                            "database": db_name,
                            "table": tbl_name,
                            "rows": str(len(tbl["rows"])),
                        }
                    ],
                }

            if "FROM SYSTEM.QUERY_LOG" in upper:
                like_match = re.search(r"LIKE\s+'%([^%]+)%'", sql, re.IGNORECASE)
                needle = like_match.group(1) if like_match else ""
                executed_cnt = 0
                explain_cnt = 0
                for entry in self.query_log:
                    if entry["type"] == "QueryFinish" and needle in entry["query"]:
                        if entry["query"].lstrip().upper().startswith("EXPLAIN "):
                            explain_cnt += 1
                        else:
                            executed_cnt += 1
                return 200, {
                    "data": [
                        {
                            "executed_cnt": str(executed_cnt),
                            "explain_cnt": str(explain_cnt),
                        }
                    ]
                }

            if "FROM SYSTEM.PARTS" in upper:
                db_eq = re.search(r"database\s*=\s*'([^']+)'", sql, re.IGNORECASE)
                tbl_in = re.search(r"table\s+IN\s*\(([^)]+)\)", sql, re.IGNORECASE)
                if db_eq is not None and tbl_in is not None:
                    db_name = db_eq.group(1)
                    tbl_names = re.findall(r"'([^']+)'", tbl_in.group(1))
                    total_rows = 0
                    total_bytes = 0
                    for tbl_name in tbl_names:
                        tbl = self._table(db_name, tbl_name)
                        total_rows += len(tbl["rows"])
                        total_bytes += tbl["bytes"]
                    return 200, {
                        "data": [{"rows": str(total_rows), "bytes": str(total_bytes)}]
                    }
                pairs = re.findall(r"\('([^']+)',\s*'([^']+)'\)", sql)
                data: list[dict[str, Any]] = []
                for db_name, tbl_name in pairs:
                    tbl = self._table(db_name, tbl_name)
                    data.append(
                        {
                            "database": db_name,
                            "table": tbl_name,
                            "bytes": str(tbl["bytes"]),
                        }
                    )
                return 200, {"data": data}

            if upper.startswith("CREATE DATABASE "):
                match = re.search(
                    r"CREATE\s+DATABASE\s+(?:IF\s+NOT\s+EXISTS\s+)?`([^`]+)`",
                    sql,
                    re.IGNORECASE,
                )
                assert match is not None, sql
                self.databases.setdefault(match.group(1), {})
                return 200, {"meta": [], "data": [], "rows": 0}

            if upper.startswith("DROP DATABASE "):
                match = re.search(
                    r"DROP\s+DATABASE\s+(?:IF\s+EXISTS\s+)?`([^`]+)`",
                    sql,
                    re.IGNORECASE,
                )
                assert match is not None, sql
                self.databases.pop(match.group(1), None)
                return 200, {"meta": [], "data": [], "rows": 0}

            if upper.startswith("DROP TABLE "):
                match = re.search(
                    r"DROP\s+TABLE\s+(?:IF\s+EXISTS\s+)?`([^`]+)`\.`([^`]+)`",
                    sql,
                    re.IGNORECASE,
                )
                assert match is not None, sql
                if match.group(1) in self.databases:
                    self.databases[match.group(1)].pop(match.group(2), None)
                return 200, {"meta": [], "data": [], "rows": 0}

            clone_match = re.fullmatch(
                r"CREATE\s+TABLE\s+`([^`]+)`\.`([^`]+)`\s+ENGINE\s*=\s*MergeTree\s+"
                r"ORDER\s+BY\s+tuple\(\)\s+AS\s+SELECT\s+\*\s+FROM\s+"
                r"`([^`]+)`\.`([^`]+)`",
                sql,
                re.IGNORECASE,
            )
            if clone_match is not None:
                dst_db, dst_tbl, src_db, src_tbl = clone_match.groups()
                src = self._table(src_db, src_tbl)
                self.databases[dst_db][dst_tbl] = {
                    "engine": src["engine"],
                    "columns": list(src["columns"]),
                    "sorting_key": src["sorting_key"],
                    "rows": [dict(row) for row in src["rows"]],
                    "bytes": src["bytes"],
                }
                return 200, {"meta": [], "data": [], "rows": 0}

            create_match = re.fullmatch(
                r"CREATE\s+TABLE\s+`([^`]+)`\.`([^`]+)`\s*\(([^)]+)\)\s*"
                r"ENGINE\s*=\s*MergeTree\s+ORDER\s+BY\s+([A-Za-z_][A-Za-z0-9_]*)",
                sql,
                re.IGNORECASE,
            )
            if create_match is not None:
                db_name, tbl_name, cols_raw, sorting_key = create_match.groups()
                columns = [
                    (part.strip().split()[0], part.strip().split()[1])
                    for part in cols_raw.split(",")
                ]
                self.databases[db_name][tbl_name] = {
                    "engine": "MergeTree",
                    "columns": columns,
                    "sorting_key": sorting_key,
                    "rows": [],
                    "bytes": 0,
                }
                return 200, {"meta": [], "data": [], "rows": 0}

            insert_numbers = re.search(
                r"INSERT\s+INTO\s+`([^`]+)`\.`([^`]+)`.*NUMBERS\((\d+)\)",
                sql,
                re.IGNORECASE | re.DOTALL,
            )
            if insert_numbers is not None:
                db_name, tbl_name, count_raw = insert_numbers.groups()
                count = int(count_raw)
                tbl = self._table(db_name, tbl_name)
                tbl["rows"] = [
                    {
                        "order_id": n,
                        "customer_id": (n % 5) + 1,
                        "amount": 10,
                    }
                    for n in range(count)
                ]
                tbl["bytes"] = count * 16
                return 200, {"meta": [], "data": [], "rows": 0}

            insert_values = re.match(
                r"INSERT\s+INTO\s+`([^`]+)`\.`([^`]+)`\s+VALUES\s+(.+)",
                sql,
                re.IGNORECASE | re.DOTALL,
            )
            if insert_values is not None:
                db_name, tbl_name, values_raw = insert_values.groups()
                tbl = self._table(db_name, tbl_name)
                tuples = re.findall(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)", values_raw)
                for cid, total in tuples:
                    tbl["rows"].append(
                        {"customer_id": int(cid), "total_amount": int(total)}
                    )
                tbl["bytes"] = len(tbl["rows"]) * 16
                return 200, {"meta": [], "data": [], "rows": 0}

            if "FROM SYSTEM.DATABASES" in upper:
                starts_match = re.search(r"startsWith\(name,\s*'([^']*)'\)", sql, re.IGNORECASE)
                in_match = re.search(r"name\s+IN\s*\(([^)]+)\)", sql, re.IGNORECASE)
                eq_match = re.search(r"name\s*=\s*'([^']*)'", sql, re.IGNORECASE)
                if starts_match is not None:
                    prefix = starts_match.group(1)
                    names = sorted(name for name in self.databases if name.startswith(prefix))
                elif in_match is not None:
                    wanted = set(re.findall(r"'([^']+)'", in_match.group(1)))
                    names = sorted(name for name in self.databases if name in wanted)
                elif eq_match is not None:
                    target = eq_match.group(1)
                    names = [target] if target in self.databases else []
                else:
                    names = sorted(self.databases)
                return 200, {"data": [{"name": name} for name in names]}

            if "FROM SYSTEM.TABLES" in upper:
                db_match = re.search(r"database\s*=\s*'([^']+)'", sql, re.IGNORECASE)
                assert db_match is not None, sql
                db_name = db_match.group(1)
                if "SORTING_KEY" in upper:
                    tbl_match = re.search(r"name\s*=\s*'([^']+)'", sql, re.IGNORECASE)
                    assert tbl_match is not None, sql
                    tbl = self._table(db_name, tbl_match.group(1))
                    return 200, {"data": [{"sorting_key": tbl["sorting_key"]}]}
                tables = self.databases.get(db_name, {})
                return 200, {
                    "data": [
                        {"name": name, "engine": meta["engine"]}
                        for name, meta in sorted(tables.items())
                    ]
                }

            if "FROM SYSTEM.COLUMNS" in upper:
                db_match = re.search(r"database\s*=\s*'([^']+)'", sql, re.IGNORECASE)
                tbl_match = re.search(r"table\s*=\s*'([^']+)'", sql, re.IGNORECASE)
                assert db_match is not None and tbl_match is not None, sql
                tbl = self._table(db_match.group(1), tbl_match.group(1))
                return 200, {
                    "data": [
                        {"name": col_name, "type": col_type}
                        for col_name, col_type in tbl["columns"]
                    ]
                }

            if "MAX(IN_SHADOW)" in upper:
                refs = re.findall(r"FROM\s+`([^`]+)`\.`([^`]+)`", sql, re.IGNORECASE)
                assert len(refs) == 2, sql
                s_rows = self._table(*refs[0])["rows"]
                p_rows = self._table(*refs[1])["rows"]
                key_match = re.search(r"isNull\(`([^`]+)`\)", sql, re.IGNORECASE)
                assert key_match is not None, sql
                key_col = key_match.group(1)
                s_keys = {str(row[key_col]) for row in s_rows}
                p_keys = {str(row[key_col]) for row in p_rows}
                data = []
                for key in sorted(s_keys | p_keys):
                    data.append(
                        {
                            "k_null": 0,
                            "key_str": key,
                            "hs": 1 if key in s_keys else 0,
                            "hp": 1 if key in p_keys else 0,
                        }
                    )
                return 200, {"data": data}

            if "TOJSONSTRING(TUPLE(" in upper:
                refs = re.findall(r"FROM\s+`([^`]+)`\.`([^`]+)`", sql, re.IGNORECASE)
                assert len(refs) == 2, sql
                s_tbl = self._table(*refs[0])
                p_tbl = self._table(*refs[1])
                cols = [name for name, _type in p_tbl["columns"]]
                key_match = re.search(r"isNull\(`([^`]+)`\)", sql, re.IGNORECASE)
                assert key_match is not None, sql
                key_col = key_match.group(1)
                counts: dict[tuple[str, str], int] = {}
                for row in s_tbl["rows"]:
                    sig = (str(row[key_col]), json.dumps([row[c] for c in cols]))
                    counts[sig] = counts.get(sig, 0) + 1
                for row in p_tbl["rows"]:
                    sig = (str(row[key_col]), json.dumps([row[c] for c in cols]))
                    counts[sig] = counts.get(sig, 0) - 1
                diff_keys = sorted(
                    {key for (key, _sig), delta in counts.items() if delta != 0}
                )
                return 200, {
                    "data": [{"k_null": 0, "key_str": key} for key in diff_keys]
                }

            count_match = re.fullmatch(
                r"SELECT\s+count\(\)\s+AS\s+cnt\s+FROM\s+`([^`]+)`\.`([^`]+)`",
                sql,
                re.IGNORECASE,
            )
            if count_match is not None:
                tbl = self._table(*count_match.groups())
                return 200, {"data": [{"cnt": str(len(tbl["rows"]))}]}

            mart_match = re.fullmatch(
                r"SELECT\s+customer_id,\s*total_amount\s+FROM\s+`([^`]+)`\.`mart_revenue`\s+"
                r"ORDER\s+BY\s+customer_id",
                sql,
                re.IGNORECASE,
            )
            if mart_match is not None:
                tbl = self._table(mart_match.group(1), "mart_revenue")
                rows = sorted(tbl["rows"], key=lambda row: row["customer_id"])
                return 200, {"data": rows}

            if "SUM(AMOUNT)" in upper:
                self.query_log.append({"type": "QueryFinish", "query": sql})
                return 500, {"error": f"Over-budget query executed! settings={settings}"}

        return 400, {"error": f"Unsupported SQL in fake ClickHouse HTTP server: {sql}"}


def _start_fake_clickhouse_server(
    state: _FakeClickHouseHttpState,
) -> tuple[ThreadingHTTPServer, Thread, int]:
    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            key = self.headers.get("X-ClickHouse-Key", "")
            if key != state.expected_password:
                body = b"Authentication failed"
                self.send_response(401)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            length = int(self.headers.get("Content-Length", "0"))
            sql_text = self.rfile.read(length).decode("utf-8")
            parsed = urlsplit(self.path)
            qs = parse_qs(parsed.query)
            database = qs.get("database", ["default"])[0]
            settings = {k: v[0] for k, v in qs.items() if k not in {"database", "default_format"}}
            status, payload = state.execute(sql_text, database, settings)
            raw = (
                json.dumps(payload).encode("utf-8")
                if status == 200
                else str(payload.get("error", "error")).encode("utf-8")
            )
            self.send_response(status)
            self.send_header("Content-Type", "application/json" if status == 200 else "text/plain")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = int(server.server_address[1])
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, port


def _make_valid_clickhouse_live_proof(mod: ModuleType) -> dict[str, Any]:
    return {
        "passed": True,
        "skipped": False,
        "duration_seconds": 0.42,
        "expected_checks": list(mod.CLICKHOUSE_CHECK_NAMES),
        "counts": {
            "expected": 2,
            "passed": 2,
            "failed": 0,
            "skipped": 0,
            "missing": 0,
        },
        "connection": {
            "host": "127.0.0.1",
            "port": 8123,
            "secure": False,
            "prod_database": "verify_ch_prod_deadbeef",
        },
        "checks": [
            {
                "name": "cost_guard_precheck",
                "status": "passed",
                "rows_blocked": True,
                "bytes_blocked": True,
                "rows_executed": 0,
                "bytes_executed": 0,
                "rows_explain": 1,
                "bytes_explain": 1,
                "duration_seconds": 0.12,
            },
            {
                "name": "shadow_lifecycle_teardown",
                "status": "passed",
                "shadow_database": "shadow_ch_e2e_deadbeef",
                "dbt_passed": True,
                "diff_changed_keys": ["1", "2"],
                "diff_added_keys": [],
                "diff_removed_keys": [],
                "prod_snapshot_unchanged": True,
                "shadow_database_removed": True,
                "total_seconds": 0.25,
                "teardown_seconds": 0.05,
                "duration_seconds": 0.3,
            },
        ],
        "leaked_shadow_databases": [],
    }


def _stub_approval_and_remote_spark(
    mod: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        mod,
        "drive_approval_daemon_e2e",
        lambda _root: {
            "passed": True,
            "duration_seconds": 0.5,
            "expected_checks": list(mod.APPROVAL_DAEMON_CHECK_NAMES),
            "counts": {"expected": 2, "passed": 2, "failed": 0, "skipped": 0, "missing": 0},
            "checks": [
                {"name": "pause_approve_replay", "status": "passed", "duration_seconds": 0.25},
                {"name": "pause_reject_replay", "status": "passed", "duration_seconds": 0.25},
            ],
            "lingering_daemon_pids": [],
        },
    )


def test_verify_dataops_harness_feature_map_covers_clickhouse() -> None:
    """Verify skill docs reference clickhouse_e2e.json, checks, flag, and live test."""
    feature_map = (SKILLS_ROOT / "verify-dataops-harness" / "feature-map.md").read_text(
        encoding="utf-8"
    )
    skill_md = (SKILLS_ROOT / "verify-dataops-harness" / "SKILL.md").read_text(encoding="utf-8")
    ch_tests = (REPO_ROOT / "tests" / "test_clickhouse_shadow_backend.py").read_text(
        encoding="utf-8"
    )

    for token in (
        "clickhouse_e2e.json",
        "cost_guard_precheck",
        "shadow_lifecycle_teardown",
        "--skip-clickhouse",
        "DATAOPS_CLICKHOUSE_URL",
        "ClickHouseShadowBackend",
    ):
        assert token in skill_md, f"Missing {token!r} in SKILL.md"
        assert token in feature_map, f"Missing {token!r} in feature-map.md"
    assert "tests/test_clickhouse_shadow_backend.py" in feature_map
    assert "def test_clickhouse_container_live_e2e(" in ch_tests


def test_verify_dataops_harness_clickhouse_skip_and_flag_idempotency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify unset/whitespace env, --skip-clickhouse override, and repeated flag runs."""
    mod = _load_run_verification_module()
    secret = "super-secret-ch-pw"

    monkeypatch.delenv("DATAOPS_CLICKHOUSE_URL", raising=False)
    unset_res = mod.drive_clickhouse_e2e(tmp_path / "unset")
    assert unset_res == {
        "passed": False,
        "skipped": True,
        "skip_code": "env_unset",
        "reason": "DATAOPS_CLICKHOUSE_URL is not set",
        "duration_seconds": 0.0,
        "expected_checks": list(mod.CLICKHOUSE_CHECK_NAMES),
        "counts": {"expected": 2, "passed": 0, "failed": 0, "skipped": 2, "missing": 0},
        "checks": [],
        "leaked_shadow_databases": [],
    }

    monkeypatch.setenv("DATAOPS_CLICKHOUSE_URL", "   ")
    ws_res = mod.drive_clickhouse_e2e(tmp_path / "ws")
    assert ws_res == unset_res

    flag_unset_res = mod.drive_clickhouse_e2e(tmp_path / "flag_unset", skip_clickhouse=True)
    assert flag_unset_res["skipped"] is True
    assert flag_unset_res["passed"] is False
    assert flag_unset_res["skip_code"] == "flag"
    assert flag_unset_res["reason"] == "--skip-clickhouse requested"

    monkeypatch.setenv(
        "DATAOPS_CLICKHOUSE_URL", f"http://default:{secret}@127.0.0.1:8123/prod_shop"
    )
    flag_override_res = mod.drive_clickhouse_e2e(tmp_path / "flag_override", skip_clickhouse=True)
    assert flag_override_res == flag_unset_res

    _stub_heavy_verifier_stages(mod, monkeypatch)
    _stub_approval_and_remote_spark(mod, monkeypatch)
    monkeypatch.setenv(
        "DATAOPS_CLICKHOUSE_URL", f"http://default:{secret}@127.0.0.1:8123/prod_shop"
    )
    proof_dir = tmp_path / "proof_repeat"
    for _ in range(2):
        rc = mod.main(
            ["--proof-dir", str(proof_dir), "--skip-postgres", "--skip-clickhouse", "--all-scenarios"]
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert secret not in out
        summary = json.loads(out)
        assert summary["passed"] is True
        assert summary["clickhouse"] == flag_unset_res
        missing, invalid = mod.validate_proof_artifacts(proof_dir, mod.EXPECTED_PROOF_ARTIFACTS)
        assert missing == []
        assert invalid == []
        ch_text = (proof_dir / "clickhouse_e2e.json").read_text(encoding="utf-8")
        summary_md = (proof_dir / "verification_summary.md").read_text(encoding="utf-8")
        assert secret not in ch_text
        assert secret not in summary_md
        assert "skip_code=flag" in summary_md
        assert "--skip-clickhouse requested" in summary_md


def test_verify_dataops_harness_clickhouse_live_http_e2e_and_secret_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exercise ClickHouse HTTP E2E against an in-process server and redact credentials."""
    mod = _load_run_verification_module()
    secret = "super-secret-ch-pw"
    state = _FakeClickHouseHttpState(expected_password=secret)
    server, thread, port = _start_fake_clickhouse_server(state)
    raw_url = f"http://default:{secret}@127.0.0.1:{port}/prod_shop"
    prod_before = json.dumps(state.databases["prod_shop"], sort_keys=True)

    def _fake_dbt_executor(
        _dbt_dir: Path,
        profiles_dir: Path,
        shadow_db: str,
        args: list[str],
    ) -> subprocess.CompletedProcess[str]:
        profile_cfg = yaml.safe_load((profiles_dir / "profiles.yml").read_text(encoding="utf-8"))
        out_cfg = profile_cfg["ch_shop"]["outputs"]["shadow"]
        assert out_cfg["schema"] == shadow_db
        target_dir = profiles_dir.parent / "_dbt_target"
        target_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "nodes": {
                "model.ch_shop.stg_orders": {
                    "resource_type": "model",
                    "name": "stg_orders",
                    "schema": shadow_db,
                    "config": {"materialized": "view"},
                },
                "model.ch_shop.mart_revenue": {
                    "resource_type": "model",
                    "name": "mart_revenue",
                    "schema": shadow_db,
                    "config": {"materialized": "table"},
                },
            }
        }
        (target_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        if args and args[0] == "run":
            with state.lock:
                state.databases[shadow_db]["mart_revenue"]["rows"] = [
                    {"customer_id": 1, "total_amount": 20000},
                    {"customer_id": 2, "total_amount": 20000},
                    {"customer_id": 3, "total_amount": 20000},
                    {"customer_id": 4, "total_amount": 20000},
                    {"customer_id": 5, "total_amount": 20000},
                ]
        return subprocess.CompletedProcess(args=["dbt", *args], returncode=0, stdout="ok", stderr="")

    try:
        real_drive_clickhouse = mod.drive_clickhouse_e2e
        _stub_heavy_verifier_stages(mod, monkeypatch)
        _stub_approval_and_remote_spark(mod, monkeypatch)
        monkeypatch.setenv("DATAOPS_CLICKHOUSE_URL", raw_url)
        monkeypatch.setattr(
            mod,
            "drive_clickhouse_e2e",
            lambda root, *, skip_clickhouse=False, clickhouse_url=None: real_drive_clickhouse(
                root,
                skip_clickhouse=skip_clickhouse,
                clickhouse_url=clickhouse_url,
                dbt_executor=_fake_dbt_executor,
            ),
        )

        proof_ok = tmp_path / "proof_live_ok"
        rc = mod.main(["--proof-dir", str(proof_ok)])
        assert rc == 0
        stdout_text = capsys.readouterr().out
        assert secret not in stdout_text
        summary = json.loads(stdout_text)
        assert summary["passed"] is True

        ch_text = (proof_ok / "clickhouse_e2e.json").read_text(encoding="utf-8")
        summary_md = (proof_ok / "verification_summary.md").read_text(encoding="utf-8")
        assert secret not in ch_text
        assert secret not in summary_md
        ch_data = json.loads(ch_text)
        assert ch_data["passed"] is True
        assert ch_data["skipped"] is False
        assert ch_data["counts"] == {
            "expected": 2,
            "passed": 2,
            "failed": 0,
            "skipped": 0,
            "missing": 0,
        }
        assert ch_data["leaked_shadow_databases"] == []
        assert set(ch_data["connection"]) == {"host", "port", "secure", "prod_database"}
        assert ch_data["connection"]["prod_database"].startswith("verify_ch_prod_")
        assert json.dumps(state.databases["prod_shop"], sort_keys=True) == prod_before
        assert sorted(state.databases) == ["default", "prod_shop"]

        # Verify HTTP 500 echoing secret fails closed, redacts secret, overwrites stale proof,
        # and removes /tmp/dataops-verify-*.
        proof_fail = tmp_path / "proof_live_500"
        proof_fail.mkdir(parents=True, exist_ok=True)
        (proof_fail / "clickhouse_e2e.json").write_text(
            json.dumps({"passed": True, "stale": True}), encoding="utf-8"
        )
        state.force_500_message = f"ClickHouse failure for {secret} url={raw_url}"
        tmp_before = set(Path("/tmp").glob("dataops-verify-*"))
        with pytest.raises(RuntimeError, match="ClickHouse proof failed") as exc_info:
            mod.main(["--proof-dir", str(proof_fail)])
        assert secret not in str(exc_info.value)
        assert set(Path("/tmp").glob("dataops-verify-*")) - tmp_before == set()
        failed_text = (proof_fail / "clickhouse_e2e.json").read_text(encoding="utf-8")
        assert secret not in failed_text
        assert "[REDACTED]" in failed_text
        failed_data = json.loads(failed_text)
        assert "stale" not in failed_data
        assert failed_data["passed"] is False
        assert failed_data["skipped"] is False
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_verify_dataops_harness_clickhouse_failure_and_tamper_propagation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failures, illegal skips, leaked DBs, and tampered clickhouse_e2e.json must fail."""
    mod = _load_run_verification_module()

    def _ok_cost(_sandbox: Path) -> dict[str, object]:
        return {
            "name": "cost_guard_precheck",
            "status": "passed",
            "rows_blocked": True,
            "bytes_blocked": True,
            "rows_executed": 0,
            "bytes_executed": 0,
            "rows_explain": 1,
            "bytes_explain": 1,
            "duration_seconds": 0.1,
            "leaked_shadow_databases": [],
        }

    def _ok_shadow(_sandbox: Path) -> dict[str, object]:
        return {
            "name": "shadow_lifecycle_teardown",
            "status": "passed",
            "shadow_database": "shadow_1234",
            "dbt_passed": True,
            "diff_changed_keys": ["1", "2"],
            "diff_added_keys": [],
            "diff_removed_keys": [],
            "prod_snapshot_unchanged": True,
            "shadow_database_removed": True,
            "total_seconds": 0.2,
            "teardown_seconds": 0.05,
            "duration_seconds": 0.1,
            "leaked_shadow_databases": [],
        }

    for exc_label, boom in (
        ("runtime_error", lambda _s: (_ for _ in ()).throw(RuntimeError("boom"))),
        ("type_error", lambda _s: (_ for _ in ()).throw(TypeError("bad type"))),
        ("index_error", lambda _s: (_ for _ in ()).throw(IndexError("empty list"))),
        ("clickhouse_error", lambda _s: (_ for _ in ()).throw(ClickHouseError("ch down"))),
        ("non_dict", lambda _s: None),
    ):
        fail_res = mod.drive_clickhouse_e2e(
            tmp_path / f"iso_ch_{exc_label}",
            checks=(
                ("cost_guard_precheck", _ok_cost),
                ("shadow_lifecycle_teardown", boom),
            ),
        )
        assert fail_res["passed"] is False, exc_label
        assert fail_res["skipped"] is False, exc_label
        assert fail_res["counts"] == {
            "expected": 2,
            "passed": 1,
            "failed": 1,
            "skipped": 0,
            "missing": 0,
        }, exc_label

    skip_check_res = mod.drive_clickhouse_e2e(
        tmp_path / "iso_ch_skip",
        checks=(
            ("cost_guard_precheck", _ok_cost),
            (
                "shadow_lifecycle_teardown",
                lambda _s: {
                    "name": "shadow_lifecycle_teardown",
                    "status": "skipped",
                    "duration_seconds": 0.0,
                },
            ),
        ),
    )
    assert skip_check_res["passed"] is False
    assert skip_check_res["counts"]["skipped"] == 1

    missing_res = mod.drive_clickhouse_e2e(
        tmp_path / "iso_ch_missing",
        checks=(("cost_guard_precheck", _ok_cost),),
    )
    assert missing_res["passed"] is False
    assert missing_res["counts"]["missing"] == 1

    spoof_res = mod.drive_clickhouse_e2e(
        tmp_path / "iso_ch_spoof",
        checks=(
            ("cost_guard_precheck", lambda _s: {**_ok_cost(_s), "name": "bogus"}),
            ("shadow_lifecycle_teardown", _ok_shadow),
        ),
    )
    assert spoof_res["passed"] is True
    assert [c["name"] for c in spoof_res["checks"]] == [
        "cost_guard_precheck",
        "shadow_lifecycle_teardown",
    ]

    leak_res = mod.drive_clickhouse_e2e(
        tmp_path / "iso_ch_leak",
        checks=(
            (
                "cost_guard_precheck",
                lambda _s: {**_ok_cost(_s), "leaked_shadow_databases": ["shadow_leaked"]},
            ),
            ("shadow_lifecycle_teardown", _ok_shadow),
        ),
    )
    assert leak_res["passed"] is False
    assert leak_res["leaked_shadow_databases"] == ["shadow_leaked"]

    bad_leak_res = mod.drive_clickhouse_e2e(
        tmp_path / "iso_ch_bad_leak",
        checks=(
            ("cost_guard_precheck", lambda _s: {**_ok_cost(_s), "leaked_shadow_databases": "bad"}),
            ("shadow_lifecycle_teardown", _ok_shadow),
        ),
    )
    assert bad_leak_res["passed"] is False
    assert bad_leak_res["counts"]["failed"] == 1

    # Illegal skip when DATAOPS_CLICKHOUSE_URL is set without --skip-clickhouse.
    _stub_heavy_verifier_stages(mod, monkeypatch)
    _stub_approval_and_remote_spark(mod, monkeypatch)
    monkeypatch.setenv("DATAOPS_CLICKHOUSE_URL", "http://default:pw@127.0.0.1:8123/prod_shop")
    with pytest.raises(RuntimeError, match="ClickHouse proof failed"):
        mod.main(["--proof-dir", str(tmp_path / "proof_illegal_skip")])

    # Validator tamper checks.
    valid_live = _make_valid_clickhouse_live_proof(mod)
    valid_env_skip = {
        "passed": False,
        "skipped": True,
        "skip_code": "env_unset",
        "reason": mod.CLICKHOUSE_SKIP_REASONS["env_unset"],
        "duration_seconds": 0.0,
        "expected_checks": list(mod.CLICKHOUSE_CHECK_NAMES),
        "counts": {"expected": 2, "passed": 0, "failed": 0, "skipped": 2, "missing": 0},
        "checks": [],
        "leaked_shadow_databases": [],
    }
    valid_flag_skip = {
        **valid_env_skip,
        "skip_code": "flag",
        "reason": mod.CLICKHOUSE_SKIP_REASONS["flag"],
    }

    def _write_proof(proof_dir: Path, payload: object) -> None:
        proof_dir.mkdir(parents=True, exist_ok=True)
        (proof_dir / "clickhouse_e2e.json").write_text(json.dumps(payload), encoding="utf-8")

    # Direct validator checks for skip require_live.
    skip_ok_dir = tmp_path / "val_skip_ok"
    _write_proof(skip_ok_dir, valid_env_skip)
    assert mod.validate_proof_artifacts(skip_ok_dir, ("clickhouse_e2e.json",)) == ([], [])
    _, invalid_live = mod.validate_proof_artifacts(
        skip_ok_dir, ("clickhouse_e2e.json",), clickhouse_require_live=True
    )
    assert invalid_live

    flag_skip_dir = tmp_path / "val_flag_skip"
    _write_proof(flag_skip_dir, valid_flag_skip)
    assert mod.validate_proof_artifacts(flag_skip_dir, ("clickhouse_e2e.json",)) == ([], [])
    _, invalid_flag_live = mod.validate_proof_artifacts(
        flag_skip_dir, ("clickhouse_e2e.json",), clickhouse_require_live=True
    )
    assert invalid_flag_live

    live_ok_dir = tmp_path / "val_live_ok"
    _write_proof(live_ok_dir, valid_live)
    assert mod.validate_proof_artifacts(
        live_ok_dir, ("clickhouse_e2e.json",), clickhouse_require_live=True
    ) == ([], [])

    tamper_cases: list[tuple[str, Any]] = [
        ("missing", lambda p: p.unlink(missing_ok=True)),
        ("empty", lambda p: p.write_text("", encoding="utf-8")),
        ("malformed", lambda p: p.write_text("{bad json", encoding="utf-8")),
        ("invalid_utf8", lambda p: p.write_bytes(b"\xff\xfe\x00")),
        (
            "skipped_and_passed",
            lambda p: p.write_text(json.dumps({**valid_env_skip, "passed": True}), encoding="utf-8"),
        ),
        (
            "not_skipped_and_failed",
            lambda p: p.write_text(json.dumps({**valid_live, "passed": False}), encoding="utf-8"),
        ),
        (
            "unknown_skip_code",
            lambda p: p.write_text(
                json.dumps({**valid_env_skip, "skip_code": "other"}), encoding="utf-8"
            ),
        ),
        (
            "unhashable_skip_code",
            lambda p: p.write_text(
                json.dumps({**valid_env_skip, "skip_code": ["env_unset"]}), encoding="utf-8"
            ),
        ),
        (
            "mismatched_reason",
            lambda p: p.write_text(
                json.dumps({**valid_env_skip, "reason": "wrong"}), encoding="utf-8"
            ),
        ),
        (
            "non_empty_checks_on_skip",
            lambda p: p.write_text(
                json.dumps({**valid_env_skip, "checks": [valid_live["checks"][0]]}),
                encoding="utf-8",
            ),
        ),
        (
            "leaked_db_on_skip",
            lambda p: p.write_text(
                json.dumps({**valid_env_skip, "leaked_shadow_databases": ["shadow_x"]}),
                encoding="utf-8",
            ),
        ),
        (
            "leaked_db_on_live",
            lambda p: p.write_text(
                json.dumps({**valid_live, "leaked_shadow_databases": ["shadow_x"]}),
                encoding="utf-8",
            ),
        ),
        (
            "bool_in_skip_counts",
            lambda p: p.write_text(
                json.dumps(
                    {**valid_env_skip, "counts": {**valid_env_skip["counts"], "failed": False}}
                ),
                encoding="utf-8",
            ),
        ),
        (
            "float_in_live_counts",
            lambda p: p.write_text(
                json.dumps({**valid_live, "counts": {**valid_live["counts"], "passed": 2.0}}),
                encoding="utf-8",
            ),
        ),
        (
            "nan_duration",
            lambda p: p.write_text(
                json.dumps({**valid_live, "duration_seconds": float("nan")}), encoding="utf-8"
            ),
        ),
        (
            "inf_duration",
            lambda p: p.write_text(
                json.dumps({**valid_live, "duration_seconds": float("inf")}), encoding="utf-8"
            ),
        ),
        (
            "negative_duration",
            lambda p: p.write_text(
                json.dumps({**valid_live, "duration_seconds": -0.1}), encoding="utf-8"
            ),
        ),
        (
            "bool_duration",
            lambda p: p.write_text(
                json.dumps({**valid_live, "duration_seconds": True}), encoding="utf-8"
            ),
        ),
        (
            "unhashable_check_name",
            lambda p: p.write_text(
                json.dumps(
                    {
                        **valid_live,
                        "checks": [
                            valid_live["checks"][0],
                            {**valid_live["checks"][1], "name": ["bad"]},
                        ],
                    }
                ),
                encoding="utf-8",
            ),
        ),
        (
            "duplicate_check_name",
            lambda p: p.write_text(
                json.dumps(
                    {
                        **valid_live,
                        "checks": [
                            valid_live["checks"][0],
                            {**valid_live["checks"][0]},
                        ],
                    }
                ),
                encoding="utf-8",
            ),
        ),
        (
            "connection_leaks_password",
            lambda p: p.write_text(
                json.dumps(
                    {**valid_live, "connection": {**valid_live["connection"], "password": "pw"}}
                ),
                encoding="utf-8",
            ),
        ),
        (
            "connection_leaks_url",
            lambda p: p.write_text(
                json.dumps(
                    {
                        **valid_live,
                        "connection": {
                            **valid_live["connection"],
                            "url": "http://default:pw@127.0.0.1:8123/prod",
                        },
                    }
                ),
                encoding="utf-8",
            ),
        ),
        (
            "bad_cost_guard_executed",
            lambda p: p.write_text(
                json.dumps(
                    {
                        **valid_live,
                        "checks": [
                            {**valid_live["checks"][0], "rows_executed": 1},
                            valid_live["checks"][1],
                        ],
                    }
                ),
                encoding="utf-8",
            ),
        ),
        (
            "bad_cost_guard_explain",
            lambda p: p.write_text(
                json.dumps(
                    {
                        **valid_live,
                        "checks": [
                            {**valid_live["checks"][0], "bytes_explain": 0},
                            valid_live["checks"][1],
                        ],
                    }
                ),
                encoding="utf-8",
            ),
        ),
        (
            "bad_shadow_prefix",
            lambda p: p.write_text(
                json.dumps(
                    {
                        **valid_live,
                        "checks": [
                            valid_live["checks"][0],
                            {**valid_live["checks"][1], "shadow_database": "prod_shop"},
                        ],
                    }
                ),
                encoding="utf-8",
            ),
        ),
        (
            "bad_diff_keys",
            lambda p: p.write_text(
                json.dumps(
                    {
                        **valid_live,
                        "checks": [
                            valid_live["checks"][0],
                            {**valid_live["checks"][1], "diff_changed_keys": ["1"]},
                        ],
                    }
                ),
                encoding="utf-8",
            ),
        ),
        (
            "over_limit_total_seconds",
            lambda p: p.write_text(
                json.dumps(
                    {
                        **valid_live,
                        "checks": [
                            valid_live["checks"][0],
                            {**valid_live["checks"][1], "total_seconds": 180.0},
                        ],
                    }
                ),
                encoding="utf-8",
            ),
        ),
        (
            "over_limit_teardown_seconds",
            lambda p: p.write_text(
                json.dumps(
                    {
                        **valid_live,
                        "checks": [
                            valid_live["checks"][0],
                            {**valid_live["checks"][1], "teardown_seconds": 30.0},
                        ],
                    }
                ),
                encoding="utf-8",
            ),
        ),
    ]

    orig_validate = mod.validate_proof_artifacts
    monkeypatch.setattr(
        mod,
        "drive_clickhouse_e2e",
        lambda _root, *, skip_clickhouse=False, clickhouse_url=None: valid_live,
    )
    for case_name, mutate in tamper_cases:
        proof_case = tmp_path / f"ch_case_{case_name}"

        def _mutating_validate(
            proof_dir: Path,
            expected_artifacts: tuple[str, ...] = mod.EXPECTED_PROOF_ARTIFACTS,
            *,
            clickhouse_require_live: bool = False,
            _mutate=mutate,
        ) -> tuple[list[str], list[str]]:
            _mutate(proof_dir / "clickhouse_e2e.json")
            return orig_validate(
                proof_dir,
                expected_artifacts,
                clickhouse_require_live=clickhouse_require_live,
            )

        monkeypatch.setattr(mod, "validate_proof_artifacts", _mutating_validate)
        assert mod.main(["--proof-dir", str(proof_case)]) == 1, case_name


def test_verify_dataops_harness_end_to_end_and_proof_survival(tmp_path: Path) -> None:
    """Run verify-dataops-harness end-to-end and prove all 9 proof artifacts survive teardown."""
    proof_dir = tmp_path / "durable_proof"
    script = SKILLS_ROOT / "verify-dataops-harness" / "scripts" / "run_verification.py"
    ws_before = _snapshot_tree(REPO_ROOT / "workspace")
    runs_before = _snapshot_tree(REPO_ROOT / "runs")
    env = os.environ.copy()
    env.pop("DATAOPS_CLICKHOUSE_URL", None)
    proc = subprocess.run(
        [sys.executable, str(script), "--proof-dir", str(proof_dir)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert _snapshot_tree(REPO_ROOT / "workspace") == ws_before
    assert _snapshot_tree(REPO_ROOT / "runs") == runs_before

    summary = json.loads(proc.stdout)
    assert summary["passed"] is True
    assert summary["isolated_removed"] is True
    assert not Path(summary["isolated_root"]).exists()
    assert summary["missing_artifacts"] == []
    assert summary["invalid_artifacts"] == []
    assert "approval_daemon.json" in summary["artifacts"]
    assert "remote_spark_e2e.json" in summary["artifacts"]
    assert "clickhouse_e2e.json" in summary["artifacts"]
    assert summary["approval_daemon"]["passed"] is True
    assert summary["remote_spark"]["passed"] is True
    assert summary["clickhouse"]["skipped"] is True
    assert summary["clickhouse"]["passed"] is False
    assert summary["clickhouse"]["skip_code"] == "env_unset"

    expected_artifacts = (
        "doctor.json",
        "cli_lifecycle.json",
        "formal_check.json",
        "approval_daemon.json",
        "remote_spark_e2e.json",
        "clickhouse_e2e.json",
        "ablation_report.md",
        "external_e2e.json",
        "verification_summary.md",
    )
    assert summary["artifacts"] == list(expected_artifacts)
    for artifact in expected_artifacts:
        p = proof_dir / artifact
        assert p.is_file() and p.stat().st_size > 0, f"Missing or empty proof: {artifact}"

    summary_md = (proof_dir / "verification_summary.md").read_text(encoding="utf-8")
    assert "approval_daemon.json" in summary_md
    assert "remote_spark_e2e.json" in summary_md
    assert "clickhouse_e2e.json" in summary_md

    ch_data = json.loads((proof_dir / "clickhouse_e2e.json").read_text(encoding="utf-8"))
    assert ch_data["passed"] is False
    assert ch_data["skipped"] is True
    assert ch_data["skip_code"] == "env_unset"
    assert ch_data["reason"] == "DATAOPS_CLICKHOUSE_URL is not set"
    assert ch_data["checks"] == []
    assert ch_data["leaked_shadow_databases"] == []

    approval_data = json.loads((proof_dir / "approval_daemon.json").read_text(encoding="utf-8"))
    assert approval_data["passed"] is True
    assert approval_data["duration_seconds"] > 0
    assert approval_data["counts"] == {
        "expected": 2,
        "passed": 2,
        "failed": 0,
        "skipped": 0,
        "missing": 0,
    }
    assert approval_data["lingering_daemon_pids"] == []
    checks_by_name = {entry["name"]: entry for entry in approval_data["checks"]}
    assert set(checks_by_name) == {"pause_approve_replay", "pause_reject_replay"}
    assert checks_by_name["pause_approve_replay"]["status"] == "passed"
    assert checks_by_name["pause_approve_replay"]["final_status"] == "RESOLVED"
    assert checks_by_name["pause_approve_replay"]["promotion_mode"] == "github_pr"
    assert checks_by_name["pause_approve_replay"]["replay_toast_type"] == "info"
    assert checks_by_name["pause_reject_replay"]["status"] == "passed"
    assert checks_by_name["pause_reject_replay"]["final_status"] == "RUNNING"
    assert checks_by_name["pause_reject_replay"]["rejection_count"] == 1
    assert checks_by_name["pause_reject_replay"]["max_turns"] == 28
    assert checks_by_name["pause_reject_replay"]["replay_toast_type"] == "info"

    rs_data = json.loads((proof_dir / "remote_spark_e2e.json").read_text(encoding="utf-8"))
    assert rs_data["passed"] is True
    assert rs_data["duration_seconds"] >= 0
    assert rs_data["counts"] == {
        "expected": 2,
        "passed": 2,
        "failed": 0,
        "skipped": 0,
        "missing": 0,
    }
    assert rs_data["active_jobs"] == []
    assert rs_data["outstanding_jobs"] == []
    rs_by_name = {entry["name"]: entry for entry in rs_data["checks"]}
    assert set(rs_by_name) == {"success_lifecycle", "timeout_cancel_teardown"}
    assert rs_by_name["success_lifecycle"]["state"] == "succeeded"
    assert rs_by_name["success_lifecycle"]["events"] == [
        "submit",
        "poll",
        "fetch_logs",
        "fetch_metrics",
        "teardown",
    ]
    assert rs_by_name["success_lifecycle"]["oracle_passed"] is True
    assert rs_by_name["success_lifecycle"]["shadow_dir_removed"] is True
    assert rs_by_name["timeout_cancel_teardown"]["state"] == "timed_out"
    assert rs_by_name["timeout_cancel_teardown"]["timed_out"] is True
    assert rs_by_name["timeout_cancel_teardown"]["cancelled"] is True
    assert rs_by_name["timeout_cancel_teardown"]["shadow_dir_removed"] is True

    cli_data = json.loads((proof_dir / "cli_lifecycle.json").read_text(encoding="utf-8"))
    assert cli_data["final_status"]["status"] == "RESOLVED"
    assert abs(cli_data["promoted_gmv_total"] - cli_data["baseline_gmv_total"]) <= 0.01

    ext_data = json.loads((proof_dir / "external_e2e.json").read_text(encoding="utf-8"))
    assert ext_data["passed"] is True
    assert ext_data["duckdb"]["passed"] is True
    assert ext_data["duckdb"]["after_approve"]["pr_action"] == "created"
    if sys.platform != "win32":
        assert not ext_data["postgres"].get("skipped"), ext_data["postgres"]
        assert ext_data["postgres"]["passed"] is True
        assert ext_data["postgres"]["after_approve"]["pr_action"] == "created"
        assert ext_data["postgres"]["leaked_shadow_schemas"] == 0
