from __future__ import annotations

import http.client
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import yaml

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
            _mutate=mutate,
        ) -> tuple[list[str], list[str]]:
            _mutate(proof_dir / "approval_daemon.json")
            return orig_validate(proof_dir, expected_artifacts)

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
            _mutate=mutate,
        ) -> tuple[list[str], list[str]]:
            _mutate(proof_dir / "remote_spark_e2e.json")
            return orig_validate(proof_dir, expected_artifacts)

        monkeypatch.setattr(mod, "validate_proof_artifacts", _mutating_validate)
        assert mod.main(["--proof-dir", str(proof_case)]) == 1, case_name


def test_verify_dataops_harness_end_to_end_and_proof_survival(tmp_path: Path) -> None:
    """Run verify-dataops-harness end-to-end and prove all 8 proof artifacts survive teardown."""
    proof_dir = tmp_path / "durable_proof"
    script = SKILLS_ROOT / "verify-dataops-harness" / "scripts" / "run_verification.py"
    ws_before = _snapshot_tree(REPO_ROOT / "workspace")
    runs_before = _snapshot_tree(REPO_ROOT / "runs")
    proc = subprocess.run(
        [sys.executable, str(script), "--proof-dir", str(proof_dir)],
        cwd=REPO_ROOT,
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
    assert summary["approval_daemon"]["passed"] is True
    assert summary["remote_spark"]["passed"] is True

    expected_artifacts = (
        "doctor.json",
        "cli_lifecycle.json",
        "formal_check.json",
        "approval_daemon.json",
        "remote_spark_e2e.json",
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
