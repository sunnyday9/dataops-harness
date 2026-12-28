from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.ablation_runner import ArmConfig
from benchmarks.scenarios.base import FaultScenario, InjectionOutcome
from src.core.context import (
    IncidentInput,
    PrincipalRole,
    RunState,
    ToolCall,
    ToolResult,
    UserContext,
)
from src.core.policy import load_policies
from src.core.raw_manifest import (
    RawSampleManifest,
    build_raw_sample_manifest,
    find_raw_manifest_hint,
    write_raw_sample_manifest,
)
from src.core.rca import OracleVerdict
from src.core.shadow_verifier import HiddenRegressionOracle, ReadonlyQueryFn
from src.hooks.pii_redactor import PiiRedactorHook, redact_pii_text


class _PassingOracle:
    def verify(
        self,
        *,
        prod_workspace: Path,
        worktree_dir: Path,
        shadow_silver_dir: Path,
        shadow_duckdb_path: Path,
        changed_files: list[str],
        unified_diff: str,
        query_fn: ReadonlyQueryFn | None = None,
    ) -> OracleVerdict:
        return OracleVerdict(passed=True, reasons=[])


class _SyntheticScenario(FaultScenario):
    title = "Synthetic raw manifest check"
    category = "spark"
    default_role: PrincipalRole = "de"

    def __init__(self, scenario_id: str, outcome: InjectionOutcome) -> None:
        self.scenario_id = scenario_id
        self._outcome = outcome

    def inject(
        self, workspace_dir: Path, *, event_log_dir: Path | None = None
    ) -> InjectionOutcome:
        return self._outcome

    def build_oracle(self, outcome: InjectionOutcome) -> HiddenRegressionOracle:
        return _PassingOracle()

    def reference_fix_patch(self, outcome: InjectionOutcome) -> str | None:
        return ""


def _make_state(role: PrincipalRole = "de", run_id: str = "run-raw-manifest") -> RunState:
    return RunState(
        run_id=run_id,
        incident=IncidentInput(
            incident_id="inc-raw-1",
            title="Raw drift",
            summary="Investigate schema drift.",
        ),
        user_context=UserContext(role=role),
    )


def test_redact_pii_text_covers_all_patterns_and_hook_unchanged() -> None:
    sample = (
        "email=alice@example.com prc=110101199001011234 ssn=123-45-6789 "
        "nid=NID-123456-78 cn=+86-138-1234-5678 intl=+1-415-555-0199"
    )
    redacted = redact_pii_text(sample, lambda cat, _val: f"<REDACTED:{cat}>")
    assert "alice@example.com" not in redacted
    assert "110101199001011234" not in redacted
    assert "123-45-6789" not in redacted
    assert "NID-123456-78" not in redacted
    assert "138-1234-5678" not in redacted
    assert "415-555-0199" not in redacted
    assert redacted == (
        "email=<REDACTED:EMAIL> prc=<REDACTED:ID> ssn=<REDACTED:ID> "
        "nid=<REDACTED:ID> cn=<REDACTED:PHONE> intl=<REDACTED:PHONE>"
    )

    hook = PiiRedactorHook(policies=load_policies())
    state = _make_state()
    once = hook.redact_text(state, sample)
    twice = hook.redact_text(state, once)
    assert once == twice
    assert "alice@example.com" not in once
    assert "110101199001011234" not in once
    assert "123-45-6789" not in once
    assert "NID-123456-78" not in once
    assert "138-1234-5678" not in once
    assert "415-555-0199" not in once
    decision = hook.on_post_tool_use(
        state,
        ToolCall(id="c1", name="read_file", arguments={"path": "notes.txt"}),
        ToolResult(tool_call_id="c1", name="read_file", output=sample),
    )
    assert decision.action == "modify"
    assert decision.modified_output == once


def test_role_visibility_da_none_sre_metadata_only_de_redacted_samples(tmp_path: Path) -> None:
    raw_dir = tmp_path / "lakehouse" / "raw"
    orders_dir = raw_dir / "orders"
    orders_dir.mkdir(parents=True)
    (orders_dir / "part-000.json").write_text(
        "\n".join(
            [
                json.dumps({"order_id": "O1", "amount": 10.5, "note": "ok"}),
                json.dumps({"order_id": "O2", "amount": 20.0, "note": "ok"}),
                json.dumps({"order_id": "O3", "amount": "$1,200.00", "note": "special"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    policies = load_policies()

    assert build_raw_sample_manifest(raw_dir, policies, role="da") is None

    sre_manifest = build_raw_sample_manifest(raw_dir, policies, role="sre")
    assert sre_manifest is not None
    assert sre_manifest.visibility == "metadata_only"
    assert len(sre_manifest.files) == 1
    sre_file = sre_manifest.files[0]
    assert sre_file.columns == ("order_id", "amount", "note")
    assert sre_file.type_histogram["amount"] == {"number": 2, "str": 1}
    assert sre_file.untrusted_sample_values == ()
    assert "$1,200.00" not in sre_manifest.model_dump_json()

    de_manifest = build_raw_sample_manifest(raw_dir, policies, role="de")
    assert de_manifest is not None
    assert de_manifest.visibility == "redacted_samples"
    assert de_manifest.files[0].untrusted_sample_values
    assert "$1,200.00" in de_manifest.model_dump_json()


def test_pii_blocklist_csv_and_regex_pii_in_json_note(tmp_path: Path) -> None:
    raw_dir = tmp_path / "lakehouse" / "raw"
    users_dir = raw_dir / "users"
    orders_dir = raw_dir / "orders"
    users_dir.mkdir(parents=True)
    orders_dir.mkdir(parents=True)
    (users_dir / "users.csv").write_text(
        "user_id,email,phone,national_id,country\n"
        "u1,secret@example.org,+8613900001111,110101199202021234,CN\n"
        "u2,bob@example.org,+1-415-555-0100,NID-987654-12,US\n",
        encoding="utf-8",
    )
    (orders_dir / "orders.json").write_text(
        json.dumps(
            {
                "order_id": "O10",
                "amount": 55.0,
                "note": "contact carol@example.net or +1-650-555-0142 ref 123-45-6789",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    manifest = build_raw_sample_manifest(raw_dir, load_policies(), role="de")
    assert manifest is not None
    serialized = manifest.model_dump_json()
    for secret in (
        "secret@example.org",
        "+8613900001111",
        "110101199202021234",
        "bob@example.org",
        "415-555-0100",
        "NID-987654-12",
        "carol@example.net",
        "650-555-0142",
        "123-45-6789",
    ):
        assert secret not in serialized

    by_path = {f.rel_path: f for f in manifest.files}
    user_row = by_path["users/users.csv"].untrusted_sample_values[0]
    assert user_row["email"] == "<REDACTED:email>"
    assert user_row["phone"] == "<REDACTED:phone>"
    assert user_row["national_id"] == "<REDACTED:national_id>"
    assert user_row["country"] == "CN"

    order_row = by_path["orders/orders.json"].untrusted_sample_values[0]
    assert "<REDACTED:EMAIL>" in order_row["note"]
    assert "<REDACTED:PHONE>" in order_row["note"]
    assert "<REDACTED:ID>" in order_row["note"]


def test_symlinks_hidden_and_temp_files_are_rejected(tmp_path: Path) -> None:
    raw_dir = tmp_path / "lakehouse" / "raw"
    raw_dir.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    secret_file = outside / "secret.json"
    secret_file.write_text('{"secret": "TOP_SECRET_VALUE"}\n', encoding="utf-8")

    (raw_dir / "valid.jsonl").write_text('{"id": 1, "val": "ok"}\n', encoding="utf-8")
    (raw_dir / ".hidden.json").write_text('{"hidden": "HIDDEN_VALUE"}\n', encoding="utf-8")
    (raw_dir / "staging.json.tmp").write_text('{"temp": "TEMP_VALUE"}\n', encoding="utf-8")
    (raw_dir / "escape.json").symlink_to(secret_file)
    (raw_dir / "escape_dir").symlink_to(outside)

    manifest = build_raw_sample_manifest(raw_dir, load_policies(), role="de")
    assert manifest is not None
    paths = [f.rel_path for f in manifest.files]
    assert paths == ["valid.jsonl"]
    serialized = manifest.model_dump_json()
    assert "TOP_SECRET_VALUE" not in serialized
    assert "HIDDEN_VALUE" not in serialized
    assert "TEMP_VALUE" not in serialized


def test_control_chars_stripped_and_values_capped_at_80_chars(tmp_path: Path) -> None:
    raw_dir = tmp_path / "lakehouse" / "raw"
    raw_dir.mkdir(parents=True)
    payload = "line1\r\nline2\t\x00\x1b[31m\x7f" + ("x" * 120)
    (raw_dir / "events.json").write_text(
        json.dumps({"id": 1, "msg": payload}) + "\n",
        encoding="utf-8",
    )

    manifest = build_raw_sample_manifest(raw_dir, load_policies(), role="de", max_value_chars=80)
    assert manifest is not None
    msg = manifest.files[0].untrusted_sample_values[0]["msg"]
    assert len(msg) == 80
    assert "\r" not in msg
    assert "\n" not in msg
    assert "\t" not in msg
    assert all(ord(ch) >= 0x20 and ord(ch) != 0x7F for ch in msg)
    assert msg.startswith("line1  line2 ")


def test_manifest_caps_set_truncated_and_drop_samples_first(tmp_path: Path) -> None:
    raw_dir = tmp_path / "lakehouse" / "raw"
    raw_dir.mkdir(parents=True)
    for idx in range(4):
        lines = [
            json.dumps({"id": r, "payload": f"f{idx}-r{r}-" + ("a" * 70)})
            for r in range(6)
        ]
        (raw_dir / f"part_{idx}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    manifest = build_raw_sample_manifest(
        raw_dir,
        load_policies(),
        role="de",
        max_manifest_chars=1200,
    )
    assert manifest is not None
    assert manifest.truncated is True
    assert len(manifest.model_dump_json()) <= 1200
    assert len(manifest.files) == 4
    assert any(len(f.untrusted_sample_values) < 5 for f in manifest.files)

    capped_files = build_raw_sample_manifest(
        raw_dir,
        load_policies(),
        role="de",
        max_files=2,
        max_bytes_per_file=150,
    )
    assert capped_files is not None
    assert capped_files.truncated is True
    assert len(capped_files.files) == 2


def test_minority_type_sampling_surfaces_eof_formatted_and_corrupt_values(tmp_path: Path) -> None:
    raw_dir = tmp_path / "lakehouse" / "raw" / "orders"
    raw_dir.mkdir(parents=True)
    rows = [json.dumps({"id": i, "amount": float(i % 100) + 0.5}) for i in range(5975)]
    rows.extend(
        json.dumps({"id": 5975 + i, "amount": f"${1200 + i:,}.00"}) for i in range(20)
    )
    rows.extend(json.dumps({"id": 5995 + i, "amount": "corrupt_amt"}) for i in range(5))
    (raw_dir / "part-000.json").write_text("\n".join(rows) + "\n", encoding="utf-8")

    manifest = build_raw_sample_manifest(
        raw_dir.parent,
        load_policies(),
        role="de",
        max_samples_per_file=5,
    )
    assert manifest is not None
    profile = manifest.files[0]
    assert profile.line_count == 6000
    assert profile.type_histogram["amount"] == {"number": 5975, "str": 25}
    sample_amounts = [row["amount"] for row in profile.untrusted_sample_values]
    assert any(val.startswith("$") and val.endswith(".00") for val in sample_amounts)
    assert "corrupt_amt" in sample_amounts
    serialized_rows = [json.dumps(row, sort_keys=True) for row in profile.untrusted_sample_values]
    assert len(serialized_rows) == len(set(serialized_rows))


def test_write_and_find_raw_sample_manifest_sanitizes_and_rejects_symlinks(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    raw_dir = ws / "lakehouse" / "raw"
    raw_dir.mkdir(parents=True)
    (raw_dir / "t.csv").write_text("id,val\n1,hello\n", encoding="utf-8")
    incidents_dir = ws / "incidents"
    policies = load_policies()

    assert find_raw_manifest_hint(ws) is None
    assert write_raw_sample_manifest(raw_dir, incidents_dir, "inc-da", policies, role="da") is None
    assert not (incidents_dir / "inc-da").exists()

    written = write_raw_sample_manifest(
        raw_dir, incidents_dir, "../../escape/id", policies, role="de"
    )
    assert written is not None
    assert written.resolve().is_relative_to(incidents_dir.resolve())
    loaded = RawSampleManifest.model_validate_json(written.read_text(encoding="utf-8"))
    assert loaded.visibility == "redacted_samples"
    rel = written.resolve().relative_to(ws.resolve()).as_posix()
    assert (
        find_raw_manifest_hint(ws)
        == (
            "Hint: lakehouse/raw/ is not mounted in workspace/; "
            f'inspect read-only raw schema/samples with read_file(path="{rel}").'
        )
    )

    sym_ws = tmp_path / "sym_ws"
    sym_inc = sym_ws / "incidents" / "inc1"
    sym_inc.mkdir(parents=True)
    (sym_inc / "raw_sample_manifest.json").symlink_to(written)
    assert find_raw_manifest_hint(sym_ws) is None


def test_policy_rbac_blocks_da_from_raw_manifest_variants_and_allows_de_sre(
    tmp_path: Path,
) -> None:
    from src.hooks.policy_rbac import PolicyRbacHook

    ws = tmp_path / "ws"
    manifest = ws / "incidents" / "inc1" / "raw_sample_manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"visibility": "redacted_samples", "files": []}\n', encoding="utf-8")
    (ws / "dbt_project" / "models" / "marts").mkdir(parents=True)
    (ws / "dbt_project" / "models" / "marts" / "fct_daily_gmv.sql").write_text(
        "SELECT 1\n", encoding="utf-8"
    )
    (ws / "manifest_link.json").symlink_to(manifest)

    policies = load_policies()
    hook = PolicyRbacHook(policies=policies, workspace_dir=ws)
    da_state = _make_state(role="da")
    de_state = _make_state(role="de")
    sre_state = _make_state(role="sre")

    for target in (
        "incidents/inc1/raw_sample_manifest.json",
        "./incidents/inc1/raw_sample_manifest.json",
        "incidents/other/../inc1/raw_sample_manifest.json",
        r"incidents\inc1\raw_sample_manifest.json",
        "manifest_link.json",
    ):
        for tool in ("read_file", "grep_search"):
            args = {"path": target} if tool == "read_file" else {"pattern": "files", "path": target}
            decision = hook.on_pre_tool_use(da_state, ToolCall(id="t1", name=tool, arguments=args))
            assert decision.action == "block", f"Expected da blocked for {tool}({target!r})"

    allowed_da = hook.on_pre_tool_use(
        da_state,
        ToolCall(
            id="t2",
            name="read_file",
            arguments={"path": "dbt_project/models/marts/fct_daily_gmv.sql"},
        ),
    )
    assert allowed_da.action == "allow"

    for allowed_state in (de_state, sre_state):
        decision = hook.on_pre_tool_use(
            allowed_state,
            ToolCall(
                id="t3",
                name="read_file",
                arguments={"path": "incidents/inc1/raw_sample_manifest.json"},
            ),
        )
        assert decision.action == "allow"

    custom_policies = policies.model_copy(deep=True)
    custom_policies.roles["da"].allow_read_spark_event_logs = True
    custom_hook = PolicyRbacHook(policies=custom_policies, workspace_dir=ws)
    decision = custom_hook.on_pre_tool_use(
        da_state,
        ToolCall(
            id="t4",
            name="read_file",
            arguments={"path": "incidents/inc1/raw_sample_manifest.json"},
        ),
    )
    assert decision.action == "block"


def test_sql_guard_still_blocks_and_appends_manifest_hint_only_for_all_layers(
    tmp_path: Path,
) -> None:
    from src.hooks.sql_guard import SqlGuardHook

    ws = tmp_path / "ws"
    manifest = ws / "incidents" / "inc1" / "raw_sample_manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"visibility": "redacted_samples", "files": []}\n', encoding="utf-8")
    expected_hint = (
        'Hint: lakehouse/raw/ is not mounted in workspace/; '
        'inspect read-only raw schema/samples with '
        'read_file(path="incidents/inc1/raw_sample_manifest.json").'
    )

    hook = SqlGuardHook(policies=load_policies(), workspace_dir=ws)
    for blocked_sql in (
        "SELECT * FROM read_json_auto('lakehouse/raw/orders/part-000.json') LIMIT 5",
        "SELECT * FROM glob('lakehouse/raw/*') LIMIT 5",
    ):
        de_dec = hook.on_pre_tool_use(
            _make_state("de"), ToolCall(id="s1", name="run_sql_readonly", arguments={"sql": blocked_sql})
        )
        assert de_dec.action == "block"
        assert de_dec.reason.startswith("Blocked SQL function:")
        assert de_dec.reason.endswith(f"\n{expected_hint}")

        sre_dec = hook.on_pre_tool_use(
            _make_state("sre"), ToolCall(id="s2", name="run_sql_readonly", arguments={"sql": blocked_sql})
        )
        assert sre_dec.action == "block"
        assert sre_dec.reason.endswith(f"\n{expected_hint}")

        da_dec = hook.on_pre_tool_use(
            _make_state("da"), ToolCall(id="s3", name="run_sql_readonly", arguments={"sql": blocked_sql})
        )
        assert da_dec.action == "block"
        assert "raw_sample_manifest.json" not in da_dec.reason

    no_manifest_ws = tmp_path / "empty_ws"
    no_manifest_ws.mkdir()
    empty_hook = SqlGuardHook(policies=load_policies(), workspace_dir=no_manifest_ws)
    plain_dec = empty_hook.on_pre_tool_use(
        _make_state("de"),
        ToolCall(
            id="s4",
            name="run_sql_readonly",
            arguments={"sql": "SELECT * FROM read_json_auto('lakehouse/raw/a.json') LIMIT 5"},
        ),
    )
    assert plain_dec.action == "block"
    assert "\nHint:" not in plain_dec.reason


def test_tool_registry_appends_manifest_hint_on_duckdb_fs_disabled(tmp_path: Path) -> None:
    import duckdb

    from src.adapters.base import SqlQueryResult
    from src.adapters.duckdb_adapter import DuckDBAdapter
    from src.tools.registry import ToolRegistry

    class _BlockedFsDuckDB(DuckDBAdapter):
        def __init__(self) -> None:
            pass

        def execute_readonly(self, sql: str) -> SqlQueryResult:
            raise duckdb.PermissionException(
                "Permission Error: Cannot access file '/tmp/x.json' - "
                "file system operations are disabled by configuration"
            )

    ws = tmp_path / "ws"
    manifest = ws / "incidents" / "inc1" / "raw_sample_manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"visibility": "redacted_samples", "files": []}\n', encoding="utf-8")
    expected_hint = (
        'Hint: lakehouse/raw/ is not mounted in workspace/; '
        'inspect read-only raw schema/samples with '
        'read_file(path="incidents/inc1/raw_sample_manifest.json").'
    )

    registry = ToolRegistry(ws, duckdb_adapter=_BlockedFsDuckDB())
    res = registry.execute(
        ToolCall(id="r1", name="run_sql_readonly", arguments={"sql": "SELECT 1"})
    )
    assert res.is_error is True
    assert "file system operations are disabled" in res.output.lower()
    assert res.output.endswith(f"\n{expected_hint}")

    empty_ws = tmp_path / "empty_ws"
    empty_ws.mkdir()
    empty_registry = ToolRegistry(empty_ws, duckdb_adapter=_BlockedFsDuckDB())
    res_empty = empty_registry.execute(
        ToolCall(id="r2", name="run_sql_readonly", arguments={"sql": "SELECT 1"})
    )
    assert res_empty.is_error is True
    assert "raw_sample_manifest.json" not in res_empty.output



def test_ablation_runner_writes_identical_manifest_across_arms_without_mutating_incident(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    from benchmarks.ablation_runner import ARM_CONFIGS, AblationBenchmarkRunner
    from src.adapters.model_adapter import (
        FakeReplayModelAdapter,
        ModelAdapter,
        TurnRequest,
        TurnResponse,
    )
    from src.core.rca import ShadowVerificationResult

    arm_ws = tmp_path / "arm_ws"
    raw_dir = arm_ws / "lakehouse" / "raw" / "orders"
    raw_dir.mkdir(parents=True)
    (raw_dir / "part-000.json").write_text(
        "\n".join(
            [
                json.dumps({"order_id": "O1", "amount": 10.0}),
                json.dumps({"order_id": "O2", "amount": 12.0}),
                json.dumps({"order_id": "O3", "amount": "$99.00"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init"], cwd=arm_ws, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=arm_ws, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=arm_ws, check=True)
    subprocess.run(["git", "add", "."], cwd=arm_ws, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=arm_ws, check=True, capture_output=True)

    original_summary = "Orders revenue mismatch."
    base_incident = IncidentInput(
        incident_id="inc-ablation-1",
        title="Orders drift",
        summary=original_summary,
    )
    base_outcome = InjectionOutcome(
        scenario_id="synthetic_raw_manifest_check",
        category="spark",
        workspace_dir=arm_ws,
        incident=base_incident,
        reproduction_summary="repro",
    )
    scenario = _SyntheticScenario("synthetic_raw_manifest_check", base_outcome)

    monkeypatch.setattr(
        "benchmarks.ablation_runner.ShadowOverlayVerifier.verify",
        lambda self, run_id, wt: ShadowVerificationResult(
            run_id=run_id,
            worktree_path=str(wt),
            passed=True,
            failure_reasons=[],
            oracle_verdict=OracleVerdict(passed=True, reasons=[]),
        ),
    )

    seen_summaries: dict[str, str] = {}
    manifest_contents: dict[str, str] = {}

    def _model_factory(arm: ArmConfig, _outcome: InjectionOutcome) -> ModelAdapter:
        arm_id = arm.arm_id

        def _respond(request: TurnRequest) -> TurnResponse:
            seen_summaries[arm_id] = request.messages[0].content or ""
            return TurnResponse(
                content=json.dumps(
                    {
                        "incident_id": "inc-ablation-1",
                        "root_cause_summary": "done",
                        "suspected_assets": [],
                        "evidence": ["ok"],
                        "proposed_fix_summary": "ok",
                        "patched_files": [],
                        "engine": "spark",
                        "confidence": 0.9,
                    }
                )
            )

        return FakeReplayModelAdapter(_respond)

    runner = AblationBenchmarkRunner(
        provider="fake_replay",
        model_factory=_model_factory,
    )
    for arm_id in ("group_a", "group_b", "group_c"):
        arm = ARM_CONFIGS[arm_id]
        arm_runs_dir = tmp_path / "runs" / arm_id
        arm_runs_dir.mkdir(parents=True)
        runner._evaluate_fix_scenario(
            scenario,
            base_outcome,
            arm,
            arm_ws,
            arm_runs_dir,
        )
        manifest_path = (
            arm_runs_dir
            / f"{arm_id}-synthetic_raw_manifest_check"
            / "worktree"
            / "incidents"
            / "inc-ablation-1"
            / "raw_sample_manifest.json"
        )
        assert manifest_path.is_file(), f"Missing manifest for {arm_id}"
        manifest_contents[arm_id] = manifest_path.read_text(encoding="utf-8")

    assert base_outcome.incident.summary == original_summary
    assert not (arm_ws / "incidents").exists()
    assert len(set(manifest_contents.values())) == 1
    expected_hint = (
        'Hint: lakehouse/raw/ is not mounted in workspace/; '
        'inspect read-only raw schema/samples with '
        'read_file(path="incidents/inc-ablation-1/raw_sample_manifest.json").'
    )
    for arm_id in ("group_a", "group_b", "group_c"):
        payload = json.loads(seen_summaries[arm_id].split("\n", 1)[1])
        assert expected_hint in payload["summary"]
def test_multi_partition_budget_preserves_anomaly_samples_and_blocks_da_grep(
    tmp_path: Path,
) -> None:
    from src.hooks.policy_rbac import PolicyRbacHook
    from src.tools.registry import ToolRegistry

    ws = tmp_path / "ws"
    raw_dir = ws / "lakehouse" / "raw"
    (raw_dir / "exchange_rates").mkdir(parents=True)
    (raw_dir / "exchange_rates" / "exchange_rates.csv").write_text(
        "rate_date,currency,rate_to_usd\n2026-11-01,USD,1.0\n2026-11-01,EUR,1.08\n",
        encoding="utf-8",
    )
    (raw_dir / "users").mkdir(parents=True)
    (raw_dir / "users" / "users.csv").write_text(
        (
            "user_id,signup_date,country,email,phone,national_id\n"
            "U0001,2026-10-01,US,alice.secret@example.com,555-123-4567,NID-123456-78\n"
            "U0002,2026-10-02,GB,bob.private@example.com,555-987-6543,NID-876543-21\n"
        ),
        encoding="utf-8",
    )
    for day in range(1, 8):
        part_dir = raw_dir / "orders" / f"dt=2026-11-0{day}"
        part_dir.mkdir(parents=True)
        rows = [
            json.dumps(
                {
                    "order_id": f"ORD-{day}-{i:03d}",
                    "user_id": f"U{i:04d}",
                    "order_date": f"2026-11-0{day}",
                    "currency": "USD",
                    "amount_local": f"{10 + i}.50",
                    "status": "completed",
                    "note": f"synthetic order {day}-{i}",
                }
            )
            for i in range(12)
        ]
        if day == 7:
            rows.extend(
                [
                    json.dumps(
                        {
                            "order_id": "ORD-7-DRIFT-1",
                            "user_id": "U0001",
                            "order_date": "2026-11-07",
                            "currency": "USD",
                            "amount_local": "$1,200.00",
                            "status": "completed",
                            "note": "eof formatted currency",
                        }
                    ),
                    json.dumps(
                        {
                            "order_id": "ORD-7-DRIFT-2",
                            "user_id": "U0002",
                            "order_date": "2026-11-07",
                            "currency": "USD",
                            "amount_local": "CORRUPT",
                            "status": "completed",
                            "note": "eof corrupt amount",
                        }
                    ),
                ]
            )
        (part_dir / "orders.json").write_text("\n".join(rows) + "\n", encoding="utf-8")

    (ws / "dbt_project" / "models" / "marts").mkdir(parents=True)
    (ws / "dbt_project" / "models" / "marts" / "fct_daily_gmv.sql").write_text(
        "SELECT 1 AS gmv\n", encoding="utf-8"
    )

    policies = load_policies()
    written = write_raw_sample_manifest(raw_dir, ws / "incidents", "inc1", policies, role="de")
    assert written is not None
    written_text = written.read_text(encoding="utf-8")
    loaded = RawSampleManifest.model_validate_json(written_text)

    assert len(written_text) <= 3651
    assert loaded.truncated is True
    anom = next(f for f in loaded.files if f.rel_path == "orders/dt=2026-11-07/orders.json")
    assert anom.type_histogram["amount_local"] == {"numeric_str": 12, "str": 2}
    sample_amounts = [row["amount_local"] for row in anom.untrusted_sample_values]
    assert "$1,200.00" in sample_amounts
    assert "CORRUPT" in sample_amounts
    for secret in (
        "alice.secret@example.com",
        "bob.private@example.com",
        "555-123-4567",
        "555-987-6543",
        "NID-123456-78",
        "NID-876543-21",
    ):
        assert secret not in written_text

    hook = PolicyRbacHook(policies=policies, workspace_dir=ws)
    da_state = _make_state(role="da")
    de_state = _make_state(role="de")
    sre_state = _make_state(role="sre")
    assert (
        hook.on_pre_tool_use(
            da_state,
            ToolCall(
                id="r1",
                name="read_file",
                arguments={"path": "incidents/inc1/raw_sample_manifest.json"},
            ),
        ).action
        == "block"
    )
    for grep_path in (
        "incidents/inc1/raw_sample_manifest.json",
        "incidents/inc1",
        "incidents",
    ):
        assert (
            hook.on_pre_tool_use(
                da_state,
                ToolCall(
                    id="g-block",
                    name="grep_search",
                    arguments={"pattern": "CORRUPT", "path": grep_path},
                ),
            ).action
            == "block"
        ), f"Expected da blocked for grep_search(path={grep_path!r})"

    assert (
        hook.on_pre_tool_use(
            da_state,
            ToolCall(id="g-dot", name="grep_search", arguments={"pattern": "gmv", "path": "."}),
        ).action
        == "allow"
    )

    registry = ToolRegistry(ws)
    for grep_path in (".", "incidents", "incidents/inc1"):
        res = registry.execute(
            ToolCall(
                id="g-leak",
                name="grep_search",
                arguments={"pattern": "CORRUPT", "path": grep_path},
            )
        )
        assert not res.is_error
        assert "raw_sample_manifest.json" not in res.output
        assert "CORRUPT" not in res.output

    (ws / "incidents" / "inc1" / "dirty_note.txt").write_text("NOTE_MARKER\n", encoding="utf-8")
    for role_state in (de_state, sre_state):
        assert (
            hook.on_pre_tool_use(
                role_state,
                ToolCall(
                    id="g-inc-ok",
                    name="grep_search",
                    arguments={"pattern": "NOTE_MARKER", "path": "incidents"},
                ),
            ).action
            == "allow"
        )
    note_res = registry.execute(
        ToolCall(
            id="g-note",
            name="grep_search",
            arguments={"pattern": "NOTE_MARKER", "path": "incidents"},
        )
    )
    assert "NOTE_MARKER" in note_res.output
    direct_res = registry.execute(
        ToolCall(
            id="g-direct",
            name="grep_search",
            arguments={"pattern": "CORRUPT", "path": "incidents/inc1/raw_sample_manifest.json"},
        )
    )
    assert "CORRUPT" in direct_res.output


def test_control_c1_bidi_and_zero_width_chars_stripped_before_pii_redaction(
    tmp_path: Path,
) -> None:
    raw_dir = tmp_path / "lakehouse" / "raw"
    raw_dir.mkdir(parents=True)
    row = {
        "email_nul": "alice\x00@example.com",
        "phone_nul": "555-\x00123-4567",
        "nid_bel": "NID-123\x07456-78",
        "ssn_del": "123-45\x7f-6789",
        "cn_nul": "138\x0012345678",
        "prc_nul": "1101011990\x0001011234",
        "email_bidi": "bob\u202e@example.com",
        "email_zwsp": "carol\u200b@example.com",
        "phone_c1": "555-\u0085123-\u009b9999",
        "nid_lri_bom": "NID-999\u2066888\ufeff-77",
        "ls_ps": "a\u2028b\u2029c",
    }
    (raw_dir / "obfuscated.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    manifest = build_raw_sample_manifest(raw_dir, load_policies(), role="de")
    assert manifest is not None
    sample = manifest.files[0].untrusted_sample_values[0]
    assert sample["email_nul"] == "<REDACTED:EMAIL>"
    assert sample["phone_nul"] == "<REDACTED:PHONE>"
    assert sample["nid_bel"] == "<REDACTED:ID>"
    assert sample["ssn_del"] == "<REDACTED:ID>"
    assert sample["cn_nul"] == "<REDACTED:PHONE>"
    assert sample["prc_nul"] == "<REDACTED:ID>"
    assert sample["email_bidi"] == "<REDACTED:EMAIL>"
    assert sample["email_zwsp"] == "<REDACTED:EMAIL>"
    assert sample["phone_c1"] == "<REDACTED:PHONE>"
    assert sample["nid_lri_bom"] == "<REDACTED:ID>"
    assert sample["ls_ps"] == "abc"


def test_sre_metadata_only_sanitizes_redacts_and_caps_column_names(tmp_path: Path) -> None:
    raw_dir = tmp_path / "lakehouse" / "raw"
    raw_dir.mkdir(parents=True)
    long_col = "col_" + ("z" * 120)
    rows = [
        {"alice\u202e@example.com\x1b[31m": "v1", long_col: "v2", "amt": 1},
        {"amt\x00": "bad"},
    ]
    (raw_dir / "headers.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )

    manifest = build_raw_sample_manifest(raw_dir, load_policies(), role="sre", max_value_chars=80)
    assert manifest is not None
    assert manifest.visibility == "metadata_only"
    serialized = manifest.model_dump_json()
    assert "alice@example.com" not in serialized
    assert "\u202e" not in serialized
    assert "\x1b" not in serialized
    profile = manifest.files[0]
    assert profile.untrusted_sample_values == ()
    assert "<REDACTED:EMAIL>[31m" in profile.columns
    assert "<REDACTED:EMAIL>[31m" in profile.type_histogram
    assert all(len(col) <= 80 for col in profile.columns)
    assert all(len(col) <= 80 for col in profile.type_histogram)
    assert profile.columns.count("amt") == 1
    assert profile.type_histogram["amt"] == {"number": 1, "str": 1}


def test_whitespace_padded_pii_columns_redacted_in_json_and_csv(tmp_path: Path) -> None:
    raw_dir = tmp_path / "lakehouse" / "raw"
    raw_dir.mkdir(parents=True)
    (raw_dir / "padded.csv").write_text(
        'user_id, email , phone,"customer_email\t"\n'
        "u1,OPAQUE_CSV_EMAIL,OPAQUE_CSV_PHONE,OPAQUE_CSV_CUST\n",
        encoding="utf-8",
    )
    (raw_dir / "padded.jsonl").write_text(
        json.dumps(
            {
                "user_id": "u2",
                " email ": "OPAQUE_JSON_EMAIL",
                "national_id\n": "OPAQUE_JSON_NID",
                " phone": "OPAQUE_JSON_PHONE",
                "customer_email\t": "OPAQUE_JSON_CUST",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    manifest = build_raw_sample_manifest(raw_dir, load_policies(), role="de")
    assert manifest is not None
    serialized = manifest.model_dump_json()
    for secret in (
        "OPAQUE_CSV_EMAIL",
        "OPAQUE_CSV_PHONE",
        "OPAQUE_CSV_CUST",
        "OPAQUE_JSON_EMAIL",
        "OPAQUE_JSON_NID",
        "OPAQUE_JSON_PHONE",
        "OPAQUE_JSON_CUST",
    ):
        assert secret not in serialized

    by_path = {f.rel_path: f for f in manifest.files}
    for rel in ("padded.jsonl", "padded.csv"):
        sample_row = by_path[rel].untrusted_sample_values[0]
        for key, val in sample_row.items():
            if key != "user_id":
                assert val == f"<REDACTED:{key}>", f"Unexpected value for {key!r}: {val!r}"


def test_nested_dict_and_json_encoded_strings_redact_pii_and_unicode_escapes(
    tmp_path: Path,
) -> None:
    raw_dir = tmp_path / "lakehouse" / "raw"
    raw_dir.mkdir(parents=True)
    row = {
        "meta": {"national_id": "CUSTOM-TOKEN-999", "contact": "nest@example.com"},
        "items": [{"email": "OPAQUE_EMAIL_TOKEN"}, "555-444-5555"],
        "payload": '{"national_id": "JSON-TOKEN-777"}',
        "payload2": r'{"note": "uni\u0040example.com"}',
    }
    (raw_dir / "nested.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    manifest = build_raw_sample_manifest(raw_dir, load_policies(), role="de", max_value_chars=200)
    assert manifest is not None
    serialized = manifest.model_dump_json()
    for secret in (
        "CUSTOM-TOKEN-999",
        "nest@example.com",
        "OPAQUE_EMAIL_TOKEN",
        "555-444-5555",
        "JSON-TOKEN-777",
        "uni@example.com",
        r"uni\u0040example.com",
    ):
        assert secret not in serialized


def test_policy_rbac_blocks_da_git_inspect_manifest_and_incidents(tmp_path: Path) -> None:
    from src.hooks.policy_rbac import PolicyRbacHook

    hook = PolicyRbacHook(policies=load_policies(), workspace_dir=tmp_path)
    da_state = _make_state("da")
    de_state = _make_state("de")
    sre_state = _make_state("sre")

    for subcommand, args in (
        ("show", ["HEAD:incidents/inc1/raw_sample_manifest.json"]),
        ("log", ["--", "incidents/inc1/raw_sample_manifest.json"]),
        ("diff", ["incidents/"]),
        ("diff", [r"INCIDENTS\inc1\RAW_SAMPLE_MANIFEST.JSON"]),
        ("show", [":(top)incidents/inc1/raw_sample_manifest.json"]),
    ):
        decision = hook.on_pre_tool_use(
            da_state,
            ToolCall(id="g-blk", name="git_inspect", arguments={"subcommand": subcommand, "args": args}),
        )
        assert decision.action == "block", f"Expected da blocked on {subcommand} {args!r}"

    for subcommand, args in (
        ("status", []),
        ("log", ["--stat"]),
        ("diff", ["spark_jobs/"]),
    ):
        decision = hook.on_pre_tool_use(
            da_state,
            ToolCall(id="g-ok", name="git_inspect", arguments={"subcommand": subcommand, "args": args}),
        )
        assert decision.action == "allow", f"Expected da allowed on {subcommand} {args!r}"

    for state in (de_state, sre_state):
        decision = hook.on_pre_tool_use(
            state,
            ToolCall(
                id="g-allow",
                name="git_inspect",
                arguments={"subcommand": "show", "args": ["HEAD:incidents/inc1/raw_sample_manifest.json"]},
            ),
        )
        assert decision.action == "allow"


def test_oversized_csv_field_sets_truncated_without_crashing(tmp_path: Path) -> None:
    raw_dir = tmp_path / "lakehouse" / "raw"
    raw_dir.mkdir(parents=True)
    (raw_dir / "huge.csv").write_text("id,blob\n1," + ("a" * 140_000) + "\n", encoding="utf-8")

    manifest = build_raw_sample_manifest(raw_dir, load_policies(), role="de")
    assert manifest is not None
    assert manifest.truncated is True
    assert len(manifest.files) == 1
    assert manifest.files[0].columns == ()
    assert manifest.files[0].untrusted_sample_values == ()


def test_pretty_printed_json_array_preserves_all_elements(tmp_path: Path) -> None:
    raw_dir = tmp_path / "lakehouse" / "raw"
    raw_dir.mkdir(parents=True)
    (raw_dir / "arr.json").write_text(
        '[\n  {"id": 1, "val": "first"},\n  {"id": 2, "val": "second"}\n]\n',
        encoding="utf-8",
    )

    manifest = build_raw_sample_manifest(raw_dir, load_policies(), role="de")
    assert manifest is not None
    profile = manifest.files[0]
    assert profile.line_count == 4
    assert profile.type_histogram["id"] == {"number": 2}
    vals = {row["val"] for row in profile.untrusted_sample_values}
    assert vals == {"first", "second"}


def test_long_incident_id_is_capped_without_oserror(tmp_path: Path) -> None:
    raw_dir = tmp_path / "lakehouse" / "raw"
    raw_dir.mkdir(parents=True)
    (raw_dir / "t.csv").write_text("id,val\n1,ok\n", encoding="utf-8")
    incidents_dir = tmp_path / "incidents"

    written = write_raw_sample_manifest(
        raw_dir, incidents_dir, "x" * 600, load_policies(), role="de"
    )
    assert written is not None
    assert written.is_file()
    assert len(written.parent.name) <= 120
    assert written.resolve().is_relative_to(incidents_dir.resolve())


def test_ablation_runner_hint_points_to_new_incident_when_older_manifest_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    from benchmarks.ablation_runner import ARM_CONFIGS, AblationBenchmarkRunner
    from src.adapters.model_adapter import (
        FakeReplayModelAdapter,
        ModelAdapter,
        TurnRequest,
        TurnResponse,
    )
    from src.core.rca import ShadowVerificationResult

    arm_ws = tmp_path / "arm_ws"
    raw_dir = arm_ws / "lakehouse" / "raw" / "orders"
    raw_dir.mkdir(parents=True)
    (raw_dir / "part-000.json").write_text('{"order_id": "O1", "amount": 10.0}\n', encoding="utf-8")
    old_manifest = arm_ws / "incidents" / "aaa_old" / "raw_sample_manifest.json"
    old_manifest.parent.mkdir(parents=True)
    old_manifest.write_text('{"visibility": "redacted_samples", "files": []}\n', encoding="utf-8")
    subprocess.run(["git", "init"], cwd=arm_ws, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=arm_ws, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=arm_ws, check=True)
    subprocess.run(["git", "add", "."], cwd=arm_ws, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=arm_ws, check=True, capture_output=True)

    base_outcome = InjectionOutcome(
        scenario_id="synthetic_hint_order",
        category="spark",
        workspace_dir=arm_ws,
        incident=IncidentInput(
            incident_id="zzz-new-inc",
            title="Orders drift",
            summary="Orders mismatch.",
        ),
        reproduction_summary="repro",
    )
    scenario = _SyntheticScenario("synthetic_hint_order", base_outcome)

    monkeypatch.setattr(
        "benchmarks.ablation_runner.ShadowOverlayVerifier.verify",
        lambda self, run_id, wt: ShadowVerificationResult(
            run_id=run_id,
            worktree_path=str(wt),
            passed=True,
            failure_reasons=[],
            oracle_verdict=OracleVerdict(passed=True, reasons=[]),
        ),
    )

    seen: list[str] = []

    def _model_factory(arm: ArmConfig, _outcome: InjectionOutcome) -> ModelAdapter:
        def _respond(request: TurnRequest) -> TurnResponse:
            seen.append(request.messages[0].content or "")
            return TurnResponse(
                content=json.dumps(
                    {
                        "incident_id": "zzz-new-inc",
                        "root_cause_summary": "done",
                        "suspected_assets": [],
                        "evidence": ["ok"],
                        "proposed_fix_summary": "ok",
                        "patched_files": [],
                        "engine": "spark",
                        "confidence": 0.9,
                    }
                )
            )

        return FakeReplayModelAdapter(_respond)

    runner = AblationBenchmarkRunner(provider="fake_replay", model_factory=_model_factory)
    arm_runs_dir = tmp_path / "runs"
    arm_runs_dir.mkdir(parents=True)
    runner._evaluate_fix_scenario(
        scenario,
        base_outcome,
        ARM_CONFIGS["group_c"],
        arm_ws,
        arm_runs_dir,
    )
    payload = json.loads(seen[0].split("\n", 1)[1])
    assert 'read_file(path="incidents/zzz-new-inc/raw_sample_manifest.json")' in payload["summary"]
    assert "aaa_old" not in payload["summary"]


def test_tool_registry_grep_skips_mixed_case_manifest_filename(tmp_path: Path) -> None:
    from src.tools.registry import ToolRegistry

    ws = tmp_path / "ws"
    manifest = ws / "incidents" / "inc1" / "RAW_SAMPLE_MANIFEST.JSON"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"secret": "MIXED_CASE_SECRET"}\n', encoding="utf-8")

    res = ToolRegistry(ws).execute(
        ToolCall(id="g-case", name="grep_search", arguments={"pattern": "MIXED_CASE_SECRET", "path": "."})
    )
    assert not res.is_error
    assert "MIXED_CASE_SECRET" not in res.output


def test_manifest_includes_workspace_access_note(tmp_path: Path) -> None:
    raw_dir = tmp_path / "lakehouse" / "raw"
    raw_dir.mkdir(parents=True)
    (raw_dir / "part_0.jsonl").write_text('{"id": 1, "amount": 10.0}\n', encoding="utf-8")
    policies = load_policies()
    for role in ("de", "sre"):
        manifest = build_raw_sample_manifest(raw_dir, policies, role=role)
        assert manifest is not None
        payload = json.loads(manifest.model_dump_json())
        assert "lakehouse/raw" in payload["workspace_access_note"]
        assert "workspace/" in payload["workspace_access_note"]
        assert manifest.workspace_access_note == (
            "lakehouse/raw/ is not mounted in workspace/; do not read_file it."
        )


def test_manifest_char_budget_enforced_on_utf8_bytes(tmp_path: Path) -> None:
    raw_dir = tmp_path / "lakehouse" / "raw"
    raw_dir.mkdir(parents=True)
    (raw_dir / "part_0.jsonl").write_text(
        "\n".join(json.dumps({"id": i, "note": "订" * 60 + str(i)}, ensure_ascii=False) for i in range(6))
        + "\n",
        encoding="utf-8",
    )
    budget = 650
    bounded = build_raw_sample_manifest(
        raw_dir,
        load_policies(),
        role="de",
        max_manifest_chars=budget,
    )
    assert bounded is not None
    raw_json = bounded.model_dump_json()
    assert len(raw_json.encode("utf-8")) <= budget


def test_targets_raw_lakehouse_path_normalizes_and_checks_exact_segments() -> None:
    from src.core.raw_manifest import targets_raw_lakehouse_path

    for positive in (
        "lakehouse/raw",
        "lakehouse/raw/",
        "lakehouse/raw/orders/dt=2026-11-07/orders.json",
        r"lakehouse\raw\exchange_rates\exchange_rates.csv",
        "./lakehouse/raw/orders",
        "../lakehouse/raw/orders",
        "../../workspace/lakehouse/raw/orders",
        "workspace/lakehouse/raw",
        "WORKSPACE/LAKEHOUSE/RAW/orders",
        "lakehouse/other/../raw/orders",
    ):
        assert targets_raw_lakehouse_path(positive), f"Expected match for {positive!r}"

    assert targets_raw_lakehouse_path("/tmp/ws/lakehouse/raw/orders", "lakehouse/raw/orders")

    for negative in (
        "",
        "lakehouse/raw_notes/a.txt",
        "lakehouse/raw/../silver/orders",
        "dbt_project/models/lakehouse/raw/foo.sql",
        "dbt_project/missing.sql",
    ):
        assert not targets_raw_lakehouse_path(negative), f"Unexpected match for {negative!r}"


def test_tool_registry_read_file_missing_raw_path_appends_manifest_hint(tmp_path: Path) -> None:
    from src.tools.registry import ToolRegistry

    ws = tmp_path / "ws"
    manifest = ws / "incidents" / "inc1" / "raw_sample_manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"visibility": "redacted_samples", "files": []}\n', encoding="utf-8")
    expected_hint = (
        "Hint: lakehouse/raw/ is not mounted in workspace/; "
        'inspect read-only raw schema/samples with '
        'read_file(path="incidents/inc1/raw_sample_manifest.json").'
    )

    registry = ToolRegistry(ws)
    for raw_target in (
        "lakehouse/raw/orders/dt=2026-11-07/orders.json",
        "lakehouse/raw/orders",
        r"lakehouse\raw\exchange_rates\exchange_rates.csv",
    ):
        res = registry.execute(ToolCall(id="rf-raw", name="read_file", arguments={"path": raw_target}))
        assert res.is_error is True
        assert res.output == f"File not found: {raw_target}\n{expected_hint}"

    for non_raw_target in ("dbt_project/missing.sql", "lakehouse/raw_notes/a.txt"):
        res = registry.execute(ToolCall(id="rf-other", name="read_file", arguments={"path": non_raw_target}))
        assert res.is_error is True
        assert res.output == f"File not found: {non_raw_target}"

    empty_ws = tmp_path / "empty_ws"
    empty_ws.mkdir()
    empty_registry = ToolRegistry(empty_ws)
    missing_raw = "lakehouse/raw/orders/dt=2026-11-07/orders.json"
    res_empty = empty_registry.execute(
        ToolCall(id="rf-empty", name="read_file", arguments={"path": missing_raw})
    )
    assert res_empty.is_error is True
    assert res_empty.output == f"File not found: {missing_raw}"


def test_policy_rbac_blocks_da_raw_lakehouse_paths_and_allows_de_sre_with_hint(
    tmp_path: Path,
) -> None:
    from src.hooks.policy_rbac import PolicyRbacHook
    from src.tools.registry import ToolRegistry

    ws = tmp_path / "ws"
    manifest = ws / "incidents" / "inc1" / "raw_sample_manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"visibility": "redacted_samples", "files": []}\n', encoding="utf-8")
    expected_hint = (
        "Hint: lakehouse/raw/ is not mounted in workspace/; "
        'inspect read-only raw schema/samples with '
        'read_file(path="incidents/inc1/raw_sample_manifest.json").'
    )

    hook = PolicyRbacHook(policies=load_policies(), workspace_dir=ws)
    da_state = _make_state(role="da")
    de_state = _make_state(role="de")
    sre_state = _make_state(role="sre")

    for target in (
        "lakehouse/raw/orders/dt=2026-11-07/orders.json",
        "lakehouse/raw/orders",
        "lakehouse/raw",
        r"lakehouse\raw\exchange_rates\exchange_rates.csv",
        str(ws / "lakehouse" / "raw" / "orders" / "dt=2026-11-07" / "orders.json"),
        "LAKEHOUSE/RAW/orders/part-000.json",
        "./lakehouse/raw/orders",
        "workspace/lakehouse/raw/orders",
    ):
        for tool in ("read_file", "grep_search"):
            args = {"path": target} if tool == "read_file" else {"pattern": "amount", "path": target}
            decision = hook.on_pre_tool_use(da_state, ToolCall(id="da-raw", name=tool, arguments=args))
            assert decision.action == "block", f"Expected da blocked for {tool}({target!r})"
            assert "raw lakehouse paths" in decision.reason
            assert "raw_sample_manifest.json" not in decision.reason

    assert (
        hook.on_pre_tool_use(
            da_state, ToolCall(id="da-notes", name="read_file", arguments={"path": "lakehouse/raw_notes/a.txt"})
        ).action
        == "allow"
    )

    registry = ToolRegistry(ws)
    raw_order = "lakehouse/raw/orders/dt=2026-11-07/orders.json"
    for allowed_state in (de_state, sre_state):
        decision = hook.on_pre_tool_use(
            allowed_state,
            ToolCall(id="ok-raw", name="read_file", arguments={"path": raw_order}),
        )
        assert decision.action == "allow"
        res = registry.execute(ToolCall(id="ok-raw", name="read_file", arguments={"path": raw_order}))
        assert res.is_error is True
        assert res.output == f"File not found: {raw_order}\n{expected_hint}"


def test_policy_rbac_blocks_da_skills_symlink_to_raw_lakehouse_path(tmp_path: Path) -> None:
    from src.hooks.policy_rbac import PolicyRbacHook

    ws = tmp_path / "ws"
    raw_file = ws / "lakehouse" / "raw" / "orders" / "orders.json"
    raw_file.parent.mkdir(parents=True)
    raw_file.write_text('{"order_id": "o1", "amount_local": "10.00"}\n', encoding="utf-8")

    skills_dir = ws / "skills"
    skills_dir.mkdir(parents=True)
    symlink_path = skills_dir / "orders_link.md"
    symlink_path.symlink_to(raw_file)

    hook = PolicyRbacHook(policies=load_policies(), workspace_dir=ws)
    call = ToolCall(id="skill-raw-link", name="read_file", arguments={"path": "skills/orders_link.md"})

    da_decision = hook.on_pre_tool_use(_make_state(role="da"), call)
    assert da_decision.action == "block"
    assert "raw lakehouse paths" in da_decision.reason
    assert "raw_sample_manifest.json" not in da_decision.reason

    for allowed_role in ("de", "sre"):
        allowed_decision = hook.on_pre_tool_use(_make_state(role=allowed_role), call)
        assert allowed_decision.action == "allow"


def test_default_manifest_budget_preserves_nine_file_sre_histograms(tmp_path: Path) -> None:
    raw_dir = tmp_path / "lakehouse" / "raw"
    fx_path = raw_dir / "exchange_rates" / "exchange_rates.csv"
    fx_path.parent.mkdir(parents=True)
    fx_path.write_text(
        "rate_date,currency,rate_to_usd\n"
        + "\n".join(f"2026-11-0{d},USD,1.0" for d in range(1, 8))
        + "\n",
        encoding="utf-8",
    )
    for d in range(1, 8):
        orders_path = raw_dir / "orders" / f"dt=2026-11-0{d}" / "orders.json"
        orders_path.parent.mkdir(parents=True)
        orders_path.write_text(
            "\n".join(
                json.dumps(
                    {
                        "order_id": f"ord-{d}-{i:03d}",
                        "user_id": f"usr-{i:03d}",
                        "order_date": f"2026-11-0{d}",
                        "currency": "USD",
                        "amount_local": "10.00",
                        "status": "completed",
                        "note": "standard",
                    }
                )
                for i in range(100)
            )
            + "\n",
            encoding="utf-8",
        )
    users_path = raw_dir / "users" / "users.csv"
    users_path.parent.mkdir(parents=True)
    users_path.write_text(
        "user_id,signup_date,country,email,phone,national_id\n"
        + "\n".join(
            f"usr-{i:03d},2026-10-01,US,user{i}@example.test,555-0100,ID-{i:03d}"
            for i in range(100)
        )
        + "\n",
        encoding="utf-8",
    )

    manifest = build_raw_sample_manifest(raw_dir, load_policies(), role="sre")
    assert manifest is not None
    raw_json = manifest.model_dump_json()
    assert len(raw_json.encode("utf-8")) <= 3650
    assert manifest.truncated is False
    assert len(manifest.files) == 9
    assert all(profile.type_histogram for profile in manifest.files)
    assert manifest.workspace_access_note == (
        "lakehouse/raw/ is not mounted in workspace/; do not read_file it."
    )


def test_policy_rbac_preserves_dot_prefixed_paths_and_blocks_hidden_symlinks(
    tmp_path: Path,
) -> None:
    from src.hooks.policy_rbac import PolicyRbacHook, _normalize_patch_entry

    ws = tmp_path / "ws"
    raw = ws / "lakehouse" / "raw" / "orders" / "orders.json"
    raw.parent.mkdir(parents=True)
    raw.write_text('{"order_id":"o1","phone":"555-0100"}\n', encoding="utf-8")
    manifest = ws / "incidents" / "INC-1" / "raw_sample_manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"visibility":"redacted_samples"}\n', encoding="utf-8")
    (ws / ".raw").symlink_to(raw)
    (ws / ".probe").symlink_to(ws / "lakehouse" / "raw" / "missing.json")
    (ws / ".man").symlink_to(manifest)

    hook = PolicyRbacHook(policies=load_policies(), workspace_dir=ws)
    assert hook._resolve_relative_path(".env") == ".env"
    assert hook._resolve_relative_path(".git/config") == ".git/config"
    assert hook._resolve_relative_path("./.raw") == ".raw"
    assert hook._resolve_relative_path("././.man") == ".man"
    assert _normalize_patch_entry("./.github/workflows/") == ".github/workflows/"

    for path in (".raw", "./.raw", ".probe", ".man", "./.man"):
        for tool in ("read_file", "grep_search"):
            args = {"path": path, "pattern": "o1"} if tool == "grep_search" else {"path": path}
            da_dec = hook.on_pre_tool_use(_make_state("da"), ToolCall(id="d1", name=tool, arguments=args))
            assert da_dec.action == "block", (tool, path, da_dec)
    assert hook.on_pre_tool_use(
        _make_state("de"), ToolCall(id="e1", name="read_file", arguments={"path": ".raw"})
    ).action == "allow"
    assert hook.on_pre_tool_use(
        _make_state("sre"), ToolCall(id="s1", name="read_file", arguments={"path": ".man"})
    ).action == "allow"


def test_policy_rbac_blocks_da_git_inspect_tracked_raw_lakehouse(tmp_path: Path) -> None:
    from src.hooks.policy_rbac import PolicyRbacHook

    ws = tmp_path / "ws"
    ws.mkdir()
    hook = PolicyRbacHook(policies=load_policies(), workspace_dir=ws)
    for sub, args in (
        ("show", ["HEAD:lakehouse/raw/orders/orders.json"]),
        ("show", ["lakehouse/raw/orders/orders.json"]),
        ("show", [":0:lakehouse/raw/orders/orders.json"]),
        ("blame", ["lakehouse/raw/orders/orders.json"]),
    ):
        call = ToolCall(id="g1", name="git_inspect", arguments={"subcommand": sub, "args": args})
        assert hook.on_pre_tool_use(_make_state("da"), call).action == "block", (sub, args)
        assert hook.on_pre_tool_use(_make_state("de"), call).action == "allow", (sub, args)
        assert hook.on_pre_tool_use(_make_state("sre"), call).action == "allow", (sub, args)
