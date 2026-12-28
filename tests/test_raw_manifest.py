from __future__ import annotations

import json
from pathlib import Path

from src.core.context import IncidentInput, RunState, ToolCall, ToolResult, UserContext
from src.core.policy import load_policies
from src.core.raw_manifest import (
    RawSampleManifest,
    build_raw_sample_manifest,
    find_raw_manifest_hint,
    write_raw_sample_manifest,
)
from src.hooks.pii_redactor import PiiRedactorHook, redact_pii_text


def _make_state(role: str = "de", run_id: str = "run-raw-manifest") -> RunState:
    return RunState(
        run_id=run_id,
        incident=IncidentInput(
            incident_id="inc-raw-1",
            title="Raw drift",
            summary="Investigate schema drift.",
        ),
        user_context=UserContext(role=role),  # type: ignore[arg-type]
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
        == f'Hint: inspect read-only raw schema/samples with read_file(path="{rel}").'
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
        'Hint: inspect read-only raw schema/samples with '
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
        'Hint: inspect read-only raw schema/samples with '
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
    tmp_path: Path, monkeypatch: object
) -> None:
    import subprocess
    from types import SimpleNamespace

    from benchmarks.ablation_runner import ARM_CONFIGS, AblationBenchmarkRunner
    from src.adapters.model_adapter import (
        FakeReplayModelAdapter,
        ModelAdapter,
        TurnRequest,
        TurnResponse,
    )
    from src.core.rca import OracleVerdict, ShadowVerificationResult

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
    base_outcome = SimpleNamespace(
        workspace_dir=arm_ws,
        incident=base_incident,
        reproduction_summary="repro",
        expected_root_cause="drift",
        expected_layers=[],
        expected_assets=[],
    )
    scenario = SimpleNamespace(
        scenario_id="synthetic_raw_manifest_check",
        category="spark",
        default_role="de",
        reference_fix_patch=lambda _o: "",
        build_oracle=lambda _o: SimpleNamespace(
            verify=lambda **_kw: OracleVerdict(passed=True, reasons=[])
        ),
    )

    monkeypatch.setattr(  # type: ignore[attr-defined]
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

    def _model_factory(arm: object, _outcome: object) -> ModelAdapter:
        arm_id = arm.arm_id  # type: ignore[attr-defined]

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
            scenario,  # type: ignore[arg-type]
            base_outcome,  # type: ignore[arg-type]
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
        'Hint: inspect read-only raw schema/samples with '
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

    # (a) Written file matches compact budget (<= 3500 + trailing newline).
    assert len(written_text) <= 3501
    # (d) Over-budget multi-partition fixture sets truncated=True.
    assert loaded.truncated is True
    # (b) Anomalous partition keeps minority histogram and drifted samples.
    anom = next(f for f in loaded.files if f.rel_path == "orders/dt=2026-11-07/orders.json")
    assert anom.type_histogram["amount_local"] == {"numeric_str": 12, "str": 2}
    sample_amounts = [row["amount_local"] for row in anom.untrusted_sample_values]
    assert "$1,200.00" in sample_amounts
    assert "CORRUPT" in sample_amounts
    # (c) Zero PII from users.csv leaks into written manifest.
    for secret in (
        "alice.secret@example.com",
        "bob.private@example.com",
        "555-123-4567",
        "555-987-6543",
        "NID-123456-78",
        "NID-876543-21",
    ):
        assert secret not in written_text

    # (e) da cannot read or grep raw_sample_manifest.json directly or via incidents/ or '.'.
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

    # de/sre can still grep explicit manifest file and legitimate workspace notes.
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
