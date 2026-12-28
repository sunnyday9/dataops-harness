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
