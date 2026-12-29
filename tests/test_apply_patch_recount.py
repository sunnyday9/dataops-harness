from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path
from typing import Any

import pytest

from src.core.context import IncidentInput, RunState, ToolCall, UserContext
from src.core.worktree import extract_raw_patch_paths
from src.hooks.policy_rbac import PolicyRbacHook
from src.tools.registry import ToolRegistry


def _make_state(role: str = "de") -> RunState:
    return RunState(
        run_id="patch-test",
        incident=IncidentInput(incident_id="INC-1", title="Test", summary="Patch test"),
        user_context=UserContext(role=role, resolution_mode="fix"),
    )


def test_apply_patch_schema_and_error_hints_guide_unified_diff(tmp_path: Path) -> None:
    registry = ToolRegistry(workspace_dir=tmp_path)
    schema = next(d for d in registry.definitions() if d.name == "apply_patch")
    assert "--- a/" in schema.description
    assert "@@ -" in schema.description
    assert "*** Begin Patch" in schema.description

    codex_patch = "*** Begin Patch\n*** Update File: spark_jobs/a.py\n@@\n-old\n+new\n"
    res = registry.execute(ToolCall(id="c1", name="apply_patch", arguments={"patch": codex_patch}))
    assert res.is_error and not res.blocked
    assert "Use standard unified diff format" in res.output

    rbac = PolicyRbacHook(workspace_dir=tmp_path)
    dec = rbac.on_pre_tool_use(
        _make_state(), ToolCall(id="c2", name="apply_patch", arguments={"patch": codex_patch})
    )
    assert dec.action == "block"
    assert "Use standard unified diff format" in dec.reason

    bare = "--- a/spark_jobs/a.py\n+++ b/spark_jobs/a.py\n@@\n-old\n+new\n"
    (tmp_path / "spark_jobs").mkdir()
    (tmp_path / "spark_jobs/a.py").write_text("old\n", encoding="utf-8")
    rbac_bare = rbac.on_pre_tool_use(
        _make_state(), ToolCall(id="c3", name="apply_patch", arguments={"patch": bare})
    )
    assert rbac_bare.action == "allow"
    res_bare = registry.execute(ToolCall(id="c4", name="apply_patch", arguments={"patch": bare}))
    assert res_bare.is_error and not res_bare.blocked
    assert "must include line numbers" in res_bare.output


def test_apply_patch_recounts_wrong_hunk_lengths_and_missing_trailing_newline(
    tmp_path: Path,
) -> None:
    (tmp_path / "dbt_project").mkdir()
    target = tmp_path / "dbt_project/model.sql"
    target.write_text("-- old comment\nSELECT 1 AS a\nFROM t\n", encoding="utf-8")
    patch = (
        "--- a/dbt_project/model.sql\n"
        "+++ b/dbt_project/model.sql\n"
        "@@ -1,9 +1,9 @@\n"
        "--- old comment\n"
        "+-- new comment\n"
        " SELECT 1 AS a\n"
        " FROM t"
    )
    res = ToolRegistry(workspace_dir=tmp_path).execute(
        ToolCall(id="r1", name="apply_patch", arguments={"patch": patch})
    )
    assert not res.is_error, res.output
    assert target.read_text(encoding="utf-8") == "-- new comment\nSELECT 1 AS a\nFROM t\n"


def test_apply_patch_recounts_multi_hunk_diff(tmp_path: Path) -> None:
    (tmp_path / "spark_jobs").mkdir()
    target = tmp_path / "spark_jobs/job.py"
    lines = [f"line_{i} = {i}" for i in range(1, 21)]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    patch = (
        "--- a/spark_jobs/job.py\n"
        "+++ b/spark_jobs/job.py\n"
        "@@ -1,2 +1,2 @@\n"
        "-line_1 = 1\n"
        "+line_1 = 10\n"
        "+extra = 0\n"
        " line_2 = 2\n"
        "@@ -18,4 +19,2 @@\n"
        " line_18 = 18\n"
        "-line_19 = 19\n"
        "+line_19 = 190\n"
        " line_20 = 20\n"
    )
    res = ToolRegistry(workspace_dir=tmp_path).execute(
        ToolCall(id="r2", name="apply_patch", arguments={"patch": patch})
    )
    assert not res.is_error, res.output
    updated = target.read_text(encoding="utf-8")
    assert "line_1 = 10\nextra = 0\n" in updated
    assert "line_19 = 190\n" in updated


def test_apply_patch_recount_preserves_crlf_and_no_newline_marker(tmp_path: Path) -> None:
    (tmp_path / "dbt_project").mkdir()
    target = tmp_path / "dbt_project/win.sql"
    target.write_bytes(b"SELECT 1\r\nFROM t")
    patch = (
        "--- a/dbt_project/win.sql\n"
        "+++ b/dbt_project/win.sql\n"
        "@@ -1,5 +1,5 @@\n"
        "-SELECT 1\r\n"
        "+SELECT 2\r\n"
        " FROM t\n"
        "\\ No newline at end of file"
    )
    res = ToolRegistry(workspace_dir=tmp_path).execute(
        ToolCall(id="r3", name="apply_patch", arguments={"patch": patch})
    )
    assert not res.is_error, res.output
    assert target.read_bytes() == b"SELECT 2\r\nFROM t"


def test_apply_patch_recount_allows_formfeed_and_u2028_inside_body(tmp_path: Path) -> None:
    (tmp_path / "dbt_project").mkdir()
    target = tmp_path / "dbt_project/special.sql"
    target.write_text("SELECT 'a\x0cb\u2028c'\n", encoding="utf-8")
    patch = (
        "--- a/dbt_project/special.sql\n"
        "+++ b/dbt_project/special.sql\n"
        "@@ -1,4 +1,4 @@\n"
        "-SELECT 'a\x0cb\u2028c'\n"
        "+SELECT 'done'\n"
    )
    res = ToolRegistry(workspace_dir=tmp_path).execute(
        ToolCall(id="r4", name="apply_patch", arguments={"patch": patch})
    )
    assert not res.is_error, res.output
    assert target.read_text(encoding="utf-8") == "SELECT 'done'\n"


def test_apply_patch_recount_blocks_inflated_hunk_smuggling(tmp_path: Path) -> None:
    (tmp_path / "dbt_project").mkdir()
    (tmp_path / "dbt_project/ok.sql").write_text("SELECT 1\n", encoding="utf-8")
    (tmp_path / "configs").mkdir()
    policies = tmp_path / "configs/policies.yaml"
    policies.write_text("allow: true\n", encoding="utf-8")
    smuggled_cases = [
        (
            "--- a/dbt_project/ok.sql\n"
            "+++ b/dbt_project/ok.sql\n"
            "@@ -1,5 +1,5 @@\n"
            "-SELECT 1\n"
            "+SELECT 2\n"
            "--- a/configs/policies.yaml\n"
            "+++ b/configs/policies.yaml\n"
            "@@ -1,1 +1,1 @@\n"
            "-allow: true\n"
            "+allow: false\n"
        ),
        (
            "--- a/dbt_project/ok.sql\n"
            "+++ b/dbt_project/ok.sql\n"
            "@@ -1,4 +1,4 @@\n"
            "-SELECT 1\n"
            "+SELECT 2\n"
            "new file mode 120000\n"
            "--- /dev/null\n"
            "+++ b/dbt_project/link\n"
        ),
        (
            "--- a/dbt_project/ok.sql\n"
            "+++ b/dbt_project/ok.sql\n"
            "@@ -1,5 +1,5 @@\n"
            "-SELECT 1\n"
            "+SELECT 2\n"
            "--- a/../outside.txt\n"
            "+++ b/../outside.txt\n"
        ),
    ]
    registry = ToolRegistry(workspace_dir=tmp_path)
    rbac = PolicyRbacHook(workspace_dir=tmp_path)
    for idx, patch in enumerate(smuggled_cases):
        call = ToolCall(id=f"s{idx}", name="apply_patch", arguments={"patch": patch})
        if rbac.on_pre_tool_use(_make_state("de"), call).action == "allow":
            res = registry.execute(call)
            assert res.is_error and res.blocked, (idx, res.output)
    assert policies.read_text(encoding="utf-8") == "allow: true\n"
    assert (tmp_path / "dbt_project/ok.sql").read_text(encoding="utf-8") == "SELECT 1\n"


def test_apply_patch_recount_blocks_under_declared_header_smuggling(tmp_path: Path) -> None:
    (tmp_path / "dbt_project").mkdir()
    (tmp_path / "dbt_project/ok.sql").write_text("SELECT 1\n", encoding="utf-8")
    (tmp_path / "configs").mkdir()
    policies = tmp_path / "configs/policies.yaml"
    policies.write_text("allow: true\n", encoding="utf-8")
    patch = (
        "--- a/dbt_project/ok.sql\n"
        "+++ b/dbt_project/ok.sql\n"
        "@@ -1,1 +1,1 @@\n"
        "-SELECT 1\n"
        "+++ b/configs/policies.yaml\n"
        "+allow: false\n"
    )
    rbac = PolicyRbacHook(workspace_dir=tmp_path)
    registry = ToolRegistry(workspace_dir=tmp_path)
    call = ToolCall(id="u1", name="apply_patch", arguments={"patch": patch})
    if rbac.on_pre_tool_use(_make_state("de"), call).action == "allow":
        res = registry.execute(call)
        assert res.is_error, res.output
    assert policies.read_text(encoding="utf-8") == "allow: true\n"
    assert (tmp_path / "dbt_project/ok.sql").read_text(encoding="utf-8") == "SELECT 1\n"


def test_apply_patch_strictly_rejects_codex_trailer_and_bad_body_prefix(tmp_path: Path) -> None:
    (tmp_path / "dbt_project").mkdir()
    target = tmp_path / "dbt_project/ok.sql"
    target.write_text("SELECT 1\n", encoding="utf-8")
    registry = ToolRegistry(workspace_dir=tmp_path)

    with_trailer = (
        "--- a/dbt_project/ok.sql\n"
        "+++ b/dbt_project/ok.sql\n"
        "@@ -1,1 +1,1 @@\n"
        "-SELECT 1\n"
        "+SELECT 2\n"
        "*** End Patch\n"
    )
    res_t = registry.execute(ToolCall(id="t1", name="apply_patch", arguments={"patch": with_trailer}))
    assert not res_t.is_error, res_t.output
    assert res_t.output.splitlines()[0] == "Applied patch to: dbt_project/ok.sql"
    assert "Note: stripped standalone trailing '*** End Patch' line" in res_t.output
    assert target.read_text(encoding="utf-8") == "SELECT 2\n"
    target.write_text("SELECT 1\n", encoding="utf-8")

    bad_prefix = (
        "--- a/dbt_project/ok.sql\n"
        "+++ b/dbt_project/ok.sql\n"
        "@@ -1,2 +1,2 @@\n"
        "-SELECT 1\n"
        "SELECT 2\n"
    )
    res_p = registry.execute(ToolCall(id="t2", name="apply_patch", arguments={"patch": bad_prefix}))
    assert res_p.is_error and not res_p.blocked
    assert "Unexpected line inside unified diff hunk" in res_p.output
    assert target.read_text(encoding="utf-8") == "SELECT 1\n"


def test_apply_patch_preserves_exact_hunks_with_plus_plus_dev_null_or_b_path(
    tmp_path: Path,
) -> None:
    (tmp_path / "dbt_project").mkdir()
    doc = tmp_path / "dbt_project/doc.md"
    registry = ToolRegistry(workspace_dir=tmp_path)

    for added in ("++ /dev/null", "++ b/dbt_project/doc.md", "++ b/example.py"):
        doc.write_text("header\nold\n", encoding="utf-8")
        patch = (
            "--- a/dbt_project/doc.md\n"
            "+++ b/dbt_project/doc.md\n"
            "@@ -1,2 +1,2 @@\n"
            " header\n"
            "-old\n"
            f"+{added}\n"
        )
        res = registry.execute(ToolCall(id="ep", name="apply_patch", arguments={"patch": patch}))
        assert not res.is_error, (added, res.output)
        assert doc.read_text(encoding="utf-8") == f"header\n{added}\n"

    doc.write_text("-- a/old.py\nSELECT 1\n", encoding="utf-8")
    replace_pair = (
        "--- a/dbt_project/doc.md\n"
        "+++ b/dbt_project/doc.md\n"
        "@@ -1,2 +1,2 @@\n"
        "--- a/old.py\n"
        "+++ b/new.py\n"
        " SELECT 1\n"
    )
    res2 = registry.execute(
        ToolCall(id="ep2", name="apply_patch", arguments={"patch": replace_pair})
    )
    assert not res2.is_error, res2.output
    assert doc.read_text(encoding="utf-8") == "++ b/new.py\nSELECT 1\n"


def test_apply_patch_accepts_empty_context_line_inside_hunk(tmp_path: Path) -> None:
    (tmp_path / "spark_jobs").mkdir()
    target = tmp_path / "spark_jobs/job.py"
    target.write_text("a = 1\n\nb = 2\n", encoding="utf-8")
    patch = (
        "--- a/spark_jobs/job.py\n"
        "+++ b/spark_jobs/job.py\n"
        "@@ -1,3 +1,3 @@\n"
        "-a = 1\n"
        "+a = 10\n"
        "\n"
        " b = 2\n"
    )
    res = ToolRegistry(workspace_dir=tmp_path).execute(
        ToolCall(id="blk", name="apply_patch", arguments={"patch": patch})
    )
    assert not res.is_error, res.output
    assert target.read_text(encoding="utf-8") == "a = 10\n\nb = 2\n"


def test_apply_patch_hints_avoid_body_false_positive_and_catch_bare_variants(
    tmp_path: Path,
) -> None:
    (tmp_path / "dbt_project").mkdir()
    (tmp_path / "dbt_project/doc.md").write_text("note: *** Begin Patch\n", encoding="utf-8")
    registry = ToolRegistry(workspace_dir=tmp_path)

    wrong_ctx = (
        "--- a/dbt_project/doc.md\n"
        "+++ b/dbt_project/doc.md\n"
        "@@ -1,1 +1,1 @@\n"
        "-WRONG\n"
        "+note: *** Begin Patch\n"
    )
    res1 = registry.execute(ToolCall(id="fp1", name="apply_patch", arguments={"patch": wrong_ctx}))
    assert res1.is_error and "Use standard unified diff format" not in res1.output

    for hdr in ("@@   @@", "@@ foo @@"):
        bare = f"--- a/dbt_project/doc.md\n+++ b/dbt_project/doc.md\n{hdr}\n-a\n+b\n"
        res = registry.execute(ToolCall(id="bh", name="apply_patch", arguments={"patch": bare}))
        assert res.is_error and "must include line numbers" in res.output, (hdr, res.output)


def test_apply_patch_blocks_case_variant_symlink_mode_in_inflated_hunk(tmp_path: Path) -> None:
    (tmp_path / "dbt_project").mkdir()
    (tmp_path / "dbt_project/doc.md").write_text("header\nold\n", encoding="utf-8")
    patch = (
        "--- a/dbt_project/doc.md\n"
        "+++ b/dbt_project/doc.md\n"
        "@@ -1,5 +1,5 @@\n"
        " header\n"
        "-old\n"
        "+new\n"
        "New File Mode 120000\n"
    )
    res = ToolRegistry(workspace_dir=tmp_path).execute(
        ToolCall(id="cm", name="apply_patch", arguments={"patch": patch})
    )
    assert res.is_error and res.blocked, res.output
    assert (tmp_path / "dbt_project/doc.md").read_text(encoding="utf-8") == "header\nold\n"


def test_apply_patch_rejects_trailing_header_pair_without_hunk(tmp_path: Path) -> None:
    (tmp_path / "dbt_project").mkdir()
    doc = tmp_path / "dbt_project/doc.md"
    doc.write_text("header\nold\n", encoding="utf-8")
    registry = ToolRegistry(workspace_dir=tmp_path)

    for plus_line in ("+++ b/dbt_project/doc.md", "+++ /dev/null"):
        patch = (
            "--- a/dbt_project/doc.md\n"
            "+++ b/dbt_project/doc.md\n"
            "@@ -1,5 +1,5 @@\n"
            " header\n"
            "-old\n"
            "+new\n"
            "--- a/dbt_project/doc.md\n"
            f"{plus_line}\n"
        )
        res = registry.execute(ToolCall(id="tp", name="apply_patch", arguments={"patch": patch}))
        assert res.is_error, (plus_line, res.output)
        assert doc.read_text(encoding="utf-8") == "header\nold\n"


def test_apply_patch_keeps_space_prefixed_context_lines_without_false_hints(
    tmp_path: Path,
) -> None:
    (tmp_path / "dbt_project").mkdir()
    doc = tmp_path / "dbt_project/doc.md"
    registry = ToolRegistry(workspace_dir=tmp_path)

    doc.write_text("*** Begin Patch\nold\n", encoding="utf-8")
    wrong_ctx = (
        "--- a/dbt_project/doc.md\n"
        "+++ b/dbt_project/doc.md\n"
        "@@ -1,2 +1,2 @@\n"
        " *** Begin Patch\n"
        "-WRONG\n"
        "+new\n"
    )
    res1 = registry.execute(ToolCall(id="sc1", name="apply_patch", arguments={"patch": wrong_ctx}))
    assert res1.is_error and "Use standard unified diff format" not in res1.output

    doc.write_text("@@ foo @@\nold\n", encoding="utf-8")
    recount_ctx = (
        "--- a/dbt_project/doc.md\n"
        "+++ b/dbt_project/doc.md\n"
        "@@ -1,5 +1,5 @@\n"
        " @@ foo @@\n"
        "-old\n"
        "+new\n"
    )
    res2 = registry.execute(ToolCall(id="sc2", name="apply_patch", arguments={"patch": recount_ctx}))
    assert not res2.is_error, res2.output
    assert doc.read_text(encoding="utf-8") == "@@ foo @@\nnew\n"


def test_apply_patch_blocks_case_variant_index_symlink_mode_in_inflated_hunk(
    tmp_path: Path,
) -> None:
    (tmp_path / "dbt_project").mkdir()
    doc = tmp_path / "dbt_project/doc.md"
    doc.write_text("header\nold\n", encoding="utf-8")
    registry = ToolRegistry(workspace_dir=tmp_path)

    for kw in ("Index", "INDEX"):
        patch = (
            "--- a/dbt_project/doc.md\n"
            "+++ b/dbt_project/doc.md\n"
            "@@ -1,5 +1,5 @@\n"
            " header\n"
            "-old\n"
            "+new\n"
            f"{kw} 1111111..2222222 120000\n"
        )
        res = registry.execute(ToolCall(id="ci", name="apply_patch", arguments={"patch": patch}))
        assert res.is_error and res.blocked, (kw, res.output)
        assert doc.read_text(encoding="utf-8") == "header\nold\n"


def test_apply_patch_off_by_one_leading_file_header_gives_accurate_error(tmp_path: Path) -> None:
    (tmp_path / "dbt_project").mkdir()
    doc = tmp_path / "dbt_project/doc.md"
    doc.write_text("-- a/old.py\nSELECT 1\n", encoding="utf-8")
    patch = (
        "--- a/dbt_project/doc.md\n"
        "+++ b/dbt_project/doc.md\n"
        "@@ -1,3 +1,2 @@\n"
        "--- a/old.py\n"
        "+++ b/new.py\n"
        " SELECT 1\n"
    )
    res = ToolRegistry(workspace_dir=tmp_path).execute(
        ToolCall(id="ob1", name="apply_patch", arguments={"patch": patch})
    )
    assert res.is_error and "no body lines before the next file header" in res.output
    assert doc.read_text(encoding="utf-8") == "-- a/old.py\nSELECT 1\n"


def test_apply_patch_allows_hunkless_git_file_ops_with_headers(tmp_path: Path) -> None:
    (tmp_path / "dbt_project").mkdir()
    registry = ToolRegistry(workspace_dir=tmp_path)
    empty_create = (
        "diff --git a/dbt_project/empty.md b/dbt_project/empty.md\n"
        "new file mode 100644\n"
        "index 0000000..e69de29\n"
        "--- /dev/null\n"
        "+++ b/dbt_project/empty.md\n"
    )
    res = registry.execute(ToolCall(id="ec", name="apply_patch", arguments={"patch": empty_create}))
    assert not res.is_error, res.output
    assert (tmp_path / "dbt_project/empty.md").read_text(encoding="utf-8") == ""


def test_apply_patch_blocks_sole_non_regular_mode_line_in_inflated_hunk(tmp_path: Path) -> None:
    (tmp_path / "dbt_project").mkdir()
    (tmp_path / "dbt_project/doc.md").write_text("header\n", encoding="utf-8")
    registry = ToolRegistry(workspace_dir=tmp_path)
    for line in ("INDEX 1111111..2222222 120000", "new file mode 120000"):
        patch = (
            "--- a/dbt_project/doc.md\n"
            "+++ b/dbt_project/doc.md\n"
            "@@ -1,4 +1,4 @@\n"
            f"{line}\n"
        )
        res = registry.execute(ToolCall(id="sm", name="apply_patch", arguments={"patch": patch}))
        assert res.is_error and res.blocked, (line, res.output)


def test_apply_patch_allows_zero_context_replacement_and_multi_file_new_file(
    tmp_path: Path,
) -> None:
    (tmp_path / "dbt_project/models").mkdir(parents=True)
    (tmp_path / "dbt_project/tests").mkdir(parents=True)
    model = tmp_path / "dbt_project/models/stg_rates.sql"
    model.write_text("line1\nline2\nline3\nSELECT 1 AS a\nline5\n", encoding="utf-8")
    registry = ToolRegistry(workspace_dir=tmp_path)

    single = (
        "--- a/dbt_project/models/stg_rates.sql\n"
        "+++ b/dbt_project/models/stg_rates.sql\n"
        "@@ -4,1 +4,1 @@\n"
        "-SELECT 1 AS a\n"
        "+SELECT 2 AS a\n"
    )
    res_single = registry.execute(ToolCall(id="zc1", name="apply_patch", arguments={"patch": single}))
    assert not res_single.is_error, res_single.output
    assert model.read_text(encoding="utf-8") == "line1\nline2\nline3\nSELECT 2 AS a\nline5\n"

    multi = (
        "--- a/dbt_project/models/stg_rates.sql\n"
        "+++ b/dbt_project/models/stg_rates.sql\n"
        "@@ -4,1 +4,1 @@\n"
        "-SELECT 2 AS a\n"
        "+SELECT 3 AS a\n"
        "--- /dev/null\n"
        "+++ b/dbt_project/tests/assert_rates.sql\n"
        "@@ -0,0 +1,1 @@\n"
        "+SELECT 1 WHERE 1 = 0\n"
    )
    res_multi = registry.execute(ToolCall(id="zc2", name="apply_patch", arguments={"patch": multi}))
    assert not res_multi.is_error, res_multi.output
    assert model.read_text(encoding="utf-8") == "line1\nline2\nline3\nSELECT 3 AS a\nline5\n"
    assert (tmp_path / "dbt_project/tests/assert_rates.sql").read_text(encoding="utf-8") == (
        "SELECT 1 WHERE 1 = 0\n"
    )


def test_apply_patch_rejects_pure_plus_zero_context_insertion_with_hint(
    tmp_path: Path,
) -> None:
    (tmp_path / "spark_jobs").mkdir()
    target = tmp_path / "spark_jobs/job.py"
    original = "".join(f"line_{i} = {i}\n" for i in range(1, 9))
    target.write_text(original, encoding="utf-8")
    registry = ToolRegistry(workspace_dir=tmp_path)

    cases = [
        (
            "--- a/spark_jobs/job.py\n"
            "+++ b/spark_jobs/job.py\n"
            "@@ -1,0 +1,1 @@\n"
            "+inserted = True\n"
        ),
        (
            "--- a/spark_jobs/job.py\n"
            "+++ b/spark_jobs/job.py\n"
            "@@ -3,2 +3,3 @@\n"
            " line_3 = 3\n"
            " line_4 = 4\n"
            "+inserted = True\n"
        ),
        (
            "--- a/spark_jobs/job.py\n"
            "+++ b/spark_jobs/job.py\n"
            "@@ -2,1 +2,1 @@\n"
            "-line_2 = 2\n"
            "+line_2 = 20\n"
            "@@ -5,2 +5,3 @@\n"
            " line_5 = 5\n"
            " line_6 = 6\n"
            "+inserted = True\n"
        ),
    ]
    for idx, patch in enumerate(cases):
        res = registry.execute(ToolCall(id=f"pp{idx}", name="apply_patch", arguments={"patch": patch}))
        assert res.is_error, (idx, res.output)
        assert (
            "Include at least 1 unchanged context line before and after changes in each hunk."
            in res.output
        ), (idx, res.output)
        assert target.read_text(encoding="utf-8") == original


def test_apply_patch_rejects_mismatched_zero_context_replacement_with_hint(
    tmp_path: Path,
) -> None:
    (tmp_path / "spark_jobs").mkdir()
    target = tmp_path / "spark_jobs/job.py"
    original = "".join(f"line_{i} = {i}\n" for i in range(1, 9))
    target.write_text(original, encoding="utf-8")
    patch = (
        "--- a/spark_jobs/job.py\n"
        "+++ b/spark_jobs/job.py\n"
        "@@ -4,1 +4,1 @@\n"
        "-line_4 = WRONG\n"
        "+line_4 = 40\n"
    )
    res = ToolRegistry(workspace_dir=tmp_path).execute(
        ToolCall(id="zm1", name="apply_patch", arguments={"patch": patch})
    )
    assert res.is_error, res.output
    assert (
        "Include at least 1 unchanged context line before and after changes in each hunk."
        in res.output
    )
    assert target.read_text(encoding="utf-8") == original


def test_apply_patch_allows_missing_trailing_context_mid_file_like_mi58(
    tmp_path: Path,
) -> None:
    (tmp_path / "spark_jobs").mkdir()
    target = tmp_path / "spark_jobs/build_silver.py"
    target.write_text(
        "def run_job():\n"
        "    a = 1\n"
        "    b = 2\n"
        "    c = 3\n"
        "    d = 4\n"
        "    e = 5\n"
        "    f = 6\n"
        "    g = 7\n"
        "    h = 8\n"
        "    i = 9\n"
        "    j = 10\n"
        "    try:\n"
        "        write_data(a)\n"
        "    finally:\n"
        "        stop()\n",
        encoding="utf-8",
    )
    patch = (
        "--- a/spark_jobs/build_silver.py\n"
        "+++ b/spark_jobs/build_silver.py\n"
        "@@ -1,4 +1,5 @@\n"
        " def run_job():\n"
        "     a = 1\n"
        "+    helper = 0\n"
        "     b = 2\n"
        "     c = 3\n"
        "@@ -5,3 +6,3 @@\n"
        "     e = 5\n"
        "-    f = 6\n"
        "+    f = 60\n"
        "     g = 7\n"
        "@@ -11,3 +12,4 @@\n"
        "     j = 10\n"
        "     try:\n"
        "-        write_data(a)\n"
        "+        write_data(helper)\n"
        "+        audit()\n"
    )
    res = ToolRegistry(workspace_dir=tmp_path).execute(
        ToolCall(id="m58", name="apply_patch", arguments={"patch": patch})
    )
    assert not res.is_error, res.output
    updated = target.read_text(encoding="utf-8")
    assert "    helper = 0\n" in updated
    assert "    f = 60\n" in updated
    assert "        write_data(helper)\n        audit()\n    finally:\n        stop()\n" in updated


def test_apply_patch_new_file_exists_omits_zero_context_hint(tmp_path: Path) -> None:
    (tmp_path / "dbt_project/tests").mkdir(parents=True)
    existing = tmp_path / "dbt_project/tests/already.sql"
    existing.write_text("SELECT 1\n", encoding="utf-8")
    patch = (
        "--- /dev/null\n"
        "+++ b/dbt_project/tests/already.sql\n"
        "@@ -0,0 +1,1 @@\n"
        "+SELECT 2\n"
    )
    res = ToolRegistry(workspace_dir=tmp_path).execute(
        ToolCall(id="nf1", name="apply_patch", arguments={"patch": patch})
    )
    assert res.is_error, res.output
    assert "unchanged context line" not in res.output
    assert existing.read_text(encoding="utf-8") == "SELECT 1\n"


def test_apply_patch_lone_trailing_end_patch_gives_targeted_hint(tmp_path: Path) -> None:
    (tmp_path / "dbt_project").mkdir()
    target = tmp_path / "dbt_project/ok.sql"
    other = tmp_path / "dbt_project/other.sql"
    registry = ToolRegistry(workspace_dir=tmp_path)

    for suffix in ("*** End Patch\n", "*** End Patch\n\n"):
        target.write_text("SELECT 1\n", encoding="utf-8")
        patch = (
            "--- a/dbt_project/ok.sql\n"
            "+++ b/dbt_project/ok.sql\n"
            "@@ -1,1 +1,1 @@\n"
            "-SELECT 1\n"
            "+SELECT 2\n"
            f"{suffix}"
        )
        res = registry.execute(ToolCall(id="ep1", name="apply_patch", arguments={"patch": patch}))
        assert not res.is_error, res.output
        assert res.output.splitlines()[0] == "Applied patch to: dbt_project/ok.sql"
        assert "Note: stripped standalone trailing '*** End Patch' line" in res.output
        assert target.read_text(encoding="utf-8") == "SELECT 2\n"

    target.write_bytes(b"SELECT 1\r\n")
    crlf_patch = (
        "--- a/dbt_project/ok.sql\r\n"
        "+++ b/dbt_project/ok.sql\r\n"
        "@@ -1,1 +1,1 @@\r\n"
        "-SELECT 1\r\n"
        "+SELECT 2\r\n"
        "*** End Patch\r\n"
    )
    res_crlf = registry.execute(
        ToolCall(id="ep_crlf", name="apply_patch", arguments={"patch": crlf_patch})
    )
    assert not res_crlf.is_error, res_crlf.output
    assert res_crlf.output.splitlines()[0] == "Applied patch to: dbt_project/ok.sql"
    assert "Note: stripped standalone trailing '*** End Patch' line" in res_crlf.output
    assert target.read_bytes() == b"SELECT 2\r\n"

    target.write_text("SELECT 1\n", encoding="utf-8")
    other.write_text("SELECT 10\n", encoding="utf-8")
    multi_patch = (
        "--- a/dbt_project/ok.sql\n"
        "+++ b/dbt_project/ok.sql\n"
        "@@ -1,1 +1,1 @@\n"
        "-SELECT 1\n"
        "+SELECT 2\n"
        "--- a/dbt_project/other.sql\n"
        "+++ b/dbt_project/other.sql\n"
        "@@ -1,1 +1,1 @@\n"
        "-SELECT 10\n"
        "+SELECT 20\n"
        "*** End Patch\n"
    )
    res_multi = registry.execute(
        ToolCall(id="ep_multi", name="apply_patch", arguments={"patch": multi_patch})
    )
    assert not res_multi.is_error, res_multi.output
    assert (
        res_multi.output.splitlines()[0]
        == "Applied patch to: dbt_project/ok.sql, dbt_project/other.sql"
    )
    assert "Note: stripped standalone trailing '*** End Patch' line" in res_multi.output
    assert target.read_text(encoding="utf-8") == "SELECT 2\n"
    assert other.read_text(encoding="utf-8") == "SELECT 20\n"

    target.write_text("SELECT 1\n", encoding="utf-8")
    rejected_non_blocked = [
        (
            "--- a/dbt_project/ok.sql\n"
            "+++ b/dbt_project/ok.sql\n"
            "@@ -1,1 +1,1 @@\n"
            "-SELECT 1\n"
            "+SELECT 2\n"
            "*** End Patch\n"
            "+extra\n"
        ),
        (
            "--- a/dbt_project/ok.sql\n"
            "+++ b/dbt_project/ok.sql\n"
            "@@ -1,1 +1,1 @@\n"
            "-SELECT 1\n"
            "+SELECT 2\n"
            "*** End Patch\n"
            "*** End Patch\n"
        ),
        (
            "*** Begin Patch\n"
            "--- a/dbt_project/ok.sql\n"
            "+++ b/dbt_project/ok.sql\n"
            "@@ -1,1 +1,1 @@\n"
            "-SELECT 1\n"
            "+SELECT 2\n"
            "*** End Patch\n"
        ),
        (
            "*** Update File: dbt_project/ok.sql\n"
            "--- a/dbt_project/ok.sql\n"
            "+++ b/dbt_project/ok.sql\n"
            "@@ -1,1 +1,1 @@\n"
            "-SELECT 1\n"
            "+SELECT 2\n"
            "*** End Patch\n"
        ),
        (
            "*** Add File: dbt_project/new.sql\n"
            "+SELECT 1\n"
            "*** End Patch\n"
        ),
        (
            "*** Delete File: dbt_project/ok.sql\n"
            "*** End Patch\n"
        ),
        (
            "--- a/dbt_project/ok.sql\n"
            "+++ b/dbt_project/ok.sql\n"
            "@@ -1,0 +1,0 @@\n"
            "*** End Patch\n"
        ),
        (
            "--- a/dbt_project/ok.sql\n"
            "+++ b/dbt_project/ok.sql\n"
            "*** End Patch\n"
        ),
    ]
    for idx, bad_patch in enumerate(rejected_non_blocked):
        res_bad = registry.execute(
            ToolCall(id=f"ep_bad_{idx}", name="apply_patch", arguments={"patch": bad_patch})
        )
        assert res_bad.is_error and not res_bad.blocked, (idx, res_bad.output)
        assert "Remove only the trailing '*** End Patch' line" not in res_bad.output, (
            idx,
            res_bad.output,
        )
        assert "Use standard unified diff format" in res_bad.output, (idx, res_bad.output)
        assert target.read_text(encoding="utf-8") == "SELECT 1\n"

    outside_patch = (
        "--- a/../outside.sql\n"
        "+++ b/../outside.sql\n"
        "@@ -1,1 +1,1 @@\n"
        "-SELECT 1\n"
        "+SELECT 2\n"
        "*** End Patch\n"
    )
    res_escape = registry.execute(
        ToolCall(id="ep_esc", name="apply_patch", arguments={"patch": outside_patch})
    )
    assert res_escape.is_error and res_escape.blocked, res_escape.output

    symlink_target = tmp_path / "dbt_project/link.sql"
    symlink_target.symlink_to(tmp_path / "dbt_project/ok.sql")
    symlink_patch = (
        "--- a/dbt_project/link.sql\n"
        "+++ b/dbt_project/link.sql\n"
        "@@ -1,1 +1,1 @@\n"
        "-SELECT 1\n"
        "+SELECT 2\n"
        "*** End Patch\n"
    )
    res_sym = registry.execute(
        ToolCall(id="ep_sym", name="apply_patch", arguments={"patch": symlink_patch})
    )
    assert res_sym.is_error and res_sym.blocked, res_sym.output


def test_apply_patch_add_and_delete_file_markers_give_unified_diff_guidance(
    tmp_path: Path,
) -> None:
    (tmp_path / "dbt_project").mkdir()
    target = tmp_path / "dbt_project/ok.sql"
    target.write_text("SELECT 1\n", encoding="utf-8")
    registry = ToolRegistry(workspace_dir=tmp_path)

    for marker in (
        "*** Add File: dbt_project/tests/new.sql",
        "*** Delete File: dbt_project/ok.sql",
    ):
        patch = (
            "--- a/dbt_project/ok.sql\n"
            "+++ b/dbt_project/ok.sql\n"
            "@@ -1,1 +1,1 @@\n"
            "-SELECT 1\n"
            "+SELECT 2\n"
            f"{marker}\n"
            "+SELECT 3\n"
        )
        res = registry.execute(ToolCall(id="ad1", name="apply_patch", arguments={"patch": patch}))
        assert res.is_error and not res.blocked, (marker, res.output)
        assert "Use standard unified diff format" in res.output
        assert "Remove only the trailing '*** End Patch' line" not in res.output
        assert target.read_text(encoding="utf-8") == "SELECT 1\n"


def test_apply_patch_zero_context_allows_benign_filenames_matching_error_tokens(
    tmp_path: Path,
) -> None:
    models = tmp_path / "dbt_project/models"
    models.mkdir(parents=True)
    registry = ToolRegistry(workspace_dir=tmp_path)

    for rel in (
        "dbt_project/models/user_permissions.sql",
        "dbt_project/models/symlink_audit.sql",
    ):
        target = tmp_path / rel
        target.write_text("line_1\nline_2\nline_3\nline_4\n", encoding="utf-8")
        patch = (
            f"--- a/{rel}\n"
            f"+++ b/{rel}\n"
            "@@ -2,1 +2,1 @@\n"
            "-line_2\n"
            "+line_2_updated\n"
        )
        res = registry.execute(ToolCall(id="fn1", name="apply_patch", arguments={"patch": patch}))
        assert not res.is_error, (rel, res.output)
        assert target.read_text(encoding="utf-8") == "line_1\nline_2_updated\nline_3\nline_4\n"


def test_apply_patch_missing_file_named_patch_does_not_apply_skips_retry_and_hint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "dbt_project").mkdir()
    real_run = subprocess.run
    seen_cmds: list[list[str]] = []

    def spy_run(cmd: Any, *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        seen_cmds.append(list(cmd))
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", spy_run)
    patch = (
        "--- a/dbt_project/patch does not apply.sql\n"
        "+++ b/dbt_project/patch does not apply.sql\n"
        "@@ -1,1 +1,1 @@\n"
        "-old\n"
        "+new\n"
    )
    res = ToolRegistry(workspace_dir=tmp_path).execute(
        ToolCall(id="mf1", name="apply_patch", arguments={"patch": patch})
    )
    assert res.is_error, res.output
    assert "unchanged context line" not in res.output
    assert all("--unidiff-zero" not in cmd for cmd in seen_cmds), seen_cmds
    assert len(seen_cmds) == 1, seen_cmds


def test_apply_patch_unreadable_file_skips_retry_and_hint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("chmod 000 is readable by root")

    (tmp_path / "dbt_project").mkdir()
    target = tmp_path / "dbt_project/secret.sql"
    target.write_text("line_1\nline_2\nline_3\n", encoding="utf-8")
    real_run = subprocess.run
    seen_cmds: list[list[str]] = []

    def spy_run(cmd: Any, *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        seen_cmds.append(list(cmd))
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", spy_run)
    os.chmod(target, 0)
    try:
        patch = (
            "--- a/dbt_project/secret.sql\n"
            "+++ b/dbt_project/secret.sql\n"
            "@@ -2,1 +2,1 @@\n"
            "-line_2\n"
            "+line_2_updated\n"
        )
        res = ToolRegistry(workspace_dir=tmp_path).execute(
            ToolCall(id="ur1", name="apply_patch", arguments={"patch": patch})
        )
    finally:
        os.chmod(target, stat.S_IRUSR | stat.S_IWUSR)

    assert res.is_error, res.output
    assert "unchanged context line" not in res.output
    assert all("--unidiff-zero" not in cmd for cmd in seen_cmds), seen_cmds
    assert len(seen_cmds) == 1, seen_cmds


def test_apply_patch_bare_hunk_with_trailing_end_patch_gives_combined_hint(
    tmp_path: Path,
) -> None:
    (tmp_path / "dbt_project").mkdir()
    target = tmp_path / "dbt_project/ok.sql"
    target.write_text("SELECT 1\n", encoding="utf-8")
    patch = (
        "--- a/dbt_project/ok.sql\n"
        "+++ b/dbt_project/ok.sql\n"
        "@@\n"
        "-SELECT 1\n"
        "+SELECT 2\n"
        "*** End Patch\n"
    )
    res = ToolRegistry(workspace_dir=tmp_path).execute(
        ToolCall(id="be1", name="apply_patch", arguments={"patch": patch})
    )
    assert res.is_error and not res.blocked, res.output
    assert (
        "Remove the trailing '*** End Patch' line and add line numbers" in res.output
    ), res.output
    assert "Remove only" not in res.output, res.output
    assert "Use standard unified diff format" in res.output, res.output
    assert target.read_text(encoding="utf-8") == "SELECT 1\n"


def test_apply_patch_non_clean_end_patch_inputs_omit_remove_only_hint(
    tmp_path: Path,
) -> None:
    (tmp_path / "dbt_project").mkdir()
    target = tmp_path / "dbt_project/ok.sql"
    target.write_text("SELECT 1\n", encoding="utf-8")
    registry = ToolRegistry(workspace_dir=tmp_path)

    for idx, patch in enumerate(
        (
            "*** End Patch\n",
            (
                "--- a/dbt_project/ok.sql\n"
                "+++ b/dbt_project/ok.sql\n"
                "@@ -1,1 +1,1 @@\n"
                "bad line\n"
                "*** End Patch\n"
            ),
        )
    ):
        res = registry.execute(
            ToolCall(id=f"nc{idx}", name="apply_patch", arguments={"patch": patch})
        )
        assert res.is_error and not res.blocked, (idx, res.output)
        assert "Remove only" not in res.output, (idx, res.output)
        assert "Use standard unified diff format" in res.output, (idx, res.output)
        assert target.read_text(encoding="utf-8") == "SELECT 1\n"


def test_apply_patch_recounts_multi_file_off_by_one_hunk_without_swallowing_next_header(
    tmp_path: Path,
) -> None:
    (tmp_path / "spark_jobs").mkdir()
    (tmp_path / "dbt_project/models").mkdir(parents=True)
    py_file = tmp_path / "spark_jobs/build_silver_exchange_rates.py"
    sql_file = tmp_path / "dbt_project/models/stg_exchange_rates.sql"
    py_file.write_text(
        "def load_rates():\n    raw = read_raw()\n    return raw\n",
        encoding="utf-8",
    )
    sql_file.write_text(
        "SELECT\n"
        "    rate_date,\n"
        "    currency,\n"
        "    rate\n"
        "FROM raw_exchange_rates\n",
        encoding="utf-8",
    )
    patch = (
        "--- a/spark_jobs/build_silver_exchange_rates.py\n"
        "+++ b/spark_jobs/build_silver_exchange_rates.py\n"
        "@@ -1,4 +1,4 @@\n"
        " def load_rates():\n"
        "-    raw = read_raw()\n"
        "+    raw = read_raw_normalized()\n"
        "     return raw\n"
        "--- a/dbt_project/models/stg_exchange_rates.sql\n"
        "+++ b/dbt_project/models/stg_exchange_rates.sql\n"
        "@@ -1,5 +1,11 @@\n"
        " SELECT\n"
        "     rate_date,\n"
        "-    currency,\n"
        "-    rate\n"
        "+    UPPER(currency) AS currency,\n"
        "+    CAST(rate AS DOUBLE) AS rate,\n"
        "+    CASE\n"
        "+        WHEN rate <= 0 THEN NULL\n"
        "+        ELSE rate\n"
        "+    END AS validated_rate,\n"
        "+    'fx' AS source,\n"
        "+    TRUE AS is_active\n"
        " FROM raw_exchange_rates\n"
    )
    call = ToolCall(id="mf_obo", name="apply_patch", arguments={"patch": patch})
    rbac = PolicyRbacHook(workspace_dir=tmp_path)
    assert rbac.on_pre_tool_use(_make_state("de"), call).action == "allow"
    res = ToolRegistry(workspace_dir=tmp_path).execute(call)
    assert not res.is_error, res.output
    assert res.metadata["patched_files"] == [
        "spark_jobs/build_silver_exchange_rates.py",
        "dbt_project/models/stg_exchange_rates.sql",
    ]
    assert "read_raw_normalized()" in py_file.read_text(encoding="utf-8")
    assert "validated_rate" in sql_file.read_text(encoding="utf-8")


def test_apply_patch_preserves_old_new_header_pair_in_exact_hunk_before_next_hunk(
    tmp_path: Path,
) -> None:
    (tmp_path / "dbt_project").mkdir()
    doc = tmp_path / "dbt_project/doc.md"
    doc.write_text("-- a/old.py\nSELECT 1\nline3\nold5\n", encoding="utf-8")
    patch = (
        "--- a/dbt_project/doc.md\n"
        "+++ b/dbt_project/doc.md\n"
        "@@ -1,2 +1,2 @@\n"
        "--- a/old.py\n"
        "+++ b/new.py\n"
        " SELECT 1\n"
        "@@ -4,1 +4,1 @@\n"
        "-old5\n"
        "+new5\n"
    )
    res = ToolRegistry(workspace_dir=tmp_path).execute(
        ToolCall(id="repro_a", name="apply_patch", arguments={"patch": patch})
    )
    assert not res.is_error, res.output
    assert doc.read_text(encoding="utf-8") == "++ b/new.py\nSELECT 1\nline3\nnew5\n"


def test_apply_patch_preserves_plus_header_line_in_exact_hunk_before_next_hunk(
    tmp_path: Path,
) -> None:
    (tmp_path / "dbt_project").mkdir()
    doc = tmp_path / "dbt_project/doc.md"
    doc.write_text("header\nold\ntail\nline4\n", encoding="utf-8")
    patch = (
        "--- a/dbt_project/doc.md\n"
        "+++ b/dbt_project/doc.md\n"
        "@@ -1,3 +1,3 @@\n"
        " header\n"
        "-old\n"
        "+++ b/example.py\n"
        " tail\n"
        "@@ -4,1 +4,1 @@\n"
        "-line4\n"
        "+line4_changed\n"
    )
    res = ToolRegistry(workspace_dir=tmp_path).execute(
        ToolCall(id="repro_b", name="apply_patch", arguments={"patch": patch})
    )
    assert not res.is_error, res.output
    assert doc.read_text(encoding="utf-8") == "header\n++ b/example.py\ntail\nline4_changed\n"


def test_apply_patch_does_not_treat_mismatched_diff_headers_in_hunk_as_rbac_targets(
    tmp_path: Path,
) -> None:
    (tmp_path / "dbt_project").mkdir()
    doc = tmp_path / "dbt_project/doc.md"
    doc.write_text("keep\n-- a/old.py\nline3\n", encoding="utf-8")
    patch = (
        "--- a/dbt_project/doc.md\n"
        "+++ b/dbt_project/doc.md\n"
        "@@ -1,2 +1,2 @@\n"
        " keep\n"
        "--- a/old.py\n"
        "+++ b/new.py\n"
        "@@ -3,1 +3,1 @@\n"
        "-line3\n"
        "+line3_changed\n"
    )
    assert extract_raw_patch_paths(patch) == ["dbt_project/doc.md"]
    call = ToolCall(id="rbac_fp", name="apply_patch", arguments={"patch": patch})
    rbac_decision = PolicyRbacHook(workspace_dir=tmp_path).on_pre_tool_use(_make_state("de"), call)
    assert rbac_decision.action == "allow"
    res = ToolRegistry(workspace_dir=tmp_path).execute(call)
    assert not res.is_error, res.output
    assert doc.read_text(encoding="utf-8") == "keep\n++ b/new.py\nline3_changed\n"


@pytest.mark.parametrize(
    ("case_name", "old_hdr", "new_hdr", "is_new_file"),
    [
        (
            "same_ts",
            "--- a/dbt_project/other.md\t2026-01-01 00:00:00 +0000",
            "+++ b/dbt_project/other.md\t2026-01-02 00:00:00 +0000",
            False,
        ),
        (
            "asym_ts_old_only",
            "--- a/dbt_project/other.md\t2026-01-01 00:00:00 +0000",
            "+++ b/dbt_project/other.md",
            False,
        ),
        (
            "asym_ts_new_only",
            "--- a/dbt_project/other.md",
            "+++ b/dbt_project/other.md\t2026-01-02 00:00:00 +0000",
            False,
        ),
        (
            "new_file_ts",
            "--- /dev/null\t1970-01-01 00:00:00 +0000",
            "+++ b/dbt_project/new.md\t2026-01-02 00:00:00 +0000",
            True,
        ),
    ],
)
def test_apply_patch_recounts_timestamped_second_file_header(
    tmp_path: Path,
    case_name: str,
    old_hdr: str,
    new_hdr: str,
    is_new_file: bool,
) -> None:
    dbt_dir = tmp_path / "dbt_project"
    dbt_dir.mkdir()
    doc = dbt_dir / "doc.md"
    doc.write_text("keep\n", encoding="utf-8")
    if is_new_file:
        expected_targets = ["dbt_project/doc.md", "dbt_project/new.md"]
        second_hunk = "@@ -0,0 +1,1 @@\n+created\n"
    else:
        other = dbt_dir / "other.md"
        other.write_text("o1\no2\n", encoding="utf-8")
        expected_targets = ["dbt_project/doc.md", "dbt_project/other.md"]
        second_hunk = "@@ -1,2 +1,2 @@\n-o1\n+o1_new\n o2\n"
    patch = (
        "--- a/dbt_project/doc.md\n"
        "+++ b/dbt_project/doc.md\n"
        "@@ -1,2 +1,2 @@\n"
        "-keep\n"
        "+keep2\n"
        f"{old_hdr}\n"
        f"{new_hdr}\n"
        f"{second_hunk}"
    )
    assert extract_raw_patch_paths(patch) == expected_targets, case_name
    res = ToolRegistry(workspace_dir=tmp_path).execute(
        ToolCall(id=f"ts_{case_name}", name="apply_patch", arguments={"patch": patch})
    )
    assert not res.is_error, f"{case_name}: {res.output}"
    assert doc.read_text(encoding="utf-8") == "keep2\n"
    if is_new_file:
        assert (dbt_dir / "new.md").read_text(encoding="utf-8") == "created\n"
    else:
        assert (dbt_dir / "other.md").read_text(encoding="utf-8") == "o1_new\no2\n"


def test_apply_patch_recounts_preceding_hunk_before_git_rename_block(
    tmp_path: Path,
) -> None:
    import subprocess

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    dbt_dir = tmp_path / "dbt_project"
    dbt_dir.mkdir()
    keep = dbt_dir / "keep.txt"
    keep.write_text("k0\nk1_k\nk2_k\n", encoding="utf-8")
    old = dbt_dir / "old.txt"
    old.write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=tmp_path, check=True)

    patch = (
        "--- a/dbt_project/keep.txt\n"
        "+++ b/dbt_project/keep.txt\n"
        "@@ -1,9 +1,9 @@\n"
        " k0\n"
        "-k1_k\n"
        "+k1_c\n"
        " k2_k\n"
        "diff --git a/dbt_project/old.txt b/dbt_project/new.txt\n"
        "similarity index 75%\n"
        "rename from dbt_project/old.txt\n"
        "rename to dbt_project/new.txt\n"
        "index 1111111..2222222 100644\n"
        "--- a/dbt_project/old.txt\n"
        "+++ b/dbt_project/new.txt\n"
        "@@ -1,3 +1,3 @@\n"
        " alpha\n"
        "-beta\n"
        "+BETA\n"
        " gamma\n"
    )
    assert extract_raw_patch_paths(patch) == [
        "dbt_project/keep.txt",
        "dbt_project/old.txt",
        "dbt_project/new.txt",
    ]
    res = ToolRegistry(workspace_dir=tmp_path).execute(
        ToolCall(id="rename_r2", name="apply_patch", arguments={"patch": patch})
    )
    assert not res.is_error, res.output
    assert not res.blocked, res.output
    assert keep.read_text(encoding="utf-8") == "k0\nk1_c\nk2_k\n"
    assert not old.exists()
    assert (dbt_dir / "new.txt").read_text(encoding="utf-8") == "alpha\nBETA\ngamma\n"


def test_apply_patch_recounts_old_rem_one_hunk_without_swallowing_next_minus_header(
    tmp_path: Path,
) -> None:
    """When old_rem=1 and new_rem=0, the next file's '--- a/...' must not be swallowed."""
    spark_dir = tmp_path / "spark_jobs"
    dbt_dir = tmp_path / "dbt_project"
    spark_dir.mkdir()
    dbt_dir.mkdir()
    job = spark_dir / "rates.py"
    job.write_text("a = 1\nb = 2\nd = 4\n", encoding="utf-8")
    model = dbt_dir / "stg_rates.sql"
    model.write_text("select\n  rate\nfrom src\n", encoding="utf-8")

    # Declared old=4, new=4; actual body has 3 old lines (a, b, d) and 4 new lines (a, b1, b2, d).
    # Leaving old_rem=1, new_rem=0 lets '--- a/dbt_project/stg_rates.sql' look like a deletion.
    patch = (
        "--- a/spark_jobs/rates.py\n"
        "+++ b/spark_jobs/rates.py\n"
        "@@ -1,4 +1,4 @@\n"
        " a = 1\n"
        "-b = 2\n"
        "+b = 20\n"
        "+c = 30\n"
        " d = 4\n"
        "--- a/dbt_project/stg_rates.sql\n"
        "+++ b/dbt_project/stg_rates.sql\n"
        "@@ -1,3 +1,3 @@\n"
        " select\n"
        "-  rate\n"
        "+  max(rate) as rate\n"
        " from src\n"
        "*** End Patch\n"
    )
    assert extract_raw_patch_paths(patch) == [
        "spark_jobs/rates.py",
        "dbt_project/stg_rates.sql",
    ]
    res = ToolRegistry(workspace_dir=tmp_path).execute(
        ToolCall(id="old_rem_one", name="apply_patch", arguments={"patch": patch})
    )
    assert not res.is_error, res.output
    assert job.read_text(encoding="utf-8") == "a = 1\nb = 20\nc = 30\nd = 4\n"
    assert model.read_text(encoding="utf-8") == "select\n  max(rate) as rate\nfrom src\n"


@pytest.mark.parametrize(
    "case_name,second_hunk_header",
    [
        ("recounted_context_only", "@@ -5,4 +5,4 @@"),
        ("exact_context_only", "@@ -5,3 +5,3 @@"),
    ],
)
def test_apply_patch_rejects_context_only_hunk_with_actionable_error(
    tmp_path: Path, case_name: str, second_hunk_header: str
) -> None:
    """Context-only hunks must fail clearly before git apply reports 'corrupt patch'."""
    spark_dir = tmp_path / "spark_jobs"
    spark_dir.mkdir()
    target = spark_dir / "orders.py"
    target.write_text(
        "line1\n\n\nline4\nline5\nline6\nline7\n",
        encoding="utf-8",
    )
    patch = (
        "--- a/spark_jobs/orders.py\n"
        "+++ b/spark_jobs/orders.py\n"
        "@@ -1,4 +1,2 @@\n"
        " line1\n"
        "-\n"
        "-\n"
        " line4\n"
        f"{second_hunk_header}\n"
        " line5\n"
        " line6\n"
        " line7\n"
    )
    res = ToolRegistry(workspace_dir=tmp_path).execute(
        ToolCall(id=f"ctx_only_{case_name}", name="apply_patch", arguments={"patch": patch})
    )
    assert res.is_error, f"{case_name}: expected error"
    assert "no additions or deletions" in res.output.lower(), f"{case_name}: {res.output}"
    assert "corrupt patch" not in res.output.lower(), f"{case_name}: {res.output}"
    assert target.read_text(encoding="utf-8") == "line1\n\n\nline4\nline5\nline6\nline7\n"
