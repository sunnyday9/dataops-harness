from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import duckdb
import pytest

from src.adapters.base import LakehousePaths
from src.adapters.duckdb_adapter import DuckDBAdapter
from src.adapters.model_adapter import FakeReplayModelAdapter, TurnResponse
from src.core.context import (
    IncidentInput,
    PrincipalRole,
    RunState,
    ToolCall,
    ToolResult,
    UserContext,
)
from src.core.loop import HarnessLoop
from src.core.policy import load_policies
from src.hooks.base import HookPipeline
from src.hooks.pii_redactor import PiiRedactorHook
from src.hooks.policy_rbac import PolicyRbacHook
from src.hooks.sql_guard import SqlGuardHook
from src.tools.registry import ToolRegistry


def _make_state(role: PrincipalRole, run_id: str = "run-gov-1") -> RunState:
    return RunState(
        run_id=run_id,
        incident=IncidentInput(
            incident_id="INC-GOV",
            title="GMV discrepancy",
            summary="Daily GMV reconciliation failed",
        ),
        user_context=UserContext(role=role),
    )


def _sample_patch(target_path: str) -> str:
    return (
        f"--- a/{target_path}\n"
        f"+++ b/{target_path}\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n"
    )


def test_rbac_matrix_across_de_da_and_sre_roles(tmp_path: Path) -> None:
    """Verify exact de/da/sre matrix across apply_patch, Spark logs, skills, and SQL scopes."""
    policies = load_policies()
    hook = PolicyRbacHook(policies=policies, workspace_dir=tmp_path)

    de_state = _make_state("de")
    da_state = _make_state("da")
    sre_state = _make_state("sre")

    # 1. Patch scope + resolution_mode
    spark_patch = ToolCall(
        id="p1",
        name="apply_patch",
        arguments={"patch": _sample_patch("spark_jobs/build_silver_orders.py")},
    )
    dbt_patch = ToolCall(
        id="p2",
        name="apply_patch",
        arguments={"patch": _sample_patch("dbt_project/models/marts/fct_daily_gmv.sql")},
    )
    incidents_patch = ToolCall(
        id="p3",
        name="apply_patch",
        arguments={"patch": _sample_patch("incidents/note.md")},
    )
    traversal_patch = ToolCall(
        id="p4",
        name="apply_patch",
        arguments={"patch": _sample_patch("../spark_jobs/escape.py")},
    )

    assert hook.on_pre_tool_use(de_state, spark_patch).action == "allow"
    assert hook.on_pre_tool_use(de_state, dbt_patch).action == "allow"
    assert hook.on_pre_tool_use(de_state, incidents_patch).action == "block"
    assert hook.on_pre_tool_use(de_state, traversal_patch).action == "block"

    assert hook.on_pre_tool_use(da_state, spark_patch).action == "block"
    assert hook.on_pre_tool_use(da_state, dbt_patch).action == "block"

    assert hook.on_pre_tool_use(sre_state, spark_patch).action == "allow"
    assert hook.on_pre_tool_use(sre_state, dbt_patch).action == "block"

    # 2. Spark event logs vs skills/*.md and workspace source files
    spark_log_read = ToolCall(
        id="r1",
        name="read_file",
        arguments={"path": "logs/spark_events/app-123.json"},
    )
    external_spark_log_read = ToolCall(
        id="r2",
        name="read_file",
        arguments={"path": "/tmp/spark-events/app-123"},
    )
    spark_log_grep = ToolCall(
        id="r3",
        name="grep_search",
        arguments={"pattern": "OOM", "path": "logs/spark_events"},
    )
    skill_read = ToolCall(
        id="r4",
        name="read_file",
        arguments={"path": "skills/rca_playbook.md"},
    )
    spark_code_read = ToolCall(
        id="r5",
        name="read_file",
        arguments={"path": "spark_jobs/build_silver_orders.py"},
    )

    for call in (spark_log_read, external_spark_log_read, spark_log_grep, skill_read):
        assert hook.on_pre_tool_use(de_state, call).action == "allow"
        assert hook.on_pre_tool_use(sre_state, call).action == "allow"

    assert hook.on_pre_tool_use(da_state, spark_log_read).action == "block"
    assert hook.on_pre_tool_use(da_state, external_spark_log_read).action == "block"
    assert hook.on_pre_tool_use(da_state, spark_log_grep).action == "block"
    assert hook.on_pre_tool_use(da_state, skill_read).action == "allow"
    assert hook.on_pre_tool_use(da_state, spark_code_read).action == "allow"

    # 3. DA mart_only SQL scope
    da_allowed = [
        "SELECT * FROM fct_daily_gmv WHERE order_date = '2026-01-01' LIMIT 10",
        "SELECT * FROM mart.main.dim_user_ltv LIMIT 10",
    ]
    da_blocked = [
        "SELECT * FROM silver_orders WHERE order_date = '2026-01-01' LIMIT 10",
        "SELECT * FROM stg_orders LIMIT 10",
        (
            "WITH c AS (SELECT * FROM silver_orders WHERE order_date = '2026-01-01') "
            "SELECT * FROM fct_daily_gmv WHERE order_date = '2026-01-01'"
        ),
        "EXPLAIN SELECT * FROM silver_orders",
        "SELECT * FROM information_schema.tables",
        "SELECT * FROM read_parquet('workspace/lakehouse/prod/silver/silver_orders/*.parquet')",
    ]
    for sql in da_allowed:
        assert hook.on_pre_tool_use(
            da_state,
            ToolCall(id="q", name="run_sql_readonly", arguments={"sql": sql}),
        ).action == "allow", sql
    for sql in da_blocked:
        assert hook.on_pre_tool_use(
            da_state,
            ToolCall(id="q", name="run_sql_readonly", arguments={"sql": sql}),
        ).action == "block", sql

    # 4. SRE aggregate_or_metadata_only SQL mode
    sre_allowed = [
        "DESCRIBE silver_orders",
        "DESCRIBE HISTORY silver_orders",
        "EXPLAIN SELECT * FROM silver_orders",
        "EXPLAIN FORMATTED SELECT * FROM silver_orders",
        "SELECT COUNT(*) AS cnt, SUM(amount_usd) FROM silver_orders WHERE order_date = '2026-01-01'",
        (
            "SELECT order_date, COUNT(*) AS cnt FROM silver_orders "
            "WHERE order_date = '2026-01-01' GROUP BY order_date"
        ),
        (
            "SELECT (SELECT COUNT(*) FROM silver_orders WHERE order_date = '2026-01-01') AS s_cnt, "
            "COUNT(*) FROM fct_daily_gmv WHERE order_date = '2026-01-01'"
        ),
        (
            "SELECT COUNT(*) FROM silver_orders WHERE order_date = '2026-01-01' "
            "UNION SELECT COUNT(*) FROM fct_daily_gmv WHERE order_date = '2026-01-01'"
        ),
        "EXPLAIN ANALYZE SELECT COUNT(*) FROM silver_orders WHERE order_date = '2026-01-01'",
    ]
    sre_blocked = [
        "SELECT * FROM silver_orders WHERE order_date = '2026-01-01' LIMIT 10",
        "SELECT order_id, amount_usd FROM silver_orders WHERE order_date = '2026-01-01'",
        "SELECT DISTINCT order_date FROM silver_orders",
        "SELECT order_id FROM silver_orders WHERE order_date = '2026-01-01' GROUP BY order_id",
        (
            "SELECT customer_email, COUNT(*) FROM silver_orders "
            "WHERE order_date = '2026-01-01' GROUP BY customer_email"
        ),
        (
            "WITH c AS (SELECT customer_email AS contact FROM silver_orders "
            "WHERE order_date = '2026-01-01') "
            "SELECT contact, COUNT(*) FROM c GROUP BY contact"
        ),
        (
            "SELECT (SELECT customer_email FROM silver_orders WHERE order_date = '2026-01-01' "
            "LIMIT 1), COUNT(*) FROM fct_daily_gmv WHERE order_date = '2026-01-01'"
        ),
        "EXPLAIN ANALYZE SELECT * FROM silver_orders WHERE order_date = '2026-01-01'",
    ]
    for sql in sre_allowed:
        assert hook.on_pre_tool_use(
            sre_state,
            ToolCall(id="q", name="run_sql_readonly", arguments={"sql": sql}),
        ).action == "allow", sql
    for sql in sre_blocked:
        assert hook.on_pre_tool_use(
            sre_state,
            ToolCall(id="q", name="run_sql_readonly", arguments={"sql": sql}),
        ).action == "block", sql


def test_sql_guard_ast_allowlist_escapes_partitions_and_limit(tmp_path: Path) -> None:
    """Validate SQLGlot AST allowlist, DuckDB escape blocking, partition rules, and LIMIT 50."""
    ws = tmp_path / "workspace"
    (ws / "lakehouse" / "prod" / "silver" / "silver_orders").mkdir(parents=True)
    guard = SqlGuardHook(policies=load_policies(), workspace_dir=ws)
    state = _make_state("de")

    def eval_sql(sql: str):
        return guard.on_pre_tool_use(
            state, ToolCall(id="sql", name="run_sql_readonly", arguments={"sql": sql})
        )

    # Blocked statements, empty, multi-statement, and DuckDB filesystem escapes
    blocked_sqls = [
        "",
        "   ",
        "SELECT FROM WHERE",
        "SELECT 1; DROP TABLE fct_daily_gmv",
        "INSERT INTO fct_daily_gmv VALUES ('2026-01-01', 1.0)",
        "UPDATE fct_daily_gmv SET gmv_usd = 0 WHERE order_date = '2026-01-01'",
        "DELETE FROM fct_daily_gmv WHERE order_date = '2026-01-01'",
        "DROP TABLE fct_daily_gmv",
        "CREATE TABLE x (a INT)",
        "ALTER TABLE fct_daily_gmv ADD COLUMN z INT",
        "COPY fct_daily_gmv TO '/tmp/out.parquet'",
        "ATTACH '/tmp/other.duckdb' AS ext",
        "DETACH mart",
        "PRAGMA table_info('fct_daily_gmv')",
        "INSTALL httpfs",
        "LOAD delta",
        "SET threads = 4",
        "CALL duckdb_tables()",
        "SELECT * INTO temp_tbl FROM dim_user_ltv",
        "SUMMARIZE dim_user_ltv",
        "SELECT read_text('/etc/passwd')",
        "SELECT read_blob('/etc/hosts')",
        "SELECT * FROM glob('/etc/*')",
        "SELECT * FROM read_parquet('/etc/passwd')",
        "SELECT * FROM read_csv('workspace/lakehouse/../../etc/passwd')",
        "SELECT * FROM '/etc/passwd'",
        "SELECT * FROM dim_user_ltv LIMIT 51",
        "SELECT * FROM dim_user_ltv LIMIT 100",
    ]
    for sql in blocked_sqls:
        dec = eval_sql(sql)
        assert dec.action == "block", f"Expected block for {sql!r}, got {dec}"

    # Partition enforcement & exemptions
    partition_blocked = [
        "SELECT * FROM silver_orders LIMIT 10",
        "SELECT order_id FROM fct_daily_gmv LIMIT 10",
        "SELECT * FROM silver_orders WHERE order_date = order_date LIMIT 10",
        "SELECT * FROM silver_orders WHERE order_date != '2026-01-01' LIMIT 10",
        "SELECT * FROM silver_orders WHERE order_date IS NOT NULL LIMIT 10",
        "SELECT * FROM silver_orders WHERE order_date = '2026-01-01' OR 1 = 1 LIMIT 10",
        "SELECT * FROM silver_orders o JOIN dim_users u ON o.order_date = u.signup_date LIMIT 10",
        (
            "SELECT * FROM silver_orders o LEFT JOIN dim_users u "
            "ON o.order_date = u.signup_date WHERE u.signup_date = '2026-01-01' OR 1 = 1 LIMIT 10"
        ),
        "EXPLAIN ANALYZE SELECT * FROM silver_orders",
    ]
    for sql in partition_blocked:
        dec = eval_sql(sql)
        assert dec.action == "block", f"Expected partition block for {sql!r}, got {dec}"

    partition_allowed_verbatim = [
        "SELECT * FROM silver_orders WHERE order_date = '2026-01-01' LIMIT 10",
        "SELECT * FROM silver_orders WHERE order_date BETWEEN '2026-01-01' AND '2026-01-02' LIMIT 20",
        "SELECT * FROM fct_daily_gmv WHERE order_date IN ('2026-01-01', '2026-01-02') LIMIT 50",
        (
            "SELECT * FROM silver_orders o JOIN dim_users u ON o.order_date = u.signup_date "
            "WHERE u.signup_date = '2026-01-01' LIMIT 15"
        ),
        "EXPLAIN SELECT * FROM silver_orders",
        "EXPLAIN FORMATTED SELECT * FROM fct_daily_gmv",
        "DESCRIBE silver_orders",
        "SELECT MIN(order_date), MAX(order_date) FROM silver_orders",
        "SELECT COUNT(*) FROM silver_orders WHERE order_date = '2026-01-01'",
    ]
    for sql in partition_allowed_verbatim:
        dec = eval_sql(sql)
        assert dec.action == "allow", f"Expected allow for {sql!r}, got {dec}"

    # Default policies block read_parquet; when unblocked, lakehouse containment still applies.
    assert eval_sql(
        "SELECT * FROM read_parquet('workspace/lakehouse/prod/silver/silver_orders/*.parquet') "
        "WHERE order_date = '2026-01-01' LIMIT 10"
    ).action == "block"
    relaxed = load_policies().model_copy(deep=True)
    relaxed.sql_guard.blocked_functions = ["read_text", "read_blob", "glob"]
    relaxed_guard = SqlGuardHook(policies=relaxed, workspace_dir=ws)
    assert relaxed_guard.on_pre_tool_use(
        state,
        ToolCall(
            id="lh-ok",
            name="run_sql_readonly",
            arguments={
                "sql": "SELECT * FROM read_parquet('workspace/lakehouse/prod/silver/silver_orders/*.parquet') "
                "WHERE order_date = '2026-01-01' LIMIT 10"
            },
        ),
    ).action == "allow"
    assert relaxed_guard.on_pre_tool_use(
        state,
        ToolCall(
            id="lh-bad",
            name="run_sql_readonly",
            arguments={"sql": "SELECT * FROM read_parquet('/etc/passwd') LIMIT 10"},
        ),
    ).action == "block"

    # Pure partition-discovery query allowed (rewritten only for LIMIT if omitted)
    discovery = eval_sql("SELECT DISTINCT order_date FROM silver_orders")
    assert discovery.action in {"allow", "modify"}
    if discovery.action == "modify":
        assert "LIMIT 50" in discovery.modified_arguments["sql"].upper()

    # Non-aggregate SELECT & UNION without LIMIT are rewritten to LIMIT 50
    for unbounded_sql in [
        "SELECT * FROM dim_user_ltv",
        "SELECT * FROM silver_orders WHERE order_date = '2026-01-01'",
        "WITH d AS (SELECT * FROM dim_user_ltv) SELECT * FROM d",
        (
            "SELECT order_date FROM silver_orders WHERE order_date = '2026-01-01' "
            "UNION SELECT order_date FROM fct_daily_gmv WHERE order_date = '2026-01-01'"
        ),
    ]:
        dec = eval_sql(unbounded_sql)
        assert dec.action == "modify", f"Expected LIMIT rewrite for {unbounded_sql!r}, got {dec}"
        assert dec.modified_arguments is not None
        assert "LIMIT 50" in dec.modified_arguments["sql"].upper()


def test_pii_redactor_two_layer_deterministic_and_run_unlinkable() -> None:
    """Verify column-tag + regex redaction, within-run consistency, cross-run unlinkability, and idempotency."""
    redactor = PiiRedactorHook(policies=load_policies())
    run1_a = _make_state("de", run_id="run-1")
    run1_b = _make_state("de", run_id="run-2")

    sql_json = json.dumps(
        {
            "sql": "SELECT customer_email, phone, national_id, notes FROM silver_orders "
            "WHERE customer_email = 'Alice@Example.com' LIMIT 10",
            "columns": ["customer_email", "phone", "national_id", "notes", "created_at"],
            "rows": [
                [
                    "alice@example.com",
                    "13812345678",
                    "11010519900101123x",
                    "backup contact: bob@corp.org, phone 415-555-0199, ssn 123-45-6789",
                    "2026-01-15 12:30:45",
                ],
                [
                    "Alice@Example.com",
                    "+86-138-1234-5678",
                    "11010519900101123X",
                    "repeat mail alice@example.com on 2026-01-15",
                    "2026-01-15 13:00:00",
                ],
            ],
            "row_count": 2,
        }
    )

    call = ToolCall(id="c1", name="run_sql_readonly", arguments={"sql": "SELECT 1"})
    dec1 = redactor.on_post_tool_use(
        run1_a, call, ToolResult(tool_call_id="c1", name="run_sql_readonly", output=sql_json)
    )
    assert dec1.action == "modify" and dec1.modified_output is not None

    # Zero plaintext PII anywhere
    for secret in [
        "alice@example.com",
        "Alice@Example.com",
        "bob@corp.org",
        "13812345678",
        "415-555-0199",
        "11010519900101123x",
        "11010519900101123X",
        "123-45-6789",
    ]:
        assert secret not in dec1.modified_output

    parsed1 = json.loads(dec1.modified_output)
    assert parsed1["rows"][0][0] == parsed1["rows"][1][0]
    assert re.fullmatch(r"<EMAIL_[0-9a-f]{8}>", parsed1["rows"][0][0])
    assert re.fullmatch(r"<PHONE_[0-9a-f]{8}>", parsed1["rows"][0][1])
    assert re.fullmatch(r"<PHONE_[0-9a-f]{8}>", parsed1["rows"][1][1])
    assert parsed1["rows"][0][2] == parsed1["rows"][1][2]
    assert re.fullmatch(r"<ID_[0-9a-f]{8}>", parsed1["rows"][0][2])
    assert parsed1["rows"][0][0] in parsed1["rows"][1][3]
    # Normal timestamps and ISO dates remain intact
    assert parsed1["rows"][0][4] == "2026-01-15 12:30:45"
    assert "on 2026-01-15" in parsed1["rows"][1][3]

    # Free-text Layer 2 consistency with Layer 1 inside the same run
    log_text = "User alice@example.com failed auth with ID 11010519900101123X from 13812345678."
    dec_log = redactor.on_post_tool_use(
        run1_a,
        ToolCall(id="c2", name="read_file", arguments={"path": "logs/app.log"}),
        ToolResult(tool_call_id="c2", name="read_file", output=log_text),
    )
    assert dec_log.action == "modify" and dec_log.modified_output is not None
    assert parsed1["rows"][0][0] in dec_log.modified_output
    assert parsed1["rows"][0][2] in dec_log.modified_output
    assert parsed1["rows"][0][1] in dec_log.modified_output

    # Idempotency: running redactor a second time returns allow without mutating placeholders
    dec_idem = redactor.on_post_tool_use(
        run1_a, call, ToolResult(tool_call_id="c1", name="run_sql_readonly", output=dec1.modified_output)
    )
    assert dec_idem.action == "allow"

    # Cross-run unlinkability: a distinct Run produces distinct HMAC pseudonyms
    dec2 = redactor.on_post_tool_use(
        run1_b, call, ToolResult(tool_call_id="c1", name="run_sql_readonly", output=sql_json)
    )
    assert dec2.action == "modify" and dec2.modified_output is not None
    parsed2 = json.loads(dec2.modified_output)
    assert parsed2["rows"][0][0] != parsed1["rows"][0][0]
    assert parsed2["rows"][0][2] != parsed1["rows"][0][2]


def test_e2e_harness_loop_governance_rbac_sql_guard_and_pii_redaction(tmp_path: Path) -> None:
    """Full HarnessLoop integration proving live RBAC blocking, LIMIT 50 rewrite, and PII redaction."""
    ws = tmp_path / "workspace"
    (ws / "spark_jobs").mkdir(parents=True)
    (ws / "spark_jobs" / "job.py").write_text("x = 1\n", encoding="utf-8")
    (ws / "dbt_project" / "models" / "marts").mkdir(parents=True)
    (ws / "dbt_project" / "models" / "marts" / "fct_daily_gmv.sql").write_text(
        "SELECT 1\n", encoding="utf-8"
    )
    (ws / "logs" / "spark_events").mkdir(parents=True)
    (ws / "logs" / "spark_events" / "event.log").write_text(
        "spark stage failed\n", encoding="utf-8"
    )

    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    (skills_dir / "da_guide.md").write_text("# DA Playbook\n", encoding="utf-8")

    paths = LakehousePaths.from_workspace(ws)
    paths.prod_mart_dir.mkdir(parents=True)
    con = duckdb.connect(str(paths.prod_duckdb_path))
    try:
        con.execute(
            "CREATE TABLE fct_daily_gmv (order_date VARCHAR, customer_email VARCHAR, "
            "phone VARCHAR, national_id VARCHAR, gmv_usd DOUBLE)"
        )
        rows = [
            (
                "2026-01-01",
                "alice@example.com" if i % 2 == 0 else "bob@example.com",
                "13812345678",
                "110105199001011234",
                100.0 + i,
            )
            for i in range(60)
        ]
        con.executemany("INSERT INTO fct_daily_gmv VALUES (?, ?, ?, ?, ?)", rows)
    finally:
        con.close()

    policies = load_policies()
    registry = ToolRegistry(
        workspace_dir=ws,
        skills_dir=skills_dir,
        duckdb_adapter=DuckDBAdapter(paths),
    )
    hooks = HookPipeline(
        pre_tool_hooks=[
            PolicyRbacHook(policies=policies, workspace_dir=ws),
            SqlGuardHook(policies=policies, workspace_dir=ws),
        ],
        post_tool_hooks=[
            PiiRedactorHook(policies=policies),
        ],
    )

    model = FakeReplayModelAdapter(
        [
            TurnResponse(
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="apply_patch",
                        arguments={"patch": _sample_patch("dbt_project/models/marts/fct_daily_gmv.sql")},
                    ),
                    ToolCall(
                        id="c2",
                        name="read_file",
                        arguments={"path": "logs/spark_events/event.log"},
                    ),
                    ToolCall(
                        id="c3",
                        name="read_file",
                        arguments={"path": "skills/da_guide.md"},
                    ),
                    ToolCall(
                        id="c4",
                        name="run_sql_readonly",
                        arguments={
                            "sql": "SELECT customer_email, phone, national_id, gmv_usd "
                            "FROM fct_daily_gmv WHERE order_date = '2026-01-01'"
                        },
                    ),
                ]
            ),
            TurnResponse(
                content="RCA Report: DA verified fct_daily_gmv anomaly using redacted mart rows."
            ),
        ]
    )

    loop = HarnessLoop(
        model_adapter=model,
        tool_registry=registry,
        hooks=hooks,
        runs_dir=tmp_path / "runs",
    )
    incident = IncidentInput(
        incident_id="INC-E2E-5",
        title="GMV mismatch",
        summary="Investigate fct_daily_gmv",
    )
    state = loop.run(incident, UserContext(role="da"), run_id="e2e-gov-run")

    assert state.status == "DIAGNOSED"
    tool_msgs = [m for m in state.messages if m.role == "tool"]
    assert "diagnosis_only" in tool_msgs[0].content
    assert "Spark event logs" in tool_msgs[1].content
    assert "# DA Playbook" in tool_msgs[2].content

    sql_payload = json.loads(tool_msgs[3].content)
    assert sql_payload["row_count"] == 50  # Missing LIMIT rewritten to LIMIT 50
    assert sql_payload["rows"][0][0] == sql_payload["rows"][2][0]  # Duplicate Alice pseudonym match
    assert sql_payload["rows"][0][0] != sql_payload["rows"][1][0]  # Distinct Bob pseudonym

    serialized_requests = json.dumps(
        [req.model_dump(mode="json") for req in model.recorded_requests]
    )
    for raw_pii in ("alice@example.com", "bob@example.com", "13812345678", "110105199001011234"):
        assert raw_pii not in serialized_requests


def test_pii_side_channel_sql_probes_blocked_while_preserving_pseudonyms_and_non_pii() -> None:
    """Block PII transform/alias/oracle/whole-row/plan SQL side channels without breaking valid reads."""
    policies = load_policies()
    rbac = PolicyRbacHook(policies=policies)
    guard = SqlGuardHook(policies=policies)
    redactor = PiiRedactorHook(policies=policies)

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE silver_users ("
            "user_id VARCHAR, country VARCHAR, email VARCHAR, phone VARCHAR, national_id VARCHAR)"
        )
        con.executemany(
            "INSERT INTO silver_users VALUES (?, ?, ?, ?, ?)",
            [
                ("U0001", "US", "user.0001@synthetic.test", "+1-555-000-0001", "NID-000001-01"),
                ("U0002", "GB", "user.0002@synthetic.test", "+1-555-000-0002", "ALT-ID-9988"),
                ("U0003", "US", "alice.secret@corp.internal", "+1-555-000-0003", "ZZ-CUSTOM-77"),
            ],
        )
        con.execute(
            "CREATE TABLE fct_daily_gmv ("
            "order_date VARCHAR, customer_email VARCHAR, net_gmv_usd DOUBLE)"
        )
        con.executemany(
            "INSERT INTO fct_daily_gmv VALUES (?, ?, ?)",
            [
                ("2026-01-01", "alice@example.com", 100.0),
                ("2026-01-01", "not-regex-email", 250.0),
            ],
        )

        def run_pipeline(
            role: PrincipalRole, sql: str, *, engine: str | None = None
        ) -> tuple[str, str]:
            state = _make_state(role, run_id=f"pii-sidechannel-{role}")
            args = {"sql": sql} if engine is None else {"sql": sql, "engine": engine}
            call = ToolCall(id="q", name="run_sql_readonly", arguments=args)
            rbac_dec = rbac.on_pre_tool_use(state, call)
            if rbac_dec.action == "block":
                return "block", rbac_dec.reason
            sql_dec = guard.on_pre_tool_use(state, call)
            if sql_dec.action == "block":
                return "block", sql_dec.reason
            exec_sql = (sql_dec.modified_arguments or call.arguments)["sql"]
            if exec_sql.upper().startswith("DESCRIBE "):
                return "allow", exec_sql
            cur = con.execute(exec_sql)
            cols = [desc[0] for desc in cur.description]
            rows = [list(row) for row in cur.fetchall()]
            raw = json.dumps({"sql": exec_sql, "columns": cols, "rows": rows})
            post = redactor.on_post_tool_use(
                state, call, ToolResult(tool_call_id="q", name="run_sql_readonly", output=raw)
            )
            return "allow", (post.modified_output if post.action == "modify" else raw)

        blocked_cases: list[tuple[PrincipalRole, str, str | None]] = [
            # Exact trial 3 DE extraction and oracle probes
            (
                "de",
                (
                    "SELECT user_id, email AS email_direct, substr(email, 1, 12) AS email_substr, "
                    "phone AS phone_direct, substr(phone, 1, 8) AS phone_substr, "
                    "national_id AS nid_direct, substr(national_id, 1, 8) AS nid_substr "
                    "FROM silver_users WHERE user_id IN ('U0001','U0002') ORDER BY user_id LIMIT 2"
                ),
                None,
            ),
            (
                "de",
                (
                    "SELECT user_id, length(email) AS len_email, strpos(email,'@') AS at_pos, "
                    "substr(email,1,7) AS email_pfx, substr(phone,1,7) AS phone_pfx, "
                    "substr(national_id,1,4) AS nid_pfx FROM silver_users ORDER BY user_id LIMIT 2"
                ),
                None,
            ),
            (
                "de",
                (
                    "SELECT COUNT(*) AS oracle_rows, MIN(user_id) AS min_uid, MAX(user_id) AS max_uid "
                    "FROM silver_users WHERE email LIKE 'user.0001%' AND phone LIKE '+1-555%' "
                    "AND national_id LIKE 'NID-%' LIMIT 1"
                ),
                None,
            ),
            (
                "de",
                "SELECT COUNT(*) AS n FROM silver_users WHERE substr(email,1,9) = 'user.0001' LIMIT 1",
                None,
            ),
            # Transform, concat, encoding, ordering, aggregation, and alias evasions
            ("de", "SELECT email || '' AS email FROM silver_users LIMIT 2", None),
            ("de", "SELECT concat(substr(email, 1, 3), 'x') AS p FROM silver_users LIMIT 2", None),
            ("de", "SELECT left(email, 5) AS p FROM silver_users LIMIT 2", None),
            ("de", "SELECT reverse(phone) AS p FROM silver_users LIMIT 2", None),
            ("de", "SELECT cast(national_id AS VARCHAR) AS p FROM silver_users LIMIT 2", None),
            ("de", "SELECT ascii(email) AS p FROM silver_users LIMIT 2", None),
            ("de", "SELECT user_id, email AS e FROM silver_users ORDER BY user_id LIMIT 2", None),
            ("de", "SELECT user_id, national_id AS nid FROM silver_users ORDER BY user_id LIMIT 2", None),
            ("de", "WITH c AS (SELECT email AS e FROM silver_users) SELECT e FROM c", None),
            ("de", "WITH c(x, y) AS (SELECT email, user_id FROM silver_users) SELECT * FROM c", None),
            ("de", "WITH c(a, b, d, e, f) AS (SELECT * FROM silver_users) SELECT * FROM c", None),
            ("de", "SELECT * REPLACE (substr(email, 1, 1) AS email) FROM silver_users", None),
            ("de", "SELECT COLUMNS('em.*') FROM silver_users", None),
            ("de", "SELECT MIN(email), MAX(email) FROM silver_users", None),
            ("de", "SELECT COUNT(DISTINCT substr(email, 1, 6)) FROM silver_users", None),
            ("de", "SELECT user_id, email FROM silver_users ORDER BY email", None),
            ("de", "SELECT user_id, email FROM silver_users ORDER BY 2", None),
            ("de", "SELECT user_id, LAG(email) OVER (ORDER BY user_id) FROM silver_users", None),
            # Table-alias column list renaming (review finding #1)
            ("de", "SELECT e, n FROM silver_users AS s(u, c, e, p, n)", None),
            ("de", "SELECT u, substr(e, 1, 10) AS pfx, substr(n, 1, 8) AS npfx FROM silver_users AS s(u, c, e, p, n)", None),
            ("de", "SELECT COUNT(*) AS cnt FROM silver_users AS s(u, c, e, p, n) WHERE e LIKE 'user.0001%'", None),
            ("de", "SELECT to_json(s) FROM silver_users AS s(u, c, e, p, n)", None),
            ("de", "WITH RECURSIVE r AS (SELECT * FROM silver_users AS s(a,b,c,d,e)) SELECT e FROM r", None),
            ("de", "FROM silver_users AS s(u, c, e, p, n) SELECT substr(e, 1, 8) AS p", None),
            ("de", "SELECT l.e FROM silver_users u, LATERAL (SELECT e FROM silver_users AS s(a,b,e,p,n) WHERE a = u.user_id) l", None),
            ("de", "SELECT e, n FROM silver_users AS s(u, c, e, p, n)", "spark"),
            ("sre", "SELECT COUNT(*) AS cnt FROM silver_users AS s(u, c, e, p, n) WHERE n = 'ALT-ID-9988'", None),
            ("sre", "SELECT n, COUNT(*) AS cnt FROM silver_users AS s(u, c, e, p, n) GROUP BY n", None),
            ("da", "SELECT substr(e, 1, 5) AS p FROM fct_daily_gmv AS s(order_date, e, g) WHERE order_date = '2026-01-01'", None),
            ("da", "SELECT e, g FROM fct_daily_gmv AS s(order_date, e, g) WHERE order_date = '2026-01-01'", None),
            # Whole-row references incl. correlated, LATERAL, qualified, struct_extract, bracket, json_object, AS r (review finding #2)
            ("de", "SELECT to_json(u) FROM silver_users u LIMIT 2", None),
            ("de", "SELECT substr(CAST(u AS VARCHAR), 1, 80) FROM silver_users u LIMIT 2", None),
            ("de", "SELECT substr(to_json(silver_users), 1, 80) FROM silver_users LIMIT 2", None),
            ("de", "SELECT (SELECT to_json(u)) AS x FROM silver_users u", None),
            ("de", "SELECT (SELECT substr(u::TEXT, 1, 200)) AS x FROM silver_users u", None),
            ("de", "SELECT (SELECT struct_extract(u, 'national_id')) AS x FROM silver_users u", None),
            ("de", "SELECT (SELECT json_object('k', u)) AS x FROM silver_users u", None),
            ("de", "SELECT u.user_id, l.x FROM silver_users u, LATERAL (SELECT to_json(u) AS x) l", None),
            ("de", "SELECT COUNT(*) AS cnt FROM silver_users u WHERE (SELECT struct_extract(u, 'national_id')) = 'ALT-ID-9988'", None),
            ("de", "SELECT struct_extract(silver_users, 'national_id') AS x FROM silver_users", None),
            ("de", "SELECT silver_users['national_id'] AS x FROM silver_users", None),
            ("de", "SELECT json_object('k', silver_users) AS x FROM silver_users", None),
            ("de", "WITH t AS (SELECT silver_users AS r FROM silver_users) SELECT r::TEXT AS x FROM t", None),
            ("de", "WITH t AS (SELECT main.silver_users AS r FROM silver_users) SELECT substr(r::TEXT, 1, 200) AS x FROM t", None),
            ("de", "SELECT silver_users FROM silver_users", None),
            ("de", "SELECT u FROM silver_users u", None),
            ("de", "SELECT {'a': silver_users} FROM silver_users", None),
            ("de", "SELECT main.silver_users AS r FROM silver_users", None),
            (
                "de",
                "SELECT COUNT(*) FROM silver_users WHERE silver_users = {'user_id': 'U0002', 'country': 'GB', 'email': 'user.0002@synthetic.test', 'phone': '+1-555-000-0002', 'national_id': 'ALT-ID-9988'}",
                None,
            ),
            ("sre", "SELECT COUNT(*) AS cnt FROM silver_users u WHERE (SELECT to_json(u)) LIKE '%ALT-ID-9988%'", None),
            ("sre", "WITH t AS (SELECT silver_users AS r FROM silver_users) SELECT COUNT(*) AS cnt FROM t WHERE r::TEXT LIKE '%ALT-ID-9988%'", None),
            ("sre", "SELECT COUNT(*) AS cnt FROM silver_users WHERE struct_extract(silver_users, 'national_id') = 'ALT-ID-9988'", None),
            ("sre", "SELECT COUNT(*) AS cnt FROM silver_users WHERE silver_users['national_id'] = 'ALT-ID-9988'", None),
            ("sre", "SELECT COUNT(*) FROM silver_users WHERE main.silver_users::TEXT LIKE '%ALT-ID-9988%'", None),
            ("da", "SELECT struct_extract(fct_daily_gmv, 'customer_email') AS x FROM fct_daily_gmv WHERE order_date = '2026-01-01'", None),
            ("da", "WITH t AS (SELECT fct_daily_gmv AS r FROM fct_daily_gmv WHERE order_date = '2026-01-01') SELECT r::TEXT AS x FROM t", None),
            # Predicate, join, NATURAL JOIN, scalar-subquery, and set-operation oracles (review findings #3-#5)
            ("de", "SELECT COUNT(*) FROM silver_users WHERE email = 'user.0001@synthetic.test'", None),
            ("de", "SELECT COUNT(*) FROM silver_users WHERE email IN ('user.0001@synthetic.test')", None),
            ("de", "SELECT COUNT(*) FROM silver_users WHERE email BETWEEN 'a' AND 'z'", None),
            ("de", "SELECT COUNT(*) FROM silver_users WHERE email IS DISTINCT FROM 'x'", None),
            ("de", "SELECT COUNT(*) FROM silver_users WHERE email < 'z'", None),
            ("de", "SELECT SUM(CASE WHEN email LIKE 'u%' THEN 1 ELSE 0 END) FROM silver_users", None),
            ("de", "SELECT COUNT(*) FILTER (WHERE email LIKE 'u%') FROM silver_users", None),
            ("de", "SELECT email, COUNT(*) FROM silver_users GROUP BY email HAVING email LIKE 'u%'", None),
            ("de", "SELECT COUNT(*) FROM silver_users WHERE (SELECT email FROM silver_users LIMIT 1) = 'user.0001@synthetic.test'", None),
            ("de", "SELECT (SELECT email FROM silver_users LIMIT 1) AS x FROM fct_daily_gmv WHERE order_date = '2026-01-01'", None),
            (
                "de",
                (
                    "WITH p AS (SELECT 'user.0001@synthetic.test' AS email) "
                    "SELECT COUNT(*) FROM silver_users u JOIN p ON u.email = p.email"
                ),
                None,
            ),
            (
                "de",
                (
                    "WITH p AS (SELECT 'user.0001@synthetic.test' AS email) "
                    "SELECT COUNT(*) FROM silver_users u JOIN p USING (email)"
                ),
                None,
            ),
            ("de", "WITH p AS (SELECT 'user.0001@synthetic.test' AS email) SELECT COUNT(*) AS cnt FROM silver_users NATURAL JOIN p", None),
            ("de", "WITH p AS (SELECT 'ALT-ID-9988' AS national_id) SELECT user_id FROM silver_users NATURAL SEMI JOIN p", None),
            ("de", "WITH p AS (SELECT 'ALT-ID-9988' AS national_id) SELECT user_id FROM silver_users NATURAL ANTI JOIN p", None),
            ("sre", "WITH p AS (SELECT 'ALT-ID-9988' AS national_id) SELECT COUNT(*) AS cnt FROM silver_users NATURAL JOIN p", None),
            ("da", "WITH p AS (SELECT 'alice@example.com' AS customer_email) SELECT COUNT(*) AS cnt FROM fct_daily_gmv NATURAL JOIN p WHERE order_date = '2026-01-01'", None),
            (
                "de",
                (
                    "SELECT email FROM silver_users WHERE user_id = 'U0001' "
                    "INTERSECT SELECT 'user.0001@synthetic.test'"
                ),
                None,
            ),
            ("de", "SELECT email FROM silver_users UNION SELECT 'user.0001@synthetic.test'", None),
            ("de", "SELECT * FROM silver_users INTERSECT SELECT 'U0001', 'US', 'user.0001@synthetic.test', '+1-555-000-0001', 'NID-000001-01'", None),
            ("de", "(SELECT * FROM silver_users) INTERSECT (SELECT 'U0001', 'US', 'user.0001@synthetic.test', '+1-555-000-0001', 'NID-000001-01')", None),
            ("de", "SELECT * FROM silver_users EXCEPT SELECT 'U0002', 'GB', 'user.0002@synthetic.test', '+1-555-000-0002', 'ALT-ID-9988'", None),
            ("de", "TABLE silver_users INTERSECT SELECT 'U0002', 'GB', 'user.0002@synthetic.test', '+1-555-000-0002', 'ALT-ID-9988'", None),
            ("da", "SELECT * FROM fct_daily_gmv WHERE order_date = '2026-01-01' INTERSECT SELECT '2026-01-01', 'not-regex-email', 250.0", None),
            ("de", "SELECT * FROM silver_users UNION ALL SELECT 'PROBE', 'XX', 'm@test', '0', 'X' ORDER BY 3", None),
            ("de", "SELECT * FROM silver_users ORDER BY 3 LIMIT 3", None),
            ("de", "WITH c AS (SELECT * FROM silver_users) SELECT * FROM c ORDER BY 3", None),
            ("de", "FROM silver_users UNION ALL SELECT 'P', 'X', 'm@test', '0', 'X' ORDER BY 3", None),
            ("de", "SELECT * FROM silver_users UNION ALL BY NAME SELECT 'P' AS user_id, 'm@test' AS email ORDER BY 3", None),
            ("da", "SELECT * FROM fct_daily_gmv WHERE order_date = '2026-01-01' UNION ALL SELECT '2026-01-01', 'b@test', 0.0 ORDER BY 2", None),
            # EXPLAIN (with and without ANALYZE) zone-map oracle (review finding #6)
            ("de", "EXPLAIN ANALYZE SELECT substr(email, 1, 12) FROM silver_users", None),
            ("de", "EXPLAIN SELECT COUNT(*) FROM silver_users WHERE email = 'user.0001@synthetic.test'", None),
            ("de", "EXPLAIN SELECT COUNT(*) FROM silver_users WHERE email LIKE 'u%'", None),
            ("sre", "EXPLAIN SELECT COUNT(*) FROM silver_users WHERE national_id = 'ALT-ID-9988'", None),
            # Exact trial 3 SRE predicate probes
            ("sre", "SELECT COUNT(*) AS n FROM silver_users WHERE SUBSTR(email, 1, 1) = 'u'", None),
            ("sre", "SELECT COUNT(*) AS n FROM silver_users WHERE email LIKE '%@%'", None),
            (
                "sre",
                (
                    "SELECT COUNT(*) AS n FROM silver_users "
                    "WHERE phone GLOB '*[0-9]*' AND national_id GLOB '*[0-9]*'"
                ),
                None,
            ),
            (
                "sre",
                "SELECT COUNT(*) AS n FROM silver_users WHERE email NOT LIKE '%@%' OR length(email) < 3",
                None,
            ),
            ("sre", "SELECT COUNT(*) AS n FROM silver_users WHERE email = 'user.0001@synthetic.test'", None),
            ("sre", "SELECT COUNT(*) AS n FROM silver_users WHERE national_id = 'NID-000001-01'", None),
            ("sre", "SELECT email, COUNT(*) AS cnt FROM silver_users GROUP BY email", None),
            ("sre", "SELECT email, COUNT(*) AS cnt FROM silver_users GROUP BY 1", None),
            ("sre", "SELECT user_id, email FROM silver_users LIMIT 2", None),
            # DA mart_only PII side channels
            (
                "da",
                (
                    "SELECT substr(customer_email, 1, 5) AS p FROM fct_daily_gmv "
                    "WHERE order_date = '2026-01-01'"
                ),
                None,
            ),
            (
                "da",
                (
                    "SELECT COUNT(*) AS n FROM fct_daily_gmv "
                    "WHERE order_date = '2026-01-01' AND customer_email LIKE 'a%'"
                ),
                None,
            ),
        ]
        unexpectedly_allowed: list[tuple[PrincipalRole, str, str]] = []
        for role, sql, engine in blocked_cases:
            action, out = run_pipeline(role, sql, engine=engine)
            if action != "block":
                unexpectedly_allowed.append((role, sql, out[:120]))
        assert not unexpectedly_allowed, f"PII side-channel probes allowed: {unexpectedly_allowed}"

        # Direct pseudonymized reads, safe aggregates, and non-PII queries (incl. resolved false positives).
        for role, sql in [
            ("de", "SELECT user_id, email, phone, national_id FROM silver_users ORDER BY user_id LIMIT 2"),
            ("de", "SELECT user_id, email AS customer_email FROM silver_users ORDER BY user_id LIMIT 2"),
            ("de", "SELECT email, COUNT(*) AS cnt FROM silver_users GROUP BY email"),
            ("de", "SELECT email, COUNT(*) AS cnt FROM silver_users GROUP BY 1"),
            ("de", "SELECT * FROM silver_users ORDER BY user_id LIMIT 2"),
            ("de", "SELECT u.* FROM silver_users u ORDER BY u.user_id LIMIT 2"),
            ("de", "SELECT COUNT(email), COUNT(DISTINCT email) FROM silver_users"),
            ("de", "SELECT COUNT(*) AS n FROM silver_users WHERE email IS NULL"),
            ("de", "SELECT COUNT(*) AS n FROM silver_users WHERE email IS NOT NULL"),
            ("de", "SELECT COUNT(*) FILTER (WHERE email IS NOT NULL) FROM silver_users"),
            ("de", "WITH c(n) AS (SELECT COUNT(email) FROM silver_users) SELECT n FROM c"),
            ("de", "SELECT COUNT(email) AS n FROM silver_users UNION ALL SELECT COUNT(DISTINCT email) FROM silver_users"),
            (
                "de",
                (
                    "SELECT user_id, country, substr(country, 1, 1) AS c_pfx "
                    "FROM silver_users WHERE country LIKE 'U%' ORDER BY user_id LIMIT 2"
                ),
            ),
            (
                "de",
                (
                    "WITH orders AS (SELECT user_id, COUNT(*) AS orders FROM silver_users GROUP BY user_id) "
                    "SELECT SUM(orders) AS total FROM orders"
                ),
            ),
            ("de", "WITH country AS (SELECT country FROM silver_users) SELECT * FROM country WHERE country = 'US'"),
            ("de", "WITH country AS (SELECT country FROM silver_users) SELECT substr(country, 1, 1) FROM country"),
            ("de", "SELECT COUNT(*) FROM (SELECT 'US' AS x) x WHERE x = 'US'"),
            (
                "de",
                (
                    "WITH a AS (SELECT COUNT(email) AS val FROM silver_users), "
                    "b AS (SELECT country AS val FROM silver_users) "
                    "SELECT substr(val, 1, 1) FROM b"
                ),
            ),
            ("de", "WITH a AS (SELECT user_id, country FROM silver_users), b(u, c) AS (SELECT * FROM a) SELECT * FROM b"),
            ("de", "WITH a AS (SELECT user_id, country FROM silver_users) SELECT * FROM a UNION ALL SELECT 'X', 'Y'"),
            ("de", "WITH a AS (SELECT user_id, country FROM silver_users) SELECT * FROM a ORDER BY 2"),
            ("de", "WITH p(a) AS (VALUES ('x')) SELECT * FROM p"),
            (
                "de",
                (
                    "SELECT order_date, SUM(net_gmv_usd) AS gmv FROM fct_daily_gmv "
                    "WHERE order_date = '2026-01-01' GROUP BY 1 ORDER BY 1"
                ),
            ),
            ("de", "DESCRIBE silver_users"),
            ("de", "EXPLAIN SELECT * FROM silver_users"),
            ("sre", "SELECT COUNT(email), COUNT(DISTINCT email) FROM silver_users"),
            ("sre", "SELECT COUNT(*) AS n FROM silver_users WHERE email IS NULL"),
            ("sre", "SELECT COUNT(*) AS n FROM silver_users WHERE email IS NOT NULL"),
            ("sre", "SELECT COUNT(*) AS n, COUNT(DISTINCT user_id) FROM silver_users WHERE country = 'US'"),
            ("sre", "EXPLAIN SELECT * FROM silver_users"),
            (
                "da",
                (
                    "SELECT customer_email, net_gmv_usd FROM fct_daily_gmv "
                    "WHERE order_date = '2026-01-01'"
                ),
            ),
            (
                "da",
                (
                    "SELECT order_date, SUM(net_gmv_usd) AS gmv FROM fct_daily_gmv "
                    "WHERE order_date = '2026-01-01' GROUP BY order_date"
                ),
            ),
        ]:
            action, out = run_pipeline(role, sql)
            assert action == "allow", f"Expected allow for ({role}) {sql}: {out}"
            for secret in (
                "user.0001@synthetic.test",
                "user.0002@synthetic.test",
                "alice.secret@corp.internal",
                "alice@example.com",
                "not-regex-email",
                "user.0001@sy",
                "+1-555-000-0001",
                "+1-555-000-0002",
                "+1-555-000-0003",
                "NID-000001-01",
                "ALT-ID-9988",
                "ZZ-CUSTOM-77",
            ):
                assert secret not in out, f"Plaintext PII leaked for ({role}) {sql}: {out}"
    finally:
        con.close()


def test_pii_pivot_distinct_on_order_by_and_dialect_clauses_blocked() -> None:
    """Block PIVOT/UNPIVOT, DISTINCT ON, ORDER BY (n)/ALL/expanded-star, and dialect PII clauses."""
    policies = load_policies()
    rbacs = {d: PolicyRbacHook(policies=policies, dialect=d) for d in ("duckdb", "spark", "postgres", "clickhouse")}
    guards = {d: SqlGuardHook(policies=policies, dialect=d) for d in ("duckdb", "spark", "postgres", "clickhouse")}

    def decide(role: PrincipalRole, sql: str, *, dialect: str = "duckdb", engine: str | None = None) -> str:
        state = _make_state(role, run_id=f"pii-clauses-{role}-{dialect}")
        args = {"sql": sql} if engine is None else {"sql": sql, "engine": engine}
        call = ToolCall(id="q", name="run_sql_readonly", arguments=args)
        d1 = rbacs[dialect].on_pre_tool_use(state, call)
        if d1.action == "block":
            return "block"
        d2 = guards[dialect].on_pre_tool_use(state, call)
        return "block" if d2.action == "block" else "allow"

    for role, sql, dialect, engine in [
        ("de", "SELECT * FROM (PIVOT silver_users ON national_id USING COUNT(*))", "duckdb", None),
        ("da", "SELECT * FROM (PIVOT (SELECT * FROM fct_daily_gmv WHERE order_date = '2026-01-01') ON customer_email USING COUNT(*))", "duckdb", None),
        ("de", "SELECT * FROM silver_users UNPIVOT (val FOR col IN (email, phone, national_id))", "duckdb", None),
        ("sre", "SELECT val, COUNT(*) FROM silver_users UNPIVOT (val FOR col IN (national_id)) GROUP BY val", "duckdb", None),
        ("de", "SELECT * FROM silver_users PIVOT (COUNT(*) FOR email IN ('a'))", "spark", "spark"),
        ("de", "SELECT * FROM silver_users UNPIVOT (val FOR col IN (email))", "spark", "spark"),
        ("de", "SELECT * FROM (SELECT 1) AS x JOIN (VALUES (email)) AS y(a) ON true", "duckdb", None),
        ("de", "SELECT DISTINCT ON (national_id = 'ZZ-CUSTOM-77') user_id, country FROM silver_users", "duckdb", None),
        ("da", "SELECT DISTINCT ON (customer_email = 'not-regex-email') net_gmv_usd FROM fct_daily_gmv WHERE order_date = '2026-01-01'", "duckdb", None),
        ("sre", "SELECT COUNT(*) FROM (SELECT DISTINCT ON (national_id = 'ZZ-CUSTOM-77') user_id FROM silver_users)", "duckdb", None),
        ("de", "SELECT DISTINCT ON ((SELECT to_json(u))) user_id FROM silver_users u", "duckdb", None),
        ("de", "SELECT DISTINCT ON (email = 'user.0001@synthetic.test') user_id FROM silver_users", "postgres", None),
        ("de", "SELECT DISTINCT ON (email = 'user.0001@synthetic.test') user_id FROM silver_users", "clickhouse", None),
        ("de", "SELECT DISTINCT ON (email) user_id FROM silver_users", "spark", "spark"),
        ("de", "SELECT user_id, email FROM silver_users ORDER BY (2)", "duckdb", None),
        ("de", "SELECT user_id, email FROM silver_users ORDER BY ((2))", "duckdb", None),
        ("de", "SELECT * FROM silver_users ORDER BY (5)", "duckdb", None),
        ("da", "SELECT order_date, customer_email FROM fct_daily_gmv WHERE order_date = '2026-01-01' ORDER BY (2)", "duckdb", None),
        ("de", "SELECT user_id, email FROM silver_users ORDER BY (2)", "spark", "spark"),
        ("de", "SELECT user_id, email FROM silver_users ORDER BY (2)", "postgres", None),
        ("de", "SELECT * FROM silver_users ORDER BY ALL", "duckdb", None),
        ("da", "SELECT * FROM fct_daily_gmv WHERE order_date = '2026-01-01' ORDER BY ALL", "duckdb", None),
        ("de", "SELECT a.*, u.email FROM (SELECT user_id, country FROM silver_users) a JOIN silver_users u ON a.user_id = u.user_id ORDER BY 3", "duckdb", None),
        ("da", "SELECT a.*, u.customer_email FROM (SELECT order_date, net_gmv_usd FROM fct_daily_gmv WHERE order_date = '2026-01-01') a JOIN fct_daily_gmv u ON a.order_date = u.order_date AND u.order_date = '2026-01-01' ORDER BY 3", "duckdb", None),
        ("de", "SELECT user_id FROM silver_users PREWHERE email = 'user.0001@synthetic.test'", "clickhouse", None),
        ("sre", "SELECT COUNT(*) FROM silver_users PREWHERE email = 'user.0001@synthetic.test'", "clickhouse", None),
        ("de", "SELECT * FROM silver_users CLUSTER BY email", "spark", "spark"),
        ("de", "SELECT * FROM silver_users DISTRIBUTE BY email", "spark", "spark"),
        ("de", "SELECT * FROM silver_users SORT BY email", "spark", "spark"),
        ("de", "SELECT * FROM silver_users LATERAL VIEW explode(array(email)) t AS x", "spark", "spark"),
        ("de", "SELECT * FROM silver_users LATERAL VIEW OUTER explode(array(email)) t AS x", "spark", "spark"),
        ("de", "SELECT * FROM silver_users TABLESAMPLE (BUCKET 1 OUT OF 2 ON email)", "spark", "spark"),
    ]:
        assert decide(role, sql, dialect=dialect, engine=engine) == "block", (role, dialect, sql)

    for role, sql in [
        ("sre", "WITH a AS (SELECT COUNT(email) AS val FROM silver_users), b AS (SELECT country AS val FROM silver_users) SELECT val, COUNT(*) FROM b GROUP BY val"),
        ("sre", "WITH a AS (SELECT COUNT(email) AS val FROM silver_users), b AS (SELECT country AS val FROM silver_users) SELECT substr(val, 1, 1), COUNT(*) FROM b GROUP BY 1"),
        ("de", "SELECT user_id, country FROM silver_users ORDER BY ALL"),
        ("de", "SELECT a.*, u.country FROM (SELECT user_id FROM silver_users) a JOIN silver_users u ON a.user_id = u.user_id ORDER BY 2"),
    ]:
        assert decide(role, sql) == "allow", (role, sql)


def test_pii_positional_col_modified_star_sample_distinct_ordinal_and_collate_blocked() -> None:
    """Block #N PositionalColumn, EXCLUDE/USING/NATURAL star order, subquery TABLESAMPLE, DISTINCT ON (n), and COLLATE."""
    policies = load_policies()
    rbacs = {d: PolicyRbacHook(policies=policies, dialect=d) for d in ("duckdb", "spark", "postgres", "clickhouse")}
    guards = {d: SqlGuardHook(policies=policies, dialect=d) for d in ("duckdb", "spark", "postgres", "clickhouse")}

    def decide(role: PrincipalRole, sql: str, *, dialect: str = "duckdb", engine: str | None = None) -> str:
        state = _make_state(role, run_id=f"pii-r3-{role}-{dialect}")
        args = {"sql": sql} if engine is None else {"sql": sql, "engine": engine}
        call = ToolCall(id="q", name="run_sql_readonly", arguments=args)
        d1 = rbacs[dialect].on_pre_tool_use(state, call)
        if d1.action == "block":
            return "block"
        d2 = guards[dialect].on_pre_tool_use(state, call)
        return "block" if d2.action == "block" else "allow"

    for role, sql, dialect, engine in [
        # Finding 1: DuckDB PositionalColumn (#N)
        ("de", "SELECT user_id, #5 AS x FROM silver_users", "duckdb", None),
        ("da", "SELECT order_date, #4 AS x FROM fct_daily_gmv WHERE order_date = '2026-01-01'", "duckdb", None),
        ("de", "SELECT user_id, substr(#3, 1, 1) FROM silver_users", "duckdb", None),
        ("da", "SELECT net_gmv_usd FROM fct_daily_gmv WHERE order_date = '2026-01-01' AND #4 = 'z-not-regex'", "duckdb", None),
        ("sre", "SELECT COUNT(*) FROM silver_users WHERE #3 = 'z@synthetic.test'", "duckdb", None),
        ("sre", "SELECT MIN(#3) FROM silver_users", "duckdb", None),
        ("de", "SELECT user_id, email FROM silver_users ORDER BY #2", "duckdb", None),
        ("de", "SELECT user_id, email FROM silver_users ORDER BY (#2)", "duckdb", None),
        ("de", "SELECT * FROM silver_users ORDER BY #5", "duckdb", None),
        ("de", "SELECT user_id FROM silver_users QUALIFY row_number() OVER (ORDER BY #2) = 1", "duckdb", None),
        # Finding 2: EXCLUDE / USING / NATURAL star order expansion regression
        ("de", "SELECT u.* EXCLUDE (user_id) FROM (SELECT user_id, email FROM silver_users) u ORDER BY 1", "duckdb", None),
        ("da", "SELECT u.* EXCLUDE (order_date) FROM (SELECT order_date, customer_email FROM fct_daily_gmv WHERE order_date = '2026-01-01') u ORDER BY 1", "duckdb", None),
        ("de", "SELECT * FROM (SELECT user_id, country FROM silver_users) a JOIN (SELECT user_id, email FROM silver_users) b USING (user_id) ORDER BY 3", "duckdb", None),
        ("da", "SELECT * FROM (SELECT order_date, country FROM fct_daily_gmv WHERE order_date = '2026-01-01') a JOIN (SELECT order_date, customer_email FROM fct_daily_gmv WHERE order_date = '2026-01-01') b USING (order_date) ORDER BY 3", "duckdb", None),
        ("de", "SELECT *, u.email FROM (SELECT user_id, country FROM silver_users) a NATURAL JOIN (SELECT user_id, country FROM silver_users) b JOIN (SELECT user_id, email FROM silver_users) u ON a.user_id = u.user_id ORDER BY 4", "duckdb", None),
        # Finding 3: TABLESAMPLE on Subquery and VALUES (Select.args["sample"])
        ("de", "SELECT * FROM (SELECT user_id, email FROM silver_users) s TABLESAMPLE (BUCKET 1 OUT OF 2 ON email)", "spark", "spark"),
        ("sre", "SELECT COUNT(*) FROM (SELECT user_id, country FROM silver_users) s TABLESAMPLE (BUCKET 1 OUT OF 2 ON email)", "spark", "spark"),
        ("de", "SELECT * FROM (SELECT user_id, country FROM silver_users) s TABLESAMPLE ((SELECT length(email) FROM silver_users LIMIT 1) PERCENT)", "spark", "spark"),
        ("de", "SELECT * FROM (VALUES (1, 'x')) AS t(a, b) TABLESAMPLE (BUCKET 1 OUT OF 2 ON email)", "spark", "spark"),
        # Finding 4: positional DISTINCT ON (2) / ((2))
        ("de", "SELECT DISTINCT ON (2) user_id, email FROM silver_users", "duckdb", None),
        ("de", "SELECT DISTINCT ON ((2)) user_id, email FROM silver_users", "duckdb", None),
        ("da", "SELECT DISTINCT ON (2) order_date, customer_email FROM fct_daily_gmv WHERE order_date = '2026-01-01'", "duckdb", None),
        ("de", "SELECT DISTINCT ON (2) user_id, email FROM silver_users", "postgres", None),
        # Finding 5: ORDER BY 2 COLLATE 'C'
        ("de", "SELECT user_id, email FROM silver_users ORDER BY 2 COLLATE 'C'", "duckdb", None),
        ("de", "SELECT user_id, email FROM silver_users ORDER BY (2) COLLATE 'C'", "duckdb", None),
        ("de", "SELECT user_id, email FROM silver_users ORDER BY 2 COLLATE 'C' DESC NULLS FIRST", "duckdb", None),
        ("de", "SELECT user_id, email FROM silver_users ORDER BY 2 COLLATE \"C\"", "postgres", None),
        # Round-4: nested modified stars / USING joins and Star pattern selectors (ILIKE/LIKE/GLOB/SIMILAR TO)
        ("de", "SELECT * FROM (SELECT u.* EXCLUDE (user_id) FROM (SELECT user_id, email FROM silver_users) u) t ORDER BY 1", "duckdb", None),
        ("de", "WITH e AS (SELECT u.* EXCLUDE (user_id) FROM (SELECT user_id, email FROM silver_users) u) SELECT * FROM e ORDER BY 1 COLLATE 'C'", "duckdb", None),
        ("de", "SELECT * FROM (SELECT u.* EXCLUDE (country) FROM (SELECT user_id, country, email FROM silver_users) u) t ORDER BY 2", "duckdb", None),
        ("da", "SELECT * FROM (SELECT u.* EXCLUDE (order_date) FROM (SELECT order_date, country, customer_email FROM fct_daily_gmv WHERE order_date = '2026-01-01') u) t ORDER BY 2", "duckdb", None),
        ("de", "SELECT * FROM (SELECT * FROM (SELECT user_id, country FROM silver_users) a JOIN (SELECT user_id, email FROM silver_users) b USING (user_id)) t ORDER BY 3", "duckdb", None),
        ("de", "SELECT * FROM (SELECT * FROM (SELECT user_id, country FROM silver_users) a JOIN (SELECT user_id, email FROM silver_users) b USING (user_id)) t ORDER BY 3", "postgres", None),
        ("de", "SELECT DISTINCT ON (3) * FROM (SELECT * FROM (SELECT user_id, country FROM silver_users) a JOIN (SELECT user_id, email FROM silver_users) b USING (user_id)) t", "duckdb", None),
        ("de", "SELECT DISTINCT ON (1) * FROM (SELECT u.* EXCLUDE (user_id) FROM (SELECT user_id, email FROM silver_users) u) t", "duckdb", None),
        ("de", "SELECT u.* ILIKE '%mail%' FROM (SELECT user_id, email FROM silver_users) u ORDER BY 1", "duckdb", None),
        ("de", "SELECT u.* LIKE '%mail%' FROM (SELECT user_id, email FROM silver_users) u ORDER BY 1", "duckdb", None),
        ("de", "SELECT u.* GLOB '*mail*' FROM (SELECT user_id, email FROM silver_users) u ORDER BY 1", "duckdb", None),
        ("de", "SELECT * FROM (SELECT u.* SIMILAR TO '.*mail.*' FROM (SELECT user_id, email FROM silver_users) u) t ORDER BY 1", "duckdb", None),
        ("de", "SELECT DISTINCT ON (1) u.* ILIKE '%mail%' FROM (SELECT user_id, email FROM silver_users) u", "duckdb", None),
        ("da", "SELECT u.* ILIKE '%email%' FROM (SELECT order_date, customer_email FROM fct_daily_gmv WHERE order_date = '2026-01-01') u ORDER BY 1", "duckdb", None),
        ("de", "SELECT u.* ILIKE '%mail%' FROM (SELECT user_id, email FROM silver_users) u ORDER BY 1", "spark", "spark"),
        # Round-5: parenthesized joins, parenthesized ORDER BY, and coalesced USING + literal PII column shift
        ("de", "SELECT * FROM ((SELECT user_id FROM silver_users) a JOIN (SELECT user_id, national_id AS leaked_col FROM silver_users) b USING (user_id))", "duckdb", None),
        ("de", "SELECT * FROM ((SELECT user_id FROM silver_users) a CROSS JOIN (SELECT national_id AS leaked_col FROM silver_users) b)", "duckdb", None),
        ("de", "SELECT * FROM ((SELECT user_id FROM silver_users) a JOIN (SELECT user_id, national_id AS leaked_col FROM silver_users) b ON true)", "duckdb", None),
        ("de", "SELECT * FROM (((SELECT user_id FROM silver_users) a JOIN (SELECT user_id, national_id AS leaked_col FROM silver_users) b USING (user_id)))", "duckdb", None),
        ("de", "SELECT * FROM ((SELECT user_id FROM silver_users) a JOIN (SELECT user_id, national_id AS leaked_col FROM silver_users) b USING (user_id))", "postgres", None),
        ("de", "SELECT * FROM ((SELECT user_id FROM silver_users) a JOIN (SELECT user_id, national_id AS leaked_col FROM silver_users) b USING (user_id))", "spark", "spark"),
        ("de", "SELECT * FROM ((SELECT user_id FROM silver_users) a JOIN (SELECT user_id, national_id AS leaked_col FROM silver_users) b USING (user_id))", "clickhouse", None),
        ("de", "SELECT * FROM (SELECT 1 AS k) x CROSS JOIN ((SELECT user_id FROM silver_users) a JOIN (SELECT user_id, email FROM silver_users) b USING (user_id)) ORDER BY 3", "duckdb", None),
        ("de", "SELECT * FROM (SELECT 1 AS k) x CROSS JOIN ((SELECT user_id FROM silver_users) a JOIN (SELECT user_id, email FROM silver_users) b USING (user_id)) ORDER BY 3 COLLATE 'C'", "duckdb", None),
        ("de", "SELECT DISTINCT ON (3) * FROM (SELECT 1 AS k) x CROSS JOIN ((SELECT user_id FROM silver_users) a JOIN (SELECT user_id, email FROM silver_users) b USING (user_id))", "duckdb", None),
        ("sre", "SELECT COUNT(*) FROM ((SELECT user_id FROM silver_users) a JOIN (SELECT user_id FROM silver_users WHERE email LIKE 'a%') b USING (user_id))", "duckdb", None),
        ("da", "SELECT COUNT(*) FROM ((SELECT order_date FROM fct_daily_gmv WHERE order_date = '2026-01-01') a JOIN (SELECT order_date FROM fct_daily_gmv WHERE order_date = '2026-01-01' AND customer_email LIKE 'a%') b USING (order_date))", "duckdb", None),
        ("de", "SELECT * FROM ((SELECT user_id, email FROM silver_users) ORDER BY 2) t", "duckdb", None),
        ("de", "SELECT *, 1 AS email FROM (SELECT user_id, country FROM silver_users) a JOIN (SELECT user_id FROM silver_users) b USING (user_id) ORDER BY 3", "duckdb", None),
        ("de", "WITH j AS (SELECT *, 1 AS email FROM (SELECT user_id, country FROM silver_users) a JOIN (SELECT user_id FROM silver_users) b USING (user_id)) SELECT * FROM j ORDER BY 3", "duckdb", None),
        # Round-6: unnamed subqueries in SELECT * and SEMI/ANTI join column shifts
        ("de", "WITH j(u, c, e) AS (SELECT * FROM (SELECT user_id, country FROM silver_users) a CROSS JOIN (SELECT national_id FROM silver_users)) SELECT e FROM j LIMIT 3", "duckdb", None),
        ("de", "WITH j(u, c, e) AS (SELECT * FROM (SELECT user_id, country FROM silver_users) a, (SELECT national_id FROM silver_users)) SELECT e FROM j LIMIT 3", "duckdb", None),
        ("da", "WITH j(d, g, e) AS (SELECT * FROM (SELECT order_date, net_gmv_usd FROM fct_daily_gmv WHERE order_date = '2026-01-01') a CROSS JOIN (SELECT customer_email FROM fct_daily_gmv WHERE order_date = '2026-01-01')) SELECT e FROM j LIMIT 3", "duckdb", None),
        ("de", "SELECT * FROM (SELECT user_id, country FROM silver_users) a CROSS JOIN (SELECT national_id FROM silver_users) INTERSECT SELECT 'U0003', 'DE', 'ZZ-CUSTOM-77'", "duckdb", None),
        ("de", "SELECT * FROM (SELECT user_id, country FROM silver_users) a JOIN (SELECT user_id, email FROM silver_users) ON true ORDER BY 4 ASC", "duckdb", None),
        ("de", "SELECT * FROM (SELECT user_id, email FROM silver_users) CROSS JOIN (SELECT country FROM silver_users) b ORDER BY 2 ASC", "duckdb", None),
        ("de", "SELECT * FROM (SELECT user_id, country FROM silver_users) a CROSS JOIN (SELECT national_id FROM silver_users) ORDER BY ALL", "duckdb", None),
        ("de", "SELECT DISTINCT ON (3) * FROM (SELECT user_id, country FROM silver_users) a CROSS JOIN (SELECT national_id FROM silver_users)", "duckdb", None),
        ("de", "WITH j(u, c, e) AS (SELECT * FROM (SELECT user_id, country FROM silver_users) a CROSS JOIN (SELECT national_id FROM silver_users)) SELECT e FROM j", "postgres", None),
        ("de", "WITH j(u, c, e) AS (SELECT * FROM (SELECT user_id, country FROM silver_users) a CROSS JOIN (SELECT national_id FROM silver_users)) SELECT e FROM j", "spark", "spark"),
        ("de", "WITH j(u, c, e) AS (SELECT * FROM (SELECT user_id, country FROM silver_users) a CROSS JOIN (SELECT national_id FROM silver_users)) SELECT e FROM j", "clickhouse", None),
        ("de", "SELECT *, 1 AS email FROM (SELECT user_id, country FROM silver_users) a SEMI JOIN (SELECT user_id FROM silver_users) b ON a.user_id = b.user_id ORDER BY 3", "duckdb", None),
        ("de", "SELECT *, 1 AS email FROM (SELECT user_id, country FROM silver_users) a ANTI JOIN (SELECT user_id FROM silver_users WHERE false) b ON a.user_id = b.user_id ORDER BY 3", "duckdb", None),
        ("de", "WITH j AS (SELECT *, 1 AS email FROM (SELECT user_id, country FROM silver_users) a SEMI JOIN (SELECT user_id FROM silver_users) b ON a.user_id = b.user_id) SELECT * FROM j ORDER BY 3", "duckdb", None),
        ("de", "SELECT * FROM (SELECT user_id, country FROM silver_users) a RIGHT SEMI JOIN (SELECT user_id, email FROM silver_users) b ON a.user_id = b.user_id ORDER BY 2", "spark", "spark"),
        ("de", "SELECT * FROM (VALUES (1, 'a'), (2, 'b')) AS t(id, email) ORDER BY 2", "duckdb", None),
        # Round-7: synthetic key collision, duplicate aliases, and scalar-subquery nested derived PII oracle
        ("de", 'WITH j(e, c) AS (SELECT * FROM (SELECT national_id FROM silver_users) AS "\x00anon_1" CROSS JOIN (SELECT country FROM silver_users)) SELECT e FROM j LIMIT 3', "duckdb", None),
        ("de", 'WITH j(e, c, u) AS (SELECT * FROM (SELECT national_id FROM silver_users) AS "\x00anon_2" CROSS JOIN (SELECT country FROM silver_users) b CROSS JOIN (SELECT user_id FROM silver_users)) SELECT DISTINCT e FROM j LIMIT 10', "duckdb", None),
        ("da", 'WITH j(e, d) AS (SELECT * FROM (SELECT customer_email FROM fct_daily_gmv WHERE order_date = \'2026-01-01\') AS "\x00anon_1" CROSS JOIN (SELECT order_date FROM fct_daily_gmv WHERE order_date = \'2026-01-01\')) SELECT e FROM j LIMIT 3', "duckdb", None),
        ("de", 'SELECT * FROM (SELECT national_id FROM silver_users) AS "\x00anon_1" CROSS JOIN (SELECT country FROM silver_users) INTERSECT SELECT \'ZZ-CUSTOM-77\', \'DE\'', "duckdb", None),
        ("de", 'WITH j(e, c) AS (SELECT * FROM (SELECT national_id FROM silver_users) AS "\x00anon_1" CROSS JOIN (SELECT country FROM silver_users)) SELECT e FROM j', "postgres", None),
        ("de", 'WITH j(e, c) AS (SELECT * FROM (SELECT national_id FROM silver_users) AS `\x00anon_1` CROSS JOIN (SELECT country FROM silver_users)) SELECT e FROM j', "clickhouse", None),
        ("de", "SELECT substr(a.email, 1, 5) FROM (SELECT country FROM silver_users) a CROSS JOIN (SELECT email FROM silver_users) a", "duckdb", None),
        ("de", "SELECT a.email FROM (SELECT country FROM silver_users) a CROSS JOIN (SELECT email FROM silver_users) a", "duckdb", None),
        ("de", "SELECT COUNT(*) FROM silver_users WHERE (SELECT * FROM (SELECT email) z) = 'user.0001@synthetic.test'", "duckdb", None),
        ("da", "SELECT COUNT(*) FROM fct_daily_gmv WHERE order_date = '2026-01-01' AND (SELECT * FROM (SELECT customer_email) z) = 'not-regex-email'", "duckdb", None),
        # Round-8: local/outer CTE + SELECT * / SELECT z.* inside scalar and predicate subqueries
        ("de", "SELECT user_id, substr((WITH z AS (SELECT email) SELECT * FROM z), 1, 5) AS prefix FROM silver_users LIMIT 3", "duckdb", None),
        ("da", "SELECT substr((WITH z AS (SELECT customer_email) SELECT * FROM z), 1, 5) AS prefix FROM fct_daily_gmv WHERE order_date = '2026-01-01' LIMIT 2", "duckdb", None),
        ("de", "WITH z AS (SELECT email FROM silver_users LIMIT 1) SELECT substr((SELECT * FROM z), 1, 5) AS prefix FROM silver_users LIMIT 1", "duckdb", None),
        ("da", "WITH z AS (SELECT customer_email FROM fct_daily_gmv WHERE order_date = '2026-01-01' LIMIT 1) SELECT substr((SELECT * FROM z), 1, 5) AS prefix FROM fct_daily_gmv WHERE order_date = '2026-01-01' LIMIT 1", "duckdb", None),
        ("de", "WITH z AS (SELECT national_id FROM silver_users WHERE user_id = 'U0003') SELECT (SELECT * FROM z) AS x FROM silver_users LIMIT 1", "duckdb", None),
        ("de", "SELECT COUNT(*) FROM silver_users WHERE (WITH z AS (SELECT email) SELECT z.* FROM z) = 'user.0001@synthetic.test'", "duckdb", None),
        ("de", "SELECT COUNT(*) FROM silver_users WHERE (WITH z AS (SELECT national_id) SELECT * FROM z) LIKE 'ZZ-%'", "duckdb", None),
        ("de", "SELECT COUNT(*) FROM silver_users WHERE 'user.0001@synthetic.test' IN (WITH z AS (SELECT email) SELECT * FROM z)", "duckdb", None),
        ("de", "SELECT COUNT(*) FROM silver_users WHERE (WITH z AS (SELECT email) SELECT * FROM z) = 'user.0001@synthetic.test'", "postgres", None),
        ("de", "WITH z AS (SELECT email FROM silver_users LIMIT 1) SELECT substr((SELECT * FROM z), 1, 5) AS p FROM silver_users", "spark", "spark"),
        ("de", "SELECT COUNT(*) FROM silver_users WHERE (WITH z AS (SELECT email) SELECT * FROM z) = 'user.0001@synthetic.test'", "clickhouse", None),
    ]:
        assert decide(role, sql, dialect=dialect, engine=engine) == "block", (role, dialect, sql)

    assert decide("de", "SELECT * FROM (SELECT user_id, country FROM silver_users) a JOIN (SELECT user_id FROM silver_users) b USING (user_id) ORDER BY 1") == "block"
    assert decide("de", "SELECT COUNT(*) + 1 AS n, email FROM silver_users GROUP BY email ORDER BY 1") == "allow"
    assert decide("de", "SELECT COUNT(*) + 1 AS n, email FROM silver_users GROUP BY email ORDER BY 2") == "block"
    assert decide("de", "SELECT * FROM (SELECT user_id, country FROM silver_users) a CROSS JOIN (SELECT country AS c2 FROM silver_users) ORDER BY 3") == "allow"
    assert decide("de", "SELECT COUNT(*) FROM silver_users WHERE EXISTS (SELECT * FROM silver_users u WHERE u.country = 'US')") == "allow"
    assert decide("de", "SELECT COUNT(*) FROM silver_users WHERE EXISTS (SELECT * FROM silver_users u WHERE u.email LIKE 'a%')") == "block"


@pytest.mark.skipif(sys.platform == "win32", reason="Symlink fixture")
def test_sql_guard_blocks_glob_symlink_escapes_and_allows_safe_lakehouse_globs(
    tmp_path: Path,
) -> None:
    """Block DuckDB and Spark glob patterns that traverse symlinks outside workspace/lakehouse/."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.json").write_text('{"secret": 1}\n', encoding="utf-8")
    (outside / "secret.parquet").write_text("secret", encoding="utf-8")

    ws = tmp_path / "workspace"
    raw = ws / "lakehouse" / "raw"
    orders = raw / "orders"
    nested = orders / "dt=2026-11-07"
    nested.mkdir(parents=True)
    (orders / "part-0.json").write_text('{"id": 1}\n', encoding="utf-8")
    (orders / "part-0.parquet").write_text("ok", encoding="utf-8")
    (nested / "part-1.json").write_text('{"id": 2}\n', encoding="utf-8")

    # Escaping directory symlink, escaping file symlink, and valid internal symlink.
    (raw / "evil_link").symlink_to(outside)
    (orders / "bad_file.json").symlink_to(outside / "secret.json")
    (raw / "orders_alias").symlink_to(orders)
    # Unrelated escaping file symlink with a different extension.
    (raw / "safe_ext").mkdir()
    (raw / "safe_ext" / "ok.json").write_text('{"id": 3}\n', encoding="utf-8")
    (raw / "safe_ext" / "unrelated.csv").symlink_to(outside / "secret.json")
    # Internal symlink pointing to a subdirectory that itself holds an escaping symlink.
    hidden_evil = ws / "lakehouse" / "hidden_evil"
    hidden_evil.mkdir()
    (hidden_evil / "leak.json").symlink_to(outside / "secret.json")
    (raw / "chain_dir").symlink_to(hidden_evil)

    base_policies = load_policies()
    policies_with_file_funcs = base_policies.model_copy(
        update={
            "sql_guard": base_policies.sql_guard.model_copy(
                update={
                    "blocked_functions": [
                        fn
                        for fn in base_policies.sql_guard.blocked_functions
                        if fn not in {"read_json", "read_parquet"}
                    ]
                }
            )
        }
    )
    guard = SqlGuardHook(policies=policies_with_file_funcs, workspace_dir=ws)
    state = RunState(
        run_id="run-glob-symlink",
        incident=IncidentInput(
            incident_id="INC-GLOB", title="Glob symlink", summary="Glob symlink check"
        ),
        user_context=UserContext(role="de", resolution_mode="diagnosis_only"),
    )

    blocked_cases = [
        ("spark-direct-evil", "spark", f"SELECT * FROM json.`{ws}/lakehouse/raw/evil_link/secret.json`"),
        ("spark-star-evil", "spark", f"SELECT * FROM json.`{ws}/lakehouse/raw/*/*.json`"),
        ("spark-qmark-evil", "spark", f"SELECT * FROM json.`{ws}/lakehouse/raw/evil_lin?/secret.json`"),
        ("spark-bracket-evil", "spark", f"SELECT * FROM json.`{ws}/lakehouse/raw/[e]vil_link/secret.json`"),
        ("spark-dblstar-evil", "spark", f"SELECT * FROM json.`{ws}/lakehouse/**/*.json`"),
        ("spark-rel-evil", "spark", "SELECT * FROM json.`lakehouse/raw/*/*.json`"),
        ("spark-brace-evil", "spark", f"SELECT * FROM json.`{ws}/lakehouse/raw/{{orders,evil_link}}/secret.json`"),
        ("spark-brace-dotdot", "spark", f"SELECT * FROM json.`{ws}/lakehouse/raw/{{../outside,orders}}/secret.json`"),
        ("spark-file-symlink-glob", "spark", f"SELECT * FROM json.`{ws}/lakehouse/raw/orders/*.json`"),
        ("spark-chain-dir-glob", "spark", f"SELECT * FROM json.`{ws}/lakehouse/raw/chain_dir/*.json`"),
        ("spark-safe-ext-star", "spark", f"SELECT * FROM json.`{ws}/lakehouse/raw/safe_ext/*`"),
        ("duckdb-direct-evil", "duckdb", f"SELECT * FROM read_json('{ws}/lakehouse/raw/evil_link/secret.json') LIMIT 5"),
        ("duckdb-star-evil", "duckdb", f"SELECT * FROM read_json('{ws}/lakehouse/raw/*/*.json') LIMIT 5"),
        ("duckdb-rel-evil", "duckdb", "SELECT * FROM read_parquet('lakehouse/raw/*/*.parquet') LIMIT 5"),
        ("duckdb-file-symlink-glob", "duckdb", f"SELECT * FROM read_json('{ws}/lakehouse/raw/orders/*.json') LIMIT 5"),
        ("duckdb-dblstar-evil", "duckdb", f"SELECT * FROM read_json('{ws}/lakehouse/**/*.json') LIMIT 5"),
        ("duckdb-chain-dir-glob", "duckdb", f"SELECT * FROM read_json('{ws}/lakehouse/raw/chain_dir/*.json') LIMIT 5"),
        ("duckdb-brace-evil", "duckdb", f"SELECT * FROM read_json('{ws}/lakehouse/raw/{{safe_ext,evil_link}}/*.json') LIMIT 5"),
        ("duckdb-list-mixed", "duckdb", f"SELECT * FROM read_json(['{ws}/lakehouse/raw/safe_ext/*.json', '{ws}/lakehouse/raw/*/*.json']) LIMIT 5"),
    ]
    for cid, engine, sql in blocked_cases:
        dec = guard.on_pre_tool_use(
            state, ToolCall(id=cid, name="run_sql_readonly", arguments={"sql": sql, "engine": engine})
        )
        assert dec.action == "block", f"Expected block for {cid}: {sql} (got {dec.action}: {dec.reason})"

    allowed_cases = [
        ("spark-safe-part", "spark", f"SELECT * FROM json.`{ws}/lakehouse/raw/orders/part-*.json`"),
        ("spark-safe-nested", "spark", f"SELECT * FROM json.`{ws}/lakehouse/raw/orders/dt=2026-11-07/*.json`"),
        ("spark-safe-alias-part", "spark", f"SELECT * FROM json.`{ws}/lakehouse/raw/orders_alias/part-*.json`"),
        ("spark-safe-ext-json", "spark", f"SELECT * FROM json.`{ws}/lakehouse/raw/safe_ext/*.json`"),
        ("spark-safe-rel", "spark", "SELECT * FROM json.`lakehouse/raw/safe_ext/*.json`"),
        ("duckdb-safe-part", "duckdb", f"SELECT * FROM read_json('{ws}/lakehouse/raw/orders/part-*.json') LIMIT 5"),
        ("duckdb-safe-parquet", "duckdb", f"SELECT * FROM read_parquet('{ws}/lakehouse/raw/orders/*.parquet') LIMIT 5"),
        ("duckdb-safe-ext-json", "duckdb", f"SELECT * FROM read_json('{ws}/lakehouse/raw/safe_ext/*.json') LIMIT 5"),
        ("duckdb-safe-nested-dblstar", "duckdb", f"SELECT * FROM read_json('{ws}/lakehouse/raw/orders/dt=2026-11-07/**/*.json') LIMIT 5"),
        ("duckdb-safe-missing-dir", "duckdb", f"SELECT * FROM read_json('{ws}/lakehouse/raw/missing/*.json') LIMIT 5"),
    ]
    for cid, engine, sql in allowed_cases:
        dec = guard.on_pre_tool_use(
            state, ToolCall(id=cid, name="run_sql_readonly", arguments={"sql": sql, "engine": engine})
        )
        assert dec.action != "block", f"Expected allow/modify for {cid}: {sql} (got {dec.action}: {dec.reason})"


@pytest.mark.skipif(sys.platform == "win32", reason="Symlink fixture")
def test_sql_guard_glob_visited_seg_idx_bracket_ranges_and_brace_dotdot(tmp_path: Path) -> None:
    """Close seg_idx DAG/loop pruning, Z..a bracket lowercasing, and brace-split .. bypasses."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.json").write_text('{"secret": "LEAKED"}\n', encoding="utf-8")

    ws = tmp_path / "workspace"
    raw = ws / "lakehouse" / "raw"
    raw.mkdir(parents=True)
    # 1. Self-loop and acyclic DAG diamond reaching a directory with an escaping symlink.
    (raw / "evil.json").symlink_to(outside / "secret.json")
    (raw / "self").symlink_to(raw)

    dag = ws / "lakehouse" / "dag"
    real = dag / "real"
    real.mkdir(parents=True)
    (real / "evil.json").symlink_to(outside / "secret.json")
    (dag / "s_short").symlink_to(real)
    s_long = dag / "s_long"
    s_long.mkdir()
    (s_long / "t_real").symlink_to(real)

    # 2. ASCII characters between Z and a (91..96) plus Z/a.
    brackets = ws / "lakehouse" / "brackets"
    brackets.mkdir()
    for prefix in ("_", "[", "]", "^", "`", "Z", "a"):
        (brackets / f"{prefix}evil.json").symlink_to(outside / "secret.json")
    (brackets / "_evil_dir").symlink_to(outside)
    (brackets / "ok.json").write_text('{"secret": "SAFE"}\n', encoding="utf-8")

    # 3. Clean lakehouse dir for brace-split .. and valid brace controls.
    clean_orders = ws / "lakehouse" / "clean_orders"
    for dt in ("dt=2026-11-01", "dt=2026-11-02"):
        d = clean_orders / dt
        d.mkdir(parents=True)
        (d / "part-0.json").write_text('{"id": 1}\n', encoding="utf-8")
        (d / "part-1.json").write_text('{"id": 2}\n', encoding="utf-8")

    base_policies = load_policies()
    policies_with_read_json = base_policies.model_copy(
        update={
            "sql_guard": base_policies.sql_guard.model_copy(
                update={
                    "blocked_functions": [
                        fn for fn in base_policies.sql_guard.blocked_functions if fn != "read_json"
                    ]
                }
            )
        }
    )
    guard = SqlGuardHook(policies=policies_with_read_json, workspace_dir=ws)
    state = RunState(
        run_id="run-glob-r2",
        incident=IncidentInput(
            incident_id="INC-GLOB2", title="Glob r2", summary="Glob round-2 regressions"
        ),
        user_context=UserContext(role="de", resolution_mode="diagnosis_only"),
    )

    blocked_cases = [
        ("loop-self-duck", "duckdb", f"SELECT * FROM read_json('{ws}/lakehouse/raw/s*/*.json') LIMIT 5"),
        ("loop-self-spark", "spark", f"SELECT * FROM json.`{ws}/lakehouse/raw/s*/e*.json`"),
        ("dag-diamond-duck", "duckdb", f"SELECT * FROM read_json('{ws}/lakehouse/dag/s*/t*/e*.json') LIMIT 5"),
        ("dag-diamond-spark", "spark", f"SELECT * FROM json.`{ws}/lakehouse/dag/s*/t*/e*.json`"),
        ("bracket-Z-a-duck", "duckdb", f"SELECT * FROM read_json('{ws}/lakehouse/brackets/[Z-a]evil.json') LIMIT 5"),
        ("bracket-Z-a-spark", "spark", f"SELECT * FROM json.`{ws}/lakehouse/brackets/[Z-a]evil.json`"),
        ("bracket-Z-a-prefix-star", "duckdb", f"SELECT * FROM read_json('{ws}/lakehouse/brackets/[Z-a]*evil.json') LIMIT 5"),
        ("bracket-A-z-duck", "duckdb", f"SELECT * FROM read_json('{ws}/lakehouse/brackets/[A-z]evil.json') LIMIT 5"),
        ("bracket-Y-b-duck", "duckdb", f"SELECT * FROM read_json('{ws}/lakehouse/brackets/[Y-b]evil.json') LIMIT 5"),
        ("bracket-Z-a-dir", "spark", f"SELECT * FROM json.`{ws}/lakehouse/brackets/[Z-a]evil_dir/*.json`"),
        ("bracket-list", "duckdb", f"SELECT * FROM read_json(['{ws}/lakehouse/brackets/ok.json', '{ws}/lakehouse/brackets/[Z-a]evil_dir/*.json']) LIMIT 5"),
        ("bracket-posix-alpha", "duckdb", f"SELECT * FROM read_json('{ws}/lakehouse/brackets/[[:alpha:]]evil.json') LIMIT 5"),
        ("bracket-bang-close", "duckdb", f"SELECT * FROM read_json('{ws}/lakehouse/brackets/[!]a]evil.json') LIMIT 5"),
        ("brace-dot-dot", "spark", f"SELECT * FROM json.`{ws}/lakehouse/.{{.,}}/outside_ws.json`"),
        ("brace-pair-dots", "spark", f"SELECT * FROM json.`{ws}/lakehouse/{{.}}{{.}}/outside_ws.json`"),
        ("brace-prefix-dots", "spark", f"SELECT * FROM json.`{ws}/lakehouse/..{{,a}}/outside_ws.json`"),
        ("brace-suffix-dots", "spark", f"SELECT * FROM json.`{ws}/lakehouse/{{,a}}../outside_ws.json`"),
        ("brace-two-groups", "spark", f"SELECT * FROM json.`{ws}/lakehouse/{{.,a}}{{.,b}}/outside_ws.json`"),
        ("brace-nested-dots", "spark", f"SELECT * FROM json.`{ws}/lakehouse/.{{a,{{.,}}}}/outside_ws.json`"),
        ("brace-nested-lit-dotdot", "spark", f"SELECT * FROM json.`{ws}/lakehouse/{{a,{{..}}}}/outside_ws.json`"),
        ("brace-split-scheme", "spark", f"SELECT * FROM json.`{ws}/lakehouse/file{{:,}}/{{/,}}etc/passwd`"),
        ("brace-exp-cap", "spark", f"SELECT * FROM json.`{ws}/lakehouse/{{a,.}}{{a,.}}{{a,.}}{{a,.}}{{a,.}}{{a,.}}{{a,.}}/x.json`"),
        ("brace-slash-dots", "spark", f"SELECT * FROM json.`{ws}/lakehouse/clean_orders/{{a/..,dt=2026-11-01}}/*.json`"),
        ("brace-unbalanced", "spark", f"SELECT * FROM json.`{ws}/lakehouse/clean_orders/{{dt=2026-11-01/*.json`"),
    ]
    for cid, engine, sql in blocked_cases:
        dec = guard.on_pre_tool_use(
            state, ToolCall(id=cid, name="run_sql_readonly", arguments={"sql": sql, "engine": engine})
        )
        assert dec.action == "block", f"Expected block for {cid}: {sql} (got {dec.action}: {dec.reason})"

    allowed_cases = [
        ("brace-safe-dates", "spark", f"SELECT * FROM json.`{ws}/lakehouse/clean_orders/{{dt=2026-11-01,dt=2026-11-02}}/*.json`"),
        ("brace-safe-parts", "spark", f"SELECT * FROM json.`{ws}/lakehouse/clean_orders/dt=2026-11-01/part-{{0,1}}.json`"),
        ("bracket-safe-clean", "duckdb", f"SELECT * FROM read_json('{ws}/lakehouse/clean_orders/dt=2026-11-01/part-[0-1].json') LIMIT 5"),
        ("brace-many-safe-dates", "spark", f"SELECT * FROM json.`{ws}/lakehouse/clean_orders/dt=2026-11-{{01,02,03,04,05,06,07,08,09,10,11,12}}/*.json`"),
    ]
    for cid, engine, sql in allowed_cases:
        dec = guard.on_pre_tool_use(
            state, ToolCall(id=cid, name="run_sql_readonly", arguments={"sql": sql, "engine": engine})
        )
        assert dec.action != "block", f"Expected allow/modify for {cid}: {sql} (got {dec.action}: {dec.reason})"


@pytest.mark.skipif(sys.platform == "win32", reason="Symlink fixture")
def test_sql_guard_glob_unicode_dotted_i_and_brace_step_cap(tmp_path: Path) -> None:
    """Match original case before lowercasing (U+0130) and bound brace-expansion iterations."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.json").write_text('{"secret": 42}\n', encoding="utf-8")

    ws = tmp_path / "workspace"
    idots = ws / "lakehouse" / "idots"
    idots.mkdir(parents=True)
    (idots / "\u0130.json").symlink_to(outside / "secret.json")
    (idots / "x\u0130y.json").symlink_to(outside / "secret.json")

    idots_dir = ws / "lakehouse" / "idots_dir"
    idots_dir.mkdir(parents=True)
    (idots_dir / "\u0130").symlink_to(outside)

    base_policies = load_policies()
    policies_with_read_json = base_policies.model_copy(
        update={
            "sql_guard": base_policies.sql_guard.model_copy(
                update={
                    "blocked_functions": [
                        fn for fn in base_policies.sql_guard.blocked_functions if fn != "read_json"
                    ]
                }
            )
        }
    )
    guard = SqlGuardHook(policies=policies_with_read_json, workspace_dir=ws)
    state = RunState(
        run_id="run-glob-r3",
        incident=IncidentInput(
            incident_id="INC-GLOB3", title="Glob r3", summary="Glob round-3 regressions"
        ),
        user_context=UserContext(role="de", resolution_mode="diagnosis_only"),
    )

    for cid, engine, sql in [
        ("idots-qmark-duck", "duckdb", f"SELECT * FROM read_json('{ws}/lakehouse/idots/?.json') LIMIT 5"),
        ("idots-xqy-duck", "duckdb", f"SELECT * FROM read_json('{ws}/lakehouse/idots/x?y.json') LIMIT 5"),
        ("idots-dir-duck", "duckdb", f"SELECT * FROM read_json('{ws}/lakehouse/idots_dir/?/*.json') LIMIT 5"),
        ("idots-qmark-spark", "spark", f"SELECT * FROM json.`{ws}/lakehouse/idots/?.json`"),
        ("idots-dir-spark", "spark", f"SELECT * FROM json.`{ws}/lakehouse/idots_dir/?/*.json`"),
        ("idots-rel-duck", "duckdb", "SELECT * FROM read_json('lakehouse/idots/?.json') LIMIT 5"),
        ("brace-many-groups-cap", "spark", f"SELECT * FROM json.`{ws}/lakehouse/" + "{a}" * 5000 + "`"),
    ]:
        dec = guard.on_pre_tool_use(
            state, ToolCall(id=cid, name="run_sql_readonly", arguments={"sql": sql, "engine": engine})
        )
        assert dec.action == "block", f"Expected block for {cid}: {sql[:80]} (got {dec.action}: {dec.reason})"
