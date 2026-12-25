from __future__ import annotations

import json
import socket
import subprocess
import tempfile
import threading
import time
import tracemalloc
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pytest

from src.adapters.approval_http import ApprovalDaemonApp, create_approval_http_server
from src.adapters.base import LakehousePaths
from src.adapters.duckdb_adapter import DuckDBAdapter
from src.adapters.feishu_approval import (
    FeishuProtocolError,
    feishu_request_signature,
    verify_feishu_request_signature,
)
from src.adapters.kubernetes_spark import (
    JOB_UID_ANNOTATION,
    MANAGED_ANNOTATION,
    PAYLOAD_HASH_ANNOTATION,
    POD_JOB_LABEL,
    KubernetesSparkBackend,
    KubernetesSparkPodConfig,
    artifact_role_name,
)
from src.adapters.remote_spark import RemoteSparkJobHandle, RemoteSparkTransportError
from src.adapters.shadow_backend import _snapshot_lock_path, duckdb_snapshot_lock
from src.core.approval_decisions import apply_approval_decision
from src.core.approval_store import FileApprovalStore
from src.core.approval_tokens import (
    ApprovalTokenClaims,
    approval_packet_hash,
    mint_approval_token,
)
from src.core.context import CheckpointStore, IncidentInput, RunState, ToolCall, UserContext
from src.core.rca import ApprovalPacket, RcaReport, ShadowVerificationResult
from src.core.shadow_verifier import DefaultIntegrityOracle
from src.hooks.policy_rbac import PolicyRbacHook
from src.hooks.sql_guard import SqlGuardHook
from src.tools.registry import MAX_READ_OUTPUT_BYTES, ToolRegistry


def _state(role: str, run_id: str = "run-followup") -> RunState:
    return RunState(
        run_id=run_id,
        incident=IncidentInput(incident_id="INC-F", title="t", summary="s"),
        user_context=UserContext(user_id="u1", role=role),
    )


def test_http_rejects_duplicate_framing_and_returns_503_when_saturated(tmp_path: Path) -> None:
    app = ApprovalDaemonApp(runs_dir=tmp_path, secret="s" * 32)
    srv = create_approval_http_server(
        app,
        host="127.0.0.1",
        port=0,
        request_timeout_seconds=5.0,
        max_concurrent_requests=1,
    )
    port = srv.server_address[1]
    thread = threading.Thread(
        target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    try:
        def _send(raw: bytes) -> bytes:
            with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
                sock.sendall(raw)
                chunks: list[bytes] = []
                while chunk := sock.recv(4096):
                    chunks.append(chunk)
                return b"".join(chunks)

        bad_requests = [
            (
                b"POST /approvals/r/decision HTTP/1.1\r\nHost: x\r\nConnection: close\r\n"
                b"Content-Length: 2\r\nContent-Length: 10\r\n\r\n{}"
            ),
            (
                b"POST /approvals/r/decision HTTP/1.1\r\nHost: x\r\nConnection: close\r\n"
                b"Transfer-Encoding: chunked\r\nTransfer-Encoding: identity\r\n\r\n2\r\n{}\r\n0\r\n\r\n"
            ),
            (
                b"POST /approvals/r/decision HTTP/1.1\r\nHost: x\r\nConnection: close\r\n"
                b"Content-Length: +2\r\n\r\n{}"
            ),
            (
                b"POST /approvals/r/decision HTTP/1.1\r\nHost: x\r\nConnection: close\r\n"
                b'Content-Length: 1_0\r\n\r\n{"a":"bc"}'
            ),
            (
                b"POST /approvals/r/decision HTTP/1.1\r\nHost: x\r\nConnection: close\r\n"
                b"Transfer-Encoding: chunked\r\n\r\n 2 \r\n{}\r\n0\r\n\r\n"
            ),
        ]
        for raw in bad_requests:
            resp = _send(raw)
            assert resp.startswith(b"HTTP/1.1 400 "), resp
            assert b"token" not in resp, resp

        # Hold the single slot open; excess request returns 503 and shutdown completes promptly.
        holder = socket.create_connection(("127.0.0.1", port), timeout=2.0)
        try:
            holder.sendall(
                b"POST /approvals/r/decision HTTP/1.1\r\nHost: x\r\nContent-Length: 5\r\n\r\n"
            )
            time.sleep(0.05)
            excess = _send(b"GET /healthz HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
            assert excess.startswith(b"HTTP/1.1 503 "), excess
            t0 = time.monotonic()
            srv.shutdown()
            assert (time.monotonic() - t0) < 0.5
        finally:
            holder.close()
    finally:
        srv.server_close()


def test_duckdb_disables_autoinstall_before_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    statements: list[str] = []

    class _FakeCon:
        def execute(self, sql: str) -> _FakeCon:
            statements.append(sql)
            if sql == "LOAD delta;":
                raise duckdb.Error("delta missing")
            return self

        def close(self) -> None:
            return None

    monkeypatch.setattr(duckdb, "connect", lambda *_args, **_kwargs: _FakeCon())
    adapter = DuckDBAdapter(LakehousePaths.from_workspace(tmp_path), allow_extension_install=False)
    with pytest.raises(duckdb.Error, match="pre-install"):
        adapter._open_readonly_connection()
    assert statements[:3] == [
        "SET autoinstall_known_extensions = false;",
        "SET autoload_known_extensions = false;",
        "LOAD delta;",
    ]


def test_clickhouse_external_merge_funcs_and_four_agg_names_blocked() -> None:
    guard = SqlGuardHook(dialect="clickhouse")
    rbac = PolicyRbacHook(dialect="clickhouse")
    da = _state("da")
    sre = _state("sre")

    for sql in (
        "SELECT * FROM fileCluster('c', '/etc/passwd', 'CSV') LIMIT 10",
        "SELECT * FROM urlCluster('c', 'http://127.0.0.1/', 'CSV') LIMIT 10",
        "SELECT * FROM gcsCluster('c', 'https://storage.googleapis.com/b/k', 'CSV') LIMIT 10",
        "SELECT * FROM hdfsCluster('c', 'hdfs://h/p', 'CSV') LIMIT 10",
        "SELECT * FROM azureBlobStorageCluster('c', 'c', 'b', 'k') LIMIT 10",
        "SELECT * FROM merge('system', 'users') LIMIT 10",
        "SELECT * FROM iceberg('http://x/t') LIMIT 10",
        "SELECT * FROM deltaLake('https://b/t') LIMIT 10",
        "SELECT * FROM hudi('https://b/t') LIMIT 10",
        "SELECT * FROM hive('thrift://h:9083', 'db', 'tbl') LIMIT 10",
        "SELECT * FROM dictionary('my_dict') LIMIT 10",
        "SELECT * FROM duckdb('/tmp/a.db', 't') LIMIT 10",
        "SELECT * FROM kafka('broker', 'topic', 'grp', 'JSONEachRow') LIMIT 10",
    ):
        call = ToolCall(id="1", name="run_sql_readonly", arguments={"sql": sql})
        assert guard.on_pre_tool_use(da, call).action == "block", sql

    for benign in (
        "SELECT * FROM numbers(5) LIMIT 5",
        "SELECT * FROM format(CSV, 'a,b') LIMIT 5",
    ):
        call = ToolCall(id="1", name="run_sql_readonly", arguments={"sql": benign})
        assert guard.on_pre_tool_use(da, call).action == "allow", benign

    for sql in (
        "SELECT COUNT(*), groupArraySorted(5)(email) FROM users",
        "SELECT COUNT(*), groupArraySortedOrNull(5)(email) FROM users",
        "SELECT COUNT(*), COUNT(singleValueOrNull(email)) FROM users",
        "SELECT COUNT(*), COUNT(anyRespectNulls(email)) FROM users",
    ):
        call = ToolCall(id="1", name="run_sql_readonly", arguments={"sql": sql})
        assert rbac.on_pre_tool_use(sre, call).action == "block", sql


def test_oracle_checks_both_tests_and_data_tests_and_preserves_sql_newlines(tmp_path: Path) -> None:
    prod, wt = tmp_path / "prod", tmp_path / "wt"
    for root in (prod, wt):
        (root / "dbt_project" / "models").mkdir(parents=True)
        (root / "dbt_project" / "tests").mkdir(parents=True)
        (root / "dbt_project" / "dbt_project.yml").write_text("name: p\nprofile: p\n", encoding="utf-8")

    (prod / "dbt_project" / "models" / "schema.yml").write_text(
        "models:\n  - name: m1\n    tests:\n      - not_null\n    data_tests:\n      - unique\n",
        encoding="utf-8",
    )
    (wt / "dbt_project" / "models" / "schema.yml").write_text(
        "models:\n  - name: m1\n    tests:\n      - not_null\n",
        encoding="utf-8",
    )
    (prod / "dbt_project" / "tests" / "t.sql").write_text(
        "select 1 -- comment\nfrom {{ ref('m1') }}\n",
        encoding="utf-8",
    )
    (wt / "dbt_project" / "tests" / "t.sql").write_text(
        "select 1 -- comment from {{ ref('m1') }}\n",
        encoding="utf-8",
    )

    verdict = DefaultIntegrityOracle().verify(
        prod_workspace=prod,
        worktree_dir=wt,
        shadow_silver_dir=tmp_path / "s",
        shadow_duckdb_path=tmp_path / "missing.duckdb",
        changed_files=["dbt_project/models/schema.yml", "dbt_project/tests/t.sql"],
        unified_diff="x",
    )
    assert verdict.passed is False
    assert any("unique" in reason for reason in verdict.reasons), verdict.reasons
    assert any("Singular dbt test modified" in reason for reason in verdict.reasons), verdict.reasons


def test_duckdb_snapshot_lock_rejects_symlink(tmp_path: Path) -> None:
    db_path = tmp_path / "mart.duckdb"
    db_path.write_text("db", encoding="utf-8")
    victim = tmp_path / "victim.txt"
    victim.write_text("ORIG", encoding="utf-8")
    _snapshot_lock_path(db_path).symlink_to(victim)
    with (
        pytest.raises(PermissionError, match="symbolic link"),
        duckdb_snapshot_lock(db_path, exclusive=True),
    ):
        pass


def test_two_phase_reject_recovers_after_leaving_running(tmp_path: Path) -> None:
    run_id = "r-reject-recover"
    runs_dir = tmp_path / "runs"
    pkt = ApprovalPacket(
        run_id=run_id,
        incident_id="INC-F",
        rca_report=RcaReport(
            incident_id="INC-F",
            root_cause_summary="root cause summary text",
            affected_assets=["a"],
            evidence=["e"],
            engine="dbt",
            proposed_fix_summary="proposed fix text",
            patched_files=["dbt_project/models/m.sql"],
            confidence="high",
        ),
        unified_diff="--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n",
        shadow_verification=ShadowVerificationResult(passed=True, run_id=run_id, worktree_path="/tmp/wt"),
    )

    class _FakeSvc:
        def __init__(self) -> None:
            self.runs_dir = runs_dir
            self.reject_calls = 0

        def reject(self, target_run_id: str, reason: str | None = None, loop: object = None) -> RunState:
            del reason, loop
            self.reject_calls += 1
            store = CheckpointStore(self.runs_dir, target_run_id)
            st = store.load_latest()
            st.status = "RUNNING"
            st.rejection_count += 1
            st.max_turns += 8
            store.append("hitl_rejected", st)
            return st

    class _CrashOnceStore(FileApprovalStore):
        def __init__(self, rd: Path, rid: str) -> None:
            super().__init__(rd, rid)
            self.crashed = False

        def record_decision(self, record):  # type: ignore[no-untyped-def]
            if not self.crashed:
                self.crashed = True
                raise RuntimeError("simulated crash")
            return super().record_decision(record)

    secret = "k" * 32
    now = datetime(2026, 1, 1, tzinfo=UTC)
    iat = int(now.timestamp())
    cs = CheckpointStore(runs_dir, run_id)
    cs.append(
        "paused",
        RunState(
            run_id=run_id,
            status="AWAITING_APPROVAL",
            incident=IncidentInput(incident_id="INC-F", title="t", summary="s"),
            user_context=UserContext(user_id="u1", role="de"),
            metadata={"approval_packet": pkt.model_dump(mode="json")},
        ),
    )
    tok = mint_approval_token(
        ApprovalTokenClaims(
            run_id=run_id,
            incident_id="INC-F",
            approval_packet_hash=approval_packet_hash(pkt),
            decision="reject",
            actor="alice",
            channel="cli",
            nonce="n-reject-1",
            reason="fix",
            issued_at=iat,
            expires_at=iat + 3600,
        ),
        secret=secret,
    )
    svc = _FakeSvc()
    store = _CrashOnceStore(runs_dir, run_id)
    with pytest.raises(RuntimeError, match="simulated crash"):
        apply_approval_decision(svc, run_id, tok, secret=secret, now=now, store=store)

    moved = cs.load_latest()
    moved.status = "RESOLVED"
    cs.append("resolved", moved)

    res = apply_approval_decision(svc, run_id, tok, secret=secret, now=now, store=store)
    assert res.replayed is True
    assert svc.reject_calls == 1
    assert cs.load_latest().rejection_count == 1


def test_read_file_bounds_memory_on_huge_single_line() -> None:
    with tempfile.TemporaryDirectory() as td:
        ws = Path(td)
        big = ws / "huge.log"
        with big.open("wb") as handle:
            for _ in range(32):
                handle.write(b"a" * (1024 * 1024))
            handle.write(b"\n")
        registry = ToolRegistry(ws)
        tracemalloc.start()
        try:
            res = registry.execute(ToolCall(id="1", name="read_file", arguments={"path": "huge.log"}))
            _current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert res.is_error is False
        assert len(res.output.encode("utf-8")) <= MAX_READ_OUTPUT_BYTES
        assert peak < 16 * 1024 * 1024, f"peak={peak / (1024 * 1024):.1f} MiB"
        assert "of 1)" in res.output.splitlines()[0]

        multi = ws / "multi.log"
        multi.write_text("l1\nl2\nl3\nl4\n", encoding="utf-8")
        sliced = registry.execute(
            ToolCall(id="2", name="read_file", arguments={"path": "multi.log", "start_line": 2, "end_line": 3})
        )
        assert sliced.is_error is False
        assert sliced.output == "# multi.log (lines 2-3 of 4)\n2: l2\n3: l3"


def test_k8s_delete_metrics_access_fails_closed_on_empty_uid() -> None:
    class _FakeKubectl:
        def __init__(self, rb: dict[str, object], role: dict[str, object]) -> None:
            self.rb = rb
            self.role = role

        def run(self, args, *, input_text=None, timeout_seconds=30.0):  # type: ignore[no-untyped-def]
            del input_text, timeout_seconds
            if "rolebinding" in args:
                return subprocess.CompletedProcess(args, 0, stdout=json.dumps(self.rb), stderr="")
            if "role" in args:
                return subprocess.CompletedProcess(args, 0, stdout=json.dumps(self.role), stderr="")
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    handle = RemoteSparkJobHandle(
        run_id="r1",
        job_name="dsh-r1-abc",
        job_id="uid-1",
        payload_hash="h1",
        provider="kubernetes",
    )
    role_name = artifact_role_name(handle.job_name)
    meta = {
        "name": role_name,
        "uid": "u",
        "annotations": {
            JOB_UID_ANNOTATION: "",
            MANAGED_ANNOTATION: "true",
            PAYLOAD_HASH_ANNOTATION: "h1",
        },
        "labels": {POD_JOB_LABEL: handle.job_name},
    }
    spec = KubernetesSparkPodConfig(
        image="img:1",
        service_account_name="dataops-harness-spark-runner",
        command=("python", "-m", "src.adapters.kubernetes_spark_runner"),
    )
    backend = KubernetesSparkBackend(
        namespace="dataops-spark",
        spec=spec,
        kubectl=_FakeKubectl({"metadata": meta}, {"metadata": meta}),
    )
    with pytest.raises(RemoteSparkTransportError, match="different Job payload or UID"):
        backend._delete_metrics_access_if_present(handle)


def test_feishu_rejects_oversized_ascii_timestamp_without_value_error() -> None:
    ts = "9" * 5000
    body = b'{"type":"url_verification"}'
    sig = feishu_request_signature(ts, "n-huge", "enc123", body)
    with pytest.raises(FeishuProtocolError) as exc:
        verify_feishu_request_signature(
            {
                "X-Lark-Request-Timestamp": ts,
                "X-Lark-Request-Nonce": "n-huge",
                "X-Lark-Signature": sig,
            },
            body,
            "enc123",
            now=1700000000.0,
        )
    assert exc.value.code == "invalid_signature_timestamp"
