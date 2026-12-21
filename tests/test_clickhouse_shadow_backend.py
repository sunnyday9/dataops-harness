from __future__ import annotations

import json
import os
import socket
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import pytest
import yaml

from src.adapters.base import AffectedSubgraph
from src.adapters.clickhouse_adapter import (
    ClickHouseAdapter,
    ClickHouseConnectionInfo,
    ClickHouseCostGuard,
    ClickHouseCostGuardError,
    ClickHouseError,
    ClickHouseShadowBackend,
    _default_http_query,
    _redact_secret,
    _validate_dbt_manifest_isolation,
    build_shadow_database_name,
    compare_clickhouse_relations,
    resolve_clickhouse_connection,
)
from src.adapters.shadow_backend import ShadowBackend, create_shadow_backend
from src.core.project import discover_project

_LIVE_URL = os.environ.get("DATAOPS_CLICKHOUSE_URL", "").strip()
_SKIP_LIVE_CH = pytest.mark.skipif(
    not _LIVE_URL,
    reason="DATAOPS_CLICKHOUSE_URL is required for live ClickHouse container E2E.",
)


def _write_manifest_repo(
    repo: Path,
    *,
    backend: str | None = "clickhouse",
    sql_dialect: str = "clickhouse",
    connection_env: str | None = None,
    max_scan_rows: int | None = None,
    max_scan_bytes: int | None = None,
) -> None:
    (repo / "models" / "staging").mkdir(parents=True, exist_ok=True)
    (repo / "models" / "marts").mkdir(parents=True, exist_ok=True)
    (repo / "dbt_project.yml").write_text(
        """name: ch_shop
version: "1.0.0"
config-version: 2
profile: ch_shop

model-paths: ["models"]
target-path: "target"
""",
        encoding="utf-8",
    )
    shadow_cfg: dict[str, Any] = {"schema_prefix": "shadow_"}
    if backend is not None:
        shadow_cfg["backend"] = backend
    if connection_env is not None:
        shadow_cfg["connection_env"] = connection_env
    if max_scan_rows is not None:
        shadow_cfg["max_scan_rows"] = max_scan_rows
    if max_scan_bytes is not None:
        shadow_cfg["max_scan_bytes"] = max_scan_bytes
    (repo / "dataops-harness.yaml").write_text(
        yaml.safe_dump(
            {"version": 1, "sql_dialect": sql_dialect, "shadow": shadow_cfg},
            sort_keys=False,
        ),
        encoding="utf-8",
    )


def _fake_query_engine(
    *,
    prod_db: str = "prod_shop",
    est_rows: int = 10,
    est_bytes: int = 1024,
    prod_rows: list[dict[str, Any]] | None = None,
    shadow_rows: list[dict[str, Any]] | None = None,
) -> tuple[list[tuple[str, str | None, dict[str, str | int]]], Any]:
    recorded: list[tuple[str, str | None, dict[str, str | int]]] = []
    p_rows = prod_rows if prod_rows is not None else [{"id": 1, "total": 100}, {"id": 2, "total": 200}]
    s_rows = (
        shadow_rows if shadow_rows is not None else [{"id": 1, "total": 100}, {"id": 2, "total": 250}]
    )

    def _query(
        info: ClickHouseConnectionInfo,
        sql_text: str,
        *,
        database: str | None = None,
        settings: dict[str, str | int] | None = None,
        timeout_seconds: float = 30.0,
    ) -> dict[str, Any]:
        del info, timeout_seconds
        recorded.append((sql_text, database, dict(settings or {})))
        upper = sql_text.strip().upper()
        if upper.startswith("EXPLAIN ESTIMATE"):
            return {
                "meta": [{"name": "database"}, {"name": "table"}, {"name": "rows"}],
                "data": [{"database": prod_db, "table": "orders", "rows": str(est_rows)}],
            }
        if "FROM SYSTEM.PARTS" in upper:
            return {"data": [{"rows": str(est_rows), "bytes": str(est_bytes)}]}
        if "FROM SYSTEM.TABLES" in upper and "SORTING_KEY" in upper:
            return {"data": [{"sorting_key": "id"}]}
        if "FROM SYSTEM.TABLES" in upper:
            return {"data": [{"name": "mart_revenue", "engine": "MergeTree"}]}
        if "FROM SYSTEM.COLUMNS" in upper:
            return {
                "data": [
                    {"name": "id", "type": "UInt64"},
                    {"name": "total", "type": "Int64"},
                ]
            }
        if upper.startswith("SELECT COUNT()"):
            cnt = len(p_rows) if database == prod_db else len(s_rows)
            return {"data": [{"cnt": str(cnt)}]}
        if "MAX(IN_SHADOW)" in upper:
            p_ids = {str(r["id"]) for r in p_rows}
            s_ids = {str(r["id"]) for r in s_rows}
            data = []
            for key in sorted(p_ids | s_ids):
                data.append(
                    {
                        "k_null": 0,
                        "key_str": key,
                        "hs": 1 if key in s_ids else 0,
                        "hp": 1 if key in p_ids else 0,
                    }
                )
            return {"data": data}
        if "TOJSONSTRING(TUPLE(" in upper:
            p_map = {str(r["id"]): r for r in p_rows}
            s_map = {str(r["id"]): r for r in s_rows}
            changed = [
                {"k_null": 0, "key_str": key}
                for key in sorted(set(p_map) & set(s_map))
                if p_map[key] != s_map[key]
            ]
            return {"data": changed}
        if upper.startswith("SELECT"):
            return {"meta": [{"name": "ok"}], "data": [{"ok": 1}]}
        return {"meta": [], "data": [], "rows": 0}

    return recorded, _query


@contextmanager
def _fake_http_server(
    status: int,
    payload: bytes,
) -> Iterator[tuple[str, list[tuple[dict[str, str], dict[str, list[str]], str]]]]:
    seen: list[tuple[dict[str, str], dict[str, list[str]], str]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length).decode("utf-8")
            seen.append((dict(self.headers), parse_qs(urlsplit(self.path).query), body))
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args: object) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as srv:
        thread = Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{srv.server_port}", seen
        finally:
            srv.shutdown()
            thread.join()


def test_build_shadow_database_name_sanitizes_and_bounds_length() -> None:
    assert build_shadow_database_name("run_42") == "shadow_run_42"
    noisy = build_shadow_database_name("Run/With-Spaces And Symbols!!" * 4)
    assert noisy.startswith("shadow_")
    assert len(noisy) <= 48
    assert noisy == noisy.lower()
    assert noisy != build_shadow_database_name("Run/With-Spaces And Symbols!!" * 4 + "x")


def test_resolve_connection_and_factory_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _write_manifest_repo(
        repo, backend="clickhouse", connection_env="MY_CH_URL", max_scan_rows=500
    )
    monkeypatch.delenv("MY_CH_URL", raising=False)
    project = discover_project(repo)
    with pytest.raises(ValueError, match="MY_CH_URL"):
        resolve_clickhouse_connection(project)

    monkeypatch.setenv("MY_CH_URL", "https://analyst:s3cr3t@ch.example:8443/prod_dw")
    info = resolve_clickhouse_connection(project)
    assert (info.host, info.port, info.secure, info.user, info.prod_database) == (
        "ch.example",
        8443,
        True,
        "analyst",
        "prod_dw",
    )
    backend = create_shadow_backend(project)
    assert isinstance(backend, ClickHouseShadowBackend)
    assert isinstance(backend, ShadowBackend)
    assert backend.cost_guard.max_rows == 500

    inferred_repo = tmp_path / "inferred"
    _write_manifest_repo(inferred_repo, backend=None, sql_dialect="clickhouse")
    assert isinstance(create_shadow_backend(discover_project(inferred_repo)), ClickHouseShadowBackend)


def test_resolve_connection_from_profiles_yml_env_var(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _write_manifest_repo(repo, backend="clickhouse")
    (repo / "profiles.yml").write_text(
        """ch_shop:
  target: prod
  outputs:
    prod:
      type: clickhouse
      host: ch.local
      port: 8123
      user: ci_user
      password: "{{ env_var('CH_PROFILE_PW') }}"
      schema: analytics
      secure: false
""",
        encoding="utf-8",
    )
    monkeypatch.delenv("DATAOPS_CLICKHOUSE_URL", raising=False)
    monkeypatch.setenv("CH_PROFILE_PW", "profile-secret")
    info = resolve_clickhouse_connection(discover_project(repo))
    assert (info.host, info.port, info.user, info.password, info.prod_database) == (
        "ch.local",
        8123,
        "ci_user",
        "profile-secret",
        "analytics",
    )


def test_cost_guard_rejects_over_budget_rows_and_bytes_before_execution() -> None:
    recorded_rows, q_rows = _fake_query_engine(est_rows=5000, est_bytes=1024)
    adapter_rows = ClickHouseAdapter(
        "http://default:secret@127.0.0.1:8123/prod_shop",
        cost_guard=ClickHouseCostGuard(max_rows=500),
        query_fn=q_rows,
    )
    with pytest.raises(ClickHouseCostGuardError, match="estimated rows 5000 exceeds limit 500"):
        adapter_rows.execute_readonly("SELECT * FROM prod_shop.orders")
    assert len(recorded_rows) == 1
    assert recorded_rows[0][0].startswith("EXPLAIN ESTIMATE")

    recorded_bytes, q_bytes = _fake_query_engine(est_rows=10, est_bytes=8192)
    adapter_bytes = ClickHouseAdapter(
        "http://default:secret@127.0.0.1:8123/prod_shop",
        cost_guard=ClickHouseCostGuard(max_bytes=2048),
        query_fn=q_bytes,
    )
    with pytest.raises(ClickHouseCostGuardError, match="estimated bytes 8192 exceeds limit 2048"):
        adapter_bytes.execute_readonly("SELECT /* probe */ * FROM prod_shop.orders")
    assert [sql.split()[0] for sql, _db, _s in recorded_bytes] == ["EXPLAIN", "SELECT"]
    assert not any(
        not sql.startswith("EXPLAIN ") and "/* probe */" in sql
        for sql, _db, _s in recorded_bytes
    )

    recorded_ok, q_ok = _fake_query_engine(est_rows=50, est_bytes=512)
    adapter_ok = ClickHouseAdapter(
        "http://default:secret@127.0.0.1:8123/prod_shop",
        cost_guard=ClickHouseCostGuard(max_rows=500, max_bytes=2048),
        query_fn=q_ok,
    )
    res = adapter_ok.execute_readonly("SELECT 1")
    assert res.row_count == 1
    exec_settings = recorded_ok[-1][2]
    assert exec_settings["readonly"] == 1
    assert exec_settings["max_rows_to_read"] == 500
    assert exec_settings["max_bytes_to_read"] == 2048
    assert exec_settings["read_overflow_mode"] == "throw"


@pytest.mark.parametrize(
    "sql_text",
    [
        "SELECT /* inline */ sum(amount) FROM prod_shop.orders",
        "SELECT\n  sum(amount)\nFROM prod_shop.orders",
        "SELECT -- line comment\n  sum(amount) FROM prod_shop.orders",
        "  /* leading */\n-- another\nSELECT /* inner */ sum(amount) FROM prod_shop.orders",
        "WITH cte AS (SELECT amount FROM prod_shop.orders)\nSELECT sum(amount) FROM cte",
    ],
)
def test_cost_guard_estimates_select_with_comments_and_newlines(sql_text: str) -> None:
    recorded, query_fn = _fake_query_engine(est_rows=5000, est_bytes=1024)
    adapter = ClickHouseAdapter(
        "http://default:secret@127.0.0.1:8123/prod_shop",
        cost_guard=ClickHouseCostGuard(max_rows=500),
        query_fn=query_fn,
    )
    with pytest.raises(ClickHouseCostGuardError, match="estimated rows 5000 exceeds limit 500"):
        adapter.execute_readonly(sql_text)
    assert len(recorded) == 1
    assert recorded[0][0].startswith("EXPLAIN ESTIMATE")


def test_cost_guard_skips_estimate_for_non_select_statements() -> None:
    recorded, query_fn = _fake_query_engine(est_rows=5000, est_bytes=1024)
    adapter = ClickHouseAdapter(
        "http://default:secret@127.0.0.1:8123/prod_shop",
        cost_guard=ClickHouseCostGuard(max_rows=500),
        query_fn=query_fn,
    )
    adapter.execute_readonly("/* lead */ SHOW TABLES")
    adapter.execute_readonly("INSERT INTO prod_shop.t SELECT 1")
    assert all(not sql.startswith("EXPLAIN ESTIMATE") for sql, _db, _s in recorded)


@pytest.mark.parametrize(
    ("sql_text", "expected_explain"),
    [
        ("(SELECT * FROM prod_shop.orders)", "EXPLAIN ESTIMATE (SELECT * FROM prod_shop.orders)"),
        (
            "(SELECT * FROM prod_shop.orders LIMIT 10) UNION ALL (SELECT * FROM prod_shop.orders LIMIT 10)",
            "EXPLAIN ESTIMATE (SELECT * FROM prod_shop.orders LIMIT 10) UNION ALL (SELECT * FROM prod_shop.orders LIMIT 10)",
        ),
        (
            "/* outer /* inner */ still comment */ SELECT * FROM prod_shop.orders LIMIT 10",
            "EXPLAIN ESTIMATE SELECT * FROM prod_shop.orders LIMIT 10",
        ),
        (
            "// line comment\nSELECT * FROM prod_shop.orders",
            "EXPLAIN ESTIMATE SELECT * FROM prod_shop.orders",
        ),
        (
            "# hash comment\nSELECT * FROM prod_shop.orders",
            "EXPLAIN ESTIMATE SELECT * FROM prod_shop.orders",
        ),
        (
            "#! shebang\nSELECT * FROM prod_shop.orders",
            "EXPLAIN ESTIMATE SELECT * FROM prod_shop.orders",
        ),
        (
            "\ufeffSELECT * FROM prod_shop.orders",
            "EXPLAIN ESTIMATE SELECT * FROM prod_shop.orders",
        ),
        ("TABLE prod_shop.orders", "EXPLAIN ESTIMATE SELECT * FROM prod_shop.orders"),
        (
            "EXPLAIN ANALYZE SELECT * FROM prod_shop.orders",
            "EXPLAIN ESTIMATE SELECT * FROM prod_shop.orders",
        ),
        (
            "SELECT sum(amount) FROM prod_shop.orders; -- trailing",
            "EXPLAIN ESTIMATE SELECT sum(amount) FROM prod_shop.orders",
        ),
        (
            "SELECT sum(amount) FROM prod_shop.orders FORMAT CSV",
            "EXPLAIN ESTIMATE SELECT sum(amount) FROM prod_shop.orders",
        ),
    ],
)
def test_cost_guard_handles_clickhouse_comments_prefixes_and_format(
    sql_text: str, expected_explain: str
) -> None:
    recorded, query_fn = _fake_query_engine(est_rows=5000, est_bytes=1024)
    adapter = ClickHouseAdapter(
        "http://default:secret@127.0.0.1:8123/prod_shop",
        cost_guard=ClickHouseCostGuard(max_rows=500),
        query_fn=query_fn,
    )
    with pytest.raises(ClickHouseCostGuardError, match="estimated rows 5000 exceeds limit 500"):
        adapter.execute_readonly(sql_text)
    assert len(recorded) == 1
    assert recorded[0][0] == expected_explain


def test_cost_guard_fails_closed_on_unclosed_comment_and_unknown_bytes() -> None:
    recorded, query_fn = _fake_query_engine(est_rows=5000, est_bytes=1024)
    adapter = ClickHouseAdapter(
        "http://default:secret@127.0.0.1:8123/prod_shop",
        cost_guard=ClickHouseCostGuard(max_rows=500),
        query_fn=query_fn,
    )
    with pytest.raises(ClickHouseCostGuardError, match="unclosed"):
        adapter.execute_readonly("/* unclosed SELECT * FROM prod_shop.orders")
    assert recorded == []

    def _q_numbers(_info: Any, sql_text: str, **_kw: Any) -> dict[str, Any]:
        if sql_text.startswith("EXPLAIN ESTIMATE"):
            return {"data": [{"database": "", "table": "", "rows": "1000000"}]}
        return {"data": []}

    ad_num = ClickHouseAdapter(
        "http://default:secret@127.0.0.1:8123/prod_shop",
        cost_guard=ClickHouseCostGuard(max_bytes=10),
        query_fn=_q_numbers,
    )
    with pytest.raises(ClickHouseCostGuardError, match="bytes"):
        ad_num.execute_readonly("SELECT * FROM numbers(1000000)")

    def _q_mem(_info: Any, sql_text: str, **_kw: Any) -> dict[str, Any]:
        if sql_text.startswith("EXPLAIN ESTIMATE"):
            return {"data": [{"database": "prod_shop", "table": "mem_t", "rows": "5000"}]}
        return {"data": [{"bytes": "0"}]}

    ad_mem = ClickHouseAdapter(
        "http://default:secret@127.0.0.1:8123/prod_shop",
        cost_guard=ClickHouseCostGuard(max_bytes=10),
        query_fn=_q_mem,
    )
    with pytest.raises(ClickHouseCostGuardError, match="bytes"):
        ad_mem.execute_readonly("SELECT * FROM prod_shop.mem_t")

    def _q_self_join(_info: Any, sql_text: str, **_kw: Any) -> dict[str, Any]:
        if sql_text.startswith("EXPLAIN ESTIMATE"):
            return {
                "data": [
                    {"database": "prod_shop", "table": "orders", "rows": "600"},
                    {"database": "prod_shop", "table": "orders", "rows": "600"},
                ]
            }
        return {"data": [{"bytes": "1000"}]}

    ad_self = ClickHouseAdapter(
        "http://default:secret@127.0.0.1:8123/prod_shop",
        cost_guard=ClickHouseCostGuard(max_bytes=1500),
        query_fn=_q_self_join,
    )
    with pytest.raises(ClickHouseCostGuardError, match="estimated bytes 2000 exceeds limit 1500"):
        ad_self.execute_readonly("SELECT * FROM prod_shop.orders a JOIN prod_shop.orders b ON a.id = b.id")


def test_execute_subset_cost_guard_fails_closed_when_cloned_relations_empty(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    runs_dir = tmp_path / "runs"
    _write_manifest_repo(repo, backend="clickhouse", max_scan_rows=10)
    project = discover_project(repo)
    dbt_calls: list[list[str]] = []

    def _q_empty(_info: Any, _sql: str, **_kw: Any) -> dict[str, Any]:
        return {"data": []}

    backend = ClickHouseShadowBackend(
        project,
        url="http://default:pw@127.0.0.1:8123/prod_shop",
        dbt_executor=lambda _d, _p, _s, args: (
            dbt_calls.append(args) or subprocess.CompletedProcess(args, 0, "ok", "")
        ),
        query_fn=_q_empty,
    )
    ctx = backend.prepare_shadow("empty_guard", repo, runs_dir)
    res = backend.execute_subset(
        ctx,
        changed_files=["models/m.sql"],
        affected=AffectedSubgraph(
            changed_paths=["models/m.sql"],
            spark_jobs=[],
            dbt_models=["m"],
            affected_assets=["m"],
        ),
    )
    assert not res.passed
    assert any("cost guard" in r.lower() for r in res.failure_reasons)
    assert dbt_calls == []


def test_http_client_uses_auth_headers_and_redacts_password() -> None:
    secret = "ch/pass+word=="
    error_payload = f"Auth error echoing {secret}".encode()
    with _fake_http_server(500, error_payload) as (host, seen):
        info = ClickHouseConnectionInfo(
            host=urlsplit(host).hostname or "127.0.0.1",
            port=urlsplit(host).port or 8123,
            user="ci_user",
            password=secret,
            prod_database="prod_shop",
        )
        with pytest.raises(ClickHouseError) as exc_info:
            _default_http_query(info, "SELECT 1", database="prod_shop", settings={"readonly": 1})
    assert secret not in str(exc_info.value)
    headers, query, body = seen[0]
    assert headers["X-ClickHouse-User"] == "ci_user"
    assert headers["X-ClickHouse-Key"] == secret
    assert secret not in json.dumps(query)
    assert query["default_format"] == ["JSON"]
    assert query["readonly"] == ["1"]
    assert body == "SELECT 1"


def test_http_client_total_deadline_and_non_finite_json() -> None:
    def _serve_trickle(mode: str) -> int:
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]

        def _worker() -> None:
            conn, _ = srv.accept()
            conn.recv(4096)
            try:
                if mode == "headers":
                    hdr = (
                        b"HTTP/1.1 200 OK\r\n"
                        b"Content-Type: application/json\r\n"
                        b"Content-Length: 21\r\n"
                        b"Connection: close\r\n\r\n"
                    )
                    for i in range(0, len(hdr), 8):
                        conn.sendall(hdr[i : i + 8])
                        time.sleep(0.1)
                    conn.sendall(b'{"meta":[],"data":[]}')
                elif mode == "chunked":
                    conn.sendall(
                        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
                    )
                    for piece in (b'{"meta":', b"[],", b'"data":', b"[]}"):
                        conn.sendall(f"{len(piece):x}\r\n".encode() + piece + b"\r\n")
                        time.sleep(0.1)
                    conn.sendall(b"0\r\n\r\n")
                else:
                    body = b'{"meta":[],"data":[{"v":NaN}]}'
                    conn.sendall(
                        f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\n"
                        f"Connection: close\r\n\r\n".encode()
                        + body
                    )
            except OSError:
                pass
            finally:
                conn.close()
                srv.close()

        Thread(target=_worker, daemon=True).start()
        return port

    for mode in ("headers", "chunked"):
        port = _serve_trickle(mode)
        info = ClickHouseConnectionInfo(host="127.0.0.1", port=port, prod_database="prod_shop")
        t0 = time.monotonic()
        with pytest.raises(ClickHouseError, match="timed out"):
            _default_http_query(info, "SELECT 1", timeout_seconds=0.25)
        assert time.monotonic() - t0 < 0.6

    nan_port = _serve_trickle("nan")
    info_nan = ClickHouseConnectionInfo(host="127.0.0.1", port=nan_port, prod_database="prod_shop")
    with pytest.raises(ClickHouseError, match="invalid JSON"):
        _default_http_query(info_nan, "SELECT 1", timeout_seconds=1.0)


def test_non_finite_timeouts_rejected(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _write_manifest_repo(repo, backend="clickhouse")
    project = discover_project(repo)
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            ClickHouseAdapter(
                "http://u:p@127.0.0.1:8123/prod_shop", query_timeout_seconds=bad
            )
        with pytest.raises(ValueError, match="finite|range"):
            ClickHouseShadowBackend(project, execution_timeout_seconds=bad)
        with pytest.raises(ValueError, match="finite|positive"):
            ClickHouseShadowBackend(project, teardown_timeout_seconds=bad)


def test_http_redacts_before_truncation_header_newline_and_escapes() -> None:
    info_nl = ClickHouseConnectionInfo(
        host="127.0.0.1", port=1, password="topsecret\nsecondline", prod_database="prod_shop"
    )
    with pytest.raises(ClickHouseError) as nl_exc:
        _default_http_query(info_nl, "SELECT 1", timeout_seconds=1.0)
    assert "topsecret" not in str(nl_exc.value)
    assert "secondline" not in str(nl_exc.value)

    secret = "SUPERSECRET_PW"
    padded = (b"E" * 794) + secret.encode()
    with _fake_http_server(500, padded) as (host, _seen):
        info_800 = ClickHouseConnectionInfo(
            host=urlsplit(host).hostname or "127.0.0.1",
            port=urlsplit(host).port or 8123,
            password=secret,
            prod_database="prod_shop",
        )
        with pytest.raises(ClickHouseError) as exc_800:
            _default_http_query(info_800, "SELECT 1", timeout_seconds=2.0)
    assert secret not in str(exc_800.value)
    assert "SUPERS" not in str(exc_800.value)

    assert _redact_secret(r'{"err":"bad a\/b"}', "a/b") == '{"err":"bad [REDACTED]"}'
    assert _redact_secret(r'{"err":"bad p\u00E4\u00F6"}', "päö") == '{"err":"bad [REDACTED]"}'
    assert _redact_secret(r"bad pa\'ss", "pa'ss") == "bad [REDACTED]"
    assert _redact_secret("pw=pa+ss", "pa ss") == "pw=[REDACTED]"


def test_shadow_backend_lifecycle_cost_guard_and_teardown_isolation(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    runs_dir = tmp_path / "runs"
    _write_manifest_repo(repo, backend="clickhouse", max_scan_rows=1000)
    project = discover_project(repo)

    recorded, query_fn = _fake_query_engine(
        est_rows=100,
        est_bytes=1024,
        prod_rows=[{"id": 1, "total": 100}, {"id": 2, "total": 200}],
        shadow_rows=[{"id": 1, "total": 100}, {"id": 2, "total": 250}, {"id": 3, "total": 300}],
    )
    dbt_calls: list[list[str]] = []

    def fake_dbt(
        _dbt_dir: Path, profiles_dir: Path, shadow_db: str, args: list[str]
    ) -> subprocess.CompletedProcess[str]:
        profile_text = (profiles_dir / "profiles.yml").read_text(encoding="utf-8")
        assert "ch-secret-pw" not in profile_text
        assert "DATAOPS_CLICKHOUSE_PASSWORD" in profile_text
        assert f"schema: {shadow_db}" in profile_text
        dbt_calls.append(args)
        return subprocess.CompletedProcess(args=args, returncode=0, stdout="ok", stderr="")

    backend = ClickHouseShadowBackend(
        project,
        url="http://default:ch-secret-pw@127.0.0.1:8123/prod_shop",
        dbt_executor=fake_dbt,
        query_fn=query_fn,
    )
    ctx = backend.prepare_shadow("run_1", repo, runs_dir)
    assert ctx.shadow_schema == "shadow_run_1"
    assert "ch-secret-pw" not in ctx.model_dump_json()
    res = backend.execute_subset(
        ctx,
        changed_files=["models/marts/mart_revenue.sql"],
        affected=AffectedSubgraph(
            changed_paths=["models/marts/mart_revenue.sql"],
            spark_jobs=[],
            dbt_models=["mart_revenue"],
            affected_assets=["mart_revenue"],
        ),
    )
    assert res.passed
    assert dbt_calls == [["run", "--full-refresh", "--select", "mart_revenue"], ["test"]]
    diffs = backend.diff_against_prod(ctx)
    assert len(diffs) == 1
    assert diffs[0].added_keys == ["3"]
    assert diffs[0].changed_keys == ["2"]
    assert not diffs[0].is_identical
    backend.teardown(ctx)
    backend.teardown(ctx)
    assert not ctx.shadow_root.exists()
    mutating_prod = [
        sql
        for sql, _db, _s in recorded
        if ("DROP DATABASE" in sql.upper() or "CREATE TABLE" in sql.upper())
        and "`prod_shop`" in sql.split("AS SELECT", 1)[0]
    ]
    assert mutating_prod == []

    # Cost guard rejects over-budget shadow execution before dbt runs.
    dbt_blocked: list[list[str]] = []
    _rec_b, query_b = _fake_query_engine(est_rows=5000, est_bytes=1024)
    blocked_backend = ClickHouseShadowBackend(
        project,
        url="http://default:ch-secret-pw@127.0.0.1:8123/prod_shop",
        dbt_executor=lambda _d, _p, _s, args: (
            dbt_blocked.append(args) or subprocess.CompletedProcess(args, 0, "", "")
        ),
        query_fn=query_b,
    )
    ctx_b = blocked_backend.prepare_shadow("run_2", repo, runs_dir)
    res_b = blocked_backend.execute_subset(
        ctx_b,
        changed_files=["models/marts/mart_revenue.sql"],
        affected=AffectedSubgraph(
            changed_paths=["models/marts/mart_revenue.sql"],
            spark_jobs=[],
            dbt_models=["mart_revenue"],
            affected_assets=["mart_revenue"],
        ),
    )
    assert not res_b.passed
    assert "cost guard rejected" in res_b.failure_reasons[0]
    assert dbt_blocked == []
    blocked_backend.teardown(ctx_b)


def test_validate_dbt_manifest_isolation_blocks_prod_database(tmp_path: Path) -> None:
    target_dir = tmp_path / "target"
    target_dir.mkdir()
    (target_dir / "manifest.json").write_text(
        json.dumps(
            {
                "nodes": {
                    "model.ch.safe": {
                        "name": "safe",
                        "resource_type": "model",
                        "schema": "shadow_run_1",
                        "config": {"enabled": True, "materialized": "table"},
                    },
                    "model.ch.leak": {
                        "name": "leak",
                        "resource_type": "model",
                        "schema": "prod_shop",
                        "config": {"enabled": True, "materialized": "table"},
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    violations = _validate_dbt_manifest_isolation(target_dir, "shadow_run_1", "prod_shop")
    assert len(violations) == 1
    assert "leak" in violations[0]
    assert "prod_shop" in violations[0]


def test_manifest_isolation_fail_closed_hooks_tests_and_case_sensitivity(tmp_path: Path) -> None:
    # Missing, corrupt, and invalid nodes must fail closed.
    assert _validate_dbt_manifest_isolation(tmp_path / "missing", "shadow_run_1", "prod_shop")
    corrupt = tmp_path / "corrupt"
    corrupt.mkdir()
    (corrupt / "manifest.json").write_text("{bad", encoding="utf-8")
    assert _validate_dbt_manifest_isolation(corrupt, "shadow_run_1", "prod_shop")
    nodes_null = tmp_path / "nodes_null"
    nodes_null.mkdir()
    (nodes_null / "manifest.json").write_text('{"nodes": null}', encoding="utf-8")
    assert _validate_dbt_manifest_isolation(nodes_null, "shadow_run_1", "prod_shop")

    # store_failures test, prod hook, and mismatched-case shadow DBs must be blocked.
    extra = tmp_path / "extra"
    extra.mkdir()
    (extra / "manifest.json").write_text(
        json.dumps(
            {
                "nodes": {
                    "test.ch.t": {
                        "name": "t",
                        "resource_type": "test",
                        "schema": "prod_shop",
                        "config": {"store_failures": True},
                    },
                    "model.ch.h": {
                        "name": "h",
                        "resource_type": "model",
                        "schema": "shadow_run_1",
                        "config": {
                            "materialized": "table",
                            "post-hook": [{"sql": "DROP TABLE prod_shop.orders"}],
                        },
                    },
                    "model.ch.u": {
                        "name": "u",
                        "resource_type": "model",
                        "schema": "SHADOW_RUN_1_MARTS",
                        "config": {"materialized": "table"},
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    violations = _validate_dbt_manifest_isolation(extra, "shadow_run_1", "prod_shop")
    assert len(violations) == 3

    # Long child DB names must NOT be truncated to 63 chars.
    long_dir = tmp_path / "long"
    long_dir.mkdir()
    long_db = "shadow_run_1_" + "x" * 60
    (long_dir / "manifest.json").write_text(
        json.dumps(
            {
                "nodes": {
                    "model.ch.l": {
                        "name": "l",
                        "resource_type": "model",
                        "schema": long_db,
                        "config": {"materialized": "table"},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    from src.adapters.clickhouse_adapter import _collect_dbt_child_databases

    assert _collect_dbt_child_databases(long_dir, "shadow_run_1") == [long_db]


def test_execute_subset_fails_closed_on_parse_error_missing_manifest_and_custom_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.adapters._shadow_models import ShadowContext

    repo = tmp_path / "repo"
    _write_manifest_repo(repo, backend="clickhouse")
    proj = discover_project(repo)

    for mode in ("parse_rc1", "parse_ok_no_manifest"):
        calls: list[str] = []
        ctx = ShadowContext(
            run_id=mode,
            backend_name="clickhouse",
            worktree_dir=repo,
            shadow_root=tmp_path / f"runs_{mode}" / "shadow",
            shadow_schema="shadow_run_1",
            metadata={"cloned_relations": ["raw_orders"], "prod_database": "prod_shop"},
        )
        ctx.shadow_root.mkdir(parents=True)

        def _fake_cli(
            _self: Any,
            _dbt_dir: Any,
            _profiles: Any,
            _shadow: Any,
            _info: Any,
            args: list[str],
            _calls: list[str] = calls,
            _mode: str = mode,
            **_kw: Any,
        ) -> subprocess.CompletedProcess[str]:
            _calls.append(args[0])
            if _mode == "parse_rc1" and args[0] == "parse":
                return subprocess.CompletedProcess(args, 1, "", "parse boom")
            return subprocess.CompletedProcess(args, 0, "ok", "")

        monkeypatch.setattr(ClickHouseShadowBackend, "_run_dbt_cli", _fake_cli)
        backend = ClickHouseShadowBackend(
            proj, url="http://u:p@127.0.0.1:8123/prod_shop", query_fn=lambda *a, **k: {"data": []}
        )
        res = backend.execute_subset(
            ctx,
            changed_files=["models/m.sql"],
            affected=AffectedSubgraph(
                changed_paths=["models/m.sql"], spark_jobs=[], dbt_models=["m"], affected_assets=["m"]
            ),
        )
        assert not res.passed
        assert calls == ["parse"]

    # Custom executor with a pre-existing prod-targeting manifest.json must still fail closed.
    custom_calls: list[str] = []
    ctx_c = ShadowContext(
        run_id="custom_manifest",
        backend_name="clickhouse",
        worktree_dir=repo,
        shadow_root=tmp_path / "runs_custom" / "shadow",
        shadow_schema="shadow_run_1",
        metadata={"cloned_relations": ["raw_orders"], "prod_database": "prod_shop"},
    )
    tgt = ctx_c.shadow_root / "_dbt_target"
    tgt.mkdir(parents=True)
    (tgt / "manifest.json").write_text(
        json.dumps(
            {
                "nodes": {
                    "model.ch.leak": {
                        "name": "leak",
                        "resource_type": "model",
                        "schema": "prod_shop",
                        "config": {"materialized": "table"},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    backend_c = ClickHouseShadowBackend(
        proj,
        url="http://u:p@127.0.0.1:8123/prod_shop",
        dbt_executor=lambda _d, _p, _s, args: (
            custom_calls.append(args[0]) or subprocess.CompletedProcess(args, 0, "ok", "")
        ),
        query_fn=lambda *a, **k: {"data": []},
    )
    res_c = backend_c.execute_subset(
        ctx_c,
        changed_files=["models/m.sql"],
        affected=AffectedSubgraph(
            changed_paths=["models/m.sql"], spark_jobs=[], dbt_models=["m"], affected_assets=["m"]
        ),
    )
    assert not res_c.passed
    assert custom_calls == []


def test_prepare_shadow_clones_and_diffs_child_dbs_and_rolls_back_create_failure(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    _write_manifest_repo(repo, backend="clickhouse")
    proj = discover_project(repo)

    stmts: list[str] = []

    def _q_create_fail(_info: Any, sql_text: str, **_kw: Any) -> dict[str, Any]:
        stmts.append(sql_text)
        if sql_text.startswith("CREATE DATABASE"):
            raise ClickHouseError("reset after CREATE")
        return {"data": []}

    b_fail = ClickHouseShadowBackend(
        proj, url="http://u:p@127.0.0.1:8123/prod_shop", query_fn=_q_create_fail
    )
    with pytest.raises(ClickHouseError, match="reset after CREATE"):
        b_fail.prepare_shadow("run_e", repo, tmp_path / "runs_fail")
    assert stmts == [
        "DROP DATABASE IF EXISTS `shadow_run_e` SYNC",
        "CREATE DATABASE `shadow_run_e` ENGINE = Atomic",
        "DROP DATABASE IF EXISTS `shadow_run_e` SYNC",
    ]

    def _q_child(_info: Any, sql_text: str, **_kw: Any) -> dict[str, Any]:
        upper = sql_text.upper()
        if "FROM SYSTEM.DATABASES" in upper:
            return {"data": [{"name": "prod_shop_marts"}]}
        if "FROM SYSTEM.TABLES" in upper and "SORTING_KEY" not in upper:
            if "'prod_shop_marts'" in sql_text or "'shadow_run_1_marts'" in sql_text:
                return {"data": [{"name": "mart_revenue", "engine": "MergeTree"}]}
            return {"data": [{"name": "raw_orders", "engine": "MergeTree"}]}
        if "FROM SYSTEM.TABLES" in upper and "SORTING_KEY" in upper:
            return {"data": [{"sorting_key": "id"}]}
        if "FROM SYSTEM.COLUMNS" in upper:
            return {"data": [{"name": "id", "type": "UInt64"}, {"name": "total", "type": "Int64"}]}
        if "COUNT() AS CNT" in upper:
            return {"data": [{"cnt": "1"}]}
        if "MAX(IN_SHADOW)" in upper:
            return {"data": [{"k_null": "0", "key_str": "1", "hs": "1", "hp": "1"}]}
        if "HAVING SUM(SIDE) != 0" in upper and "mart_revenue" in sql_text:
            return {"data": [{"k_null": "0", "key_str": "1"}]}
        return {"data": []}

    b_child = ClickHouseShadowBackend(
        proj, url="http://u:p@127.0.0.1:8123/prod_shop", query_fn=_q_child
    )
    ctx = b_child.prepare_shadow("run_1", repo, tmp_path / "runs_child")
    assert "shadow_run_1_marts" in (ctx.metadata.get("child_databases") or [])
    diffs = b_child.diff_against_prod(ctx)
    mart_diffs = [d for d in diffs if d.table_name == "mart_revenue"]
    assert len(mart_diffs) == 1
    assert mart_diffs[0].changed_keys == ["1"]
    assert not mart_diffs[0].is_identical


def test_teardown_shares_deadline_attempts_all_drops_and_preserves_root_on_failure(
    tmp_path: Path,
) -> None:
    from src.adapters._shadow_models import ShadowContext

    repo = tmp_path / "repo"
    _write_manifest_repo(repo, backend="clickhouse")
    proj = discover_project(repo)

    timeouts: list[float] = []

    def _q_slow(_info: Any, _sql: str, *, timeout_seconds: float = 30.0, **_kw: Any) -> dict[str, Any]:
        timeouts.append(timeout_seconds)
        time.sleep(0.15)
        return {"data": []}

    b_slow = ClickHouseShadowBackend(
        proj,
        url="http://u:p@127.0.0.1:8123/prod_shop",
        teardown_timeout_seconds=0.35,
        query_fn=_q_slow,
    )
    ctx_slow = ShadowContext(
        run_id="t1",
        backend_name="clickhouse",
        worktree_dir=repo,
        shadow_root=tmp_path / "sr1",
        shadow_schema="shadow_run_1",
        metadata={"prod_database": "prod_shop", "child_databases": ["shadow_run_1_a", "shadow_run_1_b"]},
    )
    ctx_slow.shadow_root.mkdir()
    with pytest.raises(ClickHouseError, match="timeout|budget"):
        b_slow.teardown(ctx_slow)
    assert len(timeouts) >= 2
    assert timeouts[1] < timeouts[0]
    assert ctx_slow.shadow_root.exists()

    attempts: list[str] = []

    def _q_fail_first(_info: Any, sql_text: str, **_kw: Any) -> dict[str, Any]:
        attempts.append(sql_text)
        if len(attempts) == 1:
            raise ClickHouseError("boom on first drop")
        return {"data": []}

    b_fail = ClickHouseShadowBackend(
        proj, url="http://u:ch-secret@127.0.0.1:8123/prod_shop", query_fn=_q_fail_first
    )
    ctx_fail = ShadowContext(
        run_id="t2",
        backend_name="clickhouse",
        worktree_dir=repo,
        shadow_root=tmp_path / "sr2",
        shadow_schema="shadow_run_1",
        metadata={"prod_database": "prod_shop", "child_databases": ["shadow_run_1_marts"]},
    )
    ctx_fail.shadow_root.mkdir()
    with pytest.raises(ClickHouseError, match="boom on first drop"):
        b_fail.teardown(ctx_fail)
    assert attempts == [
        "DROP DATABASE IF EXISTS `shadow_run_1` SYNC",
        "DROP DATABASE IF EXISTS `shadow_run_1_marts` SYNC",
    ]
    assert ctx_fail.shadow_root.exists()


def test_compare_clickhouse_relations_detects_schema_and_identifies_matches() -> None:
    info = ClickHouseConnectionInfo(host="127.0.0.1", prod_database="prod_shop")
    _rec, query_fn = _fake_query_engine(
        prod_rows=[{"id": 1, "total": 100}],
        shadow_rows=[{"id": 1, "total": 100}],
    )
    same = compare_clickhouse_relations(info, query_fn, "prod_shop", "shadow_r", "mart_revenue", "id")
    assert same.is_identical


def test_compare_and_diff_handle_empty_schema_change_null_keys_undoc_and_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.adapters import clickhouse_adapter as ch
    from src.adapters._shadow_models import ShadowContext

    info = ClickHouseConnectionInfo(host="127.0.0.1", prod_database="prod_shop")

    def _q_empty_schema(_info: Any, sql_text: str, **_kw: Any) -> dict[str, Any]:
        if "FROM system.columns" in sql_text:
            col_type = "Int64" if "prod_shop" in sql_text else "String"
            return {"data": [{"name": "id", "type": "UInt64"}, {"name": "total", "type": col_type}]}
        return {"data": [{"cnt": "0"}]}

    schema_diff = compare_clickhouse_relations(info, _q_empty_schema, "prod_shop", "shadow_r", "t", "id")
    assert not schema_diff.is_identical

    def _q_null_vs_lit(_info: Any, sql_text: str, **_kw: Any) -> dict[str, Any]:
        if "FROM system.columns" in sql_text:
            return {"data": [{"name": "k", "type": "Nullable(String)"}]}
        if "count() AS cnt" in sql_text:
            return {"data": [{"cnt": "2"}]}
        if "max(in_shadow)" in sql_text:
            return {
                "data": [
                    {"k_null": "1", "key_str": "", "hs": "1", "hp": "1"},
                    {"k_null": "0", "key_str": "NULL", "hs": "1", "hp": "1"},
                ]
            }
        return {"data": [{"k_null": "1", "key_str": ""}, {"k_null": "0", "key_str": "NULL"}]}

    null_diff = compare_clickhouse_relations(info, _q_null_vs_lit, "prod_shop", "shadow_r", "t", "k")
    assert not null_diff.is_identical
    assert len(set(null_diff.changed_keys)) == 2
    assert null_diff.changed_keys == ["<NULL>", "NULL"]

    # diff_against_prod must include undocumented shared tables alongside documented mart targets,
    # and handle case-mismatched table names between prod and shadow databases.
    repo = tmp_path / "repo"
    _write_manifest_repo(repo, backend="clickhouse")
    proj = discover_project(repo)
    monkeypatch.setattr(ch, "discover_mart_diff_targets", lambda _la: [("mart_doc", "id")])

    def _q_undoc(_info: Any, sql_text: str, **_kw: Any) -> dict[str, Any]:
        if "FROM system.tables" in sql_text and "SORTING_KEY" in sql_text:
            return {"data": [{"sorting_key": "id"}]}
        if "FROM system.tables" in sql_text:
            return {
                "data": [
                    {"name": "mart_doc", "engine": "MergeTree"},
                    {"name": "mart_undoc", "engine": "MergeTree"},
                ]
            }
        if "FROM system.columns" in sql_text:
            return {"data": [{"name": "id", "type": "UInt64"}]}
        if "count() AS cnt" in sql_text:
            return {"data": [{"cnt": "1"}]}
        return {"data": [{"k_null": "0", "key_str": "1", "hs": "1", "hp": "1"}]}

    bd = ClickHouseShadowBackend(
        proj,
        url="http://u:ch-secret@127.0.0.1:8123/prod_shop",
        lineage_adapter=object(),  # type: ignore[arg-type]
        query_fn=_q_undoc,
    )
    ctx_d = ShadowContext(
        run_id="d1",
        backend_name="clickhouse",
        worktree_dir=repo,
        shadow_root=tmp_path / "srd",
        shadow_schema="shadow_run_1",
        metadata={"prod_database": "prod_shop"},
    )
    assert [d.table_name for d in bd.diff_against_prod(ctx_d)] == ["mart_doc", "mart_undoc"]

    monkeypatch.setattr(ch, "discover_mart_diff_targets", lambda _la: [])

    def _q_case(_info: Any, sql_text: str, **_kw: Any) -> dict[str, Any]:
        if "FROM system.tables" in sql_text and "prod_shop" in sql_text:
            return {"data": [{"name": "Mart_Revenue", "engine": "MergeTree"}]}
        if "FROM system.tables" in sql_text and "shadow_run_1" in sql_text:
            return {"data": [{"name": "mart_revenue", "engine": "MergeTree"}]}
        if "FROM system.columns" in sql_text:
            if "database = 'shadow_run_1'" in sql_text and "table = 'Mart_Revenue'" in sql_text:
                return {"data": []}
            return {"data": [{"name": "id", "type": "UInt64"}]}
        return {"data": []}

    bc = ClickHouseShadowBackend(
        proj, url="http://u:ch-secret@127.0.0.1:8123/prod_shop", query_fn=_q_case
    )
    case_diffs = bc.diff_against_prod(ctx_d)
    assert [d.table_name for d in case_diffs] == ["Mart_Revenue"]


def test_resolve_clickhouse_connection_skips_unused_profile_schema_and_empty_port(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r1 = tmp_path / "r1"
    _write_manifest_repo(r1, backend="clickhouse")
    (r1 / "profiles.yml").write_text(
        """ch_shop:
  target: prod
  outputs:
    prod:
      type: clickhouse
      host: h
      schema: "{{ env_var('UNSET_CH_DB') }}"
""",
        encoding="utf-8",
    )
    monkeypatch.delenv("UNSET_CH_DB", raising=False)
    info1 = resolve_clickhouse_connection(
        discover_project(r1), url="http://u:p@127.0.0.1:8123/prod_shop"
    )
    assert info1.prod_database == "prod_shop"

    r2 = tmp_path / "r2"
    _write_manifest_repo(r2, backend="clickhouse")
    (r2 / "profiles.yml").write_text(
        """ch_shop:
  target: prod
  outputs:
    prod:
      type: clickhouse
      host: h
      port: "{{ env_var('CH_PORT', '') }}"
      schema: prod_shop
""",
        encoding="utf-8",
    )
    monkeypatch.delenv("CH_PORT", raising=False)
    monkeypatch.delenv("DATAOPS_CLICKHOUSE_URL", raising=False)
    info2 = resolve_clickhouse_connection(discover_project(r2))
    assert info2.port == 8123


def test_runner_and_tool_registry_wire_clickhouse_adapter_and_dialect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.core.runner import RunRuntimeConfig, assemble_run_runtime
    from src.hooks.policy_rbac import PolicyRbacHook
    from src.hooks.sql_guard import SqlGuardHook
    from src.tools.registry import ToolRegistry

    repo = tmp_path / "repo"
    runs_dir = tmp_path / "runs"
    _write_manifest_repo(repo, backend="clickhouse", sql_dialect="clickhouse", max_scan_rows=500)
    replay_file = tmp_path / "replay.json"
    replay_file.write_text(json.dumps([{"text": "ok", "tool_calls": []}]), encoding="utf-8")
    monkeypatch.setenv("DATAOPS_CLICKHOUSE_URL", "http://default:secret@127.0.0.1:8123/prod_shop")

    rt = assemble_run_runtime(
        RunRuntimeConfig(
            workspace=repo,
            runs_dir=runs_dir,
            provider="fake_replay",
            role="de",
            resolution_mode="diagnosis_only",
            replay_script_path=replay_file,
        ),
        run_id="ch_rt_1",
    )
    adapter = rt.loop.tool_registry.storage_adapter
    assert isinstance(adapter, ClickHouseAdapter)
    assert adapter.cost_guard.max_rows == 500
    assert any(
        isinstance(h, SqlGuardHook) and h.dialect == "clickhouse"
        for h in rt.loop.hooks.pre_tool_hooks
    )
    assert any(
        isinstance(h, PolicyRbacHook) and h.dialect == "clickhouse"
        for h in rt.loop.hooks.pre_tool_hooks
    )

    _rec, q_fn = _fake_query_engine(est_rows=10, est_bytes=64)
    ch_reg = ToolRegistry(
        workspace_dir=repo,
        storage_adapter=ClickHouseAdapter(
            "http://default:secret@127.0.0.1:8123/prod_shop",
            cost_guard=ClickHouseCostGuard(max_rows=500),
            query_fn=q_fn,
        ),
    )
    ok_res = ch_reg._tool_run_sql_readonly({"sql": "SELECT 1", "engine": "clickhouse"})
    assert not ok_res.is_error
    assert json.loads(ok_res.output)["row_count"] == 1

    wrong_reg = ToolRegistry(workspace_dir=repo, storage_adapter=None)
    err_res = wrong_reg._tool_run_sql_readonly({"sql": "SELECT 1", "engine": "clickhouse"})
    assert err_res.is_error
    assert "ClickHouseAdapter is not configured" in err_res.output


def test_r2_selected_fixes_red_regression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.adapters import clickhouse_adapter as ch
    from src.adapters._shadow_models import ShadowContext
    from src.core.runner import RunRuntimeConfig, assemble_run_runtime
    from src.hooks.policy_rbac import PolicyRbacHook
    from src.hooks.sql_guard import SqlGuardHook
    from src.tools.registry import ToolRegistry

    # #6: ORDER BY format, csv must NOT be truncated.
    assert (
        ch._prepare_estimatable_sql("SELECT sum(amount) FROM orders ORDER BY format, csv")
        == "SELECT sum(amount) FROM orders ORDER BY format, csv"
    )

    # #9: JSON exponent overflow 1e999 must be rejected as invalid JSON.
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    def _serve_overflow() -> None:
        conn, _ = srv.accept()
        conn.recv(4096)
        body = b'{"meta":[{"name":"x"}],"data":[{"x":1e999}],"rows":1}'
        conn.sendall(
            f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
            + body
        )
        conn.close()
        srv.close()

    Thread(target=_serve_overflow, daemon=True).start()
    with pytest.raises(ClickHouseError, match="invalid JSON"):
        _default_http_query(
            ClickHouseConnectionInfo(host="127.0.0.1", port=port, prod_database="prod_shop"),
            "SELECT 1",
            timeout_seconds=1.0,
        )

    # #1: hook lexical forms, operation raw_code (on-run-start/end), and direct macro body.
    assert ch._hook_targets_protected_or_prod("DROP DATABASE prod_shop", "prod_shop") == "prod_shop"
    assert ch._hook_targets_protected_or_prod('DROP TABLE "prod_shop"."orders"', "prod_shop") == "prod_shop"
    assert ch._hook_targets_protected_or_prod("DROP TABLE prod_shop/*c*/.orders", "prod_shop") == "prod_shop"
    assert ch._hook_targets_protected_or_prod("INSERT INTO prod_shop_metrics.t SELECT 1", "prod_shop") is not None

    manifest_dir = tmp_path / "m_op"
    manifest_dir.mkdir()
    (manifest_dir / "manifest.json").write_text(
        json.dumps(
            {
                "nodes": {
                    "operation.demo.on_run_start": {
                        "name": "on_run_start",
                        "resource_type": "operation",
                        "schema": "shadow_r1",
                        "raw_code": "INSERT INTO prod_shop.t SELECT 1",
                        "config": {},
                    },
                    "model.demo.m": {
                        "name": "m",
                        "resource_type": "model",
                        "schema": "shadow_r1",
                        "config": {
                            "materialized": "table",
                            "pre-hook": [{"sql": "{{ drop_it() }}"}],
                        },
                    },
                },
                "macros": {
                    "macro.demo.drop_it": {
                        "name": "drop_it",
                        "macro_sql": "{% macro drop_it() %}DROP TABLE prod_shop.orders{% endmacro %}",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    op_violations = _validate_dbt_manifest_isolation(manifest_dir, "shadow_r1", "prod_shop")
    assert len(op_violations) == 2

    # #2: Failed manifest validation must NOT populate child_databases or DROP unowned DBs.
    repo = tmp_path / "repo"
    _write_manifest_repo(repo, backend="clickhouse", max_scan_rows=1000)
    proj = discover_project(repo)
    drops: list[str] = []

    def _q_inj(_info: Any, sql_text: str, **_kw: Any) -> dict[str, Any]:
        if sql_text.startswith("DROP DATABASE"):
            drops.append(sql_text)
        return {"data": []}

    b_inj = ClickHouseShadowBackend(
        proj,
        url="http://u:ch-pw@127.0.0.1:8123/prod_shop",
        dbt_executor=lambda _d, _p, _s, args: subprocess.CompletedProcess(args, 0, "ok", ""),
        query_fn=_q_inj,
    )
    ctx_inj = ShadowContext(
        run_id="inj",
        backend_name="clickhouse",
        worktree_dir=repo,
        shadow_root=tmp_path / "sr_inj",
        shadow_schema="shadow_inj",
        metadata={"cloned_relations": ["raw_orders"], "prod_database": "prod_shop", "dbt_started": False},
    )
    tgt_inj = ctx_inj.shadow_root / "_dbt_target"
    tgt_inj.mkdir(parents=True)
    (tgt_inj / "manifest.json").write_text(
        json.dumps(
            {
                "nodes": {
                    "model.ch.leak": {"name": "leak", "resource_type": "model", "schema": "prod_shop", "config": {"materialized": "table"}},
                    "model.ch.victim": {"name": "victim", "resource_type": "model", "schema": "shadow_inj_victim", "config": {"materialized": "table"}},
                    "model.ch.dis": {"name": "dis", "resource_type": "model", "schema": "shadow_inj_disabled", "config": {"enabled": False, "materialized": "table"}},
                }
            }
        ),
        encoding="utf-8",
    )
    res_inj = b_inj.execute_subset(
        ctx_inj,
        changed_files=["models/m.sql"],
        affected=AffectedSubgraph(changed_paths=[], spark_jobs=[], dbt_models=["m"], affected_assets=["m"]),
    )
    assert not res_inj.passed
    assert not ctx_inj.metadata.get("child_databases")
    b_inj.teardown(ctx_inj)
    assert drops == ["DROP DATABASE IF EXISTS `shadow_inj` SYNC"]

    # #5: execute_subset cost guard must include cloned child DB tables.
    def _q_cg(_info: Any, sql_text: str, **_kw: Any) -> dict[str, Any]:
        upper = sql_text.upper()
        if "FROM SYSTEM.TABLES" in upper and "'shadow_cg_metrics'" in sql_text:
            return {"data": [{"name": "big_metrics", "engine": "MergeTree"}]}
        if "FROM SYSTEM.PARTS" in upper:
            if "'shadow_cg_metrics'" in sql_text:
                return {"data": [{"rows": "1000000", "bytes": "4096"}]}
            return {"data": [{"rows": "10", "bytes": "100"}]}
        return {"data": []}

    b_cg = ClickHouseShadowBackend(
        proj,
        url="http://u:ch-pw@127.0.0.1:8123/prod_shop",
        dbt_executor=lambda _d, _p, _s, args: subprocess.CompletedProcess(args, 0, "ok", ""),
        query_fn=_q_cg,
    )
    ctx_cg = ShadowContext(
        run_id="cg",
        backend_name="clickhouse",
        worktree_dir=repo,
        shadow_root=tmp_path / "sr_cg",
        shadow_schema="shadow_cg",
        metadata={
            "cloned_relations": ["raw_orders"],
            "cloned_schema_pairs": [["prod_shop", "shadow_cg"], ["prod_shop_metrics", "shadow_cg_metrics"]],
            "child_databases": ["shadow_cg_metrics"],
            "prod_database": "prod_shop",
        },
    )
    ctx_cg.shadow_root.mkdir()
    res_cg = b_cg.execute_subset(
        ctx_cg,
        changed_files=["models/m.sql"],
        affected=AffectedSubgraph(changed_paths=[], spark_jobs=[], dbt_models=["m"], affected_assets=["m"]),
    )
    assert not res_cg.passed
    assert any("cost guard" in r.lower() for r in res_cg.failure_reasons)

    # #8: teardown must continue dropping remaining DBs even if one child DB name is invalid.
    td_drops: list[str] = []
    b_td = ClickHouseShadowBackend(
        proj,
        url="http://u:ch-pw@127.0.0.1:8123/prod_shop",
        query_fn=lambda _i, s, **_k: td_drops.append(s) or {"data": []},
    )
    ctx_td = ShadowContext(
        run_id="td",
        backend_name="clickhouse",
        worktree_dir=repo,
        shadow_root=tmp_path / "sr_td",
        shadow_schema="shadow_td",
        metadata={
            "prod_database": "prod_shop",
            "child_databases": ["shadow_td_bad\nname", "shadow_td_good"],
        },
    )
    ctx_td.shadow_root.mkdir()
    with pytest.raises(ClickHouseError, match="Invalid ClickHouse identifier"):
        b_td.teardown(ctx_td)
    assert td_drops == [
        "DROP DATABASE IF EXISTS `shadow_td` SYNC",
        "DROP DATABASE IF EXISTS `shadow_td_good` SYNC",
    ]
    assert ctx_td.shadow_root.exists()

    # #7: backend=duckdb forces duckdb dialect; explicit engine=duckdb rejects ClickHouseAdapter.
    dk_repo = tmp_path / "dk_repo"
    _write_manifest_repo(dk_repo, backend="duckdb", sql_dialect="clickhouse")
    replay = tmp_path / "replay.json"
    replay.write_text(json.dumps([{"text": "ok", "tool_calls": []}]), encoding="utf-8")
    monkeypatch.delenv("DATAOPS_CLICKHOUSE_URL", raising=False)
    rt_dk = assemble_run_runtime(
        RunRuntimeConfig(
            workspace=dk_repo,
            runs_dir=tmp_path / "runs_dk",
            provider="fake_replay",
            role="de",
            resolution_mode="diagnosis_only",
            replay_script_path=replay,
        ),
        run_id="dk_1",
    )
    assert any(isinstance(h, SqlGuardHook) and h.dialect == "duckdb" for h in rt_dk.loop.hooks.pre_tool_hooks)
    assert any(isinstance(h, PolicyRbacHook) and h.dialect == "duckdb" for h in rt_dk.loop.hooks.pre_tool_hooks)

    ch_reg = ToolRegistry(
        workspace_dir=repo,
        storage_adapter=ClickHouseAdapter(
            "http://u:ch-pw@127.0.0.1:8123/prod_shop",
            query_fn=lambda *_a, **_k: {"data": [{"v": 1}]},
        ),
    )
    ch_ok = ch_reg._tool_run_sql_readonly({"sql": "SELECT 1"})
    assert not ch_ok.is_error, ch_ok.output
    ch_none_ok = ch_reg._tool_run_sql_readonly({"sql": "SELECT 1", "engine": None})
    assert not ch_none_ok.is_error, ch_none_ok.output
    ch_empty_ok = ch_reg._tool_run_sql_readonly({"sql": "SELECT 1", "engine": "  "})
    assert not ch_empty_ok.is_error, ch_empty_ok.output
    dk_err = ch_reg._tool_run_sql_readonly({"sql": "SELECT 1", "engine": "duckdb"})
    assert dk_err.is_error
    assert "DuckDBAdapter is not configured" in dk_err.output
    ch_false_err = ch_reg._tool_run_sql_readonly({"sql": "SELECT 1", "engine": False})
    assert ch_false_err.is_error
    assert "Unsupported SQL engine" in ch_false_err.output

    from src.adapters.base import SqlQueryResult
    from src.adapters.postgres_adapter import PostgresAdapter

    pg_adapter = PostgresAdapter("postgresql://postgres@localhost:5432/postgres")
    monkeypatch.setattr(
        pg_adapter,
        "execute_readonly",
        lambda sql_text: SqlQueryResult(
            sql=sql_text, columns=["v"], rows=[[1]], row_count=1, duration_ms=0.1
        ),
    )
    pg_reg = ToolRegistry(workspace_dir=repo, storage_adapter=pg_adapter)
    pg_ok = pg_reg._tool_run_sql_readonly({"sql": "SELECT 1"})
    assert not pg_ok.is_error, pg_ok.output
    pg_dk_err = pg_reg._tool_run_sql_readonly({"sql": "SELECT 1", "engine": "duckdb"})
    assert pg_dk_err.is_error
    assert "DuckDBAdapter is not configured" in pg_dk_err.output


@_SKIP_LIVE_CH
def test_clickhouse_container_live_e2e(tmp_path: Path) -> None:
    repo = tmp_path / "ch_repo"
    runs_dir = tmp_path / "runs"
    _write_manifest_repo(
        repo, backend="clickhouse", sql_dialect="clickhouse", max_scan_rows=100_000
    )
    (repo / "models" / "staging" / "stg_orders.sql").write_text(
        "SELECT order_id, customer_id, amount FROM {{ target.schema }}.raw_orders\n",
        encoding="utf-8",
    )
    (repo / "models" / "marts" / "mart_revenue.sql").write_text(
        """{{ config(materialized='table', order_by='customer_id') }}
SELECT
    customer_id,
    toInt64(sum(amount)) AS total_amount
FROM {{ ref('stg_orders') }}
GROUP BY customer_id
""",
        encoding="utf-8",
    )
    (repo / "models" / "marts" / "schema.yml").write_text(
        """version: 2
models:
  - name: mart_revenue
    columns:
      - name: customer_id
        tests:
          - not_null
          - unique
""",
        encoding="utf-8",
    )

    project = discover_project(repo)
    info = resolve_clickhouse_connection(project, url=_LIVE_URL)
    prod_db = info.prod_database

    def _exec(sql_text: str, *, database: str = prod_db, readonly: bool = False) -> dict[str, Any]:
        return _default_http_query(
            info,
            sql_text,
            database=database,
            settings={"readonly": 1} if readonly else None,
            timeout_seconds=30.0,
        )

    _exec(f"CREATE DATABASE IF NOT EXISTS `{prod_db}` ENGINE = Atomic", database="default")
    _exec(f"DROP TABLE IF EXISTS `{prod_db}`.`raw_orders` SYNC")
    _exec(f"DROP TABLE IF EXISTS `{prod_db}`.`mart_revenue` SYNC")
    _exec(
        f"CREATE TABLE `{prod_db}`.`raw_orders` "
        "(order_id UInt64, customer_id UInt64, amount Int64) "
        "ENGINE = MergeTree ORDER BY order_id"
    )
    _exec(
        f"INSERT INTO `{prod_db}`.`raw_orders` "
        "SELECT number AS order_id, toUInt64((number % 5) + 1) AS customer_id, "
        "toInt64(10) AS amount FROM numbers(10000)"
    )
    _exec(
        f"CREATE TABLE `{prod_db}`.`mart_revenue` "
        "(customer_id UInt64, total_amount Int64) "
        "ENGINE = MergeTree ORDER BY customer_id"
    )
    # Seed intentionally stale total_amount for customer_id 1 and 2 so diff must catch both.
    _exec(
        f"INSERT INTO `{prod_db}`.`mart_revenue` VALUES "
        "(1, 19999), (2, 19999), (3, 20000), (4, 20000), (5, 20000)"
    )

    def _prod_snapshot() -> dict[str, Any]:
        tbls = _exec(
            "SELECT name FROM system.tables "
            f"WHERE database = '{prod_db}' ORDER BY name",
            database="system",
            readonly=True,
        )["data"]
        mart = _exec(
            f"SELECT customer_id, total_amount FROM `{prod_db}`.`mart_revenue` ORDER BY customer_id",
            readonly=True,
        )["data"]
        orders_cnt = _exec(
            f"SELECT count() AS cnt FROM `{prod_db}`.`raw_orders`", readonly=True
        )["data"]
        return {"tables": tbls, "mart": mart, "orders_cnt": orders_cnt}

    before = _prod_snapshot()

    # 1. Pre-execution cost guard rejects over-budget SELECT (rows and bytes) with zero execution.
    for label, guard, match in (
        ("rows", ClickHouseCostGuard(max_rows=500), "estimated rows"),
        ("bytes", ClickHouseCostGuard(max_bytes=1), "estimated bytes"),
    ):
        probe_tag = f"cost_guard_{label}_{uuid4().hex}"
        guarded_adapter = ClickHouseAdapter(_LIVE_URL, cost_guard=guard)
        # Use sum(amount) rather than count() because ClickHouse optimize_trivial_count_query=1
        # serves MergeTree count() from metadata with 0 estimated scanned rows.
        with pytest.raises(ClickHouseCostGuardError, match=match):
            guarded_adapter.execute_readonly(
                f"SELECT /* {probe_tag} */ sum(amount) FROM `{prod_db}`.`raw_orders`"
            )
        _exec("SYSTEM FLUSH LOGS", database="system")
        qlog = _exec(
            "SELECT "
            "countIf(NOT startsWith(trimLeft(query), 'EXPLAIN ')) AS executed_cnt, "
            "countIf(startsWith(trimLeft(query), 'EXPLAIN ')) AS explain_cnt "
            "FROM system.query_log "
            f"WHERE type = 'QueryFinish' AND query LIKE '%{probe_tag}%'",
            database="system",
            readonly=True,
        )["data"]
        assert int(qlog[0]["executed_cnt"]) == 0, f"Over-budget {label} query executed! {qlog}"
        assert int(qlog[0]["explain_cnt"]) >= 1, f"Missing EXPLAIN ESTIMATE audit row! {qlog}"

    # 2. Full ClickHouseShadowBackend prepare -> dbt build/test -> diff -> teardown.
    backend = ClickHouseShadowBackend(project, url=_LIVE_URL)
    run_id = f"ch_e2e_{uuid4().hex[:8]}"
    ctx = None
    total_start = time.monotonic()
    try:
        ctx = backend.prepare_shadow(run_id, repo, runs_dir)
        assert ctx.shadow_schema is not None
        exec_result = backend.execute_subset(
            ctx,
            changed_files=["models/staging/stg_orders.sql", "models/marts/mart_revenue.sql"],
            affected=AffectedSubgraph(
                changed_paths=["models/staging/stg_orders.sql", "models/marts/mart_revenue.sql"],
                spark_jobs=[],
                dbt_models=["stg_orders", "mart_revenue"],
                affected_assets=["stg_orders", "mart_revenue"],
            ),
        )
        assert exec_result.passed, (
            f"dbt shadow failed: {exec_result.failure_reasons}\n"
            f"stdout={exec_result.dbt_stdout}\nstderr={exec_result.dbt_stderr}"
        )
        diffs = backend.diff_against_prod(ctx)
        mart_diffs = [d for d in diffs if d.table_name == "mart_revenue"]
        assert len(mart_diffs) == 1
        assert mart_diffs[0].changed_keys == ["1", "2"]
        assert mart_diffs[0].added_keys == []
        assert mart_diffs[0].removed_keys == []
        assert not mart_diffs[0].is_identical
    finally:
        teardown_start = time.monotonic()
        if ctx is not None:
            shadow_db_name = ctx.shadow_schema
            backend.teardown(ctx)
            teardown_elapsed = time.monotonic() - teardown_start
        else:
            shadow_db_name = None
            teardown_elapsed = 0.0
        total_elapsed = time.monotonic() - total_start

    print(
        f"ClickHouse live E2E timings: total={total_elapsed:.3f}s "
        f"(limit<180s), teardown={teardown_elapsed:.3f}s (limit<30s)"
    )
    assert total_elapsed < 180.0
    assert teardown_elapsed < 30.0
    if shadow_db_name is not None:
        dbs = _exec(
            f"SELECT name FROM system.databases WHERE name = '{shadow_db_name}'",
            database="system",
            readonly=True,
        )["data"]
        assert dbs == [], f"Shadow database still exists after teardown: {dbs}"
    assert _prod_snapshot() == before
    _exec(f"DROP TABLE IF EXISTS `{prod_db}`.`raw_orders` SYNC")
    _exec(f"DROP TABLE IF EXISTS `{prod_db}`.`mart_revenue` SYNC")
