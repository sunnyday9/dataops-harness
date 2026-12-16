from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from src.core.approval_store import (
    ApprovalDecisionRecord,
    ApprovalStore,
    FileApprovalStore,
    exclusive_file_lock,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _record(
    nonce: str,
    *,
    run_id: str = "run-store",
    actor: str = "reviewer@example.com",
    channel: str = "cli",
    decision: str = "reject",
    reason: str | None = "Need stronger evidence",
    packet_hash: str = "a" * 64,
) -> ApprovalDecisionRecord:
    return ApprovalDecisionRecord(
        run_id=run_id,
        incident_id="INC-STORE",
        approval_packet_hash=packet_hash,
        nonce=nonce,
        decision=decision,  # type: ignore[arg-type]
        actor=actor,
        channel=channel,
        reason=reason,
        decided_at="2026-01-01T12:00:00+00:00",
        outcome={
            "status": "RUNNING",
            "rejection_count": 1,
            "max_turns": 28,
        },
    )


def test_persistence_roundtrip_and_protocol_shape(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    record = _record("nonce-1")
    store = FileApprovalStore(runs_dir, "run-store")
    assert isinstance(store, ApprovalStore)
    assert store.get_decision("nonce-1") is None

    stored = store.record_decision(record)
    assert stored == record
    assert store.decisions_path == (runs_dir / "run-store" / "approval_decisions.jsonl").resolve()
    assert store.decisions_path.is_file()

    fresh = FileApprovalStore(runs_dir, "run-store")
    loaded = fresh.get_decision("nonce-1")
    assert loaded == record
    assert loaded is not None
    assert loaded.actor == "reviewer@example.com"
    assert loaded.channel == "cli"
    assert loaded.approval_packet_hash == "a" * 64
    assert loaded.decided_at == "2026-01-01T12:00:00+00:00"
    assert loaded.outcome["rejection_count"] == 1

    line_count = len(store.decisions_path.read_text(encoding="utf-8").splitlines())
    assert line_count == 1


def test_duplicate_nonce_returns_existing_without_appending(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    first = _record("nonce-dup", actor="alice")
    duplicate = _record("nonce-dup", actor="bob", decision="approve", reason=None)

    store = FileApprovalStore(runs_dir, "run-store")
    assert store.record_decision(first) == first
    before_bytes = store.decisions_path.read_bytes()

    returned = store.record_decision(duplicate)
    assert returned == first
    assert store.decisions_path.read_bytes() == before_bytes

    fresh = FileApprovalStore(runs_dir, "run-store")
    assert fresh.get_decision("nonce-dup") == first
    assert len(store.decisions_path.read_text(encoding="utf-8").splitlines()) == 1


def test_wrong_run_id_rejected_without_writing(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    store = FileApprovalStore(runs_dir, "run-a")
    with pytest.raises(ValueError, match="run_id"):
        store.record_decision(_record("nonce-wrong-run", run_id="run-b"))
    assert not store.decisions_path.exists()


def test_malformed_and_truncated_lines_ignored_and_append_recovers(
    tmp_path: Path,
) -> None:
    runs_dir = tmp_path / "runs"
    store = FileApprovalStore(runs_dir, "run-store")
    first = _record("nonce-first")
    second = _record("nonce-second", decision="approve", reason=None)
    store.record_decision(first)

    # Simulate a crash-truncated trailing line with no terminating newline.
    with store.decisions_path.open("ab") as handle:
        handle.write(b'{"run_id": "run-store", "nonce": "trunc')
    with store.decisions_path.open("a", encoding="utf-8") as handle:
        handle.write("\n{not valid json\n")

    fresh = FileApprovalStore(runs_dir, "run-store")
    assert fresh.get_decision("nonce-first") == first
    assert fresh.get_decision("nonce-second") is None

    # Appending after the partial line must separate the tail and stay recoverable.
    assert store.record_decision(second) == second
    raw = store.decisions_path.read_bytes()
    assert b'{"run_id": "run-store", "nonce": "trunc\n' in raw

    reloaded = FileApprovalStore(runs_dir, "run-store")
    assert reloaded.get_decision("nonce-first") == first
    assert reloaded.get_decision("nonce-second") == second
    valid_lines = []
    for line in reloaded.decisions_path.read_text(encoding="utf-8").splitlines():
        try:
            valid_lines.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    assert [item["nonce"] for item in valid_lines] == ["nonce-first", "nonce-second"]


def test_exclusive_file_lock_serializes_threads(tmp_path: Path) -> None:
    target = tmp_path / "locked-target"
    active = 0
    max_active = 0
    guard = threading.Lock()
    barrier = threading.Barrier(4)

    def worker() -> None:
        nonlocal active, max_active
        barrier.wait()

        def critical() -> None:
            nonlocal active, max_active
            with guard:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.01)
            with guard:
                active -= 1

        with exclusive_file_lock("test-scope", target, timeout_seconds=5.0):
            critical()

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(worker) for _ in range(4)]
        for future in futures:
            future.result()
    assert max_active == 1


def test_concurrent_appends_from_multiple_threads_and_stores(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    run_id = "run-concurrent"
    worker_count = 8
    barrier = threading.Barrier(worker_count + 3)
    duplicate = _record("nonce-dup", run_id=run_id, actor="dup-actor")

    def append_distinct(index: int) -> ApprovalDecisionRecord:
        barrier.wait()
        store = FileApprovalStore(runs_dir, run_id)
        record = _record(f"nonce-{index}", run_id=run_id, actor=f"actor-{index}")
        return store.record_decision(record)

    def append_duplicate() -> ApprovalDecisionRecord:
        barrier.wait()
        store = FileApprovalStore(runs_dir, run_id)
        return store.record_decision(duplicate)

    with ThreadPoolExecutor(max_workers=worker_count + 3) as pool:
        distinct_futures = [pool.submit(append_distinct, i) for i in range(worker_count)]
        duplicate_futures = [pool.submit(append_duplicate) for _ in range(3)]
        distinct_results = [f.result() for f in distinct_futures]
        duplicate_results = [f.result() for f in duplicate_futures]

    assert all(result == duplicate for result in duplicate_results)
    assert {result.nonce for result in distinct_results} == {
        f"nonce-{i}" for i in range(worker_count)
    }

    fresh = FileApprovalStore(runs_dir, run_id)
    lines = [
        json.loads(line)
        for line in fresh.decisions_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == worker_count + 1
    assert sorted(item["nonce"] for item in lines) == sorted(
        [*(f"nonce-{i}" for i in range(worker_count)), "nonce-dup"]
    )
    for i in range(worker_count):
        loaded = fresh.get_decision(f"nonce-{i}")
        assert loaded is not None and loaded.actor == f"actor-{i}"
    assert fresh.get_decision("nonce-dup") == duplicate


def test_perf_probe_10k_stored_decisions_1000_lookups_p95_under_50ms(
    tmp_path: Path,
) -> None:
    runs_dir = tmp_path / "runs"
    run_id = "run-perf"
    decisions_path = runs_dir / run_id / "approval_decisions.jsonl"
    decisions_path.parent.mkdir(parents=True)
    with decisions_path.open("w", encoding="utf-8") as handle:
        for i in range(10_000):
            record = _record(
                f"nonce-{i}",
                run_id=run_id,
                actor=f"actor-{i % 17}",
                decision="approve" if i % 2 == 0 else "reject",
                reason=None if i % 2 == 0 else f"reason-{i}",
                packet_hash=f"{i:064x}",
            )
            handle.write(record.model_dump_json() + "\n")

    store = FileApprovalStore(runs_dir, run_id)
    latencies_ms: list[float] = []
    for i in range(1_001):
        nonce = f"nonce-{(i * 10) % 10_000}"
        start = time.perf_counter()
        found = store.get_decision(nonce)
        latencies_ms.append((time.perf_counter() - start) * 1000.0)
        assert found is not None and found.nonce == nonce

    latencies_ms.sort()
    p95 = latencies_ms[int(0.95 * len(latencies_ms)) - 1]
    assert p95 < 50.0, f"p95 lookup latency {p95:.3f} ms exceeded 50 ms"


def test_two_process_record_and_read_sees_cross_process_writes(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    run_id = "run-two-process"
    parent_store = FileApprovalStore(runs_dir, run_id)
    assert parent_store.get_decision("nonce-proc") is None

    record_script = (
        "import json\n"
        "from pathlib import Path\n"
        "from src.core.approval_store import ApprovalDecisionRecord, FileApprovalStore\n"
        f"store = FileApprovalStore(Path({str(runs_dir)!r}), {run_id!r})\n"
        "record = ApprovalDecisionRecord(\n"
        f"    run_id={run_id!r},\n"
        "    incident_id='INC-PROC',\n"
        "    approval_packet_hash='b' * 64,\n"
        "    nonce='nonce-proc',\n"
        "    decision='approve',\n"
        "    actor='process-writer',\n"
        "    channel='cli',\n"
        "    reason='approved in child process',\n"
        "    decided_at='2026-01-01T12:00:00+00:00',\n"
        "    outcome={'status': 'RESOLVED'},\n"
        ")\n"
        "print(store.record_decision(record).model_dump_json())\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", record_script],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    written = json.loads(proc.stdout)
    assert written["nonce"] == "nonce-proc"

    # A store created before the child write sees the new record via stat-key refresh.
    seen = parent_store.get_decision("nonce-proc")
    assert seen is not None
    assert seen.actor == "process-writer"
    assert seen.outcome == {"status": "RESOLVED"}

    read_script = (
        "from pathlib import Path\n"
        "from src.core.approval_store import FileApprovalStore\n"
        f"store = FileApprovalStore(Path({str(runs_dir)!r}), {run_id!r})\n"
        "record = store.get_decision('nonce-proc')\n"
        "assert record is not None\n"
        "print(record.model_dump_json())\n"
    )
    read_proc = subprocess.run(
        [sys.executable, "-c", read_script],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert read_proc.returncode == 0, read_proc.stderr
    read_back = json.loads(read_proc.stdout)
    assert read_back == written
