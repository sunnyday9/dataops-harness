"""Persistence boundary for signed HiTL approval decision audit records.

This module owns durable decision storage. A future database-backed store can
implement the `ApprovalStore` protocol without changing decision application
logic. Queue or worker orchestration is intentionally outside this interface
and deferred.
"""

from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import math
import os
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field, ValidationError, field_validator


class ApprovalDecisionRecord(BaseModel):
    """Durable audit record for one applied signed approval decision."""

    run_id: str
    incident_id: str
    approval_packet_hash: str
    nonce: str
    decision: Literal["approve", "reject"]
    actor: str
    channel: str
    reason: str | None = None
    decided_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    outcome: dict[str, Any]

    @field_validator(
        "run_id",
        "incident_id",
        "approval_packet_hash",
        "nonce",
        "actor",
        "channel",
        "decided_at",
    )
    @classmethod
    def _require_non_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("must be a non-empty string")
        return value


@runtime_checkable
class ApprovalStore(Protocol):
    """Persistence boundary for idempotent approval decision records."""

    def get_decision(self, nonce: str) -> ApprovalDecisionRecord | None: ...

    def record_decision(self, record: ApprovalDecisionRecord) -> ApprovalDecisionRecord: ...


@contextmanager
def exclusive_file_lock(
    scope: str,
    target: str | Path,
    timeout_seconds: float = 30.0,
) -> Iterator[Path]:
    """Acquire an exclusive POSIX `flock` keyed by scope and target path."""
    if not scope or not scope.strip():
        raise ValueError("Lock scope must be a non-empty string.")
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError(f"timeout_seconds must be positive and finite, got {timeout_seconds}.")

    resolved_target = Path(target).resolve()
    digest = hashlib.sha256(str(resolved_target).encode("utf-8")).hexdigest()[:24]
    lock_dir = Path(tempfile.gettempdir()) / "dataops-harness-locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = (lock_dir / f"{scope}-{digest}.lock").resolve()

    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    deadline = time.monotonic() + timeout_seconds
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                    raise
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Timed out waiting for exclusive lock {scope!r} on "
                        f"{resolved_target} after {timeout_seconds:.2f}s"
                    ) from exc
                time.sleep(0.02)
        yield lock_path
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(fd)


class FileApprovalStore:
    """Append-only JSONL approval decision store with in-memory read caching."""

    def __init__(self, runs_dir: Path, run_id: str) -> None:
        self.runs_dir = runs_dir.resolve()
        self.run_id = run_id
        self.decisions_path = self.runs_dir / run_id / "approval_decisions.jsonl"
        self._index: dict[str, ApprovalDecisionRecord] | None = None
        self._stat_key: tuple[int, int] | None = None

    def _current_stat_key(self) -> tuple[int, int] | None:
        try:
            stat = self.decisions_path.stat()
        except FileNotFoundError:
            return None
        return (stat.st_mtime_ns, stat.st_size)

    def _parse_file(self) -> dict[str, ApprovalDecisionRecord]:
        index: dict[str, ApprovalDecisionRecord] = {}
        try:
            with self.decisions_path.open("r", encoding="utf-8", errors="replace") as handle:
                for raw_line in handle:
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    try:
                        parsed = json.loads(stripped)
                        if not isinstance(parsed, dict):
                            continue
                        record = ApprovalDecisionRecord.model_validate(parsed)
                    except (json.JSONDecodeError, ValidationError):
                        # Ignore malformed and crash-truncated JSONL lines.
                        continue
                    index.setdefault(record.nonce, record)
        except FileNotFoundError:
            pass
        return index

    def _ensure_cache(self) -> dict[str, ApprovalDecisionRecord]:
        key = self._current_stat_key()
        if self._index is None or key != self._stat_key:
            self._index = self._parse_file()
            self._stat_key = key
        return self._index

    def get_decision(self, nonce: str) -> ApprovalDecisionRecord | None:
        return self._ensure_cache().get(nonce)

    def record_decision(self, record: ApprovalDecisionRecord) -> ApprovalDecisionRecord:
        if record.run_id != self.run_id:
            raise ValueError(
                f"Decision record run_id {record.run_id!r} does not match store "
                f"run_id {self.run_id!r}."
            )

        with exclusive_file_lock("approval-decisions", self.decisions_path):
            index = self._ensure_cache()
            existing = index.get(record.nonce)
            if existing is not None:
                return existing

            self.decisions_path.parent.mkdir(parents=True, exist_ok=True)
            needs_separator = False
            try:
                if self.decisions_path.stat().st_size > 0:
                    with self.decisions_path.open("rb") as probe:
                        probe.seek(-1, os.SEEK_END)
                        needs_separator = probe.read(1) != b"\n"
            except FileNotFoundError:
                pass

            line = record.model_dump_json() + "\n"
            with self.decisions_path.open("ab") as handle:
                if needs_separator:
                    handle.write(b"\n")
                handle.write(line.encode("utf-8"))
                handle.flush()
                os.fsync(handle.fileno())

            updated = dict(index)
            updated[record.nonce] = record
            self._index = updated
            stat = self.decisions_path.stat()
            self._stat_key = (stat.st_mtime_ns, stat.st_size)
            return record


__all__ = [
    "ApprovalDecisionRecord",
    "ApprovalStore",
    "FileApprovalStore",
    "exclusive_file_lock",
]
