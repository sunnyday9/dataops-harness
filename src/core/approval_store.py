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
import stat
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field, ValidationError, field_validator

DATAOPS_HARNESS_LOCK_DIR = "DATAOPS_HARNESS_LOCK_DIR"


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


class ApprovalDecisionIntent(BaseModel):
    """Durable two-phase intent persisted before approval side effects."""

    run_id: str
    incident_id: str
    approval_packet_hash: str
    nonce: str
    decision: Literal["approve", "reject"]
    actor: str
    channel: str
    reason: str | None = None
    decided_at: str
    rejection_count_before: int | None = None
    max_turns_before: int | None = None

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


def _is_git_dir(path: Path) -> bool:
    return path.is_dir() and (path / "HEAD").is_file() and (path / "objects").is_dir()


def _git_metadata_lock_dir(resolved_target: Path) -> Path | None:
    candidates = [resolved_target, *resolved_target.parents]
    if not resolved_target.is_dir():
        candidates = list(resolved_target.parents)
    for candidate in candidates:
        if _is_git_dir(candidate):
            return candidate / ".locks"
        marker = candidate / ".git"
        if marker.is_dir():
            if _is_git_dir(marker):
                return marker / ".locks"
            continue
        if marker.is_file():
            try:
                first_line = marker.read_text(encoding="utf-8").splitlines()[0]
            except (OSError, IndexError, UnicodeDecodeError):
                continue
            if not first_line.startswith("gitdir:"):
                continue
            git_dir = Path(first_line.split(":", 1)[1].strip())
            if not git_dir.is_absolute():
                git_dir = candidate / git_dir
            git_dir = git_dir.resolve()
            commondir_file = git_dir / "commondir"
            if commondir_file.is_file():
                try:
                    common = commondir_file.read_text(encoding="utf-8").strip()
                except OSError:
                    common = ""
                if common:
                    resolved_common = (git_dir / common).resolve()
                    if _is_git_dir(resolved_common):
                        return resolved_common / ".locks"
            if _is_git_dir(git_dir):
                return git_dir / ".locks"
    return None


def lock_file_path(scope: str, target: str | Path) -> Path:
    """Return a co-located lock file path, creating its private lock directory."""
    if not scope or not scope.strip():
        raise ValueError("Lock scope must be a non-empty string.")

    resolved_target = Path(target).resolve()
    override = os.environ.get(DATAOPS_HARNESS_LOCK_DIR, "").strip()
    if override:
        raw_override = Path(override).expanduser()
        if raw_override.is_symlink():
            raise PermissionError(f"Lock directory must not be a symbolic link: {raw_override}")
        lock_dir = raw_override.resolve()
    else:
        git_lock_dir = _git_metadata_lock_dir(resolved_target)
        if git_lock_dir is not None:
            lock_dir = git_lock_dir
        elif resolved_target.is_dir():
            lock_dir = resolved_target / ".locks"
        else:
            lock_dir = resolved_target.parent / ".locks"

    if lock_dir.is_symlink():
        raise PermissionError(f"Lock directory must not be a symbolic link: {lock_dir}")
    lock_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    if lock_dir.is_symlink() or not lock_dir.is_dir():
        raise PermissionError(f"Lock directory is not a safe directory: {lock_dir}")
    if os.name == "posix":
        os.chmod(lock_dir, 0o700)

    digest = hashlib.sha256(str(resolved_target).encode("utf-8")).hexdigest()[:24]
    return lock_dir / f"{scope}-{digest}.lock"


def open_lock_file(lock_path: Path) -> int:
    """Open a regular, non-symlink lock file with 0o600 permissions."""
    if lock_path.is_symlink():
        raise PermissionError(f"Lock file must not be a symbolic link: {lock_path}")
    flags = os.O_CREAT | os.O_RDWR
    flags |= getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(str(lock_path), flags, 0o600)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise PermissionError(f"Lock file must not be a symbolic link: {lock_path}") from exc
        raise
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise PermissionError(f"Lock file is not a regular file: {lock_path}")
        if os.name == "posix":
            try:
                os.fchmod(fd, 0o600)
            except OSError:
                pass
    except BaseException:
        os.close(fd)
        raise
    return fd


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
    lock_path = lock_file_path(scope, resolved_target)
    fd = open_lock_file(lock_path)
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
        self.pending_dir = self.runs_dir / run_id / "approval_pending"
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

    def pending_intent_path(self, nonce: str) -> Path:
        digest = hashlib.sha256(nonce.encode("utf-8")).hexdigest()
        return self.pending_dir / f"{digest}.json"

    def get_pending_intent(self, nonce: str) -> ApprovalDecisionIntent | None:
        path = self.pending_intent_path(nonce)
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError:
            return None
        try:
            intent = ApprovalDecisionIntent.model_validate_json(raw)
        except (ValidationError, ValueError):
            return None
        return intent if intent.nonce == nonce else None

    def record_pending_intent(self, intent: ApprovalDecisionIntent) -> ApprovalDecisionIntent:
        if intent.run_id != self.run_id:
            raise ValueError(
                f"Decision intent run_id {intent.run_id!r} does not match store "
                f"run_id {self.run_id!r}."
            )
        path = self.pending_intent_path(intent.nonce)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(intent.model_dump_json())
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return intent

    def clear_pending_intent(self, nonce: str) -> None:
        try:
            self.pending_intent_path(nonce).unlink()
        except OSError:
            pass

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
    "DATAOPS_HARNESS_LOCK_DIR",
    "ApprovalDecisionIntent",
    "ApprovalDecisionRecord",
    "ApprovalStore",
    "FileApprovalStore",
    "exclusive_file_lock",
    "lock_file_path",
    "open_lock_file",
]
