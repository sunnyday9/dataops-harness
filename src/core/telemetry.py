from __future__ import annotations

import json
import os
import re
import secrets
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

from src.core.context import RunState

_TRACE_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_SPAN_ID_RE = re.compile(r"^[0-9a-f]{16}$")


class SpanStatus(BaseModel):
    """OpenTelemetry-compatible span completion status."""

    code: Literal["OK", "ERROR", "UNSET"] = "UNSET"
    message: str = ""


class SpanEvent(BaseModel):
    """Timestamped structured event attached to a span."""

    name: str
    time_unix_nano: int
    attributes: dict[str, Any] = Field(default_factory=dict)


class OtelSpan(BaseModel):
    """OpenTelemetry-compatible JSONL span exported per operation in a Run."""

    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    name: str
    kind: Literal["INTERNAL", "CLIENT", "SERVER"] = "INTERNAL"
    start_time_unix_nano: int
    end_time_unix_nano: int
    duration_ms: float
    attributes: dict[str, Any] = Field(default_factory=dict)
    events: list[SpanEvent] = Field(default_factory=list)
    status: SpanStatus = Field(default_factory=SpanStatus)
    resource: dict[str, Any] = Field(
        default_factory=lambda: {"service.name": "dataops-harness"}
    )

    @field_validator("trace_id")
    @classmethod
    def _validate_trace_id(cls, value: str) -> str:
        if not _TRACE_ID_RE.fullmatch(value):
            raise ValueError(
                f"trace_id must be 32 lowercase hex characters, got {value!r}."
            )
        return value

    @field_validator("span_id")
    @classmethod
    def _validate_span_id(cls, value: str) -> str:
        if not _SPAN_ID_RE.fullmatch(value):
            raise ValueError(
                f"span_id must be 16 lowercase hex characters, got {value!r}."
            )
        return value

    @field_validator("parent_span_id")
    @classmethod
    def _validate_parent_span_id(cls, value: str | None) -> str | None:
        if value is not None and not _SPAN_ID_RE.fullmatch(value):
            raise ValueError(
                f"parent_span_id must be 16 lowercase hex characters, got {value!r}."
            )
        return value


def new_trace_id() -> str:
    """Return a 32-character lowercase hexadecimal W3C/OTel trace identifier."""
    return uuid.uuid4().hex


def new_span_id() -> str:
    """Return a 16-character lowercase hexadecimal W3C/OTel span identifier."""
    return secrets.token_hex(8)


def now_unix_nano() -> int:
    """Return current UTC wall-clock time in nanoseconds since epoch."""
    return time.time_ns()


def get_or_create_trace_id(
    state: RunState,
    *,
    exporter: JsonlTraceExporter | None = None,
) -> str:
    """Return the Run's persistent 32-hex trace_id, reusing existing traces or generating once."""
    existing = state.metadata.get("trace_id")
    if isinstance(existing, str) and _TRACE_ID_RE.fullmatch(existing):
        return existing
    if exporter is not None:
        existing_spans = exporter.read_spans()
        if existing_spans:
            trace_id = existing_spans[0].trace_id
            state.metadata["trace_id"] = trace_id
            return trace_id
    trace_id = new_trace_id()
    state.metadata["trace_id"] = trace_id
    return trace_id


class JsonlTraceExporter:
    """Append-only fsynced JSONL span exporter stored alongside Run checkpoints."""

    def __init__(self, runs_dir: Path, run_id: str) -> None:
        self.runs_dir = runs_dir.resolve()
        self.run_id = run_id
        self.traces_path = self.runs_dir / run_id / "traces.jsonl"

    def export(self, span: OtelSpan) -> None:
        """Append one validated `OtelSpan` as a compact JSON line and fsync."""
        self.traces_path.parent.mkdir(parents=True, exist_ok=True)
        line = (
            json.dumps(
                span.model_dump(mode="json"),
                ensure_ascii=False,
                separators=(",", ":"),
            )
            + "\n"
        )
        with self.traces_path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())

    def read_spans(self) -> list[OtelSpan]:
        """Read all valid exported spans, tolerating incomplete trailing crash lines."""
        if not self.traces_path.is_file():
            return []
        spans: list[OtelSpan] = []
        with self.traces_path.open("r", encoding="utf-8", errors="replace") as handle:
            for raw_line in handle:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    parsed = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if not isinstance(parsed, dict):
                    continue
                try:
                    spans.append(OtelSpan.model_validate(parsed))
                except ValidationError:
                    continue
        return spans


class SpanRecorder:
    """Mutable recorder accumulating span metadata before exporting an `OtelSpan`."""

    def __init__(
        self,
        *,
        trace_id: str,
        name: str,
        parent_span_id: str | None = None,
        kind: Literal["INTERNAL", "CLIENT", "SERVER"] = "INTERNAL",
        attributes: dict[str, Any] | None = None,
        resource: dict[str, Any] | None = None,
    ) -> None:
        self.trace_id = trace_id
        self.span_id = new_span_id()
        self.parent_span_id = parent_span_id
        self.name = name
        self.kind = kind
        self.start_time_unix_nano = now_unix_nano()
        self._start_mono_ns = time.monotonic_ns()
        self.attributes: dict[str, Any] = dict(attributes or {})
        self.events: list[SpanEvent] = []
        self.status = SpanStatus()
        self.resource: dict[str, Any] = (
            dict(resource)
            if resource is not None
            else {"service.name": "dataops-harness"}
        )

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def update_attributes(self, values: dict[str, Any]) -> None:
        self.attributes.update(values)

    def add_event(self, name: str, attributes: dict[str, Any] | None = None) -> None:
        self.events.append(
            SpanEvent(
                name=name,
                time_unix_nano=now_unix_nano(),
                attributes=dict(attributes or {}),
            )
        )

    def set_status(
        self,
        code: Literal["OK", "ERROR", "UNSET"],
        message: str = "",
    ) -> None:
        self.status = SpanStatus(code=code, message=message)

    def build_span(self) -> OtelSpan:
        elapsed_ns = max(time.monotonic_ns() - self._start_mono_ns, 0)
        duration_ms = round(elapsed_ns / 1_000_000.0, 3)
        end_time_unix_nano = self.start_time_unix_nano + elapsed_ns
        return OtelSpan(
            trace_id=self.trace_id,
            span_id=self.span_id,
            parent_span_id=self.parent_span_id,
            name=self.name,
            kind=self.kind,
            start_time_unix_nano=self.start_time_unix_nano,
            end_time_unix_nano=end_time_unix_nano,
            duration_ms=duration_ms,
            attributes=dict(self.attributes),
            events=list(self.events),
            status=self.status,
            resource=dict(self.resource),
        )


@contextmanager
def start_span(
    exporter: JsonlTraceExporter,
    *,
    trace_id: str,
    name: str,
    parent_span_id: str | None = None,
    kind: Literal["INTERNAL", "CLIENT", "SERVER"] = "INTERNAL",
    attributes: dict[str, Any] | None = None,
    resource: dict[str, Any] | None = None,
) -> Iterator[SpanRecorder]:
    """Time an operation and guarantee exporting its `OtelSpan` on normal exit or error."""
    recorder = SpanRecorder(
        trace_id=trace_id,
        name=name,
        parent_span_id=parent_span_id,
        kind=kind,
        attributes=attributes,
        resource=resource,
    )
    try:
        yield recorder
    except BaseException as exc:
        if recorder.status.code == "UNSET":
            recorder.set_status("ERROR", f"{type(exc).__name__}: {exc}")
        raise
    else:
        if recorder.status.code == "UNSET":
            recorder.set_status("OK")
    finally:
        exporter.export(recorder.build_span())
