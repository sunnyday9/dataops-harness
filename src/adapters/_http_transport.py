"""Shared bounded HTTP transport, finite JSON parsing, and secret redaction helpers."""

from __future__ import annotations

import http.client
import io
import json
import math
import re
import time
from typing import Any
from urllib.parse import quote

DEFAULT_READ_CHUNK_BYTES = 65536


def build_redaction_pattern(secret: str) -> re.Pattern[str]:
    """Compile a regex matching raw, JSON-escaped, slash/quote/space-escaped, and percent forms."""
    parts: list[str] = []
    for ch in secret:
        options = [re.escape(ch)]
        json_char = json.dumps(ch)[1:-1]
        if json_char != ch:
            if re.fullmatch(r"\\u[0-9A-Fa-f]{4}", json_char):
                options.append(rf"\\u(?i:{json_char[2:]})")
            else:
                options.append(re.escape(json_char))
        if ch == "/":
            options.extend((r"\\/", r"(?i:\\u002f)"))
        elif ch == "'":
            options.append(r"\\'")
        elif ch == " ":
            options.append(r"\+")
        encoded = quote(ch, safe="")
        if encoded != ch:
            options.append(
                re.sub(r"%([0-9A-Fa-f]{2})", lambda m: f"(?i:%{m.group(1)})", re.escape(encoded))
            )
        deduped = list(dict.fromkeys(options))
        parts.append(deduped[0] if len(deduped) == 1 else "(?:" + "|".join(deduped) + ")")
    return re.compile("".join(parts))


def redaction_replacement(secret: str) -> str:
    """Return empty replacement when secret is a substring of the marker to avoid recursive leaks."""
    return "" if secret in "[REDACTED]" else "[REDACTED]"


def redact_secret(text: str, secret: str) -> str:
    """Scrub occurrences of `secret` across transport encodings from `text`."""
    if not text or not secret:
        return text
    replacement = redaction_replacement(secret)
    return build_redaction_pattern(secret).sub(lambda _: replacement, text)


def reject_non_finite_json(value: str) -> Any:
    raise ValueError(f"Non-finite JSON constant is not allowed: {value}")


def parse_finite_float(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite JSON float is not allowed: {raw}")
    return value


def loads_finite_json_object(
    raw: bytes | str,
    *,
    error_type: type[Exception] = ValueError,
    invalid_json_message: str = "Response returned invalid JSON.",
    non_object_message: str = "JSON response must be an object.",
) -> dict[str, Any]:
    """Parse a JSON object while rejecting non-finite constants, overflow floats, and recursion."""
    try:
        payload = json.loads(
            raw,
            parse_constant=reject_non_finite_json,
            parse_float=parse_finite_float,
        )
    except (ValueError, RecursionError):
        raise error_type(invalid_json_message) from None
    if not isinstance(payload, dict):
        raise error_type(non_object_message)
    return payload


class _DeadlineRawIO(io.RawIOBase):
    def __init__(self, owner: _DeadlineSocket) -> None:
        self._owner = owner

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        return self._owner.recv_into(buffer)

    def close(self) -> None:
        if not self.closed:
            super().close()
            self._owner.close()


class _DeadlineSocket:
    """Ref-counted socket wrapper enforcing a monotonic wall-clock deadline across I/O calls."""

    def __init__(
        self,
        sock: Any,
        deadline: float,
        *,
        timeout_message: str = "HTTP request exceeded deadline.",
    ) -> None:
        self._sock = sock
        self._deadline = deadline
        self._timeout_message = timeout_message
        self._refs = 1
        self._closed = False

    def _remaining(self) -> float:
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(self._timeout_message)
        self._sock.settimeout(remaining)
        return remaining

    def _check_after(self) -> None:
        if time.monotonic() >= self._deadline:
            raise TimeoutError(self._timeout_message)

    def recv_into(self, buffer: Any) -> int:
        self._remaining()
        received = self._sock.recv_into(buffer)
        self._check_after()
        return received

    def sendall(self, data: Any) -> None:
        view = memoryview(data)
        while view:
            self._remaining()
            sent = self._sock.send(view)
            self._check_after()
            if sent == 0:
                raise OSError("Socket connection broken while sending request.")
            view = view[sent:]

    def send(self, data: Any) -> int:
        self._remaining()
        sent = self._sock.send(data)
        self._check_after()
        return sent

    def makefile(self, mode: str = "rb", buffering: int = -1) -> io.BufferedReader:
        if mode != "rb":
            raise ValueError(f"Unsupported makefile mode: {mode!r}")
        self._refs += 1
        return io.BufferedReader(
            _DeadlineRawIO(self), buffering if buffering > 0 else io.DEFAULT_BUFFER_SIZE
        )

    def close(self) -> None:
        if self._closed or self._refs <= 0:
            return
        self._refs -= 1
        if self._refs == 0:
            self._closed = True
            self._sock.close()

    def force_close(self) -> None:
        if not self._closed:
            self._closed = True
            self._refs = 0
            self._sock.close()


def read_bounded(
    response: http.client.HTTPResponse,
    *,
    limit: int,
    deadline: float,
    limit_message: str,
    limit_error_type: type[Exception] = ValueError,
    timeout_message: str = "HTTP response body exceeded deadline.",
    chunk_bytes: int = DEFAULT_READ_CHUNK_BYTES,
) -> bytes:
    """Read an HTTP response body enforcing both a byte limit and a monotonic deadline."""
    chunks: list[bytes] = []
    total = 0
    while not response.isclosed():
        if time.monotonic() >= deadline:
            raise TimeoutError(timeout_message)
        want = min(chunk_bytes, limit + 1 - total)
        chunk = response.read1(want)
        if not chunk:
            if not response.chunked and response.length not in (None, 0):
                raise http.client.IncompleteRead(b"".join(chunks), response.length)
            break
        total += len(chunk)
        if total > limit:
            raise limit_error_type(limit_message)
        chunks.append(chunk)
        if not response.chunked and response.length == 0:
            break
    if time.monotonic() >= deadline:
        raise TimeoutError(timeout_message)
    return b"".join(chunks)
