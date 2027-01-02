"""Unit tests for shared HTTP transport, finite JSON parsing, and redaction helpers."""

from __future__ import annotations

import http.client

import pytest

from src.adapters._http_transport import (
    _DeadlineRawIO,
    _DeadlineSocket,
    build_redaction_pattern,
    loads_finite_json_object,
    parse_finite_float,
    read_bounded,
    redact_secret,
    redaction_replacement,
    reject_non_finite_json,
)


class _CustomTransportError(RuntimeError):
    """Sentinel exception verifying caller-supplied error types."""


class _FakeSocket:
    def __init__(self, *, chunks: list[bytes] | None = None, send_sizes: list[int] | None = None) -> None:
        self.chunks = list(chunks or [])
        self.send_sizes = list(send_sizes or [])
        self.timeouts: list[float] = []
        self.sent = bytearray()
        self.close_count = 0
        self.on_io = None

    def settimeout(self, timeout: float) -> None:
        self.timeouts.append(timeout)

    def recv_into(self, buffer: memoryview | bytearray) -> int:
        if self.on_io is not None:
            self.on_io()
        if not self.chunks:
            return 0
        chunk = self.chunks.pop(0)
        n = len(chunk)
        buffer[:n] = chunk
        return n

    def send(self, data: bytes | memoryview) -> int:
        if self.on_io is not None:
            self.on_io()
        raw = bytes(data)
        size = self.send_sizes.pop(0) if self.send_sizes else len(raw)
        self.sent.extend(raw[:size])
        return size

    def close(self) -> None:
        self.close_count += 1


class _FakeHTTPResponse:
    def __init__(
        self,
        chunks: list[bytes],
        *,
        chunked: bool = False,
        length: int | None = None,
        on_read=None,
    ) -> None:
        self._chunks = list(chunks)
        self.chunked = chunked
        self.length = length
        self._closed = False
        self._on_read = on_read
        self.requested_sizes: list[int] = []

    def isclosed(self) -> bool:
        return self._closed

    def read1(self, n: int) -> bytes:
        self.requested_sizes.append(n)
        if self._on_read is not None:
            self._on_read()
        if not self._chunks:
            return b""
        chunk = self._chunks.pop(0)
        if not self.chunked and self.length is not None:
            self.length = max(0, self.length - len(chunk))
        return chunk


def test_build_redaction_pattern_and_redact_secret_cover_transport_encodings() -> None:
    assert redact_secret("plain text", "") == "plain text"
    assert redact_secret("", "secret") == ""

    assert redaction_replacement("RED") == ""
    assert redaction_replacement("s3cr3t") == "[REDACTED]"
    assert redact_secret("token=RED", "RED") == "token="
    assert redact_secret("token=s3cr3t", "s3cr3t") == "token=[REDACTED]"

    assert redact_secret("literal a/b", "a/b") == "literal [REDACTED]"
    assert redact_secret(r"escaped a\/b", "a/b") == "escaped [REDACTED]"
    assert redact_secret(r"json a\u002fb and a\u002Fb", "a/b") == "json [REDACTED] and [REDACTED]"
    assert redact_secret("pct a%2fb and a%2Fb", "a/b") == "pct [REDACTED] and [REDACTED]"

    umlaut = "p\u00e4\u00f6"
    assert redact_secret(r"lower p\u00e4\u00f6", umlaut) == "lower [REDACTED]"
    assert redact_secret(r"upper p\u00E4\u00F6", umlaut) == "upper [REDACTED]"
    assert redact_secret(r"quote pa\'ss", "pa'ss") == "quote [REDACTED]"
    assert redact_secret("plus pa+ss pct pa%20ss", "pa ss") == "plus [REDACTED] pct [REDACTED]"

    compiled = build_redaction_pattern("a/b")
    assert compiled.search(r"a\/b") is not None
    assert compiled.search(r"a\u002Fb") is not None


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_reject_non_finite_json_constants(constant: str) -> None:
    with pytest.raises(ValueError, match="Non-finite JSON constant"):
        reject_non_finite_json(constant)

    with pytest.raises(_CustomTransportError, match="bad json"):
        loads_finite_json_object(
            f'{{"value": {constant}}}',
            error_type=_CustomTransportError,
            invalid_json_message="bad json",
        )


def test_parse_finite_float_and_loads_finite_json_object() -> None:
    assert parse_finite_float("3.5") == 3.5
    with pytest.raises(ValueError, match="Non-finite JSON float"):
        parse_finite_float("1e500")
    with pytest.raises(ValueError, match="Non-finite JSON float"):
        parse_finite_float("-1e500")

    assert loads_finite_json_object(b'{"ok": true, "n": 1.25}') == {"ok": True, "n": 1.25}

    for overflow in ('{"n": 1e500}', '{"n": -1e500}', "{invalid", "[" * 20000 + "]" * 20000):
        with pytest.raises(_CustomTransportError, match="bad json"):
            loads_finite_json_object(
                overflow,
                error_type=_CustomTransportError,
                invalid_json_message="bad json",
            )

    for non_obj in ("[1, 2]", "123", '"text"', "null"):
        with pytest.raises(_CustomTransportError, match="not object"):
            loads_finite_json_object(
                non_obj,
                error_type=_CustomTransportError,
                non_object_message="not object",
            )


def test_deadline_socket_enforces_pre_and_post_deadlines(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [100.0]
    monkeypatch.setattr("src.adapters._http_transport.time.monotonic", lambda: now[0])

    sock = _FakeSocket(chunks=[b"hi"])
    ds = _DeadlineSocket(sock, deadline=99.0, timeout_message="custom timeout")
    with pytest.raises(TimeoutError, match="custom timeout"):
        ds.recv_into(bytearray(4))
    with pytest.raises(TimeoutError, match="custom timeout"):
        ds.send(b"x")
    assert sock.timeouts == []

    # Post-call deadline expiry on recv_into and send.
    now[0] = 100.0
    sock_post = _FakeSocket(chunks=[b"hi"])
    sock_post.on_io = lambda: now.__setitem__(0, 105.0)
    ds_post = _DeadlineSocket(sock_post, deadline=102.0, timeout_message="expired after io")
    with pytest.raises(TimeoutError, match="expired after io"):
        ds_post.recv_into(bytearray(4))
    now[0] = 100.0
    with pytest.raises(TimeoutError, match="expired after io"):
        ds_post.send(b"ab")


def test_deadline_socket_sendall_partial_and_broken_pipe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.adapters._http_transport.time.monotonic", lambda: 10.0)
    sock = _FakeSocket(send_sizes=[2, 3])
    ds = _DeadlineSocket(sock, deadline=20.0)
    ds.sendall(b"hello")
    assert bytes(sock.sent) == b"hello"
    assert sock.timeouts == [10.0, 10.0]

    broken = _FakeSocket(send_sizes=[0])
    ds_broken = _DeadlineSocket(broken, deadline=20.0)
    with pytest.raises(OSError, match="broken"):
        ds_broken.sendall(b"x")


def test_deadline_socket_makefile_refcounting_and_force_close(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.adapters._http_transport.time.monotonic", lambda: 10.0)
    sock = _FakeSocket(chunks=[b"abc"])
    ds = _DeadlineSocket(sock, deadline=20.0)

    with pytest.raises(ValueError, match="Unsupported makefile mode"):
        ds.makefile("wb")

    reader = ds.makefile("rb")
    assert isinstance(reader.raw, _DeadlineRawIO)
    assert reader.raw.readable() is True

    ds.close()
    assert sock.close_count == 0
    assert reader.read(3) == b"abc"

    reader.close()
    reader.close()
    assert sock.close_count == 1

    sock_force = _FakeSocket()
    ds_force = _DeadlineSocket(sock_force, deadline=20.0)
    reader_force = ds_force.makefile("rb")
    ds_force.force_close()
    assert sock_force.close_count == 1
    ds_force.force_close()
    ds_force.close()
    reader_force.close()
    assert sock_force.close_count == 1


def test_read_bounded_handles_chunks_incomplete_limit_and_deadlines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [0.0]
    monkeypatch.setattr("src.adapters._http_transport.time.monotonic", lambda: now[0])

    # Multi-chunk fixed-length body respects chunk_bytes and stops at length == 0.
    fixed = _FakeHTTPResponse([b"ab", b"cd"], chunked=False, length=4)
    assert (
        read_bounded(
            fixed,
            limit=10,
            deadline=5.0,
            limit_message="too big",
            chunk_bytes=2,
        )
        == b"abcd"
    )
    assert fixed.requested_sizes == [2, 2]

    # Chunked body reads until empty chunk.
    chunked = _FakeHTTPResponse([b"xy", b"z"], chunked=True)
    assert read_bounded(chunked, limit=10, deadline=5.0, limit_message="too big") == b"xyz"

    # Early EOF on fixed-length body raises IncompleteRead.
    incomplete = _FakeHTTPResponse([b"ab"], chunked=False, length=5)
    with pytest.raises(http.client.IncompleteRead) as exc_info:
        read_bounded(incomplete, limit=10, deadline=5.0, limit_message="too big")
    assert exc_info.value.partial == b"ab"
    assert exc_info.value.expected == 3

    # Exceeding limit raises caller-supplied exception type.
    oversized = _FakeHTTPResponse([b"1234", b"56"], chunked=True)
    with pytest.raises(_CustomTransportError, match="over 5 bytes"):
        read_bounded(
            oversized,
            limit=5,
            deadline=5.0,
            limit_message="over 5 bytes",
            limit_error_type=_CustomTransportError,
        )

    # Pre-read deadline timeout.
    now[0] = 5.0
    pre = _FakeHTTPResponse([b"a"], chunked=True)
    with pytest.raises(TimeoutError, match="body timeout"):
        read_bounded(
            pre,
            limit=10,
            deadline=5.0,
            limit_message="too big",
            timeout_message="body timeout",
        )

    # Post-read deadline timeout.
    now[0] = 0.0
    post = _FakeHTTPResponse([b"a"], chunked=False, length=1, on_read=lambda: now.__setitem__(0, 6.0))
    with pytest.raises(TimeoutError, match="post body timeout"):
        read_bounded(
            post,
            limit=10,
            deadline=5.0,
            limit_message="too big",
            timeout_message="post body timeout",
        )
