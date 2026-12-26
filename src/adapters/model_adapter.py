from __future__ import annotations

import json
import math
import os
import threading
import time
import urllib.error
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from src.core.context import Message, ToolCall, UsageMetrics
from src.core.resources import default_models_path

ApiProtocol = Literal[
    "anthropic_messages",
    "openai_chat",
    "openai_responses",
    "fake_replay",
]

ReasoningEffort = Literal[
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
]

_REASONING_EFFORT_PROTOCOLS: frozenset[ApiProtocol] = frozenset(
    {"openai_chat", "openai_responses"}
)


class PricingConfig(BaseModel):
    """Per-million-token USD pricing for a model provider."""

    input: float = 0.0
    cached_input: float = 0.0
    cache_creation: float = 0.0
    output: float = 0.0


class ProviderConfig(BaseModel):
    """Configuration entry loaded from configs/models.yaml."""

    api_protocol: ApiProtocol
    model: str
    api_key_env: str | None = None
    base_url: str | None = None
    base_url_env: str | None = None
    extra_headers: dict[str, str] = Field(default_factory=dict)
    session_header: str | None = None
    store: bool = False
    max_tokens: int = 4096
    temperature: float = 0.0
    reasoning_effort: ReasoningEffort | None = None
    max_retries: int = 3
    request_timeout_seconds: float = 120.0
    prompt_caching: dict[str, Any] = Field(default_factory=dict)
    pricing_per_1m_tokens: PricingConfig = Field(default_factory=PricingConfig)

    @model_validator(mode="after")
    def _validate_reasoning_effort_protocol(self) -> ProviderConfig:
        if (
            self.reasoning_effort is not None
            and self.api_protocol not in _REASONING_EFFORT_PROTOCOLS
        ):
            supported = ", ".join(sorted(_REASONING_EFFORT_PROTOCOLS))
            raise ValueError(
                f"reasoning_effort is only supported for {supported}; "
                f"got api_protocol={self.api_protocol!r}"
            )
        return self


class ToolDefinition(BaseModel):
    """JSON-schema tool contract sent identically across turns."""

    name: str
    description: str
    input_schema: dict[str, Any]


class TurnRequest(BaseModel):
    """Stateless turn request preserving an immutable static prefix."""

    static_system_prompt: str
    messages: list[Message]
    tools: list[ToolDefinition] = Field(default_factory=list)
    dynamic_tail_note: str = ""


class TurnResponse(BaseModel):
    """Normalized model response across all wire protocols."""

    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: UsageMetrics = Field(default_factory=UsageMetrics)
    stop_reason: str = "end_turn"
    raw_provider: str = ""


def compute_usage_cost(
    *,
    input_tokens: int,
    cached_input_tokens: int,
    cache_creation_tokens: int,
    output_tokens: int,
    pricing: PricingConfig,
) -> float:
    """Compute USD cost from token counts and per-1M pricing."""
    cost = (
        (input_tokens / 1_000_000.0) * pricing.input
        + (cached_input_tokens / 1_000_000.0) * pricing.cached_input
        + (cache_creation_tokens / 1_000_000.0) * pricing.cache_creation
        + (output_tokens / 1_000_000.0) * pricing.output
    )
    return round(cost, 6)


def _append_tail_note_to_user_messages(
    messages: list[Message], tail_note: str
) -> list[Message]:
    if not tail_note:
        return list(messages)
    copied = [m.model_copy(deep=True) for m in messages]
    if copied and copied[-1].role == "user":
        sep = "\n\n" if copied[-1].content else ""
        copied[-1].content = f"{copied[-1].content}{sep}{tail_note}"
    else:
        copied.append(Message(role="user", content=tail_note))
    return copied


class RequestPacer:
    """Thread-safe inter-request pacer enforcing a minimum interval across model calls."""

    def __init__(
        self,
        min_interval_seconds: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not math.isfinite(min_interval_seconds) or min_interval_seconds < 0.0:
            raise ValueError(
                f"min_interval_seconds must be a finite non-negative number, got {min_interval_seconds!r}."
            )
        self.min_interval_seconds = float(min_interval_seconds)
        self._clock = clock
        self._sleep_fn = sleep_fn
        self._lock = threading.Lock()
        self._last_request_at: float | None = None
        self.requests_paced = 0
        self.total_wait_seconds = 0.0

    def wait_before_request(self) -> float:
        """Wait if needed so successive outbound calls maintain `min_interval_seconds`."""
        with self._lock:
            now = self._clock()
            waited = 0.0
            if self._last_request_at is not None and self.min_interval_seconds > 0.0:
                remaining = self.min_interval_seconds - (now - self._last_request_at)
                if remaining > 0.0:
                    self._sleep_fn(remaining)
                    waited = remaining
                    now = self._clock()
            self._last_request_at = now
            self.requests_paced += 1
            self.total_wait_seconds += waited
            return waited


class ModelAdapter(ABC):
    """Stateless wire-API adapter protocol keeping all Run state local."""

    def __init__(
        self, config: ProviderConfig, *, pacer: RequestPacer | None = None
    ) -> None:
        self.config = config
        self.pacer = pacer
        self._session_id: str = str(uuid.uuid4())

    def _build_default_headers(self) -> dict[str, str] | None:
        headers = dict(self.config.extra_headers)
        session_header = (self.config.session_header or "").strip()
        if session_header and not any(
            key.lower() == session_header.lower() for key in headers
        ):
            headers[session_header] = self._session_id
        return headers or None

    def _resolve_api_key(self, *, required: bool = False) -> str | None:
        if not self.config.api_key_env:
            return None
        api_key = os.environ.get(self.config.api_key_env, "").strip()
        if required and not api_key:
            raise ValueError(
                f"Missing required API key environment variable: {self.config.api_key_env}"
            )
        return api_key or None

    def _resolve_base_url(self) -> str | None:
        env_url = (
            os.environ.get(self.config.base_url_env, "").strip()
            if self.config.base_url_env
            else ""
        )
        return env_url or self.config.base_url

    @abstractmethod
    def complete(self, request: TurnRequest) -> TurnResponse:
        """Send a stateless turn request and return normalized output and usage."""


_STRICT_QUOTA_MARKERS = (
    "resource_exhausted",
    "resource exhausted",
    "insufficient_quota",
    "rate_limit_error",
    "rate_limit_exceeded",
    "rate limit exceeded",
    "rate-limit exceeded",
    "quota exceeded",
    "too many requests",
    "free-models-per-day",
    "daily token quota",
    "daily limit reached",
    "429 too many requests",
    "error code: 429",
    "http 429",
    "overloaded_error",
)

_RATE_LIMIT_PHRASES = (
    *_STRICT_QUOTA_MARKERS,
    "rate limit",
    "rate-limit",
    "rate_limit",
    "daily limit",
    "requests per minute",
    "requests per day",
    "tokens per minute",
)

_QUOTA_CARRYING_STATUS_CODES = frozenset({400, 402, 403, 502, 503})


def _coerce_http_status(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if 100 <= value <= 599 else None
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            parsed = int(stripped)
            return parsed if 100 <= parsed <= 599 else None
    return None


def _extract_status_code(exc: BaseException) -> int | None:
    response = getattr(exc, "response", None)
    candidates = [
        getattr(exc, "status_code", None),
        getattr(exc, "status", None),
        getattr(exc, "code", None),
    ]
    if response is not None:
        candidates.extend(
            [
                getattr(response, "status_code", None),
                getattr(response, "status", None),
            ]
        )
    for raw_status in candidates:
        coerced = _coerce_http_status(raw_status)
        if coerced is not None:
            return coerced
    return None


def _error_text_with_body(exc: BaseException) -> str:
    parts = [str(exc)]
    for attr in ("body", "error"):
        extra = getattr(exc, attr, None)
        if extra is None:
            continue
        if isinstance(extra, (dict, list)):
            parts.append(json.dumps(extra, ensure_ascii=False, default=str))
        else:
            parts.append(str(extra))
    return " ".join(parts).lower()


def is_rate_limit_or_quota_error(exc: BaseException) -> bool:
    """Return True when `exc` (or its cause/context chain) indicates 429 or quota exhaustion."""
    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        cur = stack.pop()
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        status_code = _extract_status_code(cur)
        if status_code in {429, 529}:
            return True
        cls_lower = type(cur).__name__.lower()
        if "ratelimit" in cls_lower or "resourceexhausted" in cls_lower or "quota" in cls_lower:
            return True
        # Local OS errors (e.g. OSError EDQUOT "Disk quota exceeded") must not pause as API rate limit.
        if isinstance(cur, OSError) and not isinstance(cur, urllib.error.HTTPError):
            pass
        elif status_code is None:
            msg_lower = _error_text_with_body(cur)
            if any(phrase in msg_lower for phrase in _RATE_LIMIT_PHRASES):
                return True
        elif status_code in _QUOTA_CARRYING_STATUS_CODES:
            msg_lower = _error_text_with_body(cur)
            if any(marker in msg_lower for marker in _STRICT_QUOTA_MARKERS):
                return True
        if cur.__cause__ is not None:
            stack.append(cur.__cause__)
        if cur.__context__ is not None:
            stack.append(cur.__context__)
    return False


def _retry_delay_seconds(exc: Exception, attempt: int) -> float | None:
    """Return bounded exponential backoff seconds for transient HTTP/network failures."""
    response = getattr(exc, "response", None)
    status_code = _extract_status_code(exc)
    cls_name = type(exc).__name__
    is_transient = (
        status_code in {429, 500, 502, 503, 504, 529}
        or isinstance(exc, TimeoutError)
        or "Timeout" in cls_name
        or "Connection" in cls_name
    )
    if not is_transient:
        return None

    delay = float(3 * (2**attempt))
    headers = getattr(response, "headers", None) if response is not None else None
    if headers:
        retry_after = None
        for key, val in headers.items():
            if str(key).lower() == "retry-after":
                retry_after = val
                break
        if retry_after is not None:
            try:
                parsed = float(retry_after)
            except (TypeError, ValueError):
                parsed = None
            if parsed is not None and parsed >= 0:
                delay = parsed
    return min(delay, 30.0)


def _call_with_retry_and_pacing(
    call_fn: Callable[[], Any],
    *,
    pacer: RequestPacer | None,
    max_retries: int,
) -> Any:
    """Execute `call_fn` with explicit `RequestPacer` waits before the initial call and each retry."""
    bounded_retries = max(int(max_retries), 0)
    for attempt in range(bounded_retries + 1):
        if pacer is not None:
            pacer.wait_before_request()
        try:
            return call_fn()
        except Exception as exc:
            delay = _retry_delay_seconds(exc, attempt)
            if delay is None or attempt >= bounded_retries:
                raise
            time.sleep(delay)


class AnthropicMessagesAdapter(ModelAdapter):
    """Adapter for the Anthropic Messages API with explicit ephemeral cache_control."""

    _pacer_aware = True

    def __init__(
        self,
        config: ProviderConfig,
        client: Any = None,
        *,
        pacer: RequestPacer | None = None,
    ) -> None:
        super().__init__(config, pacer=pacer)
        self._client = client
        self.recorded_requests: list[TurnRequest] = []

    def _get_client(self) -> Any:
        if self._client is None:
            import anthropic

            api_key = self._resolve_api_key(required=True)
            base_url = self._resolve_base_url()
            self._client = anthropic.Anthropic(
                api_key=api_key,
                base_url=base_url,
                default_headers=self._build_default_headers(),
                timeout=self.config.request_timeout_seconds,
                max_retries=0,
            )
        return self._client

    def build_payload(self, request: TurnRequest) -> dict[str, Any]:
        caching_on = bool(self.config.prompt_caching.get("enabled", True))
        system_block: dict[str, Any] = {
            "type": "text",
            "text": request.static_system_prompt,
        }
        if caching_on:
            system_block["cache_control"] = {"type": "ephemeral"}

        tools_payload: list[dict[str, Any]] = []
        for idx, tool in enumerate(request.tools):
            entry: dict[str, Any] = {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_schema,
            }
            if caching_on and idx == len(request.tools) - 1:
                entry["cache_control"] = {"type": "ephemeral"}
            tools_payload.append(entry)

        wire_messages: list[dict[str, Any]] = []
        pending_tool_results: list[dict[str, Any]] = []

        def flush_tool_results() -> None:
            if pending_tool_results:
                wire_messages.append(
                    {"role": "user", "content": list(pending_tool_results)}
                )
                pending_tool_results.clear()

        for msg in request.messages:
            if msg.role == "system":
                continue
            if msg.role == "tool":
                pending_tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": msg.tool_call_id or "",
                        "content": msg.content,
                    }
                )
                continue

            flush_tool_results()
            if msg.role == "user":
                wire_messages.append(
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": msg.content}],
                    }
                )
            elif msg.role == "assistant":
                blocks: list[dict[str, Any]] = []
                if msg.content:
                    blocks.append({"type": "text", "text": msg.content})
                for tc in msg.tool_calls:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.arguments,
                        }
                    )
                if not blocks:
                    blocks.append({"type": "text", "text": ""})
                wire_messages.append({"role": "assistant", "content": blocks})

        flush_tool_results()
        if request.dynamic_tail_note:
            if wire_messages and wire_messages[-1]["role"] == "user":
                wire_messages[-1]["content"].append(
                    {"type": "text", "text": request.dynamic_tail_note}
                )
            else:
                wire_messages.append(
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": request.dynamic_tail_note}],
                    }
                )

        payload: dict[str, Any] = {
            "model": self.config.model,
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
            "system": [system_block],
            "messages": wire_messages,
        }
        if tools_payload:
            payload["tools"] = tools_payload
        return payload

    def parse_response(self, raw: dict[str, Any]) -> TurnResponse:
        texts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in raw.get("content") or []:
            btype = block.get("type")
            if btype == "text":
                texts.append(str(block.get("text") or ""))
            elif btype == "tool_use":
                tool_calls.append(
                    ToolCall(
                        id=str(block.get("id") or ""),
                        name=str(block.get("name") or ""),
                        arguments=dict(block.get("input") or {}),
                    )
                )

        usage_raw = raw.get("usage") or {}
        uncached_in = int(usage_raw.get("input_tokens") or 0)
        cached_in = int(usage_raw.get("cache_read_input_tokens") or 0)
        cache_create = int(usage_raw.get("cache_creation_input_tokens") or 0)
        out_tokens = int(usage_raw.get("output_tokens") or 0)
        cost = compute_usage_cost(
            input_tokens=uncached_in,
            cached_input_tokens=cached_in,
            cache_creation_tokens=cache_create,
            output_tokens=out_tokens,
            pricing=self.config.pricing_per_1m_tokens,
        )
        return TurnResponse(
            content="\n".join(t for t in texts if t),
            tool_calls=tool_calls,
            usage=UsageMetrics(
                input_tokens=uncached_in,
                cached_input_tokens=cached_in,
                cache_creation_tokens=cache_create,
                output_tokens=out_tokens,
                cost_usd=cost,
            ),
            stop_reason=str(raw.get("stop_reason") or "end_turn"),
            raw_provider="anthropic_messages",
        )

    def complete(self, request: TurnRequest) -> TurnResponse:
        self.recorded_requests.append(request.model_copy(deep=True))
        payload = self.build_payload(request)
        client = self._get_client()
        resp = _call_with_retry_and_pacing(
            lambda: client.messages.create(**payload),
            pacer=self.pacer,
            max_retries=self.config.max_retries,
        )
        raw = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)
        return self.parse_response(raw)


class OpenAIChatAdapter(ModelAdapter):
    """Adapter for OpenAI Chat Completions API using stateless prefix-first messages."""

    _pacer_aware = True

    def __init__(
        self,
        config: ProviderConfig,
        client: Any = None,
        *,
        pacer: RequestPacer | None = None,
    ) -> None:
        super().__init__(config, pacer=pacer)
        self._client = client
        self.recorded_requests: list[TurnRequest] = []

    def _get_client(self) -> Any:
        if self._client is None:
            import openai

            api_key = self._resolve_api_key(required=True)
            base_url = self._resolve_base_url()
            self._client = openai.OpenAI(
                api_key=api_key,
                base_url=base_url,
                default_headers=self._build_default_headers(),
                timeout=self.config.request_timeout_seconds,
                max_retries=0,
            )
        return self._client

    def build_payload(self, request: TurnRequest) -> dict[str, Any]:
        wire_messages: list[dict[str, Any]] = [
            {"role": "system", "content": request.static_system_prompt}
        ]
        effective_messages = _append_tail_note_to_user_messages(
            request.messages, request.dynamic_tail_note
        )
        for msg in effective_messages:
            if msg.role == "system":
                continue
            if msg.role == "user":
                wire_messages.append({"role": "user", "content": msg.content})
            elif msg.role == "assistant":
                entry: dict[str, Any] = {
                    "role": "assistant",
                    "content": msg.content or "",
                }
                if msg.tool_calls:
                    entry["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(
                                    tc.arguments, ensure_ascii=False
                                ),
                            },
                            **(
                                {"extra_content": tc.extra_content}
                                if tc.extra_content is not None
                                else {}
                            ),
                        }
                        for tc in msg.tool_calls
                    ]
                wire_messages.append(entry)
            elif msg.role == "tool":
                wire_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.tool_call_id or "",
                        "content": msg.content,
                    }
                )

        payload: dict[str, Any] = {
            "model": self.config.model,
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
            "messages": wire_messages,
        }
        if self.config.reasoning_effort is not None:
            payload["reasoning_effort"] = self.config.reasoning_effort
        if request.tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.input_schema,
                    },
                }
                for t in request.tools
            ]
        return payload

    def parse_response(self, raw: dict[str, Any]) -> TurnResponse:
        choices = raw.get("choices") or [{}]
        choice = choices[0]
        message = choice.get("message") or {}
        tool_calls: list[ToolCall] = []
        for idx, raw_tc in enumerate(message.get("tool_calls") or []):
            fn = raw_tc.get("function") or {}
            raw_args = fn.get("arguments")
            if isinstance(raw_args, dict):
                parsed_args = dict(raw_args)
            elif isinstance(raw_args, str) and raw_args.strip():
                try:
                    loaded = json.loads(raw_args)
                except json.JSONDecodeError:
                    parsed_args = {"_raw_arguments": raw_args}
                else:
                    parsed_args = (
                        loaded
                        if isinstance(loaded, dict)
                        else {"_raw_arguments": raw_args}
                    )
            else:
                parsed_args = {}
            tc_id = str(raw_tc.get("id") or "").strip() or f"tc-{idx}"
            raw_extra = raw_tc.get("extra_content")
            tool_calls.append(
                ToolCall(
                    id=tc_id,
                    name=str(fn.get("name") or ""),
                    arguments=parsed_args,
                    extra_content=dict(raw_extra) if isinstance(raw_extra, dict) else None,
                )
            )

        usage_raw = raw.get("usage") or {}
        total_prompt = int(usage_raw.get("prompt_tokens") or 0)
        details = usage_raw.get("prompt_tokens_details") or {}
        cached_in = int(details.get("cached_tokens") or 0)
        uncached_in = max(total_prompt - cached_in, 0)
        out_tokens = int(usage_raw.get("completion_tokens") or 0)
        cost = compute_usage_cost(
            input_tokens=uncached_in,
            cached_input_tokens=cached_in,
            cache_creation_tokens=0,
            output_tokens=out_tokens,
            pricing=self.config.pricing_per_1m_tokens,
        )
        return TurnResponse(
            content=str(message.get("content") or ""),
            tool_calls=tool_calls,
            usage=UsageMetrics(
                input_tokens=uncached_in,
                cached_input_tokens=cached_in,
                output_tokens=out_tokens,
                cost_usd=cost,
            ),
            stop_reason=str(choice.get("finish_reason") or "stop"),
            raw_provider="openai_chat",
        )

    def complete(self, request: TurnRequest) -> TurnResponse:
        self.recorded_requests.append(request.model_copy(deep=True))
        payload = self.build_payload(request)
        client = self._get_client()
        resp = _call_with_retry_and_pacing(
            lambda: client.chat.completions.create(**payload),
            pacer=self.pacer,
            max_retries=self.config.max_retries,
        )
        raw = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)
        return self.parse_response(raw)


class OpenAIResponsesAdapter(ModelAdapter):
    """Stateless adapter for OpenAI Responses API (`store=False`, local state only)."""

    _pacer_aware = True

    def __init__(
        self,
        config: ProviderConfig,
        client: Any = None,
        *,
        pacer: RequestPacer | None = None,
    ) -> None:
        super().__init__(config, pacer=pacer)
        self._client = client
        self.recorded_requests: list[TurnRequest] = []

    def _get_client(self) -> Any:
        if self._client is None:
            import openai

            api_key = self._resolve_api_key(required=True)
            base_url = self._resolve_base_url()
            self._client = openai.OpenAI(
                api_key=api_key,
                base_url=base_url,
                default_headers=self._build_default_headers(),
                timeout=self.config.request_timeout_seconds,
                max_retries=0,
            )
        return self._client

    def build_payload(self, request: TurnRequest) -> dict[str, Any]:
        input_items: list[dict[str, Any]] = []
        effective_messages = _append_tail_note_to_user_messages(
            request.messages, request.dynamic_tail_note
        )
        for msg in effective_messages:
            if msg.role == "system":
                continue
            if msg.role == "user":
                input_items.append(
                    {"type": "message", "role": "user", "content": msg.content}
                )
            elif msg.role == "assistant":
                if msg.content:
                    input_items.append(
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": msg.content,
                        }
                    )
                for tc in msg.tool_calls:
                    input_items.append(
                        {
                            "type": "function_call",
                            "call_id": tc.id,
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                        }
                    )
            elif msg.role == "tool":
                input_items.append(
                    {
                        "type": "function_call_output",
                        "call_id": msg.tool_call_id or "",
                        "output": msg.content,
                    }
                )

        payload: dict[str, Any] = {
            "model": self.config.model,
            "instructions": request.static_system_prompt,
            "input": input_items,
            "store": False,
            "max_output_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
        }
        if self.config.reasoning_effort is not None:
            payload["reasoning"] = {"effort": self.config.reasoning_effort}
        if request.tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.input_schema,
                }
                for t in request.tools
            ]
        return payload

    def parse_response(self, raw: dict[str, Any]) -> TurnResponse:
        texts: list[str] = []
        tool_calls: list[ToolCall] = []

        for item in raw.get("output") or []:
            itype = item.get("type")
            if itype == "message":
                content = item.get("content")
                if isinstance(content, str):
                    texts.append(content)
                elif isinstance(content, list):
                    for part in content:
                        if part.get("type") in ("output_text", "text"):
                            texts.append(str(part.get("text") or ""))
            elif itype == "function_call":
                raw_args = item.get("arguments") or "{}"
                parsed_args = (
                    json.loads(raw_args)
                    if isinstance(raw_args, str)
                    else dict(raw_args)
                )
                tool_calls.append(
                    ToolCall(
                        id=str(item.get("call_id") or item.get("id") or ""),
                        name=str(item.get("name") or ""),
                        arguments=parsed_args,
                    )
                )

        usage_raw = raw.get("usage") or {}
        total_in = int(usage_raw.get("input_tokens") or 0)
        details = usage_raw.get("input_tokens_details") or {}
        cached_in = int(details.get("cached_tokens") or 0)
        uncached_in = max(total_in - cached_in, 0)
        out_tokens = int(usage_raw.get("output_tokens") or 0)
        cost = compute_usage_cost(
            input_tokens=uncached_in,
            cached_input_tokens=cached_in,
            cache_creation_tokens=0,
            output_tokens=out_tokens,
            pricing=self.config.pricing_per_1m_tokens,
        )
        return TurnResponse(
            content="\n".join(t for t in texts if t),
            tool_calls=tool_calls,
            usage=UsageMetrics(
                input_tokens=uncached_in,
                cached_input_tokens=cached_in,
                output_tokens=out_tokens,
                cost_usd=cost,
            ),
            stop_reason=str(raw.get("status") or "completed"),
            raw_provider="openai_responses",
        )

    def complete(self, request: TurnRequest) -> TurnResponse:
        self.recorded_requests.append(request.model_copy(deep=True))
        payload = self.build_payload(request)
        client = self._get_client()
        resp = _call_with_retry_and_pacing(
            lambda: client.responses.create(**payload),
            pacer=self.pacer,
            max_retries=self.config.max_retries,
        )
        raw = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)
        return self.parse_response(raw)


class FakeReplayModelAdapter(ModelAdapter):
    """Deterministic zero-token replay adapter for unit and Harness behavioral tests."""

    _pacer_aware = True

    def __init__(
        self,
        responses: Sequence[TurnResponse] | Callable[[TurnRequest], TurnResponse],
        config: ProviderConfig | None = None,
        *,
        pacer: RequestPacer | None = None,
    ) -> None:
        super().__init__(
            config
            or ProviderConfig(api_protocol="fake_replay", model="fake-replay-v1"),
            pacer=pacer,
        )
        self._script = responses
        self._cursor = 0
        self.recorded_requests: list[TurnRequest] = []
        self._last_prefix: str | None = None

    def complete(self, request: TurnRequest) -> TurnResponse:
        self.recorded_requests.append(request.model_copy(deep=True))
        if self.pacer is not None:
            self.pacer.wait_before_request()
        if callable(self._script):
            resp = self._script(request).model_copy(deep=True)
        else:
            if self._cursor >= len(self._script):
                raise IndexError(
                    f"FakeReplayModelAdapter exhausted after {self._cursor} turn(s)."
                )
            resp = self._script[self._cursor].model_copy(deep=True)
            self._cursor += 1

        if (
            resp.usage.input_tokens == 0
            and resp.usage.cached_input_tokens == 0
            and resp.usage.output_tokens == 0
        ):
            prefix_hit = (
                self._last_prefix is not None
                and self._last_prefix == request.static_system_prompt
            )
            prefix_tokens = max(len(request.static_system_prompt) // 4, 1)
            msg_tokens = sum(max(len(m.content) // 4, 1) for m in request.messages)
            resp.usage = UsageMetrics(
                input_tokens=msg_tokens if prefix_hit else prefix_tokens + msg_tokens,
                cached_input_tokens=prefix_tokens if prefix_hit else 0,
                output_tokens=max(len(resp.content) // 4, 10),
                cost_usd=0.0,
            )

        self._last_prefix = request.static_system_prompt
        if not resp.raw_provider:
            resp.raw_provider = "fake_replay"
        return resp


def load_model_configs(config_path: Path) -> tuple[str, dict[str, ProviderConfig]]:
    """Load default provider name and all ProviderConfig entries from YAML."""
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    default_provider = str(raw.get("default_provider") or "fake_replay")
    providers: dict[str, ProviderConfig] = {}
    for name, entry in (raw.get("providers") or {}).items():
        providers[str(name)] = ProviderConfig.model_validate(entry)
    return default_provider, providers


_ADAPTER_CLASSES: dict[ApiProtocol, type[ModelAdapter]] = {
    "anthropic_messages": AnthropicMessagesAdapter,
    "openai_chat": OpenAIChatAdapter,
    "openai_responses": OpenAIResponsesAdapter,
}


def build_model_adapter(
    provider_name: str | None = None,
    config_path: Path | None = None,
    replay_responses: Sequence[TurnResponse]
    | Callable[[TurnRequest], TurnResponse]
    | None = None,
    client: Any = None,
    pacer: RequestPacer | None = None,
) -> ModelAdapter:
    """Instantiate the configured ModelAdapter by provider name."""
    resolved_path = config_path or default_models_path()
    default_name, providers = load_model_configs(resolved_path)
    selected = provider_name or default_name
    if selected not in providers:
        raise KeyError(f"Unknown model provider {selected!r} in {resolved_path}")
    cfg = providers[selected]
    if cfg.api_protocol == "fake_replay":
        return FakeReplayModelAdapter(
            responses=replay_responses or [],
            config=cfg,
            pacer=pacer,
        )
    adapter_cls = _ADAPTER_CLASSES[cfg.api_protocol]
    return adapter_cls(config=cfg, client=client, pacer=pacer)
