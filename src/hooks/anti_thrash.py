from __future__ import annotations

import json
from collections import deque
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, Field

from src.core.context import Message, RunState, ToolCall, ToolResult
from src.core.policy import AntiThrashPolicy, PoliciesConfig, load_policies
from src.hooks.base import PostToolDecision, PostToolUseHook

ANTI_THRASH_METADATA_KEY = "anti_thrash"


def _normalize_path(raw: str) -> str:
    cleaned = raw.replace("\\", "/").strip()
    if cleaned.startswith(("a/", "b/")):
        cleaned = cleaned[2:]
    return cleaned.lstrip("./")


def _normalize_tool_signature(tool_call: ToolCall) -> str:
    """Return a deterministic canonical JSON signature for (tool_name, arguments)."""
    serialized_args = json.dumps(
        tool_call.arguments,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )
    return f"{tool_call.name}:{serialized_args}"


def _extract_patch_targets(tool_call: ToolCall, result: ToolResult) -> list[str]:
    """Resolve target workspace file paths touched by an apply_patch call."""
    if tool_call.name != "apply_patch":
        return []

    patched = result.metadata.get("patched_files")
    if isinstance(patched, list) and patched:
        targets: list[str] = []
        for entry in patched:
            norm = _normalize_path(str(entry))
            if norm and norm not in targets:
                targets.append(norm)
        return targets

    patch_text = str(tool_call.arguments.get("patch") or "")
    targets = []
    for line in patch_text.splitlines():
        if not line.startswith(("--- ", "+++ ")):
            continue
        raw_target = line[4:].split("\t", 1)[0].strip()
        if raw_target == "/dev/null":
            continue
        norm = _normalize_path(raw_target)
        if norm and norm not in targets:
            targets.append(norm)
    if targets:
        return targets

    fallback = tool_call.arguments.get("path") or tool_call.arguments.get("file_path")
    if isinstance(fallback, str) and fallback.strip():
        return [_normalize_path(fallback)]
    return []


def _current_assistant_index(state: RunState) -> int | None:
    for idx in range(len(state.messages) - 1, -1, -1):
        if state.messages[idx].role == "assistant":
            return idx
    return None


def pair_tool_calls_with_results(
    messages: Sequence[Message],
) -> list[tuple[ToolCall, int | None, Message | None]]:
    """Pair each assistant turn's tool calls with contiguous following tool messages.

    Matches non-empty IDs in FIFO order first, then pairs remaining unmatched calls
    positionally in FIFO order (covering empty and mismatched-empty tool call IDs).
    """
    paired: list[tuple[ToolCall, int | None, Message | None]] = []
    idx = 0
    while idx < len(messages):
        msg = messages[idx]
        if msg.role != "assistant" or not msg.tool_calls:
            idx += 1
            continue

        tool_entries: list[tuple[int, Message]] = []
        next_idx = idx + 1
        while next_idx < len(messages) and messages[next_idx].role == "tool":
            tool_entries.append((next_idx, messages[next_idx]))
            next_idx += 1

        results_by_id: dict[str, deque[int]] = {}
        for pos, (_, tmsg) in enumerate(tool_entries):
            if tmsg.tool_call_id:
                results_by_id.setdefault(tmsg.tool_call_id, deque()).append(pos)

        matched_pos: list[int | None] = [None] * len(msg.tool_calls)
        used_positions: set[int] = set()
        for tc_idx, tc in enumerate(msg.tool_calls):
            if not tc.id:
                continue
            queue = results_by_id.get(tc.id)
            if queue:
                pos = queue.popleft()
                matched_pos[tc_idx] = pos
                used_positions.add(pos)

        unmatched_positions = deque(
            pos for pos in range(len(tool_entries)) if pos not in used_positions
        )
        for tc_idx in range(len(msg.tool_calls)):
            if matched_pos[tc_idx] is None and unmatched_positions:
                matched_pos[tc_idx] = unmatched_positions.popleft()

        for tc, pos in zip(msg.tool_calls, matched_pos, strict=True):
            if pos is None:
                paired.append((tc, None, None))
            else:
                tool_msg_idx, tool_msg = tool_entries[pos]
                paired.append((tc, tool_msg_idx, tool_msg))

        idx = next_idx
    return paired


def invalidate_read_signatures(state: RunState, tool_calls: Sequence[ToolCall]) -> None:
    """Decrement repeat-call counts for folded `read_file` calls while preserving `strikes`."""
    raw = state.metadata.get(ANTI_THRASH_METADATA_KEY)
    if not isinstance(raw, dict) or not tool_calls:
        return
    call_counts = raw.get("call_counts")
    read_sig_targets = raw.get("read_sig_targets")
    if not isinstance(call_counts, dict):
        return
    changed = False
    for tc in tool_calls:
        if tc.name != "read_file":
            continue
        sig = _normalize_tool_signature(tc)
        if sig not in call_counts:
            if isinstance(read_sig_targets, dict) and sig in read_sig_targets:
                read_sig_targets.pop(sig, None)
                changed = True
            continue
        new_count = int(call_counts[sig]) - 1
        if new_count <= 0:
            call_counts.pop(sig, None)
            if isinstance(read_sig_targets, dict):
                read_sig_targets.pop(sig, None)
        else:
            call_counts[sig] = new_count
        changed = True
    if changed:
        state.metadata[ANTI_THRASH_METADATA_KEY] = raw


class AntiThrashState(BaseModel):
    """Checkpoint-serializable thrash detection history stored in RunState.metadata."""

    step_index: int = 0
    strikes: int = 0
    last_strike_assistant_idx: int | None = None
    last_error_strike_assistant_idx: int | None = None
    call_counts: dict[str, int] = Field(default_factory=dict)
    read_sig_targets: dict[str, str] = Field(default_factory=dict)
    consecutive_errors: int = 0
    last_error_output: str = ""
    identical_error_streak: int = 0
    recent_file_edits: list[dict[str, Any]] = Field(default_factory=list)
    strike_reasons: list[str] = Field(default_factory=list)


class AntiThrashHook(PostToolUseHook):
    """Detects repeat calls, error stagnation, and patch oscillation with a 2-strike breaker."""

    def __init__(
        self,
        policy: AntiThrashPolicy | None = None,
        policies: PoliciesConfig | None = None,
        recent_edit_window: int = 15,
    ) -> None:
        if policy is not None:
            self.policy = policy
        elif policies is not None:
            self.policy = policies.anti_thrash
        else:
            self.policy = load_policies().anti_thrash
        self.recent_edit_window = max(recent_edit_window, 1)

    def _load_tracker(self, state: RunState) -> AntiThrashState:
        raw = state.metadata.get(ANTI_THRASH_METADATA_KEY)
        if isinstance(raw, dict):
            return AntiThrashState.model_validate(raw)
        return AntiThrashState()

    def _save_tracker(self, state: RunState, tracker: AntiThrashState) -> None:
        state.metadata[ANTI_THRASH_METADATA_KEY] = tracker.model_dump(mode="json")

    def _check_repeated_call(
        self, tracker: AntiThrashState, tool_call: ToolCall
    ) -> str | None:
        sig = _normalize_tool_signature(tool_call)
        count = tracker.call_counts.get(sig, 0) + 1
        tracker.call_counts[sig] = count

        if tool_call.name == "read_file":
            raw_path = str(tool_call.arguments.get("path") or "")
            if raw_path:
                tracker.read_sig_targets[sig] = _normalize_path(raw_path)

        if count >= self.policy.repeat_call_threshold:
            return (
                f"Repeated identical tool call {tool_call.name!r} "
                f"({count}x >= threshold {self.policy.repeat_call_threshold})"
            )
        return None

    def _check_error_stagnation(
        self, tracker: AntiThrashState, result: ToolResult
    ) -> str | None:
        if not result.is_error:
            tracker.consecutive_errors = 0
            tracker.last_error_output = ""
            tracker.identical_error_streak = 0
            return None

        tracker.consecutive_errors += 1
        normalized_err = result.output.strip()
        if normalized_err and normalized_err == tracker.last_error_output:
            tracker.identical_error_streak += 1
        else:
            tracker.last_error_output = normalized_err
            tracker.identical_error_streak = 1

        if tracker.identical_error_streak >= self.policy.error_stagnation_threshold:
            return (
                f"Identical error repeated {tracker.identical_error_streak}x "
                f"(>= threshold {self.policy.error_stagnation_threshold})"
            )
        if tracker.consecutive_errors >= self.policy.error_stagnation_threshold:
            return (
                f"Error stagnation: {tracker.consecutive_errors} consecutive tool errors "
                f"(>= threshold {self.policy.error_stagnation_threshold})"
            )
        return None

    def _check_file_oscillation(
        self, tracker: AntiThrashState, tool_call: ToolCall, result: ToolResult
    ) -> str | None:
        if result.blocked:
            return None
        targets = _extract_patch_targets(tool_call, result)
        if not targets:
            return None

        self._invalidate_read_cache_for_targets(tracker, targets)

        cutoff = tracker.step_index - self.recent_edit_window
        tracker.recent_file_edits = [
            entry
            for entry in tracker.recent_file_edits
            if int(entry.get("step", 0)) > cutoff
        ]
        for path in targets:
            tracker.recent_file_edits.append({"path": path, "step": tracker.step_index})

        oscillating = []
        for path in targets:
            count = sum(1 for entry in tracker.recent_file_edits if entry["path"] == path)
            if count >= self.policy.file_oscillation_threshold:
                oscillating.append(f"{path} ({count}x)")

        if oscillating:
            return (
                "File edit oscillation in recent steps for "
                f"{', '.join(oscillating)} "
                f"(>= threshold {self.policy.file_oscillation_threshold})"
            )
        return None

    def _invalidate_read_cache_for_targets(
        self, tracker: AntiThrashState, targets: list[str]
    ) -> None:
        target_set = set(targets)
        stale_sigs = [
            sig
            for sig, read_path in tracker.read_sig_targets.items()
            if read_path in target_set
        ]
        for sig in stale_sigs:
            tracker.call_counts.pop(sig, None)
            tracker.read_sig_targets.pop(sig, None)

    def _build_nudge_message(self, strike: int, reasons: list[str]) -> Message:
        joined = "; ".join(reasons)
        return Message(
            role="user",
            content=(
                f"[ANTI-THRASH WARNING - Strike {strike}/{self.policy.strikes_before_abort}] "
                f"Detected thrashing behavior: {joined}. "
                "Stop repeating the same action or editing the same file blindly. "
                "Switch to a different diagnostic approach (for example, query_lineage, "
                "read_file on a different line range or related module, git_inspect, "
                "or run_sql_readonly with a revised query) before attempting another fix. "
                "A further thrash strike will abort this Run."
            ),
        )

    def on_post_tool_use(
        self, state: RunState, tool_call: ToolCall, result: ToolResult
    ) -> PostToolDecision:
        """Track thrashing signals and enforce the two-strike circuit breaker."""
        tracker = self._load_tracker(state)
        tracker.step_index += 1
        assistant_idx = _current_assistant_index(state)
        same_turn_struck = (
            assistant_idx is not None and tracker.last_strike_assistant_idx == assistant_idx
        )

        repeat_reason = self._check_repeated_call(tracker, tool_call)
        error_reason = self._check_error_stagnation(tracker, result)
        oscillation_reason = self._check_file_oscillation(tracker, tool_call, result)
        signals = [repeat_reason, error_reason, oscillation_reason]
        reasons = [msg for msg in signals if msg is not None]

        if same_turn_struck:
            # Let the model read Strike 1's warning after the current parallel tool batch ends.
            if result.is_error and tracker.last_error_strike_assistant_idx == assistant_idx:
                tracker.consecutive_errors = 0
                tracker.last_error_output = ""
                tracker.identical_error_streak = 0
            self._save_tracker(state, tracker)
            return PostToolDecision(action="allow")

        if not reasons:
            self._save_tracker(state, tracker)
            return PostToolDecision(action="allow")

        if error_reason is not None:
            tracker.consecutive_errors = 0
            tracker.last_error_output = ""
            tracker.identical_error_streak = 0
            tracker.last_error_strike_assistant_idx = assistant_idx

        tracker.strikes += 1
        tracker.last_strike_assistant_idx = assistant_idx
        summary = "; ".join(reasons)
        tracker.strike_reasons.append(summary)
        self._save_tracker(state, tracker)

        if tracker.strikes >= self.policy.strikes_before_abort:
            return PostToolDecision(
                action="allow",
                abort_status="ABORTED_THRASH",
                abort_reason=(
                    f"Anti-thrash circuit breaker tripped "
                    f"(strike {tracker.strikes}/{self.policy.strikes_before_abort}): {summary}"
                ),
            )

        return PostToolDecision(
            action="allow",
            injected_messages=[self._build_nudge_message(tracker.strikes, reasons)],
        )
