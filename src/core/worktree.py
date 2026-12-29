from __future__ import annotations

import re
import shlex
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from src.core.approval_store import exclusive_file_lock

GIT_WORKTREE_TIMEOUT_SECONDS = 30.0

_HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")
_RECOUNT_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")
_ALLOWED_OUTSIDE_HUNK_PREFIXES = (
    "diff --git ",
    "index ",
    "old mode ",
    "new mode ",
    "new file mode ",
    "deleted file mode ",
    "old file mode ",
    "similarity index ",
    "dissimilarity index ",
    "rename from ",
    "rename to ",
    "copy from ",
    "copy to ",
    "--- ",
    "+++ ",
    "Binary files ",
)


@dataclass(frozen=True, slots=True)
class ValidatedPatch:
    targets: tuple[str, ...]
    patch_text: str
    recounted_hunks: int
    stripped_end_patch_trailer: bool = False
_UNIFIED_DIFF_EXAMPLE = (
    "Use standard unified diff format (not '*** Begin Patch' / '*** End Patch'), "
    "with line numbers on every hunk header, e.g.:\n"
    "--- a/path/to/file.py\n"
    "+++ b/path/to/file.py\n"
    "@@ -10,3 +10,3 @@\n"
    " context\n"
    "-old\n"
    "+new"
)


_CODEX_PATCH_LINE_PREFIXES = (
    "*** Begin Patch",
    "*** Update File:",
    "*** Add File:",
    "*** Delete File:",
    "*** End Patch",
)
_BARE_HUNK_RE = re.compile(r"^@@(?:.*@@)?$")
_ZERO_CONTEXT_HINT = (
    "Include at least 1 unchanged context line before and after changes in each hunk."
)
_RETRYABLE_PATCH_FAILED_RE = re.compile(r"error:\s+patch failed:\s+.+:\d+")
_RETRYABLE_PATCH_DOES_NOT_APPLY_RE = re.compile(r"error:\s+.+:\s+patch does not apply")
_END_PATCH_UNEXPECTED_MSGS = frozenset(
    {
        "Unexpected line inside unified diff hunk: '*** End Patch'",
        "Unexpected line outside unified diff hunk: '*** End Patch'",
    }
)


@dataclass(frozen=True, slots=True)
class _PatchHunk:
    old_target: str | None
    new_target: str | None
    leading_context: int
    trailing_context: int
    removed_lines: int

    @property
    def is_existing_file(self) -> bool:
        return self.old_target != "/dev/null" and self.new_target != "/dev/null"

    @property
    def lacks_edge_context(self) -> bool:
        return self.leading_context == 0 or self.trailing_context == 0


def _parse_patch_hunks(patch_text: str) -> list[_PatchHunk]:
    lines = _split_diff_lines(patch_text)
    hunks: list[_PatchHunk] = []
    old_target: str | None = None
    new_target: str | None = None
    idx = 0

    while idx < len(lines):
        hdr = lines[idx].removesuffix("\r")
        match = _RECOUNT_HUNK_HEADER_RE.match(hdr)
        if match is None:
            if hdr.startswith("diff --git "):
                old_target = None
                new_target = None
            elif hdr.startswith("--- "):
                old_target = hdr[4:].split("\t", 1)[0].strip()
                new_target = None
            elif hdr.startswith("+++ "):
                new_target = hdr[4:].split("\t", 1)[0].strip()
            idx += 1
            continue

        orig_old_len = int(match.group(2)) if match.group(2) is not None else 1
        orig_new_len = int(match.group(4)) if match.group(4) is not None else 1
        idx += 1
        exact = _try_consume_exact_hunk(lines, idx, orig_old_len, orig_new_len)
        if exact is not None:
            body, idx = exact
        else:
            old_rem = orig_old_len
            new_rem = orig_new_len
            body = []
            while idx < len(lines):
                body_line = lines[idx]
                body_hdr = body_line.removesuffix("\r")
                if _RECOUNT_HUNK_HEADER_RE.match(body_hdr) is not None or (
                    not body_line.startswith((" ", "+", "-"))
                    and _BARE_HUNK_RE.match(body_hdr.strip()) is not None
                ):
                    break
                if _is_file_header_boundary(
                    lines, idx, in_declared_hunk=(old_rem > 0 or new_rem > 0)
                ):
                    break
                if body_line.startswith("-"):
                    old_rem = max(old_rem - 1, 0)
                elif body_line.startswith("+"):
                    new_rem = max(new_rem - 1, 0)
                elif body_line.startswith(" ") or body_hdr == "":
                    old_rem = max(old_rem - 1, 0)
                    new_rem = max(new_rem - 1, 0)
                elif not body_hdr.startswith("\\ No newline"):
                    break
                body.append(body_line)
                idx += 1

        core = [ln for ln in body if not ln.removesuffix("\r").startswith("\\ No newline")]
        if not core:
            continue
        leading = 0
        for ln in core:
            if ln.startswith(" ") or ln.removesuffix("\r") == "":
                leading += 1
            else:
                break
        trailing = 0
        for ln in reversed(core):
            if ln.startswith(" ") or ln.removesuffix("\r") == "":
                trailing += 1
            else:
                break
        removed = sum(1 for ln in core if ln.startswith("-"))
        hunks.append(
            _PatchHunk(
                old_target=old_target,
                new_target=new_target,
                leading_context=leading,
                trailing_context=trailing,
                removed_lines=removed,
            )
        )

    return hunks


def has_zero_context_hunk(patch_text: str) -> bool:
    return any(
        hunk.is_existing_file and hunk.lacks_edge_context
        for hunk in _parse_patch_hunks(patch_text)
    )


def can_retry_with_unidiff_zero(patch_text: str) -> bool:
    edge_missing = [
        hunk
        for hunk in _parse_patch_hunks(patch_text)
        if hunk.is_existing_file and hunk.lacks_edge_context
    ]
    return bool(edge_missing) and all(hunk.removed_lines >= 1 for hunk in edge_missing)


def is_retryable_patch_apply_error(stderr: str) -> bool:
    """Return True only when every non-empty git apply stderr line is a context mismatch."""
    lines = [ln.strip() for ln in stderr.splitlines() if ln.strip()]
    if not lines:
        return False
    saw_does_not_apply = False
    for line in lines:
        if _RETRYABLE_PATCH_DOES_NOT_APPLY_RE.fullmatch(line):
            saw_does_not_apply = True
        elif not _RETRYABLE_PATCH_FAILED_RE.fullmatch(line):
            return False
    return saw_does_not_apply


def format_patch_error(patch_text: str, error: str | Exception) -> str:
    msg = str(error)
    diff_lines = _split_diff_lines(patch_text)
    unprefixed = [
        ln.removesuffix("\r").strip()
        for ln in diff_lines
        if not ln.startswith((" ", "+", "-"))
    ]
    has_bare_hunk = any(
        _BARE_HUNK_RE.match(ln) is not None and _RECOUNT_HUNK_HEADER_RE.match(ln) is None
        for ln in unprefixed
    )
    codex_lines = [ln for ln in unprefixed if ln.startswith(_CODEX_PATCH_LINE_PREFIXES)]
    if codex_lines:
        non_empty = [
            ln.removesuffix("\r").strip()
            for ln in diff_lines
            if ln.removesuffix("\r").strip()
        ]
        if (
            codex_lines == ["*** End Patch"]
            and non_empty
            and non_empty[-1] == "*** End Patch"
        ):
            if has_bare_hunk:
                return (
                    f"{msg}\n"
                    "Remove the trailing '*** End Patch' line and add line numbers "
                    "to every hunk header.\n"
                    f"{_UNIFIED_DIFF_EXAMPLE}"
                )
            if msg in _END_PATCH_UNEXPECTED_MSGS:
                return (
                    f"{msg}\n"
                    "Remove only the trailing '*** End Patch' line and resubmit the unified diff.\n"
                    f"{_UNIFIED_DIFF_EXAMPLE}"
                )
        return f"{msg}\n{_UNIFIED_DIFF_EXAMPLE}"
    if has_bare_hunk or "No valid patches in input" in msg:
        return (
            f"{msg}\nUnified diff hunk headers must include line numbers "
            "(e.g. '@@ -10,3 +10,3 @@'); use read_file first to get line numbers."
        )
    apply_err = msg.removeprefix("git apply --check failed:\n")
    if is_retryable_patch_apply_error(apply_err) and has_zero_context_hunk(patch_text):
        return f"{msg}\n{_ZERO_CONTEXT_HINT}"
    return msg
_ALLOWED_PATCH_MODES = frozenset({"100644", "100755"})
_MODE_HEADER_RE = re.compile(
    r"^(?:new\s+file\s+|deleted\s+file\s+|old\s+file\s+|old\s+|new\s+)?mode(?:\s+(.*))?$",
    re.IGNORECASE,
)
_INDEX_HEADER_RE = re.compile(
    r"^index\s+[0-9a-f]+\.\.[0-9a-f]+(?:\s+(.*))?$",
    re.IGNORECASE,
)
_GIT_C_ESCAPE_MAP = {
    "a": ord("\a"),
    "b": ord("\b"),
    "f": ord("\f"),
    "n": ord("\n"),
    "r": ord("\r"),
    "t": ord("\t"),
    "v": ord("\v"),
    "\\": ord("\\"),
    '"': ord('"'),
}


def _unescape_git_c_quoted(quoted: str) -> str:
    inner = quoted[1:-1]
    buf = bytearray()
    idx = 0
    length = len(inner)
    while idx < length:
        ch = inner[idx]
        if ch != "\\":
            buf.extend(ch.encode("utf-8"))
            idx += 1
            continue
        if idx + 1 >= length:
            buf.append(ord("\\"))
            idx += 1
            continue
        nxt = inner[idx + 1]
        if nxt in _GIT_C_ESCAPE_MAP:
            buf.append(_GIT_C_ESCAPE_MAP[nxt])
            idx += 2
        elif (
            idx + 3 < length
            and inner[idx + 1] in "01234567"
            and inner[idx + 2] in "01234567"
            and inner[idx + 3] in "01234567"
        ):
            buf.append(int(inner[idx + 1 : idx + 4], 8))
            idx += 4
        else:
            buf.extend(nxt.encode("utf-8"))
            idx += 2
    return buf.decode("utf-8")


def _split_c_quoted_tokens(rest: str) -> list[str] | None:
    tokens: list[str] = []
    idx = 0
    length = len(rest)
    while idx < length:
        while idx < length and rest[idx] == " ":
            idx += 1
        if idx >= length:
            break
        if rest[idx] == '"':
            start = idx
            idx += 1
            closed = False
            while idx < length:
                if rest[idx] == "\\":
                    idx += 2
                    continue
                if rest[idx] == '"':
                    idx += 1
                    closed = True
                    break
                idx += 1
            if not closed:
                return None
            if idx < length and rest[idx] != " ":
                return None
            tokens.append(rest[start:idx])
        else:
            start = idx
            while idx < length and rest[idx] != " ":
                if rest[idx] == '"':
                    return None
                idx += 1
            tokens.append(rest[start:idx])
    return tokens


def _split_diff_lines(patch_text: str) -> list[str]:
    """Split unified diff text strictly on `\\n` without stripping `\\r` from hunk bodies."""
    lines = patch_text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def _needs_git_c_quoting(path: str) -> bool:
    return any(
        ch.isspace() or ch in ('"', "\\") or ord(ch) < 32 or ord(ch) == 127 or ord(ch) > 127
        for ch in path
    )


def _quote_git_path(path: str) -> str:
    esc_map = {
        "\a": "\\a",
        "\b": "\\b",
        "\f": "\\f",
        "\n": "\\n",
        "\r": "\\r",
        "\t": "\\t",
        "\v": "\\v",
        "\\": "\\\\",
        '"': '\\"',
    }
    out: list[str] = ['"']
    for ch in path:
        if ch in esc_map:
            out.append(esc_map[ch])
        elif ord(ch) < 32 or ord(ch) == 127 or ord(ch) > 127:
            for byte in ch.encode("utf-8"):
                out.append(f"\\{byte:03o}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _normalize_header_token(raw_token: str, prefix: str) -> str:
    stripped = raw_token.strip()
    if not stripped or stripped == "/dev/null":
        return stripped
    was_quoted = len(stripped) >= 2 and stripped[0] == '"' and stripped[-1] == '"'
    unquoted = _unescape_git_c_quoted(stripped) if was_quoted else stripped
    if not unquoted or unquoted in {"/dev/null", ".."} or unquoted.startswith(("/", "../")):
        return stripped
    if unquoted.startswith("./"):
        cleaned = unquoted
        while cleaned.startswith("./"):
            cleaned = cleaned[2:]
        if not cleaned or cleaned == ".." or cleaned.startswith("../"):
            return stripped
        normalized = f"{prefix}{cleaned}"
    elif unquoted.startswith(("a/", "b/")):
        return stripped
    else:
        normalized = f"{prefix}{unquoted}"
    if was_quoted or _needs_git_c_quoting(normalized):
        return _quote_git_path(normalized)
    return normalized


def _clean_patch_path(raw: str, *, strip_ab_prefix: bool = True) -> str:
    cleaned = raw.strip()
    if not cleaned or cleaned == "/dev/null":
        return ""
    if len(cleaned) >= 2 and cleaned[0] == '"' and cleaned[-1] == '"':
        cleaned = _unescape_git_c_quoted(cleaned)
    if not cleaned or cleaned == "/dev/null":
        return ""
    if cleaned.startswith("./"):
        while cleaned.startswith("./"):
            cleaned = cleaned[2:]
        return cleaned
    if strip_ab_prefix and cleaned.startswith(("a/", "b/")):
        cleaned = cleaned[2:]
    return cleaned


def extract_raw_patch_paths(patch_text: str) -> list[str]:
    """Extract all workspace-relative candidate file paths from a unified diff & reject symlinks/submodules."""
    targets: list[str] = []
    old_rem = 0
    new_rem = 0
    pending_diff_line: str | None = None
    block_has_explicit_headers = False

    def _record(cleaned: str) -> None:
        if cleaned and cleaned not in targets:
            targets.append(cleaned)

    def _add(raw_path: str, *, strip_ab_prefix: bool = True) -> None:
        _record(_clean_patch_path(raw_path, strip_ab_prefix=strip_ab_prefix))

    def _flush_pending_diff() -> None:
        nonlocal pending_diff_line, block_has_explicit_headers
        if pending_diff_line is not None and not block_has_explicit_headers:
            try:
                tokens = shlex.split(pending_diff_line)
            except ValueError:
                tokens = pending_diff_line.split()
            for tok in tokens[2:]:
                _add(tok, strip_ab_prefix=True)
        pending_diff_line = None
        block_has_explicit_headers = False

    lines = _split_diff_lines(patch_text)
    for idx, line in enumerate(lines):
        if old_rem > 0 or new_rem > 0:
            if _starts_file_header_before_hunk(lines, idx):
                old_rem = 0
                new_rem = 0
            else:
                if line.startswith("-"):
                    old_rem = max(old_rem - 1, 0)
                elif line.startswith("+"):
                    new_rem = max(new_rem - 1, 0)
                elif not line.startswith("\\ No newline"):
                    old_rem = max(old_rem - 1, 0)
                    new_rem = max(new_rem - 1, 0)
                continue

        hdr = line.removesuffix("\r")
        hunk_match = _HUNK_HEADER_RE.match(hdr)
        if hunk_match:
            old_rem = int(hunk_match.group(1)) if hunk_match.group(1) is not None else 1
            new_rem = int(hunk_match.group(2)) if hunk_match.group(2) is not None else 1
            continue

        mode_match = _MODE_HEADER_RE.match(hdr)
        if mode_match is not None:
            mode_val = (mode_match.group(1) or "").strip()
            if mode_val not in _ALLOWED_PATCH_MODES:
                raise PermissionError(
                    "Symbolic link or submodule (non-regular file mode) in apply_patch is forbidden."
                )
        index_match = _INDEX_HEADER_RE.match(hdr)
        if index_match is not None:
            index_mode = (index_match.group(1) or "").strip()
            if index_mode and index_mode not in _ALLOWED_PATCH_MODES:
                raise PermissionError(
                    "Symbolic link or submodule (non-regular file mode) in apply_patch is forbidden."
                )

        if hdr.startswith("diff --git "):
            _flush_pending_diff()
            rest = hdr[len("diff --git ") :]
            resolved_line = False
            if '"' in rest:
                quoted_tokens = _split_c_quoted_tokens(rest)
                if quoted_tokens is not None and len(quoted_tokens) == 2:
                    for tok in quoted_tokens:
                        _add(tok, strip_ab_prefix=True)
                    resolved_line = True
                else:
                    try:
                        shlex_tokens = shlex.split(hdr)
                    except ValueError:
                        shlex_tokens = []
                    if len(shlex_tokens) == 4:
                        for tok in shlex_tokens[2:]:
                            _add(tok, strip_ab_prefix=True)
                        resolved_line = True
            elif rest.startswith("a/") and len(rest) >= 5 and (len(rest) - 5) % 2 == 0:
                half = (len(rest) - 5) // 2
                candidate = rest[2 : 2 + half]
                if candidate and rest == f"a/{candidate} b/{candidate}":
                    _record(candidate)
                    resolved_line = True
            elif len(rest) >= 3 and (len(rest) - 1) % 2 == 0:
                half = (len(rest) - 1) // 2
                candidate = rest[:half]
                if candidate and rest[half] == " " and rest == f"{candidate} {candidate}":
                    _add(candidate, strip_ab_prefix=True)
                    resolved_line = True
            if not resolved_line:
                pending_diff_line = hdr
                block_has_explicit_headers = False
            continue

        if hdr.startswith(("--- ", "+++ ")):
            _add(hdr[4:].split("\t", 1)[0], strip_ab_prefix=True)
            if pending_diff_line is not None:
                block_has_explicit_headers = True
            continue

        for prefix in ("rename from ", "rename to ", "copy from ", "copy to "):
            if hdr.startswith(prefix):
                _add(hdr[len(prefix) :], strip_ab_prefix=False)
                if pending_diff_line is not None:
                    block_has_explicit_headers = True
                break

    _flush_pending_diff()

    if not targets:
        raise ValueError("Patch contains no valid target files.")
    return targets


def normalize_unified_diff_headers(patch_text: str) -> str:
    """Normalize non-`a/`/`b/` diff headers so `git apply -p1` matches extracted targets."""
    lines = _split_diff_lines(patch_text)
    out: list[str] = []
    old_rem = 0
    new_rem = 0
    idx = 0

    while idx < len(lines):
        line = lines[idx]
        if old_rem > 0 or new_rem > 0:
            if line.startswith("-"):
                old_rem = max(old_rem - 1, 0)
            elif line.startswith("+"):
                new_rem = max(new_rem - 1, 0)
            elif not line.startswith("\\ No newline"):
                old_rem = max(old_rem - 1, 0)
                new_rem = max(new_rem - 1, 0)
            out.append(line)
            idx += 1
            continue

        hdr = line.removesuffix("\r")
        hunk_match = _HUNK_HEADER_RE.match(hdr)
        if hunk_match:
            old_rem = int(hunk_match.group(1)) if hunk_match.group(1) is not None else 1
            new_rem = int(hunk_match.group(2)) if hunk_match.group(2) is not None else 1
            out.append(hdr)
            idx += 1
            continue

        if hdr.startswith("diff --git "):
            rest = hdr[len("diff --git ") :]
            if '"' in rest:
                tokens = _split_c_quoted_tokens(rest)
                if tokens is None or len(tokens) != 2:
                    try:
                        shlex_tokens = shlex.split(hdr)
                    except ValueError:
                        shlex_tokens = []
                    tokens = shlex_tokens[2:] if len(shlex_tokens) == 4 else None
                if tokens is not None and len(tokens) == 2:
                    norm_a = _normalize_header_token(tokens[0], "a/")
                    norm_b = _normalize_header_token(tokens[1], "b/")
                    out.append(f"diff --git {norm_a} {norm_b}")
                    idx += 1
                    continue
            elif rest.startswith("a/") and len(rest) >= 5 and (len(rest) - 5) % 2 == 0:
                half = (len(rest) - 5) // 2
                cand = rest[2 : 2 + half]
                if cand and rest == f"a/{cand} b/{cand}":
                    out.append(hdr)
                    idx += 1
                    continue
            elif len(rest) >= 3 and (len(rest) - 1) % 2 == 0:
                half = (len(rest) - 1) // 2
                cand = rest[:half]
                if cand and rest[half] == " " and rest == f"{cand} {cand}":
                    norm_a = _normalize_header_token(cand, "a/")
                    norm_b = _normalize_header_token(cand, "b/")
                    out.append(f"diff --git {norm_a} {norm_b}")
                    idx += 1
                    continue
            parts = rest.split()
            if len(parts) == 2:
                norm_a = _normalize_header_token(parts[0], "a/")
                norm_b = _normalize_header_token(parts[1], "b/")
                out.append(f"diff --git {norm_a} {norm_b}")
                idx += 1
                continue

        if (
            hdr.startswith("--- ")
            and idx + 1 < len(lines)
            and lines[idx + 1].removesuffix("\r").startswith("+++ ")
        ):
            next_hdr = lines[idx + 1].removesuffix("\r")
            old_body, old_sep, old_tail = hdr[4:].partition("\t")
            new_body, new_sep, new_tail = next_hdr[4:].partition("\t")
            norm_old = _normalize_header_token(old_body, "a/")
            norm_new = _normalize_header_token(new_body, "b/")
            out.append(f"--- {norm_old}{old_sep}{old_tail}")
            out.append(f"+++ {norm_new}{new_sep}{new_tail}")
            idx += 2
            continue

        out.append(hdr)
        idx += 1

    return ("\n".join(out) + "\n") if out else ""


def _is_file_header_boundary(lines: list[str], idx: int, *, in_declared_hunk: bool) -> bool:
    hdr = lines[idx].removesuffix("\r")
    if hdr.startswith(
        (
            "diff --git ",
            "index ",
            "rename ",
            "copy ",
            "similarity ",
            "dissimilarity ",
            "Binary files ",
        )
    ):
        return True
    if _MODE_HEADER_RE.match(hdr) is not None or _INDEX_HEADER_RE.match(hdr) is not None:
        return True
    if hdr.startswith(("+++ b/", "+++ /dev/null")):
        return True
    if (
        hdr.startswith(("--- a/", "--- /dev/null"))
        and idx + 1 < len(lines)
        and lines[idx + 1].removesuffix("\r").startswith(("+++ b/", "+++ /dev/null"))
    ):
        return True
    if in_declared_hunk:
        return False
    if hdr.startswith("+++ "):
        return True
    return (
        hdr.startswith("--- ")
        and idx + 1 < len(lines)
        and lines[idx + 1].removesuffix("\r").startswith("+++ ")
    )


_GIT_RENAME_META_PREFIXES = (
    "similarity index ",
    "dissimilarity index ",
    "rename from ",
    "rename to ",
    "copy from ",
    "copy to ",
    "index ",
    "old mode ",
    "new mode ",
)


def _has_matching_git_rename_header(
    lines: list[str], idx: int, old_path: str, new_path: str
) -> bool:
    saw_from = False
    saw_to = False
    pos = idx - 1
    while pos >= 0:
        hdr = lines[pos].removesuffix("\r")
        if hdr == f"diff --git a/{old_path} b/{new_path}":
            return saw_from and saw_to
        if hdr == f"rename from {old_path}":
            saw_from = True
        elif hdr == f"rename to {new_path}":
            saw_to = True
        elif not hdr.startswith(_GIT_RENAME_META_PREFIXES):
            return False
        pos -= 1
    return False


def _starts_file_header_before_hunk(lines: list[str], idx: int) -> bool:
    if idx + 2 >= len(lines):
        return False
    old_hdr = lines[idx].removesuffix("\r").split("\t", 1)[0]
    new_hdr = lines[idx + 1].removesuffix("\r").split("\t", 1)[0]
    nxt_hdr = lines[idx + 2].removesuffix("\r")
    if (
        _RECOUNT_HUNK_HEADER_RE.match(nxt_hdr) is None
        and _BARE_HUNK_RE.match(nxt_hdr.strip()) is None
    ):
        return False
    if old_hdr == "--- /dev/null" and new_hdr.startswith("+++ b/") and len(new_hdr) > 6:
        return True
    if old_hdr.startswith("--- a/") and len(old_hdr) > 6 and new_hdr == "+++ /dev/null":
        return True
    if (
        old_hdr.startswith("--- a/")
        and len(old_hdr) > 6
        and new_hdr.startswith("+++ b/")
        and len(new_hdr) > 6
    ):
        old_path = old_hdr[6:]
        new_path = new_hdr[6:]
        if old_path == new_path:
            return True
        return _has_matching_git_rename_header(lines, idx, old_path, new_path)
    return False


def _try_consume_exact_hunk(
    lines: list[str], start_idx: int, orig_old_len: int, orig_new_len: int
) -> tuple[list[str], int] | None:
    old_rem = orig_old_len
    new_rem = orig_new_len
    idx = start_idx
    body: list[str] = []
    while old_rem > 0 or new_rem > 0:
        if idx >= len(lines):
            return None
        line = lines[idx]
        line_hdr = line.removesuffix("\r")
        if line.startswith("-"):
            if old_rem == 0:
                return None
            old_rem -= 1
        elif line.startswith("+"):
            if new_rem == 0:
                return None
            new_rem -= 1
        elif line.startswith(" ") or line_hdr == "":
            if old_rem == 0 or new_rem == 0:
                return None
            old_rem -= 1
            new_rem -= 1
        elif line_hdr.startswith("\\ No newline"):
            pass
        else:
            return None
        body.append(line)
        idx += 1
    if idx < len(lines) and lines[idx].removesuffix("\r").startswith("\\ No newline"):
        body.append(lines[idx])
        idx += 1
    if idx < len(lines):
        nxt = lines[idx].removesuffix("\r")
        if not (
            nxt == ""
            or _RECOUNT_HUNK_HEADER_RE.match(nxt) is not None
            or _is_file_header_boundary(lines, idx, in_declared_hunk=False)
        ):
            return None
    if (
        len(body) >= 2
        and idx < len(lines)
        and _starts_file_header_before_hunk(lines, idx - 2)
    ):
        return None
    if (
        body
        and idx + 1 < len(lines)
        and _starts_file_header_before_hunk(lines, idx - 1)
    ):
        return None
    if not body:
        return None
    return body, idx


def _reject_non_regular_mode(hdr: str) -> bool:
    mode_match = _MODE_HEADER_RE.match(hdr)
    if mode_match is not None:
        mode_val = (mode_match.group(1) or "").strip()
        if mode_val not in _ALLOWED_PATCH_MODES:
            raise PermissionError(
                "Symbolic link or submodule (non-regular file mode) in apply_patch is forbidden."
            )
        return True
    index_match = _INDEX_HEADER_RE.match(hdr)
    if index_match is not None:
        index_mode = (index_match.group(1) or "").strip()
        if index_mode and index_mode not in _ALLOWED_PATCH_MODES:
            raise PermissionError(
                "Symbolic link or submodule (non-regular file mode) in apply_patch is forbidden."
            )
        return True
    return False


def _require_hunk_change(body: list[str]) -> None:
    if not any(line.startswith(("+", "-")) for line in body):
        raise ValueError(
            "Unified diff hunk has no additions or deletions; "
            "include '-'/'+' change lines or remove the unchanged hunk."
        )


def _recount_unified_diff_hunks(patch_text: str) -> tuple[str, int, bool]:
    lines = _split_diff_lines(patch_text)
    out: list[str] = []
    recounted_hunks = 0
    saw_minus_header = False
    saw_plus_without_hunk = False
    saw_git_file_op = False
    missing_hunk = False
    idx = 0

    while idx < len(lines):
        hdr = lines[idx].removesuffix("\r")
        match = _RECOUNT_HUNK_HEADER_RE.match(hdr)
        if match is None:
            if _BARE_HUNK_RE.match(hdr.strip()) is not None:
                raise ValueError("Unified diff hunk header is missing line numbers.")
            if _reject_non_regular_mode(hdr):
                if _MODE_HEADER_RE.match(hdr) is not None and not saw_plus_without_hunk:
                    saw_git_file_op = True
                saw_minus_header = False
                out.append(hdr)
                idx += 1
                continue
            if hdr.startswith("+++ "):
                if not saw_minus_header:
                    raise ValueError(
                        f"Unexpected dangling '+++ ' header outside unified diff hunk: {hdr!r}"
                    )
                saw_minus_header = False
                saw_plus_without_hunk = True
                out.append(hdr)
                idx += 1
                continue
            if hdr.startswith(("diff --git ", "--- ")):
                if saw_plus_without_hunk and not saw_git_file_op:
                    missing_hunk = True
                saw_plus_without_hunk = False
                if hdr.startswith("diff --git "):
                    saw_git_file_op = False
            if hdr.startswith(("rename ", "copy ")):
                saw_git_file_op = True
            if hdr == "" or hdr.startswith(_ALLOWED_OUTSIDE_HUNK_PREFIXES):
                saw_minus_header = hdr.startswith("--- ")
                out.append(hdr)
                idx += 1
                continue
            raise ValueError(f"Unexpected line outside unified diff hunk: {hdr!r}")

        saw_minus_header = False
        saw_plus_without_hunk = False
        saw_git_file_op = False
        old_start = int(match.group(1))
        orig_old_len = int(match.group(2)) if match.group(2) is not None else 1
        new_start = int(match.group(3))
        orig_new_len = int(match.group(4)) if match.group(4) is not None else 1
        tail = match.group(5)
        idx += 1

        exact = _try_consume_exact_hunk(lines, idx, orig_old_len, orig_new_len)
        if exact is not None:
            body, idx = exact
            _require_hunk_change(body)
            out.append(hdr)
            out.extend(body)
            continue

        orig_old_rem = orig_old_len
        orig_new_rem = orig_new_len
        body = []
        while idx < len(lines):
            body_line = lines[idx]
            body_hdr = body_line.removesuffix("\r")
            if (
                _RECOUNT_HUNK_HEADER_RE.match(body_hdr) is not None
                or (
                    not body_line.startswith((" ", "+", "-"))
                    and _BARE_HUNK_RE.match(body_hdr.strip()) is not None
                )
            ):
                break
            if _is_file_header_boundary(
                lines, idx, in_declared_hunk=(orig_old_rem > 0 or orig_new_rem > 0)
            ):
                break
            if body_line.startswith("-"):
                orig_old_rem = max(orig_old_rem - 1, 0)
                body.append(body_line)
                idx += 1
                continue
            if body_line.startswith("+"):
                orig_new_rem = max(orig_new_rem - 1, 0)
                body.append(body_line)
                idx += 1
                continue
            if body_line.startswith(" "):
                orig_old_rem = max(orig_old_rem - 1, 0)
                orig_new_rem = max(orig_new_rem - 1, 0)
                body.append(body_line)
                idx += 1
                continue
            if body_hdr == "":
                if idx + 1 >= len(lines) or _is_file_header_boundary(
                    lines, idx + 1, in_declared_hunk=False
                ) or _RECOUNT_HUNK_HEADER_RE.match(lines[idx + 1].removesuffix("\r")) is not None:
                    break
                orig_old_rem = max(orig_old_rem - 1, 0)
                orig_new_rem = max(orig_new_rem - 1, 0)
                body.append(body_line)
                idx += 1
                continue
            if body_hdr.startswith("\\ No newline"):
                body.append(body_line)
                idx += 1
                continue
            raise ValueError(f"Unexpected line inside unified diff hunk: {body_hdr!r}")

        if not body:
            if idx < len(lines):
                _reject_non_regular_mode(lines[idx].removesuffix("\r"))
                if _is_file_header_boundary(lines, idx, in_declared_hunk=False):
                    raise ValueError(
                        "Unified diff hunk contains no body lines before the next file header."
                    )
            raise ValueError("Unified diff hunk must not be empty.")
        old_len = sum(
            1 for line in body if line.startswith((" ", "-")) or line.removesuffix("\r") == ""
        )
        new_len = sum(
            1 for line in body if line.startswith((" ", "+")) or line.removesuffix("\r") == ""
        )
        _require_hunk_change(body)
        if old_len != orig_old_len or new_len != orig_new_len:
            recounted_hunks += 1
        out.append(f"@@ -{old_start},{old_len} +{new_start},{new_len} @@{tail}")
        out.extend(body)

    if saw_plus_without_hunk and not saw_git_file_op:
        missing_hunk = True
    rebuilt = ("\n".join(out) + "\n") if out else ""
    return rebuilt, recounted_hunks, missing_hunk


def strip_standalone_trailing_end_patch(patch_text: str) -> tuple[str, bool]:
    lines = _split_diff_lines(patch_text)
    unprefixed = [ln for ln in lines if not ln.startswith((" ", "+", "-"))]
    codex_lines = [
        ln.removesuffix("\r").strip()
        for ln in unprefixed
        if ln.removesuffix("\r").strip().startswith(_CODEX_PATCH_LINE_PREFIXES)
    ]
    has_bare_hunk = any(
        _BARE_HUNK_RE.match(ln.removesuffix("\r").strip()) is not None
        and _RECOUNT_HUNK_HEADER_RE.match(ln.removesuffix("\r")) is None
        for ln in unprefixed
    )
    last_non_empty = next(
        (
            idx
            for idx in range(len(lines) - 1, -1, -1)
            if lines[idx].removesuffix("\r").strip() != ""
        ),
        None,
    )
    if (
        codex_lines != ["*** End Patch"]
        or has_bare_hunk
        or last_non_empty is None
        or lines[last_non_empty].removesuffix("\r").strip() != "*** End Patch"
    ):
        return patch_text, False
    kept = lines[:last_non_empty]
    if not kept:
        return patch_text, False
    return "\n".join(kept) + "\n", True


def normalize_and_recount_unified_diff(
    patch_text: str,
    *,
    validate_targets: Callable[[str], list[str]],
) -> ValidatedPatch:
    original_targets = validate_targets(patch_text)
    cleaned_patch, stripped_end_patch = strip_standalone_trailing_end_patch(patch_text)
    header_normalized = normalize_unified_diff_headers(cleaned_patch)
    header_targets = validate_targets(header_normalized)
    if set(header_targets) != set(original_targets):
        raise PermissionError("Unified diff target set changed after header normalization.")
    recounted_patch, recounted_hunks, missing_hunk = _recount_unified_diff_hunks(
        header_normalized
    )
    final_targets = validate_targets(recounted_patch)
    if set(final_targets) != set(original_targets):
        raise PermissionError("Unified diff target set changed after hunk recount.")
    if missing_hunk:
        raise ValueError("Unified diff file header is missing a hunk.")
    return ValidatedPatch(
        targets=tuple(original_targets),
        patch_text=recounted_patch,
        recounted_hunks=recounted_hunks,
        stripped_end_patch_trailer=stripped_end_patch,
    )


_IGNORED_PREFIXES = (
    ".scratch/",
    "lakehouse/",
    "incidents/",
    "dbt_project/target/",
    "dbt_project/logs/",
    "dbt_project/dbt_packages/",
)
_IGNORED_EXACT = frozenset({".scratch", "lakehouse", "incidents", "dbt_project/.user.yml"})


def _is_ignored_workspace_path(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/").lstrip("./")
    if norm in _IGNORED_EXACT or norm.startswith(_IGNORED_PREFIXES):
        return True
    parts = norm.split("/")
    return "__pycache__" in parts or norm.endswith(".pyc")


class RunWorktreeManager:
    """Manage per-Run detached git worktrees isolated from the production workspace."""

    @staticmethod
    def worktree_path(runs_dir: Path, run_id: str) -> Path:
        return runs_dir.resolve() / run_id / "worktree"

    @staticmethod
    def _ensure_git_repo(workspace_dir: Path) -> Path:
        resolved = workspace_dir.resolve()
        if not (resolved / ".git").exists():
            raise ValueError(f"Workspace is not a git repository: {resolved}")
        return resolved

    @staticmethod
    def _git_common_dir(repo_root: Path) -> Path:
        dot_git = repo_root / ".git"
        if dot_git.is_dir():
            return dot_git
        if dot_git.is_file():
            try:
                content = dot_git.read_text(encoding="utf-8").strip()
            except OSError:
                return dot_git
            if content.startswith("gitdir:"):
                git_dir = (repo_root / content[len("gitdir:") :].strip()).resolve()
                common_file = git_dir / "commondir"
                try:
                    common = common_file.read_text(encoding="utf-8").strip()
                except OSError:
                    common = ""
                if common:
                    return (git_dir / common).resolve()
                return git_dir
        return dot_git

    @classmethod
    def create(cls, workspace_dir: Path, runs_dir: Path, run_id: str) -> Path:
        """Create a clean detached git worktree at `runs/<run_id>/worktree` from `HEAD`."""
        repo_root = cls._ensure_git_repo(workspace_dir)
        wt = cls.worktree_path(runs_dir, run_id)
        with exclusive_file_lock("worktree", cls._git_common_dir(repo_root)):
            if wt.exists():
                cls._cleanup_unlocked(repo_root, wt)
            wt.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "-C", str(repo_root), "worktree", "add", "--detach", str(wt), "HEAD"],
                check=True,
                capture_output=True,
                text=True,
                timeout=GIT_WORKTREE_TIMEOUT_SECONDS,
            )
        return wt

    @staticmethod
    def _status_entries(worktree_dir: Path) -> list[tuple[str, str]]:
        proc = subprocess.run(
            ["git", "-C", str(worktree_dir), "status", "--porcelain=v1", "-z", "--untracked-files=all"],
            check=True,
            capture_output=True,
            timeout=GIT_WORKTREE_TIMEOUT_SECONDS,
        )
        tokens = [tok.decode("utf-8", errors="replace") for tok in proc.stdout.split(b"\0") if tok]
        entries: list[tuple[str, str]] = []
        idx = 0
        while idx < len(tokens):
            token = tokens[idx]
            status_code = token[:2]
            path_part = token[3:]
            # Renames emit a second NUL token for the original path.
            if status_code[0] in ("R", "C") or status_code[1] in ("R", "C"):
                idx += 1
            norm = path_part.replace("\\", "/").lstrip("./")
            if not _is_ignored_workspace_path(norm):
                entries.append((status_code, norm))
            idx += 1
        return entries

    @classmethod
    def changed_files(cls, worktree_dir: Path) -> list[str]:
        """Return sorted workspace-relative paths modified or added inside `worktree_dir`."""
        return sorted({path for _status, path in cls._status_entries(worktree_dir)})

    @classmethod
    def unified_diff(cls, worktree_dir: Path) -> str:
        """Return the complete unified diff of tracked and new files inside `worktree_dir`."""
        resolved = worktree_dir.resolve()
        entries = cls._status_entries(resolved)
        if not entries:
            return ""

        tracked_paths = [path for status, path in entries if status != "??"]
        untracked_paths = [path for status, path in entries if status == "??"]
        chunks: list[str] = []

        if tracked_paths:
            diff_proc = subprocess.run(
                [
                    "git",
                    "-C",
                    str(resolved),
                    "-c",
                    "diff.mnemonicPrefix=false",
                    "-c",
                    "diff.noprefix=false",
                    "diff",
                    "--src-prefix=a/",
                    "--dst-prefix=b/",
                    "HEAD",
                    "--",
                    *tracked_paths,
                ],
                check=True,
                capture_output=True,
                timeout=GIT_WORKTREE_TIMEOUT_SECONDS,
            )
            diff_stdout = diff_proc.stdout.decode("utf-8", errors="replace")
            if diff_stdout.strip():
                chunks.append(diff_stdout.rstrip("\n"))

        for rel in sorted(dict.fromkeys(untracked_paths)):
            untracked_proc = subprocess.run(
                [
                    "git",
                    "-C",
                    str(resolved),
                    "-c",
                    "diff.mnemonicPrefix=false",
                    "-c",
                    "diff.noprefix=false",
                    "diff",
                    "--no-index",
                    "--src-prefix=a/",
                    "--dst-prefix=b/",
                    "--",
                    "/dev/null",
                    rel,
                ],
                check=False,
                capture_output=True,
                timeout=GIT_WORKTREE_TIMEOUT_SECONDS,
            )
            if untracked_proc.returncode not in (0, 1):
                err_txt = untracked_proc.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"git diff --no-index failed for {rel}: {err_txt}")
            untracked_stdout = untracked_proc.stdout.decode("utf-8", errors="replace")
            if untracked_stdout.strip():
                chunks.append(untracked_stdout.rstrip("\n"))

        return "\n".join(chunks) + ("\n" if chunks else "")

    @staticmethod
    def _cleanup_unlocked(repo_root: Path, worktree_dir: Path) -> None:
        wt = worktree_dir.resolve()
        try:
            subprocess.run(
                ["git", "-C", str(repo_root), "worktree", "remove", "--force", str(wt)],
                check=False,
                capture_output=True,
                text=True,
                timeout=GIT_WORKTREE_TIMEOUT_SECONDS,
            )
        except (OSError, subprocess.SubprocessError):
            pass
        if wt.exists():
            shutil.rmtree(wt, ignore_errors=True)
        try:
            subprocess.run(
                ["git", "-C", str(repo_root), "worktree", "prune"],
                check=False,
                capture_output=True,
                text=True,
                timeout=GIT_WORKTREE_TIMEOUT_SECONDS,
            )
        except (OSError, subprocess.SubprocessError):
            pass

    @classmethod
    def cleanup(cls, workspace_dir: Path, worktree_dir: Path) -> None:
        """Remove `worktree_dir` cleanly from git worktree metadata and disk."""
        repo_root = workspace_dir.resolve()
        if not (repo_root / ".git").exists():
            cls._cleanup_unlocked(repo_root, worktree_dir)
            return
        with exclusive_file_lock("worktree", cls._git_common_dir(repo_root)):
            cls._cleanup_unlocked(repo_root, worktree_dir)
