from __future__ import annotations

import re
import shlex
import shutil
import subprocess
from pathlib import Path

from src.core.approval_store import exclusive_file_lock

GIT_WORKTREE_TIMEOUT_SECONDS = 30.0

_HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")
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


def format_patch_error(patch_text: str, error: str | Exception) -> str:
    msg = str(error)
    lines = [ln.removesuffix("\r").strip() for ln in _split_diff_lines(patch_text)]
    if any(
        marker in patch_text
        for marker in ("*** Begin Patch", "*** Update File:", "*** End Patch")
    ):
        return f"{msg}\n{_UNIFIED_DIFF_EXAMPLE}"
    if "@@" in lines or "No valid patches in input" in msg:
        return (
            f"{msg}\nUnified diff hunk headers must include line numbers "
            "(e.g. '@@ -10,3 +10,3 @@'); use read_file first to get line numbers."
        )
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

    for line in _split_diff_lines(patch_text):
        if old_rem > 0 or new_rem > 0:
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
