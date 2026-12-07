from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable
from urllib.parse import urlsplit

from pydantic import BaseModel, Field

from src.core.context import CheckpointStore, RunState
from src.core.project import _validate_git_ref_fragment
from src.core.rca import ApprovalPacket

GITHUB_PR_BODY_MAX_CHARS = 65_536

_SAFE_INCIDENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SCP_GITHUB_RE = re.compile(
    r"^(?:[^@\s/]+@)?github\.com:([^/\s]+)/([^/\s]+?)/?$",
    re.IGNORECASE,
)
_GITHUB_SLUG_PART_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_CONVERGED_MARKER_RE = re.compile(
    r"<!--\s*dataops-harness:converged=(\{.*?\})\s*-->",
    re.DOTALL,
)
_INCIDENT_MARKER_RE = re.compile(r"<!--\s*dataops-harness:incident=.*?-->")
_OPEN_DIFF_FENCE_RE = re.compile(r"^(`{3,})diff\s*$")
_ANY_FENCE_OPEN_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_MANAGED_START_MARKER = "<!-- dataops-harness:managed-start -->"
_MANAGED_END_MARKER = "<!-- dataops-harness:managed-end -->"
_URL_CREDENTIALS_RE = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*://)([^/\s'\"<>]+)@")
_MAX_BRANCH_LEN = 200


def redact_url_credentials(text: str) -> str:
    """Redact URL userinfo credentials (`https://user:token@host` -> `https://***@host`)."""
    return _URL_CREDENTIALS_RE.sub(r"\1***@", text)

_LOCK_STATE = threading.local()


class PullRequestRecord(BaseModel):
    """Normalized metadata representing a GitHub Pull Request."""

    number: int = Field(ge=1)
    url: str
    title: str
    body: str = ""
    head_branch: str
    base_branch: str
    state: Literal["OPEN", "CLOSED", "MERGED"] = "OPEN"


@runtime_checkable
class PullRequestClient(Protocol):
    """Transport boundary for finding, creating, and updating GitHub Pull Requests."""

    def find_open_pr(
        self,
        *,
        repo_slug: str,
        head_branch: str,
        base_branch: str,
    ) -> PullRequestRecord | None: ...

    def create_pr(
        self,
        *,
        repo_slug: str,
        head_branch: str,
        base_branch: str,
        title: str,
        body: str,
        draft: bool = False,
        labels: Sequence[str] = (),
    ) -> PullRequestRecord: ...

    def update_pr(
        self,
        *,
        repo_slug: str,
        pr_number: int,
        title: str,
        body: str,
    ) -> PullRequestRecord: ...


def _record_from_gh_payload(payload: Any, *, context: str) -> PullRequestRecord:
    try:
        if not isinstance(payload, dict):
            raise TypeError(f"expected JSON object, got {type(payload).__name__}")
        raw_state = str(payload.get("state") or "OPEN").strip().upper()
        if raw_state not in {"OPEN", "CLOSED", "MERGED"}:
            raise ValueError(f"Unsupported PR state {raw_state!r}")
        return PullRequestRecord(
            number=int(payload["number"]),
            url=str(payload["url"]).strip(),
            title=str(payload["title"]),
            body=str(payload.get("body") or ""),
            head_branch=str(payload["headRefName"]),
            base_branch=str(payload["baseRefName"]),
            state=raw_state,  # type: ignore[arg-type]
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"Malformed PR metadata from {context}: {exc}") from exc


class GhCliPullRequestClient:
    """GitHub Pull Request adapter backed by the `gh` CLI."""

    def __init__(
        self,
        *,
        gh_executable: str = "gh",
        timeout_seconds: float = 30.0,
    ) -> None:
        self.gh_executable = gh_executable
        self.timeout_seconds = timeout_seconds

    def _run_gh(self, args: Sequence[str], *, stdin_text: str | None = None) -> str:
        cmd = [self.gh_executable, *args]
        try:
            proc = subprocess.run(
                cmd,
                input=stdin_text,
                text=True,
                capture_output=True,
                timeout=self.timeout_seconds,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(
                redact_url_credentials(f"Failed to invoke {' '.join(cmd[:3])}: {exc}")
            ) from exc

        if proc.returncode != 0:
            detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
            raise RuntimeError(
                redact_url_credentials(f"gh {' '.join(args[:2])} failed: {detail}")
            )
        return proc.stdout

    @staticmethod
    def _parse_json(raw_output: str, *, context: str) -> Any:
        try:
            return json.loads(raw_output)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Malformed JSON from {context}: {exc}") from exc

    def _view_pr(self, *, repo_slug: str, pr_ref: str | int) -> PullRequestRecord:
        stdout = self._run_gh(
            [
                "pr",
                "view",
                str(pr_ref),
                "--repo",
                repo_slug,
                "--json",
                "number,url,title,body,headRefName,baseRefName,state",
            ]
        )
        payload = self._parse_json(stdout, context="gh pr view")
        return _record_from_gh_payload(payload, context="gh pr view")

    def find_open_pr(
        self,
        *,
        repo_slug: str,
        head_branch: str,
        base_branch: str,
    ) -> PullRequestRecord | None:
        stdout = self._run_gh(
            [
                "pr",
                "list",
                "--repo",
                repo_slug,
                "--state",
                "open",
                "--head",
                head_branch,
                "--base",
                base_branch,
                "--json",
                "number,url,title,body,headRefName,baseRefName,state,isCrossRepository,headRepositoryOwner",
                "--limit",
                "100",
            ]
        )
        raw_list = self._parse_json(stdout, context="gh pr list")
        if not isinstance(raw_list, list):
            try:
                raise TypeError(f"expected JSON array, got {type(raw_list).__name__}")
            except TypeError as exc:
                raise RuntimeError(f"Malformed JSON from gh pr list: {exc}") from exc

        expected_owner = repo_slug.split("/", 1)[0].strip().lower() if "/" in repo_slug else ""
        matches: list[PullRequestRecord] = []
        for item in raw_list:
            record = _record_from_gh_payload(item, context="gh pr list")
            if item.get("isCrossRepository") is True:
                continue
            owner_info = item.get("headRepositoryOwner")
            if expected_owner and owner_info is not None:
                login = (
                    owner_info.get("login")
                    if isinstance(owner_info, dict)
                    else owner_info
                )
                if not isinstance(login, str) or login.strip().lower() != expected_owner:
                    continue
            if (
                record.head_branch == head_branch
                and record.base_branch == base_branch
                and record.state == "OPEN"
            ):
                matches.append(record)
        return min(matches, key=lambda rec: rec.number) if matches else None

    def create_pr(
        self,
        *,
        repo_slug: str,
        head_branch: str,
        base_branch: str,
        title: str,
        body: str,
        draft: bool = False,
        labels: Sequence[str] = (),
    ) -> PullRequestRecord:
        args: list[str] = [
            "pr",
            "create",
            "--repo",
            repo_slug,
            "--head",
            head_branch,
            "--base",
            base_branch,
            "--title",
            title,
            "--body-file",
            "-",
        ]
        if draft:
            args.append("--draft")
        for label in labels:
            cleaned = str(label).strip()
            if cleaned:
                args.extend(["--label", cleaned])

        stdout = self._run_gh(args, stdin_text=body)
        lines = [line.strip() for line in stdout.splitlines() if line.strip()]
        if not lines:
            raise RuntimeError("gh pr create produced no PR URL or reference on stdout.")
        return self._view_pr(repo_slug=repo_slug, pr_ref=lines[-1])

    def update_pr(
        self,
        *,
        repo_slug: str,
        pr_number: int,
        title: str,
        body: str,
    ) -> PullRequestRecord:
        self._run_gh(
            [
                "pr",
                "edit",
                str(pr_number),
                "--repo",
                repo_slug,
                "--title",
                title,
                "--body-file",
                "-",
            ],
            stdin_text=body,
        )
        return self._view_pr(repo_slug=repo_slug, pr_ref=pr_number)


def _valid_slug_pair(owner: str, raw_repo: str) -> str | None:
    repo = raw_repo[:-4] if raw_repo.lower().endswith(".git") else raw_repo
    if (
        not owner
        or not repo
        or owner in {".", ".."}
        or repo in {".", ".."}
        or owner.startswith("-")
        or repo.startswith("-")
    ):
        return None
    if not (_GITHUB_SLUG_PART_RE.fullmatch(owner) and _GITHUB_SLUG_PART_RE.fullmatch(repo)):
        return None
    return f"{owner}/{repo}"


def parse_github_repo_slug(remote_url: str) -> str | None:
    """Extract `owner/repo` from HTTPS or SSH GitHub remote URLs, or return `None`."""
    cleaned = (remote_url or "").strip()
    if not cleaned:
        return None

    scp_match = _SCP_GITHUB_RE.fullmatch(cleaned)
    if scp_match:
        return _valid_slug_pair(scp_match.group(1), scp_match.group(2))

    if "://" not in cleaned:
        return None
    parsed = urlsplit(cleaned)
    if parsed.scheme.lower() not in {"https", "http", "ssh", "git"}:
        return None
    if (parsed.hostname or "").lower() != "github.com":
        return None

    path_parts = [part for part in parsed.path.strip("/").split("/") if part]
    if len(path_parts) != 2:
        return None
    return _valid_slug_pair(path_parts[0], path_parts[1])


def _validate_prefix(prefix: str) -> str:
    if not prefix or not prefix.endswith("/"):
        raise ValueError(f"Branch prefix must be non-empty and end with '/': {prefix!r}")
    if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in prefix):
        raise ValueError(f"Branch prefix contains invalid whitespace or control chars: {prefix!r}")
    _validate_git_ref_fragment(prefix[:-1], label="branch_prefix")
    return prefix


def _is_safe_incident_segment(candidate: str, *, prefix_len: int) -> bool:
    if not _SAFE_INCIDENT_ID_RE.fullmatch(candidate):
        return False
    if ".." in candidate or candidate.endswith((".", ".lock")):
        return False
    return (prefix_len + len(candidate)) <= _MAX_BRANCH_LEN


def build_incident_branch_name(
    incident_id: str,
    prefix: str = "dataops-harness/",
) -> str:
    """Build a deterministic, git-valid branch name for an Incident."""
    validated_prefix = _validate_prefix(prefix)
    if not incident_id or not incident_id.strip():
        raise ValueError("incident_id must not be empty.")
    if len(validated_prefix) + 12 > _MAX_BRANCH_LEN:
        raise ValueError(f"Branch prefix is too long ({len(validated_prefix)} chars).")

    if _is_safe_incident_segment(incident_id, prefix_len=len(validated_prefix)):
        return f"{validated_prefix}{incident_id}"

    digest = hashlib.sha256(incident_id.encode("utf-8")).hexdigest()[:8]
    sanitized = incident_id.strip().replace("@{", "-")
    sanitized = re.sub(r"\.{2,}|[^A-Za-z0-9._-]+", "-", sanitized)
    sanitized = re.sub(r"-+", "-", sanitized).strip("._-")
    if not sanitized:
        sanitized = "incident"

    max_slug_len = _MAX_BRANCH_LEN - len(validated_prefix) - len(digest) - 1
    if len(sanitized) > max_slug_len:
        sanitized = sanitized[:max_slug_len].strip("._-") or "inc"

    return f"{validated_prefix}{sanitized}-{digest}"


def _resolve_git_common_dir(repo_root: Path) -> Path:
    resolved_root = repo_root.resolve()
    proc = subprocess.run(
        ["git", "-C", str(resolved_root), "rev-parse", "--git-common-dir"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip()
        raise ValueError(f"Failed to resolve git common dir for {repo_root}: {detail}")
    raw_common = proc.stdout.strip()
    if not raw_common:
        raise ValueError(f"Empty git common dir returned for {repo_root}.")
    cand = Path(raw_common)
    return cand.resolve() if cand.is_absolute() else (resolved_root / cand).resolve()


def _lock_file_path(prefix: str, target: Path) -> Path:
    digest = hashlib.sha256(str(target).encode("utf-8")).hexdigest()[:24]
    lock_dir = Path(tempfile.gettempdir()) / "dataops-harness-locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    return (lock_dir / f"{prefix}-{digest}.lock").resolve()


def _promotion_lock_path(common_git_dir: Path) -> Path:
    return _lock_file_path("repo-promo", common_git_dir)


def _thread_promotion_locks() -> dict[Path, list[Any]]:
    held = getattr(_LOCK_STATE, "held", None)
    if held is None:
        held = {}
        _LOCK_STATE.held = held
    return held


def _acquire_exclusive_flock(
    fd: int,
    target: Path,
    *,
    timeout_seconds: float,
    lock_label: str = "exclusive repository promotion lock",
) -> None:
    deadline = time.monotonic() + max(0.0, timeout_seconds)
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                raise
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for {lock_label} on "
                    f"{target} after {timeout_seconds:.2f}s"
                ) from exc
            time.sleep(0.02)


@contextmanager
def _acquire_reentrant_file_lock(
    lock_path: Path,
    target_label: Path,
    *,
    timeout_seconds: float,
    reentrant: bool,
    lock_label: str = "exclusive repository promotion lock",
    conflict_message: str = "",
) -> Iterator[Path]:
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError(f"timeout_seconds must be positive and finite, got {timeout_seconds}.")

    held = _thread_promotion_locks()
    existing = held.get(lock_path)
    if existing is not None:
        if not reentrant:
            raise ValueError(
                conflict_message or f"Lock is already held in the current thread for {target_label}."
            )
        existing[1] += 1
        try:
            yield lock_path
        finally:
            existing[1] -= 1
        return

    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    acquired = False
    try:
        _acquire_exclusive_flock(
            fd,
            target_label,
            timeout_seconds=timeout_seconds,
            lock_label=lock_label,
        )
        acquired = True
        held[lock_path] = [fd, 1]
        yield lock_path
    finally:
        entry = held.get(lock_path)
        if entry is not None and entry[0] == fd:
            entry[1] -= 1
            if entry[1] <= 0:
                held.pop(lock_path, None)
            else:
                acquired = False
        if lock_path not in held:
            if acquired:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
            os.close(fd)


@contextmanager
def repo_promotion_lock(
    repo_root: Path,
    *,
    timeout_seconds: float = 30.0,
) -> Iterator[Path]:
    """Acquire a re-entrant exclusive POSIX `flock` per repository git common dir."""
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError(f"timeout_seconds must be positive and finite, got {timeout_seconds}.")
    common_dir = _resolve_git_common_dir(repo_root)
    lock_path = _promotion_lock_path(common_dir)
    with _acquire_reentrant_file_lock(
        lock_path,
        common_dir,
        timeout_seconds=timeout_seconds,
        reentrant=True,
        lock_label="exclusive repository promotion lock",
    ) as acquired_path:
        yield acquired_path


@contextmanager
def run_hitl_lock(
    runs_dir: Path,
    run_id: str,
    *,
    timeout_seconds: float = 30.0,
) -> Iterator[Path]:
    """Acquire a non-re-entrant exclusive POSIX `flock` per `(runs_dir, run_id)` checkpoint."""
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError(f"timeout_seconds must be positive and finite, got {timeout_seconds}.")
    state_path = CheckpointStore(runs_dir, run_id).state_path.resolve()
    lock_path = _lock_file_path("run-hitl", state_path)
    with _acquire_reentrant_file_lock(
        lock_path,
        state_path,
        timeout_seconds=timeout_seconds,
        reentrant=False,
        lock_label="exclusive run HiTL lock",
        conflict_message=f"Concurrent HiTL state transition already active for Run {run_id!r}.",
    ) as acquired_path:
        yield acquired_path


def _escape_html_comment(text: str) -> str:
    collapsed = re.sub(r"[\r\n]+", " ", text)
    return collapsed.replace("--", "- -").replace(">", "\\u003e")


def _strip_legacy_managed_section(prior_body: str) -> str:
    """Extract human-authored text from a prior PR body lacking explicit managed markers."""
    lines = prior_body.splitlines()
    incident_line_idx: int | None = None
    for idx, line in enumerate(lines):
        if _INCIDENT_MARKER_RE.search(line):
            incident_line_idx = idx
            break

    diff_heading_idx: int | None = None
    for idx, line in enumerate(lines):
        if line.strip() == "## Unified Diff":
            diff_heading_idx = idx

    closing_fence_idx: int | None = None
    if diff_heading_idx is not None:
        fence_len: int | None = None
        for idx in range(diff_heading_idx + 1, len(lines)):
            stripped = lines[idx].strip()
            if fence_len is None:
                open_m = _OPEN_DIFF_FENCE_RE.match(stripped)
                if open_m:
                    fence_len = len(open_m.group(1))
            elif len(stripped) >= fence_len and set(stripped) == {"`"}:
                closing_fence_idx = idx
                break

    if incident_line_idx is None and closing_fence_idx is None:
        return prior_body.strip()

    before = (
        "\n".join(lines[:incident_line_idx]).strip()
        if incident_line_idx is not None
        else ""
    )
    after = (
        "\n".join(lines[closing_fence_idx + 1 :]).strip()
        if closing_fence_idx is not None
        else ""
    )
    return "\n\n".join(part for part in (before, after) if part)


def _neutralize_managed_markers(text: str) -> str:
    return text.replace(
        _MANAGED_START_MARKER, "<!-- dataops-harness:managed-start (escaped) -->"
    ).replace(_MANAGED_END_MARKER, "<!-- dataops-harness:managed-end (escaped) -->")


def _update_fence_state(
    line: str,
    active_fence: tuple[str, int] | None,
) -> tuple[str, int] | None:
    if active_fence is None:
        match = _ANY_FENCE_OPEN_RE.match(line)
        if match is None:
            return None
        seq, info = match.group(1), match.group(2)
        if seq[0] == "`" and "`" in info:
            return None
        return (seq[0], len(seq))
    fchar, flen = active_fence
    if re.match(rf"^ {{0,3}}{re.escape(fchar)}{{{flen},}}[ \t]*$", line):
        return None
    return active_fence


def _find_managed_block_bounds(lines: list[str]) -> tuple[int, int] | None:
    active_fence: tuple[str, int] | None = None
    candidate_starts: list[int] = []
    for idx, line in enumerate(lines):
        if active_fence is None and line.strip() == _MANAGED_START_MARKER:
            candidate_starts.append(idx)
        active_fence = _update_fence_state(line, active_fence)

    if not candidate_starts:
        return None

    start_idx = candidate_starts[0]
    for cand in candidate_starts:
        lookahead = lines[cand + 1 : min(len(lines), cand + 4)]
        if any(_INCIDENT_MARKER_RE.search(ln) for ln in lookahead):
            start_idx = cand
            break

    active_fence = None
    for idx in range(start_idx + 1, len(lines)):
        line = lines[idx]
        if active_fence is None and line.strip() == _MANAGED_END_MARKER:
            return start_idx, idx
        active_fence = _update_fence_state(line, active_fence)
    return None


def _open_fence_closing_suffix(text: str) -> str:
    active_fence: tuple[str, int] | None = None
    for line in text.splitlines():
        active_fence = _update_fence_state(line, active_fence)
    if active_fence is None:
        return ""
    fchar, flen = active_fence
    return f"\n{fchar * flen}"


def _extract_human_notes(prior_body: str | None) -> str:
    if not prior_body:
        return ""
    lines = prior_body.splitlines()
    bounds = _find_managed_block_bounds(lines)
    if bounds is not None:
        start_idx, end_idx = bounds
        before = "\n".join(lines[:start_idx]).strip()
        after = "\n".join(lines[end_idx + 1 :]).strip()
        return "\n\n".join(part for part in (before, after) if part)
    start_idx = prior_body.find(_MANAGED_START_MARKER)
    if start_idx != -1:
        before = prior_body[:start_idx].strip()
        legacy_after = _strip_legacy_managed_section(
            prior_body[start_idx + len(_MANAGED_START_MARKER) :]
        )
        return "\n\n".join(part for part in (before, legacy_after) if part)
    return _strip_legacy_managed_section(prior_body)


def _extract_converged_metadata(prior_body: str | None) -> tuple[list[str], list[str]]:
    if not prior_body:
        return [], []
    lines = prior_body.splitlines()
    bounds = _find_managed_block_bounds(lines)
    if bounds is not None:
        search_text = "\n".join(lines[bounds[0] : bounds[1] + 1])
    else:
        managed_start_idx = next(
            (
                idx
                for idx, ln in enumerate(lines)
                if ln.strip() == _MANAGED_START_MARKER
                and any(
                    _INCIDENT_MARKER_RE.search(la)
                    for la in lines[idx + 1 : min(len(lines), idx + 4)]
                )
            ),
            None,
        )
        search_text = (
            "\n".join(lines[managed_start_idx:])
            if managed_start_idx is not None
            else prior_body
        )
    match = _CONVERGED_MARKER_RE.search(search_text)
    if match is None:
        return [], []
    try:
        loaded = json.loads(match.group(1))
    except json.JSONDecodeError:
        return [], []
    if not isinstance(loaded, dict):
        return [], []
    run_ids = [
        str(item).strip()
        for item in (loaded.get("run_ids") or [])
        if str(item).strip()
    ]
    alert_ids = [
        str(item).strip()
        for item in (loaded.get("alert_ids") or [])
        if str(item).strip()
    ]
    return list(dict.fromkeys(run_ids)), list(dict.fromkeys(alert_ids))


def render_promotion_pr_title(state: RunState, packet: ApprovalPacket) -> str:
    """Render a single-line GitHub PR title for an approved Run."""
    safe_incident_id = " ".join(state.incident.incident_id.split())
    raw_summary = " ".join(packet.rca_report.proposed_fix_summary.split())
    title = f"fix(dataops): {safe_incident_id} - {raw_summary}"
    if len(title) <= 240:
        return title
    return title[:237].rstrip() + "..."


def render_promotion_pr_body(
    state: RunState,
    packet: ApprovalPacket,
    *,
    commit_sha: str,
    branch_name: str,
    base_branch: str,
    prior_body: str | None = None,
) -> str:
    """Render a deterministic PR body with convergence markers, RCA, data diffs, and unified diff."""
    prior_runs, prior_alerts = _extract_converged_metadata(prior_body)
    current_alerts = [
        str(alert.get("alert_id") or "").strip()
        for alert in state.incident.alerts
        if isinstance(alert, dict) and str(alert.get("alert_id") or "").strip()
    ]
    converged_runs = list(dict.fromkeys([*prior_runs, state.run_id]))
    converged_alerts = list(dict.fromkeys([*prior_alerts, *current_alerts]))

    converged_payload = json.dumps(
        {"run_ids": converged_runs, "alert_ids": converged_alerts},
        ensure_ascii=False,
        separators=(",", ":"),
    ).replace(">", "\\u003e")
    incident_marker = (
        f"<!-- dataops-harness:incident={_escape_html_comment(state.incident.incident_id)} -->"
    )
    converged_marker = f"<!-- dataops-harness:converged={converged_payload} -->"

    rca = packet.rca_report
    shadow = packet.shadow_verification
    patched_files = list(dict.fromkeys(rca.patched_files or shadow.changed_files))

    oracle_line = "none"
    if shadow.oracle_verdict is not None:
        status_word = "PASSED" if shadow.oracle_verdict.passed else "FAILED"
        reasons_tail = (
            f" ({'; '.join(shadow.oracle_verdict.reasons)})"
            if shadow.oracle_verdict.reasons
            else ""
        )
        oracle_line = f"`{shadow.oracle_verdict.oracle_name}`: **{status_word}**{reasons_tail}"

    top_markers = f"{_MANAGED_START_MARKER}\n{incident_marker}\n{converged_marker}"
    safe_title = _neutralize_managed_markers(state.incident.title)
    safe_root_summary = _neutralize_managed_markers(rca.root_cause_summary)
    safe_fix_summary = _neutralize_managed_markers(rca.proposed_fix_summary)
    safe_oracle = _neutralize_managed_markers(oracle_line)
    lines: list[str] = [
        "",
        "## Incident & Run Summary",
        f"- **Incident ID**: `{state.incident.incident_id}`",
        f"- **Title**: {safe_title}",
        f"- **Latest Run ID**: `{state.run_id}`",
        f"- **Branch**: `{branch_name}` -> `{base_branch}`",
        f"- **Commit SHA**: `{commit_sha}`",
        "",
        "## Converged Runs & Alerts",
        f"- **Converged Runs ({len(converged_runs)})**: {', '.join(f'`{r}`' for r in converged_runs)}",
        (
            f"- **Converged Alerts ({len(converged_alerts)})**: "
            + (", ".join(f"`{a}`" for a in converged_alerts) if converged_alerts else "_none_")
        ),
        "",
        "## RCA Report",
        f"- **Engine**: `{rca.engine}`",
        f"- **Confidence**: `{rca.confidence}`",
        f"- **Root Cause Summary**: {safe_root_summary}",
        f"- **Proposed Fix Summary**: {safe_fix_summary}",
        f"- **Affected Assets**: {', '.join(f'`{a}`' for a in rca.affected_assets)}",
        (
            "- **Patched Files**: "
            + (", ".join(f"`{p}`" for p in patched_files) if patched_files else "_none_")
        ),
        "- **Evidence**:",
    ]
    for item in rca.evidence:
        lines.append(f"  - {_neutralize_managed_markers(item)}")

    lines.extend(
        [
            "",
            "## Shadow Overlay",
            f"- **Backend**: `{shadow.backend_name}`",
            (
                f"- **Shadow Passed**: `{shadow.passed}` "
                f"(dbt_run_ok=`{shadow.dbt_run_ok}`, dbt_test_ok=`{shadow.dbt_test_ok}`)"
            ),
            f"- **Oracle Verdict**: {safe_oracle}",
            "",
        ]
    )
    if shadow.data_diffs:
        lines.extend(
            [
                "| Table | Key Column | Prod Rows | Shadow Rows | Added Keys | Removed Keys | Changed Keys | Identical |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for diff in shadow.data_diffs:
            lines.append(
                f"| `{diff.table_name}` | `{diff.key_column}` | "
                f"{diff.prod_row_count} | {diff.shadow_row_count} | "
                f"{len(diff.added_keys)} | {len(diff.removed_keys)} | "
                f"{len(diff.changed_keys)} | `{diff.is_identical}` |"
            )
    else:
        lines.append("_No materialized mart data diffs recorded._")

    diff_content = packet.unified_diff.rstrip("\n")
    max_run = max((len(match.group(0)) for match in re.finditer(r"`+", diff_content)), default=0)
    fence = "`" * max(3, max_run + 1)

    diff_header = f"\n## Unified Diff\n{fence}diff\n"
    diff_footer = f"\n{fence}\n"
    end_marker_line = f"{_MANAGED_END_MARKER}\n"

    human_notes = _extract_human_notes(prior_body)
    notes_suffix = f"\n{human_notes}\n" if human_notes else ""

    raw_metadata_text = _neutralize_managed_markers("\n".join(lines))
    meta_close_fence = _open_fence_closing_suffix(raw_metadata_text)
    metadata_text = f"{raw_metadata_text}{meta_close_fence}"
    managed_prefix = f"{top_markers}\n{metadata_text}"
    full_body = (
        f"{managed_prefix}{diff_header}{diff_content}{diff_footer}"
        f"{end_marker_line}{notes_suffix}"
    )
    if len(full_body) <= GITHUB_PR_BODY_MAX_CHARS:
        return full_body

    trunc_notice = "\n... [diff truncated to fit GitHub 65,536-character PR body limit] ..."
    available = (
        GITHUB_PR_BODY_MAX_CHARS
        - len(managed_prefix)
        - len(diff_header)
        - len(trunc_notice)
        - len(diff_footer)
        - len(end_marker_line)
        - len(notes_suffix)
    )
    if available >= 0:
        return (
            f"{managed_prefix}{diff_header}{diff_content[:available]}{trunc_notice}"
            f"{diff_footer}{end_marker_line}{notes_suffix}"
        )

    # Metadata and/or preserved notes exceeded 65,536 chars; truncate cleanly before any diff block.
    header_prefix = f"{top_markers}\n"
    end_block = f"\n{_MANAGED_END_MARKER}\n"
    meta_notice = (
        "\n... [PR body metadata and diff truncated to fit GitHub 65,536-character limit] ..."
    )
    total_budget = GITHUB_PR_BODY_MAX_CHARS - len(header_prefix) - len(end_block)
    if total_budget <= 0:
        return f"{top_markers}{end_block}"[:GITHUB_PR_BODY_MAX_CHARS]

    kept_notes = ""
    if human_notes:
        reserved_meta = min(len(raw_metadata_text) + len(meta_notice), total_budget // 2)
        notes_budget = max(0, total_budget - reserved_meta - 2)
        if len(human_notes) <= notes_budget:
            kept_notes = human_notes
        else:
            notes_notice = "\n... [notes truncated] ..."
            avail_notes = notes_budget - len(notes_notice)
            if avail_notes >= 0:
                kept_notes = human_notes[:avail_notes] + notes_notice
    notes_block = f"\n{kept_notes}\n" if kept_notes else ""

    meta_budget = max(0, total_budget - len(notes_block))
    if len(raw_metadata_text) + len(meta_notice) <= meta_budget:
        close_fence = _open_fence_closing_suffix(raw_metadata_text)
        if len(raw_metadata_text) + len(close_fence) + len(meta_notice) <= meta_budget:
            kept_meta = f"{raw_metadata_text}{close_fence}{meta_notice}"
        else:
            avail_meta = max(0, meta_budget - len(meta_notice) - len(close_fence))
            snippet = raw_metadata_text[:avail_meta]
            if "\n" in snippet:
                snippet = snippet.rsplit("\n", 1)[0]
            close_fence = _open_fence_closing_suffix(snippet)
            kept_meta = f"{snippet}{close_fence}{meta_notice}"[:meta_budget]
    else:
        avail_meta = meta_budget - len(meta_notice)
        if avail_meta >= 0:
            snippet = raw_metadata_text[:avail_meta]
            if "\n" in snippet:
                snippet = snippet.rsplit("\n", 1)[0]
            for _ in range(4):
                close_fence = _open_fence_closing_suffix(snippet)
                total_len = len(snippet) + len(close_fence) + len(meta_notice)
                if total_len <= meta_budget:
                    break
                trim_target = max(0, len(snippet) - (total_len - meta_budget))
                snippet = snippet[:trim_target]
                if "\n" in snippet:
                    snippet = snippet.rsplit("\n", 1)[0]
            close_fence = _open_fence_closing_suffix(snippet)
            kept_meta = f"{snippet}{close_fence}{meta_notice}"
            if len(kept_meta) > meta_budget:
                kept_meta = kept_meta[:meta_budget]
        else:
            kept_meta = raw_metadata_text[:meta_budget]

    return f"{header_prefix}{kept_meta}{end_block}{notes_block}"


__all__ = [
    "GITHUB_PR_BODY_MAX_CHARS",
    "GhCliPullRequestClient",
    "PullRequestClient",
    "PullRequestRecord",
    "build_incident_branch_name",
    "parse_github_repo_slug",
    "redact_url_credentials",
    "render_promotion_pr_body",
    "render_promotion_pr_title",
    "repo_promotion_lock",
    "run_hitl_lock",
]
