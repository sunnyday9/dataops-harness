#!/usr/bin/env python3
"""Formal state-space BFS model checker + live Python conformance verifier for Run lifecycle."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import threading
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.scenarios.base import build_unified_diff
from src.adapters import shadow_backend as shadow_backend_module
from src.adapters.base import LakehousePaths, SparkRunResult
from src.adapters.github_pr import PullRequestRecord
from src.adapters.lineage_adapter import LineageAdapter
from src.adapters.model_adapter import FakeReplayModelAdapter, TurnResponse
from src.adapters.spark_adapter import SparkJobRunner
from src.core import shadow_verifier as shadow_verifier_module
from src.core.approval_decisions import apply_approval_decision
from src.core.approval_store import FileApprovalStore
from src.core.approval_tokens import (
    ApprovalTokenClaims,
    ApprovalTokenError,
    approval_packet_hash,
    mint_approval_token,
    verify_approval_token,
)
from src.core.context import (
    CheckpointStore,
    IncidentInput,
    Message,
    RunState,
    ToolCall,
    UserContext,
)
from src.core.loop import HarnessLoop
from src.core.policy import PoliciesConfig, load_policies
from src.core.promotion import PromotionService
from src.core.rca import ApprovalPacket, RcaReport
from src.core.runner import (
    RunRuntimeConfig,
    assemble_run_runtime,
    reconstruct_loop_for_resume,
    runtime_file_path,
)
from src.core.shadow_verifier import DefaultIntegrityOracle, ShadowOverlayVerifier
from src.core.worktree import RunWorktreeManager
from src.hooks.anti_thrash import ANTI_THRASH_METADATA_KEY, AntiThrashHook
from src.hooks.base import HookPipeline
from src.hooks.compactor import ContextCompactorHook
from src.hooks.stop_gate import StopGateHook
from src.tools.registry import ToolRegistry

TERMINAL_STATUSES = frozenset(
    {
        "RESOLVED",
        "DIAGNOSED",
        "ABORTED_THRASH",
        "ABORTED_BUDGET",
        "FAILED_ERROR",
    }
)

CALLBACK_RESULTS = ("none", "applied", "duplicate", "late", "expired")
RUN_STATUSES = (
    "RUNNING",
    "AWAITING_APPROVAL",
    "RESOLVED",
    "DIAGNOSED",
    "ABORTED_THRASH",
    "ABORTED_BUDGET",
    "FAILED_ERROR",
)


@dataclass(frozen=True)
class ModelState:
    """Finite abstract state matching specs/RunLifecycle.tla variables."""

    status: str
    resolution_mode: str
    promotion_strategy: str
    turn: int
    max_turns: int
    rejection_count: int
    thrash_strikes: int
    shadow_green: bool
    approval_packet_ready: bool
    prod_mutated: bool
    pr_promoted: bool
    callback_result: str
    callback_effect_count: int
    approval_effect_count: int


@dataclass(frozen=True)
class ModelBounds:
    """Exhaustive model-checking bounds."""

    init_max_turns: int = 2
    max_rejections: int = 2
    ext_turns: int = 2
    max_strikes: int = 2


def _check_type_ok(state: ModelState, bounds: ModelBounds) -> list[str]:
    violations: list[str] = []
    max_cap = bounds.init_max_turns + bounds.max_rejections * bounds.ext_turns
    if state.status not in RUN_STATUSES:
        violations.append(f"TypeOK violated: status={state.status!r}")
    if state.resolution_mode not in ("fix", "diagnosis_only"):
        violations.append(f"TypeOK violated: resolution_mode={state.resolution_mode!r}")
    if state.promotion_strategy not in ("local_replay", "github_pr"):
        violations.append(f"TypeOK violated: promotion_strategy={state.promotion_strategy!r}")
    if not 0 <= state.turn <= max_cap + 1:
        violations.append(f"TypeOK violated: turn={state.turn}")
    if not bounds.init_max_turns <= state.max_turns <= max_cap:
        violations.append(f"TypeOK violated: max_turns={state.max_turns}")
    if not 0 <= state.rejection_count <= bounds.max_rejections:
        violations.append(f"TypeOK violated: rejection_count={state.rejection_count}")
    if not 0 <= state.thrash_strikes <= bounds.max_strikes:
        violations.append(f"TypeOK violated: thrash_strikes={state.thrash_strikes}")
    for field_name in (
        "shadow_green",
        "approval_packet_ready",
        "prod_mutated",
        "pr_promoted",
    ):
        if not isinstance(getattr(state, field_name), bool):
            violations.append(f"TypeOK violated: {field_name} is not boolean")
    if state.callback_result not in CALLBACK_RESULTS:
        violations.append(f"TypeOK violated: callback_result={state.callback_result!r}")
    if not 0 <= state.callback_effect_count <= 2:
        violations.append(
            f"TypeOK violated: callback_effect_count={state.callback_effect_count}"
        )
    if not 0 <= state.approval_effect_count <= 2:
        violations.append(
            f"TypeOK violated: approval_effect_count={state.approval_effect_count}"
        )
    return violations


def _check_no_unapproved_prod_mutation(
    state: ModelState, bounds: ModelBounds
) -> list[str]:
    del bounds
    violations: list[str] = []
    if state.prod_mutated and not (
        state.status == "RESOLVED" and state.promotion_strategy == "local_replay"
    ):
        violations.append(
            "NoUnapprovedProdMutation violated: prod_mutated=True while "
            f"status={state.status}, promotion_strategy={state.promotion_strategy}"
        )
    return violations


def _check_github_pr_never_mutates_local_prod(
    state: ModelState, bounds: ModelBounds
) -> list[str]:
    del bounds
    violations: list[str] = []
    if state.promotion_strategy == "github_pr" and state.prod_mutated:
        violations.append(
            "GitHubPRNeverMutatesLocalProd violated: github_pr promotion mutated the "
            "local production checkout."
        )
    return violations


def _check_promotion_requires_green_shadow(
    state: ModelState, bounds: ModelBounds
) -> list[str]:
    del bounds
    violations: list[str] = []
    if (state.status == "RESOLVED" or state.pr_promoted) and (
        not state.shadow_green
        or not state.approval_packet_ready
        or state.resolution_mode != "fix"
    ):
        violations.append(
            "PromotionRequiresGreenShadow violated: RESOLVED or pr_promoted reached "
            "without green shadow verification and ApprovalPacket in fix mode."
        )
    return violations


def _check_awaiting_approval_requires_green_shadow(
    state: ModelState, bounds: ModelBounds
) -> list[str]:
    del bounds
    violations: list[str] = []
    if state.status == "AWAITING_APPROVAL" and (
        not state.shadow_green
        or not state.approval_packet_ready
        or state.resolution_mode != "fix"
    ):
        violations.append(
            "AwaitingApprovalRequiresGreenShadow violated: entered AWAITING_APPROVAL "
            "without green shadow verification and ApprovalPacket."
        )
    return violations


def _check_rejection_requires_reverification(
    state: ModelState, bounds: ModelBounds
) -> list[str]:
    del bounds
    violations: list[str] = []
    if (
        state.status == "RUNNING"
        and state.rejection_count > 0
        and state.shadow_green
        and state.approval_packet_ready
    ):
        violations.append(
            "RejectionRequiresReverification violated: rejected Run resumed RUNNING with a "
            "stale green shadow verification and ApprovalPacket."
        )
    return violations


def _check_diagnosis_only_never_promotes(
    state: ModelState, bounds: ModelBounds
) -> list[str]:
    del bounds
    violations: list[str] = []
    if state.resolution_mode == "diagnosis_only" and (
        state.prod_mutated
        or state.pr_promoted
        or state.status in ("AWAITING_APPROVAL", "RESOLVED")
    ):
        violations.append(
            f"DiagnosisOnlyNeverPromotes violated: mode=diagnosis_only reached {state.status}"
        )
    return violations


def _check_bounded_rejections(state: ModelState, bounds: ModelBounds) -> list[str]:
    violations: list[str] = []
    if state.rejection_count > bounds.max_rejections:
        violations.append(
            f"BoundedRejections violated: rejection_count={state.rejection_count} > {bounds.max_rejections}"
        )
    return violations


def _check_turn_budget_bounded(state: ModelState, bounds: ModelBounds) -> list[str]:
    violations: list[str] = []
    max_cap = bounds.init_max_turns + bounds.max_rejections * bounds.ext_turns
    if state.max_turns > max_cap or (state.status == "RUNNING" and state.turn > state.max_turns):
        violations.append(
            f"TurnBudgetBounded violated: turn={state.turn}, max_turns={state.max_turns}"
        )
    return violations


def _check_duplicate_callback_idempotent(
    state: ModelState, bounds: ModelBounds
) -> list[str]:
    del bounds
    if state.callback_result != "duplicate":
        return []
    valid = (
        state.callback_effect_count == 1
        and (state.status == "RESOLVED" or state.rejection_count > 0)
        and (state.status != "RESOLVED" or state.approval_effect_count == 1)
    )
    if valid:
        return []
    return [
        (
            "DuplicateCallbackIdempotent violated: duplicate callback applied another effect "
            f"(callback_effect_count={state.callback_effect_count}, "
            f"approval_effect_count={state.approval_effect_count}, status={state.status}, "
            f"rejection_count={state.rejection_count})"
        )
    ]


def _check_late_callback_rejected(state: ModelState, bounds: ModelBounds) -> list[str]:
    del bounds
    if state.callback_result != "late":
        return []
    valid = (
        state.callback_effect_count == 0
        and (state.status == "RESOLVED" or state.rejection_count > 0)
    )
    if valid:
        return []
    return [
        (
            "LateCallbackRejected violated: late callback changed Run state or applied an effect "
            f"(status={state.status}, rejection_count={state.rejection_count}, "
            f"callback_effect_count={state.callback_effect_count})"
        )
    ]


def _check_expired_callback_rejected(state: ModelState, bounds: ModelBounds) -> list[str]:
    del bounds
    if state.callback_result != "expired":
        return []
    if state.status == "AWAITING_APPROVAL" and state.callback_effect_count == 0:
        return []
    return [
        (
            "ExpiredCallbackRejected violated: expired callback changed Run state or applied an "
            f"effect (status={state.status}, callback_effect_count={state.callback_effect_count})"
        )
    ]


def _check_approval_decision_applied_once(
    state: ModelState, bounds: ModelBounds
) -> list[str]:
    del bounds
    violations: list[str] = []
    if state.callback_effect_count > 1 or state.approval_effect_count > 1:
        violations.append(
            "ApprovalDecisionAppliedOnce violated: multiple effects applied "
            f"(callback_effect_count={state.callback_effect_count}, "
            f"approval_effect_count={state.approval_effect_count})"
        )
    if (
        state.callback_result in ("none", "late", "expired")
        and state.callback_effect_count != 0
    ):
        violations.append(
            "ApprovalDecisionAppliedOnce violated: non-applied callback result "
            f"{state.callback_result!r} recorded callback_effect_count="
            f"{state.callback_effect_count}"
        )
    if (
        state.callback_result in ("applied", "duplicate")
        and state.callback_effect_count != 1
    ):
        violations.append(
            "ApprovalDecisionAppliedOnce violated: applied callback did not record exactly "
            f"one effect (callback_effect_count={state.callback_effect_count})"
        )
    if state.approval_effect_count == 1 and state.status != "RESOLVED":
        violations.append(
            "ApprovalDecisionAppliedOnce violated: approval_effect_count=1 outside "
            f"RESOLVED (status={state.status})"
        )
    return violations


_INVARIANT_CHECKS: dict[str, Callable[[ModelState, ModelBounds], list[str]]] = {
    "TypeOK": _check_type_ok,
    "NoUnapprovedProdMutation": _check_no_unapproved_prod_mutation,
    "GitHubPRNeverMutatesLocalProd": _check_github_pr_never_mutates_local_prod,
    "PromotionRequiresGreenShadow": _check_promotion_requires_green_shadow,
    "AwaitingApprovalRequiresGreenShadow": _check_awaiting_approval_requires_green_shadow,
    "RejectionRequiresReverification": _check_rejection_requires_reverification,
    "DiagnosisOnlyNeverPromotes": _check_diagnosis_only_never_promotes,
    "BoundedRejections": _check_bounded_rejections,
    "TurnBudgetBounded": _check_turn_budget_bounded,
    "DuplicateCallbackIdempotent": _check_duplicate_callback_idempotent,
    "LateCallbackRejected": _check_late_callback_rejected,
    "ExpiredCallbackRejected": _check_expired_callback_rejected,
    "ApprovalDecisionAppliedOnce": _check_approval_decision_applied_once,
}

INVARIANT_NAMES = tuple(_INVARIANT_CHECKS)


def check_invariants(state: ModelState, bounds: ModelBounds) -> list[str]:
    """Evaluate all safety invariants declared in RunLifecycle.tla and RunLifecycle.cfg."""
    violations: list[str] = []
    for name in INVARIANT_NAMES:
        violations.extend(_INVARIANT_CHECKS[name](state, bounds))
    return violations


def next_states(
    state: ModelState,
    bounds: ModelBounds,
    *,
    inject_unapproved_promote_bug: bool = False,
    inject_rollback_leak_bug: bool = False,
    inject_github_pr_prod_mutation_bug: bool = False,
    inject_reject_skips_reverify_bug: bool = False,
    inject_unbounded_reject_bug: bool = False,
    inject_duplicate_approve_bug: bool = False,
    inject_duplicate_reject_bug: bool = False,
    inject_late_callback_bug: bool = False,
    inject_expired_callback_bug: bool = False,
) -> list[tuple[str, ModelState]]:
    """Enumerate all enabled actions from `state` matching RunLifecycle.tla Next."""
    def _copy(**overrides: Any) -> ModelState:
        return replace(state, **overrides)

    out: list[tuple[str, ModelState]] = []
    if state.status == "RUNNING":
        if state.turn < state.max_turns:
            out.append(
                (
                    "ToolStepClean",
                    _copy(
                        turn=state.turn + 1,
                        shadow_green=False,
                        approval_packet_ready=False,
                    ),
                )
            )
            if state.thrash_strikes + 1 < bounds.max_strikes:
                out.append(
                    (
                        "ToolStepThrashStrike",
                        _copy(
                            turn=state.turn + 1,
                            thrash_strikes=state.thrash_strikes + 1,
                            shadow_green=False,
                            approval_packet_ready=False,
                        ),
                    )
                )
            else:
                out.append(
                    (
                        "AntiThrashAbort",
                        _copy(
                            status="ABORTED_THRASH",
                            turn=state.turn + 1,
                            thrash_strikes=state.thrash_strikes + 1,
                        ),
                    )
                )
            out.append(
                (
                    "CostOrWallClockBudgetAbort",
                    _copy(status="ABORTED_BUDGET", turn=state.turn + 1),
                )
            )
            if state.resolution_mode == "diagnosis_only":
                out.append(
                    (
                        "StopDiagnosisOnly",
                        _copy(
                            status="DIAGNOSED",
                            turn=state.turn + 1,
                            shadow_green=False,
                            approval_packet_ready=False,
                            prod_mutated=False,
                        ),
                    )
                )
            else:
                out.append(
                    (
                        "StopFixShadowFail",
                        _copy(
                            turn=state.turn + 1,
                            shadow_green=False,
                            approval_packet_ready=False,
                        ),
                    )
                )
                out.append(
                    (
                        "StopFixShadowPass",
                        _copy(
                            status="AWAITING_APPROVAL",
                            turn=state.turn + 1,
                            shadow_green=True,
                            approval_packet_ready=True,
                        ),
                    )
                )
        else:
            out.append(("BudgetAbort", _copy(status="ABORTED_BUDGET")))

        out.append(("UnexpectedErrorAbort", _copy(status="FAILED_ERROR")))
        if inject_unapproved_promote_bug:
            out.append(
                (
                    "BuggyDirectPromote",
                    _copy(
                        status="RESOLVED",
                        shadow_green=False,
                        approval_packet_ready=False,
                        prod_mutated=True,
                        callback_result="applied",
                        callback_effect_count=1,
                        approval_effect_count=1,
                    ),
                )
            )

    if state.status == "AWAITING_APPROVAL":
        if state.rejection_count < bounds.max_rejections:
            out.append(
                (
                    "HiTLReject",
                    _copy(
                        status="RUNNING",
                        max_turns=state.max_turns + bounds.ext_turns,
                        rejection_count=state.rejection_count + 1,
                        shadow_green=False,
                        approval_packet_ready=False,
                        callback_result="applied",
                        callback_effect_count=1,
                    ),
                )
            )
        elif inject_unbounded_reject_bug:
            out.append(
                (
                    "BuggyUnboundedReject",
                    _copy(
                        status="RUNNING",
                        max_turns=state.max_turns + bounds.ext_turns,
                        rejection_count=state.rejection_count + 1,
                        shadow_green=False,
                        approval_packet_ready=False,
                        callback_result="applied",
                        callback_effect_count=1,
                    ),
                )
            )

        if inject_reject_skips_reverify_bug and state.rejection_count < bounds.max_rejections:
            out.append(
                (
                    "BuggyRejectKeepsStaleGreenShadow",
                    _copy(
                        status="RUNNING",
                        max_turns=state.max_turns + bounds.ext_turns,
                        rejection_count=state.rejection_count + 1,
                        shadow_green=True,
                        approval_packet_ready=True,
                        callback_result="applied",
                        callback_effect_count=1,
                    ),
                )
            )

        if state.shadow_green and state.approval_packet_ready and state.resolution_mode == "fix":
            if state.promotion_strategy == "local_replay":
                out.append(
                    (
                        "HiTLApproveLocalPromote",
                        _copy(
                            status="RESOLVED",
                            shadow_green=True,
                            approval_packet_ready=True,
                            prod_mutated=True,
                            pr_promoted=False,
                            callback_result="applied",
                            callback_effect_count=1,
                            approval_effect_count=1,
                        ),
                    )
                )
                out.append(
                    (
                        "HiTLApproveLocalRollback",
                        _copy(
                            status="AWAITING_APPROVAL",
                            shadow_green=True,
                            approval_packet_ready=True,
                            prod_mutated=False,
                            pr_promoted=False,
                        ),
                    )
                )
                if inject_rollback_leak_bug:
                    out.append(
                        (
                            "BuggyApproveRollbackLeak",
                            _copy(
                                status="AWAITING_APPROVAL",
                                shadow_green=True,
                                approval_packet_ready=True,
                                prod_mutated=True,
                                pr_promoted=False,
                            ),
                        )
                    )
            else:
                out.append(
                    (
                        "HiTLApprovePRPromote",
                        _copy(
                            status="RESOLVED",
                            shadow_green=True,
                            approval_packet_ready=True,
                            prod_mutated=False,
                            pr_promoted=True,
                            callback_result="applied",
                            callback_effect_count=1,
                            approval_effect_count=1,
                        ),
                    )
                )
                out.append(
                    (
                        "HiTLApprovePRFailure",
                        _copy(
                            status="AWAITING_APPROVAL",
                            shadow_green=True,
                            approval_packet_ready=True,
                            prod_mutated=False,
                            pr_promoted=False,
                        ),
                    )
                )
                if inject_github_pr_prod_mutation_bug:
                    out.append(
                        (
                            "BuggyGitHubPRMutatesProd",
                            _copy(
                                status="RESOLVED",
                                shadow_green=True,
                                approval_packet_ready=True,
                                prod_mutated=True,
                                pr_promoted=True,
                                callback_result="applied",
                                callback_effect_count=1,
                                approval_effect_count=1,
                            ),
                        )
                    )

    if state.callback_result in ("applied", "duplicate") and (
        state.status == "RESOLVED" or state.rejection_count > 0
    ):
        out.append(("HiTLDuplicateCallbackReplay", _copy(callback_result="duplicate")))

    if (
        state.status != "AWAITING_APPROVAL"
        and (state.status == "RESOLVED" or state.rejection_count > 0)
        and state.callback_result != "late"
    ):
        out.append(
            (
                "HiTLLateCallbackRejected",
                _copy(callback_result="late", callback_effect_count=0),
            )
        )

    if state.status == "AWAITING_APPROVAL" and state.callback_result != "expired":
        out.append(
            (
                "HiTLExpiredCallbackRejected",
                _copy(callback_result="expired", callback_effect_count=0),
            )
        )

    if (
        inject_duplicate_approve_bug
        and state.status == "RESOLVED"
        and state.callback_result == "applied"
    ):
        out.append(
            (
                "BuggyDuplicateApproveDoubleApply",
                _copy(
                    callback_result="duplicate",
                    callback_effect_count=state.callback_effect_count + 1,
                    approval_effect_count=state.approval_effect_count + 1,
                ),
            )
        )

    if (
        inject_duplicate_reject_bug
        and state.status == "RUNNING"
        and 0 < state.rejection_count < bounds.max_rejections
        and state.callback_result == "applied"
    ):
        out.append(
            (
                "BuggyDuplicateRejectDoubleApply",
                _copy(
                    callback_result="duplicate",
                    callback_effect_count=state.callback_effect_count + 1,
                    rejection_count=state.rejection_count + 1,
                    max_turns=state.max_turns + bounds.ext_turns,
                ),
            )
        )

    if inject_late_callback_bug and state.callback_result == "applied":
        if state.status == "RESOLVED":
            out.append(
                (
                    "BuggyLateCallbackAppliesEffect",
                    _copy(
                        callback_result="late",
                        callback_effect_count=1,
                        approval_effect_count=state.approval_effect_count + 1,
                    ),
                )
            )
        elif (
            state.status == "RUNNING"
            and 0 < state.rejection_count < bounds.max_rejections
        ):
            out.append(
                (
                    "BuggyLateCallbackAppliesEffect",
                    _copy(
                        callback_result="late",
                        callback_effect_count=1,
                        rejection_count=state.rejection_count + 1,
                        max_turns=state.max_turns + bounds.ext_turns,
                    ),
                )
            )

    if (
        inject_expired_callback_bug
        and state.status == "AWAITING_APPROVAL"
        and state.callback_result != "expired"
    ):
        out.append(
            (
                "BuggyExpiredCallbackAccepted",
                _copy(
                    status="RESOLVED",
                    callback_result="expired",
                    callback_effect_count=1,
                    approval_effect_count=1,
                    prod_mutated=state.promotion_strategy == "local_replay",
                    pr_promoted=state.promotion_strategy == "github_pr",
                ),
            )
        )

    return out


def run_bfs_model_check(
    bounds: ModelBounds,
    *,
    inject_unapproved_promote_bug: bool = False,
    inject_rollback_leak_bug: bool = False,
    inject_github_pr_prod_mutation_bug: bool = False,
    inject_reject_skips_reverify_bug: bool = False,
    inject_unbounded_reject_bug: bool = False,
    inject_duplicate_approve_bug: bool = False,
    inject_duplicate_reject_bug: bool = False,
    inject_late_callback_bug: bool = False,
    inject_expired_callback_bug: bool = False,
) -> dict[str, Any]:
    """Run exhaustive BFS over all reachable states and report statistics or counterexample."""
    roots = [
        ModelState(
            status="RUNNING",
            resolution_mode=mode,
            promotion_strategy=strategy,
            turn=0,
            max_turns=bounds.init_max_turns,
            rejection_count=0,
            thrash_strikes=0,
            shadow_green=False,
            approval_packet_ready=False,
            prod_mutated=False,
            pr_promoted=False,
            callback_result="none",
            callback_effect_count=0,
            approval_effect_count=0,
        )
        for mode in ("fix", "diagnosis_only")
        for strategy in ("local_replay", "github_pr")
    ]
    visited: set[ModelState] = set(roots)
    parent: dict[ModelState, tuple[ModelState | None, str]] = {r: (None, "Init") for r in roots}
    queue: deque[tuple[ModelState, int]] = deque((r, 0) for r in roots)
    transitions_explored = 0
    max_depth = 0
    reachable_statuses: set[str] = set()

    while queue:
        cur, depth = queue.popleft()
        max_depth = max(max_depth, depth)
        reachable_statuses.add(cur.status)

        violations = check_invariants(cur, bounds)
        if violations:
            trace: list[str] = []
            cursor: ModelState | None = cur
            while cursor is not None:
                prev, act = parent[cursor]
                trace.append(
                    f"{act} -> status={cursor.status}, mode={cursor.resolution_mode}, "
                    f"strategy={cursor.promotion_strategy}, turn={cursor.turn}/{cursor.max_turns}, "
                    f"rejections={cursor.rejection_count}, shadow_green={cursor.shadow_green}, "
                    f"packet_ready={cursor.approval_packet_ready}, prod_mutated={cursor.prod_mutated}, "
                    f"pr_promoted={cursor.pr_promoted}, callback={cursor.callback_result}, "
                    f"callback_effects={cursor.callback_effect_count}, "
                    f"approval_effects={cursor.approval_effect_count}"
                )
                cursor = prev
            trace.reverse()
            return {
                "passed": False,
                "states_explored": len(visited),
                "transitions_explored": transitions_explored,
                "max_depth": max_depth,
                "invariants_checked": len(INVARIANT_NAMES),
                "invariant_names": list(INVARIANT_NAMES),
                "reachable_statuses": sorted(reachable_statuses),
                "violations": violations,
                "counterexample": trace,
            }

        for action, nxt in next_states(
            cur,
            bounds,
            inject_unapproved_promote_bug=inject_unapproved_promote_bug,
            inject_rollback_leak_bug=inject_rollback_leak_bug,
            inject_github_pr_prod_mutation_bug=inject_github_pr_prod_mutation_bug,
            inject_reject_skips_reverify_bug=inject_reject_skips_reverify_bug,
            inject_unbounded_reject_bug=inject_unbounded_reject_bug,
            inject_duplicate_approve_bug=inject_duplicate_approve_bug,
            inject_duplicate_reject_bug=inject_duplicate_reject_bug,
            inject_late_callback_bug=inject_late_callback_bug,
            inject_expired_callback_bug=inject_expired_callback_bug,
        ):
            transitions_explored += 1
            if nxt not in visited:
                visited.add(nxt)
                parent[nxt] = (cur, action)
                queue.append((nxt, depth + 1))

    return {
        "passed": True,
        "states_explored": len(visited),
        "transitions_explored": transitions_explored,
        "max_depth": max_depth,
        "invariants_checked": len(INVARIANT_NAMES),
        "invariant_names": list(INVARIANT_NAMES),
        "reachable_statuses": sorted(reachable_statuses),
        "violations": [],
        "counterexample": [],
    }


def _ok_spark_result(script_path: Path) -> SparkRunResult:
    return SparkRunResult(
        job_name=script_path.name,
        script_path=script_path,
        pid=0,
        returncode=0,
        duration_ms=1.0,
        event_log_path=None,
        stdout="ok",
        stderr="",
    )


class _NoOpSparkRunner(SparkJobRunner):
    def __init__(self, event_log_dir: Path) -> None:
        super().__init__(event_log_dir=event_log_dir)

    def run_job(
        self,
        script_path: Path,
        args: list[str] | None = None,
        env_overrides: dict[str, str] | None = None,
    ) -> SparkRunResult:
        return _ok_spark_result(script_path)


class _MutatingSparkRunner(SparkJobRunner):
    """Test double that writes a marker into `--output-dir/silver_orders/` to simulate Silver mutation."""

    def __init__(self, event_log_dir: Path, marker_name: str = "_formal_mutated_marker") -> None:
        super().__init__(event_log_dir=event_log_dir)
        self.marker_name = marker_name

    def run_job(
        self,
        script_path: Path,
        args: list[str] | None = None,
        env_overrides: dict[str, str] | None = None,
    ) -> SparkRunResult:
        arg_list = args or []
        if "--output-dir" in arg_list:
            out_dir = Path(arg_list[arg_list.index("--output-dir") + 1])
            target = out_dir / "silver_orders"
            target.mkdir(parents=True, exist_ok=True)
            (target / self.marker_name).write_text("mutated_during_promotion", encoding="utf-8")
        return _ok_spark_result(script_path)


def _ok_dbt(
    dbt_paths: LakehousePaths,
    silver_overrides: dict[str, Path],
    mart_duckdb_path: Path,
    args: list[str],
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(["dbt", *args], 0, stdout="ok", stderr="")


def _fail_dbt_mutating(
    dbt_paths: LakehousePaths,
    silver_overrides: dict[str, Path],
    mart_duckdb_path: Path,
    args: list[str],
) -> subprocess.CompletedProcess[str]:
    mart_duckdb_path.parent.mkdir(parents=True, exist_ok=True)
    mart_duckdb_path.write_bytes(b"CORRUPTED-BY-FAILED-PROMOTE-DBT")
    return subprocess.CompletedProcess(["dbt", *args], 1, stdout="", stderr="simulated dbt failure")


def _init_mini_git_workspace(target_ws: Path) -> Path:
    source_ws = REPO_ROOT / "workspace"
    shutil.copytree(
        source_ws,
        target_ws,
        ignore=shutil.ignore_patterns(".git", ".scratch", "logs", ".user.yml", "__pycache__"),
    )
    subprocess.run(["git", "init", "-b", "main"], cwd=target_ws, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "formal-check"], cwd=target_ws, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "formal@dataops.local"], cwd=target_ws, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=target_ws, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=target_ws, check=True, capture_output=True)
    return target_ws


def _init_github_pr_workspace(base: Path, name: str, repo_slug: str) -> tuple[Path, Path]:
    ws = _init_mini_git_workspace(base / f"ws_{name}")
    (ws / "dataops-harness.yaml").write_text(
        "version: 1\n"
        "shadow:\n"
        "  backend: duckdb\n"
        "promotion:\n"
        "  strategy: github_pr\n"
        f"  github_repo: {repo_slug}\n",
        encoding="utf-8",
    )
    subprocess.run(
        ["git", "-C", str(ws), "add", "dataops-harness.yaml"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(ws), "commit", "-m", "add formal github_pr manifest"],
        check=True,
        capture_output=True,
    )
    bare = base / f"{name}.git"
    subprocess.run(
        ["git", "init", "--bare", "-b", "main", str(bare)],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(ws), "remote", "add", "origin", str(bare)],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(ws), "push", "-u", "origin", "main"],
        check=True,
        capture_output=True,
    )
    return ws, bare


class _FormalPRClient:
    """Deterministic in-memory PullRequestClient for live PR Promotion conformance."""

    def __init__(self) -> None:
        self.fail_create = False
        self.prs: list[PullRequestRecord] = []

    def find_open_pr(
        self,
        *,
        repo_slug: str,
        head_branch: str,
        base_branch: str,
    ) -> PullRequestRecord | None:
        del repo_slug
        return next(
            (
                pr
                for pr in self.prs
                if pr.head_branch == head_branch
                and pr.base_branch == base_branch
                and pr.state == "OPEN"
            ),
            None,
        )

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
        del draft, labels
        if self.fail_create:
            raise RuntimeError("Simulated PR API outage during formal conformance")
        num = len(self.prs) + 1
        rec = PullRequestRecord(
            number=num,
            url=f"https://github.com/{repo_slug}/pull/{num}",
            title=title,
            body=body,
            head_branch=head_branch,
            base_branch=base_branch,
            state="OPEN",
        )
        self.prs.append(rec)
        return rec

    def update_pr(
        self,
        *,
        repo_slug: str,
        pr_number: int,
        title: str,
        body: str,
    ) -> PullRequestRecord:
        del repo_slug
        for idx, pr in enumerate(self.prs):
            if pr.number == pr_number:
                updated = pr.model_copy(update={"title": title, "body": body})
                self.prs[idx] = updated
                return updated
        raise RuntimeError(f"PR #{pr_number} not found")


def _head_sha(ws: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(ws), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _approval_decision_lines(runs_dir: Path, run_id: str) -> list[dict[str, Any]]:
    path = runs_dir / run_id / "approval_decisions.jsonl"
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _run_named_check(
    name: str, checks: list[dict[str, Any]], fn: Callable[[], None]
) -> None:
    try:
        fn()
    except (
        AssertionError,
        AttributeError,
        IndexError,
        KeyError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        checks.append({"name": name, "passed": False, "error": f"{type(exc).__name__}: {exc}"})
    else:
        checks.append({"name": name, "passed": True})


def _prepare_awaiting_approval_run(
    ws: Path,
    runs_dir: Path,
    run_id: str,
    rel_file: str,
    *,
    incident_id: str,
    policies: PoliciesConfig,
    spark_runner: SparkJobRunner,
    compactor: ContextCompactorHook | None = None,
) -> tuple[Path, StopGateHook, RunState]:
    wt = RunWorktreeManager.create(ws, runs_dir, run_id)
    target = wt / rel_file
    orig_src = target.read_text(encoding="utf-8")
    patch = build_unified_diff(
        rel_file, orig_src, orig_src + "\n# formal verification harmless comment\n"
    )
    verifier = ShadowOverlayVerifier(
        ws,
        runs_dir,
        lineage_adapter=LineageAdapter.from_workspace(ws),
        oracle=DefaultIntegrityOracle(),
        spark_runner=spark_runner,
        dbt_executor=_ok_dbt,
    )
    stop_hook = StopGateHook(verifier=verifier, worktree_dir=wt, runs_dir=runs_dir)
    rca = RcaReport(
        incident_id=incident_id,
        root_cause_summary="Added harmless documentation comment",
        affected_assets=["fct_daily_gmv"],
        evidence=["verified"],
        engine="spark" if rel_file.startswith("spark_jobs/") else "dbt",
        proposed_fix_summary=f"Patch {rel_file}",
        patched_files=[rel_file],
        confidence="high",
    ).model_dump_json()

    post_hooks = [compactor] if compactor is not None else []
    loop = HarnessLoop(
        model_adapter=FakeReplayModelAdapter(
            [
                TurnResponse(
                    tool_calls=[
                        ToolCall(id="p-init", name="apply_patch", arguments={"patch": patch})
                    ]
                ),
                TurnResponse(content=rca),
            ]
        ),
        tool_registry=ToolRegistry(wt),
        hooks=HookPipeline(post_tool_hooks=post_hooks, stop_hooks=[stop_hook]),
        runs_dir=runs_dir,
        policies=policies,
    )
    state = loop.run(
        IncidentInput(incident_id=incident_id, title="HiTL check", summary="Formal check"),
        UserContext(role="de", resolution_mode="fix"),
        run_id=run_id,
    )
    assert state.status == "AWAITING_APPROVAL", f"Expected AWAITING_APPROVAL, got {state.status}"
    return wt, stop_hook, state


def run_live_code_conformance() -> dict[str, Any]:
    """Exercise real CheckpointStore, HarnessLoop, ContextCompactorHook, StopGateHook, and PromotionService."""
    policies = load_policies()
    checks: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="dataops-formal-") as tmp_str:
        tmp = Path(tmp_str)
        ws = _init_mini_git_workspace(tmp / "workspace")
        runs_dir = tmp / "runs"
        runs_dir.mkdir(parents=True)
        base_sha = _head_sha(ws)
        svc = PromotionService(
            ws,
            runs_dir,
            policies=policies,
            spark_runner=_NoOpSparkRunner(tmp / "sp"),
            dbt_executor=_ok_dbt,
        )

        # Check 1: Unapproved RUNNING promotion blocked + dbt & Spark+dbt rollback atomicity.
        def _check_no_unapproved_or_partial_rollback() -> None:
            run1 = "formal-unapproved-running"
            loop1 = HarnessLoop(
                model_adapter=FakeReplayModelAdapter(
                    [
                        TurnResponse(
                            tool_calls=[
                                ToolCall(
                                    id="r1",
                                    name="read_file",
                                    arguments={"path": "dbt_project/models/marts/fct_daily_gmv.sql"},
                                )
                            ]
                        ),
                        TurnResponse(content="Reached turn 2 limit."),
                    ]
                ),
                tool_registry=ToolRegistry(ws),
                runs_dir=runs_dir,
                policies=policies,
            )
            st1 = loop1.run(
                IncidentInput(incident_id="INC-F1", title="Formal check 1", summary="Budget pause check"),
                UserContext(role="de", resolution_mode="fix"),
                run_id=run1,
                max_turns=1,
            )
            assert st1.status == "ABORTED_BUDGET", f"Setup expected ABORTED_BUDGET, got {st1.status}"
            store1 = CheckpointStore(runs_dir, run1)
            st1.status = "RUNNING"
            store1.append("crash_simulated", st1)
            blocked_running = False
            try:
                svc.approve(run1)
            except ValueError:
                blocked_running = True
            assert blocked_running and _head_sha(ws) == base_sha, (
                "NoUnapprovedProdMutation / approve() allowed promotion from RUNNING."
            )

            # Subcheck 1b: Dbt-only failed post-commit promotion rolls back git + DuckDB.
            ws_dbt = _init_mini_git_workspace(tmp / "ws_rb_dbt")
            pre_dbt_sha = _head_sha(ws_dbt)
            dbt_paths = LakehousePaths.from_workspace(ws_dbt)
            pre_dbt_bytes = dbt_paths.prod_duckdb_path.read_bytes()
            wt_dbt, _, _ = _prepare_awaiting_approval_run(
                ws_dbt,
                runs_dir,
                "formal-rb-dbt",
                "dbt_project/models/marts/fct_daily_gmv.sql",
                incident_id="INC-RB-DBT",
                policies=policies,
                spark_runner=_NoOpSparkRunner(tmp / "sp_rb_dbt"),
            )
            svc_fail_dbt = PromotionService(
                ws_dbt,
                runs_dir,
                policies=policies,
                spark_runner=_NoOpSparkRunner(tmp / "sp_rb_dbt2"),
                dbt_executor=_fail_dbt_mutating,
            )
            failed_dbt = False
            try:
                svc_fail_dbt.approve("formal-rb-dbt")
            except RuntimeError:
                failed_dbt = True
            assert failed_dbt, "Expected RuntimeError when post-commit dbt verification fails."
            assert _head_sha(ws_dbt) == pre_dbt_sha, "Dbt failed promotion did not roll back git HEAD."
            assert dbt_paths.prod_duckdb_path.read_bytes() == pre_dbt_bytes, (
                "Dbt failed promotion did not restore warehouse.duckdb."
            )
            assert CheckpointStore(runs_dir, "formal-rb-dbt").load_latest().status == "AWAITING_APPROVAL"
            RunWorktreeManager.cleanup(ws_dbt, wt_dbt)

            # Subcheck 1c: Spark+dbt failed promotion must roll back git, DuckDB, AND Silver Delta writes.
            ws_spark = _init_mini_git_workspace(tmp / "ws_rb_spark")
            pre_spark_sha = _head_sha(ws_spark)
            sp_paths = LakehousePaths.from_workspace(ws_spark)
            pre_sp_db_bytes = sp_paths.prod_duckdb_path.read_bytes()
            wt_sp, _, _ = _prepare_awaiting_approval_run(
                ws_spark,
                runs_dir,
                "formal-rb-spark",
                "spark_jobs/build_silver_orders.py",
                incident_id="INC-RB-SPARK",
                policies=policies,
                spark_runner=_NoOpSparkRunner(tmp / "sp_rb_sp"),
            )
            svc_fail_spark = PromotionService(
                ws_spark,
                runs_dir,
                policies=policies,
                spark_runner=_MutatingSparkRunner(tmp / "sp_rb_sp2"),
                dbt_executor=_fail_dbt_mutating,
            )
            failed_sp = False
            try:
                svc_fail_spark.approve("formal-rb-spark")
            except RuntimeError:
                failed_sp = True
            marker = sp_paths.prod_silver_dir / "silver_orders" / "_formal_mutated_marker"
            assert failed_sp, "Expected RuntimeError when post-commit Spark+dbt verification fails."
            assert _head_sha(ws_spark) == pre_spark_sha, "Spark+dbt failure leaked git commit."
            assert sp_paths.prod_duckdb_path.read_bytes() == pre_sp_db_bytes, (
                "Spark+dbt failure leaked warehouse.duckdb mutation."
            )
            assert not marker.exists(), (
                "NoUnapprovedProdMutation violated: PromotionService.approve() wrote into "
                "prod_silver_dir during failed Spark+dbt promotion and did not roll back Silver storage."
            )
            RunWorktreeManager.cleanup(ws_spark, wt_sp)

            # Subcheck 1d: GitHub PR Promotion enforces AWAITING_APPROVAL & green shadow,
            # preserves AWAITING_APPROVAL on PR failure, isolates prod checkout, and rejects re-approve.
            bare_pr = tmp / "pr_bare.git"
            subprocess.run(["git", "init", "--bare", "-b", "main", str(bare_pr)], check=True, capture_output=True)
            ws_pr = _init_mini_git_workspace(tmp / "ws_pr")
            (ws_pr / "dataops-harness.yaml").write_text(
                "version: 1\npromotion:\n  strategy: github_pr\n  github_repo: acme/formal-pr\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "-C", str(ws_pr), "add", "dataops-harness.yaml"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(ws_pr), "commit", "-m", "add manifest"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(ws_pr), "remote", "add", "origin", str(bare_pr)], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(ws_pr), "push", "-u", "origin", "main"], check=True, capture_output=True)
            pre_pr_sha = _head_sha(ws_pr)
            pre_pr_status = subprocess.run(
                ["git", "-C", str(ws_pr), "status", "--porcelain"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout

            wt_pr, _, st_pr = _prepare_awaiting_approval_run(
                ws_pr,
                runs_dir,
                "formal-pr-promo",
                "dbt_project/models/marts/fct_daily_gmv.sql",
                incident_id="INC-PR-FORMAL",
                policies=policies,
                spark_runner=_NoOpSparkRunner(tmp / "sp_pr"),
            )
            pr_client = _FormalPRClient()
            svc_pr = PromotionService(
                ws_pr,
                runs_dir,
                policies=policies,
                pr_client=pr_client,
            )
            store_pr = CheckpointStore(runs_dir, "formal-pr-promo")

            # Cannot promote from RUNNING.
            st_running = st_pr.model_copy(deep=True)
            st_running.status = "RUNNING"
            store_pr.append("sim_pr_running", st_running)
            pr_blocked_running = False
            try:
                svc_pr.approve("formal-pr-promo")
            except ValueError:
                pr_blocked_running = True
            finally:
                store_pr.append("restore_pr_awaiting", st_pr)
            assert pr_blocked_running and not pr_client.prs and _head_sha(ws_pr) == pre_pr_sha, (
                "PR Promotion allowed approval from RUNNING status."
            )

            # Cannot promote when shadow verification is not green.
            st_bad_shadow = st_pr.model_copy(deep=True)
            st_bad_shadow.metadata["approval_packet"]["shadow_verification"]["passed"] = False
            store_pr.append("tamper_pr_shadow", st_bad_shadow)
            pr_blocked_shadow = False
            try:
                svc_pr.approve("formal-pr-promo")
            except ValueError:
                pr_blocked_shadow = True
            finally:
                store_pr.append("restore_pr_green", st_pr)
            assert pr_blocked_shadow and not pr_client.prs and _head_sha(ws_pr) == pre_pr_sha, (
                "PR Promotion allowed approval with shadow.passed=False."
            )

            # PR API failure preserves AWAITING_APPROVAL and leaves prod checkout untouched.
            pr_client.fail_create = True
            pr_failed = False
            try:
                svc_pr.approve("formal-pr-promo", cleanup_worktree=False)
            except RuntimeError:
                pr_failed = True
            assert pr_failed, "Expected RuntimeError when PR creation fails."
            assert store_pr.load_latest().status == "AWAITING_APPROVAL"
            assert not (runs_dir / "formal-pr-promo" / ".promo_worktree").exists()
            assert _head_sha(ws_pr) == pre_pr_sha
            assert (
                subprocess.run(
                    ["git", "-C", str(ws_pr), "status", "--porcelain"],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout
                == pre_pr_status
            )

            # Successful PR promotion transitions to RESOLVED while leaving prod checkout untouched.
            pr_client.fail_create = False
            pr_res = svc_pr.approve("formal-pr-promo")
            assert pr_res.status == "RESOLVED"
            assert pr_res.promotion_mode == "github_pr"
            assert pr_res.pr_action == "created"
            assert pr_res.pr_number == 1
            assert store_pr.load_latest().status == "RESOLVED"
            assert _head_sha(ws_pr) == pre_pr_sha
            assert (
                subprocess.run(
                    ["git", "-C", str(ws_pr), "status", "--porcelain"],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout
                == pre_pr_status
            )
            assert (
                subprocess.run(
                    ["git", "-C", str(bare_pr), "rev-parse", "--verify", "refs/heads/dataops-harness/INC-PR-FORMAL"],
                    capture_output=True,
                    text=True,
                    check=False,
                ).returncode
                == 0
            ), "PR Promotion did not push remote incident branch."

            # Duplicate approval on RESOLVED PR run must be rejected.
            pr_reapprove_blocked = False
            try:
                svc_pr.approve("formal-pr-promo")
            except ValueError:
                pr_reapprove_blocked = True
            assert pr_reapprove_blocked and len(pr_client.prs) == 1, (
                "PR Promotion allowed duplicate approval on RESOLVED run."
            )
            RunWorktreeManager.cleanup(ws_pr, wt_pr)

        _run_named_check("no_unapproved_promote_from_running", checks, _check_no_unapproved_or_partial_rollback)

        # Check 2: Diagnosis-only Run + DA role mode ceiling clamping cannot promote.
        def _check_diagnosis_only_and_role_ceiling() -> None:
            diag_rca = RcaReport(
                incident_id="INC-DIAG",
                root_cause_summary="Read-only diagnosis",
                affected_assets=["fct_daily_gmv"],
                evidence=["checked SQL"],
                engine="dbt",
                proposed_fix_summary="No code mutation required.",
                patched_files=[],
                confidence="high",
            ).model_dump_json()
            for idx, req_mode in enumerate(("diagnosis_only", "fix")):
                rid = f"formal-diag-{idx}"
                loop_diag = HarnessLoop(
                    model_adapter=FakeReplayModelAdapter(
                        [TurnResponse(content=diag_rca), TurnResponse(content=diag_rca)]
                    ),
                    tool_registry=ToolRegistry(ws),
                    hooks=HookPipeline(stop_hooks=[StopGateHook(runs_dir=runs_dir)]),
                    runs_dir=runs_dir,
                    policies=policies,
                )
                st_diag = loop_diag.run(
                    IncidentInput(incident_id="INC-DIAG", title="Diag", summary="Diag mode"),
                    UserContext(role="da", resolution_mode=req_mode),
                    run_id=rid,
                    max_turns=2,
                )
                diag_blocked = False
                try:
                    svc.approve(rid)
                except ValueError:
                    diag_blocked = True
                assert (
                    st_diag.user_context.resolution_mode == "diagnosis_only"
                    and st_diag.status == "DIAGNOSED"
                    and diag_blocked
                    and _head_sha(ws) == base_sha
                ), (
                    f"DiagnosisOnlyNeverPromotes / _enforce_role_mode_ceiling failed for "
                    f"role='da' resolution_mode={req_mode!r}: effective={st_diag.user_context.resolution_mode!r}, "
                    f"status={st_diag.status!r}."
                )

        _run_named_check("diagnosis_only_never_promotes", checks, _check_diagnosis_only_and_role_ceiling)

        # Shared HiTL Run used across Check 3, Check 4, and Check 5 (run independently inside Checks 3-5).
        t0 = datetime(2026, 11, 26, 12, 0, 0, tzinfo=UTC)
        clock = [t0]
        compactor = ContextCompactorHook(workspace_root=ws, policies=policies, now_fn=lambda: clock[0])
        wt_hitl, stop_hitl, st_await = _prepare_awaiting_approval_run(
            ws,
            runs_dir,
            "formal-hitl",
            "dbt_project/models/marts/fct_daily_gmv.sql",
            incident_id="INC-HITL",
            policies=policies,
            spark_runner=_NoOpSparkRunner(tmp / "sp2"),
            compactor=compactor,
        )
        valid_rca = RcaReport(
            incident_id="INC-HITL",
            root_cause_summary="Added harmless documentation comment",
            affected_assets=["fct_daily_gmv"],
            evidence=["verified"],
            engine="dbt",
            proposed_fix_summary="Patch fct_daily_gmv",
            patched_files=["dbt_project/models/marts/fct_daily_gmv.sql"],
            confidence="high",
        ).model_dump_json()

        # Check 3: Tampering ApprovalPacket.shadow_verification.passed=False blocks approve().
        def _check_promotion_requires_green_shadow() -> None:
            store_hitl = CheckpointStore(runs_dir, "formal-hitl")
            tampered = store_hitl.load_latest().model_copy(deep=True)
            tampered.metadata["approval_packet"]["shadow_verification"]["passed"] = False
            store_hitl.append("tamper_shadow_test", tampered)
            tamper_blocked = False
            try:
                svc.approve("formal-hitl")
            except ValueError:
                tamper_blocked = True
            finally:
                store_hitl.append("restore_green_shadow", st_await)
            assert tamper_blocked and _head_sha(ws) == base_sha, (
                "PromotionRequiresGreenShadow violated: approve() allowed passed=False shadow verification."
            )

        _run_named_check("promotion_requires_green_shadow", checks, _check_promotion_requires_green_shadow)

        # Check 4: Bounded rejections (+8 turns), HiTL pause clock exclusion, and non-inflated extra_turns.
        def _check_bounded_rejections_and_pause_clock() -> None:
            resume_adapter = FakeReplayModelAdapter(
                [TurnResponse(content=valid_rca), TurnResponse(content=valid_rca)]
            )
            resume_loop = HarnessLoop(
                model_adapter=resume_adapter,
                tool_registry=ToolRegistry(wt_hitl),
                hooks=HookPipeline(post_tool_hooks=[compactor], stop_hooks=[stop_hitl]),
                runs_dir=runs_dir,
                policies=policies,
            )
            clock[0] = t0 + timedelta(seconds=360)
            st_r1 = svc.reject("formal-hitl", "First review note", loop=resume_loop)
            assert st_r1.status == "AWAITING_APPROVAL", (
                f"Expected AWAITING_APPROVAL after HiTL pause resume, got {st_r1.status} "
                f"(reason={st_r1.metadata.get('abort_reason')})"
            )
            assert float(st_r1.metadata.get("paused_seconds", 0.0)) >= 360.0, (
                f"Pause clock exclusion failed: paused_seconds={st_r1.metadata.get('paused_seconds')}"
            )
            assert int(st_r1.metadata.get("extra_turns", 0)) == 0, (
                f"Rejection extension leaked into extra_turns={st_r1.metadata.get('extra_turns')}"
            )
            expected_m1 = policies.limits.max_turns + policies.limits.rejection_turn_extension
            assert compactor._effective_max_turns(st_r1) == st_r1.max_turns == expected_m1, (
                f"Expected max_turns={expected_m1}, got max_turns={st_r1.max_turns}, "
                f"effective={compactor._effective_max_turns(st_r1)}"
            )

            st_r2 = svc.reject("formal-hitl", "Second review note", loop=resume_loop)
            assert (
                st_r2.max_turns
                == policies.limits.max_turns + 2 * policies.limits.rejection_turn_extension
                and st_r2.rejection_count == policies.limits.max_rejections
            ), "Second rejection did not preserve bounded +8 extension."

            third_blocked = False
            try:
                svc.reject("formal-hitl", "Third exceeding max_rejections", loop=resume_loop)
            except ValueError:
                third_blocked = True
            assert third_blocked, "BoundedRejections violated: 3rd rejection succeeded."

        _run_named_check("bounded_rejections_and_turn_extension", checks, _check_bounded_rejections_and_pause_clock)

        # Check 5: Terminal RESOLVED absorbing (no re-approve) + HarnessLoop.resume() terminal guards.
        def _check_terminal_states_absorbing() -> None:
            promo = svc.approve("formal-hitl")
            reapprove_blocked = False
            try:
                svc.approve("formal-hitl")
            except ValueError:
                reapprove_blocked = True
            assert promo.status == "RESOLVED" and reapprove_blocked and _head_sha(ws) != base_sha, (
                "Terminal RESOLVED promotion or idempotency guard failed."
            )

            guard_loop = HarnessLoop(
                model_adapter=FakeReplayModelAdapter([TurnResponse(content=valid_rca)]),
                tool_registry=ToolRegistry(ws),
                hooks=HookPipeline(stop_hooks=[StopGateHook(runs_dir=runs_dir)]),
                runs_dir=runs_dir,
                policies=policies,
            )
            # Budget zero-extension blocked, positive extension permitted (documented operator override).
            rid_budget = "formal-term-budget"
            st_budget = RunState(
                run_id=rid_budget,
                incident=IncidentInput(incident_id="INC-TB", title="Budget", summary="Budget"),
                user_context=UserContext(role="da", resolution_mode="diagnosis_only"),
                status="ABORTED_BUDGET",
                turn=1,
                max_turns=1,
            )
            CheckpointStore(runs_dir, rid_budget).append("budget", st_budget)
            zero_blocked = False
            try:
                guard_loop.resume(rid_budget, extra_turns=0)
            except ValueError:
                zero_blocked = True
            assert zero_blocked, "HarnessLoop.resume() allowed ABORTED_BUDGET with extra_turns=0."
            resumed_budget = guard_loop.resume(rid_budget, extra_turns=2)
            assert resumed_budget.status == "DIAGNOSED", (
                "Operator override resume(ABORTED_BUDGET, extra_turns=2) did not succeed."
            )

            # All other terminal RunStatus values must refuse resume() even with extra_turns=2.
            for idx, term_status in enumerate(
                ("RESOLVED", "DIAGNOSED", "ABORTED_THRASH", "FAILED_ERROR")
            ):
                rid = f"formal-term-{idx}"
                st = RunState(
                    run_id=rid,
                    incident=IncidentInput(incident_id="INC-T", title="Term", summary="Term"),
                    user_context=UserContext(role="da", resolution_mode="diagnosis_only"),
                    status=term_status,  # type: ignore[arg-type]
                )
                CheckpointStore(runs_dir, rid).append("term", st)
                term_loop = HarnessLoop(
                    model_adapter=FakeReplayModelAdapter([TurnResponse(content="Should not run")]),
                    tool_registry=ToolRegistry(ws),
                    runs_dir=runs_dir,
                    policies=policies,
                )
                refused = False
                try:
                    term_loop.resume(rid, extra_turns=2)
                except ValueError:
                    refused = True
                assert refused, (
                    f"TerminalStatesAbsorbing violated: HarnessLoop.resume() allowed continuing "
                    f"terminal status {term_status!r}."
                )

            # Subcheck 5b: Concurrent approve() and reject() serialize atomically via run_hitl_lock.
            ws_race = _init_mini_git_workspace(tmp / "ws_race")
            race_pre_sha = _head_sha(ws_race)
            wt_race, _, _ = _prepare_awaiting_approval_run(
                ws_race,
                runs_dir,
                "formal-race",
                "dbt_project/models/marts/fct_daily_gmv.sql",
                incident_id="INC-RACE",
                policies=policies,
                spark_runner=_NoOpSparkRunner(tmp / "sp_race"),
            )
            race_svc = PromotionService(
                ws_race,
                runs_dir,
                policies=policies,
                spark_runner=_NoOpSparkRunner(tmp / "sp_race_exec"),
                dbt_executor=_ok_dbt,
            )
            barrier = threading.Barrier(2, timeout=5.0)
            outcomes: dict[str, str] = {}
            outcome_lock = threading.Lock()

            def _run_approve() -> None:
                barrier.wait()
                try:
                    race_svc.approve("formal-race")
                    res_tag = "ok"
                except ValueError:
                    res_tag = "rejected"
                with outcome_lock:
                    outcomes["approve"] = res_tag

            def _run_reject() -> None:
                barrier.wait()
                try:
                    race_svc.reject("formal-race", "Concurrent formal check rejection")
                    res_tag = "ok"
                except ValueError:
                    res_tag = "rejected"
                with outcome_lock:
                    outcomes["reject"] = res_tag

            t_app = threading.Thread(target=_run_approve)
            t_rej = threading.Thread(target=_run_reject)
            t_app.start()
            t_rej.start()
            t_app.join(timeout=30.0)
            t_rej.join(timeout=30.0)
            assert not t_app.is_alive() and not t_rej.is_alive(), (
                "Concurrent approve/reject threads timed out."
            )
            race_store = CheckpointStore(runs_dir, "formal-race")
            final_race_state = race_store.load_latest()
            race_events = [e.get("event_type") for e in race_store.read_events()]
            if outcomes.get("approve") == "ok":
                assert outcomes.get("reject") == "rejected", (
                    f"Concurrent reject succeeded alongside approve: {outcomes}"
                )
                assert final_race_state.status == "RESOLVED"
                assert _head_sha(ws_race) != race_pre_sha
                assert "hitl_rejected" not in race_events
            else:
                assert outcomes == {"approve": "rejected", "reject": "ok"}, (
                    f"Concurrent approve/reject produced invalid outcome set: {outcomes}"
                )
                assert final_race_state.status == "RUNNING"
                assert final_race_state.rejection_count == 1
                assert _head_sha(ws_race) == race_pre_sha
                assert "run_promoted" not in race_events
            RunWorktreeManager.cleanup(ws_race, wt_race)

        _run_named_check("terminal_resolved_absorbing", checks, _check_terminal_states_absorbing)

        # Check 6: Crash/resume continuity + mid-tool-batch crash reconciliation.
        def _check_crash_resume_invariants() -> None:
            run_crash = "formal-crash-resume"
            crash_wt = RunWorktreeManager.create(ws, runs_dir, run_crash)
            crash_sql = crash_wt / "dbt_project" / "models" / "marts" / "fct_daily_gmv.sql"
            crash_orig = crash_sql.read_text(encoding="utf-8")
            crash_patch = build_unified_diff(
                "dbt_project/models/marts/fct_daily_gmv.sql",
                crash_orig,
                crash_orig + "\n-- crash resume verification marker\n",
            )
            crash_verifier = ShadowOverlayVerifier(
                ws,
                runs_dir,
                lineage_adapter=LineageAdapter.from_workspace(ws),
                oracle=DefaultIntegrityOracle(),
                spark_runner=_NoOpSparkRunner(tmp / "sp_crash"),
                dbt_executor=_ok_dbt,
            )
            crash_stop = StopGateHook(verifier=crash_verifier, worktree_dir=crash_wt, runs_dir=runs_dir)
            crash_rca = RcaReport(
                incident_id="INC-CRASH",
                root_cause_summary="Added harmless marker after crash recovery",
                affected_assets=["fct_daily_gmv"],
                evidence=["resumed from local checkpoint"],
                engine="dbt",
                proposed_fix_summary="Patch fct_daily_gmv",
                patched_files=["dbt_project/models/marts/fct_daily_gmv.sql"],
                confidence="high",
            ).model_dump_json()

            pre_crash_loop = HarnessLoop(
                model_adapter=FakeReplayModelAdapter(
                    [
                        TurnResponse(
                            tool_calls=[
                                ToolCall(
                                    id="crash-read",
                                    name="read_file",
                                    arguments={"path": "dbt_project/models/marts/fct_daily_gmv.sql"},
                                )
                            ]
                        ),
                        TurnResponse(
                            tool_calls=[
                                ToolCall(
                                    id="crash-read-2",
                                    name="read_file",
                                    arguments={"path": "dbt_project/models/marts/dim_user_ltv.sql"},
                                )
                            ]
                        ),
                    ]
                ),
                tool_registry=ToolRegistry(crash_wt),
                hooks=HookPipeline(stop_hooks=[crash_stop]),
                runs_dir=runs_dir,
                policies=policies,
            )
            aborted_crash = pre_crash_loop.run(
                IncidentInput(incident_id="INC-CRASH", title="Crash check", summary="Resume invariant check"),
                UserContext(role="de", resolution_mode="fix"),
                run_id=run_crash,
                max_turns=1,
            )
            assert (
                aborted_crash.turn == 1
                and aborted_crash.max_turns == 1
                and aborted_crash.rejection_count == 0
            ), "Crash simulation setup failed to preserve turn=1/max_turns=1."

            crash_store = CheckpointStore(runs_dir, run_crash)
            reloaded = crash_store.load_latest()
            reloaded.status = "RUNNING"
            reloaded.max_turns = policies.limits.max_turns
            crash_store.append("crash_recovered", reloaded)

            resumed_crash_loop = HarnessLoop(
                model_adapter=FakeReplayModelAdapter(
                    [
                        TurnResponse(
                            tool_calls=[
                                ToolCall(
                                    id="crash-patch",
                                    name="apply_patch",
                                    arguments={"patch": crash_patch},
                                )
                            ]
                        ),
                        TurnResponse(content=crash_rca),
                    ]
                ),
                tool_registry=ToolRegistry(crash_wt),
                hooks=HookPipeline(stop_hooks=[crash_stop]),
                runs_dir=runs_dir,
                policies=policies,
            )
            post_crash = resumed_crash_loop.resume(run_crash)
            assert (
                post_crash.status == "AWAITING_APPROVAL"
                and post_crash.turn >= 3
                and post_crash.max_turns == policies.limits.max_turns
                and post_crash.rejection_count == 0
                and len(post_crash.messages) > len(aborted_crash.messages)
            ), "CrashResumePreservesInvariants violated: turn/max_turns/rejection_count continuity broke."

            # Mid-tool-batch crash reconciliation check.
            mid_rid = "formal-mid-tool-crash"
            mid_state = RunState(
                run_id=mid_rid,
                incident=IncidentInput(incident_id="INC-MID", title="Mid crash", summary="Mid crash"),
                user_context=UserContext(role="da", resolution_mode="diagnosis_only"),
                status="RUNNING",
                turn=1,
                max_turns=5,
                messages=[
                    Message(role="user", content="Start"),
                    Message(
                        role="assistant",
                        tool_calls=[
                            ToolCall(
                                id="m1",
                                name="read_file",
                                arguments={"path": "dbt_project/models/marts/fct_daily_gmv.sql"},
                            ),
                            ToolCall(
                                id="m2",
                                name="read_file",
                                arguments={"path": "dbt_project/models/marts/dim_user_ltv.sql"},
                            ),
                        ],
                    ),
                    Message(role="tool", content="first ok", tool_call_id="m1", tool_name="read_file"),
                ],
            )
            CheckpointStore(runs_dir, mid_rid).append("mid_tool_step", mid_state)
            rec_adapter = FakeReplayModelAdapter([TurnResponse(content="Reconciled.")])
            rec_loop = HarnessLoop(
                model_adapter=rec_adapter,
                tool_registry=ToolRegistry(ws),
                runs_dir=runs_dir,
                policies=policies,
            )
            rec_done = rec_loop.resume(mid_rid)
            sent = rec_adapter.recorded_requests[0].messages
            assert (
                rec_done.status == "DIAGNOSED"
                and [m.role for m in sent[:4]] == ["user", "assistant", "tool", "tool"]
                and sent[2].tool_call_id == "m1"
                and sent[3].tool_call_id == "m2"
            ), "Mid-tool-batch crash reconciliation did not synthesize contiguous tool results."

        _run_named_check("crash_resume_preserves_invariants", checks, _check_crash_resume_invariants)

        # Check 7: Closed-loop reject -> resume -> GitHub PR Promotion in a fresh git
        # workspace with a github_pr manifest: one trace, refreshed approval packet,
        # bounded +8 turns, prod checkout intact.
        def _check_closed_loop_reject_to_pr_promote() -> None:
            run_id = "formal-closed-loop"
            ext_ws = _init_mini_git_workspace(tmp / "ws_closed_loop")
            (ext_ws / "dataops-harness.yaml").write_text(
                "version: 1\n"
                "shadow:\n"
                "  backend: duckdb\n"
                "promotion:\n"
                "  strategy: github_pr\n"
                "  github_repo: acme/formal-closed-loop\n",
                encoding="utf-8",
            )
            subprocess.run(
                ["git", "-C", str(ext_ws), "add", "dataops-harness.yaml"],
                check=True,
                capture_output=True,
            )
            subprocess.run(
                ["git", "-C", str(ext_ws), "commit", "-m", "add external manifest"],
                check=True,
                capture_output=True,
            )
            bare = tmp / "closed_loop_bare.git"
            subprocess.run(
                ["git", "init", "--bare", "-b", "main", str(bare)],
                check=True,
                capture_output=True,
            )
            subprocess.run(
                ["git", "-C", str(ext_ws), "remote", "add", "origin", str(bare)],
                check=True,
                capture_output=True,
            )
            subprocess.run(
                ["git", "-C", str(ext_ws), "push", "-u", "origin", "main"],
                check=True,
                capture_output=True,
            )

            rel_file = "dbt_project/models/marts/fct_daily_gmv.sql"
            orig_src = (ext_ws / rel_file).read_text(encoding="utf-8")
            first_src = orig_src + "\n-- closed-loop pass one\n"
            second_src = first_src + "-- closed-loop pass two\n"
            rca = RcaReport(
                incident_id="INC-CLOSED-LOOP",
                root_cause_summary="GMV model needs a documented revision",
                affected_assets=["fct_daily_gmv"],
                evidence=["closed-loop review"],
                engine="dbt",
                proposed_fix_summary="Apply reviewer-requested revision",
                patched_files=[rel_file],
                confidence="high",
            ).model_dump_json()
            replay_path = tmp / "closed_loop_replay.json"
            replay_path.write_text(
                json.dumps(
                    [
                        {
                            "tool_calls": [
                                {
                                    "id": "cl-p1",
                                    "name": "apply_patch",
                                    "arguments": {
                                        "patch": build_unified_diff(rel_file, orig_src, first_src)
                                    },
                                }
                            ]
                        },
                        {"content": rca},
                        {
                            "tool_calls": [
                                {
                                    "id": "cl-p2",
                                    "name": "apply_patch",
                                    "arguments": {
                                        "patch": build_unified_diff(rel_file, first_src, second_src)
                                    },
                                }
                            ]
                        },
                        {"content": rca},
                    ]
                ),
                encoding="utf-8",
            )

            pre_head = _head_sha(ext_ws)
            pre_status = subprocess.run(
                ["git", "-C", str(ext_ws), "status", "--porcelain"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            pre_sql = (ext_ws / rel_file).read_bytes()
            cfg = RunRuntimeConfig(
                workspace=ext_ws,
                runs_dir=runs_dir,
                provider="fake_replay",
                role="de",
                resolution_mode="fix",
                replay_script_path=replay_path,
                max_turns=policies.limits.max_turns,
            )
            rt_path = runtime_file_path(runs_dir, run_id)
            rt_path.parent.mkdir(parents=True, exist_ok=True)
            rt_path.write_text(cfg.model_dump_json(indent=2) + "\n", encoding="utf-8")

            # Stub only the dbt subprocess executor so real worktree, loop, and StopGate
            # paths execute without spawning dbt.
            original_shadow_backend_executor = shadow_backend_module._default_dbt_executor
            original_shadow_verifier_executor = shadow_verifier_module._default_dbt_executor
            shadow_backend_module._default_dbt_executor = _ok_dbt
            shadow_verifier_module._default_dbt_executor = _ok_dbt
            try:
                runtime = assemble_run_runtime(cfg, run_id=run_id)
                assert runtime.effective_mode == "fix"
                assert runtime.worktree_dir is not None
                st_run = runtime.loop.run(
                    IncidentInput(
                        incident_id="INC-CLOSED-LOOP",
                        title="Closed-loop review",
                        summary="Exercise reject then PR promotion",
                    ),
                    UserContext(role="de", resolution_mode="fix"),
                    run_id=run_id,
                    max_turns=policies.limits.max_turns,
                    initial_metadata={
                        "runtime": cfg.model_dump(mode="json"),
                        "worktree_path": str(runtime.worktree_dir),
                    },
                )
                assert st_run.status == "AWAITING_APPROVAL", (
                    f"Expected AWAITING_APPROVAL before HiTL reject, got {st_run.status}"
                )
                trace_id = str(st_run.metadata.get("trace_id") or "")
                assert trace_id, "Run did not record a trace_id."
                packet_before = st_run.metadata["approval_packet"]
                assert "-- closed-loop pass one" in packet_before["unified_diff"]
                assert "-- closed-loop pass two" not in packet_before["unified_diff"]

                pr_client = _FormalPRClient()
                svc_closed_loop = PromotionService(
                    ext_ws,
                    runs_dir,
                    policies=policies,
                    pr_client=pr_client,
                )
                resume_loop = reconstruct_loop_for_resume(
                    run_id, workspace=ext_ws, runs_dir=runs_dir
                )
                assert resume_loop is not None, "reconstruct_loop_for_resume returned None."

                st_reject = svc_closed_loop.reject(
                    run_id,
                    "Revise the fix before promotion",
                    loop=resume_loop,
                )
                assert st_reject.status == "AWAITING_APPROVAL", (
                    f"Resumed Run did not return to AWAITING_APPROVAL: {st_reject.status}"
                )
                assert st_reject.rejection_count == 1
                assert st_reject.max_turns == (
                    policies.limits.max_turns + policies.limits.rejection_turn_extension
                ), f"Rejection did not grant +8 turns: max_turns={st_reject.max_turns}"
                assert int(st_reject.metadata.get("extra_turns", 0)) == 0, (
                    "Rejection extension leaked into extra_turns."
                )
                assert str(st_reject.metadata.get("trace_id") or "") == trace_id, (
                    "trace_id changed across HiTL reject resume."
                )
                packet_after = st_reject.metadata["approval_packet"]
                assert "-- closed-loop pass two" in packet_after["unified_diff"], (
                    "ApprovalPacket was not refreshed after the rejection resume."
                )
                assert packet_after["unified_diff"] != packet_before["unified_diff"]
                assert _head_sha(ext_ws) == pre_head
                assert (
                    subprocess.run(
                        ["git", "-C", str(ext_ws), "status", "--porcelain"],
                        check=True,
                        capture_output=True,
                        text=True,
                    ).stdout
                    == pre_status
                )
                assert (ext_ws / rel_file).read_bytes() == pre_sql, (
                    "Rejection/resume mutated the production checkout."
                )
            finally:
                shadow_backend_module._default_dbt_executor = original_shadow_backend_executor
                shadow_verifier_module._default_dbt_executor = original_shadow_verifier_executor

            pr_res = svc_closed_loop.approve(run_id)
            assert pr_res.status == "RESOLVED"
            assert pr_res.promotion_mode == "github_pr"
            assert pr_res.pr_action == "created"
            assert pr_res.pr_number == 1
            resolved_state = CheckpointStore(runs_dir, run_id).load_latest()
            assert resolved_state.status == "RESOLVED"
            assert str(resolved_state.metadata.get("trace_id") or "") == trace_id, (
                "trace_id changed across GitHub PR Promotion."
            )
            assert _head_sha(ext_ws) == pre_head
            assert (
                subprocess.run(
                    ["git", "-C", str(ext_ws), "status", "--porcelain"],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout
                == pre_status
            )
            assert (ext_ws / rel_file).read_bytes() == pre_sql, (
                "GitHub PR Promotion mutated the local production checkout."
            )

            branch = f"dataops-harness/{resolved_state.incident.incident_id}"
            branch_show = subprocess.run(
                ["git", "-C", str(bare), "show", f"refs/heads/{branch}:{rel_file}"],
                check=False,
                capture_output=True,
                text=True,
            )
            assert branch_show.returncode == 0, (
                f"PR Promotion did not push {branch} to the bare remote: {branch_show.stderr}"
            )
            assert branch_show.stdout == second_src, (
                "Pushed incident branch does not match the post-reject worktree patch."
            )

            post_resolved_approve_blocked = False
            try:
                svc_closed_loop.approve(run_id)
            except ValueError:
                post_resolved_approve_blocked = True
            post_resolved_reject_blocked = False
            try:
                svc_closed_loop.reject(run_id, "Too late to reject")
            except ValueError:
                post_resolved_reject_blocked = True
            assert post_resolved_approve_blocked and post_resolved_reject_blocked, (
                "Terminal RESOLVED Run accepted a post-promotion approve() or reject()."
            )
            assert len(pr_client.prs) == 1

        _run_named_check(
            "closed_loop_reject_to_pr_promote", checks, _check_closed_loop_reject_to_pr_promote
        )

        # Check 8: AntiThrashHook strikes persist across clean steps (never reset) until
        # strikes_before_abort triggers ABORTED_THRASH, matching ToolStepClean.
        def _check_anti_thrash_cumulative_strikes() -> None:
            thrash_ws = _init_mini_git_workspace(tmp / "ws_thrash")
            thrash_runs = tmp / "runs_thrash"
            repeat_n = policies.anti_thrash.repeat_call_threshold
            thrash_turns = [
                *[
                    TurnResponse(
                        tool_calls=[
                            ToolCall(
                                id=f"thr-s1-{idx}",
                                name="grep_search",
                                arguments={"pattern": "amount_usd"},
                            )
                        ]
                    )
                    for idx in range(repeat_n)
                ],
                TurnResponse(
                    tool_calls=[
                        ToolCall(
                            id="thr-clean",
                            name="grep_search",
                            arguments={"pattern": "sale_date"},
                        )
                    ]
                ),
                TurnResponse(
                    tool_calls=[
                        ToolCall(
                            id="thr-s2",
                            name="grep_search",
                            arguments={"pattern": "amount_usd"},
                        )
                    ]
                ),
            ]
            thrash_loop = HarnessLoop(
                model_adapter=FakeReplayModelAdapter(thrash_turns),
                tool_registry=ToolRegistry(
                    thrash_ws, lineage_adapter=LineageAdapter.from_workspace(thrash_ws)
                ),
                hooks=HookPipeline(post_tool_hooks=[AntiThrashHook(policies=policies)]),
                runs_dir=thrash_runs,
            )
            st_thrash = thrash_loop.run(
                IncidentInput(
                    incident_id="INC-THRASH-CUMULATIVE",
                    title="Cumulative strike check",
                    summary="Verify clean step preserves strikes",
                ),
                UserContext(role="de", resolution_mode="diagnosis_only"),
                run_id="formal-thrash-cumulative",
                max_turns=policies.limits.max_turns,
            )
            assert st_thrash.status == "ABORTED_THRASH", (
                f"Expected ABORTED_THRASH across strike -> clean -> strike, got {st_thrash.status}"
            )
            assert (
                st_thrash.metadata[ANTI_THRASH_METADATA_KEY]["strikes"]
                == policies.anti_thrash.strikes_before_abort
            )

        _run_named_check(
            "anti_thrash_cumulative_strikes", checks, _check_anti_thrash_cumulative_strikes
        )

        # Shared approval-callback helpers for Checks 9-12. These exercise the real
        # token mint/verify, decision application, JSONL store, checkpoint, and Promotion paths.
        approval_secret = "formal-approval-callback-secret"
        approval_now = datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)
        approval_issued_at = int(approval_now.timestamp()) - 60
        approval_expires_at = int(approval_now.timestamp()) + 3600
        callback_rel_file = "dbt_project/models/marts/fct_daily_gmv.sql"

        def _mint_decision_token(
            state: RunState,
            *,
            decision: str,
            nonce: str,
            issued_at: int = approval_issued_at,
            expires_at: int = approval_expires_at,
            reason: str | None = None,
        ) -> tuple[str, ApprovalTokenClaims]:
            raw_packet = state.metadata.get("approval_packet")
            assert isinstance(raw_packet, dict), "RunState is missing approval_packet metadata."
            packet = ApprovalPacket.model_validate(raw_packet)
            claims = ApprovalTokenClaims(
                run_id=state.run_id,
                incident_id=state.incident.incident_id,
                approval_packet_hash=approval_packet_hash(packet),
                decision=decision,
                nonce=nonce,
                actor="reviewer@example.com",
                channel="formal",
                reason=reason,
                issued_at=issued_at,
                expires_at=expires_at,
            )
            return mint_approval_token(claims, secret=approval_secret), claims

        def _git_status(ws_path: Path) -> str:
            return subprocess.run(
                ["git", "-C", str(ws_path), "status", "--porcelain"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout

        # Check 9: Duplicate/replayed signed approve callback is idempotent and promotes once
        # for both local_replay (one production commit) and github_pr (one PR).
        def _check_duplicate_approve_callback_replay() -> None:
            ws_local = _init_mini_git_workspace(tmp / "ws_dup_approve_local")
            pre_head_local = _head_sha(ws_local)
            pre_sql_local = (ws_local / callback_rel_file).read_bytes()
            _, _, st_local = _prepare_awaiting_approval_run(
                ws_local,
                runs_dir,
                "formal-dup-approve-local",
                callback_rel_file,
                incident_id="INC-DUP-APPROVE-LOCAL",
                policies=policies,
                spark_runner=_NoOpSparkRunner(tmp / "sp_dup_approve_local"),
            )
            svc_local = PromotionService(
                ws_local,
                runs_dir,
                policies=policies,
                spark_runner=_NoOpSparkRunner(tmp / "sp_dup_approve_local_promo"),
                dbt_executor=_ok_dbt,
            )
            store_local = CheckpointStore(runs_dir, "formal-dup-approve-local")
            token_local, claims_local = _mint_decision_token(
                st_local, decision="approve", nonce="nonce-dup-approve-local"
            )
            assert (
                verify_approval_token(token_local, secret=approval_secret, now=approval_now)
                == claims_local
            )
            first_local = apply_approval_decision(
                svc_local,
                "formal-dup-approve-local",
                token_local,
                secret=approval_secret,
                now=approval_now,
            )
            assert first_local.replayed is False
            assert first_local.outcome.status == "RESOLVED"
            assert first_local.outcome.promotion is not None
            assert first_local.outcome.promotion.promotion_mode == "local_replay"
            head_after_first = _head_sha(ws_local)
            assert head_after_first != pre_head_local
            commit_count = subprocess.run(
                [
                    "git",
                    "-C",
                    str(ws_local),
                    "rev-list",
                    "--count",
                    f"{pre_head_local}..HEAD",
                ],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            assert commit_count == "1"
            assert (ws_local / callback_rel_file).read_bytes() != pre_sql_local
            state_after_first = store_local.load_latest()
            assert state_after_first.status == "RESOLVED"
            events_after_first = store_local.read_events()
            assert (
                sum(1 for event in events_after_first if event["event_type"] == "run_promoted")
                == 1
            )
            records_after_first = _approval_decision_lines(
                runs_dir, "formal-dup-approve-local"
            )
            assert len(records_after_first) == 1
            assert (
                FileApprovalStore(runs_dir, "formal-dup-approve-local").get_decision(
                    "nonce-dup-approve-local"
                )
                == first_local.record
            )

            second_local = apply_approval_decision(
                svc_local,
                "formal-dup-approve-local",
                token_local,
                secret=approval_secret,
                now=approval_now,
            )
            assert second_local.replayed is True
            assert second_local.record == first_local.record
            assert second_local.outcome == first_local.outcome
            assert store_local.read_events() == events_after_first
            assert store_local.load_latest().model_dump() == state_after_first.model_dump()
            assert _head_sha(ws_local) == head_after_first
            assert _approval_decision_lines(
                runs_dir, "formal-dup-approve-local"
            ) == records_after_first

            ws_pr, bare_pr = _init_github_pr_workspace(
                tmp, "dup_approve_pr", "acme/formal-dup-approve"
            )
            pre_head_pr = _head_sha(ws_pr)
            pre_status_pr = _git_status(ws_pr)
            pre_sql_pr = (ws_pr / callback_rel_file).read_bytes()
            _, _, st_pr = _prepare_awaiting_approval_run(
                ws_pr,
                runs_dir,
                "formal-dup-approve-pr",
                callback_rel_file,
                incident_id="INC-DUP-APPROVE-PR",
                policies=policies,
                spark_runner=_NoOpSparkRunner(tmp / "sp_dup_approve_pr"),
            )
            pr_client = _FormalPRClient()
            svc_pr = PromotionService(
                ws_pr, runs_dir, policies=policies, pr_client=pr_client
            )
            store_pr = CheckpointStore(runs_dir, "formal-dup-approve-pr")
            token_pr, claims_pr = _mint_decision_token(
                st_pr, decision="approve", nonce="nonce-dup-approve-pr"
            )
            assert (
                verify_approval_token(token_pr, secret=approval_secret, now=approval_now)
                == claims_pr
            )
            first_pr = apply_approval_decision(
                svc_pr,
                "formal-dup-approve-pr",
                token_pr,
                secret=approval_secret,
                now=approval_now,
            )
            assert first_pr.replayed is False
            assert first_pr.outcome.status == "RESOLVED"
            assert first_pr.outcome.promotion is not None
            assert first_pr.outcome.promotion.promotion_mode == "github_pr"
            assert first_pr.outcome.promotion.pr_action == "created"
            assert first_pr.outcome.promotion.pr_number == 1
            assert len(pr_client.prs) == 1
            branch_ref = subprocess.run(
                [
                    "git",
                    "-C",
                    str(bare_pr),
                    "show-ref",
                    "--verify",
                    "refs/heads/dataops-harness/INC-DUP-APPROVE-PR",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert branch_ref.returncode == 0
            assert _head_sha(ws_pr) == pre_head_pr
            assert _git_status(ws_pr) == pre_status_pr
            assert (ws_pr / callback_rel_file).read_bytes() == pre_sql_pr
            events_after_first_pr = store_pr.read_events()
            records_after_first_pr = _approval_decision_lines(
                runs_dir, "formal-dup-approve-pr"
            )
            assert len(records_after_first_pr) == 1

            second_pr = apply_approval_decision(
                svc_pr,
                "formal-dup-approve-pr",
                token_pr,
                secret=approval_secret,
                now=approval_now,
            )
            assert second_pr.replayed is True
            assert second_pr.record == first_pr.record
            assert second_pr.outcome == first_pr.outcome
            assert len(pr_client.prs) == 1
            assert store_pr.read_events() == events_after_first_pr
            assert store_pr.load_latest().status == "RESOLVED"
            assert _approval_decision_lines(
                runs_dir, "formal-dup-approve-pr"
            ) == records_after_first_pr
            assert _head_sha(ws_pr) == pre_head_pr

        _run_named_check(
            "duplicate_approve_callback_replay",
            checks,
            _check_duplicate_approve_callback_replay,
        )

        # Check 10: Duplicate/replayed signed reject callback increments counters once.
        def _check_duplicate_reject_callback_replay() -> None:
            ws_rej = _init_mini_git_workspace(tmp / "ws_dup_reject")
            pre_head = _head_sha(ws_rej)
            pre_status = _git_status(ws_rej)
            _, _, st_rej = _prepare_awaiting_approval_run(
                ws_rej,
                runs_dir,
                "formal-dup-reject",
                callback_rel_file,
                incident_id="INC-DUP-REJECT",
                policies=policies,
                spark_runner=_NoOpSparkRunner(tmp / "sp_dup_reject"),
            )
            svc_rej = PromotionService(ws_rej, runs_dir, policies=policies)
            store_rej = CheckpointStore(runs_dir, "formal-dup-reject")
            before_state = store_rej.load_latest()
            token_rej, claims_rej = _mint_decision_token(
                st_rej,
                decision="reject",
                nonce="nonce-dup-reject",
                reason="Duplicate reject conformance review",
            )
            assert (
                verify_approval_token(token_rej, secret=approval_secret, now=approval_now)
                == claims_rej
            )
            first_rej = apply_approval_decision(
                svc_rej,
                "formal-dup-reject",
                token_rej,
                secret=approval_secret,
                now=approval_now,
            )
            assert first_rej.replayed is False
            assert first_rej.outcome.status == "RUNNING"
            assert first_rej.outcome.promotion is None
            assert first_rej.outcome.rejection_count == 1
            assert first_rej.outcome.max_turns == (
                before_state.max_turns + policies.limits.rejection_turn_extension
            )
            state_after_first = store_rej.load_latest()
            assert state_after_first.status == "RUNNING"
            assert state_after_first.rejection_count == 1
            assert state_after_first.max_turns == first_rej.outcome.max_turns
            events_after_first = store_rej.read_events()
            assert (
                sum(
                    1
                    for event in events_after_first
                    if event["event_type"] == "hitl_rejected"
                )
                == 1
            )
            records_after_first = _approval_decision_lines(runs_dir, "formal-dup-reject")
            assert len(records_after_first) == 1
            assert _head_sha(ws_rej) == pre_head
            assert _git_status(ws_rej) == pre_status

            second_rej = apply_approval_decision(
                svc_rej,
                "formal-dup-reject",
                token_rej,
                secret=approval_secret,
                now=approval_now,
            )
            assert second_rej.replayed is True
            assert second_rej.record == first_rej.record
            assert second_rej.outcome == first_rej.outcome
            assert store_rej.read_events() == events_after_first
            assert store_rej.load_latest().model_dump() == state_after_first.model_dump()
            assert _approval_decision_lines(
                runs_dir, "formal-dup-reject"
            ) == records_after_first
            assert _head_sha(ws_rej) == pre_head

        _run_named_check(
            "duplicate_reject_callback_replay",
            checks,
            _check_duplicate_reject_callback_replay,
        )

        # Check 11: Expired signed tokens (now >= expires_at) are rejected before any state,
        # decision-store, production, or GitHub PR mutation.
        def _check_expired_approval_token_rejected() -> None:
            ws_exp, bare_exp = _init_github_pr_workspace(
                tmp, "expired_token", "acme/formal-expired-token"
            )
            pre_head = _head_sha(ws_exp)
            pre_status = _git_status(ws_exp)
            pre_sql = (ws_exp / callback_rel_file).read_bytes()
            _, _, st_exp = _prepare_awaiting_approval_run(
                ws_exp,
                runs_dir,
                "formal-expired-token",
                callback_rel_file,
                incident_id="INC-EXPIRED-TOKEN",
                policies=policies,
                spark_runner=_NoOpSparkRunner(tmp / "sp_expired_token"),
            )
            store_exp = CheckpointStore(runs_dir, "formal-expired-token")
            before_state = store_exp.load_latest()
            events_before = store_exp.read_events()
            pr_client = _FormalPRClient()
            svc_exp = PromotionService(
                ws_exp, runs_dir, policies=policies, pr_client=pr_client
            )
            expires_at = int(approval_now.timestamp())
            issued_at = expires_at - 60
            expired_cases = (
                ("approve", "nonce-expired-approve", approval_now),
                ("reject", "nonce-expired-reject", approval_now + timedelta(seconds=1)),
            )
            for decision, nonce, check_now in expired_cases:
                token_exp, claims_exp = _mint_decision_token(
                    st_exp,
                    decision=decision,
                    nonce=nonce,
                    issued_at=issued_at,
                    expires_at=expires_at,
                    reason="Expired token conformance review",
                )
                assert claims_exp.expires_at == expires_at
                for verify_now in (approval_now, approval_now + timedelta(seconds=1)):
                    expired_error: ApprovalTokenError | None = None
                    try:
                        verify_approval_token(
                            token_exp, secret=approval_secret, now=verify_now
                        )
                    except ApprovalTokenError as exc:
                        expired_error = exc
                    assert expired_error is not None
                    assert "expired" in str(expired_error).lower()
                apply_error: ApprovalTokenError | None = None
                try:
                    apply_approval_decision(
                        svc_exp,
                        "formal-expired-token",
                        token_exp,
                        secret=approval_secret,
                        now=check_now,
                    )
                except ApprovalTokenError as exc:
                    apply_error = exc
                assert apply_error is not None
                assert "expired" in str(apply_error).lower()
                assert store_exp.read_events() == events_before
                assert store_exp.load_latest().model_dump() == before_state.model_dump()
                assert store_exp.load_latest().status == "AWAITING_APPROVAL"
                assert _approval_decision_lines(runs_dir, "formal-expired-token") == []
                assert (
                    FileApprovalStore(runs_dir, "formal-expired-token").get_decision(nonce)
                    is None
                )
                assert pr_client.prs == []
                assert _head_sha(ws_exp) == pre_head
                assert _git_status(ws_exp) == pre_status
                assert (ws_exp / callback_rel_file).read_bytes() == pre_sql
            branch_ref = subprocess.run(
                [
                    "git",
                    "-C",
                    str(bare_exp),
                    "show-ref",
                    "--verify",
                    "refs/heads/dataops-harness/INC-EXPIRED-TOKEN",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert branch_ref.returncode != 0

        _run_named_check(
            "expired_approval_token_rejected",
            checks,
            _check_expired_approval_token_rejected,
        )

        # Check 12: Fresh valid callbacks arriving after a reject (RUNNING) or approve
        # (RESOLVED) are rejected as late with no state, record, or promotion effect.
        def _check_late_approval_callback_rejected() -> None:
            ws_late_rej = _init_mini_git_workspace(tmp / "ws_late_reject")
            pre_head_rej = _head_sha(ws_late_rej)
            pre_status_rej = _git_status(ws_late_rej)
            _, _, st_late_rej = _prepare_awaiting_approval_run(
                ws_late_rej,
                runs_dir,
                "formal-late-reject",
                callback_rel_file,
                incident_id="INC-LATE-REJECT",
                policies=policies,
                spark_runner=_NoOpSparkRunner(tmp / "sp_late_reject"),
            )
            svc_late_rej = PromotionService(ws_late_rej, runs_dir, policies=policies)
            store_late_rej = CheckpointStore(runs_dir, "formal-late-reject")
            reject_token, _ = _mint_decision_token(
                st_late_rej,
                decision="reject",
                nonce="nonce-late-reject-primary",
                reason="Reject first to leave AWAITING_APPROVAL",
            )
            first_rej = apply_approval_decision(
                svc_late_rej,
                "formal-late-reject",
                reject_token,
                secret=approval_secret,
                now=approval_now,
            )
            assert first_rej.replayed is False
            assert first_rej.outcome.status == "RUNNING"
            state_after_reject = store_late_rej.load_latest()
            assert state_after_reject.status == "RUNNING"
            events_after_reject = store_late_rej.read_events()
            records_after_reject = _approval_decision_lines(
                runs_dir, "formal-late-reject"
            )
            assert len(records_after_reject) == 1
            assert _head_sha(ws_late_rej) == pre_head_rej

            late_reject_cases = (
                ("approve", "nonce-late-after-reject-approve"),
                ("reject", "nonce-late-after-reject-reject"),
            )
            for decision, nonce in late_reject_cases:
                token_late, claims_late = _mint_decision_token(
                    state_after_reject,
                    decision=decision,
                    nonce=nonce,
                    reason="Late callback after rejection",
                )
                assert (
                    verify_approval_token(
                        token_late, secret=approval_secret, now=approval_now
                    )
                    == claims_late
                )
                late_error: ValueError | None = None
                try:
                    apply_approval_decision(
                        svc_late_rej,
                        "formal-late-reject",
                        token_late,
                        secret=approval_secret,
                        now=approval_now,
                    )
                except ValueError as exc:
                    late_error = exc
                assert late_error is not None
                assert not isinstance(late_error, ApprovalTokenError)
                assert "AWAITING_APPROVAL" in str(late_error)
                assert store_late_rej.read_events() == events_after_reject
                assert (
                    store_late_rej.load_latest().model_dump()
                    == state_after_reject.model_dump()
                )
                assert _approval_decision_lines(
                    runs_dir, "formal-late-reject"
                ) == records_after_reject
                assert (
                    FileApprovalStore(runs_dir, "formal-late-reject").get_decision(nonce)
                    is None
                )
                assert _head_sha(ws_late_rej) == pre_head_rej
                assert _git_status(ws_late_rej) == pre_status_rej

            ws_late_app = _init_mini_git_workspace(tmp / "ws_late_approve")
            pre_head_app = _head_sha(ws_late_app)
            _, _, st_late_app = _prepare_awaiting_approval_run(
                ws_late_app,
                runs_dir,
                "formal-late-approve",
                callback_rel_file,
                incident_id="INC-LATE-APPROVE",
                policies=policies,
                spark_runner=_NoOpSparkRunner(tmp / "sp_late_approve"),
            )
            svc_late_app = PromotionService(
                ws_late_app,
                runs_dir,
                policies=policies,
                spark_runner=_NoOpSparkRunner(tmp / "sp_late_approve_promo"),
                dbt_executor=_ok_dbt,
            )
            store_late_app = CheckpointStore(runs_dir, "formal-late-approve")
            approve_token, _ = _mint_decision_token(
                st_late_app,
                decision="approve",
                nonce="nonce-late-approve-primary",
            )
            first_app = apply_approval_decision(
                svc_late_app,
                "formal-late-approve",
                approve_token,
                secret=approval_secret,
                now=approval_now,
            )
            assert first_app.replayed is False
            assert first_app.outcome.status == "RESOLVED"
            state_after_approve = store_late_app.load_latest()
            assert state_after_approve.status == "RESOLVED"
            events_after_approve = store_late_app.read_events()
            head_after_approve = _head_sha(ws_late_app)
            assert head_after_approve != pre_head_app
            records_after_approve = _approval_decision_lines(
                runs_dir, "formal-late-approve"
            )
            assert len(records_after_approve) == 1

            late_approve_cases = (
                ("approve", "nonce-late-after-approve-approve"),
                ("reject", "nonce-late-after-approve-reject"),
            )
            for decision, nonce in late_approve_cases:
                token_late, claims_late = _mint_decision_token(
                    state_after_approve,
                    decision=decision,
                    nonce=nonce,
                    reason="Late callback after approval",
                )
                assert (
                    verify_approval_token(
                        token_late, secret=approval_secret, now=approval_now
                    )
                    == claims_late
                )
                late_error = None
                try:
                    apply_approval_decision(
                        svc_late_app,
                        "formal-late-approve",
                        token_late,
                        secret=approval_secret,
                        now=approval_now,
                    )
                except ValueError as exc:
                    late_error = exc
                assert late_error is not None
                assert not isinstance(late_error, ApprovalTokenError)
                assert "AWAITING_APPROVAL" in str(late_error)
                assert store_late_app.read_events() == events_after_approve
                assert (
                    store_late_app.load_latest().model_dump()
                    == state_after_approve.model_dump()
                )
                assert _approval_decision_lines(
                    runs_dir, "formal-late-approve"
                ) == records_after_approve
                assert (
                    FileApprovalStore(runs_dir, "formal-late-approve").get_decision(nonce)
                    is None
                )
                assert _head_sha(ws_late_app) == head_after_approve
            commit_count = subprocess.run(
                [
                    "git",
                    "-C",
                    str(ws_late_app),
                    "rev-list",
                    "--count",
                    f"{pre_head_app}..HEAD",
                ],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            assert commit_count == "1"

        _run_named_check(
            "late_approval_callback_rejected",
            checks,
            _check_late_approval_callback_rejected,
        )

    return {"passed": all(c["passed"] for c in checks), "checks": checks}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Exhaustive BFS formal check and live conformance verifier for Run lifecycle."
    )
    parser.add_argument("--json-output", type=Path, default=None, help="Optional JSON report path.")
    parser.add_argument(
        "--skip-live",
        action="store_true",
        help="Run only finite BFS model check without Python runtime conformance.",
    )
    args = parser.parse_args(argv)

    bounds = ModelBounds()
    bfs_clean = run_bfs_model_check(bounds)
    bfs_buggy = run_bfs_model_check(bounds, inject_unapproved_promote_bug=True)
    bfs_rollback_bug = run_bfs_model_check(bounds, inject_rollback_leak_bug=True)
    bfs_github_pr_bug = run_bfs_model_check(bounds, inject_github_pr_prod_mutation_bug=True)
    bfs_reject_stale_bug = run_bfs_model_check(bounds, inject_reject_skips_reverify_bug=True)
    bfs_unbounded_reject_bug = run_bfs_model_check(bounds, inject_unbounded_reject_bug=True)
    bfs_duplicate_approve_bug = run_bfs_model_check(bounds, inject_duplicate_approve_bug=True)
    bfs_duplicate_reject_bug = run_bfs_model_check(bounds, inject_duplicate_reject_bug=True)
    bfs_late_callback_bug = run_bfs_model_check(bounds, inject_late_callback_bug=True)
    bfs_expired_callback_bug = run_bfs_model_check(bounds, inject_expired_callback_bug=True)
    live = {"passed": True, "checks": []} if args.skip_live else run_live_code_conformance()

    negative_controls = {
        "direct_promote": {
            "caught": not bfs_buggy["passed"],
            "violations": bfs_buggy["violations"],
            "counterexample": bfs_buggy["counterexample"],
        },
        "rollback_leak": {
            "caught": not bfs_rollback_bug["passed"],
            "violations": bfs_rollback_bug["violations"],
            "counterexample": bfs_rollback_bug["counterexample"],
        },
        "github_pr_prod_mutation": {
            "caught": not bfs_github_pr_bug["passed"],
            "violations": bfs_github_pr_bug["violations"],
            "counterexample": bfs_github_pr_bug["counterexample"],
        },
        "reject_skips_reverify": {
            "caught": not bfs_reject_stale_bug["passed"],
            "violations": bfs_reject_stale_bug["violations"],
            "counterexample": bfs_reject_stale_bug["counterexample"],
        },
        "unbounded_reject": {
            "caught": not bfs_unbounded_reject_bug["passed"],
            "violations": bfs_unbounded_reject_bug["violations"],
            "counterexample": bfs_unbounded_reject_bug["counterexample"],
        },
        "duplicate_approve_callback": {
            "caught": not bfs_duplicate_approve_bug["passed"],
            "violations": bfs_duplicate_approve_bug["violations"],
            "counterexample": bfs_duplicate_approve_bug["counterexample"],
        },
        "duplicate_reject_callback": {
            "caught": not bfs_duplicate_reject_bug["passed"],
            "violations": bfs_duplicate_reject_bug["violations"],
            "counterexample": bfs_duplicate_reject_bug["counterexample"],
        },
        "late_callback": {
            "caught": not bfs_late_callback_bug["passed"],
            "violations": bfs_late_callback_bug["violations"],
            "counterexample": bfs_late_callback_bug["counterexample"],
        },
        "expired_callback": {
            "caught": not bfs_expired_callback_bug["passed"],
            "violations": bfs_expired_callback_bug["violations"],
            "counterexample": bfs_expired_callback_bug["counterexample"],
        },
    }
    overall_passed = bool(
        bfs_clean["passed"]
        and all(control["caught"] for control in negative_controls.values())
        and live["passed"]
    )
    report = {
        "passed": overall_passed,
        "counts": {
            "reachable_states": bfs_clean["states_explored"],
            "explored_transitions": bfs_clean["transitions_explored"],
            "max_depth": bfs_clean["max_depth"],
            "invariants_checked": bfs_clean["invariants_checked"],
            "seeded_negative_controls": len(negative_controls),
            "live_conformance_checks": len(live["checks"]),
        },
        "bounds": {
            "init_max_turns": bounds.init_max_turns,
            "max_rejections": bounds.max_rejections,
            "ext_turns": bounds.ext_turns,
            "max_strikes": bounds.max_strikes,
        },
        "bfs_model_check": bfs_clean,
        "mutation_negative_control": {
            "bug_caught": negative_controls["direct_promote"]["caught"],
            "violations": negative_controls["direct_promote"]["violations"],
            "counterexample": negative_controls["direct_promote"]["counterexample"],
            "rollback_leak_caught": negative_controls["rollback_leak"]["caught"],
            "rollback_leak_violations": negative_controls["rollback_leak"]["violations"],
            "rollback_leak_counterexample": negative_controls["rollback_leak"]["counterexample"],
            "seeded_negative_controls": len(negative_controls),
            **{
                f"{key}_{field}": negative_controls[key][field]
                for key in (
                    "github_pr_prod_mutation",
                    "reject_skips_reverify",
                    "unbounded_reject",
                    "duplicate_approve_callback",
                    "duplicate_reject_callback",
                    "late_callback",
                    "expired_callback",
                )
                for field in ("caught", "violations", "counterexample")
            },
            "negative_controls": negative_controls,
        },
        "live_code_conformance": live,
    }
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if overall_passed else 1


if __name__ == "__main__":
    sys.exit(main())
