--------------------------- MODULE RunLifecycle ---------------------------
EXTENDS Naturals

CONSTANTS
    InitMaxTurns,     \* Initial per-Run turn budget (scaled bound: 2; prod default: 20)
    MaxRejections,    \* HiTL rejection ceiling (policies.yaml: 2)
    ExtTurns,         \* Turn extension per rejection (scaled bound: 2; prod default: 8)
    MaxStrikes        \* Anti-thrash strike ceiling (policies.yaml: 2)

VARIABLES
    status,                 \* One of RunStatus states
    resolution_mode,        \* "fix" | "diagnosis_only"
    promotion_strategy,     \* "local_replay" | "github_pr" (fixed for the Run)
    turn,                   \* Current turn counter
    max_turns,              \* Effective turn budget ceiling
    rejection_count,        \* HiTL rejection counter (0..MaxRejections)
    thrash_strikes,         \* Anti-thrash cumulative strike counter (persists across clean steps)
    shadow_green,           \* TRUE iff latest ShadowOverlay verification passed
    approval_packet_ready,  \* TRUE iff ApprovalPacket is recorded in AWAITING_APPROVAL
    prod_mutated,           \* TRUE iff PromotionService mutated production workspace/storage
    pr_promoted             \* TRUE iff GitHub PR Promotion delivered an incident branch/PR

vars == <<status, resolution_mode, promotion_strategy, turn, max_turns,
          rejection_count, thrash_strikes, shadow_green, approval_packet_ready,
          prod_mutated, pr_promoted>>

RunStatuses == {
    "RUNNING",
    "AWAITING_APPROVAL",
    "RESOLVED",
    "DIAGNOSED",
    "ABORTED_THRASH",
    "ABORTED_BUDGET",
    "FAILED_ERROR"
}

\* Note: {"RESOLVED", "DIAGNOSED", "ABORTED_THRASH", "FAILED_ERROR"} are strictly absorbing;
\* ABORTED_BUDGET permits out-of-band operator resume only when explicit extra_turns > 0.
TerminalStatuses == {
    "RESOLVED",
    "DIAGNOSED",
    "ABORTED_THRASH",
    "ABORTED_BUDGET",
    "FAILED_ERROR"
}

TypeOK ==
    /\ status \in RunStatuses
    /\ resolution_mode \in {"fix", "diagnosis_only"}
    /\ promotion_strategy \in {"local_replay", "github_pr"}
    /\ turn \in 0..(InitMaxTurns + MaxRejections * ExtTurns + 1)
    /\ max_turns \in InitMaxTurns..(InitMaxTurns + MaxRejections * ExtTurns)
    /\ rejection_count \in 0..MaxRejections
    /\ thrash_strikes \in 0..MaxStrikes
    /\ shadow_green \in BOOLEAN
    /\ approval_packet_ready \in BOOLEAN
    /\ prod_mutated \in BOOLEAN
    /\ pr_promoted \in BOOLEAN

Init ==
    /\ status = "RUNNING"
    /\ resolution_mode \in {"fix", "diagnosis_only"}
    /\ promotion_strategy \in {"local_replay", "github_pr"}
    /\ turn = 0
    /\ max_turns = InitMaxTurns
    /\ rejection_count = 0
    /\ thrash_strikes = 0
    /\ shadow_green = FALSE
    /\ approval_packet_ready = FALSE
    /\ prod_mutated = FALSE
    /\ pr_promoted = FALSE

ToolStepClean ==
    /\ status = "RUNNING"
    /\ turn < max_turns
    /\ turn' = turn + 1
    /\ shadow_green' = FALSE
    /\ approval_packet_ready' = FALSE
    /\ UNCHANGED <<status, resolution_mode, promotion_strategy, max_turns,
                   rejection_count, thrash_strikes, prod_mutated, pr_promoted>>

ToolStepThrashStrike ==
    /\ status = "RUNNING"
    /\ turn < max_turns
    /\ thrash_strikes + 1 < MaxStrikes
    /\ turn' = turn + 1
    /\ thrash_strikes' = thrash_strikes + 1
    /\ shadow_green' = FALSE
    /\ approval_packet_ready' = FALSE
    /\ UNCHANGED <<status, resolution_mode, promotion_strategy, max_turns,
                   rejection_count, prod_mutated, pr_promoted>>

AntiThrashAbort ==
    /\ status = "RUNNING"
    /\ turn < max_turns
    /\ thrash_strikes + 1 >= MaxStrikes
    /\ turn' = turn + 1
    /\ thrash_strikes' = thrash_strikes + 1
    /\ status' = "ABORTED_THRASH"
    /\ UNCHANGED <<resolution_mode, promotion_strategy, max_turns, rejection_count,
                   shadow_green, approval_packet_ready, prod_mutated, pr_promoted>>

BudgetAbort ==
    /\ status = "RUNNING"
    /\ turn >= max_turns
    /\ status' = "ABORTED_BUDGET"
    /\ UNCHANGED <<resolution_mode, promotion_strategy, turn, max_turns,
                   rejection_count, thrash_strikes, shadow_green,
                   approval_packet_ready, prod_mutated, pr_promoted>>

CostOrWallClockBudgetAbort ==
    /\ status = "RUNNING"
    /\ turn < max_turns
    /\ turn' = turn + 1
    /\ status' = "ABORTED_BUDGET"
    /\ UNCHANGED <<resolution_mode, promotion_strategy, max_turns, rejection_count,
                   thrash_strikes, shadow_green, approval_packet_ready,
                   prod_mutated, pr_promoted>>

UnexpectedErrorAbort ==
    /\ status = "RUNNING"
    /\ status' = "FAILED_ERROR"
    /\ UNCHANGED <<resolution_mode, promotion_strategy, turn, max_turns,
                   rejection_count, thrash_strikes, shadow_green,
                   approval_packet_ready, prod_mutated, pr_promoted>>

StopDiagnosisOnly ==
    /\ status = "RUNNING"
    /\ turn < max_turns
    /\ resolution_mode = "diagnosis_only"
    /\ turn' = turn + 1
    /\ status' = "DIAGNOSED"
    /\ UNCHANGED <<resolution_mode, promotion_strategy, max_turns, rejection_count,
                   thrash_strikes, shadow_green, approval_packet_ready,
                   prod_mutated, pr_promoted>>

StopFixShadowFail ==
    /\ status = "RUNNING"
    /\ turn < max_turns
    /\ resolution_mode = "fix"
    /\ turn' = turn + 1
    /\ shadow_green' = FALSE
    /\ approval_packet_ready' = FALSE
    /\ UNCHANGED <<status, resolution_mode, promotion_strategy, max_turns,
                   rejection_count, thrash_strikes, prod_mutated, pr_promoted>>

StopFixShadowPass ==
    /\ status = "RUNNING"
    /\ turn < max_turns
    /\ resolution_mode = "fix"
    /\ turn' = turn + 1
    /\ shadow_green' = TRUE
    /\ approval_packet_ready' = TRUE
    /\ status' = "AWAITING_APPROVAL"
    /\ UNCHANGED <<resolution_mode, promotion_strategy, max_turns, rejection_count,
                   thrash_strikes, prod_mutated, pr_promoted>>

CrashResumeCheckpoint ==
    /\ status \in {"RUNNING", "AWAITING_APPROVAL"}
    /\ UNCHANGED vars

\* Closed-loop rejection: clears the verified shadow state so the reviewer's fix must pass
\* StopFixShadowPass again before any HiTLApprove* action becomes enabled.
HiTLReject ==
    /\ status = "AWAITING_APPROVAL"
    /\ resolution_mode = "fix"
    /\ rejection_count < MaxRejections
    /\ rejection_count' = rejection_count + 1
    /\ max_turns' = max_turns + ExtTurns
    /\ shadow_green' = FALSE
    /\ approval_packet_ready' = FALSE
    /\ status' = "RUNNING"
    /\ UNCHANGED <<resolution_mode, promotion_strategy, turn, thrash_strikes,
                   prod_mutated, pr_promoted>>

\* local_replay Promotion: applies the diff to the production checkout and commits.
HiTLApproveLocalPromote ==
    /\ status = "AWAITING_APPROVAL"
    /\ promotion_strategy = "local_replay"
    /\ resolution_mode = "fix"
    /\ shadow_green = TRUE
    /\ approval_packet_ready = TRUE
    /\ prod_mutated' = TRUE
    /\ pr_promoted' = FALSE
    /\ status' = "RESOLVED"
    /\ UNCHANGED <<resolution_mode, promotion_strategy, turn, max_turns,
                   rejection_count, thrash_strikes, shadow_green, approval_packet_ready>>

\* local_replay Promotion failed post-commit replay and rolled back atomically.
HiTLApproveLocalRollback ==
    /\ status = "AWAITING_APPROVAL"
    /\ promotion_strategy = "local_replay"
    /\ resolution_mode = "fix"
    /\ shadow_green = TRUE
    /\ approval_packet_ready = TRUE
    /\ prod_mutated' = FALSE
    /\ pr_promoted' = FALSE
    /\ status' = "AWAITING_APPROVAL"
    /\ UNCHANGED <<resolution_mode, promotion_strategy, turn, max_turns,
                   rejection_count, thrash_strikes, shadow_green, approval_packet_ready>>

\* github_pr Promotion: pushes an incident branch and opens or updates a PR without touching
\* the production checkout.
HiTLApprovePRPromote ==
    /\ status = "AWAITING_APPROVAL"
    /\ promotion_strategy = "github_pr"
    /\ resolution_mode = "fix"
    /\ shadow_green = TRUE
    /\ approval_packet_ready = TRUE
    /\ pr_promoted' = TRUE
    /\ prod_mutated' = FALSE
    /\ status' = "RESOLVED"
    /\ UNCHANGED <<resolution_mode, promotion_strategy, turn, max_turns,
                   rejection_count, thrash_strikes, shadow_green, approval_packet_ready>>

\* github_pr Promotion failed (push or PR API outage) and preserved AWAITING_APPROVAL.
HiTLApprovePRFailure ==
    /\ status = "AWAITING_APPROVAL"
    /\ promotion_strategy = "github_pr"
    /\ resolution_mode = "fix"
    /\ shadow_green = TRUE
    /\ approval_packet_ready = TRUE
    /\ pr_promoted' = FALSE
    /\ prod_mutated' = FALSE
    /\ status' = "AWAITING_APPROVAL"
    /\ UNCHANGED <<resolution_mode, promotion_strategy, turn, max_turns,
                   rejection_count, thrash_strikes, shadow_green, approval_packet_ready>>

TerminalStutter ==
    /\ status \in TerminalStatuses
    /\ UNCHANGED vars

Next ==
    \/ ToolStepClean
    \/ ToolStepThrashStrike
    \/ AntiThrashAbort
    \/ BudgetAbort
    \/ CostOrWallClockBudgetAbort
    \/ UnexpectedErrorAbort
    \/ StopDiagnosisOnly
    \/ StopFixShadowFail
    \/ StopFixShadowPass
    \/ CrashResumeCheckpoint
    \/ HiTLReject
    \/ HiTLApproveLocalPromote
    \/ HiTLApproveLocalRollback
    \/ HiTLApprovePRPromote
    \/ HiTLApprovePRFailure
    \/ TerminalStutter

Spec == Init /\ [][Next]_vars

\* Core Safety Invariants
\* Local replay is the only Promotion strategy allowed to mutate the production checkout.
NoUnapprovedProdMutation ==
    prod_mutated => (status = "RESOLVED" /\ promotion_strategy = "local_replay")

GitHubPRNeverMutatesLocalProd ==
    (promotion_strategy = "github_pr") => ~prod_mutated

PromotionRequiresGreenShadow ==
    (status = "RESOLVED" \/ pr_promoted) =>
        (shadow_green /\ approval_packet_ready /\ resolution_mode = "fix")

AwaitingApprovalRequiresGreenShadow ==
    (status = "AWAITING_APPROVAL") => (shadow_green /\ approval_packet_ready /\ resolution_mode = "fix")

\* A rejected Run returns to RUNNING with its verified shadow state cleared, so a stale green
\* packet can never be promoted without a fresh StopFixShadowPass.
RejectionRequiresReverification ==
    (status = "RUNNING" /\ rejection_count > 0) => ~(shadow_green /\ approval_packet_ready)

DiagnosisOnlyNeverPromotes ==
    (resolution_mode = "diagnosis_only") =>
        (~prod_mutated /\ ~pr_promoted /\ status /= "AWAITING_APPROVAL" /\ status /= "RESOLVED")

BoundedRejections ==
    rejection_count <= MaxRejections

TurnBudgetBounded ==
    /\ max_turns <= InitMaxTurns + MaxRejections * ExtTurns
    /\ (status = "RUNNING" => turn <= max_turns)

=============================================================================
