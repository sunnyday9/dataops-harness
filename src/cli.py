from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from src.adapters.approval_http import ApprovalDaemonApp, serve_approval_daemon
from src.adapters.feishu_approval import FeishuConfig
from src.adapters.github_pr import redact_url_credentials
from src.core.approval_decisions import apply_approval_decision
from src.core.approval_tokens import approval_secret_from_env
from src.core.context import CheckpointStore
from src.core.loop import HarnessLoop
from src.core.promotion import PromotionService
from src.core.runner import (
    RunLaunchRequest,
    commit_resume_runtime_overrides,
    reconstruct_loop_for_resume,
    resolve_resume_promotion_context,
    run_cli_request,
    write_rca_report_artifact,
)
from src.core.telemetry import JsonlTraceExporter

LoopFactory = Callable[[Path, Path], HarnessLoop]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dataops-harness",
        description=(
            "CLI for running DataOps-Harness troubleshooting Runs, inspecting checkpoints, "
            "and executing HiTL resume approvals/rejections."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run",
        help="Discover repository metadata, ingest failure alerts, and execute a Run.",
    )
    run_parser.add_argument("--workspace", type=Path, default=Path("."))
    run_parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    run_parser.add_argument("--provider", type=str, default=None)
    run_parser.add_argument(
        "--role",
        choices=["de", "da", "sre"],
        default="de",
    )
    run_parser.add_argument(
        "--mode",
        choices=["fix", "diagnosis_only"],
        default=None,
    )
    run_parser.add_argument(
        "--alert",
        action="append",
        default=[],
        help="Failure alert text or path to OpenLineage/dbt run_results JSON/JSONL file.",
    )
    run_parser.add_argument(
        "--openlineage",
        action="append",
        type=Path,
        default=[],
        help="Path to an OpenLineage JSON/JSONL event file or directory.",
    )
    run_parser.add_argument(
        "--dbt-run-results",
        type=Path,
        default=None,
        help="Path to dbt target/run_results.json.",
    )
    run_parser.add_argument(
        "--dbt-manifest",
        type=Path,
        default=None,
        help="Path to dbt target/manifest.json.",
    )
    run_parser.add_argument("--asset", type=str, default=None)
    run_parser.add_argument("--run-id", type=str, default=None)
    run_parser.add_argument("--max-turns", type=int, default=20)
    run_parser.add_argument("--user-id", type=str, default="cli-user")
    run_parser.add_argument("--models-config", type=Path, default=None)
    run_parser.add_argument("--policies-config", type=Path, default=None)
    run_parser.add_argument("--skills-dir", type=Path, default=None)
    run_parser.add_argument("--replay-script", type=Path, default=None)
    run_parser.add_argument("--allow-manifestless-fix", action="store_true")

    status_parser = subparsers.add_parser("status", help="Show latest checkpoint status of a Run.")
    status_parser.add_argument("run_id", help="Run identifier.")
    status_parser.add_argument("--runs-dir", type=Path, default=Path("runs"))

    resume_parser = subparsers.add_parser(
        "resume", help="Approve (promote) or reject (re-run) a Run awaiting approval."
    )
    resume_parser.add_argument("run_id", help="Run identifier.")
    resume_parser.add_argument("--workspace", type=Path, default=None)
    resume_parser.add_argument("--runs-dir", type=Path, default=Path("runs"))

    action_group = resume_parser.add_mutually_exclusive_group(required=True)
    action_group.add_argument(
        "--approve",
        action="store_true",
        help="Promote approved shadow fix into sandbox git and production lakehouse.",
    )
    action_group.add_argument(
        "--reject",
        action="store_true",
        help="Reject proposed fix, inject feedback, and grant turn extension.",
    )
    resume_parser.add_argument(
        "--reason",
        type=str,
        default="",
        help="Rejection feedback reason (required with --reject).",
    )
    resume_parser.add_argument("--provider", type=str, default=None)
    resume_parser.add_argument("--models-config", type=Path, default=None)
    resume_parser.add_argument("--policies-config", type=Path, default=None)
    resume_parser.add_argument("--skills-dir", type=Path, default=None)
    resume_parser.add_argument("--replay-script", type=Path, default=None)
    resume_parser.add_argument(
        "--no-execute",
        action="store_true",
        help="Record rejection metadata without reconstructing and resuming the loop.",
    )

    decision_parser = subparsers.add_parser(
        "decision",
        help="Apply a signed approval decision token to a Run awaiting approval.",
    )
    decision_parser.add_argument("run_id", help="Run identifier.")
    decision_parser.add_argument(
        "--token",
        required=True,
        help="Signed approval decision token.",
    )
    decision_parser.add_argument("--workspace", type=Path, default=None)
    decision_parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    decision_parser.add_argument("--policies-config", type=Path, default=None)

    serve_parser = subparsers.add_parser(
        "serve",
        help="Run the HTTP approval daemon with health check and signed callback endpoints.",
    )
    serve_parser.add_argument("--host", type=str, default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8787)
    serve_parser.add_argument("--workspace", type=Path, default=None)
    serve_parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    serve_parser.add_argument("--policies-config", type=Path, default=None)
    return parser


def main(
    argv: list[str] | None = None,
    *,
    loop_factory: LoopFactory | None = None,
) -> int:
    """Entrypoint for `dataops-harness` run, status, and HiTL resume CLI operations."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "run":
            request = RunLaunchRequest(
                workspace=args.workspace,
                runs_dir=args.runs_dir,
                provider=args.provider,
                role=args.role,
                resolution_mode=args.mode,
                models_config=args.models_config,
                policies_config=args.policies_config,
                skills_dir=args.skills_dir,
                replay_script_path=args.replay_script,
                allow_manifestless_fix=args.allow_manifestless_fix,
                max_turns=args.max_turns,
                alerts=args.alert,
                openlineage_paths=args.openlineage,
                dbt_run_results_path=args.dbt_run_results,
                dbt_manifest_path=args.dbt_manifest,
                asset=args.asset,
                user_id=args.user_id,
                run_id=args.run_id,
            )
            summary = run_cli_request(request)
            print(summary.model_dump_json(indent=2))
            return 0

        if args.command == "serve":
            secret = approval_secret_from_env()
            feishu_config = FeishuConfig.from_env_optional()
            app = ApprovalDaemonApp(
                runs_dir=args.runs_dir,
                secret=secret,
                workspace=args.workspace,
                policies_config=args.policies_config,
                feishu_config=feishu_config,
            )
            serve_approval_daemon(app, host=args.host, port=args.port)
            return 0

        if args.command == "status":
            store = CheckpointStore(args.runs_dir, args.run_id)
            state = store.load_latest()
            trace_path = JsonlTraceExporter(args.runs_dir, state.run_id).traces_path
            rca_path = args.runs_dir.resolve() / state.run_id / "rca_report.json"
            payload = {
                "run_id": state.run_id,
                "status": state.status,
                "turn": state.turn,
                "max_turns": state.max_turns,
                "rejection_count": state.rejection_count,
                "patched_files": state.patched_files,
                "has_approval_packet": "approval_packet" in state.metadata,
                "trace_path": str(trace_path) if trace_path.is_file() else None,
                "rca_report_path": str(rca_path) if rca_path.is_file() else None,
            }
            print(json.dumps(payload, indent=2, ensure_ascii=False))
            return 0

        if args.command == "decision":
            secret = approval_secret_from_env()
            resolved_ws, policies, resume_project, resume_lineage = (
                resolve_resume_promotion_context(
                    args.workspace,
                    args.policies_config,
                    args.runs_dir,
                    args.run_id,
                )
            )
            service = PromotionService(
                resolved_ws,
                args.runs_dir,
                policies=policies,
                project=resume_project,
                lineage_adapter=resume_lineage,
            )
            result = apply_approval_decision(
                service,
                args.run_id,
                args.token,
                secret=secret,
            )
            print(result.model_dump_json(indent=2))
            return 0

        if args.command == "resume":
            resolved_ws, policies, resume_project, resume_lineage = resolve_resume_promotion_context(
                args.workspace,
                args.policies_config,
                args.runs_dir,
                args.run_id,
            )
            service = PromotionService(
                resolved_ws,
                args.runs_dir,
                policies=policies,
                project=resume_project,
                lineage_adapter=resume_lineage,
            )
            if args.approve:
                result = service.approve(args.run_id)
                print(result.model_dump_json(indent=2))
                return 0

            if not args.reason.strip():
                raise ValueError("--reason must be provided with --reject.")

            pre_reject_turn = CheckpointStore(args.runs_dir, args.run_id).load_latest().turn
            if loop_factory is not None:
                loop: HarnessLoop | None = loop_factory(resolved_ws, args.runs_dir)
            elif args.no_execute:
                loop = None
            else:
                loop = reconstruct_loop_for_resume(
                    args.run_id,
                    workspace=args.workspace,
                    runs_dir=args.runs_dir,
                    provider=args.provider,
                    models_config=args.models_config,
                    policies_config=args.policies_config,
                    skills_dir=args.skills_dir,
                    replay_script_path=args.replay_script,
                )
            updated = service.reject(args.run_id, args.reason, loop=loop)
            if not args.no_execute:
                commit_resume_runtime_overrides(
                    args.runs_dir,
                    args.run_id,
                    replay_script_path=args.replay_script,
                    pre_reject_turn=pre_reject_turn,
                    provider=args.provider,
                    policies_config=args.policies_config,
                )
            rca_path = write_rca_report_artifact(args.runs_dir, updated)
            trace_path = JsonlTraceExporter(args.runs_dir, updated.run_id).traces_path
            out_payload: dict[str, object] = {
                "run_id": updated.run_id,
                "status": updated.status,
                "turn": updated.turn,
                "max_turns": updated.max_turns,
                "rejection_count": updated.rejection_count,
                "patched_files": list(updated.patched_files),
                "has_approval_packet": "approval_packet" in updated.metadata,
                "trace_path": str(trace_path),
            }
            if rca_path is not None:
                out_payload["rca_report_path"] = str(rca_path)
            print(json.dumps(out_payload, indent=2, ensure_ascii=False))
            return 0
    except (
        FileNotFoundError,
        ValueError,
        TypeError,
        RuntimeError,
        KeyError,
        IndexError,
        OSError,
        subprocess.SubprocessError,
    ) as exc:
        print(f"Error: {redact_url_credentials(str(exc))}", file=sys.stderr)
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
