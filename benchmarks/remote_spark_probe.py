from __future__ import annotations

import argparse
import json
import time
from typing import Any

from src.adapters.remote_spark import (
    FakeRemoteSparkBackend,
    FakeRemoteSparkScenario,
    RemoteSparkJobRequest,
    RemoteSparkJobState,
)

DEFAULT_CYCLES = 100
THRESHOLD_SECONDS = 2.0


def run_probe(
    *,
    cycles: int = DEFAULT_CYCLES,
    threshold_seconds: float = THRESHOLD_SECONDS,
) -> dict[str, Any]:
    """Time `cycles` fake submit+poll cycles, excluding setup and teardown cleanup."""
    if cycles < 1:
        raise ValueError("cycles must be >= 1.")
    fake = FakeRemoteSparkBackend(
        default_scenario=FakeRemoteSparkScenario(polls_until_terminal=1)
    )
    requests = [
        RemoteSparkJobRequest(
            run_id=f"probe-run-{idx:03d}",
            job_path="spark_jobs/probe.py",
            script_sha256="0" * 64,
            args=["--probe", str(idx)],
            raw_dir="/tmp/remote-spark-probe/raw",
            silver_read_dir="/tmp/remote-spark-probe/prod-silver",
            silver_output_dir=f"/tmp/remote-spark-probe/shadow-{idx:03d}/silver",
            timeout_seconds=30.0,
        )
        for idx in range(cycles)
    ]
    handles = []
    successes = 0
    started = time.perf_counter()
    for request in requests:
        handle = fake.submit(request)
        handles.append(handle)
        status = fake.poll(handle)
        if status.state is RemoteSparkJobState.SUCCEEDED:
            successes += 1
    elapsed_seconds = time.perf_counter() - started
    for handle in handles:
        fake.teardown(handle)
    outstanding_jobs = len(fake.outstanding_jobs)
    passed = (
        successes == cycles
        and elapsed_seconds < threshold_seconds
        and outstanding_jobs == 0
    )
    return {
        "probe": "fake_remote_spark_submit_poll",
        "cycles": cycles,
        "successes": successes,
        "elapsed_seconds": round(elapsed_seconds, 6),
        "threshold_seconds": threshold_seconds,
        "passed": passed,
        "timed_scope": (
            f"{cycles} submit+poll cycles only; "
            "request construction and teardown cleanup excluded"
        ),
        "outstanding_jobs_after_cleanup": outstanding_jobs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the fake RemoteSparkBackend perf probe.")
    parser.add_argument("--cycles", type=int, default=DEFAULT_CYCLES)
    parser.add_argument("--threshold-seconds", type=float, default=THRESHOLD_SECONDS)
    args = parser.parse_args()
    result = run_probe(cycles=args.cycles, threshold_seconds=args.threshold_seconds)
    print(json.dumps(result, sort_keys=True))
    if not result["passed"] or result["outstanding_jobs_after_cleanup"] != 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
