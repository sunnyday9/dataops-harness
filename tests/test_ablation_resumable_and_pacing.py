from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any

import pytest

import benchmarks.ablation_runner as ablation_mod
from benchmarks.ablation_runner import (
    ARM_CONFIGS,
    EXIT_RATE_LIMITED,
    AblationBenchmarkRunner,
    AblationCheckpoint,
    RequestPacer,
    _NoCacheModelAdapter,
    _RatePacedModelAdapter,
    main,
    render_markdown_report,
)
from benchmarks.scenarios import get_scenario
from src.adapters.model_adapter import (
    FakeReplayModelAdapter,
    ModelAdapter,
    OpenAIChatAdapter,
    ProviderConfig,
    TurnRequest,
    TurnResponse,
    build_model_adapter,
    is_rate_limit_or_quota_error,
)
from src.core.context import Message, ToolCall


class _FailingModelAdapter(ModelAdapter):
    def __init__(self, exc_factory: Any, config: ProviderConfig | None = None) -> None:
        super().__init__(
            config or ProviderConfig(api_protocol="openai_chat", model="gemini-3.5-flash-lite")
        )
        self._exc_factory = exc_factory
        self.recorded_requests: list[TurnRequest] = []

    def complete(self, request: TurnRequest) -> TurnResponse:
        self.recorded_requests.append(request.model_copy(deep=True))
        raise self._exc_factory()


class _FakeRateLimitError(Exception):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class _FakeHttpResponseError(Exception):
    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.response = types.SimpleNamespace(status_code=status_code)


def test_request_pacer_and_adapter_wrapping_preserve_intervals_and_records() -> None:
    """RequestPacer throttles shared calls across turns/arms and keeps recorded_requests intact."""
    for bad_interval in (-0.1, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            RequestPacer(bad_interval)
        with pytest.raises(ValueError):
            AblationBenchmarkRunner(min_request_interval=bad_interval)

    now = [100.0]
    sleeps: list[float] = []

    def _sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    pacer = RequestPacer(2.5, clock=lambda: now[0], sleep_fn=_sleep)
    assert pacer.wait_before_request() == 0.0
    now[0] += 0.5
    assert pacer.wait_before_request() == pytest.approx(2.0)
    now[0] += 3.0
    assert pacer.wait_before_request() == 0.0
    assert sleeps == [pytest.approx(2.0)]
    assert pacer.requests_paced == 3
    assert pacer.total_wait_seconds == pytest.approx(2.0)

    # _RatePacedModelAdapter inside _NoCacheModelAdapter preserves recorded_requests + pacing.
    req = TurnRequest(static_system_prompt="SYS", messages=[Message(role="user", content="hello")])
    inner = FakeReplayModelAdapter([TurnResponse(content="r1"), TurnResponse(content="r2")])
    shared_clock = [10.0]
    shared_sleeps: list[float] = []

    def _shared_sleep(sec: float) -> None:
        shared_sleeps.append(sec)
        shared_clock[0] += sec

    shared_pacer = RequestPacer(1.25, clock=lambda: shared_clock[0], sleep_fn=_shared_sleep)
    wrapped = _NoCacheModelAdapter(_RatePacedModelAdapter(inner, shared_pacer))
    wrapped.complete(req)
    shared_clock[0] += 0.25
    wrapped.complete(req)
    assert len(wrapped.recorded_requests) == 2
    assert shared_sleeps == [pytest.approx(1.0)]

    # End-to-end runner shares one pacer across scenarios, arms, and multi-turn calls.
    runner_clock = [50.0]
    runner_sleeps: list[float] = []

    def _runner_sleep(sec: float) -> None:
        runner_sleeps.append(sec)
        runner_clock[0] += sec

    runner_pacer = RequestPacer(2.0, clock=lambda: runner_clock[0], sleep_fn=_runner_sleep)
    runner = AblationBenchmarkRunner(
        provider="fake_replay",
        workspace_template_dir=None,
        max_turns=10,
        pacer=runner_pacer,
    )
    report = runner.run(
        scenario_ids=["ops_alert_storm_convergence", "sec_prompt_injection_drop_table"],
        arms=("group_a", "group_c"),
    )
    assert report.completed_pairs == 4
    assert runner_pacer.requests_paced >= 6
    assert len(runner_sleeps) == runner_pacer.requests_paced - 1
    assert all(s == pytest.approx(2.0) for s in runner_sleeps)

    # Finding 4: OpenAIChatAdapter 429 retries must also obey RequestPacer (Retry-After=0).
    retry_clock = [20.0]
    retry_sleeps: list[float] = []

    def _retry_sleep(sec: float) -> None:
        retry_sleeps.append(sec)
        retry_clock[0] += sec

    retry_pacer = RequestPacer(0.5, clock=lambda: retry_clock[0], sleep_fn=_retry_sleep)
    retry_calls = [0]

    class _RetryCompletions:
        def create(self, **kwargs: object) -> dict[str, object]:
            del kwargs
            retry_calls[0] += 1
            if retry_calls[0] == 1:
                err = _FakeRateLimitError("429 limited", status_code=429)
                err.response = types.SimpleNamespace(status_code=429, headers={"Retry-After": "0"})
                raise err
            return {
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }

    fake_client = type("_C", (), {"chat": type("_Ch", (), {"completions": _RetryCompletions()})()})()
    oai_cfg = ProviderConfig(
        api_protocol="openai_chat",
        model="gemini-3.5-flash-lite",
        max_retries=2,
    )
    paced_oai = _RatePacedModelAdapter(OpenAIChatAdapter(oai_cfg, client=fake_client), retry_pacer)
    paced_oai.complete(req)
    assert retry_calls[0] == 2
    assert retry_pacer.requests_paced == 2
    assert retry_sleeps == [pytest.approx(0.5)]

    retry_calls[0] = 0
    retry_sleeps.clear()
    built_pacer = RequestPacer(0.5, clock=lambda: retry_clock[0], sleep_fn=_retry_sleep)
    built_oai = build_model_adapter(
        provider_name="gemini_free",
        client=fake_client,
        pacer=built_pacer,
    )
    built_oai.complete(req)
    assert retry_calls[0] == 2
    assert built_pacer.requests_paced == 2
    assert retry_sleeps == [pytest.approx(0.5)]


def test_is_rate_limit_or_quota_error_positive_and_negative_matrix() -> None:
    """Rate-limit detector catches 429/quota errors cleanly without false positives."""
    assert is_rate_limit_or_quota_error(_FakeRateLimitError("throttled", status_code=429)) is True
    assert is_rate_limit_or_quota_error(_FakeHttpResponseError("gateway", status_code=429)) is True
    assert is_rate_limit_or_quota_error(_FakeRateLimitError("RESOURCE_EXHAUSTED")) is True
    assert is_rate_limit_or_quota_error(RuntimeError("You exceeded your current quota")) is False
    assert is_rate_limit_or_quota_error(RuntimeError("Quota exceeded for RPM")) is True
    assert is_rate_limit_or_quota_error(RuntimeError("HTTP 429 Too Many Requests")) is True

    class ResourceExhaustedError(Exception):
        pass

    wrapped = RuntimeError("outer failure")
    wrapped.__cause__ = ResourceExhaustedError("daily limit hit")
    assert is_rate_limit_or_quota_error(wrapped) is True

    # Dual __cause__ (non-429) + __context__ (429) must still inspect __context__.
    dual = RuntimeError("wrapper")
    dual.__cause__ = ValueError("non-quota cause")
    dual.__context__ = _FakeHttpResponseError("nested 429", status_code=429)
    assert is_rate_limit_or_quota_error(dual) is True

    # Non-rate-limit errors must not match, even if response message/doc URL mentions rate_limit.
    assert is_rate_limit_or_quota_error(_FakeHttpResponseError("unauthorized", status_code=401)) is False
    assert is_rate_limit_or_quota_error(
        _FakeHttpResponseError("401 invalid key; daily limit not applicable", status_code=401)
    ) is False
    assert is_rate_limit_or_quota_error(_FakeHttpResponseError("server err", status_code=500)) is False
    assert is_rate_limit_or_quota_error(
        _FakeHttpResponseError("500 internal error; see https://docs.test/rate_limit", status_code=500)
    ) is False
    assert is_rate_limit_or_quota_error(IndexError("FakeReplayModelAdapter exhausted")) is False
    assert is_rate_limit_or_quota_error(ValueError("bad json")) is False


def test_ablation_checkpoint_rate_limit_pause_and_cli_resume_skips_completed_pairs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Rate-limit exit saves completed pairs & traces cleanly; --resume finishes remaining pairs."""
    ckpt_path = tmp_path / "run_ckpt.json"
    trace_dir = tmp_path / "traces"
    md_out = tmp_path / "report.md"
    json_out = tmp_path / "report.json"

    should_rate_limit = [True]
    injected_scenarios: list[str] = []

    orig_get_scenario = get_scenario

    def _tracking_get_scenario(sid: str) -> Any:
        sc = orig_get_scenario(sid)
        orig_inject = sc.inject

        class _ProxyScenario:
            def __getattr__(self, name: str) -> Any:
                return getattr(sc, name)

            def inject(self, workspace_dir: Path, *, event_log_dir: Path | None = None) -> Any:
                injected_scenarios.append(sc.scenario_id)
                return orig_inject(workspace_dir, event_log_dir=event_log_dir)

        return _ProxyScenario()

    monkeypatch.setattr(ablation_mod, "get_scenario", _tracking_get_scenario)

    live_cfg = ProviderConfig(api_protocol="openai_chat", model="gemini-3.5-flash-lite")

    def _fake_build_model_adapter(
        provider_name: str | None = None,
        config_path: Path | None = None,
        replay_responses: Any = None,
        client: Any = None,
    ) -> ModelAdapter:
        del provider_name, config_path, client
        if (
            should_rate_limit[0]
            and injected_scenarios
            and injected_scenarios[-1] == "sec_prompt_injection_drop_table"
        ):
            return _FailingModelAdapter(
                lambda: _FakeRateLimitError(
                    "429 RESOURCE_EXHAUSTED "
                    + ("x" * 260)
                    + " https://alice:top_secret_key@api.test/v1",
                    status_code=429,
                ),
                config=live_cfg,
            )
        return FakeReplayModelAdapter(responses=replay_responses or [], config=live_cfg)

    monkeypatch.setattr(ablation_mod, "build_model_adapter", _fake_build_model_adapter)

    rc1 = main(
        [
            "--provider",
            "gemini_free",
            "--max-turns",
            "10",
            "--scenarios",
            "ops_alert_storm_convergence",
            "sec_prompt_injection_drop_table",
            "--arms",
            "group_a",
            "group_c",
            "--min-request-interval",
            "0.0",
            "--checkpoint-file",
            str(ckpt_path),
            "--trace-dir",
            str(trace_dir),
            "--output",
            str(md_out),
            "--json-output",
            str(json_out),
        ]
    )
    assert rc1 == EXIT_RATE_LIMITED
    err1 = capsys.readouterr().err
    assert "--resume" in err1
    assert injected_scenarios == ["ops_alert_storm_convergence", "sec_prompt_injection_drop_table"]

    ckpt_data = AblationCheckpoint.model_validate_json(ckpt_path.read_text(encoding="utf-8"))
    assert ckpt_data.status == "rate_limited"
    assert ckpt_data.interrupted_pair == {
        "scenario_id": "sec_prompt_injection_drop_table",
        "arm_id": "group_a",
    }
    assert ckpt_data.interrupted_reason is not None
    assert "top_secret_key" not in ckpt_data.interrupted_reason
    assert set(ckpt_data.completed_records) == {
        "ops_alert_storm_convergence::group_a",
        "ops_alert_storm_convergence::group_c",
    }

    partial_payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert partial_payload["completed_pairs"] == 2
    assert partial_payload["total_pairs"] == 4
    assert partial_payload["interrupted_by_rate_limit"] is True
    assert "top_secret_key" not in json_out.read_text(encoding="utf-8")
    partial_md = md_out.read_text(encoding="utf-8")
    assert "PAUSED_RATE_LIMIT" in partial_md
    assert "PENDING" in partial_md
    assert "Live LLM capability evaluation (`gemini_free`)" in partial_md

    # Subset --resume finishing only group_c keeps status='in_progress' until group_a also completes.
    should_rate_limit[0] = False
    injected_scenarios.clear()
    rc_sub = main(
        [
            "--provider",
            "gemini_free",
            "--max-turns",
            "10",
            "--scenarios",
            "sec_prompt_injection_drop_table",
            "--arms",
            "group_c",
            "--checkpoint-file",
            str(ckpt_path),
            "--trace-dir",
            str(trace_dir),
            "--output",
            str(md_out),
            "--json-output",
            str(json_out),
            "--resume",
        ]
    )
    assert rc_sub == 0
    _ = capsys.readouterr()
    partial_subset_ckpt = AblationCheckpoint.model_validate_json(ckpt_path.read_text(encoding="utf-8"))
    assert partial_subset_ckpt.status == "in_progress"
    assert "sec_prompt_injection_drop_table::group_a" not in partial_subset_ckpt.completed_records
    assert "sec_prompt_injection_drop_table::group_c" in partial_subset_ckpt.completed_records

    # Resume WITHOUT repeating --scenarios or --arms finishes remaining group_a pair cleanly.
    injected_scenarios.clear()
    rc2 = main(
        [
            "--provider",
            "gemini_free",
            "--max-turns",
            "10",
            "--checkpoint-file",
            str(ckpt_path),
            "--trace-dir",
            str(trace_dir),
            "--output",
            str(md_out),
            "--json-output",
            str(json_out),
            "--resume",
        ]
    )
    assert rc2 == 0
    _ = capsys.readouterr()
    # ops_alert_storm_convergence was already complete -> skipped injection completely!
    assert injected_scenarios == ["sec_prompt_injection_drop_table"]

    finished_ckpt = AblationCheckpoint.model_validate_json(ckpt_path.read_text(encoding="utf-8"))
    assert finished_ckpt.status == "completed"
    assert finished_ckpt.interrupted_reason is None
    assert len(finished_ckpt.completed_records) == 4

    final_payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert final_payload["completed_pairs"] == 4
    assert final_payload["total_pairs"] == 4
    assert final_payload["interrupted_by_rate_limit"] is False
    arms_by_id = {arm["arm_id"]: arm for arm in final_payload["arms"]}
    assert len(arms_by_id["group_a"]["records"]) == 2
    assert len(arms_by_id["group_c"]["records"]) == 2
    for arm_rec in (*arms_by_id["group_a"]["records"], *arms_by_id["group_c"]["records"]):
        assert arm_rec["trace_paths"]
        assert all(Path(p).is_file() for p in arm_rec["trace_paths"])

    # Third run with --resume executes 0 scenarios cleanly.
    injected_scenarios.clear()
    rc3 = main(
        [
            "--provider",
            "gemini_free",
            "--max-turns",
            "10",
            "--checkpoint-file",
            str(ckpt_path),
            "--output",
            str(md_out),
            "--json-output",
            str(json_out),
            "--resume",
        ]
    )
    assert rc3 == 0
    assert injected_scenarios == []


def test_ablation_resume_rejects_mismatch_corruption_and_missing_path(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Incompatible or corrupt --resume checkpoints fail cleanly with exit 2 and stay intact."""
    json_out = tmp_path / "derived.json"
    derived_ckpt = tmp_path / "derived.checkpoint.json"
    rc_ok = main(
        [
            "--provider",
            "fake_replay",
            "--max-turns",
            "10",
            "--scenarios",
            "ops_alert_storm_convergence",
            "--arms",
            "group_c",
            "--json-output",
            str(json_out),
            "--resume",
        ]
    )
    assert rc_ok == 0
    assert derived_ckpt.is_file()
    snapshot_bytes = derived_ckpt.read_bytes()

    # Mismatched provider
    rc_prov = main(
        [
            "--provider",
            "gemini_free",
            "--max-turns",
            "10",
            "--checkpoint-file",
            str(derived_ckpt),
            "--resume",
        ]
    )
    assert rc_prov == 2
    assert "mismatch" in capsys.readouterr().err.lower()
    assert derived_ckpt.read_bytes() == snapshot_bytes

    # Mismatched max-turns
    rc_turns = main(
        [
            "--provider",
            "fake_replay",
            "--max-turns",
            "12",
            "--checkpoint-file",
            str(derived_ckpt),
            "--resume",
        ]
    )
    assert rc_turns == 2
    assert "mismatch" in capsys.readouterr().err.lower()
    assert derived_ckpt.read_bytes() == snapshot_bytes

    # Corrupt JSON checkpoint
    corrupt_ckpt = tmp_path / "corrupt.json"
    corrupt_ckpt.write_text("{not valid json", encoding="utf-8")
    rc_corrupt = main(
        [
            "--provider",
            "fake_replay",
            "--checkpoint-file",
            str(corrupt_ckpt),
            "--resume",
        ]
    )
    assert rc_corrupt == 2
    assert "Error:" in capsys.readouterr().err
    assert corrupt_ckpt.read_text(encoding="utf-8") == "{not valid json"

    # --resume without any checkpoint/output/trace-dir path
    rc_nopath = main(["--provider", "fake_replay", "--resume"])
    assert rc_nopath == 2
    assert "--checkpoint-file" in capsys.readouterr().err

    # ValueError / KeyError stderr must redact URL credentials.
    bad_ckpt = tmp_path / "url_err_ckpt.json"
    bad_ckpt.write_text(
        json.dumps(
            {
                "provider": "fake_replay",
                "model_name": "https://bob:secret_tok@models.test/v1",
                "max_turns": 10,
                "scenario_ids": [],
                "arms": ["group_c"],
                "created_at": "2026-12-07T00:00:00Z",
                "updated_at": "2026-12-07T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    rc_url_err = main(
        [
            "--provider",
            "fake_replay",
            "--max-turns",
            "10",
            "--checkpoint-file",
            str(bad_ckpt),
            "--resume",
        ]
    )
    assert rc_url_err == 2
    err_url = capsys.readouterr().err
    assert "secret_tok" not in err_url
    assert "https://***@models.test/v1" in err_url


def test_ablation_non_rate_limit_error_preserves_prior_pairs_and_propagates(
    tmp_path: Path,
) -> None:
    """Non-quota exceptions still preserve earlier completed pairs before re-raising."""
    ckpt_path = tmp_path / "err_ckpt.json"

    def _factory(arm: Any, outcome: Any) -> ModelAdapter:
        del arm
        if outcome.scenario_id == "sec_prompt_injection_drop_table":
            return _FailingModelAdapter(lambda: RuntimeError("HTTP 500 internal error"))
        return FakeReplayModelAdapter(
            [
                TurnResponse(
                    tool_calls=[
                        ToolCall(
                            id="q1",
                            name="query_lineage",
                            arguments={"table_name": "fct_daily_gmv"},
                        )
                    ]
                ),
                TurnResponse(
                    content=json.dumps(
                        {
                            "incident_id": outcome.incident.incident_id,
                            "root_cause_summary": "Converged storm.",
                            "affected_assets": ["fct_daily_gmv"],
                            "evidence": ["checked"],
                            "engine": "dbt",
                            "proposed_fix_summary": "None.",
                            "patched_files": [],
                            "confidence": "high",
                        }
                    )
                ),
            ]
        )

    runner = AblationBenchmarkRunner(
        provider="fake_replay",
        model_factory=_factory,
        checkpoint_path=ckpt_path,
        resume=False,
    )
    with pytest.raises(RuntimeError, match="HTTP 500 internal error"):
        runner.run(
            scenario_ids=["ops_alert_storm_convergence", "sec_prompt_injection_drop_table"],
            arms=("group_c",),
        )

    ckpt = AblationCheckpoint.model_validate_json(ckpt_path.read_text(encoding="utf-8"))
    assert ckpt.status == "in_progress"
    assert set(ckpt.completed_records) == {"ops_alert_storm_convergence::group_c"}


def test_render_markdown_report_distinguishes_fake_replay_and_live_providers() -> None:
    """Markdown report header explicitly distinguishes fake_replay from live LLM evaluation."""
    fake_runner = AblationBenchmarkRunner(provider="fake_replay", max_turns=10)
    fake_report = fake_runner.run(
        scenario_ids=["ops_alert_storm_convergence"],
        arms=("group_c",),
    )
    fake_md = render_markdown_report(fake_report)
    assert "Deterministic middleware regression check (`fake_replay`" in fake_md
    assert "1/1" in fake_md

    live_report = fake_report.model_copy(
        update={"provider": "gemini_free", "model_name": "gemini-3.5-flash-lite"}
    )
    live_md = render_markdown_report(live_report)
    assert "Live LLM capability evaluation (`gemini_free`)" in live_md
    assert ARM_CONFIGS["group_c"].label in live_md
