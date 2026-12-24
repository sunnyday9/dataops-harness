from __future__ import annotations

import copy
import csv
import hashlib
import importlib.util
import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_gate_module() -> ModuleType:
    path = REPO_ROOT / "tests" / "kind_kubernetes_spark_e2e.py"
    spec = importlib.util.spec_from_file_location("kind_kubernetes_spark_e2e", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load gate module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def gate() -> ModuleType:
    return _load_gate_module()


def _command(gate: ModuleType, returncode: int = 0, stdout: str = "", stderr: str = ""):
    return gate.CommandResult(returncode=returncode, stdout=stdout, stderr=stderr)


def _write_manifest(tmp_path: Path, documents: list[dict[str, Any]]) -> Path:
    path = tmp_path / "rbac.yaml"
    path.write_text(yaml.safe_dump_all(documents, sort_keys=False), encoding="utf-8")
    return path


def test_validate_rbac_manifest_enforces_namespace_least_privilege(
    gate: ModuleType,
    tmp_path: Path,
) -> None:
    manifest = REPO_ROOT / "deploy" / "k8s" / "spark-rbac.yaml"
    summary = gate.validate_rbac_manifest(manifest)

    assert summary["ok"] is True
    assert summary["namespace"] == "dataops-spark"
    assert summary["namespace_scoped"] is True
    assert summary["cluster_wide_resources"] == 0
    assert summary["service_accounts"] == sorted(gate.EXPECTED_ROLE_RULES)
    assert summary["rules"][gate.CONTROLLER_SERVICE_ACCOUNT]["batch/jobs"] == [
        "create",
        "delete",
        "get",
        "patch",
    ]
    assert summary["rules"][gate.CONTROLLER_SERVICE_ACCOUNT]["core/configmaps"] == [
        "create",
        "delete",
        "get",
        "update",
    ]
    assert summary["rules"][gate.CONTROLLER_SERVICE_ACCOUNT]["rbac.authorization.k8s.io/roles"] == [
        "create",
        "delete",
        "get",
    ]
    assert summary["rules"][gate.RUNNER_SERVICE_ACCOUNT] == {}

    documents = [doc for doc in yaml.safe_load_all(manifest.read_text(encoding="utf-8")) if doc]

    cluster_role = copy.deepcopy(documents)
    cluster_role.append(
        {
            "apiVersion": "rbac.authorization.k8s.io/v1",
            "kind": "ClusterRole",
            "metadata": {"name": "too-broad"},
            "rules": [],
        }
    )
    with pytest.raises((AssertionError, TypeError), match="Cluster-wide RBAC"):
        gate.validate_rbac_manifest(_write_manifest(tmp_path, cluster_role))

    broadened = copy.deepcopy(documents)
    controller_role = next(
        doc
        for doc in broadened
        if doc["kind"] == "Role" and doc["metadata"]["name"] == gate.CONTROLLER_SERVICE_ACCOUNT
    )
    controller_role["rules"][0]["verbs"].append("deletecollection")
    with pytest.raises(AssertionError, match="least-privilege expectation"):
        gate.validate_rbac_manifest(_write_manifest(tmp_path, broadened))

    cross_namespace = copy.deepcopy(documents)
    controller_role = next(
        doc
        for doc in cross_namespace
        if doc["kind"] == "Role" and doc["metadata"]["name"] == gate.CONTROLLER_SERVICE_ACCOUNT
    )
    controller_role["metadata"]["namespace"] = "default"
    with pytest.raises(AssertionError, match="not scoped to namespace"):
        gate.validate_rbac_manifest(_write_manifest(tmp_path, cross_namespace))

    automounted = copy.deepcopy(documents)
    controller_sa = next(
        doc
        for doc in automounted
        if doc["kind"] == "ServiceAccount"
        and doc["metadata"]["name"] == gate.CONTROLLER_SERVICE_ACCOUNT
    )
    controller_sa["automountServiceAccountToken"] = True
    with pytest.raises(AssertionError, match="must not automount"):
        gate.validate_rbac_manifest(_write_manifest(tmp_path, automounted))


def test_apply_source_configmap_preserves_exact_crlf_bytes(
    gate: ModuleType,
    tmp_path: Path,
) -> None:
    fixture_dir = tmp_path / "fixture"
    fixture_dir.mkdir()
    files = {
        "sales.csv": b"region,amount_cents\r\nnorth,100\r\n",
        "spark_smoke.py": b"print('crlf')\r\n",
    }
    for name, raw in files.items():
        (fixture_dir / name).write_bytes(raw)

    class _CapturingKubectl:
        def __init__(self) -> None:
            self.input_text: str | None = None

        def run(
            self,
            *args: str,
            input_text: str | None = None,
            timeout: float = 60.0,
            check: bool = True,
        ) -> Any:
            del args, timeout, check
            self.input_text = input_text
            return _command(gate, returncode=0)

    kubectl = _CapturingKubectl()
    summary = gate.apply_source_configmap(kubectl, fixture_dir)

    assert kubectl.input_text is not None
    manifest = json.loads(kubectl.input_text)
    for name, raw in files.items():
        assert manifest["data"][name].encode("utf-8") == raw
        assert summary["sha256"][name] == hashlib.sha256(raw).hexdigest()


def test_verify_image_preloaded_on_nodes_requires_exact_image_on_every_node(
    gate: ModuleType,
) -> None:
    calls: list[list[str]] = []

    def fake_exec(argv, input_text, timeout):  # type: ignore[no-untyped-def]
        del input_text, timeout
        calls.append(list(argv))
        if argv[:3] == ["kind", "get", "nodes"]:
            return _command(gate, stdout="node-a\nnode-b\n")
        if argv == ["docker", "exec", "node-a", "crictl", "images", "-o", "json"]:
            return _command(
                gate,
                stdout=json.dumps(
                    {"images": [{"repoTags": ["docker.io/library/dataops-harness:0.3.3"]}]}
                ),
            )
        if argv == ["docker", "exec", "node-b", "crictl", "images", "-o", "json"]:
            return _command(gate, returncode=1, stderr="crictl unavailable")
        if argv == ["docker", "exec", "node-b", "ctr", "-n", "k8s.io", "images", "ls", "-q"]:
            return _command(gate, stdout="docker.io/library/dataops-harness:0.3.3\n")
        raise AssertionError(f"Unexpected command: {argv!r}")

    nodes = gate.resolve_kind_nodes("gate-cluster", exec_fn=fake_exec)
    summary = gate.verify_image_preloaded_on_nodes(
        nodes,
        "dataops-harness:0.3.3",
        exec_fn=fake_exec,
    )

    assert nodes == ["node-a", "node-b"]
    assert summary["ok"] is True
    assert summary["nodes"]["node-a"]["source"] == "crictl"
    assert summary["nodes"]["node-b"]["source"] == "ctr"

    def missing_exec(argv, input_text, timeout):  # type: ignore[no-untyped-def]
        del input_text, timeout
        if argv[:4] == ["docker", "exec", "node-a", "crictl"]:
            return _command(gate, stdout=json.dumps({"images": []}))
        return _command(gate, returncode=1, stderr="missing")

    with pytest.raises(RuntimeError, match="not preloaded"):
        gate.verify_image_preloaded_on_nodes(
            ["node-a"],
            "dataops-harness:0.3.3",
            exec_fn=missing_exec,
        )
    assert gate.normalize_image_reference("dataops-harness:0.3.3") == (
        "docker.io/library/dataops-harness:0.3.3"
    )
    assert gate.normalize_image_reference("docker.io/library/dataops-harness:0.3.3") == (
        "docker.io/library/dataops-harness:0.3.3"
    )
    assert calls


def test_latency_measurements_enforce_target_and_hard_limit(gate: ModuleType) -> None:
    fast = gate.validate_latency_measurement("fast", 12.5)
    assert fast["seconds"] == 12.5
    assert fast["target_met"] is True
    assert fast["hard_limit_met"] is True

    slow = gate.validate_latency_measurement("slow", 45.0)
    assert slow["target_met"] is False
    assert slow["hard_limit_met"] is True

    assert gate.validate_latency_measurement("boundary", 60.0)["target_met"] is False
    with pytest.raises(AssertionError, match="hard limit"):
        gate.validate_latency_measurement("too slow", 60.01)
    for invalid in (None, True, "10"):
        with pytest.raises(TypeError, match="measured duration"):
            gate.validate_latency_measurement("invalid", invalid)
    for invalid in (-1.0, float("nan"), float("inf")):
        with pytest.raises(AssertionError, match="finite and non-negative"):
            gate.validate_latency_measurement("invalid", invalid)


def test_sanitization_redacts_tokens_and_secret_values(gate: ModuleType) -> None:
    text = (
        "Authorization: Bearer abcdefghijklmnop\n"
        "access_token=supersecret123\n"
        "password: hunter2\n"
        "mode=success\n"
    )
    sanitized = gate.sanitize_text(text)
    assert "abcdefghijklmnop" not in sanitized
    assert "supersecret123" not in sanitized
    assert "hunter2" not in sanitized
    assert "mode=success" in sanitized

    structured = gate.sanitize_json(
        {
            "access_token": "token-value",
            "nested": {"message": "Bearer zyxwvutsrqponmlk"},
        }
    )
    assert structured["access_token"] == "[REDACTED]"
    assert "zyxwvutsrqponmlk" not in structured["nested"]["message"]

    with pytest.raises(AssertionError, match="credential leaked"):
        gate.assert_no_secret_in_value({"note": "runtime-secret-value"}, ["runtime-secret-value"])
    gate.assert_no_secret_in_value(
        {"access_token": "runtime-secret-value"},
        ["runtime-secret-value"],
    )


def _fake_rbac_auth_exec(gate: ModuleType, *, flip: str | None = None):
    allowed = {
        (gate.CONTROLLER_SERVICE_ACCOUNT, "create", "jobs", gate.DEFAULT_NAMESPACE),
        (gate.CONTROLLER_SERVICE_ACCOUNT, "get", "jobs", gate.DEFAULT_NAMESPACE),
        (gate.CONTROLLER_SERVICE_ACCOUNT, "patch", "jobs", gate.DEFAULT_NAMESPACE),
        (gate.CONTROLLER_SERVICE_ACCOUNT, "delete", "jobs", gate.DEFAULT_NAMESPACE),
        (gate.CONTROLLER_SERVICE_ACCOUNT, "get", "pods", gate.DEFAULT_NAMESPACE),
        (gate.CONTROLLER_SERVICE_ACCOUNT, "list", "pods", gate.DEFAULT_NAMESPACE),
        (gate.CONTROLLER_SERVICE_ACCOUNT, "delete", "pods", gate.DEFAULT_NAMESPACE),
        (gate.CONTROLLER_SERVICE_ACCOUNT, "get", "pods/log", gate.DEFAULT_NAMESPACE),
        (gate.CONTROLLER_SERVICE_ACCOUNT, "create", "configmaps", gate.DEFAULT_NAMESPACE),
        (gate.CONTROLLER_SERVICE_ACCOUNT, "get", "configmaps", gate.DEFAULT_NAMESPACE),
        (gate.CONTROLLER_SERVICE_ACCOUNT, "update", "configmaps", gate.DEFAULT_NAMESPACE),
        (gate.CONTROLLER_SERVICE_ACCOUNT, "delete", "configmaps", gate.DEFAULT_NAMESPACE),
        (gate.CONTROLLER_SERVICE_ACCOUNT, "create", "roles", gate.DEFAULT_NAMESPACE),
        (gate.CONTROLLER_SERVICE_ACCOUNT, "get", "roles", gate.DEFAULT_NAMESPACE),
        (gate.CONTROLLER_SERVICE_ACCOUNT, "delete", "roles", gate.DEFAULT_NAMESPACE),
        (gate.CONTROLLER_SERVICE_ACCOUNT, "create", "rolebindings", gate.DEFAULT_NAMESPACE),
        (gate.CONTROLLER_SERVICE_ACCOUNT, "get", "rolebindings", gate.DEFAULT_NAMESPACE),
        (gate.CONTROLLER_SERVICE_ACCOUNT, "delete", "rolebindings", gate.DEFAULT_NAMESPACE),
    }

    def exec_fn(argv, input_text, timeout):  # type: ignore[no-untyped-def]
        del input_text, timeout
        index = argv.index("can-i")
        verb, resource = argv[index + 1], argv[index + 2]
        namespace = argv[argv.index("--namespace") + 1]
        if "--as" in argv:
            identity = argv[argv.index("--as") + 1]
            account = identity.rsplit(":", 1)[-1]
            result = (account, verb, resource, namespace) in allowed
            if flip == f"{account}:{verb}:{resource}:{namespace}":
                result = not result
        else:
            result = (
                verb == "create"
                and resource in {"jobs", "configmaps", "roles", "rolebindings"}
                and namespace == gate.DEFAULT_NAMESPACE
            )
            if flip == "controller-create-jobs":
                result = not result
        return _command(gate, stdout="yes\n" if result else "no\n")

    return exec_fn


def test_rbac_authorization_and_effective_controller_permissions(gate: ModuleType) -> None:
    admin = gate.KubectlClient(
        context="kind-test",
        exec_fn=_fake_rbac_auth_exec(gate),
    )
    summary = gate.verify_rbac_auth(admin, namespace=gate.DEFAULT_NAMESPACE)
    assert summary["ok"] is True
    assert all(record["passed"] for record in summary["checks"])
    assert any(
        record["resource"] == "pods/exec" and record["actual"] is False
        for record in summary["checks"]
    )

    controller = gate.KubectlClient(
        context="kind-test",
        exec_fn=_fake_rbac_auth_exec(gate, flip="controller-create-jobs"),
    )
    with pytest.raises(AssertionError, match="effective permissions failed"):
        gate.verify_effective_controller_permissions(
            controller,
            namespace=gate.DEFAULT_NAMESPACE,
        )
    passing_controller = gate.KubectlClient(
        context="kind-test",
        exec_fn=_fake_rbac_auth_exec(gate),
    )
    assert (
        gate.verify_effective_controller_permissions(
            passing_controller,
            namespace=gate.DEFAULT_NAMESPACE,
        )["ok"]
        is True
    )

    denied = gate.KubectlClient(
        context="kind-test",
        exec_fn=lambda argv, input_text, timeout: _command(gate, stdout="no\n"),
    )
    with pytest.raises(AssertionError, match="RBAC authorization checks failed"):
        gate.verify_rbac_auth(denied, namespace=gate.DEFAULT_NAMESPACE)


def test_build_controller_kubeconfig_drops_admin_credentials(
    gate: ModuleType,
    tmp_path: Path,
) -> None:
    view = {
        "apiVersion": "v1",
        "kind": "Config",
        "clusters": [
            {
                "name": "kind-test",
                "cluster": {
                    "server": "https://127.0.0.1:6443",
                    "certificate-authority-data": "Y2E=",
                    "proxy-url": "https://should-not-be-copied",
                },
            }
        ],
        "contexts": [
            {
                "name": "kind-test",
                "context": {"cluster": "kind-test", "user": "admin"},
            }
        ],
        "users": [{"name": "admin", "user": {"token": "admin-secret-token"}}],
        "current-context": "kind-test",
    }

    def exec_fn(argv, input_text, timeout):  # type: ignore[no-untyped-def]
        del input_text, timeout
        if "create" in argv and "token" in argv:
            return _command(gate, stdout="controller-token\n")
        if "config" in argv and "view" in argv:
            return _command(gate, stdout=json.dumps(view))
        raise AssertionError(f"Unexpected command: {argv!r}")

    admin = gate.KubectlClient(context="kind-test", exec_fn=exec_fn)
    destination = tmp_path / "controller.kubeconfig"
    gate.build_controller_kubeconfig(
        admin,
        namespace=gate.DEFAULT_NAMESPACE,
        destination=destination,
    )

    restricted = json.loads(destination.read_text(encoding="utf-8"))
    assert restricted["users"] == [
        {
            "name": "dataops-harness-spark-controller-token",
            "user": {"token": "controller-token"},
        }
    ]
    assert "admin-secret-token" not in destination.read_text(encoding="utf-8")
    assert restricted["clusters"][0]["cluster"] == {
        "server": "https://127.0.0.1:6443",
        "certificate-authority-data": "Y2E=",
    }
    assert restricted["contexts"][0]["context"] == {
        "cluster": "kind-test",
        "user": "dataops-harness-spark-controller-token",
    }


def test_expected_spark_workload_and_metrics_match_fixture(gate: ModuleType) -> None:
    fixture = REPO_ROOT / "deploy" / "k8s" / "kind" / "kubernetes-spark-fixture"
    rows = list(csv.DictReader((fixture / "sales.csv").read_text(encoding="utf-8").splitlines()))
    regions: dict[str, dict[str, int]] = {}
    for row in rows:
        region = row["region"]
        item = regions.setdefault(region, {"sale_count": 0, "total_amount_cents": 0})
        item["sale_count"] += 1
        item["total_amount_cents"] += int(row["amount_cents"])

    assert len(rows) == 8
    assert regions == gate.EXPECTED_REGIONS
    assert sum(item["total_amount_cents"] for item in regions.values()) == 15850

    metrics = gate.expected_spark_metrics("success")
    metrics["spark_version"] = "3.5.3"
    gate.validate_spark_metrics(metrics, mode="success")
    raw = json.dumps(metrics, indent=2, sort_keys=True) + "\n"
    gate.validate_exact_raw_metrics(raw, metrics, mode="success")
    invalid = dict(metrics)
    invalid["total_amount_cents"] = 1
    with pytest.raises(AssertionError, match="total_amount_cents"):
        gate.validate_spark_metrics(invalid, mode="success")

    source = (fixture / "spark_smoke.py").read_text(encoding="utf-8")
    assert 'spark.read.option("header", "true")' in source
    assert "GROUP BY region" in source
    assert '.write.mode("overwrite").parquet' in source
    assert gate.SPARK_ACTION in source

    success_logs = "\n".join(gate.expected_log_markers("success")) + "\n"
    assert gate.assert_log_markers(success_logs, mode="success") == gate.expected_log_markers(
        "success"
    )
    with pytest.raises(AssertionError, match="missing Spark markers"):
        gate.assert_log_markers("short log\n", mode="success")

    cancel_logs = "\n".join(gate.expected_log_markers("cancel")) + "\n"
    gate.assert_log_markers(cancel_logs, mode="cancel")
    with pytest.raises(AssertionError, match="unexpectedly completed"):
        gate.assert_log_markers(cancel_logs + "KUBERNETES_SPARK_OK job=x\n", mode="cancel")


def test_lifecycle_metrics_exact_requires_original_bytes(
    gate: ModuleType,
    tmp_path: Path,
) -> None:
    raw = '{"rows_written": 1}\r\n'
    metrics_path = tmp_path / "job.metrics.json"
    metrics_path.write_bytes(raw.encode("utf-8"))
    gate.assert_lifecycle_metrics_exact(metrics_path, raw, scenario="success")

    metrics_path.write_bytes(json.dumps(json.loads(raw), indent=2).encode("utf-8"))
    with pytest.raises(AssertionError, match="not the exact Spark metrics bytes"):
        gate.assert_lifecycle_metrics_exact(metrics_path, raw, scenario="success")

    with pytest.raises(AssertionError, match="is missing"):
        gate.assert_lifecycle_metrics_exact(
            tmp_path / "missing.metrics.json",
            raw,
            scenario="timeout",
        )


def _valid_measurement(gate: ModuleType, seconds: float) -> dict[str, Any]:
    return gate.validate_latency_measurement("test", seconds)


def _valid_evidence(gate: ModuleType) -> dict[str, Any]:
    scenarios: dict[str, Any] = {}
    expected = {
        "success": ("succeeded", "success", False, False),
        "explicit_cancel": ("cancelled", "cancel", False, True),
        "timeout": ("timed_out", "timeout", True, True),
    }
    digest = "a" * 64
    for name, (state, mode, timed_out, cancelled) in expected.items():
        job_name = f"job-{name}"
        capture_order = (
            ["fetch_logs", "fetch_metrics", "teardown"]
            if name == "success"
            else ["cancel", "fetch_logs", "fetch_metrics", "teardown"]
        )
        scenario: dict[str, Any] = {
            "scenario": name,
            "run_id": f"run-{name}",
            "job_name": job_name,
            "handle": {"job_name": job_name},
            "status": {"state": state},
            "timed_out": timed_out,
            "cancelled": cancelled,
            "failure_reasons": [] if name == "success" else ["expected failure"],
            "idempotent_resubmit_verified": True,
            "submit_to_running": _valid_measurement(gate, 12.0),
            "cleanup_to_absent": _valid_measurement(gate, 8.0),
            "timestamps": {
                "submit_started": "2026-12-18T00:00:00.000Z",
                "pod_running_observed": "2026-12-18T00:00:05.000Z",
                "cleanup_requested": "2026-12-18T00:00:10.000Z",
                "cleanup_confirmed_absent": "2026-12-18T00:00:18.000Z",
                **({"cancel_requested": "2026-12-18T00:00:10.000Z"} if cancelled else {}),
            },
            "pre_cancel": (
                None
                if name == "success"
                else {
                    "pod_running": True,
                    "holding_marker": f"KIND_SPARK_HOLDING mode={mode}",
                    "holding_log_observed": True,
                    "log_tail": "KIND_SPARK_HOLDING\n",
                }
            ),
            "cleanup_verified": {
                "job_absent": True,
                "pods_absent": True,
                "metrics_configmap_absent": True,
            },
            "namespace_cleanup_check": {
                "job_absent": True,
                "pods_absent": True,
                "metrics_configmap_absent": True,
                "pod_names": [],
            },
            "metrics": {
                "expected_validated": True,
                "exact_raw_validated": True,
                "raw_path": f"artifacts/{name}/{job_name}.spark_metrics.json",
                "structured_path": f"artifacts/{name}/{job_name}.metrics.json",
                "sha256": {"raw": digest, "structured": digest},
                "spark_version": "3.5.3",
                "total_amount_cents": 15850,
                "mode": mode,
            },
            "logs": {
                "markers_validated": True,
                "path": f"artifacts/{name}/{job_name}.log",
                "sha256": digest,
                "markers": gate.expected_log_markers(mode),
                "redacted": False,
            },
            "capture_order": capture_order,
            "lifecycle_evidence_path": f"artifacts/{name}/{job_name}.json",
        }
        if name == "explicit_cancel":
            scenario["cancellations_path"] = "artifacts/explicit_cancel/cancellations.json"
        scenarios[name] = scenario

    return {
        "schema": "dataops.kubernetes-spark.kind-gate.v1",
        "status": "passed",
        "started_at": "2026-12-18T00:00:00.000Z",
        "finished_at": "2026-12-18T00:03:00.000Z",
        "duration_seconds": 180.0,
        "namespace": gate.DEFAULT_NAMESPACE,
        "image_preloaded": {
            "ok": True,
            "image": gate.DEFAULT_IMAGE,
            "nodes": {"node-a": {"preloaded": True, "source": "crictl"}},
        },
        "rbac": {
            "ok": True,
            "namespace": gate.DEFAULT_NAMESPACE,
            "namespace_scoped": True,
            "cluster_wide_resources": 0,
            "service_accounts": sorted(gate.EXPECTED_ROLE_RULES),
            "sha256": digest,
            "checks": [{"passed": True}],
            "effective_controller": [{"passed": True}],
        },
        "namespace_clean": {
            "ok": True,
            "counts": {
                "jobs": 0,
                "pods": 0,
                "configmaps": 0,
                "roles": 0,
                "rolebindings": 0,
            },
        },
        "scenarios": scenarios,
        "baseline": {
            "success": {
                "submit_to_running_seconds": 12.0,
                "cleanup_to_absent_seconds": 8.0,
            },
            "explicit_cancel": {
                "submit_to_running_seconds": 12.0,
                "cleanup_to_absent_seconds": 8.0,
            },
            "timeout": {
                "submit_to_running_seconds": 12.0,
                "cleanup_to_absent_seconds": 8.0,
            },
        },
    }


def test_validate_live_gate_evidence_accepts_complete_proof_and_fails_closed(
    gate: ModuleType,
) -> None:
    evidence = _valid_evidence(gate)
    gate.validate_live_gate_evidence(evidence)

    def missing_timeout_scenario(candidate: dict[str, Any]) -> None:
        del candidate["scenarios"]["timeout"]

    def unverified_cleanup(candidate: dict[str, Any]) -> None:
        candidate["scenarios"]["success"]["cleanup_verified"]["pods_absent"] = False

    def missing_cancel_order(candidate: dict[str, Any]) -> None:
        candidate["scenarios"]["explicit_cancel"]["capture_order"] = ["cancel", "teardown"]

    def inconsistent_target_met(candidate: dict[str, Any]) -> None:
        candidate["scenarios"]["success"]["submit_to_running"]["target_met"] = False

    def wrong_workload_totals(candidate: dict[str, Any]) -> None:
        candidate["scenarios"]["timeout"]["metrics"]["total_amount_cents"] = 1

    def missing_baseline(candidate: dict[str, Any]) -> None:
        del candidate["baseline"]["timeout"]

    def stale_log_markers(candidate: dict[str, Any]) -> None:
        candidate["scenarios"]["success"]["logs"]["markers"] = []

    def out_of_order_timestamps(candidate: dict[str, Any]) -> None:
        candidate["scenarios"]["success"]["timestamps"]["cleanup_requested"] = (
            "2026-12-18T00:00:01.000Z"
        )

    mutations: list[Callable[[dict[str, Any]], None]] = [
        missing_timeout_scenario,
        unverified_cleanup,
        missing_cancel_order,
        inconsistent_target_met,
        wrong_workload_totals,
        missing_baseline,
        stale_log_markers,
        out_of_order_timestamps,
    ]
    for mutate in mutations:
        candidate = copy.deepcopy(evidence)
        mutate(candidate)
        with pytest.raises((AssertionError, TypeError)):
            gate.validate_live_gate_evidence(candidate)


def test_gate_text_artifact_writer_preserves_exact_bytes(
    gate: ModuleType,
    tmp_path: Path,
) -> None:
    root = tmp_path / "artifacts"
    path = root / "logs" / "job.log"
    text = "line one\r\nline two\n"

    record = gate._write_text_artifact(root, path, text, exact=True)

    assert path.read_bytes() == text.encode("utf-8")
    assert record["sha256"] == hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_assert_no_remote_spark_resources_ignores_only_static_controller_rbac(
    gate: ModuleType,
) -> None:
    def _kubectl(items_by_resource: dict[str, list[dict[str, Any]]]) -> Any:
        class _Client:
            def run(self, *args: str, timeout: float = 30.0) -> Any:
                del timeout
                return _command(gate, stdout=json.dumps({"items": items_by_resource[args[1]]}))

        return _Client()

    static_meta = {
        "name": gate.CONTROLLER_SERVICE_ACCOUNT,
        "labels": {
            gate.NAME_LABEL: "dataops-harness",
            gate.COMPONENT_LABEL: "remote-spark",
        },
    }
    clean = gate.assert_no_remote_spark_resources(
        _kubectl(
            {
                "jobs": [],
                "pods": [],
                "configmaps": [],
                "roles": [{"metadata": static_meta}],
                "rolebindings": [{"metadata": static_meta}],
            }
        ),
        namespace=gate.DEFAULT_NAMESPACE,
    )
    assert clean["ok"] is True
    assert clean["counts"] == {
        "jobs": 0,
        "pods": 0,
        "configmaps": 0,
        "roles": 0,
        "rolebindings": 0,
    }

    with pytest.raises(AssertionError, match="roles/dsh-job-metrics-writer"):
        gate.assert_no_remote_spark_resources(
            _kubectl(
                {
                    "jobs": [],
                    "pods": [],
                    "configmaps": [],
                    "roles": [
                        {"metadata": static_meta},
                        {"metadata": {"name": "dsh-job-metrics-writer", "labels": {}}},
                    ],
                    "rolebindings": [{"metadata": static_meta}],
                }
            ),
            namespace=gate.DEFAULT_NAMESPACE,
        )

    managed_collision = {
        "name": gate.CONTROLLER_SERVICE_ACCOUNT,
        "labels": {**static_meta["labels"], gate.MANAGED_LABEL: "dataops-harness"},
    }
    with pytest.raises(AssertionError, match=f"rolebindings/{gate.CONTROLLER_SERVICE_ACCOUNT}"):
        gate.assert_no_remote_spark_resources(
            _kubectl(
                {
                    "jobs": [],
                    "pods": [],
                    "configmaps": [],
                    "roles": [{"metadata": static_meta}],
                    "rolebindings": [{"metadata": managed_collision}],
                }
            ),
            namespace=gate.DEFAULT_NAMESPACE,
        )
