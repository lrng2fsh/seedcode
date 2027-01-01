"""M4 environment-isolation, hidden-leakage and internal/external separation audits."""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

from seedcode.meshconcept.m4.evidence import EvidenceError, EvidenceStore
from seedcode.meshconcept.m4.environments.isolation import (
    ExperimentBudgetExceeded, IsolatedEnvironmentClient,
)
from seedcode.meshconcept.m4.internal_simulation import InternalSimulator
from seedcode.meshconcept.m4.observation import Observation

AGENT_MODULES = (
    "observation.py", "evidence.py", "internal_simulation.py",
    "hypothesis_language.py", "hypotheses.py", "hypothesis_generator.py",
    "experiment_designer.py", "dependency_discovery.py", "scientific_memory.py",
    "validation.py", "knowledge_reuse.py", "investigator.py", "baselines.py",
)
ALLOWED_ENVIRONMENT_IMPORTS = {
    "seedcode.meshconcept.m4.environments.isolation",
    "seedcode.meshconcept.m4.environments",
    "environments.isolation",
}
HIDDEN_ENVIRONMENT_MODULES = {
    "seedcode.meshconcept.m4.environments.worker",
    "seedcode.meshconcept.m4.environments.hidden_specs",
    "seedcode.meshconcept.m4.environments.categorical",
    "seedcode.meshconcept.m4.environments.numerical",
    "seedcode.meshconcept.m4.environments.physics",
    "seedcode.meshconcept.m4.environments.stochastic",
    "seedcode.meshconcept.m4.environments.oracle",
    "environments.worker", "environments.hidden_specs", "environments.categorical",
    "environments.numerical", "environments.physics", "environments.stochastic",
    "environments.oracle",
}
FORBIDDEN_HARNESS_PREFIXES = (
    "seedcode.meshconcept.m4.benchmarks", "seedcode.meshconcept.m4.experiments",
    "seedcode.meshconcept.m4.protocol", "seedcode.meshconcept.m4.report",
    "seedcode.meshconcept.m4.research", "seedcode.meshconcept.m4.audit",
)
FORBIDDEN_PUBLIC_KEYS = {
    "relations", "equation", "equations", "hidden", "hidden_spec", "relevant_variables",
    "mass", "friction", "friction_coefficient", "gravity", "latent_relation_sets",
    "regime_relations", "regime_after", "baseline_correlations", "ground_truth",
    "profile", "variant", "target_variables", "hidden_parameters",
}


def static_agent_import_audit() -> dict[str, Any]:
    root = Path(__file__).resolve().parent
    results: dict[str, Any] = {}
    violations: list[str] = []
    for filename in AGENT_MODULES:
        path = root / filename
        if not path.exists():
            violations.append(f"missing agent module: {filename}")
            continue
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        imports: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                imports.append(module)
                for alias in node.names:
                    if module:
                        imports.append(f"{module}.{alias.name}")
        module_violations = []
        for name in imports:
            if name in HIDDEN_ENVIRONMENT_MODULES or any(
                    name == prefix or name.startswith(prefix + ".")
                    for prefix in FORBIDDEN_HARNESS_PREFIXES):
                module_violations.append(name)
            if ".environments" in name and name not in ALLOWED_ENVIRONMENT_IMPORTS and \
                    not name.startswith("seedcode.meshconcept.m4.environments.isolation") \
                    and not name.startswith("environments.isolation"):
                module_violations.append(name)
        results[filename] = {"imports": sorted(set(imports)),
                             "violations": sorted(set(module_violations))}
        violations.extend(f"{filename}: {v}" for v in module_violations)
    return {
        "agent_modules": list(AGENT_MODULES),
        "module_imports": results,
        "violations": sorted(set(violations)),
        "all_checks_passed": len(violations) == 0,
        "rule": "Agent modules may import only public M4 modules and the isolation "
                "client; hidden worker/spec/environment/evaluator modules are forbidden "
                "by static import audit.",
    }


def _forbidden_keys_in(payload: Any, prefix: str = "") -> list[str]:
    found: list[str] = []
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            key_s = str(key)
            full = f"{prefix}.{key_s}" if prefix else key_s
            if key_s in FORBIDDEN_PUBLIC_KEYS or key_s.startswith("hidden_") or \
                    key_s.startswith("regime_") or key_s.startswith("latent_"):
                found.append(full)
            found.extend(_forbidden_keys_in(value, full))
    elif isinstance(payload, list):
        for idx, value in enumerate(payload):
            found.extend(_forbidden_keys_in(value, f"{prefix}[{idx}]"))
    return found


def runtime_isolation_probe() -> dict[str, Any]:
    """Launch a normal worker, probe public commands and verify hidden rejection."""
    root = Path(__file__).resolve().parents[4]
    worker = Path(__file__).resolve().parent / "environments" / "worker.py"
    proc = subprocess.Popen(
        [sys.executable, "-u", str(worker)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", bufsize=1, cwd=str(root))
    responses: dict[str, Any] = {}
    try:
        def send(command: str, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps({"command": command,
                                         "payload": dict(payload or {})}) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            return json.loads(line)
        responses["init"] = send("init", {
            "environment": "categorical", "scenario_seed": 13579,
            "sampling_seed": 24680, "max_experiments": 3})
        responses["describe"] = send("describe")
        responses["reset"] = send("reset")
        responses["experiment"] = send("experiment", {
            "intervention": {f"v{i}": 1 for i in range(7)}})
        responses["ground_truth_rejected"] = send("ground_truth")
        responses["hidden_command_rejected"] = send("spec")
        responses["invalid_request"] = send("experiment", {
            "intervention": {"unknown": 9}})
        send("close")
    finally:
        try:
            proc.wait(timeout=3)
        except Exception:
            proc.kill()
    describe = responses.get("describe", {}).get("result", {})
    reset_obs = responses.get("reset", {}).get("result", {}).get("observations", [])
    public_payloads = [describe, reset_obs, responses.get("experiment", {}).get("result", {})]
    forbidden_found = []
    for idx, payload in enumerate(public_payloads):
        forbidden_found.extend(_forbidden_keys_in(payload, f"payload{idx}"))
    checks = {
        "ground_truth_command_rejected": bool(
            responses.get("ground_truth_rejected", {}).get("ok") is False and
            responses["ground_truth_rejected"].get("error") == "unknown_command"),
        "hidden_command_rejected": bool(
            responses.get("hidden_command_rejected", {}).get("ok") is False),
        "invalid_request_error_is_generic": bool(
            responses.get("invalid_request", {}).get("ok") is False and
            responses["invalid_request"].get("error") == "invalid_request"),
        "describe_public_keys_only": not forbidden_found,
        "initial_observations_public_only": bool(reset_obs) and not _forbidden_keys_in(
            reset_obs),
        "describe_does_not_expose_profiles_or_hidden_fields": not _forbidden_keys_in(
            describe),
    }
    # Client-level whitelist/budget/local-state probes.
    client = IsolatedEnvironmentClient(
        environment="categorical", scenario_seed=13579, sampling_seed=24680,
        max_experiments=1)
    try:
        client.describe()
        client.reset()
        client.experiment({f"v{i}": 0 for i in range(7)})
        budget_enforced = False
        try:
            client.experiment({f"v{i}": 0 for i in range(7)})
        except ExperimentBudgetExceeded:
            budget_enforced = True
        whitelist_enforced = False
        try:
            client._request("ground_truth", {})
        except Exception:
            whitelist_enforced = True
        public_state = client.public_state()
        client_vars = sorted(vars(client).keys())
    finally:
        client.close()
    checks["client_whitelist_rejects_ground_truth"] = whitelist_enforced
    checks["client_budget_enforced"] = budget_enforced
    checks["client_holds_no_hidden_spec_attribute"] = not any(
        key in client_vars for key in ("spec", "hidden_spec", "ground_truth", "world",
                                       "relations"))
    checks["public_state_has_no_hidden_keys"] = not _forbidden_keys_in(public_state)
    checks["worker_pid_is_separate_process"] = bool(
        public_state.get("worker_pid") and public_state["worker_pid"] != __import__("os").getpid())
    return {
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "responses": responses,
        "forbidden_keys_in_public_payloads": sorted(set(forbidden_found)),
        "client_vars": client_vars,
        "public_state": public_state,
        "note": "Normal worker rejects evaluator-only ground-truth commands; agent client "
                "has a local whitelist and never receives hidden specs.",
    }


def internal_external_separation_audit() -> dict[str, Any]:
    store = EvidenceStore()
    reject_internal_as_evidence = False
    try:
        store.add_observation(Observation(
            observation_id="fake_internal", variables={"v0": 1}, source="internal"))
    except EvidenceError:
        reject_internal_as_evidence = True
    hypothesis = __import__("seedcode.meshconcept.m4.hypotheses",
                            fromlist=["Hypothesis"]).Hypothesis(spec={
        "kind": "categorical", "template": "atomic", "output": "v1",
        "input_vars": ["v0"], "primitive": {"name": "add", "k": 1}})
    simulator = InternalSimulator(hypothesis)
    prediction = simulator.simulate({"v0": 2})
    store.add_internal_prediction(prediction)
    store.add_observation(Observation(observation_id="ext1",
                                      variables={"v0": 2, "v1": 3}, source="external"))
    wrong_source_rejected = False
    try:
        store.add_internal_prediction(__import__(
            "seedcode.meshconcept.m4.observation", fromlist=["SimulatedPrediction"]
        ).SimulatedPrediction(hypothesis_id="x", action={}, values={}, source="external"))
    except EvidenceError:
        wrong_source_rejected = True
    checks = {
        "internal_prediction_rejected_as_evidence": reject_internal_as_evidence,
        "internal_prediction_marked_internal": prediction.source == "internal",
        "external_observation_count_excludes_internal": store.external_count() == 1 and
        store.internal_count() == 1,
        "simulated_prediction_rejects_external_source_label": wrong_source_rejected,
        "validation_evidence_only_external": all(
            o.source == "external" for o in store.observations),
    }
    return {"checks": checks, "all_checks_passed": all(checks.values()),
            "example_prediction": prediction.to_dict(),
            "evidence_summary": store.summary()}


def run_isolation_audit(protocol: Mapping[str, Any] | None = None) -> dict[str, Any]:
    static = static_agent_import_audit()
    runtime = runtime_isolation_probe()
    checks = {
        "static_agent_import_audit": bool(static["all_checks_passed"]),
        **{k: bool(v) for k, v in runtime["checks"].items()},
    }
    return {
        "schema_version": "meshconcept-m4-isolation-audit-v1",
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "static_import_audit": static,
        "runtime_probe": runtime,
        "note": "Hidden specs/equations/roles live only in the worker/evaluator; agent "
                "modules are statically and dynamically audited against leakage.",
    }
