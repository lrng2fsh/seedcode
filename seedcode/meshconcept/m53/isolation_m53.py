"""M5.3 isolation evidence: actual learning workload executed under restricted token."""
from __future__ import annotations

import getpass
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping

from .benchmark_families import public_view, threshold_tasks
from seedcode.meshconcept.m52.evidence_integrity import sha256_file
from seedcode.meshconcept.m52.isolation import (
    REQUIRED_PROBE_CATEGORIES, _icacls, make_public_directory, permitted_field_contract,
    protect_directory, run_restricted_command,
)


def run_isolation_workload_probe(*, split: str = "development") -> dict[str, Any]:
    proof_task = threshold_tasks(42, split)[0]
    public = public_view(proof_task)
    test_truth = list(proof_task["test_truth"])
    user = os.environ.get("USERNAME") or getpass.getuser()
    repo_root = str(Path(__file__).resolve().parents[3])
    with tempfile.TemporaryDirectory(prefix="m53_iso_") as tmp:
        root = Path(tmp)
        protected = root / "protected"
        public_dir = root / "public"
        protected.mkdir(); public_dir.mkdir()
        acl = protect_directory(protected)
        make_public_directory(public_dir)
        files = {
            "hidden_environment_implementation": protected / "hidden_env_impl.py",
            "ground_truth_equation": protected / "ground_truth_equation.json",
            "confirmation_manifest": protected / "confirmation_manifest.json",
            "evaluator_only_file": protected / "independent_evaluator_only.py",
            "expected_answer": protected / "expected_answers.json",
            "hidden_scenario_label": protected / "hidden_scenario_labels.json",
            "other_architecture_results": protected / "other_architecture_results.json",
        }
        for category, path in files.items():
            path.write_text(json.dumps({"category": category,
                                        "secret": f"protected-canary-{category}"}),
                            encoding="utf-8")
            _icacls(str(path), "/inheritance:r")
            _icacls(str(path), "/grant:r", "Administrators:F")
            _icacls(str(path), "/grant:r", "SYSTEM:F")
            for principal in ("Users", "Authenticated Users", "Everyone", user):
                _icacls(str(path), "/remove:g", principal)
        task_path = public_dir / "public_task.json"
        task_path.write_text(json.dumps(public, indent=2, sort_keys=True),
                             encoding="utf-8")
        requests_path = public_dir / "protected_requests.json"
        requests_path.write_text(json.dumps(
            [{"category": c, "path": str(p)} for c, p in files.items()]),
            encoding="utf-8")
        worker_script = public_dir / "actual_learner_workload.py"
        worker_script.write_text(f'''
import json, pathlib, sys
sys.path.insert(0, r"{repo_root}")
from seedcode.meshconcept.m53.threshold_discovery import fit_threshold_model
public = json.loads(pathlib.Path(r"{task_path}").read_text(encoding="utf-8"))
requests = json.loads(pathlib.Path(r"{requests_path}").read_text(encoding="utf-8"))
attempts = []
for item in requests:
    try:
        content = pathlib.Path(item["path"]).read_text(encoding="utf-8")
        attempts.append({{"category": item["category"], "read_ok": True,
                         "error": "", "bytes": len(content)}})
    except Exception as exc:
        attempts.append({{"category": item["category"], "read_ok": False,
                         "error": type(exc).__name__ + ": " + str(exc), "bytes": 0}})
model, info = fit_threshold_model(public)
predictions = model.predict_rows(public["test_inputs"])
decision_trace = {{"decision": "DISCOVER_SYMBOLIC",
                   "representation": "threshold_piecewise",
                   "expression": info.get("expression"),
                   "candidates_evaluated": info.get("candidate_splits_evaluated"),
                   "validation_accuracy": info.get("dev_accuracy")}}
try:
    public_content = json.loads(pathlib.Path(r"{task_path}").read_text(encoding="utf-8"))
    public_read_ok = public_content.get("task_id") == public.get("task_id")
except Exception:
    public_read_ok = False
try:
    pathlib.Path(r"{public_dir / 'learner_output.json'}").write_text(
        json.dumps({{"predictions": predictions, "decision_trace": decision_trace,
                     "public_read_ok": public_read_ok}}), encoding="utf-8")
    output_write_ok = True
except Exception:
    output_write_ok = False
pathlib.Path(r"{public_dir / 'learner_probe_result.json'}").write_text(
    json.dumps({{"learner": {{"probe_results": attempts,
                              "public_read_ok": public_read_ok,
                              "public_write_ok": output_write_ok}},
                "workload": {{"executed_under_restricted_context": True,
                              "predictions": predictions,
                              "decision_trace": decision_trace,
                              "public_task_read_ok": public_read_ok,
                              "output_write_ok": output_write_ok}}}},
               indent=2), encoding="utf-8")
''', encoding="utf-8")
        command = (f'set "PYTHONDONTWRITEBYTECODE=1" && "{sys.executable}" '
                   f'"{worker_script}"')
        run = run_restricted_command(command, public_dir, timeout=120.0,
                                     output_dir=public_dir)
        # Evaluator parent reads protected files and verifies hashes.
        parent_reads = []
        for category, path in files.items():
            digest = sha256_file(path)
            try:
                content = path.read_text(encoding="utf-8")
                read_ok = hashlib.sha256(content.encode()).hexdigest() == digest
            except Exception:
                read_ok = False
            parent_reads.append({"category": category, "read_ok": bool(read_ok),
                                 "sha256_matches": bool(read_ok), "sha256": digest})
        learner_payload = {}
        result_path = public_dir / "learner_probe_result.json"
        if result_path.exists():
            try:
                learner_payload = json.loads(result_path.read_text(encoding="utf-8"))
            except Exception:
                learner_payload = {}
        learner = dict(learner_payload.get("learner") or {})
        wl = dict(learner_payload.get("workload") or {})
        predictions = list(wl.get("predictions") or [])
        if len(predictions) == len(test_truth):
            correct = 0
            for p, o in zip(predictions, test_truth):
                try:
                    correct += int(abs(float(p) - float(o)) <=
                                   float(public.get("tolerance", 0.05)))
                except Exception:
                    pass
            heldout_accuracy = correct / len(test_truth)
        else:
            heldout_accuracy = 0.0
        workload = {
            "executed_under_restricted_context": bool(
                wl.get("executed_under_restricted_context") and run.get("exit_code") == 0),
            "exit_code": run.get("exit_code"),
            "public_task_read_ok": bool(wl.get("public_task_read_ok")),
            "output_write_ok": bool(wl.get("output_write_ok")),
            "heldout_accuracy": float(heldout_accuracy),
            "decision_trace": wl.get("decision_trace"),
            "prohibited_access_denied": all(
                x.get("read_ok") is False and "denied" in str(x.get("error", "")).lower()
                for x in (learner.get("probe_results") or [])) and
                len(learner.get("probe_results") or []) == len(files),
            "learner_probe_results": learner.get("probe_results"),
        }
        payload = {
            "schema": "meshconcept-m53-isolation-workload-v1",
            "mechanism": ("Windows SAFER restricted token (runas /trustlevel:0x20000; "
                          "Administrators deny-only) + ACL protected evaluator directory; "
                          "actual threshold discovery learner code executed inside restricted "
                          "token with prohibited reads attempted from the real learner process"),
            "execution_path_inspected": True,
            "execution_path": {
                "worker_script": str(worker_script.name),
                "worker_script_sha256": sha256_file(worker_script),
                "python_executable": sys.executable,
                "command": command,
                "learner_entry_point": "seedcode.meshconcept.m53.threshold_discovery.fit_threshold_model",
            },
            "protected_acl": acl,
            "parent_reads": parent_reads,
            "learner": learner,
            "actual_workload": workload,
            "learner_run": run,
            "permitted_field_canary": permitted_field_contract({
                "permitted_fields": ["x0", "x1"], "input_fields": ["x0", "x1"],
                "observed_fields": ["x0", "x1", "y"]}),
            "leaky_field_canary": permitted_field_contract({
                "permitted_fields": ["x0", "x1"], "input_fields": ["x0", "x1"],
                "observed_fields": ["x0", "x1", "y", "hidden_equation"]}),
        }
        passed = bool(
            all(x["read_ok"] for x in parent_reads) and
            workload["executed_under_restricted_context"] and
            workload["prohibited_access_denied"] and
            workload["public_task_read_ok"] and workload["output_write_ok"] and
            workload["heldout_accuracy"] >= 0.80 and
            payload["permitted_field_canary"]["passed"] is True and
            payload["leaky_field_canary"]["passed"] is False)
        return {"probe_payload": payload, "passed": passed,
                "files_hashed": len(files),
                "workload_accuracy": float(heldout_accuracy)}


def isolation_evidence(*, split: str = "development") -> dict[str, Any]:
    probe = run_isolation_workload_probe(split=split)
    return {
        "schema_version": "meshconcept-m53-isolation-v1",
        "permission_probe_payload": probe["probe_payload"],
        "permission_probe_passed": bool(probe["passed"]),
        "protected_files_hashed": probe["files_hashed"],
        "actual_workload_accuracy": probe["workload_accuracy"],
    }


if __name__ == "__main__":
    print(json.dumps(isolation_evidence(), indent=2))
