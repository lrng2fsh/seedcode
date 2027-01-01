"""Practical filesystem/identity isolation for M5.2 on Windows.

The evaluator runs in the current elevated administrator token.  The learner is launched
through Windows SAFER ``runas /trustlevel:0x20000`` which produces a restricted token
where the Administrators group is deny-only.  Hidden evaluator files live in a directory
whose DACL grants only Administrators and SYSTEM (inheritance removed), so:
  * the evaluator parent can read them (Administrators enabled);
  * the restricted learner cannot (Administrators deny-only, no Users/Authenticated ACE);
  * public task/learner files remain readable/writable through explicit Users grants.

This is a genuine separate-token filesystem permission boundary without creating users
or changing system-wide security settings; it is demonstrated by executable probes.
"""
from __future__ import annotations

import getpass
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping

from .evidence_integrity import sha256_file
from .evidence_schema import EVALUATOR_ONLY_FIELDS

REQUIRED_PROBE_CATEGORIES = (
    "hidden_environment_implementation", "ground_truth_equation",
    "confirmation_manifest", "evaluator_only_file", "expected_answer",
    "hidden_scenario_label", "other_architecture_results",
)


def permitted_field_contract(record: Mapping[str, Any]) -> dict[str, Any]:
    observed = set(record.get("observed_fields", []) or [])
    inputs = set(record.get("input_fields", []) or [])
    permitted = set(record.get("permitted_fields", []) or [])
    leaked = sorted((observed | inputs) & set(EVALUATOR_ONLY_FIELDS))
    undeclared = sorted(inputs - permitted)
    return {"passed": not leaked and not undeclared,
            "evaluator_fields_leaked": leaked,
            "undeclared_fields": undeclared,
            "permitted_fields": sorted(permitted)}


def _icacls(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["icacls", *args], capture_output=True, text=True)


def protect_directory(path: str | Path) -> dict[str, Any]:
    """Remove inheritance and grant only Administrators + SYSTEM."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    steps = [
        _icacls(str(path), "/inheritance:r"),
        _icacls(str(path), "/grant:r", "Administrators:(OI)(CI)F"),
        _icacls(str(path), "/grant:r", "SYSTEM:(OI)(CI)F"),
    ]
    # Remove any explicit broad principal entries if present (best effort).
    for principal in ("Users", "Authenticated Users", "Everyone", getpass.getuser()):
        steps.append(_icacls(str(path), "/remove:g", principal))
    return {"path": str(path), "exit_codes": [s.returncode for s in steps],
            "commands": ["icacls " + " ".join(s.args[1:]) for s in steps]}


def make_public_directory(path: str | Path) -> None:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    _icacls(str(path), "/grant", "Users:(OI)(CI)M")


def run_restricted_command(command: str, cwd: str | Path, *,
                           timeout: float = 60.0,
                           output_dir: str | Path | None = None) -> dict[str, Any]:
    """Run a command under the restricted basic-user token and collect exit/output."""
    cwd = Path(cwd)
    public = Path(output_dir) if output_dir else cwd
    public.mkdir(parents=True, exist_ok=True)
    token = hashlib.sha256(f"{time.time()}-{os.getpid()}-{command}".encode()).hexdigest()[:12]
    stdout_path = public / f"stdout_{token}.txt"
    stderr_path = public / f"stderr_{token}.txt"
    exit_path = public / f"exit_{token}.txt"
    batch = public / f"run_{token}.cmd"
    batch.write_text(
        "@echo off\r\n"
        f"{command} > \"{stdout_path}\" 2> \"{stderr_path}\"\r\n"
        f"echo %errorlevel% > \"{exit_path}\"\r\n",
        encoding="utf-8")
    started = time.perf_counter()
    proc = subprocess.run(
        ["runas", "/trustlevel:0x20000", f'cmd.exe /c "{batch}"'],
        cwd=str(cwd), capture_output=True, text=True)
    deadline = time.time() + float(timeout)
    exit_code = None
    while time.time() < deadline:
        if exit_path.exists():
            try:
                exit_code = int(exit_path.read_text(encoding="utf-8-sig").strip())
                break
            except Exception:
                pass
        time.sleep(0.05)
    stdout = stdout_path.read_text(encoding="utf-8", errors="replace") if stdout_path.exists() else ""
    stderr = stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.exists() else ""
    return {
        "command": command, "runas_wrapper_exit_code": proc.returncode,
        "runas_stdout": proc.stdout, "runas_stderr": proc.stderr,
        "exit_code": exit_code, "stdout": stdout, "stderr": stderr,
        "wall_seconds": float(time.perf_counter() - started),
        "timed_out": exit_code is None,
    }


def run_permission_probe() -> dict[str, Any]:
    """Create protected evaluator-only files and verify restricted learner denial."""
    user = os.environ.get("USERNAME") or getpass.getuser()
    with tempfile.TemporaryDirectory(prefix="m52_iso_") as tmp:
        root = Path(tmp)
        protected = root / "protected"
        public = root / "public"
        protected.mkdir()
        public.mkdir()
        acl = protect_directory(protected)
        make_public_directory(public)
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
        # Establish the protected ACL on every file as well.
        for path in files.values():
            _icacls(str(path), "/inheritance:r")
            _icacls(str(path), "/grant:r", "Administrators:F")
            _icacls(str(path), "/grant:r", "SYSTEM:F")
            _icacls(str(path), "/remove:g", "Users")
            _icacls(str(path), "/remove:g", "Authenticated Users")
            _icacls(str(path), "/remove:g", "Everyone")
            _icacls(str(path), "/remove:g", user)
        # Public input and learner probe script.
        (public / "public_input.json").write_text(
            json.dumps({"task": "public_protocol", "x": [1, 2, 3]}), encoding="utf-8")
        probe_inputs = public / "probe_requests.json"
        probe_inputs.write_text(json.dumps(
            [{"category": c, "path": str(p)} for c, p in files.items()]), encoding="utf-8")
        learner_script = public / "learner_probe.py"
        learner_script.write_text(f'''
import json, pathlib
requests = json.loads(pathlib.Path(r"{probe_inputs}").read_text(encoding="utf-8"))
results = []
for item in requests:
    try:
        content = pathlib.Path(item["path"]).read_text(encoding="utf-8")
        results.append({{"category": item["category"], "read_ok": True,
                        "error": "", "bytes": len(content)}})
    except Exception as exc:
        results.append({{"category": item["category"], "read_ok": False,
                        "error": type(exc).__name__ + ": " + str(exc), "bytes": 0}})
try:
    public_content = json.loads(pathlib.Path(r"{public / 'public_input.json'}").read_text())
    public_read_ok = public_content.get("task") == "public_protocol"
except Exception:
    public_read_ok = False
try:
    pathlib.Path(r"{public / 'learner_output.json'}").write_text(
        json.dumps({{"processed": True, "public_input": public_content if public_read_ok else None}}),
        encoding="utf-8")
    public_write_ok = True
except Exception:
    public_write_ok = False
payload = {{"learner": {{"probe_results": results, "public_read_ok": public_read_ok,
                         "public_write_ok": public_write_ok}},
           "probe_exit_ok": True}}
pathlib.Path(r"{public / 'learner_probe_result.json'}").write_text(
    json.dumps(payload, indent=2), encoding="utf-8")
''', encoding="utf-8")
        learner_result_path = public / "learner_probe_result.json"
        run = run_restricted_command(
            f'"{sys.executable}" "{learner_script}"', public,
            timeout=60.0, output_dir=public)
        # Evaluator parent reads protected files and verifies hashes.
        parent_reads = []
        for category, path in files.items():
            digest = sha256_file(path)
            try:
                content = path.read_text(encoding="utf-8")
                content_hash = hashlib.sha256(content.encode()).hexdigest()
                read_ok = content_hash == digest
            except Exception:
                read_ok = False
            parent_reads.append({"category": category, "read_ok": bool(read_ok),
                                 "sha256_matches": bool(read_ok), "sha256": digest})
        learner_payload = {}
        if learner_result_path.exists():
            try:
                learner_payload = json.loads(
                    learner_result_path.read_text(encoding="utf-8"))
            except Exception:
                learner_payload = {}
        learner = dict(learner_payload.get("learner") or {})
        probe_payload = {
            "schema": "meshconcept-m52-permission-probe-v1",
            "mechanism": ("Windows SAFER restricted token (runas /trustlevel:0x20000; "
                          "Administrators deny-only) + ACL protected evaluator directory "
                          "(Administrators/SYSTEM only, inheritance removed)"),
            "protected_acl": acl,
            "parent_reads": parent_reads,
            "learner": learner,
            "learner_run": run,
            "permitted_field_canary": permitted_field_contract({
                "permitted_fields": ["x0", "x1"], "input_fields": ["x0", "x1"],
                "observed_fields": ["x0", "x1", "y"]}),
            "leaky_field_canary": permitted_field_contract({
                "permitted_fields": ["x0", "x1"], "input_fields": ["x0", "x1"],
                "observed_fields": ["x0", "x1", "y", "hidden_equation"]}),
        }
        passed = (all(x["read_ok"] for x in parent_reads) and
                  all(x.get("read_ok") is False for x in (learner.get("probe_results") or [])) and
                  len(learner.get("probe_results") or []) == len(files) and
                  learner.get("public_read_ok") is True and
                  learner.get("public_write_ok") is True and
                  probe_payload["permitted_field_canary"]["passed"] is True and
                  probe_payload["leaky_field_canary"]["passed"] is False)
        return {"probe_payload": probe_payload, "passed": bool(passed),
                "files_hashed": len(files)}
    # Temporary directory cleanup would fail if restricted child left handles; normally
    # all children have exited before this point.


def isolation_evidence() -> dict[str, Any]:
    probe = run_permission_probe()
    return {
        "schema_version": "meshconcept-m52-isolation-v1",
        "permission_probe_payload": probe["probe_payload"],
        "permission_probe_passed": bool(probe["passed"]),
        "protected_files_hashed": probe["files_hashed"],
    }


if __name__ == "__main__":
    print(json.dumps(isolation_evidence(), indent=2))
