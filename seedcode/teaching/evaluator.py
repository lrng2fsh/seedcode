"""Separate-process independent evaluator for frozen teacher-guided students.

This module is intentionally not used by the teacher-facing API. It receives a
fresh protocol outside the student workspace and writes results outside the
workspace, recording the exact evaluated checkpoint version and branch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from seedcode.experiments.adaptive_graph.m41.runner import greedy_answer
from seedcode.experiments.adaptive_graph.m41.tasks import (
    _arithmetic_candidate, _rule_composition_candidate,
)
from seedcode.experiments.adaptive_graph.m43.benchmark import (
    M43Task, generate_tasks,
)
from seedcode.experiments.adaptive_graph.m43.representations import encode_text_pair
from seedcode.neural_graph.persistence import _atomic_write_json
from seedcode.teaching.student import CONTEXT_LENGTH, PersistentStudent, verify_lesson


def _m42_tasks(split: str, seed: int, family: str, count_per_difficulty: int) -> list[M43Task]:
    rng = random.Random(seed)
    generator = (_arithmetic_candidate if family == "arithmetic"
                 else _rule_composition_candidate)
    tasks = []
    for difficulty in (1, 2, 3):
        for index in range(count_per_difficulty):
            prompt, answer = generator(rng, difficulty)
            verify_lesson(family, prompt, answer)
            tasks.append(M43Task(
                id=f"{split}-{family}-d{difficulty}-{index}", family=family,
                regime=f"difficulty_{difficulty}", prompt=prompt, answer=answer))
    return tasks


def build_eval_suite(protocol: dict[str, Any], suite: str) -> list[M43Task]:
    spec = protocol["suites"][suite]
    seed = int(spec["seed"])
    counts = spec["counts"]
    tasks: list[M43Task] = []
    strand = generate_tasks("audit", seed, counts)
    for items in strand.values():
        tasks.extend(items)
    for family in ("arithmetic", "rule_composition"):
        tasks.extend(_m42_tasks(suite, int(spec[f"{family}_seed"]), family,
                                int(spec[f"{family}_count_per_difficulty"])))
    return tasks


def evaluate_suite(student: PersistentStudent, tasks: list[M43Task]) -> dict[str, Any]:
    model = student.model
    assert model is not None
    model.eval()
    correct = 0
    by_family: dict[str, dict[str, int]] = defaultdict(lambda: {"correct": 0, "total": 0})
    by_regime: dict[str, dict[str, int]] = defaultdict(lambda: {"correct": 0, "total": 0})
    failures = []
    for task in tasks:
        example = encode_text_pair(student.tokenizer, task, task.prompt,
                                   task.answer, CONTEXT_LENGTH)
        generated, _ = greedy_answer(model, student.tokenizer, example.prompt, 16)
        predicted = generated.strip() if generated is not None else None
        ok = predicted == task.answer.strip()
        fam = by_family[task.family]
        fam["total"] += 1
        reg = by_regime[f"{task.family}:{task.regime}"]
        reg["total"] += 1
        if ok:
            correct += 1
            fam["correct"] += 1
            reg["correct"] += 1
        elif len(failures) < 12:
            failures.append({"id": task.id, "family": task.family,
                             "regime": task.regime, "prompt": task.prompt,
                             "expected": task.answer, "generated": generated})
    total = len(tasks)
    return {
        "accuracy": correct / total if total else 0.0,
        "correct": correct, "total": total,
        "by_family": {
            family: {"correct": v["correct"], "total": v["total"],
                     "accuracy": v["correct"] / max(v["total"], 1),
                     "mastered": v["correct"] / max(v["total"], 1) >= 0.80}
            for family, v in sorted(by_family.items())},
        "by_regime": {
            key: {"correct": v["correct"], "total": v["total"],
                  "accuracy": v["correct"] / max(v["total"], 1)}
            for key, v in sorted(by_regime.items())},
        "failure_examples": failures,
    }


def _evaluate_version(student: PersistentStudent, version_id: str,
                      protocol: dict[str, Any]) -> dict[str, Any]:
    student._verify_checkpoint(version_id)
    student._load_checkpoint(version_id)
    suites = {}
    for suite in protocol["suites"]:
        tasks = build_eval_suite(protocol, suite)
        suites[suite] = evaluate_suite(student, tasks)
    return {"suites": suites}


def main(argv=None):
    import sys
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--protocol", default=None)
    parser.add_argument("--protocol-stdin", action="store_true")
    parser.add_argument("--output", default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if args.protocol_stdin:
        raw = sys.stdin.read()
        protocol = json.loads(raw)
        protocol_bytes = raw.encode("utf-8")
    elif args.protocol:
        raw_bytes = Path(args.protocol).read_bytes()
        protocol = json.loads(raw_bytes.decode("utf-8"))
        protocol_bytes = raw_bytes
    else:
        raise SystemExit("Provide --protocol or --protocol-stdin")
    student = PersistentStudent(args.workspace, device=args.device)
    status = student.status()
    active_head = status["head"]
    active_branch = status["active_branch"]
    checkpoints = protocol.get("checkpoints") or [active_head]
    evaluated = {}
    for version in checkpoints:
        lineage = student._verify_checkpoint(version)
        evaluation = _evaluate_version(student, version, protocol)
        evaluation["lineage_branch"] = lineage.get("branch")
        evaluation["checkpoint_manifest_sha256"] = lineage["manifest_sha256"]
        evaluated[version] = evaluation
    final_version = protocol.get("final_checkpoint") or active_head
    if final_version not in evaluated:
        final_version = checkpoints[-1]
    results = {
        "schema_version": "teacher-guided-independent-evaluation-v2",
        "protocol_sha256": hashlib.sha256(protocol_bytes).hexdigest(),
        "workspace": str(Path(args.workspace).resolve()),
        "evaluated_checkpoint": final_version,
        "evaluated_branch": active_branch,
        "tokenizer_sha256": status["tokenizer_sha256"],
        "evaluations": evaluated,
        "suites": evaluated[final_version]["suites"],
    }
    baseline_version = protocol.get("baseline_checkpoint")
    if baseline_version and baseline_version in evaluated:
        retention = {}
        baseline_suites = evaluated[baseline_version]["suites"]
        final_suites = evaluated[final_version]["suites"]
        for suite in protocol["suites"]:
            base = baseline_suites[suite]
            final = final_suites[suite]
            by_family = {}
            for family, final_vals in final["by_family"].items():
                base_acc = base["by_family"].get(family, {}).get("accuracy", 0.0)
                by_family[family] = {
                    "baseline_accuracy": base_acc,
                    "final_accuracy": final_vals["accuracy"],
                    "retention_delta": final_vals["accuracy"] - base_acc,
                }
            retention[suite] = {
                "baseline_checkpoint": baseline_version,
                "final_checkpoint": final_version,
                "baseline_accuracy": base["accuracy"],
                "final_accuracy": final["accuracy"],
                "retention_delta": final["accuracy"] - base["accuracy"],
                "by_family": by_family,
            }
        results["retention_vs_baseline"] = retention
    if args.output:
        _atomic_write_json(args.output, results)
    print(json.dumps(results, sort_keys=True))


if __name__ == "__main__":
    main()
