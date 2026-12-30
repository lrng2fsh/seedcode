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


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    protocol = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
    student = PersistentStudent(args.workspace, device=args.device)
    status = student.status()
    evaluated_version = status["head"]
    evaluated_branch = status["active_branch"]
    lineage = student.verify_checkpoint(evaluated_version)
    results = {
        "schema_version": "teacher-guided-independent-evaluation-v1",
        "protocol_sha256": hashlib.sha256(
            Path(args.protocol).read_bytes()).hexdigest(),
        "workspace": str(Path(args.workspace).resolve()),
        "evaluated_checkpoint": evaluated_version,
        "evaluated_branch": evaluated_branch,
        "checkpoint_manifest_sha256": lineage["manifest_sha256"],
        "tokenizer_sha256": status["tokenizer_sha256"],
        "suites": {},
    }
    for suite in protocol["suites"]:
        tasks = build_eval_suite(protocol, suite)
        results["suites"][suite] = evaluate_suite(student, tasks)
    _atomic_write_json(args.output, results)


if __name__ == "__main__":
    main()
