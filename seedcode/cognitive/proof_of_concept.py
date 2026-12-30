"""C1 minimal proof of concept: explicit cognitive rules for pattern abstraction."""
from __future__ import annotations

import hashlib
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from seedcode.cognitive.pattern_rules import (
    MAX_PERIOD, PatternRule, _periodic_candidates, discover_pattern_rule,
    execute_rule, rule_storage_bytes, rule_to_json, teacher_periodic_rule,
)
from seedcode.experiments.adaptive_graph.m41.runner import greedy_answer
from seedcode.experiments.adaptive_graph.m43.benchmark import (
    _pattern_candidate, solve_pattern,
)
from seedcode.experiments.adaptive_graph.m43.benchmark import M43Task
from seedcode.neural_graph.persistence import _atomic_write_json
from seedcode.teaching.integrity import normalize_prompt

C1_THRESHOLDS = {
    "overall_solvable_accuracy_min": 0.90,
    "no_solution_abstention_min": 0.95,
    "ambiguous_abstention_min": 0.95,
    "false_answer_on_unsolvable_max": 0.05,
    "average_inference_hypotheses_max": 50,
    "discovery_candidates_max": 500,
    "rule_storage_bytes_max": 10_000,
    "hybrid_only_if_c_passes": True,
}


@dataclass(frozen=True)
class C1Task:
    id: str
    suite: str
    prompt: str
    sequence: str
    expected: str | None


def _task(suite: str, index: int, sequence: str, expected: str | None) -> C1Task:
    return C1Task(
        id=f"{suite}-{index}", suite=suite,
        prompt=f"PATTERN: {sequence} -> NEXT: ", sequence=sequence,
        expected=expected)


def _verify_task(task: C1Task) -> None:
    solver_task = M43Task(id=task.id, family="pattern_recognition",
                          regime=task.suite, prompt=task.prompt,
                          answer="" if task.expected is None else task.expected)
    if task.expected is None:
        candidates, _ = _periodic_candidates(task.sequence, MAX_PERIOD)
        predictions = {item["next"] for item in candidates}
        if task.suite == "ambiguous":
            if len(predictions) > 1:
                return
            raise ValueError(f"Ambiguous task lacks conflicting predictions: {task.id}")
        if not candidates:
            return
        raise ValueError(f"No-solution task unexpectedly solvable: {task.id}")
    predicted = solve_pattern(solver_task)
    if predicted != task.expected:
        raise ValueError(f"Independent solver mismatch: {task.id}")


def build_c1_suites(seed: int = 9501) -> dict[str, list[C1Task]]:
    rng = random.Random(seed)
    suites: dict[str, list[C1Task]] = {
        "teaching": [], "standard": [], "unfamiliar_symbols": [],
        "variable_lengths": [], "competing_rules": [],
        "adversarial_copy_fails": [], "no_solution": [], "ambiguous": [],
    }
    seen_sequences: set[str] = set()

    def unambiguous(sequence: str) -> bool:
        candidates, _ = _periodic_candidates(sequence, MAX_PERIOD)
        return len({item["next"] for item in candidates}) <= 1

    def add_patterns(suite: str, alphabet: str, regime: str, count: int):
        while len(suites[suite]) < count:
            candidate = _pattern_candidate(rng, alphabet, regime)
            sequence = candidate["sequence"]
            if sequence in seen_sequences or not unambiguous(sequence):
                continue
            seen_sequences.add(sequence)
            suites[suite].append(_task(suite, len(suites[suite]), sequence,
                                       candidate["answer"]))

    # Teaching examples use seen symbols and expose partial/offset/adversarial structure.
    add_patterns("teaching", "abcdef", "partial_period", 8)
    add_patterns("teaching", "abcdef", "variable_offset", 8)
    add_patterns("teaching", "abcdef", "adversarial_copy_fails", 8)
    add_patterns("standard", "abcdefgh", "variable_offset", 12)
    add_patterns("standard", "abcdefgh", "partial_period", 12)
    add_patterns("unfamiliar_symbols", "mnopqr", "variable_offset", 12)
    add_patterns("unfamiliar_symbols", "mnopqr", "adversarial_copy_fails", 12)
    add_patterns("adversarial_copy_fails", "abcdefgh", "adversarial_copy_fails", 20)

    # Variable length sequences: periods 2..5, lengths 7..20, arbitrary phase.
    for _ in range(20):
        period = rng.randint(2, 5)
        alphabet = "abcdefghijklmnopqrstuvwxyz"
        for _attempt in range(10000):
            base = "".join(rng.choice(alphabet) for _ in range(period))
            if len(set(base)) >= 2:
                break
        length = rng.randint(max(2 * period - 1, 7), 20)
        phase = rng.randrange(period)
        sequence = "".join(base[(phase + i) % period] for i in range(length))
        answer = base[(phase + length) % period]
        if sequence in seen_sequences or not unambiguous(sequence):
            continue
        seen_sequences.add(sequence)
        suites["variable_lengths"].append(
            _task("variable_lengths", len(suites["variable_lengths"]), sequence, answer))

    # Competing periods: complete repetitions allow multiple period lengths.
    for base in ("ab", "abc", "abca", "abcd", "abcde"):
        sequence = base * 2
        if sequence in seen_sequences or not unambiguous(sequence):
            continue
        seen_sequences.add(sequence)
        answer = sequence[0]
        suites["competing_rules"].append(
            _task("competing_rules", len(suites["competing_rules"]), sequence, answer))

    # Ambiguous finite sequences: multiple admissible periods predict different symbols.
    for sequence in ("aabaa", "bbabb", "ccbcc", "ddbdd"):
        seen_sequences.add(sequence)
        suites["ambiguous"].append(
            _task("ambiguous", len(suites["ambiguous"]), sequence, None))

    # Unsolvable-within-bound tasks: unique symbols cannot support any repeated period.
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    for length in (5, 6, 7, 8):
        for _ in range(3):
            sequence = "".join(rng.sample(alphabet, length))
            if sequence in seen_sequences:
                continue
            seen_sequences.add(sequence)
            suites["no_solution"].append(
                _task("no_solution", len(suites["no_solution"]), sequence, None))

    for tasks in suites.values():
        for task in tasks:
            _verify_task(task)
    return suites


def _p95(values: list[int]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)
    return float(ordered[index])


def _evaluate_rule(rule: PatternRule, suites: dict[str, list[C1Task]]) -> dict[str, Any]:
    suite_outputs = {}
    all_hypotheses = []
    total_wall = 0.0
    for suite, tasks in suites.items():
        start = time.perf_counter()
        correct = 0
        per_task = []
        for task in tasks:
            result = execute_rule(rule, task.sequence)
            hypotheses = int(result.get("tested_hypotheses", 1))
            all_hypotheses.append(hypotheses)
            if task.expected is None:
                ok = result["prediction"] is None
                false_answer = result["prediction"] is not None
            else:
                ok = result["prediction"] == task.expected
                false_answer = False
            correct += int(ok)
            per_task.append({"id": task.id, "expected": task.expected,
                             "prediction": result["prediction"], "correct": ok,
                             "hypotheses": hypotheses,
                             "competing_predictions": result.get("competing_predictions", [])})
        duration = time.perf_counter() - start
        total_wall += duration
        suite_outputs[suite] = {
            "accuracy": correct / len(tasks) if tasks else 0.0,
            "correct": correct, "total": len(tasks),
            "false_answers": sum(1 for row in per_task
                                 if row["expected"] is None and row["prediction"] is not None),
            "hypotheses_total": sum(row["hypotheses"] for row in per_task),
            "hypotheses_avg": (sum(row["hypotheses"] for row in per_task) / len(per_task)
                               if per_task else 0.0),
            "hypotheses_max": max((row["hypotheses"] for row in per_task), default=0),
            "wall_seconds": duration,
            "examples": per_task[:4],
        }
    solvable = [suite for suite in suites
                if suite not in ("no_solution", "teaching", "ambiguous")]
    solvable_correct = sum(suite_outputs[s]["correct"] for s in solvable)
    solvable_total = sum(suite_outputs[s]["total"] for s in solvable)
    no_solution = suite_outputs["no_solution"]
    return {
        "suites": suite_outputs,
        "solvable_accuracy": solvable_correct / solvable_total if solvable_total else 0.0,
        "no_solution_abstention": no_solution["accuracy"],
        "ambiguous_abstention": suite_outputs.get("ambiguous", {}).get("accuracy", 0.0),
        "false_answers_on_unsolvable": no_solution["false_answers"],
        "hypotheses_total": sum(all_hypotheses),
        "hypotheses_avg": (sum(all_hypotheses) / len(all_hypotheses)
                           if all_hypotheses else 0.0),
        "hypotheses_p95": _p95(all_hypotheses),
        "wall_seconds": total_wall,
        "execution_mode": "symbolic",
    }


def _evaluate_neural(workspace: str | Path, checkpoint: str,
                     suites: dict[str, list[C1Task]]) -> dict[str, Any] | None:
    path = Path(workspace)
    if not (path / "workspace.json").exists():
        return None
    from seedcode.teaching import PersistentStudent
    student = PersistentStudent(path, device="cuda" if torch.cuda.is_available() else "cpu")
    student._verify_checkpoint(checkpoint)
    student._load_checkpoint(checkpoint)
    student.model.eval()
    suite_outputs = {}
    start_all = time.perf_counter()
    for suite, tasks in suites.items():
        start = time.perf_counter()
        correct = 0
        false_answers = 0
        failures = []
        for task in tasks:
            generated, _ = greedy_answer(student.model, student.tokenizer, task.prompt, 8)
            prediction = generated.strip() if generated is not None else None
            if task.expected is None:
                ok = prediction is None
                if prediction is not None:
                    false_answers += 1
            else:
                ok = prediction == task.expected
            correct += int(ok)
            if not ok and len(failures) < 4:
                failures.append({"id": task.id, "expected": task.expected,
                                 "prediction": prediction})
        duration = time.perf_counter() - start
        suite_outputs[suite] = {
            "accuracy": correct / len(tasks) if tasks else 0.0,
            "correct": correct, "total": len(tasks),
            "false_answers": false_answers,
            "wall_seconds": duration, "failures": failures,
        }
    solvable = [suite for suite in suites
                if suite not in ("no_solution", "teaching", "ambiguous")]
    solvable_correct = sum(suite_outputs[s]["correct"] for s in solvable)
    solvable_total = sum(suite_outputs[s]["total"] for s in solvable)
    return {
        "checkpoint": checkpoint,
        "suites": suite_outputs,
        "solvable_accuracy": solvable_correct / solvable_total if solvable_total else 0.0,
        "no_solution_abstention": suite_outputs["no_solution"]["accuracy"],
        "false_answers_on_unsolvable": suite_outputs["no_solution"]["false_answers"],
        "wall_seconds": time.perf_counter() - start_all,
        "execution_mode": "neural",
    }


def _evaluate_hybrid(rule: PatternRule, workspace: str | Path, checkpoint: str,
                     suites: dict[str, list[C1Task]], *, confidence_threshold: float = 5.0) -> dict[str, Any]:
    from seedcode.teaching import PersistentStudent
    student = PersistentStudent(Path(workspace), device="cuda" if torch.cuda.is_available() else "cpu")
    student._verify_checkpoint(checkpoint)
    student._load_checkpoint(checkpoint)
    student.model.eval()
    suite_outputs = {}
    start_all = time.perf_counter()
    for suite, tasks in suites.items():
        correct = fallbacks = false_answers = 0
        for task in tasks:
            symbolic = execute_rule(rule, task.sequence)
            prediction = symbolic["prediction"]
            mode = "symbolic"
            margin = None
            if prediction is None:
                ids = student.tokenizer.encode(task.prompt)
                if student.tokenizer.unk_id not in ids:
                    with torch.no_grad():
                        x = torch.tensor([ids], device=student.device)
                        logits, _ = student.model(x)
                        top = torch.topk(logits[0, -1], 2).values
                        margin = float((top[0] - top[1]).detach().cpu())
                    if margin >= confidence_threshold:
                        generated, _ = greedy_answer(student.model, student.tokenizer,
                                                     task.prompt, 8)
                        prediction = generated.strip() if generated is not None else None
                        mode = "neural_fallback"
                        fallbacks += 1
            if task.expected is None:
                ok = prediction is None
                if prediction is not None:
                    false_answers += 1
            else:
                ok = prediction == task.expected
            correct += int(ok)
        suite_outputs[suite] = {
            "accuracy": correct / len(tasks) if tasks else 0.0,
            "correct": correct, "total": len(tasks),
            "neural_fallbacks": fallbacks,
            "false_answers": false_answers,
        }
    solvable = [suite for suite in suites
                if suite not in ("no_solution", "teaching", "ambiguous")]
    solvable_correct = sum(suite_outputs[s]["correct"] for s in solvable)
    solvable_total = sum(suite_outputs[s]["total"] for s in solvable)
    return {
        "suites": suite_outputs,
        "solvable_accuracy": solvable_correct / solvable_total if solvable_total else 0.0,
        "no_solution_abstention": suite_outputs["no_solution"]["accuracy"],
        "ambiguous_abstention": suite_outputs.get("ambiguous", {}).get("accuracy", 0.0),
        "false_answers_on_unsolvable": suite_outputs["no_solution"]["false_answers"],
        "wall_seconds": time.perf_counter() - start_all,
        "execution_mode": "hybrid_symbolic_then_confident_neural_fallback",
        "neural_confidence_threshold": confidence_threshold,
        "neural_fallback_count": sum(v["neural_fallbacks"] for v in suite_outputs.values()),
    }


def _evaluate_shortcut_baselines(suites: dict[str, list[C1Task]]) -> dict[str, Any]:
    outputs = {}
    for family in ("copy_first", "copy_last", "majority"):
        rule = PatternRule(
            name=f"deterministic_shortcut_{family}", family=family,
            variables={"sequence": "list[symbol]"},
            relationships=[f"next_symbol = {family}(sequence)"],
            constraints=["no abstraction of periodic relationships"],
            procedure=family, source="deterministic_shortcut_baseline",
            evidence={"purpose": "shortcut control"})
        evaluation = _evaluate_rule(rule, suites)
        outputs[family] = {
            "solvable_accuracy": evaluation["solvable_accuracy"],
            "no_solution_abstention": evaluation["no_solution_abstention"],
            "false_answers_on_unsolvable": evaluation["false_answers_on_unsolvable"],
            "suites": {k: {"accuracy": v["accuracy"], "correct": v["correct"],
                           "total": v["total"]}
                       for k, v in evaluation["suites"].items()},
        }
    return outputs


def run_c1_poc(workspace: str | Path, *, neural_workspace: str | Path | None = None,
               neural_checkpoint: str = "v000015", seed: int = 9501) -> dict[str, Any]:
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    suites = build_c1_suites(seed)
    excluded_overlaps = 0
    if neural_workspace is not None:
        lessons_dir = Path(neural_workspace) / "lessons"
        if lessons_dir.exists():
            forbidden = []
            for path in sorted(lessons_dir.glob("*.json")):
                record = json.loads(path.read_text(encoding="utf-8"))
                forbidden.append(record["prompt"])
            exact = set(forbidden)
            normalized = {normalize_prompt(prompt) for prompt in forbidden}
            for suite in list(suites):
                kept = [task for task in suites[suite]
                        if task.prompt not in exact
                        and normalize_prompt(task.prompt) not in normalized]
                excluded_overlaps += len(suites[suite]) - len(kept)
                suites[suite] = kept
    teaching = [(task.sequence, task.expected) for task in suites["teaching"]]
    if len(teaching) < 2:
        raise ValueError("Need at least two disjoint teaching/verification examples")
    split_index = max(1, len(teaching) // 2)
    discovery_examples = teaching[:split_index]
    verification_examples = teaching[split_index:]
    assert not (set(discovery_examples) & set(verification_examples))
    teacher_rule = teacher_periodic_rule({
        "method": "explicit teacher-supplied periodic schema",
        "constrained_period_search": True,
    })
    teacher_eval = _evaluate_rule(teacher_rule, suites)
    teacher_eval["rule_storage_bytes"] = rule_storage_bytes(teacher_rule)
    teacher_eval["discovery_candidates"] = 0

    discovery = discover_pattern_rule(
        discovery_examples, verification_examples=verification_examples,
        max_period=MAX_PERIOD)
    discovered_eval = _evaluate_rule(discovery.rule, suites)
    discovered_eval["rule_storage_bytes"] = rule_storage_bytes(discovery.rule)
    discovered_eval["discovery_candidates"] = discovery.candidates_evaluated
    discovered_eval["discovery_wall_seconds"] = discovery.wall_seconds
    discovered_eval["discovery_family_scores"] = discovery.candidate_family_scores
    discovered_eval["rule"] = discovery.rule.to_dict()

    thresholds = dict(C1_THRESHOLDS)
    c_passes = (
        discovered_eval["solvable_accuracy"] >= thresholds["overall_solvable_accuracy_min"]
        and discovered_eval["no_solution_abstention"] >= thresholds["no_solution_abstention_min"]
        and discovered_eval["ambiguous_abstention"] >= thresholds["ambiguous_abstention_min"]
        and discovered_eval["false_answers_on_unsolvable"]
        / max(discovered_eval["suites"]["no_solution"]["total"], 1)
        <= thresholds["false_answer_on_unsolvable_max"]
        and discovered_eval["hypotheses_avg"] <= thresholds["average_inference_hypotheses_max"]
        and discovered_eval["discovery_candidates"] <= thresholds["discovery_candidates_max"]
        and discovered_eval["rule_storage_bytes"] <= thresholds["rule_storage_bytes_max"]
    )
    neural_eval = None
    if neural_workspace is not None:
        neural_eval = _evaluate_neural(neural_workspace, neural_checkpoint, suites)
        if neural_eval is not None:
            neural_eval["checkpoint_storage_bytes"] = (
                Path(neural_workspace) / "checkpoints" / neural_checkpoint / "model.pt"
            ).stat().st_size

    if c_passes and neural_workspace is not None and neural_eval is not None:
        hybrid = _evaluate_hybrid(discovery.rule, neural_workspace, neural_checkpoint, suites)
        hybrid.update({"status": "executed_c_passed_thresholds", "executed": True})
    elif c_passes:
        hybrid = {"status": "not_run_no_neural_student", "executed": False}
    else:
        hybrid = {"status": "not_run_c_failed_thresholds", "executed": False,
                  "reason": "C did not meet predeclared success thresholds"}

    output = {
        "schema_version": "c1-cognitive-pattern-poc-v1",
        "seed": seed,
        "thresholds": thresholds,
        "dataset_counts": {suite: len(tasks) for suite, tasks in suites.items()},
        "excluded_neural_training_overlaps": excluded_overlaps,
        "solver_verification": {
            "passed": True,
            "total_tasks": sum(len(tasks) for tasks in suites.values()),
        },
        "methods": {
            "B_teacher_supplied_rule": teacher_eval,
            "C_automatically_discovered_rule": discovered_eval,
            "A_weights_only_existing_student": neural_eval,
            "D_hybrid_neural_explicit": hybrid,
        },
        "shortcut_baselines": _evaluate_shortcut_baselines(suites),
        "c_passes_thresholds": c_passes,
        "comparison": {
            "B_vs_C_solvable_accuracy_delta": (
                teacher_eval["solvable_accuracy"] - discovered_eval["solvable_accuracy"]),
            "A_vs_C_solvable_accuracy_delta": (
                neural_eval["solvable_accuracy"] - discovered_eval["solvable_accuracy"]
                if neural_eval else None),
        },
    }
    _atomic_write_json(workspace / "c1_poc_results.json", output)
    (workspace / "discovered_rule.json").write_text(
        json.dumps(discovery.rule.to_dict(), indent=2) + "\n", encoding="utf-8")
    _atomic_write_json(workspace / "teacher_rule.json", teacher_rule.to_dict())
    _atomic_write_json(workspace / "suites.json", {
        suite: [{"id": t.id, "prompt": t.prompt, "sequence": t.sequence,
                 "expected": t.expected} for t in tasks]
        for suite, tasks in suites.items()
    })
    return output
