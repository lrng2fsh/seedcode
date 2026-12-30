"""Deterministic rule-based reference solvers for M4.2 task families."""
from __future__ import annotations

import ast
import re

from seedcode.experiments.adaptive_graph.m41.tasks import TASK_FAMILIES


def solve_pattern(task) -> str:
    match = re.fullmatch(r"PATTERN: ([a-z]+) -> NEXT: ", task.prompt)
    if not match:
        raise ValueError("Unrecognized pattern prompt")
    sequence = match.group(1)
    period = None
    for candidate in range(1, len(sequence) // 2 + 1):
        if len(sequence) % candidate:
            continue
        if all(sequence[i] == sequence[i % candidate] for i in range(len(sequence))):
            period = candidate
            break
    if period is None:
        raise ValueError("No repeating period found")
    pattern = sequence[:period]
    next_count = 1 if task.difficulty < 3 else 2
    return (pattern * 3)[:next_count]


def solve_sequence(task) -> str:
    match = re.fullmatch(r"SEQ: (-?[0-9]+(?: -?[0-9]+)*) -> NEXT: ", task.prompt)
    if not match:
        raise ValueError("Unrecognized sequence prompt")
    values = [int(part) for part in match.group(1).split()]
    diffs = [b - a for a, b in zip(values, values[1:])]
    if all(diff == diffs[0] for diff in diffs):
        return str(values[-1] + diffs[-1])
    second = [b - a for a, b in zip(diffs, diffs[1:])]
    if second and all(diff == second[0] for diff in second):
        next_diff = diffs[-1] + second[-1]
        return str(values[-1] + next_diff)
    raise ValueError("Unsupported sequence pattern")


def _safe_eval(node):
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value
    if isinstance(node, ast.BinOp):
        left, right = _safe_eval(node.left), _safe_eval(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_safe_eval(node.operand)
    raise ValueError("Unsupported arithmetic expression")


def solve_arithmetic(task) -> str:
    match = re.fullmatch(r"CALC: (.+) = ", task.prompt)
    if not match:
        raise ValueError("Unrecognized arithmetic prompt")
    tree = ast.parse(match.group(1), mode="eval")
    return str(_safe_eval(tree))


def solve_rule_discovery(task) -> str:
    match = re.fullmatch(r"RULE: (.+) -> f\((-?[0-9]+)\) = ", task.prompt)
    if not match:
        raise ValueError("Unrecognized rule prompt")
    pairs = [(int(x), int(y)) for x, y in
             re.findall(r"f\((-?[0-9]+)\)=(-?[0-9]+)", match.group(1))]
    target_x = int(match.group(2))
    for (x1, y1), (x2, y2) in zip(pairs, pairs[1:]):
        if x2 != x1 and (y2 - y1) % (x2 - x1) == 0:
            k = (y2 - y1) // (x2 - x1)
            b = y1 - k * x1
            return str(k * target_x + b)
    raise ValueError("Could not infer rule")


def solve_rule_composition(task) -> str:
    full = re.fullmatch(
        r"COMPOSE: f\(x\)=x\+(-?[0-9]+), g\(x\)=(-?[0-9]+)\*x -> "
        r"f\(g\(f\((-?[0-9]+)\)\)\)= ",
        task.prompt)
    if full:
        a, b, x = int(full.group(1)), int(full.group(2)), int(full.group(3))
        return str(b * (x + a) + a)
    full = re.fullmatch(
        r"COMPOSE: f\(x\)=x\+(-?[0-9]+), g\(x\)=(-?[0-9]+)\*x -> "
        r"f\(g\((-?[0-9]+)\)\)= ",
        task.prompt)
    if full:
        a, b, x = int(full.group(1)), int(full.group(2)), int(full.group(3))
        return str(b * x + a)
    for pattern in (
            r"COMPOSE: f\(x\)=x\+(-?[0-9]+), g\(x\)=(-?[0-9]+)\*x -> "
            r"g\(f\((-?[0-9]+)\)\)= ",
            r"COMPOSE: f\(x\)=x\+(-?[0-9]+), g\(x\)=x\*(-?[0-9]+) -> "
            r"g\(f\((-?[0-9]+)\)\)= "):
        full = re.fullmatch(pattern, task.prompt)
        if full:
            a, b, x = int(full.group(1)), int(full.group(2)), int(full.group(3))
            return str((x + a) * b)
    raise ValueError("Unsupported composition expression")


SOLVERS = {
    "pattern_recognition": solve_pattern,
    "sequence_prediction": solve_sequence,
    "arithmetic": solve_arithmetic,
    "rule_discovery": solve_rule_discovery,
    "rule_composition": solve_rule_composition,
}


def verify_solvers(tasks_by_split) -> dict:
    results = {}
    total = correct = 0
    failures = []
    for split, families in tasks_by_split.items():
        results[split] = {}
        split_total = split_correct = 0
        for family in TASK_FAMILIES:
            family_total = family_correct = 0
            for level, tasks in families[family].items():
                for task in tasks:
                    family_total += 1
                    total += 1
                    try:
                        solved = SOLVERS[family](task) == task.answer
                    except Exception as exc:
                        solved = False
                        if len(failures) < 10:
                            failures.append({"task_id": task.id, "error": str(exc),
                                             "prompt": task.prompt, "expected": task.answer})
                    if solved:
                        family_correct += 1
                        split_correct += 1
                        correct += 1
                    elif len(failures) < 10:
                        failures.append({"task_id": task.id, "family": family,
                                         "prompt": task.prompt, "expected": task.answer,
                                         "solver": SOLVERS[family](task) if False else None})
            split_total += family_total
            results[split][family] = family_correct / max(family_total, 1)
        results[split]["overall"] = split_correct / max(split_total, 1)
    return {
        "total": total, "correct": correct, "accuracy": correct / max(total, 1),
        "by_split_family": results, "failures": failures,
    }
