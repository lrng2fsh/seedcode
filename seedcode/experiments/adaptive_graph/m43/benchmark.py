"""M4.3 representation and rule-generalization diagnostic benchmark."""
from __future__ import annotations

import hashlib
import random
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from seedcode.neural_graph.schema import canonical_json

PATTERN_REGIMES = ("partial_period", "variable_offset", "unseen_symbol", "adversarial_copy_fails")
SEQUENCE_REGIMES = ("interpolation", "unseen_operands", "unseen_step_sizes",
                    "extrapolation", "unseen_rule_composition")
SPLITS = ("train", "development", "audit", "final")
ALL_ALPHABET = "abcdefghijklmnopqrstuvwxyz"


@dataclass(frozen=True)
class M43Task:
    id: str
    family: str
    regime: str
    prompt: str
    answer: str
    metadata: tuple[tuple[str, Any], ...] = ()


@dataclass
class M43TaskSet:
    tasks: dict[str, dict[str, tuple[M43Task, ...]]]
    train_text: str
    dataset_sha256: str


def parse_pattern_values(prompt: str) -> list[str]:
    match = re.fullmatch(r"PATTERN: ([a-z]+) -> NEXT: ", prompt)
    if not match:
        raise ValueError("Unrecognized pattern prompt")
    return list(match.group(1))


def parse_sequence_values(prompt: str) -> list[int]:
    match = re.fullmatch(r"SEQ: (-?[0-9]+(?: -?[0-9]+)*) -> NEXT: ", prompt)
    if not match:
        raise ValueError("Unrecognized sequence prompt")
    return [int(part) for part in match.group(1).split()]


def final_sequence_rule(values: list[int]) -> dict[str, Any]:
    diffs = [b - a for a, b in zip(values, values[1:])]
    if not diffs:
        raise ValueError("Sequence requires at least two values")
    if all(diff == diffs[0] for diff in diffs):
        step = diffs[-1]
        return {"kind": "linear", "step": step, "next": values[-1] + step}
    second = [b - a for a, b in zip(diffs, diffs[1:])]
    if second and all(diff == second[0] for diff in second):
        next_diff = diffs[-1] + second[-1]
        return {"kind": "quadratic", "second_difference": second[-1],
                "next": values[-1] + next_diff}
    raise ValueError("Unsupported sequence rule")


def solve_pattern(task: M43Task) -> str:
    values = parse_pattern_values(task.prompt)
    for period in range(1, len(values)):
        if all(values[i] == values[i - period] for i in range(period, len(values))):
            return values[-period]
    raise ValueError("No periodic completion found")


def solve_sequence(task: M43Task) -> str:
    return str(final_sequence_rule(parse_sequence_values(task.prompt))["next"])


SOLVERS = {"pattern_recognition": solve_pattern, "sequence_prediction": solve_sequence}


def reference_sequence_reasoning(task: M43Task) -> str:
    rule = final_sequence_rule(parse_sequence_values(task.prompt))
    if rule["kind"] == "linear":
        step = rule["step"]
        sign = "+" if step >= 0 else ""
        return f"STEP={sign}{step} ANSWER={rule['next']}"
    return f"D2={rule['second_difference']} ANSWER={rule['next']}"


def sequence_action_ir(task: M43Task) -> str:
    values = parse_sequence_values(task.prompt)
    rule = final_sequence_rule(values)
    last = f"num({len(values) - 1})"
    previous = f"num({len(values) - 2})"
    if rule["kind"] == "linear":
        return f"add({last},sub({last},{previous}))"
    before_previous = f"num({len(values) - 3})"
    d_last = f"sub({last},{previous})"
    d_previous = f"sub({previous},{before_previous})"
    return f"add({last},add({d_last},sub({d_last},{d_previous})))"


def _primitive_pattern(pattern: str) -> bool:
    for period in range(1, len(pattern)):
        if len(pattern) % period == 0 and pattern == pattern[:period] * (len(pattern) // period):
            return False
    return True


def _pattern_candidate(rng: random.Random, alphabet: str, regime: str) -> dict[str, Any]:
    for _ in range(10000):
        period = rng.choice((3, 4))
        pattern = "".join(rng.choice(alphabet) for _ in range(period))
        if len(set(pattern)) < 2 or not _primitive_pattern(pattern):
            continue
        if regime == "partial_period":
            phase, length = 0, 2 * period - 1
        elif regime == "variable_offset":
            phase, length = rng.randrange(1, period), 2 * period - 1
        elif regime == "unseen_symbol":
            phase, length = rng.randrange(period), 2 * period - 1
        elif regime == "adversarial_copy_fails":
            phase, length = rng.randrange(period), 2 * period - 1
        else:
            raise ValueError(f"Unknown pattern regime: {regime}")
        sequence = "".join(pattern[(phase + i) % period] for i in range(length))
        answer = pattern[(phase + length) % period]
        if answer == sequence[0] or answer == sequence[-1]:
            continue
        if regime == "adversarial_copy_fails":
            majority = Counter(sequence).most_common(1)[0][0]
            if answer == majority:
                continue
        return {"sequence": sequence, "answer": answer, "pattern": pattern,
                "phase": phase, "length": length}
    raise ValueError("Could not generate constrained pattern task")


def _sequence_candidate(rng: random.Random, regime: str) -> dict[str, Any]:
    if regime == "interpolation":
        start, step, length, kind = rng.randint(1, 20), rng.randint(1, 5), 5, "linear"
    elif regime == "unseen_operands":
        start, step, length, kind = rng.randint(100, 150), rng.randint(1, 5), 5, "linear"
    elif regime == "unseen_step_sizes":
        start, step, length, kind = rng.randint(1, 20), rng.randint(7, 9), 5, "linear"
    elif regime == "extrapolation":
        start, step, length, kind = rng.randint(1, 20), rng.randint(1, 5), 9, "linear"
    elif regime == "unseen_rule_composition":
        start, step, length, kind = rng.randint(1, 10), rng.randint(1, 4), 5, "quadratic"
    else:
        raise ValueError(f"Unknown sequence regime: {regime}")
    if kind == "linear":
        values = [start + i * step for i in range(length)]
        answer = start + length * step
        metadata = {"kind": kind, "start": start, "step": step, "length": length}
    else:
        second = rng.randint(1, 3)
        # Constant second difference: v_i = start + step*i + second*i*(i-1)/2.
        values = [start + step * i + second * i * (i - 1) // 2 for i in range(length)]
        answer = start + step * length + second * length * (length - 1) // 2
        metadata = {"kind": kind, "start": start, "step": step,
                    "second_difference": second, "length": length}
    return {"values": values, "answer": answer, "metadata": metadata}


def generate_tasks(split: str, seed: int, counts: dict[str, int],
                   *, include_unseen_symbols: bool = True) -> dict[str, tuple[M43Task, ...]]:
    rng = random.Random(seed)
    result: dict[str, tuple[M43Task, ...]] = {}
    if split == "train":
        pattern_regimes = ("partial_period", "variable_offset")
        sequence_regimes = ("interpolation",)
    else:
        pattern_regimes = PATTERN_REGIMES
        sequence_regimes = SEQUENCE_REGIMES
    for regime in pattern_regimes:
        alphabet = "ghijkl" if regime == "unseen_symbol" else "abcdef"
        if not include_unseen_symbols and regime == "unseen_symbol":
            alphabet = "abcdef"
        items = []
        local = set()
        for index in range(counts.get("pattern", 20)):
            for _ in range(10000):
                candidate = _pattern_candidate(rng, alphabet, regime)
                prompt = f"PATTERN: {candidate['sequence']} -> NEXT: "
                if prompt not in local:
                    break
            else:
                raise ValueError("Pattern uniqueness failure")
            local.add(prompt)
            items.append(M43Task(
                id=f"{split}-pattern-{regime}-{len(items)}",
                family="pattern_recognition", regime=regime, prompt=prompt,
                answer=candidate["answer"],
                metadata=(("pattern", candidate["pattern"]),
                          ("phase", candidate["phase"]),
                          ("length", candidate["length"]))))
        result[f"pattern:{regime}"] = tuple(items)
    for regime in sequence_regimes:
        items = []
        local = set()
        for _ in range(counts.get("sequence", 20)):
            for _ in range(10000):
                candidate = _sequence_candidate(rng, regime)
                prompt = "SEQ: " + " ".join(str(v) for v in candidate["values"]) + " -> NEXT: "
                if prompt not in local:
                    break
            else:
                raise ValueError("Sequence uniqueness failure")
            local.add(prompt)
            items.append(M43Task(
                id=f"{split}-sequence-{regime}-{len(items)}",
                family="sequence_prediction", regime=regime, prompt=prompt,
                answer=str(candidate["answer"]),
                metadata=tuple(sorted(candidate["metadata"].items()))))
        result[f"sequence:{regime}"] = tuple(items)
    return result


def build_task_set(seeds: dict[str, int], counts: dict[str, int]) -> M43TaskSet:
    if len(set(seeds.values())) != len(seeds):
        raise ValueError("Split seeds must be distinct")
    tasks = {split: generate_tasks(split, seeds[split], counts) for split in SPLITS}
    train_text = "\n".join(
        task.prompt + task.answer
        for items in tasks["train"].values() for task in items)
    payload = {
        split: {regime: [
            {"id": t.id, "prompt": t.prompt, "answer": t.answer,
             "metadata": list(t.metadata)} for t in items]
            for regime, items in regimes.items()}
        for split, regimes in tasks.items()
    }
    digest = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    return M43TaskSet(tasks=tasks, train_text=train_text, dataset_sha256=digest)


def verify_solvers(tasks: dict[str, dict[str, tuple[M43Task, ...]]]) -> dict[str, Any]:
    total = correct = 0
    failures = []
    by_regime: dict[str, dict[str, int]] = {}
    for split, regimes in tasks.items():
        for regime_key, items in regimes.items():
            family = ("pattern_recognition" if regime_key.startswith("pattern:")
                      else "sequence_prediction")
            bucket = by_regime.setdefault(f"{split}:{regime_key}", {"correct": 0, "total": 0})
            for task in items:
                total += 1
                bucket["total"] += 1
                try:
                    predicted = SOLVERS[family](task)
                except Exception as exc:  # pragma: no cover - diagnostic reporting
                    predicted = f"ERROR:{exc}"
                if predicted == task.answer:
                    correct += 1
                    bucket["correct"] += 1
                elif len(failures) < 20:
                    failures.append({"id": task.id, "prompt": task.prompt,
                                     "expected": task.answer, "predicted": predicted})
    return {"passed": not failures, "total": total, "correct": correct,
            "accuracy": correct / total if total else 0.0,
            "by_split_regime": by_regime, "failures": failures}


def _edit_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def first_character_copy(task: M43Task) -> str:
    if task.family == "pattern_recognition":
        return parse_pattern_values(task.prompt)[0]
    return ""


def last_value_copy(task: M43Task) -> str:
    if task.family == "sequence_prediction":
        return str(parse_sequence_values(task.prompt)[-1])
    values = parse_pattern_values(task.prompt)
    return values[-1]


def majority_baseline(task: M43Task, train_tasks: list[M43Task]) -> str:
    same_family = [item.answer for item in train_tasks if item.family == task.family]
    if not same_family:
        return ""
    return Counter(same_family).most_common(1)[0][0]


def nearest_neighbor_baseline(task: M43Task, train_tasks: list[M43Task]) -> str:
    candidates = [item for item in train_tasks if item.family == task.family]
    if not candidates:
        return ""
    best = min(candidates, key=lambda item: (_edit_distance(task.prompt, item.prompt), item.id))
    return best.answer


def baseline_predictions(train_tasks: list[M43Task], eval_tasks: list[M43Task]) -> dict[str, Any]:
    baselines = {
        "first_character_copy": lambda task: first_character_copy(task),
        "last_value_copy": lambda task: last_value_copy(task),
        "majority_answer": lambda task: majority_baseline(task, train_tasks),
        "nearest_neighbor_memorization": lambda task: nearest_neighbor_baseline(task, train_tasks),
    }
    report = {}
    for name, predictor in baselines.items():
        correct = 0
        by_family: dict[str, dict[str, int]] = {}
        failures = []
        for task in eval_tasks:
            predicted = predictor(task)
            bucket = by_family.setdefault(task.family, {"correct": 0, "total": 0})
            bucket["total"] += 1
            if predicted == task.answer:
                correct += 1
                bucket["correct"] += 1
            elif len(failures) < 5:
                failures.append({"id": task.id, "prompt": task.prompt,
                                 "expected": task.answer, "predicted": predicted})
        for bucket in by_family.values():
            bucket["accuracy"] = bucket["correct"] / max(bucket["total"], 1)
        report[name] = {
            "accuracy": correct / len(eval_tasks) if eval_tasks else 0.0,
            "correct": correct, "total": len(eval_tasks),
            "by_family": by_family, "failures": failures,
        }
    return report
