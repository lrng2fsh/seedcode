"""Procedural scalar expressions: disjoint operator-pair holdout and independent oracles."""
from __future__ import annotations

import itertools
import random
import operator
from dataclasses import dataclass

from seedcode.evaluation.examination import Task, score_task
from seedcode.training.recovery_data import RecoveryExample
from seedcode.training.structured_ir import compile_ir

OPS = {"add": operator.add, "sub": operator.sub, "mul": operator.mul, "neg": operator.neg}
# Each operation occurs in training, but these ordered parent/child pairs never do.
HELD_OUT = frozenset({("mul", "add"), ("sub", "mul"), ("neg", "sub"), ("add", "neg")})
PAIRS = tuple(itertools.product(OPS, repeat=2))
TRAIN_PAIRS = tuple(p for p in PAIRS if p not in HELD_OUT)
NAMES = ("x", "value", "amount", "quantity")


@dataclass(frozen=True)
class Example:
    task: Task
    row: RecoveryExample
    depth: int
    pair: tuple[str, ...]


def _apply(op, value, n):
    return OPS[op](value) if op == "neg" else OPS[op](value, n)


def _expression(op, child, n):
    return f"{op}({child})" if op == "neg" else f"{op}({child},{n})"


def _phrase(op, child, n, style):
    if style == 0:
        return {"add": f"add {n} to {child}", "sub": f"subtract {n} from {child}",
                "mul": f"multiply {child} by {n}", "neg": f"negate {child}"}[op]
    if style == 1:
        return {"add": f"increase {child} by {n}", "sub": f"decrease {child} by {n}",
                "mul": f"scale {child} by {n}", "neg": f"reverse the sign of {child}"}[op]
    return {"add": f"the sum of {child} and {n}", "sub": f"{child} minus {n}",
            "mul": f"the product of {child} and {n}", "neg": f"the negative of {child}"}[op]


def procedural(split, seed, count):
    """Audit uses withheld structures, numbers and phrasing; never called during fitting."""
    if split not in ("train", "development", "audit") or count < 4:
        raise ValueError("Invalid procedural split/count")
    rng = random.Random(seed)
    pairs = (tuple((op,) for op in OPS) + TRAIN_PAIRS if split == "train"
             else TRAIN_PAIRS if split == "development" else tuple(sorted(HELD_OUT)))
    bounds = {"train": (2, 79), "development": (80, 129), "audit": (130, 199)}[split]
    examples, seen = [], set()
    attempts = 0
    while len(examples) < count:
        attempts += 1
        if attempts > count * 200:
            raise ValueError("Exhausted procedural examples")
        pair = rng.choice(pairs) if split == "train" else pairs[len(examples) % len(pairs)]
        x = rng.choice(NAMES)
        # Don't use equal literals: disambiguates copy-slot labels.
        a, b = rng.sample(range(bounds[0], bounds[1]+1), 2)
        style = rng.randrange(2) if split == "train" else 2
        expr, phrase = x, x
        for i, op in enumerate(reversed(pair)):
            n = (a, b)[i]
            expr = _expression(op, expr, n)
            phrase = _phrase(op, phrase, n, style)
            if i == 0 and len(pair) > 1:
                phrase = f"({phrase})"
        instruction = ("Return " if style == 2 else "Compute ") + phrase + "."
        task = Task(f"{split}-{len(examples)}", "composition" if len(pair) > 1 else "primitive",
                    (x,), instruction, ())
        if task.prompt in seen:
            continue
        inputs = [-17, -1, 0, 1, 19, a, b] + [rng.randint(-50,50) for _ in range(5)]
        cases = []
        for v in inputs:
            expected = v
            for i, op in enumerate(reversed(pair)):
                expected = _apply(op, expected, (a,b)[i])
            cases.append(((v,), expected))
        task = Task(task.id, task.skill, task.parameters, task.instruction, tuple(cases))
        row = RecoveryExample(task.skill, task.prompt, compile_ir(expr))
        if not score_task(task, row.body)["passed"]:
            raise ValueError("Procedural reference disagrees with independent oracle")
        seen.add(task.prompt)
        examples.append(Example(task, row, len(pair), pair))
    return examples
