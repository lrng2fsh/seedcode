"""Independent evaluator tasks/solvers for C2 synthesis experiments."""
from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class C2Task:
    id: str
    family: str
    sequence: tuple[int, ...]
    expected: int | None
    reason: str = ""


def solve_numeric_pattern(sequence: list[int]) -> int:
    values = list(sequence)
    for period in range(1, len(values)):
        if all(values[i] == values[i - period] for i in range(period, len(values))):
            return values[-period]
    raise ValueError("No periodic continuation")


def solve_linear(sequence: list[int]) -> int:
    if len(sequence) < 2:
        raise ValueError("Linear task needs two values")
    return sequence[-1] + (sequence[-1] - sequence[-2])


def solve_quadratic(sequence: list[int]) -> int:
    if len(sequence) < 3:
        raise ValueError("Quadratic task needs three values")
    d1 = sequence[-1] - sequence[-2]
    d0 = sequence[-2] - sequence[-3]
    return sequence[-1] + d1 + (d1 - d0)


def solve_composition(sequence: list[int]) -> int:
    if len(sequence) < 2:
        raise ValueError("Composition task needs two values")
    return sequence[-1] + 2 * (sequence[-1] - sequence[-2])


SOLVERS = {
    "pattern": solve_numeric_pattern,
    "linear": solve_linear,
    "quadratic": solve_quadratic,
    "composition": solve_composition,
}


def _pattern_example(rng: random.Random, *, seen: set[tuple[int, ...]]) -> tuple[tuple[int, ...], int]:
    for _ in range(10000):
        period = rng.choice((2, 3))
        motif = [rng.randint(1, 6) for _ in range(period)]
        if len(set(motif)) < 2:
            continue
        length = rng.choice((2 * period - 1, 2 * period + 1))
        phase = rng.randrange(period)
        sequence = tuple(motif[(phase + i) % period] for i in range(length))
        if sequence in seen:
            continue
        # Require the shortest period to be the motif length (no accidental smaller period).
        if solve_numeric_pattern(list(sequence)) != motif[(phase + length) % period]:
            continue
        seen.add(sequence)
        return sequence, motif[(phase + length) % period]
    raise ValueError("Pattern generation failure")


def _linear_example(rng: random.Random, *, seen: set[tuple[int, ...]],
                    starts=(1, 20), steps=(1, 5), length=5):
    for _ in range(10000):
        start = rng.randint(*starts)
        step = rng.randint(*steps)
        sequence = tuple(start + i * step for i in range(length))
        if sequence in seen:
            continue
        seen.add(sequence)
        return sequence, solve_linear(list(sequence))
    raise ValueError("Linear generation failure")


def _quadratic_example(rng: random.Random, *, seen: set[tuple[int, ...]]):
    for _ in range(10000):
        start, step, second = rng.randint(1, 8), rng.randint(1, 5), rng.randint(1, 3)
        sequence = tuple(start + step * i + second * i * (i - 1) // 2 for i in range(5))
        if sequence in seen:
            continue
        seen.add(sequence)
        return sequence, solve_quadratic(list(sequence))
    raise ValueError("Quadratic generation failure")


def _composition_example(rng: random.Random, *, seen: set[tuple[int, ...]]):
    for _ in range(10000):
        start, step = rng.randint(1, 15), rng.randint(1, 5)
        sequence = tuple(start + step * i for i in range(5))
        if sequence in seen:
            continue
        seen.add(sequence)
        return sequence, solve_composition(list(sequence))
    raise ValueError("Composition generation failure")


def build_c2_benchmark(seed: int = 9601) -> dict:
    rng = random.Random(seed)
    seen: set[tuple[int, ...]] = set()
    training: dict[str, list[tuple[list[int], int]]] = {
        "pattern": [], "linear": [], "quadratic": [], "composition": []
    }
    suites: dict[str, list[C2Task]] = {
        "pattern": [], "linear": [], "quadratic": [], "composition": [],
        "ambiguous": [],
    }
    for _ in range(8):
        for family, generator in (
            ("pattern", lambda: _pattern_example(rng, seen=seen)),
            ("linear", lambda: _linear_example(rng, seen=seen)),
            ("quadratic", lambda: _quadratic_example(rng, seen=seen)),
            ("composition", lambda: _composition_example(rng, seen=seen)),
        ):
            sequence, answer = generator()
            training[family].append((list(sequence), answer))

    for family, generator, count in (
        ("pattern", lambda: _pattern_example(rng, seen=seen), 12),
        ("linear", lambda: _linear_example(rng, seen=seen, starts=(30, 60), steps=(2, 8), length=6), 12),
        ("quadratic", lambda: _quadratic_example(rng, seen=seen), 12),
        ("composition", lambda: _composition_example(rng, seen=seen), 12),
    ):
        for index in range(count):
            sequence, answer = generator()
            # Independent solver verification.
            if SOLVERS[family](list(sequence)) != answer:
                raise ValueError("Evaluator solver mismatch")
            suites[family].append(C2Task(
                id=f"{family}-{index}", family=family, sequence=sequence,
                expected=answer, reason="fresh held-out"))

    # Ambiguous/insufficient evidence examples should cause abstention.
    ambiguous_sequences = [(1,), (7,), (4,), (9,)]
    for index, sequence in enumerate(ambiguous_sequences):
        suites["ambiguous"].append(C2Task(
            id=f"ambiguous-{index}", family="ambiguous", sequence=sequence,
            expected=None, reason="insufficient observed support"))

    # Unsupported sample set for discovery-abstention check: inconsistent targets
    # for identical/short inputs make no single program consistent.
    unsupported = {
        "id": "unsupported-teaching",
        "examples": [([1, 2], 3), ([1, 2], 5), ([2, 4], 6), ([2, 4], 9)],
        "probe": [(5, 6), (3, 3)],
    }
    return {
        "seed": seed,
        "training": training,
        "suites": suites,
        "unsupported_discovery": unsupported,
        "solver_verification": True,
    }
