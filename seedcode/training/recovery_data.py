"""Versioned, reversible code tokenization and an independently verified curriculum.

No audit task generator is imported or used to build these examples.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from seedcode.evaluation.restricted_python import parse_function, run_function

SPECIAL = ("<PAD>", "<BOS>", "<EOS>", "<UNK>")
CHARS = tuple(chr(i) for i in range(32, 127)) + ("\n", "\t", "\r")
# Fixed vocabulary, no fitting on held-out data. Both tokenizer arms have the
# same output dimension; decimal digits remain individual tokens.
PIECES = ("    ", "return", "def", "solve", "else", "if", "for", "in", "sum",
          "len", "min", "max", "abs", "range", "xs", ">=", "<=", "==", "!=", "//", "+=")


class RecoveryTokenizer:
    def __init__(self, mode="char"):
        if mode not in ("char", "python"):
            raise ValueError("Unknown tokenization mode")
        self.mode = mode
        self.vocab = SPECIAL + CHARS + PIECES
        self.ids = {s: i for i, s in enumerate(self.vocab)}
        self.pad, self.bos, self.eos, self.unk = range(4)
        self.pieces = sorted(PIECES, key=len, reverse=True)

    def encode(self, text):
        result = []
        i = 0
        while i < len(text):
            piece = None
            if self.mode == "python":
                for candidate in self.pieces:
                    if not text.startswith(candidate, i):
                        continue
                    end = i + len(candidate)
                    if candidate.isalpha() and (
                        (i and (text[i-1].isalnum() or text[i-1] == "_")) or
                        (end < len(text) and (text[end].isalnum() or text[end] == "_"))
                    ):
                        continue
                    piece = candidate
                    break
            piece = piece or text[i]
            result.append(self.ids.get(piece, self.unk))
            i += len(piece)
        return result

    def decode(self, tokens):
        for token in tokens:
            if not 4 <= token < len(self.vocab) or (
                    self.mode == "char" and token >= 4 + len(CHARS)):
                raise ValueError("Non-text token")
        return "".join(self.vocab[token] for token in tokens)


@dataclass(frozen=True)
class RecoveryExample:
    family: str
    prompt: str
    body: str


def _build(family, instruction, parameters, body, oracle, cases):
    prompt = f"# {instruction}\ndef solve({', '.join(parameters)}):\n"
    body = body.rstrip("\n") + "\n"
    # Reference programs are verified by the same restricted interpreter as the
    # audit, against independent Python arithmetic/list oracles. No exec/eval.
    fn = parse_function(prompt + body, "solve", parameters)
    for args in cases:
        actual, expected = run_function(fn, args), oracle(*args)
        if type(actual) is not type(expected) or actual != expected:
            raise ValueError(f"Invalid generated training reference: {instruction}")
    return RecoveryExample(family, prompt, body)


def corpus(split, scale="expanded"):
    """Disjoint constants, instruction phrasing, and separate evaluation data."""
    if split not in ("train", "validation") or scale not in ("compact", "expanded"):
        raise ValueError("Unsupported split or scale")
    train = split == "train"
    constants = list(range(-9, 0)) + list(range(20, 80)) if train else list(range(80, 90))
    rng = random.Random(1917 if train else 8191)
    rows = []
    for k in constants:
        numbers = [k-1, k, k+1, -101, -1, 0, 1, 101]
        pairs = [(x, rng.randint(-100, 100)) for x in numbers]
        lists = [[], [k], [k-1, k, k+1, k+1], [-2, -1, 0, 1, 2],
                 [rng.randint(-100, 100) for _ in range(12)]]
        specs = [
            ("arithmetic", ("a", "b"), f"    return a * {k} + b",
             lambda a, b: a*k+b, pairs,
             [f"Multiply a by {k} and add b.", f"Scale a by {k}, then add b.",
              f"Add b after multiplying a by {k}.", f"Compute the product of a and {k} plus b.", f"First multiply a by {k}; next add b."],
             f"Add b to the product of a and {k}."),
            ("arithmetic", ("x",), f"    return x + {k}",
             lambda x: x+k, [(x,) for x in numbers],
             [f"Increase x by {k}.", f"Compute x plus {k}.",
              f"Add {k} to the value x.", f"Offset x by {k}.", f"Sum x and {k}."],
             f"Calculate the total of {k} and x."),
            ("conditionals", ("x",), f"    return x if x >= {k} else -x",
             lambda x: x if x >= k else -x, [(x,) for x in numbers],
             [f"Keep x at or above {k}; negate smaller x.", f"Negate x only when below {k}.",
              f"Keep x unless it is smaller than {k}, then negate it.", f"Apply a sign flip below {k}.", f"Change the sign of x when x is below {k}."],
             f"Negate values below {k}, keep all other x."),
            ("conditionals", ("x",), f"    return max(x, {k})",
             lambda x: max(x,k), [(x,) for x in numbers],
             [f"Choose the larger of x and {k}.", f"Clamp x to a minimum of {k}.",
              f"Ensure x is at least {k}.", f"Raise x to {k} if it is smaller.", f"Take the maximum of x and {k}."],
             f"Find the higher value between {k} and x."),
            ("algorithms", ("xs",), f"    n = 0\n    for v in xs:\n        if v > {k}:\n            n = n + 1\n    return n",
             lambda xs: sum(v>k for v in xs), [(x,) for x in lists],
             [f"Count items above {k}.", f"How many values exceed {k}?",
              f"Count elements strictly larger than {k}.", f"Tally numbers greater than {k}.", f"Number of items bigger than {k}."],
             f"Compute the number of entries exceeding {k}."),
            ("algorithms", ("xs",), f"    n = 0\n    for v in xs:\n        if v < {k}:\n            n = n + 1\n    return n",
             lambda xs: sum(v<k for v in xs), [(x,) for x in lists],
             [f"Count items below {k}.", f"How many values are under {k}?",
              f"Count elements strictly smaller than {k}.", f"Tally numbers less than {k}.", f"Number of items smaller than {k}."],
             f"Compute the number of entries below {k}."),
        ]
        for family, params, body, oracle, cases, forms, heldout in specs:
            # Verify immediately while the loop's k is bound to this example.
            for form in forms if train else [heldout]:
                rows.append(_build(family, form, params, body, oracle, cases))
    list_cases = [([],), ([0],), ([-3, -1, 2, 4, 4],), ([5, 1, -2],)]
    for name, body, oracle in [
        ("total", "    return sum(xs)", sum),
        ("size", "    return len(xs)", len),
        ("minimum (zero for an empty list)", "    return min(xs) if xs else 0", lambda xs: min(xs) if xs else 0),
        ("maximum (zero for an empty list)", "    return max(xs) if xs else 0", lambda xs: max(xs) if xs else 0),
        ("positive total", "    n = 0\n    for v in xs:\n        if v > 0:\n            n = n + v\n    return n", lambda xs: sum(v for v in xs if v>0)),
        ("even count", "    n = 0\n    for v in xs:\n        if v % 2 == 0:\n            n = n + 1\n    return n", lambda xs: sum(v%2==0 for v in xs)),
    ]:
        for form in (["Calculate the", "Compute the", "Find the", "Give the"] if train else ["Determine the", "Evaluate the"]):
            rows.append(_build("sequences", f"{form} {name} of xs.", ("xs",), body, oracle, list_cases))
    if len({r.prompt for r in rows}) != len(rows):
        raise ValueError("Duplicate curriculum prompts")
    if train and scale == "compact":
        # Nested deterministic stratified subset, not a different task generator.
        groups = {f: [r for r in rows if r.family == f] for f in sorted({r.family for r in rows})}
        rows = [r for group in groups.values() for r in rng.sample(group, min(64, len(group)))]
    return rows


def memory_examples():
    """Tiny in-sample smoke set; deliberately NOT a generalization benchmark."""
    return [
        _build("arithmetic", "Add two.", ("x",), "    return x + 2", lambda x: x+2, [(0,), (4,), (-3,)]),
        _build("arithmetic", "Double x.", ("x",), "    return x * 2", lambda x: x*2, [(0,), (4,), (-3,)]),
        _build("sequences", "Find the total.", ("xs",), "    return sum(xs)", sum, [([],), ([1, 2],)]),
        _build("conditionals", "Absolute x.", ("x",), "    return abs(x)", abs, [(0,), (4,), (-3,)]),
    ]
