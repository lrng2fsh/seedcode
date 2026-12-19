"""Versioned, reproducible functional examinations for tiny code models."""
from __future__ import annotations

import ast
import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from seedcode.evaluation.restricted_python import parse_function, run_function, Rejected

VERSION = "python-subset-v1"
SKILLS = ("arithmetic", "conditionals", "sequences", "algorithms")


@dataclass(frozen=True)
class Task:
    id: str
    skill: str
    parameters: tuple[str, ...]
    instruction: str
    cases: tuple

    @property
    def signature(self):
        return "def solve(" + ", ".join(self.parameters) + "):\n"

    @property
    def prompt(self):
        return "# " + self.instruction + "\n" + self.signature


def make_suite(seed: int, variants: int = 4) -> list[Task]:
    """Fresh case values and parameterized tasks; never include in training data."""
    if not 1 <= variants <= 32:
        raise ValueError("variants must be between 1 and 32")
    rng = random.Random(seed)
    tasks = []
    for i in range(variants):
        k = rng.randint(2, 19)
        xs = [-k, -1, 0, 1, k, *[rng.randint(-50, 50) for _ in range(8)]]
        pairs = [(x, rng.randint(-50, 50)) for x in xs] + [(0, 0), (k, k)]
        lists = [[], [0], [-k, k, -k], [k, k], list(reversed(xs[:5]))]
        lists += [[rng.randint(-30, 30) for _ in range(rng.randint(0, 12))]
                  for _ in range(8)]
        sequence_ops = [
            ("Return the sum of the list, or 0 if empty.", sum),
            ("Return the length of the list.", len),
            ("Return the smallest value, or 0 if empty.", lambda x: min(x) if x else 0),
            ("Return the largest value, or 0 if empty.", lambda x: max(x) if x else 0),
        ]
        algorithm_ops = [
            (f"Return the count of values greater than {k}.", lambda x: sum(v > k for v in x)),
            (f"Return the count of values less than {k}.", lambda x: sum(v < k for v in x)),
            ("Return the sum of positive values.", lambda x: sum(v for v in x if v > 0)),
            ("Return the count of even values.", lambda x: sum(v % 2 == 0 for v in x)),
        ]
        seq_instruction, seq_answer = sequence_ops[i % len(sequence_ops)]
        alg_instruction, alg_answer = algorithm_ops[i % len(algorithm_ops)]
        specs = [
            ("arithmetic", ("a", "b"), f"Return a * {k} + b.",
             tuple(((a, b), a*k+b) for a, b in pairs)),
            ("conditionals", ("x",), f"Return x if x >= {k}, otherwise -x.",
             tuple(((x,), x if x >= k else -x) for x in xs)),
            ("sequences", ("xs",), seq_instruction,
             tuple(((x,), seq_answer(x)) for x in lists)),
            ("algorithms", ("xs",), alg_instruction,
             tuple(((x,), alg_answer(x)) for x in lists)),
        ]
        for skill, params, instruction, cases in specs:
            tasks.append(Task(f"{skill}-{i}", skill, params, instruction, cases))
    return tasks


def fingerprint(tasks):
    data = json.dumps([asdict(t) for t in tasks], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256((VERSION + data).encode()).hexdigest()


def same_value(a, b):
    if type(a) is not type(b):
        return False
    if type(a) in (list, tuple):
        return len(a) == len(b) and all(same_value(x, y) for x, y in zip(a, b))
    return a == b


def score_task(task: Task, completion: str):
    source = task.signature + completion
    result = {"id": task.id, "skill": task.skill, "passed": False,
              "syntax_valid": False, "cases_passed": 0, "cases_total": len(task.cases)}
    if len(source) > 2048:
        return {**result, "status": "rejected"}
    try:
        ast.parse(source)
        result["syntax_valid"] = True
        fn = parse_function(source, "solve", task.parameters)
    except SyntaxError:
        return {**result, "status": "syntax_error"}
    except (Rejected, ValueError, RecursionError):
        return {**result, "status": "rejected"}
    for args, expected in task.cases:
        try:
            if same_value(run_function(fn, args), expected):
                result["cases_passed"] += 1
        except (Rejected, ArithmeticError, TypeError, ValueError, LookupError, RecursionError):
            pass
    result["passed"] = result["cases_passed"] == result["cases_total"]
    return {**result, "status": "pass" if result["passed"] else "wrong_answer"}


def examine(generate: Callable[[str], str | None], seed: int = 1001,
            variants: int = 4, threshold: float = .75, max_regression: float = .1,
            parent: dict | None = None, purpose: str = "development",
            protocol: str = "greedy-v1:128") -> dict:
    if not 0 <= threshold <= 1 or not 0 <= max_regression <= 1:
        raise ValueError("threshold and regression must be in [0, 1]")
    if purpose not in ("development", "audit"):
        raise ValueError("invalid examination purpose")
    tasks = make_suite(seed, variants)
    suite = fingerprint(tasks)
    results = []
    for task in tasks:
        completion = generate(task.prompt)
        if completion is None:
            results.append({"id": task.id, "skill": task.skill, "passed": False,
                            "syntax_valid": False, "cases_passed": 0,
                            "cases_total": len(task.cases), "status": "unsupported_prompt"})
        else:
            results.append(score_task(task, completion))
    scores = {}
    for skill in SKILLS:
        rows = [r for r in results if r["skill"] == skill]
        scores[skill] = sum(r["passed"] for r in rows) / len(rows)
    score = sum(r["passed"] for r in results) / len(results)
    comparable = bool(parent and parent.get("suite_id") == suite
                      and parent.get("protocol") == protocol and parent.get("purpose") == purpose)
    delta = score - parent["pass_at_1"] if comparable else None
    retention = None
    if comparable:
        old_pass = {r["id"] for r in parent["tasks"] if r["passed"]}
        new_pass = {r["id"] for r in results if r["passed"]}
        if old_pass:
            retention = len(old_pass & new_pass) / len(old_pass)
    regressions = [s for s in SKILLS if comparable and
                   parent["skills"][s] - scores[s] > max_regression + 1e-9]
    coverage = sum(r["status"] != "unsupported_prompt" for r in results) / len(results)
    reasons = []
    if variants < 4:
        reasons.append("insufficient tasks")
    if coverage < 1:
        reasons.append("incomplete prompt coverage")
    if score < threshold or any(v < threshold for v in scores.values()):
        reasons.append("overall or skill threshold not met")
    if regressions or (retention is not None and retention < 1-max_regression-1e-9):
        reasons.append("parent capability regression")
    if parent is not None and not comparable:
        reasons.append("parent exam not comparable")
    return {"version": VERSION, "suite_id": suite, "purpose": purpose, "seed": seed,
            "protocol": protocol, "variants": variants, "task_count": len(results),
            "pass_at_1": score, "syntax_rate": sum(r["syntax_valid"] for r in results)/len(results),
            "case_pass_rate": sum(r["cases_passed"] for r in results)/sum(r["cases_total"] for r in results),
            "prompt_coverage": coverage, "skills": scores, "parent_comparable": comparable,
            "parent_delta": delta, "parent_task_retention": retention,
            "regressed_skills": regressions, "threshold": threshold,
            "max_regression": max_regression,
            "qualified": not reasons, "qualification_reasons": reasons, "tasks": results}


def model_generator(model, tokenizer, max_tokens=128):
    """Deterministic greedy completion, stopping at the next top-level line."""
    import torch
    if not 1 <= max_tokens <= 512:
        raise ValueError("max_tokens must be between 1 and 512")
    model.eval()
    device = next(model.parameters()).device

    @torch.no_grad()
    def generate(prompt):
        ids = tokenizer.encode(prompt)
        if tokenizer.unk_id in ids or len(ids) > model.config.context_length:
            return None
        x = torch.tensor([ids], dtype=torch.long, device=device)
        chars = []
        for _ in range(max_tokens):
            logits, _ = model(x[:, -model.config.context_length:])
            token = int(logits[0, -1].argmax().item())
            if token == tokenizer.unk_id:
                return "".join(chars) + "\n?"
            char = tokenizer.decode([token])
            if chars and chars[-1] == "\n" and char not in " \t\r\n":
                break
            chars.append(char)
            x = torch.cat((x, torch.tensor([[token]], device=device)), dim=1)
        return "".join(chars)
    return generate


def write_report(report, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def leaderboard(root):
    """One row per persisted report; consumers must compare identical protocols."""
    rows = []
    for path in sorted(Path(root).rglob("examination.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        rows.append({k: report.get(k) for k in (
            "model", "params", "suite_id", "purpose", "protocol", "pass_at_1",
            "skills", "qualified", "parent_delta", "parent_task_retention",
            "train_steps", "train_tokens", "train_seconds") } | {"report": str(path)})
    return sorted(rows, key=lambda r: (r["suite_id"], r["protocol"], r["purpose"],
                                       -r["pass_at_1"], r["params"] or 0))
