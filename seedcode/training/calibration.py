"""Controlled baseline calibration; never promotes a research policy."""
from __future__ import annotations

import ast
import hashlib
import json
import math
import random
import secrets
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

from seedcode.core.config import ModelConfig
from seedcode.datasets.tokenizer import CharTokenizer
from seedcode.evaluation.examination import examine, model_generator, write_report
from seedcode.models.transformer import TinyCodeModel
from seedcode.training.trainer import get_device, set_seed

VERSION = "learning-calibration-v1"


@dataclass(frozen=True)
class Example:
    level: int
    prompt: str
    body: str


def corpus(split: str) -> list[Example]:
    """Original synthetic examples; disjoint constants and prompt templates.

    Do not import or derive examples from the examination task generator.
    The exam tests related skills, not unrelated domains.
    """
    if split not in ("train", "validation"):
        raise ValueError("Unknown corpus split")
    train = split == "train"
    constants = range(20, 60) if train else range(60, 70)
    rows = []

    def add(level, instruction, params, expression):
        rows.append(Example(level, f"# {instruction}\ndef solve({params}):\n",
                            f"    return {expression}\n\n"))

    for k in constants:
        add(0, f"Compute a times {k}, then add b." if train else
            f"Add b to a multiplied by {k}.", "a, b", f"a * {k} + b")
        add(0, f"Increase x by {k}." if train else f"Add {k} to x.", "x", f"x + {k}")
        add(1, f"Keep x at or above {k}; negate smaller x." if train else
            f"Negate x below {k}; keep it otherwise.", "x", f"x if x >= {k} else -x")
        add(1, f"Choose the larger of x and {k}." if train else
            f"Maximum of {k} and x.", "x", f"max(x, {k})")
        add(2, f"Count items above {k}." if train else f"How many items exceed {k}?",
            "xs", f"sum(v > {k} for v in xs)")
        add(2, f"Count items below {k}." if train else f"How many items are below {k}?",
            "xs", f"sum(v < {k} for v in xs)")
    for name, expression in [("total", "sum(xs)"), ("size", "len(xs)"),
                             ("minimum", "min(xs) if xs else 0"),
                             ("maximum", "max(xs) if xs else 0"),
                             ("positive total", "sum(v for v in xs if v > 0)"),
                             ("even count", "sum(v % 2 == 0 for v in xs)")]:
        # Different wording in the validation set; semantic overlap is intentional.
        for form in (["Compute the", "Find the", "Calculate the", "Give the"] if train else
                     ["Determine the", "Evaluate the"]):
            add(2, f"{form} {name} of xs.", "xs", expression)
    return rows


def encode_examples(rows, tokenizer, context):
    """Fixed padded sequence size; supervise only body tokens (no pad loss)."""
    xs, ys = [], []
    for row in rows:
        prefix = tokenizer.encode(row.prompt)
        ids = prefix + tokenizer.encode(row.body)
        if len(ids) - 1 > context or tokenizer.unk_id in ids:
            raise ValueError("Example exceeds context or tokenizer coverage")
        x = ids[:-1]
        y = [-100] * (len(prefix) - 1) + ids[len(prefix):]
        xs.append(x + [tokenizer.unk_id] * (context - len(x)))
        ys.append(y + [-100] * (context - len(y)))
    return torch.tensor(xs), torch.tensor(ys)


def active_indices(rows, arm, step, steps):
    if arm not in ("uniform", "progressive") or not 0 <= step < steps:
        raise ValueError("Invalid curriculum phase")
    level = 2 if arm == "uniform" else min(2, 3 * step // steps)
    return [i for i, row in enumerate(rows) if row.level <= level]


@torch.no_grad()
def validation_loss(model, x, y, batch_size, device):
    model.eval()
    total, count = 0., 0
    for i in range(0, len(x), batch_size):
        a, b = x[i:i+batch_size].to(device), y[i:i+batch_size].to(device)
        logits, _ = model(a)
        total += F.cross_entropy(logits.flatten(0, 1), b.flatten(), reduction="sum").item()
        count += int((b != -100).sum())
    return total / count


def development_diagnostics(model, tokenizer, rows, max_tokens):
    """Inspect validation examples without consuming independent audit results."""
    generator = model_generator(model, tokenizer, max_tokens)
    samples = []
    for level in range(3):
        # Stable bounded sample from every difficulty level.
        for row in [r for r in rows if r.level == level][:4]:
            body = generator(row.prompt)
            valid = False
            if body is not None:
                try:
                    ast.parse(row.prompt + body)
                    valid = True
                except (SyntaxError, ValueError, RecursionError):
                    pass
            samples.append({"level": row.level, "prompt": row.prompt,
                            "expected": row.body, "completion": body,
                            "syntax_valid": valid,
                            "exact_match": body is not None and body.strip() == row.body.strip()})
    return {"purpose": "development", "samples": samples,
            "syntax_rate": sum(r["syntax_valid"] for r in samples)/len(samples),
            "exact_match_rate": sum(r["exact_match"] for r in samples)/len(samples)}


def qualification(initial_loss, final_loss, audit, initial_audit):
    """Screen for nontrivial learning, not research promotion or statistical proof."""
    reasons = []
    if not (math.isfinite(initial_loss) and math.isfinite(final_loss) and
            initial_loss > 0 and final_loss <= .9 * initial_loss):
        reasons.append("Validation loss must improve by at least 10%")
    if (audit["purpose"] != "audit" or initial_audit["purpose"] != "audit" or
            audit["suite_id"] != initial_audit["suite_id"] or
            audit["protocol"] != initial_audit["protocol"] or
            audit["task_count"] < 16 or audit["prompt_coverage"] != 1 or
            initial_audit["prompt_coverage"] != 1):
        reasons.append("Incomplete or incomparable independent audit")
    if audit["pass_at_1"] < .25 or audit["pass_at_1"] <= initial_audit["pass_at_1"]:
        reasons.append("Audit pass@1 must reach 25% and improve over initialization")
    if sum(v >= .25 for v in audit["skills"].values()) < 2:
        reasons.append("At least two skill families must reach 25%")
    return {"qualified": not reasons, "reasons": reasons}


def examination(model, tokenizer, seed, variants, max_tokens, purpose):
    generator = model_generator(model, tokenizer, max_tokens)
    completions = []

    def capture(prompt):
        body = generator(prompt)
        completions.append({"prompt": prompt, "completion": body})
        return body

    report = examine(capture, seed=seed, variants=variants, purpose=purpose,
                     protocol=f"greedy-v1:{max_tokens}")
    report["status_counts"] = dict(Counter(t["status"] for t in report["tasks"]))
    report["generated"] = [dict(c, **t, generation_limit_reached=(
        c["completion"] is not None and len(c["completion"]) >= max_tokens))
        for c, t in zip(completions, report["tasks"])]
    return report


def run_calibration(output, *, steps=1000, seeds=(42, 43, 44), hidden=128, layers=4,
                    heads=4, context=128, batch_size=16, max_tokens=128, variants=4,
                    device="auto", learning_rate=0.001, audit_seed=None, log_every=100):
    if not (3 <= steps <= 5000 and 1 <= len(seeds) <= 5 and len(set(seeds)) == len(seeds)
            and 16 <= hidden <= 256 and 1 <= layers <= 6 and 1 <= heads <= 8
            and hidden % heads == 0 and 96 <= context <= 256 and 1 <= batch_size <= 64
            and 1 <= max_tokens <= 512 and 4 <= variants <= 32 and log_every >= 1
            and math.isfinite(learning_rate) and 0 < learning_rate <= .01):
        raise ValueError("Invalid calibration settings")
    device = get_device(device)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    tokenizer = CharTokenizer()
    tokenizer.save(output / "tokenizer.json")
    train, val = corpus("train"), corpus("validation")
    assert not ({r.prompt for r in train} & {r.prompt for r in val})
    tx, ty = encode_examples(train, tokenizer, context)
    vx, vy = encode_examples(val, tokenizer, context)
    model_cfg = ModelConfig(vocab_size=tokenizer.vocab_size, context_length=context,
                            hidden_size=hidden, num_layers=layers, num_heads=heads, dropout=0.)
    manifest = {"version": VERSION, "steps": steps, "seeds": list(seeds),
                "model": asdict(model_cfg), "batch_size": batch_size, "device": str(device),
                "torch_version": str(torch.__version__), "learning_rate": learning_rate,
                "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "max_tokens": max_tokens, "variants": variants, "log_every": log_every,
                "corpus": {name: {"count": len(rows), "sha256": hashlib.sha256(
                    json.dumps([asdict(r) for r in rows], sort_keys=True).encode()).hexdigest()}
                    for name, rows in [("train", train), ("validation", val)]}}
    write_report(manifest, output / "manifest.json")
    results = []
    # All checkpoints and loss measurements are frozen before any audit is generated.
    for seed in seeds:
        for arm in ("uniform", "progressive"):
            set_seed(seed)
            rng = random.Random(seed)
            path = output / f"{seed}-{arm}"
            path.mkdir()
            model = TinyCodeModel(model_cfg).to(device)
            model.save(path / "initial.pt")
            optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
            initial_loss = validation_loss(model, vx, vy, batch_size, device)
            history = [{"step": 0, "validation_loss": initial_loss}]
            start = time.monotonic()
            target_tokens = 0
            window_loss, window_count = 0., 0
            for step in range(steps):
                model.train()
                pool = active_indices(train, arm, step, steps)
                indices = rng.choices(pool, k=batch_size)
                x, y = tx[indices].to(device), ty[indices].to(device)
                _, loss = model(x, y)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                count = int((y != -100).sum())
                target_tokens += count
                window_loss += loss.item() * count
                window_count += count
                if (step + 1) % log_every == 0 or step + 1 == steps:
                    row = {"step": step+1, "train_loss": window_loss/window_count,
                           "validation_loss": validation_loss(model, vx, vy, batch_size, device),
                           "active_examples": len(pool), "target_tokens": target_tokens}
                    history.append(row)
                    print(f"{seed} {arm} {row}", flush=True)
                    window_loss, window_count = 0., 0
            model.save(path / "final.pt")
            result = {"seed": seed, "arm": arm, "params": model.param_count(),
                      "initial_loss": initial_loss, "final_loss": history[-1]["validation_loss"],
                      "steps": steps, "input_tokens": steps*batch_size*context,
                      "target_tokens": target_tokens,
                      "parameter_input_tokens": model.param_count()*steps*batch_size*context,
                      "seconds": time.monotonic()-start,
                      "history": history}
            development = development_diagnostics(model, tokenizer, val, max_tokens)
            write_report(development, path / "development.json")
            result["development"] = {k: v for k, v in development.items() if k != "samples"}
            write_report(result, path / "training.json")
            results.append(result)
    # Audit seed is independent from training; never used for sampling or selection.
    audit_seed = secrets.randbelow(2**31) if audit_seed is None else audit_seed
    for result in results:
        path = output / f"{result['seed']}-{result['arm']}"
        for label in ("initial", "final"):
            model = TinyCodeModel.load(path / f"{label}.pt").to(device)
            report = examination(model, tokenizer, audit_seed, variants, max_tokens, "audit")
            write_report(report, path / f"{label}-audit.json")
            result[label+"_audit"] = {k: report[k] for k in (
                "purpose", "suite_id", "protocol", "task_count", "pass_at_1", "syntax_rate",
                "case_pass_rate", "prompt_coverage", "skills", "status_counts")}
        result["gate"] = qualification(result["initial_loss"], result["final_loss"],
                                       result["final_audit"], result["initial_audit"])
    gates = {arm: len(seeds) >= 3 and sum(r["gate"]["qualified"] for r in results
              if r["arm"] == arm) >= math.ceil(2*len(seeds)/3) for arm in ("uniform", "progressive")}
    report = {**manifest, "audit_seed": audit_seed, "results": results, "arm_qualified": gates,
              "qualified": any(gates.values()), "minimum_seeds": 3,
              "interpretation": "Learning screen only; no research policy promoted or RSI demonstrated."}
    write_report(report, output / "calibration.json")
    return report
