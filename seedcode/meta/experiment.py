"""Paired outer-loop trials. Promotion uses fixed examinations, not mutable fitness."""
from __future__ import annotations

import copy
import json
import math
import random
import time
from statistics import mean
from pathlib import Path

from seedcode.core.config import ExperimentConfig
from seedcode.evolution.engine import EvolutionEngine
from seedcode.evolution.individual import Individual
from seedcode.evaluation.examination import examine, model_generator, write_report, SKILLS
from seedcode.meta.policy import apply_policy


def validate_budget(cfg, generations, seeds):
    e, t = cfg.evolution, cfg.training
    if not 3 <= generations <= 10 or not 3 <= len(seeds) <= 5 or len(set(seeds)) != len(seeds):
        raise ValueError("Use 3–10 generations and 3–5 distinct paired training seeds")
    if not 2 <= e.population_size <= 16 or not t.max_steps or not 1 <= t.max_steps <= 1000:
        raise ValueError("Use population 2–16 and explicit max_steps 1–1000")
    if not 1 <= t.epochs <= 10 or not 1 <= t.batch_size <= 64:
        raise ValueError("Epoch/batch budget exceeded")
    if not 1 <= cfg.data.max_seq_length <= 256 or cfg.data.tokenizer_type != "ascii":
        raise ValueError("Use fixed ASCII tokenizer and context <= 256")
    if not 1 <= cfg.model.hidden_size <= 256 or not 1 <= cfg.model.num_layers <= 6:
        raise ValueError("Initial architecture exceeds budget")
    if (not 1 <= min(e.hidden_size_range) <= max(e.hidden_size_range) <= 256
            or not 1 <= min(e.num_layers_range) <= max(e.num_layers_range) <= 6
            or not e.num_heads_options or not all(1 <= n <= 8 for n in e.num_heads_options)
            or not e.batch_size_options or not all(1 <= n <= 64 for n in e.batch_size_options)):
        raise ValueError("Mutation bounds exceed trial budget")
    if (e.async_eval or cfg.island.enabled or cfg.distillation.enabled or cfg.live_server.enabled
            or cfg.adapter.enabled or cfg.early_stop.enabled or cfg.landscape.enabled
            or cfg.multi_objective.enabled or cfg.prompt.enabled or cfg.species.enabled
            or cfg.curriculum.enabled):
        raise ValueError("Meta v1 uses sequential plain transformer trials only")
    if not cfg.evaluation.execution_enabled or not 4 <= cfg.evaluation.exam_variants <= 32:
        raise ValueError("Enable development exams with at least four variants")
    if not 1 <= cfg.evaluation.exam_max_tokens <= 128:
        raise ValueError("Exam generation budget exceeded")


class PairedEngine(EvolutionEngine):
    def __init__(self, cfg, path, initial):
        super().__init__(cfg, path)
        self.initial = initial

    def initialize_population(self):
        # Identical starting genomes; only selection/operator policy differs.
        result = []
        for i, original in enumerate(self.initial):
            cfg = original.clone()
            cfg.evolution = copy.deepcopy(self.base_config.evolution)
            cfg.fitness = copy.deepcopy(self.base_config.fitness)
            cfg.name = f"gen0_ind{i}"
            result.append(Individual(generation=0, config=cfg))
        return result


def initial_genomes(cfg, seed, path):
    start = cfg.clone()
    start.training.seed = seed
    random.seed(seed)
    return [i.config for i in EvolutionEngine(start, path).initialize_population()]


def audit_checkpoint(ind, seed, cfg):
    from seedcode.models.transformer import TinyCodeModel
    from seedcode.datasets.tokenizer import CharTokenizer
    path = Path(ind.artifact_path)
    model = TinyCodeModel.load(path / "checkpoints" / "final_model.pt")
    tokenizer = CharTokenizer.load(path / "tokenizer.json")
    ec = cfg.evaluation
    return examine(model_generator(model, tokenizer, ec.exam_max_tokens),
                   seed=seed, variants=ec.exam_variants, purpose="audit",
                   protocol=f"greedy-v1:{ec.exam_max_tokens}")


def run_arm(base, policy, initial, seed, audit_seed, generations, path):
    cfg = apply_policy(base, policy)
    cfg.training.seed = seed
    start = time.monotonic()
    individuals = PairedEngine(cfg, path, initial).run(generations)
    points = []
    total_work = 0
    total_tokens = 0
    for gen in range(generations):
        members = [i for i in individuals if i.generation == gen]
        if len(members) != cfg.evolution.population_size or any(
                "error" in i.eval_metrics or not i.artifact_path for i in members):
            raise RuntimeError("Incomplete trial: failed individuals cannot be ignored")
        for ind in members:
            report = json.loads((Path(ind.artifact_path) / "examination.json").read_text())
            tokens, params = report["train_tokens"], report["params"]
            if type(tokens) is not int or type(params) is not int or min(tokens, params) <= 0:
                raise ValueError("Invalid training cost")
            total_work += tokens * params
            total_tokens += tokens
        # Fixed development selection, independent of the proposed fitness.
        champion = max(members, key=lambda i: (i.eval_metrics["functional_score"],
                                               -i.eval_metrics["val_loss"], i.config.name))
        report = audit_checkpoint(champion, audit_seed, cfg)
        write_report(report, Path(path) / f"audit_gen{gen}.json")
        points.append({"generation": gen, "pass_at_1": report["pass_at_1"],
                       "skills": report["skills"], "suite_id": report["suite_id"],
                       "protocol": report["protocol"], "coverage": report["prompt_coverage"],
                       "passed_tasks": [r["id"] for r in report["tasks"] if r["passed"]],
                       "work": total_work, "tokens": total_tokens})
    return {"seed": seed, "audit_seed": audit_seed, "points": points,
            "wall_seconds": time.monotonic() - start}


def progress_rate(arm):
    """Average post-start capability gain per billion parameter-tokens."""
    points = arm["points"]
    start = points[0]["pass_at_1"]
    work = (points[-1]["work"] - points[0]["work"]) / 1e9
    if work <= 0:
        raise ValueError("Nonpositive trial cost")
    return mean(p["pass_at_1"] - start for p in points[1:]) / work


def decide(pairs, min_relative_gain=.05, max_cost_ratio=1.25, max_regression=.1):
    """Conservative screening, not a statistical proof of generalization."""
    if len(pairs) < 3 or len({a["seed"] for a, _ in pairs}) != len(pairs):
        raise ValueError("At least three distinct paired trials required")
    reasons, rows = [], []
    for a, b in pairs:
        ap, bp = a["points"], b["points"]
        if a["seed"] != b["seed"] or a["audit_seed"] != b["audit_seed"] or len(ap) != len(bp) or len(ap) < 3:
            raise ValueError("Unpaired trials")
        for series in (ap, bp):
            if any(p["generation"] != i or not 0 <= p["pass_at_1"] <= 1
                   or p["coverage"] != 1 or set(p["skills"]) != set(SKILLS)
                   or any(not 0 <= v <= 1 for v in p["skills"].values())
                   or not math.isfinite(p["work"]) or p["work"] <= 0
                   for i, p in enumerate(series)):
                raise ValueError("Invalid or incomplete audit trajectory")
            if any(y["work"] <= x["work"] for x, y in zip(series, series[1:])):
                raise ValueError("Nonmonotonic cost")
        if any(x["suite_id"] != y["suite_id"] or x["protocol"] != y["protocol"]
               for x, y in zip(ap, bp)):
            raise ValueError("Incomparable examinations")
        if (ap[0]["passed_tasks"] != bp[0]["passed_tasks"]
                or ap[0]["work"] != bp[0]["work"]):
            reasons.append(f"seed {a['seed']}: starting populations differ")
        old, new = set(ap[-1]["passed_tasks"]), set(bp[-1]["passed_tasks"])
        retention = len(old & new) / len(old) if old else None
        cost_ratio = bp[-1]["work"] / ap[-1]["work"]
        if cost_ratio > max_cost_ratio:
            reasons.append(f"seed {a['seed']}: compute proxy budget exceeded")
        if bp[-1]["pass_at_1"] < ap[-1]["pass_at_1"] - 1e-9:
            reasons.append(f"seed {a['seed']}: final accuracy regressed")
        if any(bp[-1]["skills"][s] < ap[-1]["skills"][s] - max_regression - 1e-9 for s in SKILLS):
            reasons.append(f"seed {a['seed']}: skill regression")
        if retention is not None and retention < 1-max_regression-1e-9:
            reasons.append(f"seed {a['seed']}: task retention regression")
        rows.append({"seed": a["seed"], "incumbent_rate": progress_rate(a),
                     "candidate_rate": progress_rate(b), "cost_ratio": cost_ratio,
                     "incumbent_final": ap[-1]["pass_at_1"], "candidate_final": bp[-1]["pass_at_1"],
                     "retention": retention})
    old_rate = mean(r["incumbent_rate"] for r in rows)
    new_rate = mean(r["candidate_rate"] for r in rows)
    wins = sum(r["candidate_rate"] > r["incumbent_rate"] + 1e-12 for r in rows)
    if new_rate <= 0 or new_rate - old_rate <= max(abs(old_rate)*min_relative_gain, 1e-12):
        reasons.append("No positive material mean progress-rate improvement")
    if wins < math.ceil(2*len(rows)/3):
        reasons.append("Insufficient paired-seed wins")
    return {"promoted": not reasons, "reasons": reasons, "pairs": rows,
            "incumbent_rate": old_rate, "candidate_rate": new_rate, "wins": wins}
