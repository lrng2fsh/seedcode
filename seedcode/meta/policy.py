"""Declarative proposals: data only, no dynamic imports or generated execution."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from pathlib import Path

TRAITS = ("hidden_size", "num_layers", "num_heads", "learning_rate", "dropout",
          "batch_size", "optimizer", "adapter_size", "adapter_dropout", "prompt")
WEIGHTS = ("val_loss_weight", "perplexity_weight", "syntax_rate_weight",
           "completion_weight", "functional_weight", "size_penalty_weight", "time_penalty_weight")
FITNESS_FIELDS = (*WEIGHTS, "score_powers")
SCORE_TERMS = ("val_loss", "perplexity", "syntax", "completion", "functional", "size", "time")
OPERATORS = ("mutation_rate", "crossover_rate", "crossover_bias", "selection_method",
             "tournament_size", "elitism_count", "mutation_multipliers")
CODE_PATHS = frozenset(("seedcode/evolution/mutation.py", "seedcode/evolution/crossover.py",
                        "seedcode/evolution/selection.py", "seedcode/evaluation/fitness.py"))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def number(value, lo, hi):
    if type(value) not in (int, float) or not lo <= value <= hi or not math.isfinite(value):
        raise ValueError(f"Expected finite number in [{lo}, {hi}]")
    return float(value)


def policy_from_config(cfg):
    return {"evolution": {k: copy.deepcopy(getattr(cfg.evolution, k)) for k in OPERATORS},
            "fitness": {k: copy.deepcopy(getattr(cfg.fitness, k)) for k in FITNESS_FIELDS}}


def validate_policy(policy, population):
    if set(policy) != {"evolution", "fitness"}:
        raise ValueError("Invalid policy sections")
    evo, fit = policy["evolution"], policy["fitness"]
    if set(evo) != set(OPERATORS) or set(fit) != set(FITNESS_FIELDS):
        raise ValueError("Unknown or missing policy fields")
    for key in ("mutation_rate", "crossover_rate", "crossover_bias"):
        number(evo[key], 0, 1)
    if evo["selection_method"] not in ("tournament", "topk", "roulette"):
        raise ValueError("Unknown selection method")
    for key, lo in (("tournament_size", 1), ("elitism_count", 0)):
        if type(evo[key]) is not int or not lo <= evo[key] <= population:
            raise ValueError(f"Invalid {key}")
    multipliers = evo["mutation_multipliers"]
    if not isinstance(multipliers, dict) or set(multipliers) - set(TRAITS):
        raise ValueError("Unknown mutation trait")
    for v in multipliers.values():
        number(v, 0, 3)
    for k in WEIGHTS:
        number(fit[k], 0, 2)
    powers = fit["score_powers"]
    if not isinstance(powers, dict) or set(powers) - set(SCORE_TERMS):
        raise ValueError("Unknown fitness score term")
    for v in powers.values():
        number(v, .25, 4)
    if sum(fit[k] for k in WEIGHTS[:5]) <= 0:
        raise ValueError("At least one positive fitness reward is required")
    return policy


def apply_policy(cfg, policy):
    validate_policy(policy, cfg.evolution.population_size)
    result = cfg.clone()
    for section, values in policy.items():
        for key, value in values.items():
            setattr(getattr(result, section), key, copy.deepcopy(value))
    return result


def candidate_policy(active, proposal, population):
    if not isinstance(proposal, dict) or set(proposal) != {"kind", "hypothesis", "changes"}:
        raise ValueError("Expected kind, hypothesis, changes")
    if proposal["kind"] != "policy" or not isinstance(proposal["hypothesis"], str):
        raise ValueError("Expected policy proposal")
    if not 1 <= len(proposal["hypothesis"]) <= 2000:
        raise ValueError("Hypothesis length out of bounds")
    changes = proposal["changes"]
    if not isinstance(changes, dict) or not changes or set(changes) - {"evolution", "fitness"}:
        raise ValueError("Only evolution and fitness changes are allowed")
    candidate = copy.deepcopy(active)
    for section, values in changes.items():
        if not isinstance(values, dict) or set(values) - set(candidate[section]):
            raise ValueError("Unknown policy field")
        candidate[section].update(copy.deepcopy(values))
    validate_policy(candidate, population)
    if candidate == active:
        raise ValueError("Proposal does not change the active policy")
    return candidate


def heuristic_proposal(active, population, rng: random.Random, history=()):
    """A small autonomous proposer; external LLMs can use the same JSON contract."""
    evo, fit = active["evolution"], active["fitness"]
    options = [
        ("Increase functional reward to favor executable solutions.",
         {"fitness": {"functional_weight": min(2., fit["functional_weight"] + .2)}}),
        ("Try nonlinear functional reward shaping.",
         {"fitness": {"score_powers": {**fit["score_powers"], "functional":
                      .5 if fit["score_powers"].get("functional", 1.) >= 1 else 2.},
                      "functional_weight": max(.2, fit["functional_weight"])}}),
        ("Explore alternative selection pressure.",
         {"evolution": {"selection_method": rng.choice([s for s in
             ("tournament", "topk", "roulette") if s != evo["selection_method"]])}}),
        ("Change the mutation exploration rate.",
         {"evolution": {"mutation_rate": max(.05, min(.95, evo["mutation_rate"] +
                                                       rng.choice([-.15, .15])))}}),
        ("Change recombination bias toward the second parent.",
         {"evolution": {"crossover_bias": .25 if evo["crossover_bias"] >= .5 else .75}}),
        ("Focus mutation on learning rate rather than model width.",
         {"evolution": {"mutation_multipliers": {**evo["mutation_multipliers"],
                                                "learning_rate": 2., "hidden_size": .25}}}),
        ("Alter elite survival to balance exploration and retention.",
         {"evolution": {"elitism_count": (evo["elitism_count"] + 1) % population}}),
    ]
    seen = {digest(p) for p in history}
    rng.shuffle(options)
    for hypothesis, changes in options:
        p = {"kind": "policy", "hypothesis": hypothesis, "changes": changes}
        try:
            candidate_policy(active, p, population)
        except ValueError:
            continue
        if digest(p) not in seen:
            return p
    raise ValueError("No fresh built-in proposal; supply an external proposal")


def stage_code(proposal, repo_root, destination):
    """Archive an inert, review-only source proposal. Never apply or import it."""
    if not isinstance(proposal, dict) or set(proposal) != {"kind", "hypothesis", "files"}:
        raise ValueError("Expected kind, hypothesis, files")
    if proposal["kind"] != "code" or not isinstance(proposal["hypothesis"], str):
        raise ValueError("Expected code proposal")
    if not 1 <= len(proposal["hypothesis"]) <= 2000:
        raise ValueError("Hypothesis length out of bounds")
    files = proposal["files"]
    if not isinstance(files, list) or not 1 <= len(files) <= len(CODE_PATHS):
        raise ValueError("Invalid file list")
    root = Path(repo_root).resolve()
    seen = set()
    for item in files:
        if not isinstance(item, dict) or set(item) != {"path", "base_sha256", "replacement"}:
            raise ValueError("Invalid source replacement")
        path = item["path"]
        if not isinstance(path, str) or path not in CODE_PATHS or path in seen:
            raise ValueError("Path is not an allowed operator/fitness file")
        seen.add(path)
        original = (root / path).resolve()
        if not original.is_relative_to(root) or not original.is_file():
            raise ValueError("Invalid source path")
        if hashlib.sha256(original.read_bytes()).hexdigest() != item["base_sha256"]:
            raise ValueError("Stale source proposal")
        replacement = item["replacement"]
        if not isinstance(replacement, str) or not 1 <= len(replacement) <= 32000:
            raise ValueError("Replacement size out of bounds")
    from seedcode.evaluation.examination import write_report
    out = Path(destination) / (digest(proposal) + ".json")
    write_report({"status": "review_required", "proposal": proposal}, out)
    return out
