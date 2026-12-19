"""Trusted judge: evaluate research programs against actual paired model training."""
from __future__ import annotations

import math
import random
import secrets
from statistics import mean
from pathlib import Path

from seedcode.meta.experiment import initial_genomes, run_arm, decide, validate_budget
from seedcode.meta.policy import policy_from_config
from seedcode.evaluation.examination import write_report
from seedcode.research.strategy import catalog, choose

ARMS = ("incumbent", "challenger", "random", "fixed")


def budget(cfg, generations, episodes, queries):
    validate_budget(cfg, generations, [1, 2, 3])
    if not 3 <= episodes <= 5 or not 2 <= queries <= 4 or not 3 <= generations <= 5:
        raise ValueError("Use 3–5 episodes, 2–4 queries and 3–5 generations")
    if cfg.evolution.population_size > 4 or cfg.training.max_steps > 100:
        raise ValueError("Research v1 limits population to 4 and max_steps to 100")
    # Worst case: all four strategies query distinct policies, plus fixed reference.
    return episodes * 3 * (1 + min(len(ARMS)*queries, 6)) * generations * cfg.evolution.population_size


def work(arm):
    return arm["points"][-1]["work"]


def evaluate_action(cfg, action, reference, contexts, generations, path):
    pairs = []
    for i, (initial, train_seed, audit_seed) in enumerate(contexts):
        candidate = run_arm(cfg, action["policy"], initial, train_seed, audit_seed,
                            generations, Path(path) / f"seed{i}")
        pairs.append((reference[i], candidate))
    decision = decide(pairs)
    gain = decision["candidate_rate"] - decision["incumbent_rate"]
    result = {"action": action["id"], "family": action["family"],
              "proposal": action["proposal"], "qualified": decision["promoted"],
              "gain": gain, "work": sum(work(b) for _, b in pairs),
              "decision": decision}
    write_report({"result": result, "pairs": pairs}, Path(path) / "evidence.json")
    return result


def episode(cfg, sources, memory, generations, queries, seed, path):
    """Each query is a full three-seed meta-policy comparison.

    The reference and any identical queries are shared physically, but charged
    in full to every strategy's logical budget. All arms see the same catalog.
    """
    path = Path(path)
    rng = random.Random(seed)
    active = policy_from_config(cfg)
    actions = catalog(active, cfg.evolution.population_size)
    contexts, reference = [], []
    for i, train_seed in enumerate(rng.sample(range(1, 2**31-1), 3)):
        audit_seed = secrets.randbelow(2**31-1)
        while audit_seed == cfg.evaluation.exam_seed:
            audit_seed = secrets.randbelow(2**31-1)
        initial = initial_genomes(cfg, train_seed, path / f"initial{i}")
        contexts.append((initial, train_seed, audit_seed))
        reference.append(run_arm(cfg, active, initial, train_seed, audit_seed,
                                 generations, path / "reference" / f"seed{i}"))
    ref_work = sum(map(work, reference))
    cache, arms = {}, {}
    order = list(ARMS)
    rng.shuffle(order)
    tie_seed = rng.randrange(2**31)
    for name in order:
        local, curve = [], []
        chooser_rng = random.Random(tie_seed)
        for step in range(queries):
            action = choose(sources[name], actions, memory, local, chooser_rng, step)
            if action["id"] not in cache:
                cache[action["id"]] = evaluate_action(cfg, action, reference, contexts,
                    generations, path / "actions" / action["id"])
            local.append(cache[action["id"]])
            curve.append(max([0.] + [r["gain"] for r in local if r["qualified"]]))
        charged = ref_work + sum(r["work"] for r in local)
        arms[name] = {"queries": local, "curve": curve, "best_gain": curve[-1],
                      "discoveries": sum(r["qualified"] for r in local),
                      "work": charged, "efficiency": mean(curve)/(charged/1e9)}
    result = {"arms": arms, "fixed_policy_gain": 0., "reference_work": ref_work,
              "actual_work": ref_work + sum(r["work"] for r in cache.values()),
              "unique_queries": list(cache.values())}
    write_report(result, path / "episode.json")
    return result


def promotion(episodes, queries):
    """A research algorithm must beat the incumbent, fixed strategy AND random search."""
    if len(episodes) < 3:
        raise ValueError("At least three independent research episodes required")
    reasons = []
    for e in episodes:
        if set(e["arms"]) != set(ARMS):
            raise ValueError("Missing research arm")
        for a in e["arms"].values():
            if (len(a["queries"]) != queries or len(a["curve"]) != queries
                    or len({r["action"] for r in a["queries"]}) != queries
                    or not math.isfinite(a["work"]) or a["work"] <= 0
                    or not math.isfinite(a["efficiency"]) or a["efficiency"] < 0):
                raise ValueError("Incomplete or invalid research arm")
    summary = {name: {"efficiency": mean(e["arms"][name]["efficiency"] for e in episodes),
                      "best_gain": mean(e["arms"][name]["best_gain"] for e in episodes),
                      "discoveries": sum(e["arms"][name]["discoveries"] for e in episodes),
                      "work": sum(e["arms"][name]["work"] for e in episodes)}
               for name in ARMS}
    c = summary["challenger"]
    wins = {}
    for name in ("incumbent", "random", "fixed"):
        b = summary[name]
        wins[name] = sum(e["arms"]["challenger"]["efficiency"] >
                         e["arms"][name]["efficiency"] + 1e-12 for e in episodes)
        if c["efficiency"] - b["efficiency"] <= max(.05*b["efficiency"], 1e-12):
            reasons.append(f"No material research-efficiency gain over {name}")
        if wins[name] < math.ceil(2*len(episodes)/3):
            reasons.append(f"Too few paired wins over {name}")
        if c["best_gain"] < b["best_gain"] or c["discoveries"] < b["discoveries"]:
            reasons.append(f"Discovery regression versus {name}")
        if any(e["arms"]["challenger"]["work"] > 1.25*e["arms"][name]["work"]
               for e in episodes):
            reasons.append(f"Compute proxy exceeds {name} by more than 25%")
    if c["discoveries"] == 0:
        reasons.append("No qualified learning-policy discoveries")
    return {"promoted": not reasons, "reasons": reasons, "summary": summary, "wins": wins,
            "episodes": len(episodes), "queries_per_arm": queries,
            "metric": "mean best qualified progress-rate gain per billion research parameter-tokens"}
