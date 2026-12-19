"""Persistent scientific memory and evidence-gated research strategy versions."""
from __future__ import annotations

import random
import secrets
import time
from pathlib import Path

from seedcode.evaluation.examination import write_report
from seedcode.meta.controller import lock, provenance, read_json, version_path, run_meta
from seedcode.meta.policy import digest, candidate_policy
from seedcode.research.strategy import (INITIAL, FEATURES, FAMILIES, compile_strategy,
                                        score, curiosity, catalog, choose)
from seedcode.research.judge import budget, episode, promotion

PROTOCOL = "research-v1"


def save_version(root, source, parent, round_id, decision):
    payload = {"source": source, "parent": parent, "round": round_id,
               "decision": decision, "protocol": PROTOCOL}
    version = digest(payload)
    path = version_path(root, version)
    path.mkdir(parents=True, exist_ok=False)
    write_report({"version": version, **payload}, path / "version.json")
    return version


def load_version(root, version):
    record = read_json(version_path(root, version) / "version.json")
    payload = {k: v for k, v in record.items() if k != "version"}
    if record["version"] != version or digest(payload) != version:
        raise ValueError("Research version integrity check failed")
    compile_strategy(record["source"])
    return record


def activate(root, version):
    load_version(root, version)
    write_report({"version": version}, Path(root) / "active.json")


def init(root, cfg):
    expected = {"protocol": PROTOCOL, "inputs": provenance(cfg)}
    manifest = root / "manifest.json"
    if manifest.exists():
        if read_json(manifest) != expected:
            raise ValueError("Research inputs changed; use a new workspace")
        return
    if (root / "active.json").exists():
        raise ValueError("Incomplete research workspace")
    version = save_version(root, INITIAL, None, None, None)
    activate(root, version)
    write_report(expected, manifest)


def history(root):
    return [read_json(p) for p in sorted((Path(root) / "rounds").glob("*/result.json"))]


def scientific_memory(root):
    """Deduplicate shared observations; never return audit seeds or task answers."""
    rows = []
    for r in history(root):
        if r["status"] not in ("promoted", "rejected"):
            continue
        for e in r["observations"]:
            rows.append({k: e[k] for k in ("family", "action", "proposal", "gain",
                         "qualified", "work")} | {"round": r["round"], "episode": e["episode"]})
    return rows


def status(root, context=False):
    root = Path(root)
    version = read_json(root / "active.json")["version"]
    record = load_version(root, version)
    rows = history(root)
    if context:
        return {"active_source": record["source"], "features": list(FEATURES),
                "families": list(FAMILIES),
                "feature_notes": "attempts/successes are historical family counts; mean_gain_milli "
                                 "is qualified gain times 1000 (failed positive gains count as zero); "
                                 "novelty is 1 if untested; family is zero-based; episode fields "
                                 "summarize current queries; step is zero-based.",
                "observations": scientific_memory(root)[-100:],
                "recent_research": [{k: r.get(k) for k in ("hypothesis", "status", "decision")}
                                    for r in rows[-10:]],
                "contract": "Return JSON with hypothesis and source. Source must define "
                            "def score(features): returning an integer. Higher scores select "
                            "a policy experiment. No imports, I/O, arbitrary calls, recursion "
                            "or access to judge state. Feature order is listed above."}
    return {"active": record, "history": [{k: r.get(k) for k in
            ("round", "parent", "version", "hypothesis", "status", "decision", "wall_seconds")}
            for r in rows], "observations": len(scientific_memory(root))}


def initialize(cfg, root):
    root = Path(root).resolve()
    budget(cfg, 3, 3, 2)
    with lock(root):
        init(root, cfg)
        return status(root)


def rollback(root, version):
    root = Path(root).resolve()
    with lock(root):
        activate(root, version)
        return status(root)


def validate_proposal(proposal, active_source):
    if not isinstance(proposal, dict) or set(proposal) != {"hypothesis", "source"}:
        raise ValueError("Expected hypothesis and source")
    if not isinstance(proposal["hypothesis"], str) or not 1 <= len(proposal["hypothesis"]) <= 2000:
        raise ValueError("Invalid hypothesis")
    fn = compile_strategy(proposal["source"])
    if proposal["source"] == active_source:
        raise ValueError("Research program is unchanged")
    # Reject common runtime/type errors before any expensive training.
    for family in range(len(FAMILIES)):
        score(fn, [0, 0, 0, 1, family, 0, 0, 0, 0])
        score(fn, [12, 4, -100, 0, family, 2, 1, 2, 50])
    return proposal


def run_research(cfg, root, rounds=1, generations=3, episodes=3, queries=2,
                 seed=42, proposals=None):
    if not 1 <= rounds <= 3:
        raise ValueError("Use 1–3 research rounds per invocation")
    if proposals is not None and (not isinstance(proposals, list) or len(proposals) != rounds):
        raise ValueError("Provide one proposal per round")
    model_budget = budget(cfg, generations, episodes, queries)
    root = Path(root).resolve()
    with lock(root):
        init(root, cfg)
        for i in range(rounds):
            current = status(root)["active"]
            memory = scientific_memory(root)
            index = len(list((root / "rounds").glob("*"))) + 1
            rng = random.Random(seed + index)
            previous = [r.get("source") for r in history(root)] + [current["source"]]
            proposal = validate_proposal(proposals[i] if proposals is not None else
                curiosity(memory, rng, previous, current["source"]), current["source"])
            round_id = f"{index:06d}-{secrets.token_hex(4)}"
            path = root / "rounds" / round_id
            path.mkdir(parents=True, exist_ok=False)
            write_report({"proposal": proposal, "parent": current["version"],
                          "protocol": PROTOCOL, "max_models": model_budget,
                          "generations": generations, "episodes": episodes,
                          "queries": queries}, path / "proposal.json")
            result = {"round": round_id, "parent": current["version"],
                      "version": current["version"], **proposal, "observations": []}
            start = time.monotonic()
            try:
                trials = []
                sources = {"incumbent": current["source"], "challenger": proposal["source"],
                           "random": None, "fixed": INITIAL}
                # Freeze prior memory for every arm and episode in this round.
                for j, episode_seed in enumerate(rng.sample(range(1, 2**31-1), episodes)):
                    trial = episode(cfg, sources, memory, generations, queries,
                                    episode_seed, path / f"episode{j}")
                    trials.append(trial)
                    result["observations"].extend({**r, "episode": j}
                                                   for r in trial["unique_queries"])
                if provenance(cfg) != read_json(root / "manifest.json")["inputs"]:
                    raise RuntimeError("Research inputs changed during trial")
                decision = promotion(trials, queries)
                result.update(decision=decision, status="rejected",
                              actual_work=sum(t["actual_work"] for t in trials))
                if decision["promoted"]:
                    result.update(status="promoted", version=save_version(root, proposal["source"],
                                  current["version"], round_id, decision))
                result["wall_seconds"] = time.monotonic() - start
                write_report(result, path / "result.json")
                if decision["promoted"]:
                    activate(root, result["version"])
            except Exception as exc:
                result.update(status="failed", version=current["version"],
                              decision={"promoted": False, "reasons": [str(exc)]},
                              wall_seconds=time.monotonic() - start)
                write_report(result, path / "result.json")
                raise
        return status(root)


def apply_research(cfg, root, meta_root, generations=3, seed=42):
    """Use the active research algorithm in the existing real policy promotion loop."""
    root, meta_root = Path(root).resolve(), Path(meta_root).resolve()
    if root == meta_root or root in meta_root.parents or meta_root in root.parents:
        raise ValueError("Research and meta workspaces must be separate")
    budget(cfg, generations, 3, 2)
    with lock(root):
        init(root, cfg)
        source = status(root)["active"]["source"]
        memory = scientific_memory(root)
        def proposer(context):
            active = context["active_policy"]
            actions = catalog(active, cfg.evolution.population_size)
            # The existing controller supplies recent aggregate results only.
            tried = set()
            for r in context["recent_results"]:
                try:
                    tried.add(digest(candidate_policy(active, r["proposal"],
                                                      cfg.evolution.population_size)))
                except (ValueError, TypeError):
                    pass
            actions = [a for a in actions if a["id"] not in tried]
            return choose(source, actions, memory, [], random.Random(seed), 0)["proposal"]
        return run_meta(cfg, meta_root, rounds=1, generations=generations,
                        seed=seed, proposer=proposer)
