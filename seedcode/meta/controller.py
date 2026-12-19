"""Versioned outer-loop controller; only measured policy winners become active."""
from __future__ import annotations

import hashlib
import json
import random
import secrets
from contextlib import contextmanager
from pathlib import Path

from seedcode.core.config import ExperimentConfig
from seedcode.datasets.code_dataset import split_documents
from seedcode.evaluation.examination import write_report
from seedcode.meta.policy import (apply_policy, candidate_policy, digest, heuristic_proposal,
                                  policy_from_config, validate_policy, TRAITS, FITNESS_FIELDS, SCORE_TERMS, OPERATORS)
from seedcode.meta.experiment import validate_budget, initial_genomes, run_arm, decide


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def provenance(cfg):
    root = Path(__file__).resolve().parents[1]
    code = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*.py"))}
    return {"config": digest(cfg.to_dict()), "data": digest(split_documents(cfg.data)),
            "implementation": digest(code)}


@contextmanager
def lock(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / ".writer-lock"
    try:
        path.mkdir()
    except FileExistsError:
        raise RuntimeError("Workspace is locked; check for an active process before clearing a stale lock")
    try:
        yield
    finally:
        path.rmdir()


def version_path(root, version):
    if not isinstance(version, str) or len(version) != 64 or any(c not in "0123456789abcdef" for c in version):
        raise ValueError("Invalid version ID")
    return Path(root) / "versions" / version


def activate(root, version):
    path = version_path(root, version)
    record = read_json(path / "version.json")
    if record["version"] != version or not (path / "config.yaml").is_file():
        raise ValueError("Incomplete version")
    write_report({"version": version, "config": str(path / "config.yaml")}, Path(root) / "active.json")


def save_version(root, cfg, policy, parent, round_id, decision):
    payload = {"policy": policy, "parent": parent, "round": round_id, "decision": decision}
    version = digest(payload)
    path = version_path(root, version)
    path.mkdir(parents=True, exist_ok=False)
    apply_policy(cfg, policy).save_yaml(path / "config.yaml")
    write_report({"version": version, **payload}, path / "version.json")
    return version


def init_workspace(root, cfg):
    root = Path(root)
    manifest = root / "manifest.json"
    expected = provenance(cfg)
    if manifest.exists():
        if read_json(manifest) != expected:
            raise ValueError("Base config, corpus or implementation changed; use a new workspace")
        return
    if (root / "active.json").exists():
        raise ValueError("Incomplete workspace")
    policy = validate_policy(policy_from_config(cfg), cfg.evolution.population_size)
    version = save_version(root, cfg, policy, None, None, None)
    cfg.save_yaml(root / "base.yaml")
    activate(root, version)
    write_report(expected, manifest)


def initialize(cfg, root):
    root = Path(root).resolve()
    validate_budget(cfg, 3, [1, 2, 3])
    with lock(root):
        init_workspace(root, cfg)
        return status(root)


def status(root):
    root = Path(root)
    active = read_json(root / "active.json")
    version = read_json(version_path(root, active["version"]) / "version.json")
    history = []
    for p in sorted((root / "rounds").glob("*/result.json")):
        r = read_json(p)
        # Do not expose held-out cases, seed or per-task answers to a proposer.
        history.append({k: r.get(k) for k in ("round", "parent", "proposal", "decision", "version", "status")})
    return {"active": active, "policy": version["policy"], "history": history}


def proposal_context(root):
    s = status(root)
    return {"active_policy": s["policy"], "recent_results": s["history"][-10:],
            "instructions": "Propose one bounded JSON policy change to improve future functional "
                            "progress per training compute proxy. Do not modify the exam, data, "
                            "resource limits, promotion criteria, or filesystem. Return JSON only.",
            "allowed_evolution_fields": OPERATORS, "allowed_fitness_fields": FITNESS_FIELDS, "fitness_score_terms": SCORE_TERMS,
            "mutation_traits": TRAITS,
            "example": {"kind": "policy", "hypothesis": "Favor functional correctness",
                        "changes": {"fitness": {"functional_weight": .3}}}}


def rollback(root, version):
    with lock(root):
        activate(root, version)
        return status(root)["active"]


def run_meta(cfg, root, rounds=1, generations=3, seed=42, proposals=None, proposer=None):
    """External proposer callback receives only the documented aggregate context."""
    if not 1 <= rounds <= 10:
        raise ValueError("Use 1–10 rounds per invocation")
    if proposals is not None and (not isinstance(proposals, list) or len(proposals) != rounds):
        raise ValueError("Supply exactly one policy proposal per round")
    if proposals is not None and proposer is not None:
        raise ValueError("Choose a proposal list or a proposer callback")
    root = Path(root).resolve()
    validate_budget(cfg, generations, [1, 2, 3])
    with lock(root):
        init_workspace(root, cfg)
        for _ in range(rounds):
            s = status(root)
            active = s["policy"]
            parent = s["active"]["version"]
            existing = list((root / "rounds").glob("*"))
            index = len(existing) + 1
            rng = random.Random(seed + index)
            if proposals is not None:
                proposal = proposals[_]
            elif proposer is not None:
                proposal = proposer(proposal_context(root))
            else:
                # Avoid repeatedly testing identical proposals against the same incumbent.
                history = [r["proposal"] for r in s["history"] if r["parent"] == parent]
                proposal = heuristic_proposal(active, cfg.evolution.population_size, rng, history)
            candidate = candidate_policy(active, proposal, cfg.evolution.population_size)
            round_id = f"{index:06d}-{secrets.token_hex(4)}"
            path = root / "rounds" / round_id
            path.mkdir(parents=True, exist_ok=False)
            write_report({"round": round_id, "parent": parent, "proposal": proposal,
                          "candidate": candidate, "status": "running"}, path / "proposal.json")
            seeds = rng.sample(range(1, 2**31-1), 3)
            pairs = []
            try:
                for i, train_seed in enumerate(seeds):
                    audit_seed = secrets.randbelow(2**31-1)
                    while audit_seed == cfg.evaluation.exam_seed:
                        audit_seed = secrets.randbelow(2**31-1)
                    trial = path / f"pair{i}"
                    initial = initial_genomes(cfg, train_seed, trial / "initial")
                    args = (initial, train_seed, audit_seed, generations)
                    # Alternate run order to reduce systematic timing effects.
                    if i % 2:
                        b = run_arm(cfg, candidate, *args, trial / "candidate")
                        a = run_arm(cfg, active, *args, trial / "incumbent")
                    else:
                        a = run_arm(cfg, active, *args, trial / "incumbent")
                        b = run_arm(cfg, candidate, *args, trial / "candidate")
                    pairs.append((a, b))
                    write_report({"pairs": pairs}, path / "trials.json")
                if provenance(cfg) != read_json(root / "manifest.json"):
                    raise RuntimeError("Trial inputs changed during evaluation")
                decision = decide(pairs)
                version = parent
                if decision["promoted"]:
                    version = save_version(root, cfg, candidate, parent, round_id, decision)
                result = {"round": round_id, "parent": parent, "proposal": proposal,
                          "decision": decision, "version": version,
                          "status": "promoted" if decision["promoted"] else "rejected"}
                write_report(result, path / "result.json")
                if decision["promoted"]:
                    activate(root, version)
            except Exception as exc:
                write_report({"round": round_id, "parent": parent, "proposal": proposal,
                              "version": parent, "status": "failed",
                              "decision": {"promoted": False, "reasons": [str(exc)]}},
                             path / "result.json")
                raise
        return status(root)
