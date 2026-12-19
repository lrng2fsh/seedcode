import json
import random

import pytest

from seedcode.evaluation.restricted_python import Rejected
from seedcode.meta.policy import policy_from_config
from seedcode.research import controller, judge
from seedcode.research.strategy import (INITIAL, FEATURES, catalog, choose, curiosity,
                                        compile_strategy, score)
from seedcode.core.config import ExperimentConfig
from seedcode.evaluation.examination import SKILLS


def config(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    for name in ("a.py", "b.py", "c.py"):
        (data / name).write_text("def add(a, b):\n    return a + b\n" * 8)
    cfg = ExperimentConfig()
    cfg.data.dataset_path = str(data)
    cfg.data.tokenizer_type = "ascii"
    cfg.data.max_seq_length = 96
    cfg.model.hidden_size = 8
    cfg.model.num_heads = 1
    cfg.model.num_layers = 1
    cfg.training.batch_size = 2
    cfg.training.epochs = 1
    cfg.training.max_steps = 1
    cfg.training.warmup_steps = 0
    cfg.evolution.population_size = 2
    cfg.evolution.elitism_count = 1
    cfg.evolution.tournament_size = 2
    cfg.evolution.hidden_size_range = (8, 8)
    cfg.evolution.num_layers_range = (1, 1)
    cfg.evolution.num_heads_options = [1]
    cfg.evolution.batch_size_options = [2]
    cfg.evolution.mutation_rate = 0
    cfg.evaluation.execution_enabled = True
    cfg.evaluation.exam_max_tokens = 4
    cfg.evaluation.syntax_check_enabled = False
    cfg.evaluation.completion_samples = 0
    cfg.weight_inherit.enabled = True
    return cfg


def arm(seed, scores, cost=1000000000, passed=None):
    points = []
    for i, score in enumerate(scores):
        tasks = [str(j) for j in range(round(score*16))]
        if passed is not None and i == len(scores)-1:
            tasks = passed
        points.append({"generation": i, "pass_at_1": score,
                       "skills": {s: score for s in SKILLS}, "coverage": 1,
                       "suite_id": str(seed), "protocol": "test",
                       "passed_tasks": tasks, "work": cost*(i+1), "tokens": 100*(i+1)})
    return {"seed": seed, "audit_seed": seed+100, "points": points, "wall_seconds": 1}



CHALLENGER = "def score(features):\n    return 100 if features[4] == 0 else 0\n"


def test_source_is_bounded():
    for source in ("import os\ndef score(features):\n    return 1",
                   "def score(features):\n    return features.__class__",
                   "def score(features):\n    return open(1)",
                   "def score(features):\n    return score(features)",
                   "def score(features):\n    while 1:\n        pass"):
        with pytest.raises((Rejected, SyntaxError)):
            compile_strategy(source)
    fn = compile_strategy("def score(features):\n    for i in range(64):\n        for j in range(64):\n            pass\n    return 0\n")
    with pytest.raises(Rejected, match="budget"):
        score(fn, [0]*len(FEATURES))
    with pytest.raises(ValueError):
        score(compile_strategy("def score(features):\n    return [1]\n"), [0]*len(FEATURES))
    assert score(compile_strategy(CHALLENGER), [0]*len(FEATURES)) == 100


def test_catalog_curiosity_and_no_repeat(tmp_path):
    cfg = config(tmp_path)
    actions = catalog(policy_from_config(cfg), 2)
    assert len({a["id"] for a in actions}) == 6
    first = choose(CHALLENGER, actions, [], [], random.Random(1), 0)
    assert first["family"] == "functional"
    observation = {"action": first["id"], "family": first["family"],
                   "qualified": True, "gain": .2}
    second = choose(CHALLENGER, actions, [observation], [observation], random.Random(1), 1)
    assert first["id"] != second["id"]
    p = curiosity([observation], random.Random(2), [INITIAL], INITIAL)
    assert controller.validate_proposal(p, INITIAL) == p


def test_judge_uses_real_policy_decision_and_equal_queries(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    monkeypatch.setattr(judge, "initial_genomes", lambda *args: [])
    def fake_run(base, policy, initial, seed, audit_seed, generations, path):
        improved = policy["fitness"]["functional_weight"] >= .5
        return arm(seed, [0, .5, .75] if improved else [0, .25, .5]) | {"audit_seed": audit_seed}
    monkeypatch.setattr(judge, "run_arm", fake_run)
    sources = {"incumbent": INITIAL, "challenger": CHALLENGER, "random": None, "fixed": INITIAL}
    e = judge.episode(cfg, sources, [], 3, 2, 42, tmp_path / "episode")
    assert e["arms"]["challenger"]["queries"][0]["qualified"]
    assert all(len(a["queries"]) == 2 for a in e["arms"].values())
    assert e["arms"]["incumbent"] == e["arms"]["fixed"]
    assert e["actual_work"] <= sum(a["work"] for a in e["arms"].values())
    assert e["fixed_policy_gain"] == 0
    assert (tmp_path / "episode/episode.json").is_file()


def synthetic_episode(challenger_wins=True, expensive=False):
    def make(name, good):
        rows = [{"action": f"{name}-{i}", "family": "functional", "proposal": {},
                 "qualified": good, "gain": 1. if good else 0., "work": 100}
                for i in range(2)]
        return {"queries": rows, "curve": [1., 1.] if good else [0., 0.],
                "best_gain": 1. if good else 0., "discoveries": 2 if good else 0,
                "work": 2000 if expensive and name == "challenger" else 1000,
                "efficiency": 1. if good else 0.}
    arms = {n: make(n, n == "challenger" and challenger_wins) for n in judge.ARMS}
    return {"arms": arms, "unique_queries": arms["challenger"]["queries"], "actual_work": 4000}


def test_promotion_rejects_no_gain_and_excess_compute():
    assert judge.promotion([synthetic_episode() for _ in range(3)], 2)["promoted"]
    assert not judge.promotion([synthetic_episode(False) for _ in range(3)], 2)["promoted"]
    assert not judge.promotion([synthetic_episode(expensive=True) for _ in range(3)], 2)["promoted"]
    with pytest.raises(ValueError):
        judge.promotion([synthetic_episode()], 2)
    e = synthetic_episode()
    e["arms"]["random"]["queries"].pop()
    with pytest.raises(ValueError):
        judge.promotion([e]*3, 2)


def test_memory_version_rollback_and_failure(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    root = tmp_path / "research"
    initial = controller.initialize(cfg, root)["active"]["version"]
    monkeypatch.setattr(controller, "episode", lambda *args: synthetic_episode())
    p = {"hypothesis": "Test strategy", "source": CHALLENGER}
    s = controller.run_research(cfg, root, proposals=[p])
    assert s["active"]["parent"] == initial
    assert s["history"][0]["status"] == "promoted"
    assert s["observations"] == 6
    assert "audit_seed" not in json.dumps(controller.status(root, context=True))
    winner = s["active"]["version"]
    assert controller.rollback(root, initial)["active"]["version"] == initial
    assert controller.rollback(root, winner)["active"]["version"] == winner
    def fail(*args):
        raise RuntimeError("trial failure")
    monkeypatch.setattr(controller, "episode", fail)
    with pytest.raises(RuntimeError, match="trial failure"):
        controller.run_research(cfg, root, proposals=[{"hypothesis": "Fail",
                                                       "source": INITIAL}])
    s = controller.status(root)
    assert s["active"]["version"] == winner
    assert s["history"][-1]["status"] == "failed"
    assert s["observations"] == 6
    cfg.training.max_steps = 2
    with pytest.raises(ValueError, match="changed"):
        controller.run_research(cfg, root)


def test_apply_uses_existing_meta_judge(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    root = tmp_path / "research"
    controller.initialize(cfg, root)
    def fake_meta(base, path, **kwargs):
        assert kwargs["rounds"] == 1
        p = kwargs["proposer"]({"active_policy": policy_from_config(base), "recent_results": []})
        return p
    monkeypatch.setattr(controller, "run_meta", fake_meta)
    p = controller.apply_research(cfg, root, tmp_path / "meta")
    assert p["kind"] == "policy"
    with pytest.raises(ValueError):
        controller.apply_research(cfg, root, root)


def test_real_research_query(tmp_path):
    # One real three-seed query exercises training, checkpoint audits and
    # independent qualification; it is not evidence of RSI or a full round.
    cfg = config(tmp_path)
    active = policy_from_config(cfg)
    action = catalog(active, cfg.evolution.population_size)[0]
    contexts, refs = [], []
    for i in range(3):
        seed, audit = 41+i, 12345+i
        initial = judge.initial_genomes(cfg, seed, tmp_path / f"initial{i}")
        contexts.append((initial, seed, audit))
        refs.append(judge.run_arm(cfg, active, initial, seed, audit, 3,
                                  tmp_path / "reference" / str(i)))
    result = judge.evaluate_action(cfg, action, refs, contexts, 3, tmp_path / "query")
    assert result["work"] > 0
    assert len(result["decision"]["pairs"]) == 3
    assert (tmp_path / "query/evidence.json").is_file()


def test_tampered_version_cannot_be_activated(tmp_path):
    cfg = config(tmp_path)
    root = tmp_path / "research"
    version = controller.initialize(cfg, root)["active"]["version"]
    path = root / "versions" / version / "version.json"
    record = json.loads(path.read_text())
    record["source"] = CHALLENGER
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="integrity"):
        controller.rollback(root, version)
