import hashlib
import json
import random
from pathlib import Path

import pytest

from seedcode.core.config import ExperimentConfig
from seedcode.evaluation.examination import SKILLS
from seedcode.evolution.mutation import mutate
from seedcode.evolution.crossover import crossover
from seedcode.meta.policy import (policy_from_config, candidate_policy, apply_policy,
                                  stage_code, heuristic_proposal)
from seedcode.meta.experiment import decide, run_arm, initial_genomes, validate_budget
from seedcode.meta import controller


def proposal(**fitness):
    return {"kind": "policy", "hypothesis": "Test functional reward",
            "changes": {"fitness": fitness}}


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


def test_policy_is_bounded_and_does_not_mutate_base():
    cfg = ExperimentConfig()
    active = policy_from_config(cfg)
    p = candidate_policy(active, proposal(functional_weight=.3), 8)
    assert apply_policy(cfg, p).fitness.functional_weight == .3
    assert cfg.fitness.functional_weight == 0
    for bad in [proposal(functional_weight=float("nan")), proposal(functional_weight=-1),
                proposal(functional_weight=True), proposal(max_params=100),
                {"kind": "policy", "hypothesis": "bad", "changes": {"evaluation": {"exam_seed": 0}}},
                {"kind": "policy", "hypothesis": "bad", "changes": {"evolution": {"population_size": 100}}},
                {"kind": "policy", "hypothesis": "bad", "changes": {"evolution": {"mutation_multipliers": {"exec": 1}}}}]:
        with pytest.raises(ValueError):
            candidate_policy(active, bad, 8)
    p = heuristic_proposal(active, 8, random.Random(1))
    assert candidate_policy(active, p, 8) != active


def test_operators_honor_policy():
    cfg = ExperimentConfig()
    cfg.evolution.mutation_rate = 1
    from seedcode.meta.policy import TRAITS
    cfg.evolution.mutation_multipliers = {k: 0 for k in TRAITS}
    child, changes = mutate(cfg, cfg.evolution)
    assert not changes and child.to_dict() == cfg.to_dict()
    b = cfg.clone()
    b.model.hidden_size = 128
    assert crossover(cfg, b, bias=0)[0].model.hidden_size == 64
    assert crossover(cfg, b, bias=1)[0].model.hidden_size == 128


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


def test_promotion_requires_future_progress_and_retention():
    pairs = [(arm(i, [0, .25, .5]), arm(i, [0, .5, .75])) for i in range(3)]
    assert decide(pairs)["promoted"]
    assert not decide([(arm(i, [0, 0, 0]), arm(i, [0, 0, 0])) for i in range(3)])["promoted"]
    assert not decide([(a, arm(i, [0, .5, .75], cost=2_000_000_000))
                       for i, (a, _) in enumerate(pairs)])["promoted"]
    assert not decide([(a, arm(i, [0, .5, .75], passed=["other"]))
                       for i, (a, _) in enumerate(pairs)])["promoted"]
    assert not decide([(a, arm(i, [0, .75, .25]))
                       for i, (a, _) in enumerate(pairs)])["promoted"]
    with pytest.raises(ValueError):
        decide(pairs[:1])
    pairs[0][1]["points"][1]["suite_id"] = "different"
    with pytest.raises(ValueError):
        decide(pairs)


def test_code_proposal_is_inert_and_stale_paths_rejected(tmp_path):
    root = tmp_path / "repo"
    path = root / "seedcode/evolution/mutation.py"
    path.parent.mkdir(parents=True)
    path.write_text("original")
    p = {"kind": "code", "hypothesis": "Try an operator", "files": [
        {"path": "seedcode/evolution/mutation.py",
         "base_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
         "replacement": "raise RuntimeError('must never execute')"}]}
    out = stage_code(p, root, tmp_path / "staged")
    assert json.loads(out.read_text())["status"] == "review_required"
    assert path.read_text() == "original"
    p["files"][0]["base_sha256"] = "bad"
    with pytest.raises(ValueError):
        stage_code(p, root, tmp_path / "staged")
    p["files"][0]["path"] = "../outside.py"
    with pytest.raises(ValueError):
        stage_code(p, root, tmp_path / "staged")


def test_controller_promotes_and_rolls_back(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    root = tmp_path / "meta"
    monkeypatch.setattr(controller, "initial_genomes", lambda *args: [])
    def fake_arm(base, policy, initial, seed, audit_seed, generations, path):
        scores = [0, .5, .75] if policy["fitness"]["functional_weight"] else [0, .25, .5]
        return arm(seed, scores) | {"audit_seed": audit_seed}
    monkeypatch.setattr(controller, "run_arm", fake_arm)
    result = controller.run_meta(cfg, root, proposals=[proposal(functional_weight=.3)])
    assert result["history"][0]["status"] == "promoted"
    version = result["active"]["version"]
    old = result["history"][0]["parent"]
    assert version != old
    assert ExperimentConfig.from_yaml(result["active"]["config"]).fitness.functional_weight == .3
    context = controller.proposal_context(root)
    assert "audit_seed" not in json.dumps(context)
    assert controller.rollback(root, old)["version"] == old
    assert controller.status(root)["policy"]["fitness"]["functional_weight"] == 0
    cfg.training.max_steps = 2
    with pytest.raises(ValueError, match="changed"):
        controller.run_meta(cfg, root, proposals=[proposal(functional_weight=.3)])


def test_failed_trial_leaves_active_policy(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    root = tmp_path / "meta"
    monkeypatch.setattr(controller, "initial_genomes", lambda *args: [])
    def fail(*args):
        raise RuntimeError("failed training")
    monkeypatch.setattr(controller, "run_arm", fail)
    with pytest.raises(RuntimeError, match="failed training"):
        controller.run_meta(cfg, root, proposals=[proposal(functional_weight=.3)])
    s = controller.status(root)
    assert s["history"][0]["status"] == "failed"
    assert s["policy"]["fitness"]["functional_weight"] == 0


def test_real_paired_trial(tmp_path):
    cfg = config(tmp_path)
    validate_budget(cfg, 3, [1, 2, 3])
    active = policy_from_config(cfg)
    candidate = candidate_policy(active, proposal(functional_weight=.3), 2)
    initial = initial_genomes(cfg, 42, tmp_path / "initial")
    a = run_arm(cfg, active, initial, 42, 12345, 3, tmp_path / "incumbent")
    b = run_arm(cfg, candidate, initial, 42, 12345, 3, tmp_path / "candidate")
    assert len(a["points"]) == len(b["points"]) == 3
    assert a["points"][0]["work"] == b["points"][0]["work"]
    assert a["points"][0]["passed_tasks"] == b["points"][0]["passed_tasks"]
    assert a["points"][-1]["work"] > a["points"][0]["work"]
    assert (tmp_path / "candidate/audit_gen2.json").is_file()


def test_nonlinear_fitness_shaping():
    from seedcode.evaluation.fitness import compute_fitness
    from seedcode.evaluation.evaluator import EvalMetrics
    cfg = ExperimentConfig()
    active = policy_from_config(cfg)
    p = candidate_policy(active, proposal(functional_weight=1., score_powers={"functional": .5}), 8)
    candidate = apply_policy(cfg, p)
    metrics = EvalMetrics()
    metrics.val_loss = 1.
    metrics.perplexity = 2.
    metrics.functional_score = .25
    linear = cfg.clone()
    linear.fitness.functional_weight = 1.
    assert compute_fitness(metrics, candidate.fitness).total_score == pytest.approx(
        compute_fitness(metrics, linear.fitness).total_score + .25)
    for powers in ({"functional": 0}, {"functional": 5}, {"exam": 1}):
        with pytest.raises(ValueError):
            candidate_policy(active, proposal(score_powers=powers), 8)
