"""Regression tests for research integrity and inherited training."""
from pathlib import Path
import torch
from seedcode.core.config import ExperimentConfig, DataConfig
from seedcode.datasets.code_dataset import build_dataloaders, split_documents
from seedcode.evolution.engine import EvolutionEngine
from seedcode.evolution.individual import Individual
from seedcode.models.transformer import TinyCodeModel
from seedcode.evolution.weight_inherit import inherit_weights


def test_split_before_windowing(tmp_path):
    for name, char in [("a.py", "a"), ("b.py", "b"), ("c.py", "c")]:
        (tmp_path / name).write_text(char * 100)
    cfg = DataConfig(dataset_path=str(tmp_path), max_seq_length=8)
    train, val, test = split_documents(cfg)
    assert train == ["a" * 100]
    assert val == ["b" * 100]
    assert test == ["c" * 100]
    train_loader, val_loader, test_loader, tok = build_dataloaders(cfg, train_batch_size=7)
    assert train_loader.batch_size == 7
    assert tok.encode("b") == [tok.unk_id]
    assert len(train_loader.dataset) == len(val_loader.dataset) == len(test_loader.dataset) == 92


def test_small_corpus_disjoint_ranges(tmp_path):
    (tmp_path / "one.py").write_text("a" * 80 + "b" * 10 + "c" * 10)
    cfg = DataConfig(dataset_path=str(tmp_path), max_seq_length=4)
    assert split_documents(cfg) == (["a" * 80], ["b" * 10], ["c" * 10])


def test_child_checkpoint_propagated(tmp_path):
    cfg = ExperimentConfig()
    cfg.weight_inherit.enabled = True
    cfg.evolution.population_size = 1
    cfg.evolution.elitism_count = 1
    parent = Individual(config=cfg, artifact_path=str(tmp_path))
    path = tmp_path / "checkpoints" / "final_model.pt"
    TinyCodeModel(cfg.model).save(path)
    engine = EvolutionEngine(cfg, tmp_path)
    child = engine.create_next_generation([parent], 1)[0]
    assert child.parent_checkpoint == str(path)
    assert child.to_dict()["parent_checkpoint"] == str(path)
    model = TinyCodeModel(cfg.model)
    model, copied = inherit_weights(model, path)
    assert "tok_emb.weight" in copied
    assert all(not name.endswith("mask") for name in copied)
    assert torch.equal(model.tok_emb.weight, TinyCodeModel.load(path).tok_emb.weight)


def test_pareto_drives_parent_selection(tmp_path):
    cfg = ExperimentConfig()
    cfg.multi_objective.enabled = True
    cfg.evolution.population_size = 1
    cfg.evolution.elitism_count = 1
    winner = Individual(config=cfg.clone(), fitness_score=1, eval_metrics={"param_count": 10})
    loser = Individual(config=cfg.clone(), fitness_score=0, eval_metrics={"param_count": 20})
    child = EvolutionEngine(cfg, tmp_path).create_next_generation([loser, winner], 1)[0]
    assert child.parent_ids == [winner.id]
