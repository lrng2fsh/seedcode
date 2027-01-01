"""M2.1 discrete concept simulator, datasets, sequences, retention and CUDA smoke."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from seedcode.meshconcept.config import MicroArchitectureConfig
from seedcode.meshconcept.datasets.arithmetic import make_primitive_dataset
from seedcode.meshconcept.m21 import concepts as K
from seedcode.meshconcept.m21.common import ResourceBudget, ResourceTracker
from seedcode.meshconcept.m21.representations import fit_representation
from seedcode.meshconcept.m21.training import (
    M21TrainingSpec, evaluate_arrays, split_arrays, train_on_arrays,
)


def _state(**values) -> np.ndarray:
    row = np.zeros((1, len(K.VARIABLES)), dtype=np.int64)
    for name, value in values.items():
        row[0, K.VAR_INDEX[name]] = K.VOCAB[name].index(value)
    return row


def test_concept_simulator_rules_and_determinism():
    # Hand-checked transition rules on valid observable states.
    base = dict(material="metal", temperature_band="warm", physical_state="solid",
                location="room", movement_state="still", integrity="intact",
                container_state="none")
    assert K._rule_target(_state(**base)[0], "heating") == K.VOCAB[
        "temperature_band"].index("hot")
    assert K._rule_target(_state(**{**base, "temperature_band": "hot"})[0], "heating") == \
        K.VOCAB["temperature_band"].index("hot")
    assert K._rule_target(_state(**{**base, "temperature_band": "cold"})[0], "cooling") == 0
    ice_warm = dict(base, material="ice", temperature_band="warm", physical_state="solid")
    assert K._rule_target(_state(**ice_warm)[0], "melting") == K.VOCAB[
        "physical_state"].index("liquid")
    liquid_cool = dict(base, physical_state="liquid", temperature_band="cool")
    assert K._rule_target(_state(**liquid_cool)[0], "freezing") == K.VOCAB[
        "physical_state"].index("solid")
    moving_material = dict(base, location="shelf", movement_state="fast")
    assert K._rule_target(_state(**moving_material)[0], "movement") == K.VOCAB[
        "location"].index("room")
    glass_fast = dict(base, material="glass", movement_state="fast")
    assert K._rule_target(_state(**glass_fast)[0], "collision") == K.VOCAB[
        "integrity"].index("broken")
    assert K._rule_target(_state(**base)[0], "breaking") == K.VOCAB[
        "integrity"].index("cracked")
    closed = dict(base, container_state="closed", location="container")
    assert K._rule_target(_state(**closed)[0], "opening") == K.VOCAB[
        "container_state"].index("open")
    opened = dict(base, container_state="open", location="container")
    assert K._rule_target(_state(**opened)[0], "closing") == K.VOCAB[
        "container_state"].index("closed")
    in_container = dict(base, container_state="open", location="container")
    assert K._rule_target(_state(**in_container)[0], "containment") == K.VOCAB[
        "container_state"].index("closed")
    # Every transition stays within the valid observable state space; rebuilding is deterministic.
    for concept_index in range(len(K.CONCEPTS)):
        assert not K.invalid_state_mask(K.NEXT_CLASS[concept_index]).any()
    table_again = K._build_transition_table()
    assert np.array_equal(table_again, K.TRANSITION_TABLE)
    assert K.N_VALID_STATES > 0


def test_state_splits_and_heldout_sequence_generation_are_reproducible_and_leakage_free():
    first_splits = K.state_splits(20261231)
    second_splits = K.state_splits(20261231)
    for name in ("train", "validation", "test"):
        assert np.array_equal(first_splits[name], second_splits[name])
    train, val, test = (set(first_splits[name].tolist()) for name in
                        ("train", "validation", "test"))
    assert not (train & val) and not (train & test) and not (val & test)
    assert len(train) + len(val) + len(test) == K.N_VALID_STATES
    suites_a = K.generate_sequence_suites(20261231, split=first_splits)
    suites_b = K.generate_sequence_suites(20261231, split=second_splits)
    suites_c = K.generate_sequence_suites(20270101)
    assert set(suites_a) == {
        "seq5_heldout", "seq8_heldout", "seq10_heldout", "unseen_combinations",
        "unseen_initial_states", "retention_mixed_sequences"}
    for name, suite in suites_a.items():
        assert suite.fingerprint() == suites_b[name].fingerprint()
        assert suite.fingerprint() != suites_c[name].fingerprint()
        # Every held-out initial state comes from the held-out test split, never train/val.
        initials = set(suite.initial_valid_indices.tolist())
        assert initials <= test
        assert not (initials & train) and not (initials & val)
    assert suites_a["seq5_heldout"].count == 300 and suites_a["seq5_heldout"].length == 5
    assert suites_a["seq8_heldout"].length == 8
    assert suites_a["seq10_heldout"].count == 300 and suites_a["seq10_heldout"].length == 10
    # Unseen-initial-state suite uses initial states disjoint from the other held-out pools.
    pool = lambda suite: set(suite.initial_valid_indices.tolist())  # noqa: E731
    assert not (pool(suites_a["unseen_initial_states"]) & pool(suites_a["seq5_heldout"]))
    assert not (pool(suites_a["unseen_initial_states"]) & pool(suites_a["seq8_heldout"]))
    assert not (pool(suites_a["unseen_initial_states"]) & pool(suites_a["seq10_heldout"]))
    # Unseen combination suite avoids every canonical observed adjacent pair.
    unseen = suites_a["unseen_combinations"]
    for row in unseen.concepts:
        for step in range(unseen.length - 1):
            assert (int(row[step]), int(row[step + 1])) not in K.OBSERVED_ADJACENT_PAIRS
    # Mixed retention sequences contain at least one old and at least one new concept.
    old_set, new_set = set(K.OLD_INDICES), set(K.NEW_INDICES)
    for row in suites_a["retention_mixed_sequences"].concepts:
        values = set(int(v) for v in row)
        assert values & old_set and values & new_set
    # Trajectories agree with the deterministic simulator table.
    suite = suites_a["seq5_heldout"]
    for row in range(3):
        current = int(suite.initial_valid_indices[row])
        assert np.array_equal(suite.trajectory[row, 0], K.VALID_STATES[current])
        for step in range(suite.length):
            current = int(K.TRANSITION_TABLE[current, int(suite.concepts[row, step])])
            assert np.array_equal(suite.trajectory[row, step + 1], K.VALID_STATES[current])


def test_independent_concept_models_own_weights_and_emit_classification_outputs():
    splits = K.state_splits(20261231)
    cache = K._StateCache(torch.device("cpu"))
    spec = M21TrainingSpec(steps=5, eval_every=5, batch_size=32)
    config = MicroArchitectureConfig(input_dim=K.STATE_DIM,
                                     output_dim=int(K.TARGET_VOCAB_SIZE[0]),
                                     hidden_dim=8, num_hidden_layers=1)
    model_a, result_a = K.train_concept_classifier(
        0, cache, splits, config, spec, seed=1, device=torch.device("cpu"))
    state_b_before = {k: v.clone() for k, v in model_a.state_dict().items()}
    model_b, result_b = K.train_concept_classifier(
        0, cache, splits, config, spec, seed=2, device=torch.device("cpu"))
    # Training model_b did not mutate model_a's weights.
    assert all(torch.equal(state_b_before[k], v) for k, v in model_a.state_dict().items())
    assert all(a is not b and a.data_ptr() != b.data_ptr()
               for a, b in zip(model_a.parameters(), model_b.parameters()))
    assert result_a["state_sha256"] != result_b["state_sha256"]
    assert result_a["param_count"] == 25 * 8 + 8 + 8 * 4 + 4
    x = cache.onehot[:7]
    with torch.inference_mode():
        logits = model_a(x)
    assert tuple(logits.shape) == (7, int(K.TARGET_VOCAB_SIZE[0]))
    assert int(logits.argmax(dim=1).max()) < int(K.TARGET_VOCAB_SIZE[0])
    # Different concepts have different output vocabularies and independent weights.
    config_phys = MicroArchitectureConfig(input_dim=K.STATE_DIM,
                                          output_dim=int(K.TARGET_VOCAB_SIZE[2]),
                                          hidden_dim=8, num_hidden_layers=1)
    model_c, result_c = K.train_concept_classifier(
        2, cache, splits, config_phys, spec, seed=3, device=torch.device("cpu"))
    assert (config_phys.output_dim, config_phys.output_dim) == (3, 3)
    assert result_c["concept"] == "melting"
    assert all(a is not b for a, b in zip(model_a.parameters(), model_c.parameters()))
    evaluation = K.evaluate_individual_mesh({0: model_a, 2: model_c}, cache, splits,
                                            (0, 2))
    assert set(evaluation["per_concept"]) == {"heating", "melting"}
    assert 0.0 <= evaluation["mean_accuracy"] <= 1.0


def test_concept_retention_frozen_models_and_baselines(tmp_path):
    protocol = {"selected_concept_config": {
        "hidden_dim": 8, "num_hidden_layers": 1, "activation": "relu",
        "individual_steps": 1, "baseline_steps": 1,
        "monolithic": {"hidden_dim": 16, "num_hidden_layers": 1, "activation": "relu"},
        "modular": {"trunk_hidden": 16, "trunk_layers": 1, "head_hidden": 8,
                    "activation": "relu"}}}
    tracker = ResourceTracker(ResourceBudget(max_hours=1.0), torch.device("cpu"))
    with tracker.stage("concept_retention_test"):
        result = K._evaluate_retention_arms(
            tmp_path, protocol=protocol, dataset_seed=20261231, seed=42,
            device=torch.device("cpu"), tracker=tracker)
    arms = result["arms"]
    assert set(arms) == {"mesh", "monolithic_sequential", "monolithic_replay",
                         "modular_frozen_experts"}
    mesh = arms["mesh"]
    assert mesh["frozen_checkpoints_unchanged"] is True
    assert mesh["isolated_performance_unchanged"] is True
    assert mesh["isolated_degradation_max_abs"] == 0.0
    expected_growth = int(sum(25 * 8 + 8 + 8 * int(K.TARGET_VOCAB_SIZE[c])
                              + int(K.TARGET_VOCAB_SIZE[c]) for c in K.NEW_INDICES))
    expected_total = int(sum(25 * 8 + 8 + 8 * int(K.TARGET_VOCAB_SIZE[c])
                             + int(K.TARGET_VOCAB_SIZE[c]) for c in range(len(K.CONCEPTS))))
    assert mesh["parameter_growth"] == expected_growth
    assert mesh["total_parameters"] == expected_total
    assert mesh["old_checkpoint_hashes"]["before"] == mesh["old_checkpoint_hashes"]["after"]
    assert 0.0 <= mesh["retention_mixed_sequence_state_accuracy"] <= 1.0
    assert 0.0 <= mesh["mixed_sequences"]["step_full_state_accuracy"] <= 1.0
    assert 0.0 <= mesh["mixed_sequences"]["invalid_state_frequency"] <= 1.0
    for concept_name in K.OLD_CONCEPTS:
        manifest_path = (tmp_path / "models" / "concept_retention" / "pair20261231" /
                         "seed42" / "mesh" / "old" / concept_name / "v1" / "manifest.json")
        assert manifest_path.is_file()
    assert arms["modular_frozen_experts"]["frozen_checkpoints_unchanged"] is True
    assert arms["modular_frozen_experts"]["isolated_performance_unchanged"] is True
    assert arms["monolithic_sequential"]["frozen_checkpoints_unchanged"] is False
    # Parameter/compute accounting is present for every arm.
    for arm in arms.values():
        assert arm["total_parameters"] > 0
        assert arm["new_stage_cost"]["steps_total"] >= 1
        assert arm["new_stage_cost"]["estimated_training_flops"] >= 0.0
        assert "old_capability_retention" in arm
    # The tracker recorded training cost for the concept stage.
    summary = tracker.summary()
    assert summary["totals"]["training_steps"] > 0
    assert summary["totals"]["estimated_training_flops"] > 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device not available")
def test_m21_cuda_training_smoke_when_available():
    device = torch.device("cuda")
    dataset = make_primitive_dataset("add", dataset_seed=123, extrapolation_count=10)
    representation = fit_representation("C2", "add", dataset)
    config = MicroArchitectureConfig(input_dim=2, output_dim=1, hidden_dim=8,
                                     num_hidden_layers=1)
    spec = M21TrainingSpec(steps=3, eval_every=3, batch_size=8)
    model, result = train_on_arrays(
        "add", representation, split_arrays(dataset.train), split_arrays(dataset.val),
        config, spec, seed=3, device=device)
    assert result["device"].startswith("cuda") and result["state_sha256"]
    metrics = evaluate_arrays(model, representation, "add", dataset.test.a[:16],
                              dataset.test.b[:16], dataset.test.target[:16], device=device)
    assert metrics["count"] == 16
    splits = K.state_splits(20261231)
    cache = K._StateCache(device)
    concept_config = MicroArchitectureConfig(input_dim=K.STATE_DIM, output_dim=4,
                                             hidden_dim=8, num_hidden_layers=1)
    _, concept_result = K.train_concept_classifier(
        0, cache, splits, concept_config, spec, seed=3, device=device)
    assert concept_result["state_sha256"] and 0.0 <= concept_result["test_accuracy"] <= 1.0
