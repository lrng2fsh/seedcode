"""M2.3 regression tests: dataset/OOD isolation, representation correctness, rollout
isolation, matched-budget accounting, checkpoints, shared retention, transfer controls,
uncertainty, protocol freezing, resource enforcement and end-to-end smoke/resume."""
from __future__ import annotations

import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from seedcode.meshconcept.m21.common import (
    BudgetExceededError, ResourceBudget, ResourceTracker, load_m21_checkpoint,
)
from seedcode.meshconcept.m22 import models as M22
from seedcode.meshconcept.m22 import world as W22
from seedcode.meshconcept.m22.models import M22TrainSpec
from seedcode.meshconcept.m23 import experiments as E23
from seedcode.meshconcept.m23 import models as BM
from seedcode.meshconcept.m23 import protocol as P23
from seedcode.meshconcept.m23 import world as W23
from seedcode.meshconcept.m23.research import run_research_m23
from seedcode.meshconcept.persistence import state_dict_sha256

REQUIRED_ARTIFACTS = (
    "protocol.json", "environment.json", "dataset_manifest.json",
    "development_selection.json", "stage_a_root_cause_report.json",
    "confirmation_results.json", "architecture_comparison.json",
    "diagnostic_results.json", "intervention_ablations.json",
    "representation_comparisons.json", "composition_depth_results.json",
    "ood_results.json", "retention_results.json", "transfer_results.json",
    "scaling_results.json", "efficiency_results.json", "baseline_comparison.json",
    "statistical_analysis.json", "failed_experiments.json", "learning_curves.json",
    "resource_usage.json", "results.csv", "report.md",
)


def _splits(seed: int = 20290121):
    return W23.make_m23_state_splits(seed)


def _tiny_config(hidden: int = 4):
    return {"hidden_dim": hidden, "num_hidden_layers": 1, "activation": "relu"}


def _tiny_spec(steps: int = 2, batch: int = 16, lr: float = 0.03):
    return M22TrainSpec(steps=steps, batch_size=batch, learning_rate=lr, eval_every=1,
                        stop_on_mastery=False, min_steps_before_mastery=1)


def test_m23_splits_and_ood_pools_are_disjoint_and_structured():
    splits = _splits()
    pools = [splits.base.train, splits.base.validation, splits.base.test,
             splits.base.ood_test, splits.base.unseen_initial_pool, splits.boundary,
             splits.structural, splits.extrapolation, splits.train_stratified]
    row_sets = [W23._rows_set(p) for p in pools]
    for i, a in enumerate(row_sets):
        for j in range(i + 1, len(row_sets)):
            overlap = a & row_sets[j]
            # train_boundary_mixture intentionally reuses half of base.train; it is not in pools
            assert not overlap, f"pool {i} and {j} overlap by {len(overlap)} rows"
    assert bool(((splits.base.ood_test == 3).sum(axis=1) >= 3).all())
    assert bool(((splits.boundary == 3).sum(axis=1) == 2).all())
    assert bool((splits.structural <= 2).all())
    assert bool(((splits.extrapolation == 3).sum(axis=1) >= 5).all())
    k = (splits.train_stratified == 3).sum(axis=1)
    assert set(np.unique(k).tolist()) == {0, 1, 2}
    assert int((k == 0).sum()) == 1000 and int((k == 1).sum()) == 1000
    assert int((k == 2).sum()) == 1000
    # train_boundary_mixture only includes base train plus new boundary states.
    boundary_part = splits.train_boundary_mixture[1500:]
    assert bool(((boundary_part == 3).sum(axis=1) == 2).all())
    assert len(W23._rows_set(boundary_part) & splits.all_evaluation_rows()) == 0
    assert splits.fingerprint() != _splits(20290131).fingerprint()
    # OOD support diagnostic distinguishes coverage levels vs exact overlap.
    support = W23.state_support_summary(splits.base.train, splits.base.ood_test,
                                        seed=20290121)
    assert support["exact_state_overlap_fraction"] == 0.0
    assert support["eval_boundary_level_covered_fraction"] == 0.0
    floors = W23.state_support_summary(splits.base.train, splits.base.test, seed=0)
    assert floors["exact_state_overlap_fraction"] == 0.0
    assert floors["eval_boundary_level_covered_fraction"] == 1.0
    role_states = W23.role_substituted_states(W22.base_concept_set(1)[0],
                                              splits.base.test[:5])
    spec = W22.base_concept_set(1)[0]
    assert np.array_equal(role_states[:, spec.target_var], splits.base.test[:5, spec.source_var])
    assert np.array_equal(role_states[:, spec.source_var], splits.base.test[:5, spec.target_var])


def test_m23_representation_encoding_and_parameter_accounting_are_correct():
    splits = _splits()
    spec = W22.base_concept_set(1)[0]
    states = splits.base.test[:17]
    flat = BM.encode_for_concept(states, spec, "flat", "cpu")
    assert flat.shape == (17, 32)
    canonical = BM.encode_for_concept(states, spec, "canonical_all", "cpu")
    assert canonical.shape == (17, 32)
    t_onehot = torch.nn.functional.one_hot(
        torch.from_numpy(states[:, spec.target_var]), num_classes=4).float()
    s_onehot = torch.nn.functional.one_hot(
        torch.from_numpy(states[:, spec.source_var]), num_classes=4).float()
    assert torch.equal(canonical[:, :4], t_onehot)
    assert torch.equal(canonical[:, 4:8], s_onehot)
    local = BM.encode_for_concept(states, spec, "local_role", "cpu")
    assert local.shape == (17, 8)
    assert torch.equal(local[:, :4], t_onehot)
    assert torch.equal(local[:, 4:8], s_onehot)
    relative = BM.encode_for_concept(states, spec, "local_relative", "cpu")
    assert relative.shape == (17, 12)
    assert torch.equal(relative[:, :8], local)
    diff = (states[:, spec.target_var] - states[:, spec.source_var]) % 4
    diff_onehot = torch.nn.functional.one_hot(
        torch.from_numpy(diff), num_classes=4).float()
    assert torch.equal(relative[:, 8:], diff_onehot)
    concepts = W22.base_concept_set(2)
    ids = np.asarray([0, 0, 1, 1], dtype=np.int64)
    per_sample = BM.encode_per_sample(states[:4], ids, {s.index: s for s in concepts},
                                      "local_role", "cpu")
    assert torch.equal(per_sample[:2], BM.encode_for_concept(
        states[:2], concepts[0], "local_role", "cpu"))
    assert torch.equal(per_sample[2:], BM.encode_for_concept(
        states[2:4], concepts[1], "local_role", "cpu"))
    for mode, hidden, expected_input in (("flat", 24, 32), ("canonical_all", 24, 32),
                                         ("local_role", 32, 8),
                                         ("local_relative", 31, 12)):
        cfg = BM.model_config_for_representation(mode, hidden_dim=hidden)
        model = BM.build_m23_concept_model(cfg, seed=1, device="cpu")
        assert model.param_count() == BM.mesh_param_count_for_config(cfg)
        assert cfg["input_dim"] == expected_input
        x = BM.encode_for_concept(states[:3], spec, mode, "cpu")
        assert x.shape[1] == expected_input
        assert tuple(model(x).shape) == (3, 4)
    # Frozen per-model cap raised in M2.3 permits matched 30-concept capacity.
    protocol = {"resource_budget": {"max_parameters_per_model": 100000}}
    for kind in ("monolithic", "modular"):
        arch = E23.E22._find_dense_architecture(kind, 32, 30, 44760, protocol)
        assert arch["capped_by_resource_budget"] is False
        assert abs(arch["param_count"] - 44760) / 44760 <= 0.02


def test_m23_matched_example_budget_and_rollout_isolation():
    splits = _splits()
    concepts = W22.base_concept_set(10)
    protocol = P23.create_m23_protocol(resource_budget={"max_hours": 1.0})
    assert protocol.transfer_config["dense_matched_steps"] == 2800
    base_steps = int(protocol.base_config["steps"])
    base_batch = int(protocol.base_config["batch_size"])
    dense_batch = int(protocol.transfer_config["dense_batch_size"])
    mesh_examples = base_steps * base_batch * 10
    dense_examples = protocol.transfer_config["dense_matched_steps"] * dense_batch
    assert mesh_examples == dense_examples == 1_433_600
    # Rollout generation excludes all evaluation pools and uses training initial states only.
    eval_rows = splits.all_evaluation_rows()
    rollout, meta = W23.generate_rollout_states(
        concepts, splits.base.train, length=5, max_states=600, seed=20290121,
        exclude_states=[splits.evaluation_states()[k] for k in splits.evaluation_states()])
    assert len(rollout) > 0
    assert len(W23._rows_set(rollout) & eval_rows) == 0
    assert meta["excluded_evaluation_overlap_rows"] >= 0
    assert meta["generated_with"].startswith("exact rule transitions from training")
    # Every confirmation training-pool builder removes evaluation rows.
    for arm in (
            {"coverage": "stratified", "composition_training": "none"},
            {"coverage": "standard", "composition_training": "rollout"},
            {"coverage": "standard", "composition_training": "rollout_length10"},
            {"coverage": "standard", "composition_training": "error_augmentation"}):
        train_pool, pool_meta = E23.build_training_pool(concepts, splits, arm, seed=1,
                                                        rollout_max_states=500)
        assert len(train_pool) > 0
        assert len(W23._rows_set(train_pool) & eval_rows) == 0
        assert pool_meta["mixed_pool_fingerprint"]
    # Coverage pools have documented boundary-count distributions.
    stratified, meta_s = W23.get_training_states(splits, "stratified")
    assert set(np.unique((stratified == 3).sum(axis=1)).tolist()) == {0, 1, 2}
    assert meta_s["coverage"] == "stratified"


def test_m23_checkpoint_integrity_and_independent_model_preservation(tmp_path):
    splits = _splits()
    concepts = W22.base_concept_set(2)
    old_model, old_result = BM.train_mesh_concept_m23(
        concepts[0], splits.base.train, splits.base.validation,
        representation="flat", model_config=_tiny_config(), spec=_tiny_spec(),
        seed=5, device="cpu", save_directory=tmp_path / "old" / "v1",
        overwrite_checkpoint=False)
    load_dir = tmp_path / "old" / "v1"
    state, manifest = load_m21_checkpoint(load_dir)
    assert manifest["tensor_sha256"] == old_result["state_sha256"]
    assert state_dict_sha256(old_model.state_dict()) == old_result["state_sha256"]
    old_file_bytes = (load_dir / "weights_file_placeholder").exists()  # no-op clarity
    weights_path = load_dir / "state.pt"
    old_bytes = weights_path.read_bytes()
    manifest_bytes = (load_dir / "manifest.json").read_bytes()
    old_hash = state_dict_sha256(old_model.state_dict())
    # Train a new independent concept initialized from old weights; old model/checkpoint
    # must be untouched.
    new_spec = replace(concepts[0], index=10, threshold=2)
    init_state = {k: v.detach().clone() for k, v in old_model.state_dict().items()}
    new_model, new_result = BM.train_mesh_concept_m23(
        new_spec, splits.train_stratified, splits.base.validation,
        representation="flat", model_config=_tiny_config(), spec=_tiny_spec(),
        seed=6, device="cpu", init_state=init_state)
    assert new_result["init_source"] == "external_state_dict"
    assert state_dict_sha256(old_model.state_dict()) == old_hash
    assert weights_path.read_bytes() == old_bytes
    assert (load_dir / "manifest.json").read_bytes() == manifest_bytes
    assert new_result["state_sha256"] != old_result["state_sha256"]
    # Tampered checkpoint file is rejected.
    weights_path.write_bytes(old_bytes + b"tamper")
    with pytest.raises(ValueError, match="weights file hash mismatch"):
        load_m21_checkpoint(load_dir)
    weights_path.write_bytes(old_bytes)
    # Checkpoint recreation without overwrite is rejected.
    with pytest.raises(FileExistsError):
        BM.save_m21_checkpoint(load_dir, {"x": torch.zeros(1)}, {"x": 1}, overwrite=False)


def test_m23_shared_representation_retention_and_transfer_controls():
    splits = _splits()
    base = W22.base_concept_set(2)
    related = [replace(s, index=10 + i) for i, s in enumerate(W22.related_concept_set(base))]
    spec = _tiny_spec(steps=2, batch=16, lr=0.05)
    # Independent transfer controls: related vs unrelated vs scratch init, old untouched.
    old_model, old_result = BM.train_mesh_concept_m23(
        base[0], splits.base.train, splits.base.validation, representation="flat",
        model_config=_tiny_config(), spec=spec, seed=11, device="cpu")
    unrelated_model, _ = BM.train_mesh_concept_m23(
        base[1], splits.base.train, splits.base.validation, representation="flat",
        model_config=_tiny_config(), spec=spec, seed=12, device="cpu")
    old_hash = state_dict_sha256(old_model.state_dict())
    related_state = {k: v.detach().clone() for k, v in old_model.state_dict().items()}
    unrelated_state = {k: v.detach().clone()
                       for k, v in unrelated_model.state_dict().items()}
    new_concept = related[0]
    m_rel, r_rel = BM.train_mesh_concept_m23(
        new_concept, splits.base.train, splits.base.validation, representation="flat",
        model_config=_tiny_config(), spec=spec, seed=21, device="cpu",
        init_state=related_state)
    m_unrel, r_unrel = BM.train_mesh_concept_m23(
        new_concept, splits.base.train, splits.base.validation, representation="flat",
        model_config=_tiny_config(), spec=spec, seed=21, device="cpu",
        init_state=unrelated_state)
    m_scratch, r_scratch = BM.train_mesh_concept_m23(
        new_concept, splits.base.train, splits.base.validation, representation="flat",
        model_config=_tiny_config(), spec=spec, seed=21, device="cpu")
    assert r_rel["init_source"] == "external_state_dict"
    assert r_unrel["init_source"] == "external_state_dict"
    assert r_scratch["init_source"] is None
    assert len({r_rel["state_sha256"], r_unrel["state_sha256"],
                r_scratch["state_sha256"]}) == 3
    assert state_dict_sha256(old_model.state_dict()) == old_hash
    # Shared representation hybrid freezes encoder after phase 1 and uses independent heads.
    hybrid, info = BM.train_shared_encoder_hybrid_m23(
        base, splits.base.train, splits.base.validation, representation="flat",
        encoder_config={"trunk_hidden": 4, "trunk_layers": 1, "head_hidden": 2,
                        "activation": "relu"},
        head_config=_tiny_config(), dense_spec=_tiny_spec(steps=1, batch=16, lr=0.05),
        head_spec=_tiny_spec(steps=1, batch=16, lr=0.05), seed=31, device="cpu")
    assert info["encoder_frozen_after_phase1"] is True
    assert set(hybrid.heads) == {0, 1}
    assert all(not p.requires_grad for p in hybrid.encoder_trunk.parameters())
    encoder_hash = state_dict_sha256(hybrid.encoder_trunk.state_dict())
    head0_hash = state_dict_sha256(hybrid.heads[0].state_dict())
    # Frozen shared encoder + old heads when training only a new head row in modular context.
    model = M22.build_modular_model(32, 4, seed=41, trunk_hidden=6, trunk_layers=1,
                                    head_hidden=3, device="cpu")
    BM.train_modular_m23(model, [base[0]], splits.base.train, splits.base.validation,
                         representation="flat", spec=_tiny_spec(steps=2, batch=16, lr=0.05),
                         seed=42, device="cpu", trainable_concept_indices=[0])
    trunk_before = state_dict_sha256(model.trunk.state_dict())
    old_rows = {
        name: getattr(model, name).detach()[:2].clone()
        for name in ("head_w1", "head_b1", "head_w2", "head_b2")}
    local_new = replace(new_concept, index=2)
    BM.train_modular_m23(model, [local_new], splits.base.train, splits.base.validation,
                         representation="flat", spec=_tiny_spec(steps=3, batch=16, lr=0.05),
                         seed=43, device="cpu", freeze_trunk=True,
                         trainable_concept_indices=[2])
    assert state_dict_sha256(model.trunk.state_dict()) == trunk_before
    for name in old_rows:
        assert torch.equal(old_rows[name], getattr(model, name).detach()[:2])
    assert not torch.equal(old_rows["head_w1"],
                           getattr(model, "head_w1").detach()[2])
    # New independent head training does not touch existing hybrid heads or encoder.
    new_head, _ = BM.train_mesh_concept_m23(
        replace(base[0], index=99), splits.base.train, splits.base.validation,
        representation="flat", model_config=_tiny_config(), spec=_tiny_spec(),
        seed=44, device="cpu")
    assert state_dict_sha256(hybrid.encoder_trunk.state_dict()) == encoder_hash
    assert state_dict_sha256(hybrid.heads[0].state_dict()) == head0_hash
    assert new_head is not hybrid.heads[0]


def test_m23_uncertainty_metrics_and_estimator_are_well_formed():
    assert BM.expected_calibration_error([1.0, 0.0], [1.0, 0.0]) == pytest.approx(0.0)
    assert 0.0 <= BM.expected_calibration_error([0.9, 0.6, 0.2], [1.0, 0.0, 0.0]) <= 1.0
    assert BM.roc_auc_binary([0.1, 0.8, 0.9], [0, 0, 1]) == pytest.approx(1.0)
    assert BM.roc_auc_binary([0.9, 0.8, 0.1], [0, 0, 1]) == pytest.approx(0.0)
    sel = BM.selective_prediction_summary([0.9, 0.8, 0.2], [1.0, 1.0, 0.0],
                                          coverage_levels=(0.5, 1.0))
    assert sel["0.5"]["accuracy"] == 1.0 and sel["0.5"]["risk"] == 0.0
    assert sel["1.0"]["coverage"] == 1.0
    states = np.asarray(splits_states := _splits().base.test[:20])
    ref = _splits().base.train[:100]
    dist = BM.minimum_hamming_distances(states, ref)
    assert dist.shape == (20,) and float(dist.min()) >= 0.0
    X = np.asarray([[0.9, 0.1, 0.0, 0.0], [0.2, 1.0, 0.5, 0.4],
                    [0.8, 0.2, 0.1, 0.1], [0.1, 1.4, 0.6, 0.5]])
    y = np.asarray([0.0, 1.0, 0.0, 1.0])
    est = BM.LogisticUncertaintyEstimator().fit(X, y)
    probs = est.predict_proba(X)
    assert probs.shape == (4,) and bool(((probs >= 0) & (probs <= 1)).all())
    assert float(probs[1]) > float(probs[0])
    concepts = W22.base_concept_set(1)
    model, _ = BM.train_mesh_concept_m23(
        concepts[0], _splits().base.train, _splits().base.validation,
        representation="flat", model_config=_tiny_config(), spec=_tiny_spec(),
        seed=51, device="cpu")
    uncertainty = BM.evaluate_concept_uncertainty(
        model, concepts[0], states, "flat", ref, device="cpu")
    assert 0.0 <= uncertainty["ece"] <= 1.0
    assert 0.0 <= uncertainty["mean_confidence"] <= 1.0
    assert set(uncertainty["selective"]) == {"0.5", "0.8", "1.0"}
    assert np.isfinite(uncertainty["entropy"]).all()


def test_m23_protocol_freezing_tamper_and_budget_guards(tmp_path):
    protocol = P23.create_m23_protocol(
        resource_budget={"max_hours": 1.0}, seeds=(42, 43))
    assert protocol.created_before_formal_run is True
    assert set(protocol.fingerprints["confirmation"]) == {str(s) for s in
                                                          protocol.confirmation_dataset_seeds}
    P23.verify_m23_fingerprints(protocol)
    path = tmp_path / "m23_protocol.json"
    P23.save_m23_protocol(protocol, path)
    loaded = P23.load_m23_protocol(path)
    assert loaded.protocol_sha256 == protocol.protocol_sha256
    assert loaded.to_dict() == protocol.to_dict()
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["thresholds"]["gate_b_generalization"]["seq10_accuracy_min"] = 0.1
    with pytest.raises(ValueError, match="hash mismatch"):
        P23.M23Protocol.from_dict(raw)
    raw2 = json.loads(path.read_text(encoding="utf-8"))
    raw2["seeds"] = [42]
    with pytest.raises(ValueError, match="hash mismatch"):
        P23.M23Protocol.from_dict(raw2)
    # Cumulative program cap: prior 1.748 h + 8 h request exceeds 8 h.
    with pytest.raises(ValueError, match="cumulative"):
        P23.create_m23_protocol(resource_budget={"max_hours": 8.0})
    with pytest.raises(ValueError, match="two independent"):
        P23.create_m23_protocol(confirmation_dataset_seeds=(20290121,))
    with pytest.raises(ValueError, match="distinct"):
        P23.create_m23_protocol(audit_dataset_seed=20290121)
    tampered = P23.create_m23_protocol(base_config={"steps": 3}, seeds=(42, 43))
    assert tampered.protocol_sha256 != protocol.protocol_sha256


def test_m23_resource_limits_are_enforced(tmp_path):
    budget = ResourceBudget(max_hours=1.0, max_parameters_per_model=100)
    tracker = ResourceTracker(budget, torch.device("cpu"),
                              state_path=tmp_path / "resource.json")
    with pytest.raises(BudgetExceededError, match="above configured maximum"):
        tracker.check_model(101)
    tiny_budget = ResourceBudget(max_hours=1e-9, max_parameters_per_model=100000)
    over = ResourceTracker(tiny_budget, torch.device("cpu"))
    with pytest.raises(BudgetExceededError, match="budget exceeded"):
        with over.stage("too_long"):
            pass
    splits = _splits()
    concepts = W22.base_concept_set(1)
    with pytest.raises(BudgetExceededError, match="above configured maximum"):
        BM.train_mesh_concept_m23(
            concepts[0], splits.base.train, splits.base.validation,
            representation="flat", model_config=_tiny_config(), spec=_tiny_spec(),
            seed=1, device="cpu", tracker=tracker)
    with pytest.raises(BudgetExceededError, match="budget exceeded"):
        BM.train_mesh_concept_m23(
            concepts[0], splits.base.train, splits.base.validation,
            representation="flat", model_config=_tiny_config(), spec=_tiny_spec(),
            seed=1, device="cpu", tracker=over)
    ok = ResourceTracker(ResourceBudget(max_hours=1.0, max_parameters_per_model=100000),
                         torch.device("cpu"), state_path=tmp_path / "ok_resource.json")
    with ok.stage("ok"):
        BM.train_mesh_concept_m23(
            concepts[0], splits.base.train, splits.base.validation,
            representation="flat", model_config=_tiny_config(), spec=_tiny_spec(),
            seed=1, device="cpu", tracker=ok)
    summary = ok.summary()
    assert summary["totals"]["training_steps"] == 2
    assert summary["totals"]["training_examples"] == 32
    assert summary["totals"]["wall_seconds"] > 0.0
    assert (tmp_path / "ok_resource.json").exists()


def test_research_m23_smoke_exercises_all_paths_and_resumes(tmp_path):
    output = tmp_path / "m23_smoke"
    first = run_research_m23(output, device="cpu", max_hours=1.0, smoke=True,
                             force=False, verbose=False)
    assert first["decision"] == "SMOKE_ONLY"
    assert first["formal_protocol_run"] is False
    for name in REQUIRED_ARTIFACTS:
        assert (output / name).is_file(), f"missing M2.3 artifact {name}"
    assert (output / "plots").is_dir() and any((output / "plots").glob("*.svg"))
    confirmation = json.loads((output / "confirmation_results.json").read_text(
        encoding="utf-8"))
    assert confirmation["decision"] == "SMOKE_ONLY"
    for gate in ("gate_a_diagnosis", "gate_b_generalization", "gate_c_continual",
                 "gate_d_transfer", "gate_e_efficiency", "gate_f_preservation"):
        assert gate in confirmation["gates"]
    root_cause = json.loads((output / "stage_a_root_cause_report.json").read_text(
        encoding="utf-8"))
    assert "oracle_controls" in root_cause
    for control in ("fully_learned_composition", "perfect_intermediate_inputs",
                    "one_learned_concept_oracle_rest",
                    "one_oracle_transition_learned_rest",
                    "controlled_state_perturbations", "intermediate_state_evaluation",
                    "identical_training_coverage"):
        assert control in root_cause["oracle_controls"]
    scaling = json.loads((output / "scaling_results.json").read_text(encoding="utf-8"))
    assert scaling["counts"] == [10, 25]
    assert all(r["routing"]["oracle_routing_used"] for r in scaling["runs"])
    assert all(not r["routing"]["learned_routing"] for r in scaling["runs"])
    retention = json.loads((output / "retention_results.json").read_text(encoding="utf-8"))
    arms = retention["runs"][0]["arms"]
    for arm in ("mesh_frozen", "monolithic_sequential", "monolithic_replay",
                "modular_sequential", "modular_replay"):
        assert arm in arms
    assert arms["mesh_frozen"]["old_checkpoints_unchanged"] is True
    transfer = json.loads((output / "transfer_results.json").read_text(encoding="utf-8"))
    tr = transfer["runs"][0]
    for variant in ("from_scratch", "related_weight_init", "unrelated_weight_init"):
        assert variant in tr["variants"]
    assert "conventional_modular_transfer" in tr
    assert "conventional_monolithic_transfer" in tr
    assert tr["old_retention"]["old_checkpoints_unchanged"] is True
    manifest = json.loads((output / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert "disjoint" in manifest["evaluation_independence"]
    resource = json.loads((output / "resource_usage.json").read_text(encoding="utf-8"))
    assert resource["totals"]["wall_seconds"] > 0.0
    assert resource["budget"]["max_hours"] <= 6.25
    report = (output / "report.md").read_text(encoding="utf-8")
    for heading in ("Final research decision", "Stage A", "Controlled architecture",
                    "Retention", "transfer", "efficiency", "Scaling", "Limitations",
                    "Reproduction"):
        assert heading in report
    with open(output / "results.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows and set(rows[0]) == {"run", "arm", "group", "metric", "value"}
    # Resume uses cached stages and does not duplicate resource accounting.
    second = run_research_m23(output, device="cpu", max_hours=1.0, smoke=True,
                              force=False, verbose=False)
    assert second["decision"] == "SMOKE_ONLY"
    resource_after = json.loads((output / "resource_usage.json").read_text(encoding="utf-8"))
    assert resource_after["totals"]["wall_seconds"] == pytest.approx(
        resource["totals"]["wall_seconds"])
    assert resource_after["totals"]["training_steps"] == resource["totals"]["training_steps"]
    # Confirmation requires a frozen protocol file.
    with pytest.raises(FileNotFoundError, match="frozen M2.3 protocol not found"):
        run_research_m23(tmp_path / "no_protocol", device="cpu",
                         protocol_path=tmp_path / "missing.json", stage="confirmation",
                         smoke=False, verbose=False)


def test_research_m23_cli_cuda_unavailable_is_clear_error(tmp_path, monkeypatch, capsys):
    from seedcode.api.cli import main
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    output = tmp_path / "m23_cuda_error"
    monkeypatch.setattr(sys, "argv", [
        "seedcode", "mesh", "research-m23", "--device", "cuda", "--max-hours", "1",
        "--output", str(output), "--smoke"])
    with pytest.raises(SystemExit) as excinfo:
        main()
    assert int(excinfo.value.code or 0) == 2
    captured = capsys.readouterr()
    assert "CUDA requested but unavailable" in captured.err
    assert not (output / "confirmation_results.json").exists()
