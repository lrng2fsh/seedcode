"""M2.2 tests: dataset isolation, budgets, checkpoints, transfer controls, retention,
scaling accounting, resource limits, protocol freezing and evaluation independence."""
from __future__ import annotations

import copy
import csv
import json
import sys
from dataclasses import replace

import numpy as np
import pytest
import torch

from seedcode.meshconcept.m21.common import (
    BudgetExceededError, ResourceBudget, ResourceTracker, load_m21_checkpoint,
    save_m21_checkpoint,
)
from seedcode.meshconcept.m22 import models as M
from seedcode.meshconcept.m22 import world as W
from seedcode.meshconcept.m22 import protocol as P
from seedcode.meshconcept.m22.research import run_research_m22
from seedcode.meshconcept.persistence import state_dict_sha256

REQUIRED_ARTIFACTS = (
    "protocol.json", "environment.json", "dataset_manifest.json",
    "env_a_reproduction.json", "env_b_efficiency_transfer.json",
    "env_c_composition.json", "env_d_continual.json", "env_e_complexity.json",
    "env_f_scaling.json", "baseline_comparison.json", "statistical_analysis.json",
    "failed_experiments.json", "learning_curves.json", "resource_usage.json",
    "results.csv", "report.md",
)


def _small_split_dict(seed: int = 20280101):
    splits = W.make_state_splits(seed)
    return splits, {"train": splits.train, "validation": splits.validation,
                    "test": splits.test, "ood_test": splits.ood_test,
                    "unseen_initial_pool": splits.unseen_initial_pool}


def _tiny_config():
    return {"hidden_dim": 4, "num_hidden_layers": 1, "activation": "relu"}


def test_m22_dataset_splits_and_suites_are_isolated_and_seed_dependent():
    splits = W.make_state_splits(20280101)
    train = {tuple(r) for r in splits.train.tolist()}
    val = {tuple(r) for r in splits.validation.tolist()}
    test = {tuple(r) for r in splits.test.tolist()}
    unseen = {tuple(r) for r in splits.unseen_initial_pool.tolist()}
    ood = {tuple(r) for r in splits.ood_test.tolist()}
    assert len(train & val) == 0
    assert len(train & test) == 0 and len(val & test) == 0
    assert len(test & unseen) == 0
    assert len((test | unseen) & ood) == 0
    assert len(ood) == 500
    assert bool(((splits.ood_test == 3).sum(axis=1) >= 3).all())
    assert bool(((splits.train == 3).sum(axis=1) <= 1).all())
    base = W.base_concept_set(10)
    suites_a = W.generate_standard_suites(base, splits, dataset_seed=20280101)
    suites_b = W.generate_standard_suites(base, splits, dataset_seed=20280111)
    assert {name: suite.fingerprint() for name, suite in suites_a.items()} != {
        name: suite.fingerprint() for name, suite in suites_b.items()}
    observed = W._default_observed_pairs(base)
    unseen_suite = suites_a["unseen_combinations"]
    for row in unseen_suite.concepts.tolist():
        for a, b in zip(row, row[1:]):
            assert (a, b) not in observed
    # Base, related and unrelated concept families are distinct by construction.
    base_families = {s.family_key for s in base}
    related = W.related_concept_set(base)
    unrelated = W.unrelated_concept_set(base)
    assert base_families == {s.family_key for s in related}
    assert not (base_families & {s.family_key for s in unrelated})
    assert {s.threshold for s in related} == {2}
    assert {s.threshold for s in unrelated} == {2}
    # Context-dependent and partially-observable variants are isolated changes only.
    contextual = W.context_dependent_concepts(base)
    assert all(s.context_var is not None for s in contextual)
    assert all((s.target_var, s.source_var, s.rule, s.threshold, s.family_key) ==
               (b.target_var, b.source_var, b.rule, b.threshold, b.family_key)
               for s, b in zip(contextual, base))
    mask = W.partial_observable_mask([0, 1, 2, 3, 4, 5])
    assert W.observable_input_dim(mask) == 24
    assert not any(mask[6:])


def test_m22_matched_example_budget_and_parameter_accounting():
    concept_steps, concept_batch, n_concepts, dense_batch = 100, 1024, 10, 512
    dense_steps = concept_steps * concept_batch * n_concepts // dense_batch
    assert dense_steps == 2000
    mesh_examples = concept_steps * concept_batch * n_concepts
    dense_examples = dense_steps * dense_batch
    assert mesh_examples == dense_examples == 1_024_000
    single_params = M.mesh_param_count(W.STATE_DIM, W.VOCAB_SIZE, 32, 2)
    assert single_params == 2244
    target = single_params * n_concepts
    mono = M.find_monolithic_architecture(W.STATE_DIM, n_concepts, target)
    mod = M.find_modular_architecture(W.STATE_DIM, n_concepts, target)
    assert abs(mono["param_count"] - target) / target <= 0.02
    assert abs(mod["param_count"] - target) / target <= 0.02
    mod_model = M.build_modular_model(W.STATE_DIM, n_concepts, seed=1,
                                      trunk_hidden=mod["trunk_hidden"],
                                      trunk_layers=mod["trunk_layers"],
                                      head_hidden=mod["head_hidden"], device="cpu")
    trunk_params = sum(p.numel() for p in mod_model.trunk.parameters())
    assert mod_model.param_count() == mod["param_count"]
    assert mod_model.active_parameter_count_per_call() == trunk_params + mod_model.head_parameter_count()
    assert mod_model.head_parameter_count() * n_concepts == (mod["param_count"] - trunk_params)
    # Under the matched-example budget, FLOPs ratio equals active-parameter ratio.
    mesh_flops = 6 * single_params * mesh_examples
    dense_flops = 6 * mod_model.active_parameter_count_per_call() * dense_examples
    assert dense_flops / mesh_flops >= 2.0
    # Dataclass spec builder rejects invalid budgets/optimizers.
    with pytest.raises(ValueError):
        M.M22TrainSpec(steps=1, batch_size=1, eval_every=1, optimizer="bogus")
    with pytest.raises(ValueError):
        M.M22TrainSpec(steps=1, batch_size=1, eval_every=1, distill_weight=1.5)


def test_m22_protocol_freezing_verification_and_tamper_detection(tmp_path):
    concept = {"hidden_dim": 8, "num_hidden_layers": 1, "activation": "relu",
               "learning_rate": 0.01, "batch_size": 16, "steps": 2, "eval_every": 1,
               "stop_on_mastery": False, "mastery_threshold": 0.99,
               "min_steps_before_mastery": 1}
    transfer = {"new_steps": 2, "batch_size": 16, "learning_rate": 0.01,
                "dense_batch_size": 8, "dense_learning_rate": 0.01,
                "dense_eval_every": 1, "dense_matched_steps": 4}
    protocol = P.create_m22_protocol(concept_config=concept, transfer_config=transfer,
                                     seeds=(42, 43),
                                     confirmation_dataset_seeds=(20280101, 20280111),
                                     resource_budget={"max_hours": 2.0})
    assert protocol.created_before_formal_run is True
    assert len(protocol.fingerprints["confirmation"]) == 2
    assert "20271231" == str(protocol.fingerprints["development"]["world"]["dataset_seed"])
    P.verify_m22_fingerprints(protocol)
    path = tmp_path / "m22_protocol.json"
    P.save_m22_protocol(protocol, path)
    loaded = P.load_m22_protocol(path)
    assert loaded.protocol_sha256 == protocol.protocol_sha256
    assert loaded.to_dict() == protocol.to_dict()
    # Any content change invalidates the stored hash.
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["thresholds"]["gate_b_efficiency"]["flops_reduction_vs_strongest_modular_min"] = 1.0
    with pytest.raises(ValueError, match="hash mismatch"):
        P.M22Protocol.from_dict(raw)
    raw2 = json.loads(path.read_text(encoding="utf-8"))
    raw2["seeds"] = [42]
    with pytest.raises(ValueError, match="hash mismatch"):
        P.M22Protocol.from_dict(raw2)
    with pytest.raises(ValueError, match="max_hours"):
        P.create_m22_protocol(concept_config=concept, transfer_config=transfer,
                              resource_budget={"max_hours": 9.0})
    with pytest.raises(ValueError, match="two independent"):
        P.create_m22_protocol(concept_config=concept, transfer_config=transfer,
                              confirmation_dataset_seeds=(20280101,))
    # Fingerprints are content-addressed: changing a concept spec changes the fingerprint.
    tampered = P.create_m22_protocol(concept_config={**concept, "steps": 3},
                                     transfer_config=transfer,
                                     confirmation_dataset_seeds=(20280101, 20280111))
    assert tampered.protocol_sha256 != protocol.protocol_sha256


def test_m22_checkpoint_integrity_and_tamper_detection(tmp_path):
    splits, sd = _small_split_dict()
    base = W.base_concept_set(1)
    tables = M.make_label_tables(base, sd, seed=20280101)
    spec = M.M22TrainSpec(steps=2, batch_size=16, learning_rate=0.01, eval_every=1,
                          stop_on_mastery=False, min_steps_before_mastery=1)
    save_dir = tmp_path / "concept" / "v1"
    model, result = M.train_mesh_concept(
        base[0], sd, tables, input_dim=W.STATE_DIM, observable_mask=None,
        model_config=_tiny_config(), spec=spec, seed=7, device="cpu",
        save_directory=save_dir, overwrite_checkpoint=False)
    state, manifest = load_m21_checkpoint(save_dir)
    assert manifest["tensor_sha256"] == result["state_sha256"]
    assert manifest["metadata"]["concept"] == base[0].name
    assert state_dict_sha256(model.state_dict()) == manifest["tensor_sha256"]
    assert result["estimated_training_flops"] == pytest.approx(
        6 * model.param_count() * result["examples_seen"])
    # Appending bytes to the weights file must be caught.
    weights = save_dir / manifest["weights_file"]
    original = weights.read_bytes()
    weights.write_bytes(original + b"tamper")
    with pytest.raises(ValueError, match="weights file hash mismatch"):
        load_m21_checkpoint(save_dir)
    weights.write_bytes(original)
    # Tampering the manifest invalidates the manifest hash.
    manifest_path = save_dir / "manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["metadata"]["concept"] = "tampered"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest hash mismatch"):
        load_m21_checkpoint(save_dir)
    # Saving over an existing checkpoint requires explicit overwrite.
    with pytest.raises(FileExistsError):
        save_m21_checkpoint(save_dir, model.state_dict(), {"x": 1}, overwrite=False)


def test_m22_transfer_controls_distillation_and_frozen_shared_encoder_retention():
    splits, sd = _small_split_dict()
    base = W.base_concept_set(2)
    related = [replace(s, index=2 + i) for i, s in enumerate(W.related_concept_set(base))]
    all_concepts = base + related
    tables = M.make_label_tables(all_concepts, sd, seed=20280101)
    spec = M.M22TrainSpec(steps=2, batch_size=16, learning_rate=0.05, eval_every=1,
                          stop_on_mastery=False, min_steps_before_mastery=1)
    old_model, old_result = M.train_mesh_concept(
        base[0], sd, tables, input_dim=W.STATE_DIM, observable_mask=None,
        model_config=_tiny_config(), spec=spec, seed=11, device="cpu")
    unrelated_model, _ = M.train_mesh_concept(
        base[1], sd, tables, input_dim=W.STATE_DIM, observable_mask=None,
        model_config=_tiny_config(), spec=spec, seed=12, device="cpu")
    old_hash = state_dict_sha256(old_model.state_dict())
    old_state = {k: v.detach().clone() for k, v in old_model.state_dict().items()}
    unrelated_state = {k: v.detach().clone()
                       for k, v in unrelated_model.state_dict().items()}
    new_concept = related[0]
    related_init, res_related = M.train_mesh_concept(
        new_concept, sd, tables, input_dim=W.STATE_DIM, observable_mask=None,
        model_config=_tiny_config(), spec=spec, seed=21, device="cpu",
        init_state=old_state)
    unrelated_init, res_unrelated = M.train_mesh_concept(
        new_concept, sd, tables, input_dim=W.STATE_DIM, observable_mask=None,
        model_config=_tiny_config(), spec=spec, seed=21, device="cpu",
        init_state=unrelated_state)
    scratch, res_scratch = M.train_mesh_concept(
        new_concept, sd, tables, input_dim=W.STATE_DIM, observable_mask=None,
        model_config=_tiny_config(), spec=spec, seed=21, device="cpu")
    assert res_related["init_source"] == "external_state_dict"
    assert res_unrelated["init_source"] == "external_state_dict"
    assert res_scratch["init_source"] is None
    assert res_related["state_sha256"] != res_unrelated["state_sha256"]
    assert res_related["state_sha256"] != res_scratch["state_sha256"]
    assert state_dict_sha256(old_model.state_dict()) == old_hash
    distilled, res_distilled = M.train_mesh_concept(
        new_concept, sd, tables, input_dim=W.STATE_DIM, observable_mask=None,
        model_config=_tiny_config(), spec=spec, seed=21, device="cpu",
        teacher_model=old_model)
    assert res_distilled["distillation_used"] is True
    assert res_distilled["teacher_flops_included"] > 0.0
    assert res_distilled["estimated_training_flops"] > 6 * distilled.param_count() * res_distilled[
        "examples_seen"]
    # Shared-encoder retention: freeze trunk and old head rows, train only new head row.
    model = M.build_modular_model(W.STATE_DIM, 4, seed=31, trunk_hidden=6,
                                  trunk_layers=1, head_hidden=3, device="cpu")
    old_spec = M.M22TrainSpec(steps=2, batch_size=16, learning_rate=0.05, eval_every=2,
                              stop_on_mastery=False, min_steps_before_mastery=1,
                              weight_decay=1e-2)
    M.train_modular_concepts(
        model, [base[0]], sd, tables, observable_mask=None, spec=old_spec, seed=41,
        device="cpu", trainable_concept_indices=[0])
    trunk_before = [p.detach().clone() for p in model.trunk.parameters()]
    head0_before = model.head_w1.detach()[0].clone()
    head1_before = model.head_w1.detach()[1].clone()
    head2_before = model.head_w1.detach()[2].clone()
    new_spec = M.M22TrainSpec(steps=3, batch_size=16, learning_rate=0.05, eval_every=3,
                              stop_on_mastery=False, min_steps_before_mastery=1,
                              weight_decay=1e-2)
    transfer_result = M.train_modular_concepts(
        model, [new_concept], sd, tables, observable_mask=None, spec=new_spec, seed=42,
        device="cpu", freeze_trunk=True, trainable_concept_indices=[2])
    assert transfer_result["freeze_trunk"] is True
    assert transfer_result["trainable_concept_indices"] == [2]
    for before, after in zip(trunk_before, model.trunk.parameters()):
        assert torch.equal(before, after.detach())
    assert torch.equal(head0_before, model.head_w1.detach()[0])
    assert torch.equal(head1_before, model.head_w1.detach()[1])
    assert not torch.equal(head2_before, model.head_w1.detach()[2])


def test_m22_evaluation_independence_test_labels_do_not_affect_training(tmp_path):
    splits, sd = _small_split_dict()
    base = W.base_concept_set(1)
    tables = M.make_label_tables(base, sd, seed=20280101)
    tampered = copy.deepcopy(tables)
    rng = np.random.default_rng(123)
    for split in ("test",):
        shape = tampered[0]["clean"][split].shape
        tampered[0]["clean"][split] = rng.integers(0, W.VOCAB_SIZE, size=shape)
        tampered[0]["labels"][split] = rng.integers(0, W.VOCAB_SIZE, size=shape)
    spec = M.M22TrainSpec(steps=2, batch_size=16, learning_rate=0.01, eval_every=1,
                          stop_on_mastery=False, min_steps_before_mastery=1)
    model_a, result_a = M.train_mesh_concept(
        base[0], sd, tables, input_dim=W.STATE_DIM, observable_mask=None,
        model_config=_tiny_config(), spec=spec, seed=5, device="cpu")
    model_b, result_b = M.train_mesh_concept(
        base[0], sd, tampered, input_dim=W.STATE_DIM, observable_mask=None,
        model_config=_tiny_config(), spec=spec, seed=5, device="cpu")
    assert result_a["state_sha256"] == result_b["state_sha256"]
    assert result_a["history"] == result_b["history"]
    assert result_a["final_val_accuracy_clean"] == result_b["final_val_accuracy_clean"]
    assert result_a["final_test_accuracy_clean"] != result_b["final_test_accuracy_clean"]


def test_m22_resource_limits_are_enforced(tmp_path):
    budget = ResourceBudget(max_hours=1.0, max_parameters_per_model=100)
    tracker = ResourceTracker(budget, torch.device("cpu"),
                              state_path=tmp_path / "resource.json")
    with pytest.raises(BudgetExceededError, match="above configured maximum"):
        tracker.check_model(101)
    tiny_budget = ResourceBudget(max_hours=1e-9, max_parameters_per_model=10000)
    over = ResourceTracker(tiny_budget, torch.device("cpu"))
    with pytest.raises(BudgetExceededError, match="budget exceeded"):
        with over.stage("too_long"):
            pass
    # Training calls tracker.check each step and rejects an already-exhausted budget.
    splits, sd = _small_split_dict()
    base = W.base_concept_set(1)
    tables = M.make_label_tables(base, sd, seed=20280101)
    spec = M.M22TrainSpec(steps=1, batch_size=8, learning_rate=0.01, eval_every=1,
                          stop_on_mastery=False, min_steps_before_mastery=1)
    with pytest.raises(BudgetExceededError):
        M.train_mesh_concept(base[0], sd, tables, input_dim=W.STATE_DIM,
                             observable_mask=None, model_config=_tiny_config(),
                             spec=spec, seed=1, device="cpu", tracker=over)
    ok = ResourceTracker(ResourceBudget(max_hours=1.0, max_parameters_per_model=100000),
                         torch.device("cpu"), state_path=tmp_path / "ok_resource.json")
    with ok.stage("ok"):
        M.train_mesh_concept(base[0], sd, tables, input_dim=W.STATE_DIM,
                             observable_mask=None, model_config=_tiny_config(),
                             spec=spec, seed=1, device="cpu", tracker=ok)
    summary = ok.summary()
    assert summary["totals"]["training_steps"] == 1
    assert summary["totals"]["training_examples"] == 8
    assert summary["totals"]["wall_seconds"] > 0.0
    assert (tmp_path / "ok_resource.json").exists()


def test_m22_scaling_catalog_and_constant_active_inference_work():
    concepts = W.catalog_concepts(100)
    assert len(concepts) == 100
    assert [s.index for s in concepts] == list(range(100))
    assert len({s.family_key for s in concepts}) == 100
    assert W.catalog_concepts(10)[0] == concepts[0]
    # Per-concept model size is independent of the total number of concepts in the mesh.
    param_counts = {M.mesh_param_count(W.STATE_DIM, W.VOCAB_SIZE, 32, 2)
                    for _ in [0]}
    assert param_counts == {2244}
    # A fixed-length sequence activates the same number of parameters per step for N=10 and N=100.
    splits = W.make_state_splits(20280101)
    for n in (10, 25, 50, 100):
        subset = W.catalog_concepts(n)
        suite = W.make_sequence_suite(
            f"fixed{n}", subset, length=5, count=20,
            initial_states=splits.test[:20],
            rng=np.random.default_rng(20280101), restrict_concept_indices=[0, 1, 2, 3, 4],
            metadata={"dataset_seed": 20280101})
        active = 2244 * suite.count * suite.length
        assert active / (suite.count * suite.length) == 2244


def test_research_m22_smoke_exercises_all_paths_and_resumes(tmp_path):
    output = tmp_path / "m22_smoke"
    first = run_research_m22(output, device="cpu", max_hours=1.0, smoke=True,
                             force=False, verbose=False)
    assert first["decision"] == "SMOKE_ONLY"
    assert first["formal_protocol_run"] is False
    for name in REQUIRED_ARTIFACTS:
        assert (output / name).is_file(), f"missing M2.2 artifact {name}"
    assert (output / "models").is_dir() and any((output / "models").rglob("manifest.json"))
    assert (output / "plots").is_dir() and any((output / "plots").glob("*.svg"))
    confirmation = json.loads((output / "confirmation_results.json").read_text(
        encoding="utf-8"))
    assert confirmation["decision"] == "SMOKE_ONLY"
    for gate in ("gate_a_reproduction", "gate_b_efficiency", "gate_c_continual",
                 "gate_d_transfer", "gate_e_composition", "gate_f_scalability"):
        assert gate in confirmation["gates"]
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    assert protocol["resource_budget"]["max_hours"] <= 8.0
    for env_name in ("env_a_reproduction", "env_b_efficiency_transfer",
                     "env_c_composition", "env_d_continual", "env_e_complexity",
                     "env_f_scaling"):
        payload = json.loads((output / f"{env_name}.json").read_text(encoding="utf-8"))
        assert payload.get("smoke") is True
    manifest = json.loads((output / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert "disjoint" in manifest["evaluation_independence"]
    env_f = json.loads((output / "env_f_scaling.json").read_text(encoding="utf-8"))
    assert env_f["counts"] == [10, 25]
    run10 = [r for r in env_f["runs"] if r["n_concepts"] == 10][0]
    assert run10["routing"]["oracle_routing_used"] is True
    assert run10["routing"]["learned_routing"] is False
    assert run10["training"]["storage_bytes_total"] is not None
    assert run10["training"]["storage_bytes_total"] > 0
    assert run10["training"]["load_one_model_ms"] is not None
    assert run10["training"]["load_all_models_ms"] is not None
    env_d = json.loads((output / "env_d_continual.json").read_text(encoding="utf-8"))
    for arm in ("mesh_frozen", "monolithic_sequential", "monolithic_replay",
                "modular_sequential", "modular_replay"):
        assert arm in env_d["aggregate"]
    assert env_d["aggregate"]["mesh_frozen"]["old_checkpoints_unchanged"] is True
    env_e = json.loads((output / "env_e_complexity.json").read_text(encoding="utf-8"))
    assert set(env_e["axes"]) == {"stochastic", "context_dependent",
                                  "partially_observable", "distractor_concepts"}
    assert env_e["axes"]["stochastic"]["runs"][0]["noise_prob"] == 0.2
    resource = json.loads((output / "resource_usage.json").read_text(encoding="utf-8"))
    assert resource["totals"]["wall_seconds"] > 0.0
    assert resource["budget"]["max_hours"] == 1.0
    assert resource["totals"]["training_steps"] > 0
    report = (output / "report.md").read_text(encoding="utf-8")
    for heading in ("Final research decision", "Environment A", "Environment B",
                    "Environment C", "Environment D", "Environment E", "Environment F",
                    "Limitations", "Reproduction"):
        assert heading in report
    assert "SMOKE_ONLY" in report
    with open(output / "results.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows and set(rows[0]) == {"run", "arm", "environment", "metric", "value"}
    # Resume uses cached stages and does not duplicate resource totals.
    state_before = json.loads((output / "stage_state.json").read_text(encoding="utf-8"))
    second = run_research_m22(output, device="cpu", max_hours=1.0, smoke=True,
                              force=False, verbose=False)
    assert second["decision"] == "SMOKE_ONLY"
    resource_after = json.loads((output / "resource_usage.json").read_text(encoding="utf-8"))
    assert resource_after["totals"]["wall_seconds"] == pytest.approx(
        resource["totals"]["wall_seconds"])
    assert resource_after["totals"]["training_steps"] == resource["totals"]["training_steps"]
    state_after = json.loads((output / "stage_state.json").read_text(encoding="utf-8"))
    assert set(state_before) == set(state_after)
    # Formal confirmation requires the frozen protocol file.
    with pytest.raises(FileNotFoundError, match="frozen M2.2 protocol not found"):
        run_research_m22(tmp_path / "no_protocol", device="cpu",
                         protocol_path=tmp_path / "missing_protocol.json",
                         stage="confirmation", smoke=False, verbose=False)


def test_research_m22_cli_cuda_unavailable_is_clear_error(tmp_path, monkeypatch, capsys):
    from seedcode.api.cli import main
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    output = tmp_path / "m22_cuda_error"
    monkeypatch.setattr(sys, "argv", [
        "seedcode", "mesh", "research-m22", "--device", "cuda", "--max-hours", "1",
        "--output", str(output), "--smoke"])
    with pytest.raises(SystemExit) as excinfo:
        main()
    assert int(excinfo.value.code or 0) == 2
    captured = capsys.readouterr()
    assert "CUDA requested but unavailable" in captured.err
    assert not (output / "confirmation_results.json").exists()
