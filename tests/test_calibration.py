import json

import pytest
import torch

from seedcode.datasets.tokenizer import CharTokenizer
from seedcode.training.calibration import (active_indices, corpus, encode_examples,
                                           qualification, run_calibration)
from seedcode.training.trainer import get_device
from seedcode.evaluation.examination import make_suite


def test_split_mask_and_curriculum():
    train, val = corpus("train"), corpus("validation")
    assert len({r.prompt for r in train}) == len(train)
    assert not {r.prompt for r in train} & {r.prompt for r in val}
    assert not {r.prompt for r in train + val} & {t.prompt for t in make_suite(10)}
    x, y = encode_examples(train, CharTokenizer(), 96)
    assert x.shape == y.shape == (len(train), 96)
    assert (y[0, :len(train[0].prompt)-1] == -100).all()
    assert (y[0] != -100).sum() == len(train[0].body)
    assert len(active_indices(train, "progressive", 0, 9)) < len(active_indices(train, "progressive", 3, 9))
    assert active_indices(train, "progressive", 6, 9) == active_indices(train, "uniform", 0, 9)
    with pytest.raises(ValueError):
        encode_examples(train, CharTokenizer(), 8)


def test_gate_rejects_loss_only_and_unpaired_audit():
    initial = dict(purpose="audit", suite_id="suite", protocol="p", task_count=16,
                   prompt_coverage=1., pass_at_1=0., skills={"a": 0., "b": 0.})
    final = dict(initial, pass_at_1=.25, skills={"a": .25, "b": .25})
    assert qualification(4., 2., final, initial)["qualified"]
    assert not qualification(4., 2., initial, initial)["qualified"]
    assert not qualification(4., 2., dict(final, suite_id="other"), initial)["qualified"]
    assert not qualification(4., 3.9, final, initial)["qualified"]
    assert not qualification(4., float("nan"), final, initial)["qualified"]


def test_device_selection(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert get_device("auto").type == "cpu"
    assert get_device("cpu").type == "cpu"
    with pytest.raises(RuntimeError, match="CUDA requested"):
        get_device("cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert get_device("auto").type == "cuda"
    assert get_device("cuda").type == "cuda"


def test_calibration_smoke(tmp_path):
    output = tmp_path / "calibration"
    report = run_calibration(output, steps=3, seeds=[7], hidden=16, layers=1,
        heads=1, context=96, batch_size=2, max_tokens=2, audit_seed=123, log_every=2,
        device="cpu")
    assert not report["qualified"]  # a single seed can never qualify the milestone
    a, b = report["results"]
    assert a["params"] == b["params"]
    assert a["input_tokens"] == b["input_tokens"] == 3 * 2 * 96
    assert a["initial_loss"] == b["initial_loss"]
    assert a["initial_audit"] == b["initial_audit"]
    assert a["final_audit"]["suite_id"] == b["final_audit"]["suite_id"]
    assert a["final_audit"]["protocol"] == "greedy-v1:2"
    audit = json.loads((output / "7-uniform" / "final-audit.json").read_text())
    assert len(audit["generated"]) == 16
    assert sum(audit["status_counts"].values()) == 16
    assert (output / "calibration.json").exists()
    development = json.loads((output / "7-uniform" / "development.json").read_text())
    assert development["purpose"] == "development"
    assert len(development["samples"]) == 12
    assert a["parameter_input_tokens"] == b["parameter_input_tokens"]
    with pytest.raises(FileExistsError):
        run_calibration(output, steps=3, seeds=[7], device="cpu")
