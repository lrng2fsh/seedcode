import ast
import json

import pytest

from seedcode.evaluation.examination import (
    make_suite, fingerprint, score_task, examine, write_report, leaderboard, model_generator,
)
from seedcode.evaluation.restricted_python import parse_function, run_function, Rejected


def oracle(prompt):
    import re
    if "Return a *" in prompt:
        k = re.search(r"a \* (\d+)", prompt)[1]
        return f"    return a * {k} + b\n"
    if "otherwise" in prompt:
        k = re.search(r">= (\d+)", prompt)[1]
        return f"    return x if x >= {k} else -x\n"
    if "sum of the list" in prompt:
        return "    return sum(xs)\n"
    if "length" in prompt:
        return "    return len(xs)\n"
    if "smallest" in prompt:
        return "    return min(xs) if xs else 0\n"
    if "largest" in prompt:
        return "    return max(xs) if xs else 0\n"
    if "positive" in prompt:
        cond, increment = "x > 0", "x"
    elif "even" in prompt:
        cond, increment = "x % 2 == 0", "1"
    else:
        k = re.search(r"(?:greater|less) than (\d+)", prompt)[1]
        cond, increment = f"x {'>' if 'greater' in prompt else '<'} {k}", "1"
    return f"    n = 0\n    for x in xs:\n        if {cond}:\n            n = n + {increment}\n    return n\n"


def test_suite_and_oracle():
    assert fingerprint(make_suite(1)) == fingerprint(make_suite(1))
    assert fingerprint(make_suite(1)) != fingerprint(make_suite(2))
    report = examine(oracle)
    assert report["qualified"] and report["pass_at_1"] == 1
    assert report["case_pass_rate"] == 1 and report["task_count"] == 16
    assert all(v == 1 for v in report["skills"].values())
    assert "cases" not in report["tasks"][0]


def test_wrong_answer_and_regression():
    parent = examine(oracle)
    child = examine(lambda _: "    return 0\n", parent=parent)
    assert not child["qualified"]
    assert child["parent_delta"] < 0
    assert child["parent_task_retention"] < 1
    assert child["regressed_skills"]
    assert examine(oracle, seed=2, parent=parent)["parent_delta"] is None
    assert not examine(oracle, variants=1)["qualified"]
    assert not examine(lambda _: None)["qualified"]


@pytest.mark.parametrize("source", [
    "def solve(x):\n    import os\n    return 0",
    "def solve(x):\n    return __import__('os')",
    "def solve(x):\n    return x.__class__",
    "def solve(x):\n    while True: pass",
    "def solve(x):\n    return 2 ** 1000000",
    "def solve(x):\n    return [0] * 1000000",
    "def solve(x):\n    return open('secret')",
    "def solve(x):\n    return 0\nprint(1)",
])
def test_reject_or_bound(source):
    with pytest.raises(Rejected):
        fn = parse_function(source, "solve", ("x",))
        run_function(fn, (1,))


def test_loop_budget():
    fn = parse_function("def solve(x):\n    for i in range(64):\n        for j in range(64):\n            pass\n    return x", "solve", ("x",))
    with pytest.raises(Rejected):
        run_function(fn, (1,))


def test_report_registry(tmp_path):
    report = examine(oracle) | {"model": "example", "params": 100}
    path = tmp_path / "run" / "examination.json"
    write_report(report, path)
    assert json.loads(path.read_text()) == report
    assert leaderboard(tmp_path)[0]["pass_at_1"] == 1


def test_real_model_adapter():
    import torch
    from seedcode.core.config import ModelConfig
    from seedcode.datasets.tokenizer import CharTokenizer
    from seedcode.models.transformer import TinyCodeModel
    tok = CharTokenizer()
    model = TinyCodeModel(ModelConfig(vocab_size=tok.vocab_size, hidden_size=8,
                                     num_layers=1, num_heads=1, context_length=128))
    gen = model_generator(model, tok, max_tokens=4)
    assert gen("def solve(x):\n") == gen("def solve(x):\n")
    assert gen("x"*129) is None


def test_dashboard_escapes_model_name(tmp_path):
    from seedcode.ui.exam_dashboard import export_dashboard
    report = examine(oracle) | {"model": "<script>alert(1)</script>", "params": 100}
    write_report(report, tmp_path / "examination.json")
    page = export_dashboard(leaderboard(tmp_path), tmp_path / "dashboard.html").read_text()
    assert "&lt;script&gt;" in page and "<script>" not in page
    assert "100.0%" in page


def test_training_and_checkpoint_exam(tmp_path, monkeypatch):
    import sys
    import torch
    from seedcode.core.config import ExperimentConfig
    from seedcode.core.experiment import ExperimentManager
    from seedcode.api.cli import main
    data = tmp_path / "data"
    data.mkdir()
    for name in ("a.py", "b.py", "c.py"):
        (data / name).write_text("def add(a, b):\n    return a + b\n" * 5)
    cfg = ExperimentConfig(name="exam", output_dir=str(tmp_path / "runs"))
    cfg.data.dataset_path = str(data)
    cfg.data.tokenizer_type = "ascii"
    cfg.data.max_seq_length = 96
    cfg.model.hidden_size = 8
    cfg.model.num_heads = 1
    cfg.model.num_layers = 1
    cfg.training.max_steps = 1
    cfg.training.epochs = 1
    cfg.training.batch_size = 2
    cfg.training.warmup_steps = 0
    cfg.evaluation.syntax_check_enabled = False
    cfg.evaluation.completion_samples = 0
    cfg.evaluation.execution_enabled = True
    cfg.evaluation.exam_variants = 1
    cfg.evaluation.exam_max_tokens = 4
    cfg.fitness.functional_weight = .2
    run = ExperimentManager(cfg)
    result = run.run()
    report = result["examination"]
    assert report["prompt_coverage"] == 1
    assert report["train_tokens"] > 0
    assert report["pass_at_1"] == result["eval"]["functional_score"]
    assert (run.run_dir / "examination.json").exists()
    output = tmp_path / "audit" / "examination.json"
    monkeypatch.setattr(sys, "argv", ["seedcode", "examine",
        "--checkpoint", str(run.run_dir / "checkpoints" / "final_model.pt"),
        "--tokenizer", str(run.run_dir / "tokenizer.json"),
        "--seed", "123", "--variants", "1", "--max-tokens", "4", "--output", str(output)])
    main()
    audit = json.loads(output.read_text())
    assert audit["purpose"] == "audit"
    assert audit["suite_id"] != report["suite_id"]
