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
    if "sum of" in prompt:
        return "    return sum(xs)\n"
    k = re.search(r"greater than (\d+)", prompt)[1]
    return f"    n = 0\n    for x in xs:\n        if x > {k}:\n            n = n + 1\n    return n\n"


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
