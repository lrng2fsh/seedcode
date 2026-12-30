from seedcode.cognitive.c2_dsl import (
    evaluate_expr, expr_from_json, expr_to_json, synthesize_program,
)
from seedcode.cognitive.c2_proof_of_concept import run_c2_poc


def test_c2_dsl_primitives_and_roundtrip():
    seq = [2, 5, 8, 11, 14]
    assert evaluate_expr(("last",), seq) == 14
    assert evaluate_expr(("prev",), seq) == 11
    assert evaluate_expr(("window_sum", 2), seq) == 25
    assert evaluate_expr(("sub", ("last",), ("prev",)), seq) == 3
    assert evaluate_expr(("mul", ("const", 2), ("prev",)), seq) == 22
    assert evaluate_expr(("if", ("lt", ("prev",), ("last",)), ("last",), ("prev",)), seq) == 14
    assert evaluate_expr(("prev",), [1]) is None
    expr = ("add", ("last",), ("sub", ("last",), ("prev",)))
    assert expr_from_json(expr_to_json(expr)) == expr


def test_c2_synthesis_discovers_simple_linear_program():
    examples = [
        ([1, 2, 3, 4, 5], 6), ([3, 5, 7, 9, 11], 13),
        ([2, 6, 10, 14, 18], 22), ([10, 13, 16, 19, 22], 25),
    ]
    result = synthesize_program(examples, library=None, max_size=7,
                                max_candidates=5000)
    assert result.program is not None
    assert result.status == "verified_program"
    for sequence, expected in examples:
        assert evaluate_expr(result.program, sequence) == expected


def test_c2_poc_runs_within_cpu_budget(tmp_path):
    out = run_c2_poc(tmp_path / "c2", seed=9601)
    assert out["solver_verification"] is True
    assert out["methods"]["B_primitive_synthesis"]["search"]["linear"]["status"] == "verified_program"
    assert out["methods"]["B_primitive_synthesis"]["search"]["composition"]["status"] == "verified_program"
    assert "reuse_benefit" in out
    assert out["thresholds"]["max_candidates_per_synthesis"] == 50_000
    assert (tmp_path / "c2" / "c2_poc_results.json").exists()
