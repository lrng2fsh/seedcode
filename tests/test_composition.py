import ast

import pytest

from seedcode.evaluation.examination import score_task
from seedcode.training.composition import sample_indices, run_composition
from seedcode.training.composition_data import procedural, HELD_OUT
from seedcode.training.composition_grammar import ActionTokenizer, Grammar, label, decode
from seedcode.training.structured_data import references
from seedcode.training.structured_ir import InvalidIR, reference_ir


def test_procedural_splits_and_operator_pairs():
    train=procedural("train",7,256)
    dev=procedural("development",8,24)
    audit=procedural("audit",9,24)
    assert {e.pair for e in train}.isdisjoint(HELD_OUT)
    assert {e.pair for e in dev}.isdisjoint(HELD_OUT)
    assert {e.pair for e in audit}==HELD_OUT
    sets=[{e.task.prompt for e in rows} for rows in (train,dev,audit)]
    assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    assert train==procedural("train",7,256)
    for e in train+dev+audit:
        p=decode(e.row.prompt,label(e.row),"eos")
        assert p["status"]=="compiled"
        assert score_task(e.task,p["body"])["passed"]


def test_legacy_data_contains_no_reserved_pairs():
    for row in references("train"):
        ir=ast.parse(reference_ir(row.prompt,row.body),mode="eval")
        for node in ast.walk(ir):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Name):
                for child in node.args:
                    if isinstance(child,ast.Call) and isinstance(child.func,ast.Name):
                        assert (node.func.id,child.func.id) not in HELD_OUT


def test_tokenizer_round_trip_and_lexical_copy_order():
    tok=ActionTokenizer()
    prompt="# Add 31 after multiplying x by 17.\ndef solve(x):\n"
    raw="@add;@mul;@a0;@n1;@n0;"
    assert tok.decode(tok.encode(raw))==raw
    p=decode(prompt,raw,"eos")
    assert p["status"]=="compiled"
    assert "17" in p["body"] and "31" in p["body"]
    assert p["prefix_ir"]=="add(mul(arg(0),num(1)),num(0))"
    wrong=decode(prompt,"@add;@mul;@a0;@n0;@n1;","eos")
    assert wrong["body"]!=p["body"]


@pytest.mark.parametrize("raw", ["@a1;","@n1;","@item;","@add;@a0;",
                                  "@a0;@a0;","@neg;@sumwhere;@a0;@c1;@item;","@evil;","import os"])
def test_invalid_actions_not_repaired(raw):
    p=decode("# Increase x by 5.\ndef solve(x):\n",raw,"eos")
    assert p["status"]=="invalid_ir"


def test_grammar_scope_arity_and_stop():
    g=Grammar(1,1)
    assert "item" not in g.allowed() and "a1" not in g.allowed() and "n1" not in g.allowed()
    g.push("sumwhere")
    g.push("a0")
    assert "item" in g.allowed() and "sumwhere" not in g.allowed()
    g.push("gt")
    g.push("item")
    g.push("n0")
    g.push("c1")
    assert not g.allowed()
    assert g.expression()=="sumwhere(arg(0),gt(item,num(0)),1)"
    with pytest.raises(InvalidIR): g.push("c1")
    assert decode("# Sum xs.\ndef solve(xs):\n","@sum;@a0;","token_limit")["status"]=="incomplete_generation"


def test_adaptive_sampling_retains_baseline_and_progresses():
    import random
    early=sample_indices(random.Random(1),"adaptive",1,100,10,[10],[11],[1,1,2],100)
    late=sample_indices(random.Random(1),"adaptive",99,100,10,[10],[11],[1,1,2],100)
    assert 10 in early and 11 not in early and min(early)<10
    assert 10 in late and 11 in late and min(late)<10
    assert max(sample_indices(random.Random(1),"fixed",99,100,10,[10],[11],[1,1,2],100))<10


def test_composition_smoke(tmp_path, monkeypatch):
    import torch
    torch.set_num_threads(1)
    r=run_composition(tmp_path/"experiment",steps=1,seeds=(42,),hidden=16,layers=1,heads=1,context=160,
                      batch_size=2,max_tokens=16,log_every=1,device="cpu",procedural_count=64,audit_seed=901)
    assert len(r["results"])==4 and not r["qualified"]
    assert len({x["parameter_input_tokens"] for x in r["results"]})==1
    assert len({x["functional"]["audit"]["suite_id"] for x in r["results"]})==1
    assert all(x["functional"]["composition"]["task_count"]==24 for x in r["results"])
    assert all("unmasked" in x for x in r["results"] if x["arm"]!="v25")
