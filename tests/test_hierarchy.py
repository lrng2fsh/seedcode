import json
import pytest

from seedcode.training.hierarchy_plan import HierarchyTokenizer, Plan, plan_decode, plan_label, intermediate_accuracy
from seedcode.training.hierarchy_data import deep_audit, TRIPLES
from seedcode.training.composition_data import procedural, HELD_OUT
from seedcode.training.structured_data import references
from seedcode.training.hierarchy import run_hierarchy
from seedcode.evaluation.examination import Task, score_task
from seedcode.training.structured_ir import InvalidIR


def test_plan_and_trace_on_reversed_copy_order():
    t=Task("test","arithmetic",("x",),"Add 31 after multiplying x by 17.",(((2,),65),((-1,),14),((0,),31)))
    tok=HierarchyTokenizer()
    seq="@plan;@a0;@n1;@mul;@n0;@add;"
    assert tok.decode(tok.encode(seq))==seq
    d=plan_decode(t.prompt,seq,"eos")
    assert d["status"]=="compiled" and d["mode"]=="plan"
    assert score_task(t,d["body"])["passed"]
    assert [x["skill"] for x in d["trace"]]==["mul","add"]
    assert intermediate_accuracy(t,d,d)==1.
    wrong=plan_decode(t.prompt,"@plan;@a0;@n0;@mul;@n1;@add;","eos")
    assert not score_task(t,wrong["body"])["passed"]
    assert intermediate_accuracy(t,wrong,d)<1.
    extra=plan_decode(t.prompt,seq+"@neg;@neg;","eos")
    assert intermediate_accuracy(t,extra,d)==.5


@pytest.mark.parametrize("raw", ["@plan;@add;","@plan;@a1;","@plan;@n1;","@plan;@a0;@a0;",
                                 "@plan;@item;","@plan;@a0;@sumwhere;","@a0;","@tree;@add;@a0;","@plan;@a0;import os"])
def test_invalid_plan_rejected(raw):
    d=plan_decode("# Increase x by 5.\ndef solve(x):\n",raw,"eos")
    assert d["status"]=="invalid_ir"


def test_stack_scope_and_cap():
    p=Plan(1,1)
    assert "add" not in p.allowed() and "sumwhere" not in p.allowed()
    p.push("a0")
    p.push("n0")
    p.push("add")
    assert p.expression()=="add(arg(0),num(0))"
    assert p.trace==[{"skill":"add","expression":"add(arg(0),num(0))"}]
    with pytest.raises(InvalidIR): p.push("n1")
    assert plan_decode("# Increase x by 5.\ndef solve(x):\n","@plan;@a0;","token_limit")["status"]=="incomplete_generation"


def test_all_legacy_labels_and_heldout_pairs():
    modes=set()
    for r in references("train")+references("validation"):
        d=plan_decode(r.prompt,plan_label(r),"eos")
        assert d["status"]=="compiled"
        modes.add(d["mode"])
    assert modes=={"plan","tree"}
    for e in procedural("train",77,256):
        d=plan_decode(e.task.prompt,plan_label(e.row),"eos")
        assert score_task(e.task,d["body"])["passed"]
        assert e.pair not in HELD_OUT
    assert all(any(p in HELD_OUT for p in zip(t,t[1:])) for t in TRIPLES)
    deep=deep_audit(32)
    assert len(deep)==24 and deep==deep_audit(32)
    assert len({t.prompt for t in deep})==24
    assert not {t.prompt for t in deep}&{e.task.prompt for e in procedural("audit",32,24)}


def test_hierarchy_smoke(tmp_path):
    import torch
    torch.set_num_threads(1)
    r=run_hierarchy(tmp_path/"v4",steps=1,seeds=(42,),hidden=16,layers=1,heads=1,
                    context=160,batch_size=2,max_tokens=16,log_every=1,device="cpu",procedural_count=64,audit_seed=100)
    assert len(r["results"])==4 and not r["qualified"]
    assert len({x["parameter_input_tokens"] for x in r["results"]})==1
    assert len({x["functional"]["audit"]["suite_id"] for x in r["results"]})==1
    assert all(x["functional"]["deep"]["task_count"]==24 for x in r["results"])
    assert all(x["functional"]["composition"]["task_count"]==24 for x in r["results"])
    paths=list((tmp_path/"v4").glob("*/skill-memory.json"))
    assert len(paths)==4
    assert all(json.loads(p.read_text())["scope"]=="training probes only; no audit or promotion" for p in paths)
    for row in r["results"]:
        if row["arm"]!="plan-feedback":
            assert all(h["sampling_weights"]==[1.,1.,1.] for h in row["history"])
        else:
            assert all(1<=h["sampling_weights"][1]<=2 for h in row["history"])
