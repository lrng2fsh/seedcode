import json
import pytest

from seedcode.evaluation.restricted_python import parse_function, run_function
from seedcode.training.recovery import encode_rows
from seedcode.training.recovery_data import RecoveryTokenizer
from seedcode.training.structured import StructuredTokenizer, decode_prediction, run_structured
from seedcode.training.structured_data import ARMS, paired_rows, probes, references
from seedcode.training.structured_ir import (InvalidIR, compile_ir, copy_label,
                                             reference_ir, resolve_copy, source_slots)


def evaluate(ir, params, args):
    # No Python exec of the generated program: use the restricted interpreter.
    fn=parse_function(f"def solve({', '.join(params)}):\n"+compile_ir(ir),"solve",params)
    return run_function(fn,args)


def test_compiler_composes_and_reduces_without_prompt():
    assert evaluate("add(mul(a,4),b)",("a","b"),(3,2))==14
    assert evaluate("neg(add(x,3))",("x",),(5,))==-8
    assert evaluate("choose(ge(x,7),x,neg(x))",("x",),(5,))==-5
    assert evaluate("sumwhere(xs,lt(item,4),1)",("xs",),([1,3,4,6],))==2
    assert evaluate("sumwhere(xs,gt(item,0),mul(item,2))",("xs",),([-3,2,4],))==12
    assert evaluate("choose(xs,min(xs),0)",("xs",),([],))==0


@pytest.mark.parametrize("bad",["__import__('os')","x.__class__","sumwhere(xs,gt(item,1))",
    "sumwhere(xs,gt(item,1),sumwhere(xs,gt(item,1),1))","add(x)","num(0)","item",
    "[x for x in xs]","lambda: 2","add(x,100001)","add(x,True)","a; b"])
def test_invalid_ir_rejected(bad):
    with pytest.raises(InvalidIR):
        compile_ir(bad)


def test_copy_selection_not_solver():
    prompt="# Add 91 after scaling quantity by 87.\ndef solve(quantity):\n"
    params,nums=source_slots(prompt)
    assert params==("quantity",) and nums==(91,87)
    ir=resolve_copy("add(mul(arg(0),num(1)),num(0))",params,nums)
    assert evaluate(ir,params,(2,))==265
    wrong=resolve_copy("add(mul(arg(0),num(0)),num(1))",params,nums)
    assert evaluate(wrong,params,(2,))==269 # compiler does not fix wrong slot
    assert evaluate(resolve_copy("neg(arg(0))",params,nums),params,(2,))==-2
    for raw in ("num(2)","arg(-1)","arg(9)","num(x)"):
        with pytest.raises(InvalidIR):
            resolve_copy(raw,params,nums)
    with pytest.raises(InvalidIR):
        source_slots("# no signature")
    label=copy_label("add(mul(quantity,87),91)",params,nums)
    assert "num(1)" in label and "num(0)" in label and "arg(0)" in label


def test_decode_strict_and_no_repair():
    prompt="# Add 25 to x.\ndef solve(x):\n"
    assert decode_prediction("ir-copy",prompt,"add(arg(0),num(0))","eos")["body"]==compile_ir("add(x,25)")
    assert decode_prediction("ir-literal",prompt,"add(x,3)","eos")["body"]==compile_ir("add(x,3)")
    assert decode_prediction("python",prompt,"    return x + 3\n","eos")["body"]=="    return x + 3\n"
    assert decode_prediction("ir-literal",prompt,"add(x,25)","token_limit")["body"]=="\n?"
    assert decode_prediction("ir-copy",prompt,"num(7)","eos")["body"]=="\n?"
    assert decode_prediction("ir-copy",prompt,None,"unsupported_prompt")["body"] is None


def test_corpus_same_prompts_verified_disjoint():
    train,val=references("train"),references("validation")
    assert len(train)==2214 and len(val)==82
    paired=paired_rows(train)
    assert set(paired)==set(ARMS)
    for arm in ARMS:
        assert [x.prompt for x in paired[arm]]==[x.prompt for x in train]
        encode_rows(paired[arm],RecoveryTokenizer("python"),160)
    tp={r.prompt for r in train}
    vp={r.prompt for r in val}
    assert not tp&vp
    for task in probes():
        assert (task.prompt in tp) == (task.skill=="seen")
        assert task.prompt not in vp
    assert {t.skill for t in probes()}=={"seen","number","variable","paraphrase","composition","multi_slot"}


def test_atomic_opcodes_reversible_no_substring_merging():
    tok=StructuredTokenizer()
    source="sumwhere(arg(0),gt(item,num(1)),1)"
    ids=tok.encode(source)
    assert tok.decode(ids)==source
    assert tok.ids["sumwhere"] in ids and tok.ids["arg"] in ids
    assert tok.ids["add"] not in tok.encode("adding")
    assert len(ids)<len(StructuredTokenizer("python").encode(source))


def test_smoke_audit_separation(tmp_path):
    p=tmp_path/"ir"
    r=run_structured(p,steps=1,seeds=[7],hidden=16,layers=1,heads=1,context=160,
                     batch_size=2,max_tokens=2,log_every=1,device="cpu",audit_seed=123)
    assert not r["qualified"] and len(r["results"])==3
    assert len({x["parameter_input_tokens"] for x in r["results"]})==1
    assert len({x["selected_audit"]["suite_id"] for x in r["results"]})==1
    for x in r["results"]:
        assert x["selected_audit"]["protocol"]==x["initial_audit"]["protocol"]
        diag=json.loads((p/f"7-{x['arm']}"/"diagnostics.json").read_text())
        assert diag["purpose"]=="development-only" and len(diag["generated"])==34
        assert all("decode_status" in row for row in diag["generated"])
