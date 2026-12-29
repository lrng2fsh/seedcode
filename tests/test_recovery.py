import json

import pytest
import torch

from seedcode.core.config import ModelConfig
from seedcode.evaluation.examination import make_suite
from seedcode.models.transformer import TinyCodeModel
from seedcode.training.recovery import encode_rows, generate, run_recovery, EXPERIMENTS
from seedcode.training.recovery_data import RecoveryTokenizer, corpus, memory_examples


def test_tokenizer_reversible_and_fixed_vocab():
    text = "# Return maximum 60.\ndef solve(xs):\n    return max(xs) if xs else 0\n"
    char, python = RecoveryTokenizer("char"), RecoveryTokenizer("python")
    assert char.vocab == python.vocab
    assert len(python.encode(text)) < len(char.encode(text))
    for tok in (char, python):
        assert tok.decode(tok.encode(text)) == text
        assert tok.unk in tok.encode("é")
        with pytest.raises(ValueError):
            tok.decode([tok.eos])


def test_explicit_eos_and_mask():
    tok = RecoveryTokenizer()
    rows = memory_examples()
    x,y = encode_rows(rows,tok,96)
    prefix = 1 + len(tok.encode(rows[0].prompt))
    assert x[0,0] == tok.bos
    assert (y[0,:prefix-1] == -100).all()
    targets = y[0][y[0] != -100].tolist()
    assert targets == tok.encode(rows[0].body) + [tok.eos]
    assert (x[0, prefix+len(targets)-1:] == tok.pad).all()
    _, without = encode_rows(rows,tok,96,eos=False)
    assert tok.eos not in without
    with pytest.raises(ValueError):
        encode_rows(rows,tok,8)


def test_corpus_verified_disjoint_and_nested():
    train, val = corpus("train"), corpus("validation")
    compact = corpus("train","compact")
    assert len(train) >= 2000
    assert 0 < len(compact) < len(train)
    assert set(compact) <= set(train)
    assert not {r.prompt for r in train} & {r.prompt for r in val}
    assert not {r.prompt for r in train+val} & {r.prompt for r in make_suite(33)}
    assert set(r.family for r in train) == {"arithmetic","conditionals","sequences","algorithms"}
    assert train == corpus("train")
    for tok in [RecoveryTokenizer("char"), RecoveryTokenizer("python")]:
        encode_rows(train+val,tok,160)


def test_generation_eos_and_context_limit(monkeypatch):
    tok = RecoveryTokenizer()
    model = TinyCodeModel(ModelConfig(vocab_size=len(tok.vocab),context_length=64,
                                     hidden_size=16,num_layers=1,num_heads=1))
    calls = iter([tok.ids["x"], tok.eos])
    def forward(x, targets=None):
        logits = torch.zeros((1,x.shape[1],len(tok.vocab)))
        logits[0,-1,next(calls)] = 10.
        return logits,None
    monkeypatch.setattr(model,"forward",forward)
    assert generate(model,tok,"prompt",8) == ("x","eos",2)
    def constant(x,targets=None):
        logits=torch.zeros((1,x.shape[1],len(tok.vocab)))
        logits[0,-1,tok.ids["x"]]=1.
        return logits,None
    monkeypatch.setattr(model,"forward",constant)
    assert generate(model,tok,"a"*62,8) == ("xx","context_limit",2)
    assert generate(model,tok,"x",1) == ("x","token_limit",1)
    assert generate(model,tok,"é",8) == (None,"unsupported_prompt",0)


def test_experiments_change_one_variable():
    from dataclasses import asdict
    expected = {"termination":"eos","tokenizer":"mode","data":"scale",
                "regularization":"dropout","selection":"selection"}
    for name, key in expected.items():
        a,b=map(asdict,EXPERIMENTS[name])
        assert {k for k in a if a[k] != b[k]} == {"name",key}


def test_memorization_never_qualifies(tmp_path):
    output=tmp_path/"memory"
    r=run_recovery(output,experiment="memorize",steps=2,seeds=[7],hidden=16,layers=1,
                   heads=1,context=96,batch_size=2,log_every=1,max_tokens=2,device="cpu")
    assert not r["qualified"] and r["memorization_only"]
    assert "audit_seed" not in r
    for row in r["results"]:
        assert row["input_tokens"] == 384
        assert (output/f"7-{row['arm']}"/"best.pt").is_file()
        assert len(row["history"]) == 3


def test_compare_audit_heldout_and_paired_cost(tmp_path):
    output=tmp_path/"compare"
    r=run_recovery(output,experiment="tokenizer",steps=1,seeds=[7],hidden=16,layers=1,
                   heads=1,context=160,batch_size=2,log_every=1,max_tokens=2,audit_seed=31,device="cpu")
    a,b=r["results"]
    assert a["parameter_input_tokens"] == b["parameter_input_tokens"]
    assert a["selected_audit"]["suite_id"] == b["selected_audit"]["suite_id"]
    assert a["selected_audit"]["protocol"] != b["selected_audit"]["protocol"]
    assert a["initial_audit"]["protocol"] == a["selected_audit"]["protocol"]
    assert not r["qualified"]
    audit=json.loads((output/"7-char-eos"/"selected-audit.json").read_text())
    assert len(audit["generated"]) == 16
    assert sum(audit["stop_counts"].values()) == 16
