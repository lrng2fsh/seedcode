"""Independent depth-three composition audit; no training generator uses it."""
from __future__ import annotations
import random

from seedcode.evaluation.examination import Task
from seedcode.training.composition_data import _apply, _phrase, HELD_OUT

# Each sequence contains a held-out adjacent operation pair; depth is itself novel.
TRIPLES=(("mul","add","sub"),("sub","mul","neg"),("neg","sub","add"),("add","neg","mul"))


def deep_audit(seed, count=24):
    if count<4 or count>128:
        raise ValueError("Invalid deep audit count")
    rng=random.Random(seed)
    rows=[]
    seen=set()
    while len(rows)<count:
        pair=TRIPLES[len(rows)%len(TRIPLES)]
        assert any(p in HELD_OUT for p in zip(pair,pair[1:]))
        ns=rng.sample(range(210,300),3)
        x=rng.choice(("x","value","amount","quantity"))
        phrase=x
        for i,op in enumerate(reversed(pair)):
            phrase=_phrase(op,phrase,ns[i],2)
            if i<2:
                phrase=f"({phrase})"
        instruction=f"Return {phrase}."
        t=Task(f"deep-{len(rows)}","deep-composition",(x,),instruction,())
        if t.prompt in seen:
            continue
        seen.add(t.prompt)
        cases=[]
        for v in [-17,-1,0,1,19,*ns]+[rng.randint(-50,50) for _ in range(4)]:
            expected=v
            for i,op in enumerate(reversed(pair)):
                expected=_apply(op,expected,ns[i])
            cases.append(((v,),expected))
        rows.append(Task(t.id,t.skill,t.parameters,t.instruction,tuple(cases)))
    return rows
