"""V4 learned postfix skill plans and bounded, persistent primitive registry.

The model selects every instruction, operand and representation. The engine
only checks stack feasibility and lexical slot bounds; no task solving rules.
"""
from __future__ import annotations

import re
import torch

from seedcode.training.composition_grammar import ActionTokenizer, ARITY, Grammar, actions, label, decode
from seedcode.training.structured_ir import InvalidIR, source_slots, parse_ir, compile_ir, resolve_copy
from seedcode.training.structured import decode_prediction
from seedcode.evaluation.restricted_python import parse_function, run_function, Rejected
from seedcode.evaluation.examination import same_value

SKILLS = {a: n for a, n in ARITY.items() if a != "sumwhere"}
MODES = ("plan", "tree")


class HierarchyTokenizer(ActionTokenizer):
    def __init__(self):
        super().__init__()
        self.vocab += tuple(f"@{a};" for a in MODES)
        self.ids = {s: i for i, s in enumerate(self.vocab)}


def registry():
    return {"version": "stack-skills-v1", "skills": [{"name":a,"arity":n} for a,n in SKILLS.items()],
            "origin":"fixed verified primitives; operation selection is learned, not skill discovery",
            "max_actions":48,"max_stack":8}


def _postorder(node):
    seq=actions(node)
    op=seq[0]
    if op not in ARITY:
        return seq
    if op not in SKILLS:
        raise InvalidIR("Scoped reduction requires tree representation")
    return [a for child in node.args for a in _postorder(child)]+[op]


def plan_label(row):
    # Prefix reference is already converted/validated by the V3 pipeline.
    raw=label(row)
    params,nums=source_slots(row.prompt)
    g=Grammar(len(params),len(nums))
    for a in re.findall(r"@([^;]+);",raw):
        g.push(a)
    try:
        seq=_postorder(parse_ir(g.expression()))
        p=Plan(len(params),len(nums))
        for a in seq:
            p.push(a)
        p.expression()
        return "@plan;"+"".join(f"@{a};" for a in seq)
    except InvalidIR:
        return "@tree;"+raw


class Plan:
    def __init__(self,narg,nnum):
        self.narg,self.nnum=narg,nnum
        self.stack=[]
        self.trace=[]
        self.tokens=[]
    def allowed(self):
        if len(self.tokens)>=48:
            return ()
        allowed=[a for a,n in SKILLS.items() if n<=len(self.stack)]
        if len(self.stack)<8 and len(self.tokens)<40:
            allowed += [f"a{i}" for i in range(self.narg)]+[f"n{i}" for i in range(self.nnum)]+[f"c{i}" for i in range(-9,10)]
        return tuple(allowed)
    def push(self,a):
        if a not in self.allowed():
            raise InvalidIR("Stack skill violation")
        self.tokens.append(a)
        if a in SKILLS:
            n=SKILLS[a]
            args=self.stack[-n:]
            del self.stack[-n:]
            op=a[:-1] if a in ("min1","min2","max1","max2") else a
            expr=f"{op}({','.join(args)})"
            self.stack.append(expr)
            self.trace.append({"skill":a,"expression":expr})
        elif a[0]=="c":
            self.stack.append(a[1:])
        else:
            self.stack.append(f"{'arg' if a[0]=='a' else 'num'}({a[1:]})")
    def expression(self):
        if len(self.stack)!=1:
            raise InvalidIR("Plan must produce exactly one result")
        return self.stack[0]


def plan_decode(prompt,raw,stop):
    if raw is None or stop!="eos":
        return decode_prediction("ir-copy",prompt,raw,stop)
    try:
        params,nums=source_slots(prompt)
        pieces=re.findall(r"@([^;]+);",raw)
        if "".join(f"@{a};" for a in pieces)!=raw or not pieces:
            raise InvalidIR("Invalid action stream")
        if pieces[0]=="tree":
            return dict(decode(prompt,raw[len("@tree;"):],stop),raw=raw,mode="tree",trace=[])
        if pieces[0]!="plan":
            raise InvalidIR("Missing plan mode")
        p=Plan(len(params),len(nums))
        for a in pieces[1:]:
            p.push(a)
        expr=p.expression()
        return dict(decode_prediction("ir-copy",prompt,expr,stop),raw=raw,mode="plan",trace=p.trace,plan_ir=expr)
    except (InvalidIR,ValueError,RecursionError):
        return {"raw":raw,"stop":stop,"body":"\n?","status":"invalid_ir","trace":[]}


@torch.no_grad()
def generate_plan(model,tok,prompt,cap):
    model.eval()
    ids=[tok.bos]+tok.encode(prompt)
    try:
        params,nums=source_slots(prompt)
    except InvalidIR:
        return None,"unsupported_prompt",0
    if tok.unk in ids or len(ids)>=model.config.context_length:
        return None,"unsupported_prompt",0
    x=torch.tensor([ids],device=next(model.parameters()).device)
    state=None
    out=[]
    for _ in range(cap):
        if x.size(1)>model.config.context_length:
            return tok.decode(out),"context_limit",len(out)
        if state is None:
            allowed=[tok.ids[f"@{a};"] for a in MODES]
        else:
            allowed=[tok.ids[f"@{a};"] for a in state.allowed()]
            if (isinstance(state,Plan) and len(state.stack)==1) or (isinstance(state,Grammar) and not state.stack):
                allowed.append(tok.eos)
        if not allowed:
            return tok.decode(out),"grammar_limit",len(out)
        logits,_=model(x)
        token=allowed[int(logits[0,-1,allowed].argmax().item())]
        if token==tok.eos:
            return tok.decode(out),"eos",len(out)+1
        a=tok.vocab[token][1:-1]
        if state is None:
            state=Plan(len(params),len(nums)) if a=="plan" else Grammar(len(params),len(nums))
        else:
            state.push(a)
        out.append(token)
        x=torch.cat((x,torch.tensor([[token]],device=x.device)),dim=1)
    return tok.decode(out),"token_limit",len(out)


def intermediate_accuracy(task, predicted, expected):
    """Training-only semantic trace feedback; compares bounded intermediate
    expressions on labeled training inputs, never available during audits."""
    params,nums=source_slots(task.prompt)
    actual=predicted.get("trace",[])
    reference=expected.get("trace",[])
    if not reference:
        return 0.
    successes=0
    total=max(len(reference),len(actual))*len(task.cases)
    for got,want in zip(actual,reference):
        try:
            a=parse_function(task.signature+compile_ir(resolve_copy(got["expression"],params,nums)),"solve",params)
            b=parse_function(task.signature+compile_ir(resolve_copy(want["expression"],params,nums)),"solve",params)
        except (InvalidIR,Rejected,ValueError,RecursionError,TypeError):
            continue
        for args,_ in task.cases:
            try:
                successes+=same_value(run_function(a,args),run_function(b,args))
            except (Rejected,ArithmeticError,TypeError,ValueError,LookupError,RecursionError):
                pass
    return successes/total
