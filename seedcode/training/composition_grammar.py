"""Atomic prefix actions with bounded, prompt-independent grammar (except slot counts)."""
from __future__ import annotations

import ast
import re
import torch

from seedcode.training.structured import StructuredTokenizer, decode_prediction
from seedcode.training.structured_ir import OPS, InvalidIR, parse_ir, _int, source_slots, copy_label, reference_ir

ARITY = {**{op:2 for op in OPS}, "neg":1, "choose":3, "sumwhere":3,
         "sum":1,"len":1,"abs":1,"min1":1,"min2":2,"max1":1,"max2":2}
ACTIONS = tuple(ARITY) + ("item",) + tuple(f"a{i}" for i in range(8)) + tuple(f"n{i}" for i in range(16)) + tuple(f"c{i}" for i in range(-9,10))
PIECES = tuple(f"@{a};" for a in ACTIONS)


class ActionTokenizer(StructuredTokenizer):
    def __init__(self):
        super().__init__()
        self.vocab += PIECES
        self.ids = {s:i for i,s in enumerate(self.vocab)}
    def encode(self, text):
        if text.startswith("@"):
            pieces = re.findall(r"@[^;]+;", text)
            if "".join(pieces) != text:
                raise ValueError("Malformed action sequence")
            return [self.ids.get(p,self.unk) for p in pieces]
        return super().encode(text)


def actions(node):
    if isinstance(node, ast.Name) and node.id == "item":
        return ["item"]
    if isinstance(node, (ast.Constant,ast.UnaryOp)):
        return [f"c{_int(node)}"]
    if not isinstance(node,ast.Call) or not isinstance(node.func,ast.Name) or node.keywords:
        raise InvalidIR("Unsupported action")
    op = node.func.id
    if op in ("arg","num") and len(node.args)==1:
        return [("a" if op=="arg" else "n")+str(_int(node.args[0]))]
    if op in ("min","max"):
        op += str(len(node.args))
    if ARITY.get(op)!=len(node.args):
        raise InvalidIR("Invalid action arity")
    return [op]+[a for child in node.args for a in actions(child)]


def label(row):
    params,nums=source_slots(row.prompt)
    ir=copy_label(reference_ir(row.prompt,row.body),params,nums)
    seq=actions(parse_ir(ir))
    if any(a not in ACTIONS for a in seq):
        raise InvalidIR("Action out of vocabulary")
    return "".join(f"@{a};" for a in seq)


class Grammar:
    def __init__(self, narg, nnum):
        self.narg, self.nnum = narg,nnum
        self.stack=[(False,0)]
        self.tokens=[]
    def allowed(self):
        if not self.stack:
            return ()
        loop, depth=self.stack[-1]
        leaves=[f"a{i}" for i in range(self.narg)]+[f"n{i}" for i in range(self.nnum)]+[f"c{i}" for i in range(-9,10)]
        if loop:
            leaves.append("item")
        if depth<8 and len(self.tokens)+len(self.stack)<45:
            leaves.extend(a for a in ARITY if a!="sumwhere" or depth==0)
        return tuple(leaves)
    def push(self, token):
        if token not in self.allowed():
            raise InvalidIR("Grammar violation")
        loop,depth=self.stack.pop()
        self.tokens.append(token)
        if token=="sumwhere":
            self.stack.extend([(True,depth+1),(True,depth+1),(False,depth+1)])
        else:
            self.stack.extend([(loop,depth+1)]*ARITY.get(token,0))
    def expression(self):
        if self.stack:
            raise InvalidIR("Incomplete prefix")
        it=iter(self.tokens)
        def read():
            a=next(it)
            if a in ARITY:
                op=a[:-1] if a in ("min1","min2","max1","max2") else a
                return f"{op}({','.join(read() for _ in range(ARITY[a]))})"
            if a=="item":
                return a
            if a[0]=="c":
                return a[1:]
            return f"{'arg' if a[0]=='a' else 'num'}({a[1:]})"
        return read()


def decode(prompt,raw,stop):
    if raw is None or stop!="eos":
        return decode_prediction("ir-copy",prompt,raw,stop)
    try:
        params,nums=source_slots(prompt)
        g=Grammar(len(params),len(nums))
        pieces=re.findall(r"@([^;]+);",raw)
        if "".join(f"@{a};" for a in pieces)!=raw:
            raise InvalidIR("Non-action token")
        for a in pieces:
            g.push(a)
        result=decode_prediction("ir-copy",prompt,g.expression(),stop)
        return dict(result,raw=raw,prefix_ir=g.expression())
    except (InvalidIR,ValueError):
        return {"raw":raw,"stop":stop,"body":"\n?","status":"invalid_ir"}


@torch.no_grad()
def generate_actions(model,tok,prompt,max_tokens,masked):
    model.eval()
    ids=[tok.bos]+tok.encode(prompt)
    try:
        params,nums=source_slots(prompt)
    except InvalidIR:
        return None,"unsupported_prompt",0
    if tok.unk in ids or len(ids)>=model.config.context_length:
        return None,"unsupported_prompt",0
    g=Grammar(len(params),len(nums))
    x=torch.tensor([ids],device=next(model.parameters()).device)
    out=[]
    for _ in range(max_tokens):
        if x.size(1)>model.config.context_length:
            return tok.decode(out),"context_limit",len(out)
        logits,_=model(x)
        scores=logits[0,-1]
        if masked:
            allowed=[tok.ids[f"@{a};"] for a in g.allowed()] if g.stack else [tok.eos]
            token=allowed[int(scores[allowed].argmax().item())]
        else:
            token=int(scores.argmax().item())
        if token==tok.eos:
            return tok.decode(out),"eos",len(out)+1
        try:
            piece=tok.decode([token])
        except ValueError:
            return tok.decode(out),"invalid_token",len(out)+1
        if masked:
            g.push(piece[1:-1])
        out.append(token)
        x=torch.cat((x,torch.tensor([[token]],device=x.device)),dim=1)
    return tok.decode(out),"token_limit",len(out)
