"""Paired reference data and development-only factorized probes."""
from __future__ import annotations

import random

from seedcode.evaluation.examination import Task, same_value
from seedcode.evaluation.restricted_python import parse_function, run_function
from seedcode.training.recovery_data import RecoveryExample, _build, corpus
from seedcode.training.structured_ir import compile_ir, copy_label, reference_ir, resolve_copy, source_slots


ARMS = ("python", "ir-literal", "ir-copy")


def references(split):
    rows = corpus(split)
    # Learn two independent numeric slots, including order reversal between
    # natural-language mentions and expression order. Neither is inferred by
    # the compiler. Cases validate the training references independently.
    values = range(20, 80) if split == "train" else range(80, 90)
    for k in values:
        j = k + 1
        if split == "train":
            forms = [f"Multiply x by {k}, then add {j}.", f"Add {j} after scaling x by {k}."]
        else:
            forms = [f"Offset by {j} after multiplying x by {k}."]
        for form in forms:
            rows.append(_build("arithmetic", form, ("x",), f"    return x * {k} + {j}",
                              lambda x: x*k+j, [(-3,), (0,), (1,), (7,)]))
    if len({r.prompt for r in rows}) != len(rows):
        raise ValueError("Duplicate training reference")
    return rows


def paired_rows(rows):
    result = {arm: [] for arm in ARMS}
    for row in rows:
        params, nums = source_slots(row.prompt)
        literal = reference_ir(row.prompt, row.body)
        copy = copy_label(literal, params, nums)
        body = compile_ir(literal)
        resolved = compile_ir(resolve_copy(copy, params, nums))
        if body != resolved:
            raise ValueError("Copy conversion changed reference")
        # Program conversion is verified by execution on independent bounded
        # probes as well as the original reference's oracle during construction.
        original = parse_function(row.prompt+row.body,"solve",params)
        compiled = parse_function(row.prompt+body,"solve",params)
        if params == ("xs",):
            cases = [([],), ([-3,0,1,50],), ([90,90,-10],), ([2,-1,2],)]
        elif len(params)==2:
            cases = [(-3,2),(0,0),(101,-5),(4,11)]
        else:
            cases = [(-3,), (0,), (25,), (101,)]
        for args in cases:
            if not same_value(run_function(original,args),run_function(compiled,args)):
                raise ValueError("IR compilation changed reference behavior")
        for arm, target in zip(ARMS,(row.body,literal+"\n",copy+"\n")):
            result[arm].append(RecoveryExample(row.family,row.prompt,target))
    return result


def probes(seed=1849):
    """Development diagnostics, NEVER used for training/checkpoint selection.

    Seen prompts isolate in-domain recall on fresh inputs. Other groups vary
    one factor where possible; composition and multi-slot are harder compound
    probes. All expected outputs come from independent local oracles.
    """
    rng=random.Random(seed)
    tasks=[]
    def task(group, instruction, params, oracle, list_args=False, boundary=None):
        if list_args:
            cases=[([],), ([-5,0,1,2,3],), ([20,25,50,55],), ([100,105,110],)]
            if boundary is not None:
                cases.append(([boundary-1,boundary,boundary+1,boundary+1],))
            cases += [([rng.randint(-120,120) for _ in range(8)],) for _ in range(4)]
        else:
            cases=[tuple([v]*len(params)) for v in (-5,0,1,25,55,110)]
            if boundary is not None:
                cases.extend(tuple([v]*len(params)) for v in (boundary-1,boundary,boundary+1))
            cases += [tuple(rng.randint(-120,120) for _ in params) for _ in range(6)]
        tasks.append(Task(f"{group}-{len(tasks)}",group,tuple(params),instruction,
                          tuple((args,oracle(*args)) for args in cases)))
    for k in (25,55):
        for group, number, x, xs in [("seen",k,"x","xs"),("number",k+76,"x","xs"),
                                     ("variable",k,"quantity","values"),("paraphrase",k,"x","xs")]:
            add = f"Advance {x} by {number} units." if group=="paraphrase" else f"Increase {x} by {number}."
            cond = f"Reverse the sign of {x} exactly when smaller than {number}." if group=="paraphrase" else f"Negate {x} only when below {number}."
            count = f"Tally entries in {xs} that surpass {number}." if group=="paraphrase" else f"Count items above {number}."
            task(group,add,(x,),lambda x,n=number:x+n)
            task(group,cond,(x,),lambda x,n=number:x if x>=n else -x,boundary=number)
            task(group,count,(xs,),lambda xs,n=number:sum(v>n for v in xs),True,boundary=number)
        task("composition",f"Negate the result of increasing x by {k}.",("x",),lambda x,n=k:-(x+n))
        task("composition",f"Increase the total of xs by {k}.",("xs",),lambda xs,n=k:sum(xs)+n,True)
        task("composition",f"Multiply x by {k} then negate it.",("x",),lambda x,n=k:-(x*n))
        a,b=k+76,k+79
        task("multi_slot",f"Multiply x by {a}, then add {b}.",("x",),lambda x,a=a,b=b:x*a+b)
        task("multi_slot",f"Add {b} after scaling x by {a}.",("x",),lambda x,a=a,b=b:x*a+b)
    return tasks
