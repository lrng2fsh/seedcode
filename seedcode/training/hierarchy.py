"""V4 matched hierarchy experiment; V3 preserved, no policy promotion."""
from __future__ import annotations

import hashlib
import math
import random
import secrets
import time
from collections import Counter
from pathlib import Path

import torch

from seedcode.core.config import ModelConfig
from seedcode.evaluation.examination import examine, score_task, fingerprint, write_report
from seedcode.models.transformer import TinyCodeModel
from seedcode.training.calibration import qualification, validation_loss
from seedcode.training.composition_data import procedural, HELD_OUT
from seedcode.training.composition_grammar import label, decode, generate_actions
from seedcode.training.hierarchy_plan import HierarchyTokenizer, plan_label, plan_decode, generate_plan, registry, intermediate_accuracy
from seedcode.training.hierarchy_data import deep_audit
from seedcode.training.recovery import digest, encode_rows
from seedcode.training.recovery_data import RecoveryExample
from seedcode.training.structured_data import references
from seedcode.training.trainer import get_device, set_seed

VERSION="hierarchical-learning-v4"
ARMS=("v3-fixed","v3-mixed","plan","plan-feedback")


def target(row, arm):
    body=plan_label(row) if arm.startswith("plan") else label(row)
    return RecoveryExample(row.family,row.prompt,body)


def predict(model,tok,arm,prompt,cap,masked=True):
    if arm.startswith("plan"):
        raw,stop,n=generate_plan(model,tok,prompt,cap)
        row=plan_decode(prompt,raw,stop)
    else:
        raw,stop,n=generate_actions(model,tok,prompt,cap,masked)
        row=decode(prompt,raw,stop)
    return dict(row,tokens=n,prompt=prompt)


def score_rows(model,tok,arm,tasks,cap,masked=True):
    rows=[]
    for t in tasks:
        p=predict(model,tok,arm,t.prompt,cap,masked)
        score=score_task(t,p["body"] if p["body"] is not None else "\n?")
        rows.append({**p,"decode_status":p["status"],**score})
    n=len(rows)
    return {"tasks":n,"solved":sum(r["passed"] for r in rows),
            "pass_at_1":sum(r["passed"] for r in rows)/n,
            "case_pass_rate":sum(r["cases_passed"] for r in rows)/sum(r["cases_total"] for r in rows),
            "decode_counts":dict(Counter(r["decode_status"] for r in rows)),
            "generated_tokens":sum(r["tokens"] for r in rows),"rows":rows}


def audit(model,tok,arm,cap,seed,variants,masked):
    rows=[]
    def completion(prompt):
        p=predict(model,tok,arm,prompt,cap,masked)
        rows.append(p)
        return p["body"]
    report=examine(completion,seed=seed,variants=variants,purpose="audit",
                   protocol=f"{VERSION}:{arm}:mask={masked}:cap={cap}")
    report["generated"]=[{**p,"decode_status":p["status"],**r} for p,r in zip(rows,report["tasks"])]
    report["decode_counts"]=dict(Counter(p["status"] for p in rows))
    return report


def sample_indices(rng, arm, step, steps, base_count, primitive, compound, weights, batch):
    if arm=="v3-fixed":
        return rng.choices(range(base_count),k=batch)
    groups=[range(base_count),primitive,compound]
    # Same starting sampling distribution as the mixed baseline. Only feedback
    # arm reweights the two supervised procedural pools using training traces.
    masses=[len(g)*w for g,w in zip(groups,weights)]
    return [rng.choice(groups[g]) for g in rng.choices(range(3),weights=masses,k=batch)]


def compact(r):
    return {k:v for k,v in r.items() if k not in ("rows","generated","tasks")} | ({"task_count":r["tasks"]} if isinstance(r.get("tasks"),int) else {})


def run_hierarchy(output,*,steps=400,seeds=(42,43,44),hidden=64,layers=2,heads=2,
                    context=192,batch_size=8,max_tokens=128,variants=4,device="auto",
                    learning_rate=.001,log_every=100,audit_seed=None,procedural_count=1200):
    if not (1<=steps<=5000 and 1<=len(seeds)<=5 and len(set(seeds))==len(seeds) and
            16<=hidden<=256 and 1<=layers<=6 and 1<=heads<=8 and hidden%heads==0 and
            96<=context<=256 and 1<=batch_size<=64 and 1<=max_tokens<=512 and
            4<=variants<=32 and 1<=log_every<=steps and 0<learning_rate<=.01 and
            math.isfinite(learning_rate) and 64<=procedural_count<=10000):
        raise ValueError("Invalid V4 settings")
    device=get_device(device)
    tok=HierarchyTokenizer()
    base=references("train")
    proc=procedural("train",19831,procedural_count)
    dev=procedural("development",82319,24)
    val=references("validation")+[e.row for e in dev]
    augmented=base+[e.row for e in proc]
    if len({r.prompt for r in augmented})!=len(augmented) or {r.prompt for r in augmented}&{r.prompt for r in val}:
        raise ValueError("Data split overlap")
    primitive=[len(base)+i for i,e in enumerate(proc) if e.depth==1]
    compound=[len(base)+i for i,e in enumerate(proc) if e.depth==2]
    if not primitive or not compound:
        raise ValueError("Missing curriculum stage")
    probe_examples=[[e for e in proc if e.depth==d][:4] for d in (1,2)]
    probe_groups=[[e.task for e in group] for group in probe_examples]
    probe_refs=[[plan_decode(e.row.prompt,plan_label(e.row),"eos") for e in group] for group in probe_examples]
    dev_tasks=[e.task for e in dev]
    encoded={a:(encode_rows([target(r,a) for r in (base if a=="v3-fixed" else augmented)],tok,context),
                encode_rows([target(r,a) for r in val],tok,context)) for a in ARMS}
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    manifest={"version":VERSION,"arms":list(ARMS),"steps":steps,"seeds":list(seeds),"hidden":hidden,
              "layers":layers,"heads":heads,"context":context,"batch_size":batch_size,"max_tokens":max_tokens,
              "variants":variants,"device":str(device),"torch_version":str(torch.__version__),
              "learning_rate":learning_rate,"log_every":log_every,"base_count":len(base),
              "procedural_count":len(proc),"development_count":len(dev),"held_out_pairs":sorted(HELD_OUT),
              "train_sha256":digest(augmented),"validation_sha256":digest(val),
              "development_suite":fingerprint(dev_tasks),"vocab":list(tok.vocab),
              "selection":"both loss and development-functional, primary functional",
              "skill_registry":registry(),
              "implementation":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                   (Path(__file__),Path(__file__).with_name("hierarchy_data.py"),Path(__file__).with_name("hierarchy_plan.py"),Path(__file__).with_name("composition_data.py"),Path(__file__).with_name("composition_grammar.py"))}}
    write_report(manifest,output/"manifest.json")
    write_report(registry(),output/"skill-memory.json")
    results=[]
    for seed in seeds:
        for arm in ARMS:
            set_seed(seed)
            rng=random.Random(seed)
            (tx,ty),(vx,vy)=encoded[arm]
            path=output/f"{seed}-{arm}"
            path.mkdir()
            cfg=ModelConfig(vocab_size=len(tok.vocab),context_length=context,hidden_size=hidden,
                            num_layers=layers,num_heads=heads,dropout=0.)
            model=TinyCodeModel(cfg).to(device)
            optimizer=torch.optim.AdamW(model.parameters(),lr=learning_rate)
            initial=validation_loss(model,vx,vy,batch_size,device)
            model.save(path/"initial.pt")
            model.save(path/"loss.pt")
            model.save(path/"functional.pt")
            best_loss,loss_step=initial,0
            best_key=(-1,-1.,-initial)
            func_step=0
            weights=[1.,1.,1.]
            history=[]
            targets,window_n,window_sum=0,0,0.
            selection_tokens=0
            start=time.monotonic()
            for step in range(steps+1):
                if step:
                    model.train()
                    idx=sample_indices(rng,arm,step,steps,len(base),primitive,compound,weights,batch_size)
                    x,y=tx[idx].to(device),ty[idx].to(device)
                    optimizer.zero_grad(set_to_none=True)
                    _,loss=model(x,y)
                    if not torch.isfinite(loss):
                        raise RuntimeError("Nonfinite loss")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    optimizer.step()
                    n=int((y!=-100).sum())
                    targets+=n
                    window_n+=n
                    window_sum+=loss.item()*n
                if step%log_every==0 or step==steps:
                    v=validation_loss(model,vx,vy,batch_size,device)
                    if not math.isfinite(v):
                        raise RuntimeError("Nonfinite validation loss")
                    d=score_rows(model,tok,arm,dev_tasks,max_tokens)
                    # Run exactly the same probes for every arm. Only plan-feedback uses
                    # outcomes, and only these training examples supply feedback.
                    feedback=[score_rows(model,tok,arm,g,max_tokens) for g in probe_groups]
                    selection_tokens+=d["generated_tokens"]+sum(f["generated_tokens"] for f in feedback)
                    trace_scores=[None,None]
                    if arm.startswith("plan"):
                        trace_scores=[sum(intermediate_accuracy(e.task,p,w) for e,p,w in zip(es,f["rows"],refs))/len(es)
                                      for es,f,refs in zip(probe_examples,feedback,probe_refs)]
                    if arm=="plan-feedback":
                        weights=[1.]+[1.+(1.-(.5*f["case_pass_rate"]+.5*t)) for f,t in zip(feedback,trace_scores)]
                    key=(d["solved"],d["case_pass_rate"],-v)
                    if key>best_key:
                        best_key,func_step=key,step
                        model.save(path/"functional.pt")
                    if v<best_loss:
                        best_loss,loss_step=v,step
                        model.save(path/"loss.pt")
                    row={"step":step,"validation_loss":v,"train_loss":window_sum/window_n if window_n else None,
                         "development":compact(d),"train_feedback":[compact(f) for f in feedback],"sampling_weights":list(weights),"intermediate_accuracy":trace_scores}
                    history.append(row)
                    print(seed,arm,step,round(v,4),d["solved"],flush=True)
                    window_n,window_sum=0,0.
            model.save(path/"last.pt")
            # Persistent observational memory, never an automatically promoted
            # library. Contains training-only execution evidence tied to weights.
            write_report({"version":"skill-evidence-v1","seed":seed,"arm":arm,
                          "checkpoint":"last.pt","registry":registry(),
                          "scope":"training probes only; no audit or promotion",
                          "observations":[{"step":h["step"],"execution":h["train_feedback"],
                                          "intermediate_accuracy":h["intermediate_accuracy"]}
                                         for h in history]},path/"skill-memory.json")
            r={"seed":seed,"arm":arm,"params":model.param_count(),"steps":steps,
               "input_tokens":steps*batch_size*context,"target_tokens":targets,
               "parameter_input_tokens":model.param_count()*steps*batch_size*context,
               "selection_generated_tokens":selection_tokens,"seconds":time.monotonic()-start,
               "initial_loss":initial,"best_loss":best_loss,"loss_step":loss_step,
               "functional_step":func_step,"history":history}
            write_report(r,path/"training.json")
            results.append(r)
    # No audit task creation or evaluation until all models are frozen.
    audit_seed=secrets.randbelow(2**31) if audit_seed is None else audit_seed
    transfer=procedural("audit",audit_seed,24)
    transfer_tasks=[e.task for e in transfer]
    deep_tasks=deep_audit(audit_seed ^ 391049,24)
    if {t.prompt for t in transfer_tasks+deep_tasks}&{r.prompt for r in augmented+val}:
        raise ValueError("Audit overlap")
    for r in results:
        arm=r["arm"]
        path=output/f"{r['seed']}-{arm}"
        for checkpoint in ("initial","loss","functional"):
            model=TinyCodeModel.load(path/f"{checkpoint}.pt").to(device)
            a=audit(model,tok,arm,max_tokens,audit_seed,variants,True)
            c=score_rows(model,tok,arm,transfer_tasks,max_tokens,True)
            write_report(a,path/f"{checkpoint}-audit.json")
            write_report(c,path/f"{checkpoint}-composition.json")
            deep=score_rows(model,tok,arm,deep_tasks,max_tokens,True)
            write_report(deep,path/f"{checkpoint}-deep.json")
            r[checkpoint]={"audit":compact(a),"composition":compact(c),"deep":compact(deep)}
        primary="functional"
        step=r[primary+"_step"]
        selected_loss=next(h["validation_loss"] for h in r["history"] if h["step"]==step)
        gate=qualification(r["initial_loss"],selected_loss,r[primary]["audit"],r["initial"]["audit"])
        if r[primary]["composition"]["pass_at_1"]<.25:
            gate["qualified"]=False
            gate["reasons"].append("Held-out composition must reach 25%")
        if r[primary]["deep"]["pass_at_1"]<.25:
            gate["qualified"]=False
            gate["reasons"].append("Depth-three composition must reach 25%")
        r["primary"]=primary
        r["gate"]=gate
    gates={a:len(seeds)>=3 and sum(r["gate"]["qualified"] for r in results if r["arm"]==a)>=math.ceil(2*len(seeds)/3) for a in ARMS}
    report={**manifest,"audit_seed":audit_seed,"composition_suite":fingerprint(transfer_tasks),"deep_suite":fingerprint(deep_tasks),
            "results":results,"arm_qualified":gates,"qualified":any(gates.values()),
            "interpretation":"Independent learning screen only; no policy promotion or RSI."}
    write_report(report,output/"hierarchy.json")
    return report
