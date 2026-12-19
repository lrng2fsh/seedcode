"""V2.5: matched Python vs compositional IR vs IR with lexical copy selectors."""
from __future__ import annotations

import hashlib
import json
import math
import random
import secrets
import time
from collections import Counter
from pathlib import Path

import torch

from seedcode.core.config import ModelConfig
from seedcode.evaluation.examination import examine, score_task, write_report
from seedcode.models.transformer import TinyCodeModel
from seedcode.training.calibration import qualification, validation_loss
from seedcode.training.recovery import digest, encode_rows, generate
from seedcode.training.recovery_data import RecoveryTokenizer
from seedcode.training.structured_data import ARMS, paired_rows, probes, references
from seedcode.training.structured_ir import InvalidIR, compile_ir, resolve_copy, source_slots
from seedcode.training.trainer import get_device, set_seed

VERSION = "structured-learning-v2.5"
OPCODE_PIECES = ("add","sub","mul","mod","ge","gt","le","lt","eq","ne",
                 "neg","choose","sumwhere","arg","num","item")


class StructuredTokenizer(RecoveryTokenizer):
    """Optional fixed opcode pieces shared by all arms; no grammar masking."""
    def __init__(self, mode="opcode"):
        super().__init__("python")
        if mode not in ("python","opcode"):
            raise ValueError("Unsupported structured tokenizer")
        self.protocol_mode=mode
        if mode=="opcode":
            self.vocab += tuple(p for p in OPCODE_PIECES if p not in self.vocab)
            self.ids={s:i for i,s in enumerate(self.vocab)}
            self.pieces=sorted(set(self.pieces+list(OPCODE_PIECES)),key=lambda x:(-len(x),x))


def decode_prediction(arm, prompt, raw, stop):
    """Strict common EOS gate; IR compiler receives generated text only.

    Invalid predictions are never repaired or silently dropped. The copy
    resolver sees lexical spans only and applies model-selected indices.
    """
    row = {"raw":raw,"stop":stop,"body":None,"status":"unsupported_prompt"}
    if raw is None:
        return row
    if stop != "eos":
        return dict(row,body="\n?",status="incomplete_generation")
    if arm == "python":
        return dict(row,body=raw,status="direct")
    try:
        resolved=raw
        if arm == "ir-copy":
            params,nums=source_slots(prompt)
            resolved=resolve_copy(raw,params,nums)
            row.update(copy_slots={"arguments":params,"numbers":nums},resolved_ir=resolved)
        elif arm != "ir-literal":
            raise InvalidIR("unknown arm")
        return dict(row,body=compile_ir(resolved),status="compiled")
    except (InvalidIR,ValueError,RecursionError):
        return dict(row,body="\n?",status="invalid_ir")


def prediction(model,tok,arm,prompt,max_tokens):
    raw,stop,n=generate(model,tok,prompt,max_tokens)
    row=decode_prediction(arm,prompt,raw,stop)
    # Separate real Python compilation diagnostic; compile but never execute.
    valid=False
    if row["body"] is not None:
        try:
            compile(prompt+row["body"],"<structured-diagnostic>","exec")
            valid=True
        except (SyntaxError,ValueError,RecursionError):
            pass
    return dict(row,prompt=prompt,tokens=n,python_compile_valid=valid)


def audit_model(model,tok,arm,max_tokens,seed,variants):
    rows=[]
    def completion(prompt):
        r=prediction(model,tok,arm,prompt,max_tokens)
        rows.append(r)
        return r["body"]
    protocol=f"structured-greedy-v2.5:{arm}:{tok.protocol_mode}:cap={max_tokens}:context={model.config.context_length}:eos-required"
    report=examine(completion,seed=seed,variants=variants,purpose="audit",protocol=protocol)
    report["generated"]=[dict(r,decode_status=r["status"],**task) for r,task in zip(rows,report["tasks"])]
    report["stop_counts"]=dict(Counter(r["stop"] for r in rows))
    report["decode_counts"]=dict(Counter(r["status"] for r in rows))
    report["python_compile_rate"]=sum(r["python_compile_valid"] for r in rows)/len(rows)
    return report


def diagnostic_model(model,tok,arm,max_tokens,seed):
    rows=[]
    for task in probes(seed):
        r=prediction(model,tok,arm,task.prompt,max_tokens)
        score=score_task(task,r["body"] if r["body"] is not None else "\n?")
        rows.append({**r,"decode_status":r["status"],"factor":task.skill,**score})
    groups={}
    for factor in sorted({r["factor"] for r in rows}):
        subset=[r for r in rows if r["factor"]==factor]
        groups[factor]={"tasks":len(subset),"solved":sum(r["passed"] for r in subset),
                         "pass_at_1":sum(r["passed"] for r in subset)/len(subset),
                         "case_pass_rate":sum(r["cases_passed"] for r in subset)/sum(r["cases_total"] for r in subset),
                         "compile_rate":sum(r["python_compile_valid"] for r in subset)/len(subset)}
    return {"purpose":"development-only","seed":seed,"groups":groups,"generated":rows}


def run_structured(output,*,steps=300,seeds=(42,43,44),hidden=64,layers=2,heads=2,
                   context=192,batch_size=8,max_tokens=128,variants=4,device="auto",
                   learning_rate=.001,log_every=100,audit_seed=None,tokenizer="opcode"):
    if not (1<=steps<=5000 and 1<=len(seeds)<=5 and len(set(seeds))==len(seeds) and
            16<=hidden<=256 and 1<=layers<=6 and 1<=heads<=8 and hidden%heads==0 and
            96<=context<=256 and 1<=batch_size<=64 and 1<=max_tokens<=512 and
            4<=variants<=32 and 1<=log_every<=steps and math.isfinite(learning_rate) and
            0<learning_rate<=.01):
        raise ValueError("Invalid structured settings")
    device=get_device(device)
    tok=StructuredTokenizer(tokenizer)
    train,val=references("train"),references("validation")
    if {r.prompt for r in train} & {r.prompt for r in val}:
        raise ValueError("Train/validation overlap")
    # Diagnostic groups marked 'seen' are intentionally in-sample prompts;
    # all other groups must be absent from train and checkpoint-selection data.
    seen={r.prompt for r in train}
    val_prompts={r.prompt for r in val}
    for t in probes():
        if t.skill=="seen" and t.prompt not in seen:
            raise ValueError("Recall probe does not match training")
        if t.skill!="seen" and t.prompt in seen|val_prompts:
            raise ValueError("Diagnostic prompt overlap")
    train_rows,val_rows=paired_rows(train),paired_rows(val)
    encoded={a:(encode_rows(train_rows[a],tok,context),encode_rows(val_rows[a],tok,context)) for a in ARMS}
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    manifest={"version":VERSION,"arms":list(ARMS),"steps":steps,"seeds":list(seeds),
              "hidden":hidden,"layers":layers,"heads":heads,"context":context,"batch_size":batch_size,
              "max_tokens":max_tokens,"variants":variants,"device":str(device),
              "torch_version":str(torch.__version__),"learning_rate":learning_rate,"log_every":log_every,
              "fixed_update_budget":True,"selection":"best validation loss","tokenizer":tokenizer,
              "corpus":{"train_count":len(train),"validation_count":len(val),
                        "train_sha256":digest(train),"validation_sha256":digest(val),
                        "targets":{a:{"train":digest(train_rows[a]),"validation":digest(val_rows[a])} for a in ARMS}},
              "implementation":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                    (Path(__file__),Path(__file__).with_name("structured_ir.py"),
                     Path(__file__).with_name("structured_data.py"),Path(__file__).with_name("recovery.py"),
                     Path(__file__).with_name("recovery_data.py"))}}
    write_report(manifest,output/"manifest.json")
    write_report({"mode":tok.protocol_mode,"vocab":list(tok.vocab)},output/"tokenizer.json")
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
            model.save(path/"initial.pt")
            optimizer=torch.optim.AdamW(model.parameters(),lr=learning_rate)
            initial=validation_loss(model,vx,vy,batch_size,device)
            best,best_step=initial,0
            model.save(path/"best.pt")
            history=[{"step":0,"validation_loss":initial}]
            total_targets,window_n,window_sum=0,0,0.
            start=time.monotonic()
            for step in range(1,steps+1):
                model.train()
                indices=rng.choices(range(len(tx)),k=batch_size)
                x,y=tx[indices].to(device),ty[indices].to(device)
                optimizer.zero_grad(set_to_none=True)
                _,loss=model(x,y)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step()
                n=int((y != -100).sum())
                total_targets+=n
                window_n+=n
                window_sum+=loss.item()*n
                if step%log_every==0 or step==steps:
                    v=validation_loss(model,vx,vy,batch_size,device)
                    if not math.isfinite(v):
                        raise RuntimeError("Nonfinite validation loss")
                    row={"step":step,"train_loss":window_sum/window_n,"validation_loss":v}
                    history.append(row)
                    print(f"{seed} {arm} {row}",flush=True)
                    window_n,window_sum=0,0.
                    if v<best:
                        best,best_step=v,step
                        model.save(path/"best.pt")
            model.save(path/"last.pt")
            result={"seed":seed,"arm":arm,"params":model.param_count(),"steps":steps,
                    "input_tokens":steps*batch_size*context,"target_tokens":total_targets,
                    "parameter_input_tokens":model.param_count()*steps*batch_size*context,
                    "seconds":time.monotonic()-start,"initial_loss":initial,"selected_loss":best,
                    "last_loss":history[-1]["validation_loss"],"selected_step":best_step,"history":history}
            write_report(result,path/"training.json")
            results.append(result)
    # Freeze all models before drawing the independent audit seed. No feedback
    # from either diagnostic or audit is used to fit or select checkpoints.
    audit_seed=secrets.randbelow(2**31) if audit_seed is None else audit_seed
    for r in results:
        path=output/f"{r['seed']}-{r['arm']}"
        for label, file in [("initial","initial"),("selected","best")]:
            model=TinyCodeModel.load(path/f"{file}.pt").to(device)
            audit=audit_model(model,tok,r["arm"],max_tokens,audit_seed,variants)
            write_report(audit,path/f"{label}-audit.json")
            r[label+"_audit"]={k:audit[k] for k in ("purpose","suite_id","protocol","task_count",
                "pass_at_1","syntax_rate","case_pass_rate","prompt_coverage","skills","stop_counts",
                "decode_counts","python_compile_rate")}
            if label=="selected":
                diag=diagnostic_model(model,tok,r["arm"],max_tokens,1849)
                write_report(diag,path/"diagnostics.json")
                r["diagnostics"]=diag["groups"]
        r["gate"]=qualification(r["initial_loss"],r["selected_loss"],r["selected_audit"],r["initial_audit"])
    gates={a:len(seeds)>=3 and sum(r["gate"]["qualified"] for r in results if r["arm"]==a)
           >=math.ceil(2*len(seeds)/3) for a in ARMS}
    report={**manifest,"audit_seed":audit_seed,"results":results,"arm_qualified":gates,
            "qualified":any(gates.values()),"interpretation":"Learning screen only; no policy promotion or RSI."}
    write_report(report,output/"structured.json")
    return report
