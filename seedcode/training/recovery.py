"""V2 learning recovery. Standalone experiments; never promote research policies."""
from __future__ import annotations

import hashlib
import json
import math
import random
import secrets
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from seedcode.core.config import ModelConfig
from seedcode.evaluation.examination import examine, write_report
from seedcode.models.transformer import TinyCodeModel
from seedcode.training.calibration import qualification, validation_loss
from seedcode.training.recovery_data import RecoveryTokenizer, corpus, memory_examples
from seedcode.training.trainer import get_device, set_seed

VERSION = "learning-recovery-v2"


@dataclass(frozen=True)
class Arm:
    name: str
    mode: str = "char"
    eos: bool = True
    scale: str = "expanded"
    dropout: float = 0.
    selection: str = "best"


EXPERIMENTS = {
    "memorize": (Arm("char-eos"), Arm("python-eos", "python")),
    "termination": (Arm("char-no-eos", eos=False), Arm("char-eos")),
    "tokenizer": (Arm("char-eos"), Arm("python-eos", "python")),
    "data": (Arm("python-compact", "python", scale="compact"), Arm("python-expanded", "python")),
    "regularization": (Arm("python-base", "python"), Arm("python-dropout", "python", dropout=.1)),
    "selection": (Arm("python-last", "python", selection="last"), Arm("python-best", "python")),
}


def encode_rows(rows, tok, context, eos=True):
    xs, ys = [], []
    for row in rows:
        prefix = [tok.bos] + tok.encode(row.prompt)
        target = tok.encode(row.body) + ([tok.eos] if eos else [])
        whole = prefix + target
        if tok.unk in whole or len(whole)-1 > context:
            raise ValueError(f"Unsupported or too long example: {row.prompt!r}")
        x = whole[:-1]
        y = [-100]*(len(prefix)-1) + target
        xs.append(x + [tok.pad]*(context-len(x)))
        ys.append(y + [-100]*(context-len(y)))
    return torch.tensor(xs), torch.tensor(ys)


@torch.no_grad()
def generate(model, tok, prompt, max_tokens):
    """Greedy generation, exact unmodified text; never roll past context."""
    model.eval()
    ids = [tok.bos] + tok.encode(prompt)
    if tok.unk in ids or len(ids) >= model.config.context_length:
        return None, "unsupported_prompt", 0
    device = next(model.parameters()).device
    x = torch.tensor([ids], device=device, dtype=torch.long)
    output = []
    for _ in range(max_tokens):
        if x.size(1) > model.config.context_length:
            return tok.decode(output), "context_limit", len(output)
        logits, _ = model(x)
        token = int(logits[0, -1].argmax().item())
        if token == tok.eos:
            return tok.decode(output), "eos", len(output)+1
        try:
            tok.decode([token])
        except ValueError:
            # Explicit invalid-token diagnostic, never repair an output.
            return tok.decode(output) + "\n?", "invalid_token", len(output)+1
        output.append(token)
        x = torch.cat((x, torch.tensor([[token]], device=device)), dim=1)
    return tok.decode(output), "token_limit", len(output)


def diagnostics(model, tok, rows, max_tokens):
    import ast
    samples = []
    for r in rows:
        body, stop, n = generate(model, tok, r.prompt, max_tokens)
        valid = False
        if body is not None:
            try:
                ast.parse(r.prompt + body)
                valid = True
            except (SyntaxError, ValueError, RecursionError):
                pass
        samples.append({"family": r.family, "prompt": r.prompt, "expected": r.body,
                        "completion": body, "stop": stop, "tokens": n,
                        "syntax_valid": valid, "exact_match": body == r.body})
    return {"samples": samples, "exact_match_rate": sum(s["exact_match"] for s in samples)/len(samples),
            "syntax_rate": sum(s["syntax_valid"] for s in samples)/len(samples),
            "eos_rate": sum(s["stop"] == "eos" for s in samples)/len(samples),
            "stop_counts": dict(Counter(s["stop"] for s in samples))}


def audit_model(model, tok, max_tokens, seed, variants, arm):
    rows = []

    def completion(prompt):
        body, stop, n = generate(model, tok, prompt, max_tokens)
        rows.append({"prompt": prompt, "completion": body, "stop": stop, "tokens": n})
        return body

    # Same independent task cases and judge, explicitly versioned decoding.
    protocol = f"recovery-greedy-v2:{tok.mode}:eos={int(arm.eos)}:cap={max_tokens}:context={model.config.context_length}"
    result = examine(completion, seed=seed, variants=variants, purpose="audit", protocol=protocol)
    result["generated"] = [dict(a, **b) for a,b in zip(rows, result["tasks"])]
    result["stop_counts"] = dict(Counter(s["stop"] for s in rows))
    return result


def digest(rows):
    return hashlib.sha256(json.dumps([asdict(r) for r in rows], sort_keys=True).encode()).hexdigest()


def run_recovery(output, *, experiment="memorize", steps=300, seeds=(42,43,44),
                 hidden=64, layers=2, heads=2, context=192, batch_size=8,
                 max_tokens=128, variants=4, device="auto", learning_rate=.001,
                 log_every=50, patience=0, audit_seed=None):
    if not (experiment in EXPERIMENTS and 1 <= steps <= 5000 and
            1 <= len(seeds) <= 5 and len(set(seeds)) == len(seeds) and
            16 <= hidden <= 256 and 1 <= layers <= 6 and 1 <= heads <= 8 and hidden % heads == 0 and
            64 <= context <= 256 and 1 <= batch_size <= 64 and 1 <= max_tokens <= 512 and
            4 <= variants <= 32 and 1 <= log_every <= steps and 0 <= patience <= 100 and
            math.isfinite(learning_rate) and 0 < learning_rate <= .01):
        raise ValueError("Invalid recovery settings")
    device = get_device(device)
    memorizing = experiment == "memorize"
    arms = EXPERIMENTS[experiment]
    # Validate the entire dataset and token lengths before creating a run.
    train_by_arm = {a.name: memory_examples() if memorizing else corpus("train", a.scale) for a in arms}
    val = memory_examples() if memorizing else corpus("validation")
    if not memorizing and any({r.prompt for r in train} & {r.prompt for r in val}
                              for train in train_by_arm.values()):
        raise ValueError("Train/validation prompt overlap")
    encoded = {}
    for arm in arms:
        tok = RecoveryTokenizer(arm.mode)
        encoded[arm.name] = (encode_rows(train_by_arm[arm.name], tok, context, arm.eos),
                             encode_rows(val, tok, context, arm.eos))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"version": VERSION, "experiment": experiment, "seeds": list(seeds),
                "steps": steps, "hidden": hidden, "layers": layers, "heads": heads, "context": context,
                "batch_size": batch_size, "max_tokens": max_tokens, "variants": variants,
                "device": str(device), "torch_version": str(torch.__version__),
                "learning_rate": learning_rate, "log_every": log_every, "patience": patience,
                "fixed_update_budget": patience == 0,
                "arms": [asdict(a) for a in arms],
                "implementation": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (Path(__file__), Path(__file__).with_name("recovery_data.py"))},
                "corpus": {a.name: {"count": len(train_by_arm[a.name]), "sha256": digest(train_by_arm[a.name])}
                          for a in arms} | {"validation": {"count": len(val), "sha256": digest(val)}},
                "memorization_only": memorizing}
    write_report(manifest, output/"manifest.json")
    results = []
    for seed in seeds:
        for arm in arms:
            set_seed(seed)
            rng = random.Random(seed)
            tok = RecoveryTokenizer(arm.mode)
            (tx,ty),(vx,vy) = encoded[arm.name]
            path = output/f"{seed}-{arm.name}"
            path.mkdir()
            write_report({"mode": tok.mode, "vocab": list(tok.vocab)}, path/"tokenizer.json")
            cfg = ModelConfig(vocab_size=len(tok.vocab), context_length=context, hidden_size=hidden,
                              num_layers=layers, num_heads=heads, dropout=arm.dropout)
            model = TinyCodeModel(cfg).to(device)
            model.save(path/"initial.pt")
            optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
            initial = validation_loss(model, vx, vy, batch_size, device)
            best, best_step, stale = initial, 0, 0
            model.save(path/"best.pt")
            history = [{"step":0,"validation_loss":initial}]
            target_tokens = 0
            start = time.monotonic()
            window_sum, window_n = 0., 0
            for step in range(1, steps+1):
                model.train()
                indices = rng.choices(range(len(tx)), k=batch_size)
                x, y = tx[indices].to(device), ty[indices].to(device)
                optimizer.zero_grad(set_to_none=True)
                _, loss = model(x,y)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                n = int((y != -100).sum())
                target_tokens += n
                window_sum += loss.item()*n
                window_n += n
                if step % log_every == 0 or step == steps:
                    valid = validation_loss(model,vx,vy,batch_size,device)
                    if not math.isfinite(valid):
                        raise RuntimeError("Nonfinite validation loss")
                    row = {"step":step,"train_loss":window_sum/window_n,"validation_loss":valid}
                    history.append(row)
                    print(f"{seed} {arm.name} {row}", flush=True)
                    window_sum,window_n=0.,0
                    if valid < best:
                        model.save(path/"best.pt")
                        best,best_step,stale = valid,step,0
                    else:
                        stale += 1
                    if patience and stale >= patience:
                        break
            model.save(path/"last.pt")
            seconds = time.monotonic()-start
            chosen = "best" if arm.selection == "best" else "last"
            selected_step = best_step if chosen == "best" else step
            model = TinyCodeModel.load(path/f"{chosen}.pt").to(device)
            loss = best if chosen == "best" else history[-1]["validation_loss"]
            # Bounded diagnostic sample, never audit-derived.
            dev = val if memorizing else [r for f in sorted({r.family for r in val})
                                          for r in [x for x in val if x.family == f][:4]]
            diagnostic = diagnostics(model, tok, dev, max_tokens)
            write_report(diagnostic, path/"development.json")
            result = {"seed":seed,"arm":arm.name,"params":model.param_count(),"steps":step,
                      "input_tokens":step*batch_size*context,"target_tokens":target_tokens,
                      "parameter_input_tokens":model.param_count()*step*batch_size*context,
                      "seconds":seconds,"initial_loss":initial,"selected_loss":loss,"last_loss":history[-1]["validation_loss"],
                      "selected_checkpoint":chosen,"selected_step":selected_step,"history":history,
                      "development":{k:v for k,v in diagnostic.items() if k!="samples"}}
            if memorizing:
                result["memorized"] = diagnostic["exact_match_rate"] == 1. and diagnostic["eos_rate"] == 1.
            write_report(result,path/"training.json")
            results.append(result)
    if memorizing:
        report = {**manifest,"results":results,"memorized":all(r["memorized"] for r in results),
                  "qualified":False,"interpretation":"In-sample sanity check only; never qualifies generalization."}
    else:
        # Freeze every training decision before drawing a fresh common audit seed.
        audit_seed = secrets.randbelow(2**31) if audit_seed is None else audit_seed
        for r in results:
            arm = next(a for a in arms if a.name == r["arm"])
            tok = RecoveryTokenizer(arm.mode)
            path = output/f"{r['seed']}-{r['arm']}"
            for label, file in [("initial","initial"),("selected",r["selected_checkpoint"])]:
                model=TinyCodeModel.load(path/f"{file}.pt").to(device)
                audit=audit_model(model,tok,max_tokens,audit_seed,variants,arm)
                write_report(audit,path/f"{label}-audit.json")
                r[label+"_audit"]={k:audit[k] for k in ("purpose","suite_id","protocol","task_count",
                    "pass_at_1","syntax_rate","case_pass_rate","prompt_coverage","skills","stop_counts")}
            r["gate"]=qualification(r["initial_loss"],r["selected_loss"],r["selected_audit"],r["initial_audit"])
        gates={a.name:len(seeds)>=3 and sum(r["gate"]["qualified"] for r in results if r["arm"]==a.name)
               >=math.ceil(2*len(seeds)/3) for a in arms}
        report={**manifest,"results":results,"audit_seed":audit_seed,"arm_qualified":gates,
                "qualified":any(gates.values()),"interpretation":"Learning screen only; no policy promotion or RSI."}
    write_report(report,output/"recovery.json")
    return report
