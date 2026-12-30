"""M4.2 mechanical diagnostics using existing M4.1 task/tokenizer/model components."""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch
import torch.nn as nn

from seedcode.core.config import ModelConfig
from seedcode.experiments.adaptive_graph.m41.runner import greedy_answer
from seedcode.experiments.adaptive_graph.m42.solvers import verify_solvers
from seedcode.models.transformer import TinyCodeModel
from seedcode.training.trainer import set_seed


def check_answer_masking(data) -> dict:
    checked = 0
    failures = []
    for split in ("train", "development", "audit", "final"):
        for family in data.encoded[split]:
            for level, examples in data.encoded[split][family].items():
                for example in examples:
                    checked += 1
                    prefix_len = example.answer_start
                    if not bool((example.y[:prefix_len - 1] == -100).all()):
                        failures.append({"split": split, "family": family, "level": level,
                                         "task": example.task.id, "reason": "prompt_not_masked"})
                    answer_ids = data.tokenizer.encode(example.task.answer + "\n")
                    observed = example.y[prefix_len - 1:prefix_len - 1 + len(answer_ids)]
                    if not torch.equal(observed, torch.tensor(answer_ids, dtype=observed.dtype)):
                        failures.append({"split": split, "family": family, "level": level,
                                         "task": example.task.id, "reason": "answer_misaligned"})
                    tail = example.y[prefix_len - 1 + len(answer_ids):]
                    if not bool((tail == -100).all()):
                        failures.append({"split": split, "family": family, "level": level,
                                         "task": example.task.id, "reason": "padding_not_masked"})
    return {"passed": not failures, "checked": checked, "failures": failures[:10]}


def check_tokenization_eos(data) -> dict:
    failures = []
    checked = 0
    newline_id = data.tokenizer.encode("\n")[0]
    for split in ("train", "development", "audit", "final"):
        for family in data.tasks[split]:
            for level, tasks in data.tasks[split][family].items():
                for task in tasks:
                    checked += 1
                    text = task.prompt + task.answer
                    ids = data.tokenizer.encode(text)
                    if data.tokenizer.unk_id in ids:
                        failures.append({"task": task.id, "reason": "unknown_token"})
                    if data.tokenizer.decode(ids) != text:
                        failures.append({"task": task.id, "reason": "roundtrip_mismatch"})
                    answer_ids = data.tokenizer.encode(task.answer + "\n")
                    if not answer_ids or answer_ids[-1] != newline_id:
                        failures.append({"task": task.id, "reason": "missing_newline_terminator"})
    return {"passed": not failures, "checked": checked, "failures": failures[:10]}


def check_causal_alignment(device="cpu") -> dict:
    set_seed(101)
    cfg = ModelConfig(vocab_size=64, context_length=24, hidden_size=16,
                      num_layers=2, num_heads=2, dropout=0.0)
    model = TinyCodeModel(cfg).to(device).eval()
    x = torch.randint(0, cfg.vocab_size, (2, 12), device=device)
    with torch.no_grad():
        full, _ = model(x)
        prefix, _ = model(x[:, :8])
        altered = x.clone()
        altered[:, 8:] = (altered[:, 8:] + 1) % cfg.vocab_size
        altered_logits, _ = model(altered)
    prefix_diff = float((full[:, :8] - prefix).abs().max().item())
    future_diff = float((full[:, :8] - altered_logits[:, :8]).abs().max().item())
    passed = prefix_diff < 1e-6 and future_diff < 1e-6
    return {"passed": passed, "prefix_max_diff": prefix_diff,
            "future_change_max_diff": future_diff}


def check_gradient_flow(data, device="cpu") -> dict:
    set_seed(202)
    cfg = ModelConfig(vocab_size=data.tokenizer.vocab_size,
                      context_length=192, hidden_size=64,
                      num_layers=2, num_heads=4, dropout=0.0)
    model = TinyCodeModel(cfg).to(device)
    example = data.encoded["train"]["pattern_recognition"][1][0]
    x = example.x.unsqueeze(0).to(device)
    y = example.y.unsqueeze(0).to(device)
    model.zero_grad(set_to_none=True)
    _, loss = model(x, y)
    loss.backward()
    groups = {"tok_emb": [], "blocks": [], "ln_f": [], "head": []}
    finite = True
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        grad = param.grad.detach()
        if not torch.isfinite(grad).all():
            finite = False
        if name.startswith("tok_emb"):
            groups["tok_emb"].append(float(grad.abs().sum()))
        elif name.startswith("blocks"):
            groups["blocks"].append(float(grad.abs().sum()))
        elif name.startswith("ln_f"):
            groups["ln_f"].append(float(grad.abs().sum()))
        elif name.startswith("head"):
            groups["head"].append(float(grad.abs().sum()))
    group_sums = {key: sum(values) for key, values in groups.items()}
    missing = [name for name, param in model.named_parameters() if param.grad is None]
    # The head is weight-tied to tok_emb, so its gradient may be reported under
    # tok_emb only; require nonzero gradients for wrapper embeddings, blocks and
    # final norm, and finite/nonmissing grads for every parameter.
    required_groups = ("tok_emb", "blocks", "ln_f")
    passed = (
        finite and math.isfinite(float(loss.detach().cpu()))
        and not missing
        and all(group_sums[key] > 0 for key in required_groups))
    return {"passed": passed, "loss": float(loss.detach().cpu()),
            "group_grad_abs_sums": group_sums, "missing_grads": missing,
            "head_tied_to_tok_emb": model.head.weight is model.tok_emb.weight}


class _OracleModel(nn.Module):
    def __init__(self, tokenizer, target_ids, context_length=192):
        super().__init__()
        self.config = SimpleNamespace(context_length=context_length,
                                      vocab_size=tokenizer.vocab_size,
                                      hidden_size=4, num_layers=1)
        self.tokenizer = tokenizer
        self.target_ids = list(target_ids)
        self.anchor = nn.Parameter(torch.zeros(1))

    def forward(self, x, targets=None):
        batch, length = x.shape
        logits = torch.zeros(batch, length, self.config.vocab_size, device=x.device)
        # The last input token is the next target position minus one.
        next_index = min(length, len(self.target_ids) - 1)
        logits[:, -1, self.target_ids[next_index]] = 10.0
        return logits, None


def check_decoding_correctness(data, device="cpu") -> dict:
    task = data.tasks["development"]["pattern_recognition"][1][0]
    prompt_ids = data.tokenizer.encode(task.prompt)
    answer_ids = data.tokenizer.encode(task.answer + "\n")
    break_ids = data.tokenizer.encode("a\n")
    # Add a final non-whitespace-looking token after the newline so the bounded
    # greedy loop stops on the model's top-level line convention.
    target_ids = prompt_ids + answer_ids + [break_ids[-2]]
    model = _OracleModel(data.tokenizer, target_ids, context_length=192).to(device)
    generated, stats = greedy_answer(
        model, data.tokenizer, task.prompt, max_tokens=8)
    expected = task.answer
    passed = (
        generated is not None
        and generated.strip() == expected.strip()
        and stats["generated_tokens"] >= len(answer_ids)
        and data.tokenizer.encode(task.answer)[-1] != data.tokenizer.unk_id)
    return {"passed": passed, "task": task.id, "expected": expected,
            "generated": generated, "generated_tokens": stats["generated_tokens"],
            "answer_tokens": len(answer_ids)}


def run_mechanical_diagnostics(data, device="cpu") -> dict:
    checks = {
        "answer_masking": check_answer_masking(data),
        "tokenization_eos": check_tokenization_eos(data),
        "causal_alignment": check_causal_alignment(device),
        "gradient_flow": check_gradient_flow(data, device),
        "decoding_correctness": check_decoding_correctness(data, device),
        "rule_solvers": verify_solvers(data.tasks),
    }
    checks["rule_solvers"]["passed"] = checks["rule_solvers"]["accuracy"] == 1.0
    return {
        "passed": all(check["passed"] for check in checks.values()),
        "checks": checks,
    }
