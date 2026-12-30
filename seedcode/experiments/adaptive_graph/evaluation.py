"""Functional, composition and untouched-test evaluation for M4 benchmark."""
from __future__ import annotations

import hashlib
import time
from dataclasses import asdict
from typing import Any

import torch
import torch.nn.functional as F

from seedcode.evaluation.examination import examine, make_suite, score_task
from seedcode.neural_graph.budgets import forward_flops_proxy
from seedcode.neural_graph.schema import canonical_json
from seedcode.training.composition_data import procedural
from seedcode.training.hierarchy_data import deep_audit

SUITE_NAMES = (
    "development_functional",
    "audit_functional",
    "audit_composition",
    "audit_depth_three",
    "final_functional",
)
COMPOSITION_SEED_XOR = 391049
DEPTH_SEED_XOR = 507217


def _task_fingerprint(tasks, kind: str) -> str:
    payload = {"kind": kind, "tasks": [asdict(task) for task in tasks]}
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def functional_tasks(protocol, split: str):
    if split == "development":
        seed = protocol.development_suite_seed
    elif split == "audit":
        seed = protocol.audit_suite_seed
    elif split == "final":
        seed = protocol.final_suite_seed
    else:
        raise ValueError(f"Unknown functional split: {split}")
    return make_suite(seed, protocol.functional_variants)


def suite_tasks(protocol, suite_name: str):
    if suite_name in ("development_functional", "audit_functional", "final_functional"):
        split = suite_name.split("_", 1)[0]
        return functional_tasks(protocol, split)
    if suite_name == "audit_composition":
        examples = procedural(
            "audit", protocol.audit_suite_seed ^ COMPOSITION_SEED_XOR,
            protocol.composition_count)
        return [example.task for example in examples]
    if suite_name == "audit_depth_three":
        return deep_audit(
            protocol.audit_suite_seed ^ DEPTH_SEED_XOR, protocol.deep_count)
    raise ValueError(f"Unknown suite: {suite_name}")


def suite_fingerprints(protocol) -> dict[str, str]:
    return {
        name: _task_fingerprint(suite_tasks(protocol, name), name)
        for name in SUITE_NAMES
    }


def verify_suite_fingerprints(protocol) -> dict[str, str]:
    computed = suite_fingerprints(protocol)
    expected = protocol.suite_fingerprints_dict()
    if computed != expected:
        mismatches = sorted(
            key for key in set(computed) | set(expected)
            if computed.get(key) != expected.get(key))
        raise ValueError(f"Frozen evaluation suite fingerprint mismatch: {mismatches}")
    return computed


def _new_generation_stats() -> dict[str, int]:
    return {
        "calls": 0,
        "generated_tokens": 0,
        "processed_tokens": 0,
        "context_pair_units": 0,
        "forward_calls": 0,
        "unsupported_prompts": 0,
    }


def _greedy_generator(model, tokenizer, max_tokens: int):
    if not 1 <= max_tokens <= 512:
        raise ValueError("max_tokens must be between 1 and 512")
    model.eval()
    device = next(model.parameters()).device
    stats = _new_generation_stats()

    @torch.no_grad()
    def generate(prompt: str) -> str | None:
        stats["calls"] += 1
        ids = tokenizer.encode(prompt)
        if tokenizer.unk_id in ids or len(ids) > model.config.context_length:
            stats["unsupported_prompts"] += 1
            return None
        x = torch.tensor([ids], dtype=torch.long, device=device)
        chars: list[str] = []
        for _ in range(max_tokens):
            context = x[:, -model.config.context_length:]
            batch, length = int(context.shape[0]), int(context.shape[1])
            stats["processed_tokens"] += int(context.numel())
            stats["context_pair_units"] += batch * length * length
            stats["forward_calls"] += 1
            logits, _ = model(context)
            token = int(logits[0, -1].argmax().item())
            stats["generated_tokens"] += 1
            if token == tokenizer.unk_id:
                return "".join(chars) + "\n?"
            char = tokenizer.decode([token])
            if chars and chars[-1] == "\n" and char not in " \t\r\n":
                break
            chars.append(char)
            x = torch.cat(
                (x, torch.tensor([[token]], dtype=torch.long, device=device)), dim=1)
        return "".join(chars)

    return generate, stats


def _functional_protocol_string(protocol, suite_name: str) -> str:
    return (
        f"adaptive-graph-m4-greedy-v1:{suite_name}:"
        f"max_tokens={protocol.functional_max_tokens}:"
        f"context={protocol.context_length}"
    )


def _summary_from_tasks(results: list[dict[str, Any]], suite_id: str,
                        parent_passed: list[str] | None,
                        stats: dict[str, int], model) -> dict[str, Any]:
    passed_ids = sorted(row["id"] for row in results if row.get("passed"))
    unsupported_ids = sorted(
        row["id"] for row in results if row.get("status") == "unsupported_prompt")
    task_count = len(results)
    unsupported_count = len(unsupported_ids)
    pass_at_1 = len(passed_ids) / task_count if task_count else 0.0
    cases_passed = sum(row.get("cases_passed", 0) for row in results)
    cases_total = sum(row.get("cases_total", 0) for row in results)
    skills: dict[str, float] = {}
    for skill in sorted({row["skill"] for row in results}):
        rows = [row for row in results if row["skill"] == skill]
        skills[skill] = sum(bool(row.get("passed")) for row in rows) / len(rows)
    if parent_passed is None:
        retention = None
        retention_defined = False
        reference_solved = None
    else:
        old = set(parent_passed)
        new = set(passed_ids)
        reference_solved = len(old)
        if reference_solved == 0:
            retention = None
            retention_defined = False
        else:
            retention = len(old & new) / reference_solved
            retention_defined = True
    processed_tokens = int(stats["processed_tokens"])
    context_pair_units = int(stats["context_pair_units"])
    return {
        "suite_id": suite_id,
        "task_count": task_count,
        "solved": len(passed_ids),
        "pass_at_1": pass_at_1,
        "case_pass_rate": (cases_passed / cases_total) if cases_total else 0.0,
        "syntax_rate": (sum(bool(row.get("syntax_valid")) for row in results) / task_count
                        if task_count else 0.0),
        "skills": skills,
        "passed_ids": passed_ids,
        "retention": retention,
        "retention_defined": retention_defined,
        "parent_task_retention": retention,
        "reference_solved": reference_solved,
        "selected_solved": len(passed_ids),
        "prompt_coverage": ((task_count - unsupported_count) / task_count
                            if task_count else 0.0),
        "unsupported_task_count": unsupported_count,
        "unsupported_task_ids": unsupported_ids,
        "unsupported_prompts": int(stats["unsupported_prompts"]),
        "generated_tokens": int(stats["generated_tokens"]),
        "processed_tokens": processed_tokens,
        "context_pair_units": context_pair_units,
        "forward_calls": int(stats["forward_calls"]),
        "calls": int(stats["calls"]),
        "estimated_flops": forward_flops_proxy(
            model, processed_tokens, context_pair_units),
    }


def evaluate_suite_report(model, tokenizer, protocol, suite_name: str, *,
                          parent: dict[str, Any] | None = None,
                          verify: bool = True) -> dict[str, Any]:
    """Evaluate one suite; returns a detailed report (including compact summary)."""
    if verify:
        verify_suite_fingerprints(protocol)
    start = time.perf_counter()
    if suite_name in ("development_functional", "audit_functional", "final_functional"):
        split = suite_name.split("_", 1)[0]
        tasks = suite_tasks(protocol, suite_name)
        suite_id = _task_fingerprint(tasks, suite_name)
        purpose = "development" if split == "development" else "audit"
        generate, stats = _greedy_generator(
            model, tokenizer, protocol.functional_max_tokens)
        exam = examine(
            generate,
            seed=(protocol.development_suite_seed if split == "development"
                  else protocol.audit_suite_seed if split == "audit"
                  else protocol.final_suite_seed),
            variants=protocol.functional_variants,
            purpose=purpose,
            protocol=_functional_protocol_string(protocol, suite_name),
            parent=parent,
        )
        results = exam["tasks"]
        parent_passed = None
        if parent is not None:
            parent_passed = parent.get("passed_ids")
            if parent_passed is None:
                parent_passed = sorted(
                    row["id"] for row in parent.get("tasks", []) if row.get("passed"))
        summary = _summary_from_tasks(results, suite_id, parent_passed, stats, model)
        summary.update({
            "purpose": purpose,
            "protocol": exam["protocol"],
            "qualified": exam["qualified"],
            "parent_comparable": exam["parent_comparable"],
            "parent_delta": exam["parent_delta"],
            "regressed_skills": exam["regressed_skills"],
        })
        report = dict(exam)
        report["passed_ids"] = summary["passed_ids"]
        report["summary"] = summary
        report["evaluation_wall_seconds"] = time.perf_counter() - start
        return report

    tasks = suite_tasks(protocol, suite_name)
    suite_id = _task_fingerprint(tasks, suite_name)
    generate, stats = _greedy_generator(
        model, tokenizer, protocol.functional_max_tokens)
    results = []
    for task in tasks:
        completion = generate(task.prompt)
        if completion is None:
            row = {"id": task.id, "skill": task.skill, "passed": False,
                   "syntax_valid": False, "cases_passed": 0,
                   "cases_total": len(task.cases), "status": "unsupported_prompt"}
        else:
            row = score_task(task, completion)
        results.append(row)
    parent_passed = parent.get("passed_ids") if parent is not None else None
    summary = _summary_from_tasks(results, suite_id, parent_passed, stats, model)
    summary.update({
        "purpose": "audit",
        "protocol": _functional_protocol_string(protocol, suite_name),
    })
    return {
        "suite_id": suite_id,
        "passed_ids": summary["passed_ids"],
        "tasks": results,
        "summary": summary,
        "evaluation_wall_seconds": time.perf_counter() - start,
    }


def evaluate_all_suites(model, tokenizer, protocol, *, parents: dict[str, dict[str, Any]] | None = None):
    verify_suite_fingerprints(protocol)
    reports: dict[str, dict[str, Any]] = {}
    summaries: dict[str, dict[str, Any]] = {}
    totals = {
        "generated_tokens": 0,
        "processed_tokens": 0,
        "context_pair_units": 0,
        "forward_calls": 0,
        "calls": 0,
        "estimated_flops": 0.0,
        "evaluation_wall_seconds": 0.0,
    }
    for name in SUITE_NAMES:
        parent = parents.get(name) if parents is not None else None
        report = evaluate_suite_report(
            model, tokenizer, protocol, name, parent=parent, verify=False)
        reports[name] = report
        summaries[name] = report["summary"]
        summary = report["summary"]
        for key in ("generated_tokens", "processed_tokens", "context_pair_units",
                    "forward_calls", "calls", "estimated_flops"):
            totals[key] += summary[key]
        totals["evaluation_wall_seconds"] += report["evaluation_wall_seconds"]
    totals["reports"] = reports
    totals["suites"] = summaries
    return totals


@torch.no_grad()
def evaluate_corpus_split(model, x: torch.Tensor, y: torch.Tensor, *,
                          device=None, batch_size: int = 32) -> dict[str, Any]:
    model.eval()
    if device is None:
        device = next(model.parameters()).device
    total_loss = 0.0
    correct = 0
    target_tokens = 0
    processed_tokens = 0
    context_pair_units = 0
    forward_calls = 0
    estimated_flops = 0.0
    start = time.perf_counter()
    for index in range(0, len(x), batch_size):
        bx = x[index:index + batch_size].to(device)
        by = y[index:index + batch_size].to(device)
        batch, length = int(bx.shape[0]), int(bx.shape[1])
        tokens_now = batch * length
        pair_units = batch * length * length
        processed_tokens += tokens_now
        context_pair_units += pair_units
        forward_calls += 1
        estimated_flops += forward_flops_proxy(model, tokens_now, pair_units)
        logits, _ = model(bx)
        loss_sum = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), by.reshape(-1),
            ignore_index=-100, reduction="sum")
        valid = int((by != -100).sum())
        total_loss += float(loss_sum.detach().cpu())
        predictions = logits.argmax(dim=-1)
        correct += int(((predictions == by) & (by != -100)).sum().item())
        target_tokens += valid
    return {
        "loss": total_loss / max(target_tokens, 1),
        "token_accuracy": correct / max(target_tokens, 1),
        "target_tokens": target_tokens,
        "processed_tokens": processed_tokens,
        "context_pair_units": context_pair_units,
        "forward_calls": forward_calls,
        "estimated_flops": estimated_flops,
        "wall_seconds": time.perf_counter() - start,
    }
