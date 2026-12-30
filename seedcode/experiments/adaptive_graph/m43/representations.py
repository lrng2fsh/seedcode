"""Representations evaluated by M4.3 using existing token/grammar/skill tools."""
from __future__ import annotations

import re
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import torch

from seedcode.datasets.tokenizer import CharTokenizer
from seedcode.evaluation.restricted_python import parse_function, run_function
from seedcode.experiments.adaptive_graph.m43.benchmark import (
    M43Task, parse_sequence_values, reference_sequence_reasoning, sequence_action_ir,
)
from seedcode.experiments.adaptive_graph.m41.runner import greedy_answer
from seedcode.neural_graph.budgets import forward_flops_proxy
from seedcode.training.composition_grammar import (
    ActionTokenizer, Grammar, actions, decode,
)
from seedcode.training.hierarchy_plan import (
    HierarchyTokenizer, Plan, _postorder, plan_decode,
)
from seedcode.training.structured_ir import parse_ir

FIXED_ALPHABET = (
    "TASK ALPHABET: 0123456789+-*/()=,:; abcdefghijklmnopqrstuvwxyz "
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ | dneg"
)


class _TokenizerWithSize:
    def __init__(self, tokenizer):
        self._tokenizer = tokenizer

    @property
    def vocab_size(self):
        return len(self._tokenizer.vocab)

    def __getattr__(self, name):
        return getattr(self._tokenizer, name)


def _answer_template(task: M43Task) -> str:
    return task.answer


def char_tokenizer(corpus: str) -> CharTokenizer:
    return CharTokenizer.from_text(corpus + "\n" + FIXED_ALPHABET)


def action_prompt(task: M43Task) -> str:
    values = " ".join(str(v) for v in parse_sequence_values(task.prompt))
    return f"# SEQ: {values} -> NEXT\ndef solve(x):\n"


@dataclass
class M43Encoded:
    task: M43Task
    x: torch.Tensor
    y: torch.Tensor
    prompt: str
    target: str
    answer_start: int


def _pad_ids(ids: list[int], pad: int, length: int) -> list[int]:
    return ids + [pad] * (length - len(ids))


def encode_text_pair(tokenizer: CharTokenizer, task: M43Task, prompt: str,
                     target: str, context_length: int) -> M43Encoded:
    prompt_ids = tokenizer.encode(prompt)
    target_ids = tokenizer.encode(target + "\n")
    if tokenizer.unk_id in prompt_ids or tokenizer.unk_id in target_ids:
        raise ValueError(f"Unknown token in text task {task.id}")
    ids = prompt_ids + target_ids
    if len(ids) - 1 > context_length:
        raise ValueError(f"Task exceeds context length: {task.id}")
    x = _pad_ids(ids[:-1], tokenizer.unk_id, context_length)
    y = [-100] * (len(prompt_ids) - 1) + ids[len(prompt_ids):]
    y = y + [-100] * (context_length - len(y))
    return M43Encoded(task=task, x=torch.tensor(x, dtype=torch.long),
                      y=torch.tensor(y, dtype=torch.long),
                      prompt=prompt, target=target, answer_start=len(prompt_ids))


def encode_action_pair(tokenizer, task: M43Task, prompt: str, target: str,
                       context_length: int) -> M43Encoded:
    prompt_ids = [tokenizer.bos] + tokenizer.encode(prompt)
    target_ids = tokenizer.encode(target) + [tokenizer.eos]
    if tokenizer.unk in prompt_ids or tokenizer.unk in target_ids:
        raise ValueError(f"Unknown token in action task {task.id}")
    ids = prompt_ids + target_ids
    if len(ids) - 1 > context_length:
        raise ValueError(f"Task exceeds context length: {task.id}")
    x = _pad_ids(ids[:-1], tokenizer.pad, context_length)
    y = [-100] * (len(prompt_ids) - 1) + ids[len(prompt_ids):]
    y = y + [-100] * (context_length - len(y))
    return M43Encoded(task=task, x=torch.tensor(x, dtype=torch.long),
                      y=torch.tensor(y, dtype=torch.long),
                      prompt=prompt, target=target, answer_start=len(prompt_ids))


def _cost_stats() -> dict[str, Any]:
    return {"generated_tokens": 0, "processed_tokens": 0,
            "context_pair_units": 0, "forward_calls": 0}


def _add_forward_stats(stats: dict[str, Any], model, context: torch.Tensor) -> None:
    batch, length = int(context.shape[0]), int(context.shape[1])
    stats["processed_tokens"] += int(context.numel())
    stats["context_pair_units"] += batch * length * length
    stats["forward_calls"] += 1


def _completion_cost(stats: dict[str, Any], model, start: float) -> dict[str, Any]:
    return {
        **stats,
        "estimated_flops": forward_flops_proxy(
            model, stats["processed_tokens"], stats["context_pair_units"]),
        "wall_seconds": time.perf_counter() - start,
    }


def _execute_generated(prompt: str, decoded: dict[str, Any]) -> tuple[str | None, str]:
    if decoded.get("status") != "compiled" or not decoded.get("body"):
        return None, str(decoded.get("status", "invalid"))
    try:
        fn = parse_function(prompt + decoded["body"], "solve", ("x",))
        result = run_function(fn, (0,))
        return str(result), "executed"
    except Exception as exc:  # diagnostic isolation, not answer repair
        return None, f"execution_error:{type(exc).__name__}"


class SequenceView:
    """Base view; subclasses customize prompt/target and decoding."""

    name = "base"
    action_based = False
    tokenizer_mode = "text"

    def __init__(self, corpus: str):
        self.tokenizer = char_tokenizer(corpus) if self.tokenizer_mode == "text" else None
        self.tokenizer_sha256 = ""

    def prompt(self, task: M43Task) -> str:
        return task.prompt

    def target(self, task: M43Task) -> str:
        return task.answer

    def encode_examples(self, tasks: list[M43Task], context_length: int) -> list[M43Encoded]:
        return [encode_text_pair(self.tokenizer, task, self.prompt(task),
                                 self.target(task), context_length) for task in tasks]

    def decode_target(self, task: M43Task, generated: str | None) -> tuple[str | None, str]:
        if generated is None:
            return None, "empty"
        return generated.strip(), "direct_parse"

    def neural_exact(self, task: M43Task, generated: str | None, target: str) -> bool:
        return generated is not None and generated.strip() == target.strip()

    def generate(self, model, example: M43Encoded, max_tokens: int):
        generated, stats = greedy_answer(model, self.tokenizer, example.prompt, max_tokens)
        return generated, stats

    def evaluate(self, model, examples: list[M43Encoded], max_tokens: int) -> dict[str, Any]:
        model.eval()
        start = time.perf_counter()
        stats = _cost_stats()
        correct = neural_correct = 0
        by_regime = defaultdict(lambda: {"correct": 0, "total": 0})
        categories = defaultdict(int)
        failures = []
        for example in examples:
            task = example.task
            generated, call_stats = self.generate(model, example, max_tokens)
            for key in stats:
                stats[key] += call_stats[key]
            predicted, mode = self.decode_target(task, generated)
            is_correct = predicted == task.answer
            exact = self.neural_exact(task, generated, example.target)
            bucket = by_regime[task.regime]
            bucket["total"] += 1
            if is_correct:
                correct += 1
                bucket["correct"] += 1
                categories["correct"] += 1
            else:
                categories["wrong_value"] += 1
                if len(failures) < 6:
                    failures.append({"id": task.id, "regime": task.regime,
                                     "prompt": example.prompt,
                                     "expected": task.answer,
                                     "neural_exact": exact,
                                     "generated": generated,
                                     "tool_mode": mode})
            neural_correct += int(exact)
        total = len(examples)
        return {
            "accuracy": correct / total if total else 0.0,
            "neural_only_exact": neural_correct / total if total else 0.0,
            "tool_assisted_accuracy": correct / total if total else 0.0,
            "tool_use": "none_direct_parse" if mode == "direct_parse" else mode,
            "correct": correct, "neural_exact_count": neural_correct, "total": total,
            "by_regime": dict(by_regime),
            "categories": dict(categories),
            "failure_examples": failures,
            "max_tokens": max_tokens,
            "generated_tokens": stats["generated_tokens"],
            "processed_tokens": stats["processed_tokens"],
            "context_pair_units": stats["context_pair_units"],
            "forward_calls": stats["forward_calls"],
            "estimated_flops": forward_flops_proxy(
                model, stats["processed_tokens"], stats["context_pair_units"]),
            "wall_seconds": time.perf_counter() - start,
        }


class DirectAnswerView(SequenceView):
    name = "A_direct_answer"


class ReasoningView(SequenceView):
    name = "B_supervised_reasoning"

    def target(self, task: M43Task) -> str:
        return reference_sequence_reasoning(task)

    def decode_target(self, task: M43Task, generated: str | None) -> tuple[str | None, str]:
        if generated is None:
            return None, "empty"
        match = re.search(r"ANSWER=(-?[0-9]+)", generated)
        if not match:
            return None, "missing_answer_field"
        return match.group(1), "parse_answer_field"


def _number_tokens(value: int) -> str:
    return " ".join(f"d{ch}" if ch.isdigit() else "neg" for ch in str(value))


def _parse_number_tokens(text: str) -> str | None:
    compact = text.strip().replace(" ", "")
    compact = compact.replace("d", "").replace("neg", "-")
    return compact if re.fullmatch(r"-?[0-9]+", compact) else None


class DigitTokenNumericView(SequenceView):
    name = "numeric_digit"

    def prompt(self, task: M43Task) -> str:
        values = parse_sequence_values(task.prompt)
        return "SEQ: " + " | ".join(_number_tokens(v) for v in values) + " -> NEXT: "

    def target(self, task: M43Task) -> str:
        return _number_tokens(int(task.answer))

    def decode_target(self, task, generated):
        if generated is None:
            return None, "empty"
        return _parse_number_tokens(generated), "parse_digit_tokens"


def _place_tokens(value: int) -> str:
    sign = "neg" if value < 0 else ""
    digits = str(abs(value)).zfill(3)
    return sign + "".join(f"{label}{digit}" for label, digit in zip("htu", digits))


def _parse_place_tokens(text: str) -> str | None:
    compact = text.strip().replace(" ", "")
    negative = compact.startswith("neg")
    compact = compact[3:] if negative else compact
    match = re.fullmatch(r"h([0-9])t([0-9])u([0-9])", compact)
    if not match:
        return None
    value = int("".join(match.groups()))
    return str(-value if negative else value)


class PlaceValueNumericView(SequenceView):
    name = "numeric_place_value"

    def prompt(self, task: M43Task) -> str:
        values = parse_sequence_values(task.prompt)
        return "SEQ: " + " | ".join(_place_tokens(v) for v in values) + " -> NEXT: "

    def target(self, task: M43Task) -> str:
        return _place_tokens(int(task.answer))

    def decode_target(self, task, generated):
        if generated is None:
            return None, "empty"
        return _parse_place_tokens(generated), "parse_place_value"


class ActionGrammarView(SequenceView):
    name = "C_v3_structured_actions"
    action_based = True
    tokenizer_mode = "action"

    def __init__(self, corpus: str = ""):
        super().__init__(corpus)
        self.tokenizer = _TokenizerWithSize(ActionTokenizer())

    def prompt(self, task: M43Task) -> str:
        return action_prompt(task)

    def target(self, task: M43Task) -> str:
        seq = actions(parse_ir(sequence_action_ir(task)))
        return "".join(f"@{a};" for a in seq)

    def encode_examples(self, tasks, context_length):
        return [encode_action_pair(self.tokenizer, task, self.prompt(task),
                                   self.target(task), context_length) for task in tasks]

    def generate(self, model, example, max_tokens):
        tok = self.tokenizer
        model.eval()
        stats = _cost_stats()
        ids = [tok.bos] + tok.encode(example.prompt)
        try:
            from seedcode.training.structured_ir import source_slots
            params, nums = source_slots(example.prompt)
        except Exception:
            return None, stats
        if tok.unk in ids or len(ids) >= model.config.context_length:
            return None, stats
        grammar = Grammar(len(params), len(nums))
        x = torch.tensor([ids], device=next(model.parameters()).device)
        out: list[int] = []
        for _ in range(max_tokens):
            if x.size(1) > model.config.context_length:
                return tok.decode(out), stats
            context = x[:, -model.config.context_length:]
            _add_forward_stats(stats, model, context)
            logits, _ = model(context)
            stats["generated_tokens"] += 1
            if grammar.stack:
                allowed = [tok.ids[f"@{a};"] for a in grammar.allowed()]
                token = allowed[int(logits[0, -1, allowed].argmax().item())]
            else:
                token = tok.eos
            if token == tok.eos:
                return tok.decode(out), stats
            piece = tok.decode([token])
            if not grammar.stack:
                return tok.decode(out), stats
            grammar.push(piece[1:-1])
            out.append(token)
            x = torch.cat((x, torch.tensor([[token]], device=x.device)), dim=1)
        return tok.decode(out), stats

    def _decoded(self, example, generated):
        if generated is None:
            return {"status": "empty"}
        return decode(example.prompt, generated, "eos")

    def decode_target(self, task, generated):
        return None, "action_requires_prompt"

    def neural_exact(self, task, generated, target):
        return generated is not None and generated.strip() == target.strip()

    def evaluate(self, model, examples, max_tokens):
        return _evaluate_action_like(self, model, examples, max_tokens)


class V4PlanView(ActionGrammarView):
    name = "D_v4_plan_skill_selection"

    def __init__(self, corpus: str = ""):
        SequenceView.__init__(self, corpus)
        self.tokenizer = _TokenizerWithSize(HierarchyTokenizer())

    def target(self, task: M43Task) -> str:
        seq = _postorder(parse_ir(sequence_action_ir(task)))
        plan = Plan(1, len(parse_sequence_values(task.prompt)))
        for action in seq:
            plan.push(action)
        plan.expression()
        return "@plan;" + "".join(f"@{a};" for a in seq)

    def generate(self, model, example, max_tokens):
        tok = self.tokenizer
        model.eval()
        stats = _cost_stats()
        ids = [tok.bos] + tok.encode(example.prompt)
        try:
            from seedcode.training.structured_ir import source_slots
            params, nums = source_slots(example.prompt)
        except Exception:
            return None, stats
        if tok.unk in ids or len(ids) >= model.config.context_length:
            return None, stats
        x = torch.tensor([ids], device=next(model.parameters()).device)
        state = None
        out: list[int] = []
        for _ in range(max_tokens):
            if x.size(1) > model.config.context_length:
                return tok.decode(out), stats
            context = x[:, -model.config.context_length:]
            _add_forward_stats(stats, model, context)
            logits, _ = model(context)
            stats["generated_tokens"] += 1
            if state is None:
                allowed = [tok.ids[f"@{a};"] for a in ("plan", "tree")]
            else:
                allowed = [tok.ids[f"@{a};"] for a in state.allowed()]
                if ((isinstance(state, Plan) and len(state.stack) == 1)
                        or (isinstance(state, Grammar) and not state.stack)):
                    allowed.append(tok.eos)
            if not allowed:
                return tok.decode(out), stats
            token = allowed[int(logits[0, -1, allowed].argmax().item())]
            if token == tok.eos:
                return tok.decode(out), stats
            action = tok.vocab[token][1:-1]
            if state is None:
                state = (Plan(len(params), len(nums)) if action == "plan"
                         else Grammar(len(params), len(nums)))
            else:
                state.push(action)
            out.append(token)
            x = torch.cat((x, torch.tensor([[token]], device=x.device)), dim=1)
        return tok.decode(out), stats

    def _decoded(self, example, generated):
        if generated is None:
            return {"status": "empty"}
        return plan_decode(example.prompt, generated, "eos")


def _evaluate_action_like(view: SequenceView, model, examples, max_tokens):
    model.eval()
    start = time.perf_counter()
    stats = _cost_stats()
    correct = neural_correct = 0
    by_regime = defaultdict(lambda: {"correct": 0, "total": 0})
    categories = defaultdict(int)
    failures = []
    for example in examples:
        task = example.task
        generated, call_stats = view.generate(model, example, max_tokens)
        for key in stats:
            stats[key] += call_stats[key]
        decoded = view._decoded(example, generated)
        predicted, mode = _execute_generated(example.prompt, decoded)
        is_correct = predicted == task.answer
        exact = view.neural_exact(task, generated, example.target)
        bucket = by_regime[task.regime]
        bucket["total"] += 1
        if is_correct:
            correct += 1
            bucket["correct"] += 1
            categories["correct"] += 1
        else:
            categories["wrong_value"] += 1
            if len(failures) < 6:
                failures.append({"id": task.id, "regime": task.regime,
                                 "prompt": example.prompt, "expected": task.answer,
                                 "neural_exact": exact, "generated": generated,
                                 "tool_mode": mode})
        neural_correct += int(exact)
    total = len(examples)
    return {
        "accuracy": correct / total if total else 0.0,
        "neural_only_exact": neural_correct / total if total else 0.0,
        "tool_assisted_accuracy": correct / total if total else 0.0,
        "tool_use": "deterministic_ir_executor",
        "correct": correct, "neural_exact_count": neural_correct, "total": total,
        "by_regime": dict(by_regime),
        "categories": dict(categories),
        "failure_examples": failures,
        "max_tokens": max_tokens,
        "generated_tokens": stats["generated_tokens"],
        "processed_tokens": stats["processed_tokens"],
        "context_pair_units": stats["context_pair_units"],
        "forward_calls": stats["forward_calls"],
        "estimated_flops": forward_flops_proxy(
            model, stats["processed_tokens"], stats["context_pair_units"]),
        "wall_seconds": time.perf_counter() - start,
    }


VIEWS = {
    "A_direct_answer": DirectAnswerView,
    "B_supervised_reasoning": ReasoningView,
    "C_v3_structured_actions": ActionGrammarView,
    "D_v4_plan_skill_selection": V4PlanView,
    "numeric_char": DirectAnswerView,
    "numeric_digit": DigitTokenNumericView,
    "numeric_place_value": PlaceValueNumericView,
}
