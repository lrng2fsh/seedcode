"""Prompt-overlap integrity audits for teacher-guided experiments."""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from typing import Iterable


def normalize_prompt(prompt: str) -> str:
    """Case/space/punctuation-separator normalization for shortcut overlap checks."""
    lowered = prompt.lower().strip()
    return re.sub(r"\s+", " ", lowered)


def prompt_digest(prompt: str, *, normalized: bool = False) -> str:
    text = normalize_prompt(prompt) if normalized else prompt
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def audit_prompt_overlap(splits: dict[str, Iterable[str]]) -> dict:
    """Report exact and normalized prompt overlap across split pairs."""
    exact: dict[str, set[str]] = {}
    normalized: dict[str, set[str]] = {}
    for split, prompts in splits.items():
        exact[split] = {prompt for prompt in prompts}
        normalized[split] = {normalize_prompt(prompt) for prompt in prompts}
    pairs = []
    names = list(splits)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            exact_overlap = sorted(exact[left] & exact[right])
            normalized_overlap = sorted(normalized[left] & normalized[right])
            pairs.append({
                "left": left, "right": right,
                "exact_overlap_count": len(exact_overlap),
                "normalized_overlap_count": len(normalized_overlap),
                "exact_examples": exact_overlap[:5],
                "normalized_examples": normalized_overlap[:5],
            })
    return {
        "passed": all(p["exact_overlap_count"] == 0 and
                      p["normalized_overlap_count"] == 0 for p in pairs),
        "pairs": pairs,
        "counts": {split: len(prompts) for split, prompts in splits.items()},
    }


def exclude_overlapping_prompts(candidate_prompts: list[str],
                                forbidden_prompts: Iterable[str]) -> list[bool]:
    forbidden_exact = set(forbidden_prompts)
    forbidden_norm = {normalize_prompt(p) for p in forbidden_exact}
    return [p not in forbidden_exact and normalize_prompt(p) not in forbidden_norm
            for p in candidate_prompts]
