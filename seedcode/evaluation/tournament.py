"""Head-to-head tournament evaluation between models."""
from __future__ import annotations

import ast
import logging
from typing import Optional

import torch

from seedcode.models.transformer import TinyCodeModel
from seedcode.datasets.tokenizer import CharTokenizer

logger = logging.getLogger(__name__)


@torch.no_grad()
def head_to_head(
    model_a: TinyCodeModel,
    model_b: TinyCodeModel,
    tokenizer: CharTokenizer,
    prompts: list[str],
    max_tokens: int = 64,
    device: Optional[torch.device] = None,
) -> dict[str, float]:
    """Run head-to-head comparison between two models.

    Both models generate completions for the same prompts.
    Scored on: length, syntax validity, and character diversity.

    Returns dict with win rates for each model and draw rate.
    """
    device = device or torch.device("cpu")
    model_a.to(device).eval()
    model_b.to(device).eval()

    a_wins, b_wins, draws = 0, 0, 0

    for prompt in prompts:
        ids = tokenizer.encode(prompt)
        prompt_t = torch.tensor([ids], dtype=torch.long, device=device)

        out_a = model_a.generate(prompt_t, max_new_tokens=max_tokens, temperature=0.7)
        out_b = model_b.generate(prompt_t, max_new_tokens=max_tokens, temperature=0.7)

        text_a = tokenizer.decode(out_a[0, len(ids):].tolist())
        text_b = tokenizer.decode(out_b[0, len(ids):].tolist())

        score_a = _score_completion(prompt + text_a, text_a)
        score_b = _score_completion(prompt + text_b, text_b)

        if score_a > score_b:
            a_wins += 1
        elif score_b > score_a:
            b_wins += 1
        else:
            draws += 1

    total = max(len(prompts), 1)
    result = {
        "a_win_rate": a_wins / total,
        "b_win_rate": b_wins / total,
        "draw_rate": draws / total,
        "a_wins": a_wins,
        "b_wins": b_wins,
        "draws": draws,
    }
    logger.info(f"H2H: A={a_wins} B={b_wins} draws={draws}")
    return result


def _score_completion(full_text: str, generated: str) -> float:
    """Score a single completion on multiple criteria."""
    score = 0.0

    # Length reward (longer non-empty output is better, up to a point)
    gen_len = len(generated.strip())
    score += min(gen_len / 50.0, 1.0) * 0.3

    # Syntax validity
    try:
        ast.parse(full_text)
        score += 0.4
    except SyntaxError:
        pass

    # Character diversity (penalize repetitive output)
    if gen_len > 0:
        unique_chars = len(set(generated))
        diversity = unique_chars / max(gen_len, 1)
        score += diversity * 0.3

    return score
