"""Evaluation pipeline for code models."""
from __future__ import annotations

import ast
import math
import logging
from dataclasses import dataclass, field
from typing import Optional

import torch
from torch.utils.data import DataLoader

from seedcode.models.transformer import TinyCodeModel
from seedcode.datasets.tokenizer import CharTokenizer
from seedcode.core.config import EvalConfig

logger = logging.getLogger(__name__)


@dataclass
class EvalMetrics:
    """Evaluation results."""
    val_loss: float = 0.0
    perplexity: float = 0.0
    syntax_valid_rate: float = 0.0
    completion_score: float = 0.0
    num_samples: int = 0
    functional_score: float | None = None


class Evaluator:
    """Multi-metric evaluator for code models."""

    def __init__(
        self,
        model: TinyCodeModel,
        tokenizer: CharTokenizer,
        config: EvalConfig,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.device = device or torch.device("cpu")
        self.model.to(self.device)
        self.model.eval()
        self.examination = None

    @torch.no_grad()
    def compute_loss_and_perplexity(self, loader: DataLoader) -> tuple[float, float]:
        """Compute average loss and perplexity on a dataset."""
        total_loss, count = 0.0, 0
        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            _, loss = self.model(x, y)
            total_loss += loss.item() * x.size(0)
            count += x.size(0)
        if not count:
            raise ValueError("Cannot evaluate an empty validation dataset")
        avg_loss = total_loss / count
        perplexity = math.exp(min(avg_loss, 20))  # cap to avoid overflow
        return avg_loss, perplexity

    def check_syntax_validity(self, num_samples: int = 50) -> float:
        """Generate code samples and check Python syntax validity."""
        valid = 0
        for _ in range(num_samples):
            # Start with "def " as prompt
            prompt = self.tokenizer.encode("def ")
            prompt_t = torch.tensor([prompt], dtype=torch.long, device=self.device)
            output = self.model.generate(
                prompt_t,
                max_new_tokens=self.config.max_generation_length,
                temperature=0.8,
            )
            text = self.tokenizer.decode(output[0].tolist())
            if self._is_valid_python(text):
                valid += 1
        rate = valid / max(num_samples, 1)
        logger.info(f"Syntax validity: {valid}/{num_samples} = {rate:.2%}")
        return rate

    @staticmethod
    def _is_valid_python(code: str) -> bool:
        """Check if code parses as valid Python."""
        try:
            ast.parse(code)
            return True
        except SyntaxError:
            return False

    def compute_completion_score(self, snippets: list[str], prefix_ratio: float = 0.5) -> float:
        """Score model on completing code snippets.

        Takes the first `prefix_ratio` of each snippet as prompt,
        generates the rest, and measures character-level overlap.
        """
        if not snippets:
            return 0.0
        total_score = 0.0
        for snippet in snippets[: self.config.completion_samples]:
            split_point = int(len(snippet) * prefix_ratio)
            prefix = snippet[:split_point]
            expected = snippet[split_point:]
            if not prefix or not expected:
                continue

            prompt_ids = self.tokenizer.encode(prefix)
            prompt_t = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
            gen_len = min(len(expected), self.config.max_generation_length)
            output = self.model.generate(prompt_t, max_new_tokens=gen_len, temperature=0.5)
            generated = self.tokenizer.decode(output[0, len(prompt_ids):].tolist())

            # Character overlap score
            matches = sum(a == b for a, b in zip(generated, expected))
            score = matches / max(len(expected), 1)
            total_score += score

        avg = total_score / max(len(snippets[: self.config.completion_samples]), 1)
        logger.info(f"Completion score: {avg:.4f}")
        return avg

    def evaluate(
        self,
        val_loader: DataLoader,
        snippets: Optional[list[str]] = None,
        parent_exam: Optional[dict] = None,
    ) -> EvalMetrics:
        """Run full evaluation suite."""
        val_loss, perplexity = self.compute_loss_and_perplexity(val_loader)

        syntax_rate = 0.0
        if self.config.syntax_check_enabled:
            syntax_rate = self.check_syntax_validity(
                num_samples=min(self.config.completion_samples, 20)
            )

        completion = 0.0
        if snippets:
            completion = self.compute_completion_score(snippets)

        metrics = EvalMetrics(
            val_loss=val_loss,
            perplexity=perplexity,
            syntax_valid_rate=syntax_rate,
            completion_score=completion,
            num_samples=len(val_loader.dataset),
        )
        self.examination = None
        if self.config.execution_enabled:
            from seedcode.evaluation.examination import examine, model_generator
            ec = self.config
            self.examination = examine(
                model_generator(self.model, self.tokenizer, ec.exam_max_tokens),
                seed=ec.exam_seed, variants=ec.exam_variants, threshold=ec.exam_threshold,
                max_regression=ec.exam_max_regression, parent=parent_exam,
                protocol=f"greedy-v1:{ec.exam_max_tokens}",
            )
            metrics.functional_score = self.examination["pass_at_1"]
        logger.info(
            f"Eval: loss={val_loss:.4f} ppl={perplexity:.2f} "
            f"syntax={syntax_rate:.2%} completion={completion:.4f}"
        )
        return metrics
