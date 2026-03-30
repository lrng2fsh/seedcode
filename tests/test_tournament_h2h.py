"""Tests for head-to-head tournament evaluation."""
import torch
from seedcode.core.config import ModelConfig
from seedcode.models.transformer import TinyCodeModel
from seedcode.datasets.tokenizer import CharTokenizer
from seedcode.evaluation.tournament import head_to_head, _score_completion


def test_score_completion():
    score = _score_completion("def foo():\n    pass", "    pass")
    assert score > 0


def test_score_completion_empty():
    score = _score_completion("def foo():", "")
    assert score >= 0


def test_head_to_head():
    cfg = ModelConfig(vocab_size=50, context_length=32, hidden_size=16, num_layers=1, num_heads=1)
    model_a = TinyCodeModel(cfg)
    model_b = TinyCodeModel(cfg)
    tok = CharTokenizer.from_text("def foo():\n    pass\n")
    prompts = ["def ", "for "]
    result = head_to_head(model_a, model_b, tok, prompts, max_tokens=10)
    assert "a_win_rate" in result
    assert "b_win_rate" in result
    assert result["a_wins"] + result["b_wins"] + result["draws"] == len(prompts)
