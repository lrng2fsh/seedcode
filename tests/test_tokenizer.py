"""Tests for the tokenizer."""
import tempfile
from pathlib import Path
from seedcode.datasets.tokenizer import CharTokenizer


def test_default_tokenizer():
    tok = CharTokenizer()
    assert tok.vocab_size > 0
    encoded = tok.encode("hello")
    decoded = tok.decode(encoded)
    assert decoded == "hello"


def test_from_text():
    tok = CharTokenizer.from_text("abcdef")
    assert tok.vocab_size == 7  # 6 chars + UNK
    encoded = tok.encode("abc")
    decoded = tok.decode(encoded)
    assert decoded == "abc"


def test_unknown_char():
    tok = CharTokenizer.from_text("abc")
    encoded = tok.encode("xyz")
    # All should map to UNK
    assert all(i == tok.unk_id for i in encoded)


def test_save_load():
    tok = CharTokenizer.from_text("def foo():\n    pass")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tok.json"
        tok.save(path)
        loaded = CharTokenizer.load(path)
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.encode("def") == tok.encode("def")
