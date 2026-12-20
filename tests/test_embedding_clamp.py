# tests/test_embedding_clamp.py
"""Explicit input clamping: no silent tail loss, no over-limit requests."""
from memory_mcp.services.embedding import _clamp


def test_clamp_disabled():
    assert _clamp("abc", 0) == ("abc", False)


def test_clamp_short_untouched():
    assert _clamp("abc", 10) == ("abc", False)


def test_clamp_at_exact_limit_untouched():
    assert _clamp("abcde", 5) == ("abcde", False)


def test_clamp_word_boundary():
    out, cut = _clamp("alpha beta gamma delta", 12)
    assert cut is True
    assert out == "alpha beta"
    assert not out.endswith(" ")


def test_clamp_no_boundary_falls_back_to_hard_cut():
    out, cut = _clamp("x" * 50, 10)
    assert cut is True
    assert len(out) == 10
