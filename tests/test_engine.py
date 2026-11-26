"""Run:  python -m pytest -q   (works offline: uses fallback engine)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qa_engine import QAEngine, clean_text, validate_inputs
from evaluate import normalize, f1_score

PASSAGE = ("The Apollo 11 mission landed the first humans on the Moon on July 20, 1969. "
           "Neil Armstrong and Buzz Aldrin walked on the surface. "
           "Michael Collins orbited above in the command module.")

eng = QAEngine(force_fallback=True)


def test_empty_inputs():
    assert not eng.answer("", "Who?").answerable
    assert not eng.answer(PASSAGE, "").answerable
    assert not eng.answer("   ", "   ").answerable


def test_too_short_passage():
    assert validate_inputs("hi", "what?") is not None


def test_non_string_inputs():
    assert not eng.answer(None, 5).answerable


def test_answerable():
    r = eng.answer(PASSAGE, "Who orbited above in the command module?")
    assert r.answerable and "Collins" in r.answer
    assert 0.0 <= r.confidence <= 1.0


def test_unanswerable():
    r = eng.answer(PASSAGE, "What is the capital of France?")
    assert not r.answerable


def test_unicode_and_control_chars():
    r = eng.answer(PASSAGE + " \x00 Café résumé 日本語.", "Who walked on the surface?")
    assert r.answerable


def test_very_long_passage_truncated():
    r = eng.answer(PASSAGE + (" filler text." * 20000), "Who orbited above?")
    assert any("truncated" in w for w in r.warnings)


def test_offsets_valid():
    cleaned = clean_text(PASSAGE)
    r = eng.answer(PASSAGE, "Who orbited above in the command module?")
    assert cleaned[r.start:r.end] == r.answer


def test_metrics():
    assert normalize("The Moon!") == "moon"
    assert f1_score("Neil Armstrong", "Armstrong") > 0.6
    assert f1_score("cat", "dog") == 0.0
