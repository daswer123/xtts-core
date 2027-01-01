"""Tests for xtts_core.text (clean_text, split_sentences, SUPPORTED_LANGUAGES)."""

from __future__ import annotations

import pytest

from xtts_core.text import SUPPORTED_LANGUAGES, clean_text, normalize_language, split_sentences


def test_supported_languages_and_aliases():
    assert len(SUPPORTED_LANGUAGES) == 17
    assert normalize_language("RU") == "ru"
    assert normalize_language("zh") == "zh-cn"
    assert normalize_language("pt_BR") == "pt"

    with pytest.raises(ValueError, match="Unsupported XTTS language"):
        normalize_language("xx")


def test_clean_text_preserves_punctuation():
    raw = '  *Hello*, "world"!  How—are you...\r\n«Хорошо», т.е. 3.14; ok?  '
    cleaned = clean_text(raw)
    assert cleaned == 'Hello, "world"! How—are you... «Хорошо», т.е. 3.14; ok?'


def test_split_sentences_keeps_abbreviations_decimals_and_punctuation():
    text = 'Dr. Smith paid 3.14 dollars. "Really?!" Yes... Wait for it.'
    chunks = split_sentences(text, language="en")
    assert chunks == [
        "Dr. Smith paid 3.14 dollars.",
        '"Really?!"',
        "Yes...",
        "Wait for it.",
    ]


def test_split_sentences_russian_and_cjk():
    ru_text = "Привет, мир! В т.е. 2026 году всё работает отлично. Правда?"
    assert split_sentences(ru_text, language="ru") == [
        "Привет, мир!",
        "В т.е. 2026 году всё работает отлично.",
        "Правда?",
    ]

    zh_text = "你好世界。这是第二句话！第三句？"
    assert split_sentences(zh_text, language="zh") == [
        "你好世界。",
        "这是第二句话！",
        "第三句？",
    ]


def test_split_sentences_respects_max_chars():
    long_sentence = "Alpha beta gamma, delta epsilon zeta, eta theta iota kappa lambda."
    chunks = split_sentences(long_sentence, language="en", max_chars=25)
    assert all(len(c) <= 25 for c in chunks)
    assert " ".join(chunks) == long_sentence
