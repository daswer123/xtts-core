"""Text normalization, sentence splitting, and XTTS v2 language utilities."""

from __future__ import annotations

import re

SUPPORTED_LANGUAGES: dict[str, str] = {
    "ar": "Arabic",
    "pt": "Brazilian Portuguese",
    "zh-cn": "Chinese",
    "cs": "Czech",
    "nl": "Dutch",
    "en": "English",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pl": "Polish",
    "ru": "Russian",
    "es": "Spanish",
    "tr": "Turkish",
    "ja": "Japanese",
    "ko": "Korean",
    "hu": "Hungarian",
    "hi": "Hindi",
}

LANGUAGE_ALIASES: dict[str, str] = {
    "zh": "zh-cn",
    "zh_cn": "zh-cn",
    "zh-hans": "zh-cn",
    "pt-br": "pt",
    "pt_br": "pt",
}

_CJK_LANGUAGES = frozenset({"zh-cn", "ja", "ko"})

# Common abbreviations that should not trigger sentence breaks.
_ABBREVIATIONS = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "sr",
        "jr",
        "st",
        "vs",
        "etc",
        "e.g",
        "i.e",
        "fig",
        "no",
        "vol",
        "inc",
        "ltd",
        "co",
        "т.е",
        "т.д",
        "т.п",
        "т.к",
        "др",
        "пр",
        "г",
        "гг",
        "ул",
        "д",
        "стр",
        "рис",
        "см",
        "им",
    }
)

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_LINEBREAKS_RE = re.compile(r"[\r\n]+")
_WHITESPACE_RE = re.compile(r"[ \t\u00a0]+")
_MARKDOWN_AST_RE = re.compile(r"\*+")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[,;:\u3001\uff0c\uff1b\uff1a—])\s*")


def normalize_language(language: str) -> str:
    """Normalize language code (case-insensitive + common aliases) and validate support."""
    code = str(language or "").strip().lower().replace("_", "-")
    if code in LANGUAGE_ALIASES:
        code = LANGUAGE_ALIASES[code]
    if code not in SUPPORTED_LANGUAGES:
        supported = ", ".join(sorted(SUPPORTED_LANGUAGES))
        raise ValueError(f"Unsupported XTTS language {language!r}. Supported: {supported}")
    return code


def clean_text(text: str) -> str:
    """Clean text for XTTS synthesis while preserving natural punctuation.

    Removes control characters, markdown asterisks, and stray line breaks without
    stripping or mutating quotes, dashes, ellipses, commas, or sentence terminators.
    """
    if not text:
        return ""
    cleaned = _CONTROL_CHARS_RE.sub("", str(text))
    cleaned = _MARKDOWN_AST_RE.sub("", cleaned)
    cleaned = _LINEBREAKS_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned)
    return cleaned.strip()


def _is_abbreviation_at(text: str, dot_index: int) -> bool:
    """Return True if the period at ``dot_index`` belongs to an abbreviation or decimal."""
    # Decimal numbers like 3.14
    if (
        dot_index > 0
        and dot_index + 1 < len(text)
        and text[dot_index - 1].isdigit()
        and text[dot_index + 1].isdigit()
    ):
        return True

    # Scan backwards for token (letters + internal dots)
    start = dot_index
    while start > 0 and (text[start - 1].isalpha() or text[start - 1] == "."):
        start -= 1
    token = text[start:dot_index].lower().strip(".")
    if not token:
        return False
    if token in _ABBREVIATIONS:
        return True
    # Single-letter initials like "A. Einstein" or "И. Иванов"
    if len(token) == 1 and token.isalpha():
        return True
    return False


def _raw_sentence_split(text: str) -> list[str]:
    """Split text into sentences without discarding trailing punctuation or closing quotes."""
    sentences: list[str] = []
    closing_chars = frozenset('"\'»”’)]}')
    terminators = frozenset(".!?。！？…")

    start = 0
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch in terminators:
            # Handle ellipsis "..." as a single terminator sequence
            end = i
            while end + 1 < n and text[end + 1] in terminators:
                end += 1

            is_single_dot = ch == "." and end == i
            if is_single_dot and _is_abbreviation_at(text, i):
                i = end + 1
                continue

            # Include immediately following closing quotes/brackets
            while end + 1 < n and text[end + 1] in closing_chars:
                end += 1

            # Require either end-of-string, whitespace, or CJK terminator to split
            next_idx = end + 1
            is_cjk_term = ch in ("。", "！", "？")
            if next_idx >= n or text[next_idx].isspace() or is_cjk_term:
                segment = text[start : end + 1].strip()
                if segment:
                    sentences.append(segment)
                start = next_idx
                while start < n and text[start].isspace():
                    start += 1
                i = start
                continue

            i = end + 1
            continue
        i += 1

    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def _split_long_sentence(sentence: str, max_chars: int, *, is_cjk: bool) -> list[str]:
    """Split a sentence exceeding ``max_chars`` along clauses, words, or CJK characters."""
    if len(sentence) <= max_chars:
        return [sentence]

    parts = [p.strip() for p in _CLAUSE_SPLIT_RE.split(sentence) if p.strip()]
    if len(parts) > 1:
        merged: list[str] = []
        buf = ""
        sep = "" if is_cjk else " "
        for part in parts:
            candidate = f"{buf}{sep}{part}" if buf else part
            if len(candidate) <= max_chars:
                buf = candidate
            else:
                if buf:
                    merged.append(buf)
                if len(part) <= max_chars:
                    buf = part
                else:
                    merged.extend(_split_by_words_or_chars(part, max_chars, is_cjk=is_cjk))
                    buf = ""
        if buf:
            merged.append(buf)
        return merged

    return _split_by_words_or_chars(sentence, max_chars, is_cjk=is_cjk)


def _split_by_words_or_chars(text: str, max_chars: int, *, is_cjk: bool) -> list[str]:
    if len(text) <= max_chars:
        return [text]

    if is_cjk and " " not in text:
        return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]

    words = text.split()
    chunks: list[str] = []
    current = ""
    for word in words:
        if len(word) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(word[i : i + max_chars] for i in range(0, len(word), max_chars))
            continue
        candidate = f"{current} {word}" if current else word
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = word
    if current:
        chunks.append(current)
    return chunks


def split_sentences(
    text: str,
    language: str = "en",
    *,
    max_chars: int = 250,
    clean: bool = True,
) -> list[str]:
    """Split text into synthesis-friendly chunks while preserving punctuation.

    Args:
        text: Input text.
        language: XTTS language code (used for CJK handling).
        max_chars: Soft character limit per chunk (XTTS GPT works best <= 250 chars).
        clean: Whether to run :func:`clean_text` before splitting.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1")

    lang = normalize_language(language)
    prepared = clean_text(text) if clean else str(text or "").strip()
    if not prepared:
        return []

    is_cjk = lang in _CJK_LANGUAGES
    raw_sentences = _raw_sentence_split(prepared)
    result: list[str] = []
    for sentence in raw_sentences:
        result.extend(_split_long_sentence(sentence, max_chars=max_chars, is_cjk=is_cjk))
    return result
