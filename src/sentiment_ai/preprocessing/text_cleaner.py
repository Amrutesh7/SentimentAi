"""Deterministic text normalization shared by training and inference."""

from __future__ import annotations

import html
import re


_SCRIPT_STYLE_RE = re.compile(
    r"<(script|style)\b[^>]*>.*?</\1\s*>", re.IGNORECASE | re.DOTALL
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str, lowercase: bool = True) -> str:
    """Remove HTML and normalize whitespace while preserving negations.

    Punctuation and contractions are retained because they can carry sentiment
    and tokenization is handled separately by the vocabulary module.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    normalized = _SCRIPT_STYLE_RE.sub(" ", text)
    normalized = _HTML_TAG_RE.sub(" ", normalized)
    normalized = html.unescape(normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    return normalized.lower() if lowercase else normalized
