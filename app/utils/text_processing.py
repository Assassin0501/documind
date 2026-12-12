"""
DocuMind — Text Processing Utilities
======================================
Helper functions for text cleaning, tokenization,
and sentence splitting used across the pipeline.
"""

from __future__ import annotations

import re
import unicodedata
from typing import List


# ---------------------------------------------------------------------------
# Text Cleaning
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """
    Normalize and clean extracted text.

    - Strips leading/trailing whitespace
    - Normalizes Unicode (NFC)
    - Removes control characters (except newlines, tabs)
    - Collapses multiple blank lines into two newlines
    - Collapses multiple spaces into single space (per line)
    """
    if not text:
        return ""

    # Unicode normalization
    text = unicodedata.normalize("NFC", text)

    # Remove control characters except \n, \r, \t
    text = re.sub(r"[^\S \n\r\t]", " ", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", text)

    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Collapse excessive blank lines (3+ → 2)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Collapse multiple spaces within lines
    lines = text.split("\n")
    lines = [re.sub(r" {2,}", " ", line.strip()) for line in lines]
    text = "\n".join(lines)

    return text.strip()


# ---------------------------------------------------------------------------
# Token Counting
# ---------------------------------------------------------------------------
def count_tokens(text: str) -> int:
    """
    Approximate token count using whitespace + punctuation splitting.

    This is a fast heuristic (~1.3 words per token on average for English).
    For exact counts, use tiktoken — but this avoids the import overhead
    for chunking where approximate counts are sufficient.
    """
    if not text:
        return 0
    # Split on whitespace and punctuation boundaries
    tokens = re.findall(r"\b\w+\b|[^\w\s]", text)
    return len(tokens)


def count_tokens_tiktoken(text: str, model: str = "gpt-4") -> int:
    """
    Exact token count using tiktoken.

    Falls back to approximate count if tiktoken is unavailable.
    Uses GPT-4 tokenizer as a reasonable proxy (Gemini doesn't
    publish its tokenizer, but token counts are similar).
    """
    try:
        import tiktoken
        enc = tiktoken.encoding_for_model(model)
        return len(enc.encode(text))
    except (ImportError, KeyError):
        return count_tokens(text)


# ---------------------------------------------------------------------------
# Sentence Splitting
# ---------------------------------------------------------------------------
def split_into_sentences(text: str) -> List[str]:
    """
    Split text into sentences using boundary detection.

    Handles:
    - Standard sentence endings (. ! ?)
    - Abbreviations (Dr., Mr., Mrs., etc.) — avoids splitting after them
    - Decimal numbers (3.14)
    - Ellipsis (...)

    Uses a forward-scanning approach (compatible with Python 3.14+
    which enforces fixed-width lookbehinds).
    """
    if not text:
        return []

    text = text.strip()

    # Common abbreviations that shouldn't end a sentence
    ABBREVIATIONS = frozenset({
        "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st",
        "inc", "ltd", "corp", "vs", "etc", "al", "fig",
        "vol", "dept", "est", "approx", "no", "nos",
    })

    # Find candidate split points: period/!/?  followed by whitespace + uppercase
    sentences: List[str] = []
    current_start = 0

    for match in re.finditer(r"[.!?]\s+(?=[A-Z\"'\(])", text):
        split_pos = match.start()  # position of the punctuation mark

        # Check if the word before the punctuation is an abbreviation
        preceding = text[:split_pos + 1]  # include the punctuation
        # Extract the last word before punctuation
        word_match = re.search(r"(\b[A-Za-z]+)\.$", preceding)

        if word_match and word_match.group(1).lower() in ABBREVIATIONS:
            # This is an abbreviation — don't split here
            continue

        # Check for decimal numbers (e.g., "3.14")
        if text[split_pos] == ".":
            decimal_match = re.search(r"\d\.$", preceding)
            if decimal_match and split_pos + 1 < len(text) and text[split_pos + 1:split_pos + 2].isdigit():
                continue

        # Valid split point — take everything up to and including whitespace
        end_of_whitespace = match.end()
        sentence = text[current_start:end_of_whitespace].strip()
        if sentence:
            sentences.append(sentence)
        current_start = end_of_whitespace

    # Add the remaining text
    remaining = text[current_start:].strip()
    if remaining:
        sentences.append(remaining)

    return sentences


# ---------------------------------------------------------------------------
# Text Statistics
# ---------------------------------------------------------------------------
def get_text_stats(text: str) -> dict:
    """Return basic statistics about a text string."""
    words = text.split()
    sentences = split_into_sentences(text)
    return {
        "characters": len(text),
        "words": len(words),
        "sentences": len(sentences),
        "tokens_approx": count_tokens(text),
        "paragraphs": len([p for p in text.split("\n\n") if p.strip()]),
    }
