
"""Text preprocessing utilities for grammar error correction."""

import re

import spacy


def preprocess_text(text: str) -> str:
    """
    Normalize whitespace while preserving grammatical information.

    Adapted from the Grammar Correction NN webinar (Nov 2026).
    Lowercasing and special-character removal are intentionally
    excluded to preserve capitalization, punctuation and meaning.
    """
    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_sentences(
    text: str,
    nlp: spacy.language.Language,
) -> list[str]:
    """Split input text into sentences using spaCy."""
    text = preprocess_text(text)

    if not text:
        return []

    doc = nlp(text)

    return [
        sentence.text.strip()
        for sentence in doc.sents
        if sentence.text.strip()
    ]
