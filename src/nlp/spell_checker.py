
"""Conservative dictionary-based spelling suggestions."""

import re
import string

from collections import Counter
from functools import lru_cache
from pathlib import Path


PROTECTED_TERMS = frozenset({
    "nlp",
    "llm",
    "llms",
    "api",
    "apis",
    "flask",
    "python",
    "spacy",
    "errant",
    "pytorch",
    "transformer",
    "transformers",
    "qwen",
    "tokenizer",
    "tokenization",
    "pretrained",
    "dataset",
    "datasets",
    "frontend",
    "backend",
    "json",
    "csv",
})


@lru_cache(maxsize=2)
def load_dictionary(path: str) -> Counter:
    """Load word frequencies from a local text corpus."""
    dictionary_path = Path(path)

    if not dictionary_path.is_file():
        raise FileNotFoundError(
            f"Dictionary not found: {dictionary_path}"
        )

    text = dictionary_path.read_text(encoding="utf-8")
    frequencies = Counter(re.findall(r"[a-z]+", text.lower()))

    if not frequencies:
        raise ValueError("Dictionary contains no valid words.")

    return frequencies


def edit_distance_1(word: str) -> set[str]:
    """Generate candidates one character edit away."""
    letters = string.ascii_lowercase

    splits = [
        (word[:index], word[index:])
        for index in range(len(word) + 1)
    ]

    deletes = [
        left + right[1:]
        for left, right in splits
        if right
    ]

    transposes = [
        left + right[1] + right[0] + right[2:]
        for left, right in splits
        if len(right) > 1
    ]

    replaces = [
        left + letter + right[1:]
        for left, right in splits
        if right
        for letter in letters
    ]

    inserts = [
        left + letter + right
        for left, right in splits
        for letter in letters
    ]

    return set(
        deletes + transposes + replaces + inserts
    ) - {word}


class SpellChecker:
    """Generate conservative spelling suggestions."""

    def __init__(
        self,
        dictionary_path: str,
        protected_terms=None,
        min_frequency: int = 5,
        confidence_ratio: float = 3.0,
    ):
        if min_frequency < 1:
            raise ValueError("min_frequency must be positive.")

        if confidence_ratio < 1:
            raise ValueError("confidence_ratio must be at least 1.")

        self.dictionary = load_dictionary(
            str(Path(dictionary_path).resolve())
        )

        self.protected_terms = (
            PROTECTED_TERMS
            | frozenset(
                term.lower()
                for term in (protected_terms or [])
            )
        )

        self.min_frequency = min_frequency
        self.confidence_ratio = confidence_ratio

    def is_protected(self, word: str) -> bool:
        """Protect short words, names and technical terms."""
        return (
            len(word) < 4
            or len(word) > 40
            or not word.isascii()
            or not word.isalpha()
            or not word.islower()
            or word.lower() in self.protected_terms
        )

    def suggest_word(self, word: str) -> str:
        """Return a high-confidence candidate or original word."""
        if self.is_protected(word):
            return word

        if word in self.dictionary:
            return word

        candidates = [
            candidate
            for candidate in edit_distance_1(word)
            if self.dictionary.get(candidate, 0)
            >= self.min_frequency
        ]

        if not candidates:
            return word

        ranked = sorted(
            candidates,
            key=lambda candidate: (
                -self.dictionary[candidate],
                candidate,
            ),
        )

        best = ranked[0]

        if len(ranked) > 1:
            second = ranked[1]

            ratio = (
                self.dictionary[best]
                / self.dictionary[second]
            )

            if ratio < self.confidence_ratio:
                return word

        return best

    def suggest(self, text: str) -> list[dict]:
        """Identify potential spelling edits without applying them."""
        if not isinstance(text, str):
            raise TypeError("Input must be a string.")

        suggestions = []

        # Protect compound tokens, URLs, emails and identifiers.
        for token in re.finditer(r"\S+", text):
            match = re.fullmatch(
                r'["“(\[]*([a-zA-Z]+)[.,!?;:")\]”]*',
                token.group(),
            )

            if match is None:
                continue

            original = match.group(1)
            replacement = self.suggest_word(original)

            if replacement == original:
                continue

            start = token.start() + match.start(1)
            end = token.start() + match.end(1)

            suggestions.append({
                "incorrect": original,
                "replacement": replacement,
                "start": start,
                "end": end,
                "category": "Spelling",
                "candidate_frequency": self.dictionary[
                    replacement
                ],
            })

        return suggestions
