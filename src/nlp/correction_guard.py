
"""Meaning preservation and overcorrection safeguards."""

import re

from collections import Counter
from difflib import SequenceMatcher

from .error_classifier import get_annotator
from .spell_checker import PROTECTED_TERMS


NEGATION_TERMS = frozenset({
    "not",
    "n't",
    "never",
    "no",
    "neither",
    "nor",
    "nothing",
    "nobody",
    "nowhere",
    "none",
})

CONTENT_POS = frozenset({
    "NOUN",
    "PROPN",
    "VERB",
    "ADJ",
    "ADV",
})

SAFE_INFLECTION_CATEGORIES = frozenset({
    "R:VERB:SVA",
    "R:VERB:TENSE",
    "R:VERB:FORM",
    "R:VERB:INFL",
    "R:NOUN:NUM",
    "R:NOUN:INFL",
    "R:ADJ:FORM",
})

NUMBER_PATTERN = re.compile(
    r"\d+(?:[.,:/-]\d+)*"
)

IDENTIFIER_PATTERN = re.compile(
    r"https?://[^\s]+"
    r"|[\w.+-]+@[\w.-]+\.[a-zA-Z]+"
    r"|\b(?=[a-zA-Z0-9_]*\d)"
    r"(?=[a-zA-Z0-9_]*[a-zA-Z])"
    r"[a-zA-Z0-9_]+\b"
)

OUTPUT_PREFIX_PATTERN = re.compile(
    r"^\s*(?:corrected sentence|corrected text|"
    r"correction|sentence|explanation)\s*:",
    re.IGNORECASE,
)


class CorrectionGuard:
    """Validate proposed corrections before accepting them."""

    def __init__(
        self,
        max_edit_ratio: float = 0.45,
    ):
        if not 0 < max_edit_ratio <= 1:
            raise ValueError(
                "max_edit_ratio must be between 0 and 1."
            )

        self.max_edit_ratio = max_edit_ratio

    @staticmethod
    def _result(
        original,
        proposed,
        accepted,
        reason,
        edit_ratio=None,
    ):
        """Return a structured correction decision."""
        final_text = proposed if accepted else original

        return {
            "original": original,
            "proposed": proposed,
            "corrected": final_text,
            "accepted": accepted,
            "changed": final_text != original,
            "reason": reason,
            "edit_ratio": edit_ratio,
        }

    @staticmethod
    def _numbers(text):
        """Extract numeric values in their original order."""
        return NUMBER_PATTERN.findall(text)

    @staticmethod
    def _identifiers(text):
        """Extract URLs, emails and alphanumeric identifiers."""
        return Counter(
            value.rstrip(".,!?;")
            for value in IDENTIFIER_PATTERN.findall(text)
        )

    @staticmethod
    def _negations(doc):
        """Extract explicit negation markers."""
        return Counter(
            "not" if token.lower_ == "n't" else token.lower_
            for token in doc
            if token.lower_ in NEGATION_TERMS
        )

    @staticmethod
    def _protected_tokens(doc):
        """Extract proper nouns and protected terminology."""
        return Counter(
            token.text
            for token in doc
            if (
                token.pos_ == "PROPN"
                or (
                    token.is_alpha
                    and token.text.isupper()
                    and len(token.text) > 1
                )
                or token.lower_ in PROTECTED_TERMS
            )
        )

    @staticmethod
    def _content_words(doc):
        """Extract normalized lexical content."""
        return Counter(
            token.lemma_.lower()
            for token in doc
            if (
                token.pos_ in CONTENT_POS
                and not token.is_stop
                and not token.is_punct
                and not token.is_space
            )
        )

    @staticmethod
    def _edit_statistics(original_doc, corrected_doc):
        """Measure token-level changes."""
        original_tokens = [
            token.lower_
            for token in original_doc
            if not token.is_space
        ]

        corrected_tokens = [
            token.lower_
            for token in corrected_doc
            if not token.is_space
        ]

        matcher = SequenceMatcher(
            None,
            original_tokens,
            corrected_tokens,
            autojunk=False,
        )

        changed_tokens = sum(
            max(i2 - i1, j2 - j1)
            for tag, i1, i2, j1, j2 in matcher.get_opcodes()
            if tag != "equal"
        )

        denominator = max(
            len(original_tokens),
            len(corrected_tokens),
            1,
        )

        return changed_tokens, changed_tokens / denominator

    @staticmethod
    def _token_inventory(doc):
        """Return a case-insensitive token inventory."""
        return Counter(
            token.lower_
            for token in doc
            if not token.is_space
        )

    @staticmethod
    def _is_word_order_correction(
        original_doc,
        corrected_doc,
        edits,
    ):
        """Identify word-order edits preserving all tokens."""
        return (
            bool(edits)
            and all(edit.type == "R:WO" for edit in edits)
            and CorrectionGuard._token_inventory(original_doc)
            == CorrectionGuard._token_inventory(corrected_doc)
        )

    @staticmethod
    def _is_inflection_correction(edits):
        """Identify narrowly scoped grammatical form changes."""
        return (
            bool(edits)
            and all(
                edit.type in SAFE_INFLECTION_CATEGORIES
                for edit in edits
            )
        )
    
    def evaluate(
        self,
        original: str,
        proposed: str,
    ) -> dict:
        """Accept or reject a proposed grammar correction."""

        if not isinstance(original, str):
            raise TypeError("Original text must be a string.")

        if not isinstance(proposed, str):
            raise TypeError("Proposed text must be a string.")

        def decision(accepted, reason, edit_ratio=None):
            return self._result(
                original,
                proposed,
                accepted,
                reason,
                edit_ratio,
            )

        if not proposed.strip():
            return decision(False, "empty_output")

        if original == proposed:
            return decision(True, "unchanged", 0.0)

        if (
            OUTPUT_PREFIX_PATTERN.search(proposed)
            and not OUTPUT_PREFIX_PATTERN.search(original)
        ):
            return decision(False, "unexpected_output_format")

        if self._numbers(original) != self._numbers(proposed):
            return decision(False, "numeric_content_changed")

        if self._identifiers(original) != self._identifiers(proposed):
            return decision(False, "identifier_changed")

        annotator = get_annotator()

        original_doc = annotator.parse(
            original,
            tokenise=True,
        )

        corrected_doc = annotator.parse(
            proposed,
            tokenise=True,
        )

        if (
            self._negations(original_doc)
            != self._negations(corrected_doc)
        ):
            return decision(False, "negation_changed")

        protected = self._protected_tokens(original_doc)

        corrected_tokens = Counter(
            token.text for token in corrected_doc
        )

        if protected - corrected_tokens:
            return decision(False, "protected_token_changed")

        changed_tokens, edit_ratio = self._edit_statistics(
            original_doc,
            corrected_doc,
        )

        edits = annotator.annotate(
            original_doc,
            corrected_doc,
        )

        word_order_correction = self._is_word_order_correction(
            original_doc,
            corrected_doc,
            edits,
        )

        inflection_correction = self._is_inflection_correction(
            edits
        )

        # Allow recognized word-order corrections without
        # relaxing the global edit threshold.
        if (
            changed_tokens > 1
            and edit_ratio > self.max_edit_ratio
            and not word_order_correction
        ):
            return decision(
                False,
                "excessive_modification",
                round(edit_ratio, 4),
            )

        # Use ERRANT as additional grammatical evidence
        # when contextual POS tagging or lemmatization differs.
        if (
            self._content_words(original_doc)
            != self._content_words(corrected_doc)
            and not inflection_correction
            and not word_order_correction
        ):
            return decision(
                False,
                "lexical_content_changed",
                round(edit_ratio, 4),
            )

        if word_order_correction:
            return decision(
                True,
                "word_order_correction",
                round(edit_ratio, 4),
            )

        if inflection_correction:
            return decision(
                True,
                "grammatical_inflection",
                round(edit_ratio, 4),
            )

        return decision(
            True,
            "passed_safeguards",
            round(edit_ratio, 4),
        )