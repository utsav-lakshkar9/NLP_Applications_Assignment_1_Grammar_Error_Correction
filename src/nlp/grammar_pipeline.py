
"""Integrated grammar error detection and correction pipeline."""

from functools import lru_cache
from threading import RLock

from .correction_engine import GrammarCorrectionEngine
from .correction_guard import CorrectionGuard
from .error_classifier import classify_errors, get_annotator
from .preprocessing import preprocess_text, split_sentences
from .spell_checker import SpellChecker


ERROR_EXPLANATIONS = {
    "Subject-verb agreement": (
        "The verb form should agree with the subject "
        "in person and number."
    ),
    "Verb tense/aspect": (
        "The verb tense or aspect should match "
        "the temporal context of the sentence."
    ),
    "Verb form": (
        "The verb form should match the grammatical "
        "structure of the sentence."
    ),
    "Verb inflection": (
        "The verb ending or inflection requires correction."
    ),
    "Articles/determiners": (
        "The article or determiner should match "
        "the noun and its context."
    ),
    "Prepositions": (
        "The preposition should match the surrounding "
        "grammatical context."
    ),
    "Pronouns": (
        "The pronoun should match its grammatical "
        "role or antecedent."
    ),
    "Word order": (
        "The words should be arranged in a more "
        "grammatically appropriate order."
    ),
    "Noun number": (
        "The singular or plural noun form should "
        "match the sentence context."
    ),
    "Noun possessive": (
        "The possessive noun form requires correction."
    ),
    "Spelling": (
        "The word appears to contain a spelling error."
    ),
    "Punctuation": (
        "The punctuation requires adjustment."
    ),
    "Capitalization/orthography": (
        "Capitalization or written word formatting "
        "requires adjustment."
    ),
    "Adjective form": (
        "The adjective form should match its context."
    ),
    "Contraction": (
        "The contraction requires grammatical correction."
    ),
}


def generate_explanation(error: dict) -> str:
    """Generate a category-based correction explanation."""
    incorrect = error["incorrect"]
    replacement = error["replacement"]
    category = error["category"]

    explanation = ERROR_EXPLANATIONS.get(
        category,
        "The model suggests a grammatical adjustment.",
    )

    if not incorrect:
        action = f"Insert '{replacement}'."

    elif not replacement:
        action = f"Remove '{incorrect}'."

    else:
        action = (
            f"Replace '{incorrect}' with '{replacement}'."
        )

    return f"{action} {explanation}"


class GrammarCorrectionPipeline:
    """Coordinate the model, safeguards and error classifier."""

    def __init__(
        self,
        engine=None,
        enable_guard: bool = True,
        dictionary_path: str | None = None,
    ):
        self.engine = (
            engine
            if engine is not None
            else GrammarCorrectionEngine()
        )

        self.enable_guard = enable_guard

        self.guard = CorrectionGuard()

        self.annotator = get_annotator()

        self.spell_checker = (
            SpellChecker(dictionary_path)
            if dictionary_path is not None
            else None
        )

        self._lock = RLock()

    def _correct_sentence(self, sentence: str) -> dict:
        """Process an individual sentence."""

        proposed = self.engine.correct_sentence(sentence)

        if self.enable_guard:
            decision = self.guard.evaluate(
                sentence,
                proposed,
            )

        else:
            if not isinstance(proposed, str):
                raise TypeError(
                    "Model output must be a string."
                )

            if not proposed.strip():
                raise RuntimeError(
                    "Model generated an empty correction."
                )

            decision = {
                "original": sentence,
                "proposed": proposed,
                "corrected": proposed,
                "accepted": True,
                "changed": sentence != proposed,
                "reason": "guard_disabled",
                "edit_ratio": None,
            }

        corrected = decision["corrected"]

        errors = classify_errors(
            sentence,
            corrected,
        )

        for error in errors:
            error["explanation"] = generate_explanation(
                error
            )

        categories = list(dict.fromkeys(
            error["category"]
            for error in errors
        ))

        spelling_suggestions = (
            self.spell_checker.suggest(sentence)
            if self.spell_checker is not None
            else []
        )

        if not decision["accepted"]:
            status = "correction_rejected"

        elif corrected == sentence:
            status = "no_correction_suggested"

        elif not errors:
            status = "unclassified_change"

        else:
            status = "corrected"

        return {
            "original": sentence,
            "corrected": corrected,
            "has_error": bool(errors),
            "error_category": (
                "; ".join(categories)
                if categories
                else "No classified errors"
            ),
            "error_categories": categories,
            "error_count": len(errors),
            "errors": errors,
            "status": status,
            "changed": corrected != sentence,
            "spelling_suggestions": spelling_suggestions,
            "guard": {
                "enabled": self.enable_guard,
                "accepted": decision["accepted"],
                "reason": decision["reason"],
                "edit_ratio": decision["edit_ratio"],
                "proposed_correction": proposed,
            },
        }

    def correct_text(self, text: str) -> dict:
        """Correct one or more sentences and return JSON data."""

        if not isinstance(text, str):
            raise TypeError("Input text must be a string.")

        normalized_text = preprocess_text(text)

        if not normalized_text:
            raise ValueError("Input text cannot be empty.")

        with self._lock:
            sentences = split_sentences(
                normalized_text,
                self.annotator.nlp,
            )

            results = []

            for sentence_id, sentence in enumerate(
                sentences,
                start=1,
            ):
                result = self._correct_sentence(sentence)

                result["sentence_id"] = sentence_id

                results.append(result)

        return {
            "original_text": text,
            "normalized_text": normalized_text,
            "corrected_text": " ".join(
                result["corrected"]
                for result in results
            ),
            "model": getattr(
                self.engine,
                "model_name",
                type(self.engine).__name__,
            ),
            "configuration": {
                "guard_enabled": self.enable_guard,
                "spelling_enabled": (
                    self.spell_checker is not None
                ),
            },
            "offset_reference": "sentence_original",
            "summary": {
                "total_sentences": len(results),
                "corrected_sentences": sum(
                    result["changed"]
                    for result in results
                ),
                "unchanged_sentences": sum(
                    not result["changed"]
                    for result in results
                ),
                "rejected_corrections": sum(
                    not result["guard"]["accepted"]
                    for result in results
                ),
                "total_errors": sum(
                    result["error_count"]
                    for result in results
                ),
            },
            "results": results,
        }


_PIPELINE_LOCK = RLock()


@lru_cache(maxsize=1)
def get_pipeline() -> GrammarCorrectionPipeline:
    """Create and cache the default application pipeline."""
    return GrammarCorrectionPipeline(
        enable_guard=True,
    )


def correct_text(text: str) -> dict:
    """Public interface for Flask backend integration."""
    with _PIPELINE_LOCK:
        return get_pipeline().correct_text(text)
