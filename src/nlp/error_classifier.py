"""Grammar error detection and classification using ERRANT."""

from functools import lru_cache

import errant

ERROR_CATEGORY_MAP = {
    "VERB:SVA": "Subject-verb agreement",
    "VERB:TENSE": "Verb tense/aspect",
    "VERB:FORM": "Verb form",
    "VERB:INFL": "Verb inflection",
    "VERB": "Verb",
    "DET": "Articles/determiners",
    "PREP": "Prepositions",
    "PRON": "Pronouns",
    "WO": "Word order",
    "NOUN:NUM": "Noun number",
    "NOUN:POSS": "Noun possessive",
    "NOUN:INFL": "Noun inflection",
    "NOUN": "Noun",
    "ADJ:FORM": "Adjective form",
    "ADJ": "Adjective",
    "ADV": "Adverb",
    "CONJ": "Conjunction",
    "PART": "Particle",
    "SPELL": "Spelling",
    "PUNCT": "Punctuation",
    "ORTH": "Capitalization/orthography",
    "MORPH": "Morphology",
    "CONTR": "Contraction",
    "OTHER": "Other",
    "UNK": "Unknown",
}


EDIT_TYPE_MAP = {
    "M": "Insertion",
    "U": "Deletion",
    "R": "Replacement",
}


@lru_cache(maxsize=1)
def get_annotator():
    """Load and reuse the English ERRANT annotator."""
    return errant.load("en")


def get_error_category(errant_type: str) -> str:
    """Convert an ERRANT label into a readable category."""
    parts = errant_type.split(":", maxsplit=1)

    if len(parts) == 2 and parts[0] in EDIT_TYPE_MAP:
        category = parts[1]
    else:
        category = errant_type

    return ERROR_CATEGORY_MAP.get(category, "Other")


def get_edit_type(errant_type: str) -> str:
    """Return the human-readable edit operation."""
    operation = errant_type.split(":", maxsplit=1)[0]

    return EDIT_TYPE_MAP.get(operation, "Unknown")


def get_character_offsets(doc, start_token, end_token):
    """Convert token offsets into character offsets."""
    if start_token == end_token:
        if start_token < len(doc):
            position = doc[start_token].idx
        else:
            position = len(doc.text)

        return position, position

    start = doc[start_token].idx

    last_token = doc[end_token - 1]
    end = last_token.idx + len(last_token.text)

    return start, end


def classify_errors(
    original: str,
    corrected: str,
) -> list[dict]:
    """Identify and classify edits between two sentences."""

    if not isinstance(original, str):
        raise TypeError("Original sentence must be a string.")

    if not isinstance(corrected, str):
        raise TypeError("Corrected sentence must be a string.")

    if original == corrected:
        return []

    annotator = get_annotator()

    original_doc = annotator.parse(original, tokenise=True)
    corrected_doc = annotator.parse(corrected, tokenise=True)

    if original_doc.text != original:
        raise ValueError("Parsing altered the original text.")

    if corrected_doc.text != corrected:
        raise ValueError("Parsing altered the corrected text.")

    edits = annotator.annotate(
        original_doc,
        corrected_doc,
    )

    errors = []

    for edit in edits:
        start, end = get_character_offsets(
            original_doc,
            edit.o_start,
            edit.o_end,
        )

        if not 0 <= start <= end <= len(original):
            raise ValueError(
                f"Invalid character offsets: ({start}, {end}) "
                f"for sentence of length {len(original)}."
            )

        incorrect = original[start:end]

        replacement = corrected_doc[edit.c_start : edit.c_end].text

        category = get_error_category(edit.type)

        errors.append(
            {
                "incorrect": incorrect,
                "replacement": replacement,
                "start": start,
                "end": end,
                "category": category,
                "errant_category": edit.type,
                "edit_type": get_edit_type(edit.type),
            }
        )

    return errors
