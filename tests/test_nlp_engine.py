"""Unit and integration tests for the NLP correction engine."""

import json

import pytest

from src.nlp import correct_text, grammar_pipeline
from src.nlp.correction_guard import CorrectionGuard
from src.nlp.error_classifier import (
    classify_errors,
    get_annotator,
    get_edit_type,
    get_error_category,
)
from src.nlp.grammar_pipeline import (
    GrammarCorrectionPipeline,
    generate_explanation,
)
from src.nlp.preprocessing import (
    preprocess_text,
    split_sentences,
)
from src.nlp.spell_checker import (
    SpellChecker,
    edit_distance_1,
    load_dictionary,
)

# ============================================================
# Shared fixtures
# ============================================================


@pytest.fixture(scope="session")
def annotator():
    """Reuse the actual English ERRANT annotator."""
    return get_annotator()


@pytest.fixture
def guard():
    """Provide a correction guard fixture."""
    return CorrectionGuard()


@pytest.fixture
def dictionary_path(tmp_path):
    """Create a deterministic synthetic spelling dictionary."""

    frequencies = {
        "receive": 100,
        "assignment": 100,
        "grammar": 100,
        "language": 100,
        "book": 100,
        "look": 90,
        "correct": 50,
        "sentence": 50,
        "please": 50,
        "the": 100,
        "report": 50,
    }

    words = [word for word, frequency in frequencies.items() for _ in range(frequency)]

    path = tmp_path / "dictionary.txt"

    path.write_text(
        " ".join(words),
        encoding="utf-8",
    )

    return str(path)


@pytest.fixture
def spell_checker(dictionary_path):
    """Provide a spelling checker using the test dictionary."""
    return SpellChecker(dictionary_path)


class MockCorrectionEngine:
    """Provide deterministic candidates without loading T5."""

    model_name = "Mock correction engine"

    def __init__(self, corrections=None):
        self.corrections = corrections or {}
        self.calls = []

    def correct_sentence(self, sentence):
        """Record the input and return its configured correction or original text."""
        self.calls.append(sentence)

        return self.corrections.get(
            sentence,
            sentence,
        )


@pytest.fixture
def mock_engine():
    """Provide deterministic correction candidates for regression tests."""
    return MockCorrectionEngine(
        {
            "She go to college every day.": "She goes to college every day.",
            "They was playing cricket.": "They were playing cricket.",
            "He bought an university book.": "He bought a university book.",
            "The cost is 500 rupees.": "The cost is 600 rupees.",
            "She does not like cricket.": "She likes cricket.",
        }
    )


@pytest.fixture
def pipeline(mock_engine):
    """Provide a guarded pipeline backed by the mock engine."""
    return GrammarCorrectionPipeline(
        engine=mock_engine,
        enable_guard=True,
    )


# ============================================================
# 1. Preprocessing tests
# ============================================================


class TestPreprocessing:
    """Test text normalization and sentence segmentation."""

    @pytest.mark.parametrize(
        "original, expected",
        [
            ("Hello world.", "Hello world."),
            ("  Hello world.  ", "Hello world."),
            ("Hello   world.", "Hello world."),
            ("Hello\nworld.", "Hello world."),
            ("Hello\tworld.", "Hello world."),
            ("Hello\r\nworld.", "Hello world."),
            ("", ""),
            ("   ", ""),
            ("NLP uses Python.", "NLP uses Python."),
            ("Don't change this!", "Don't change this!"),
            ("The cost is 500.", "The cost is 500."),
            ("Email: user@example.com", "Email: user@example.com"),
            ("Café is open.", "Café is open."),
        ],
    )
    def test_preprocess_text(self, original, expected):
        """Verify preprocess text."""
        assert preprocess_text(original) == expected

    @pytest.mark.parametrize(
        "value",
        [None, 123, [], {}, True],
    )
    def test_invalid_input(self, value):
        """Verify invalid input."""
        with pytest.raises(TypeError):
            preprocess_text(value)

    def test_single_sentence(self, annotator):
        """Verify single sentence."""
        assert split_sentences(
            "She goes to college.",
            annotator.nlp,
        ) == ["She goes to college."]

    def test_multiple_sentences(self, annotator):
        """Verify multiple sentences."""
        assert split_sentences(
            "She goes to college. He plays cricket.",
            annotator.nlp,
        ) == [
            "She goes to college.",
            "He plays cricket.",
        ]

    def test_multiline_sentences(self, annotator):
        """Verify multiline sentences."""
        assert split_sentences(
            "She goes to college.\nHe plays cricket.",
            annotator.nlp,
        ) == [
            "She goes to college.",
            "He plays cricket.",
        ]

    @pytest.mark.parametrize("text", ["", "   "])
    def test_empty_sentence_split(self, annotator, text):
        """Verify empty sentence split."""
        assert (
            split_sentences(
                text,
                annotator.nlp,
            )
            == []
        )


# ============================================================
# 2. Error classification tests
# ============================================================


class TestErrorClassifier:
    """Test ERRANT category mapping, edit classification and offsets."""

    @pytest.mark.parametrize(
        "label, expected",
        [
            ("R:VERB:SVA", "Subject-verb agreement"),
            ("R:VERB:TENSE", "Verb tense/aspect"),
            ("M:DET", "Articles/determiners"),
            ("R:PREP", "Prepositions"),
            ("R:PRON", "Pronouns"),
            ("R:WO", "Word order"),
            ("R:NOUN:NUM", "Noun number"),
            ("R:SPELL", "Spelling"),
            ("M:PUNCT", "Punctuation"),
            ("R:ORTH", "Capitalization/orthography"),
            ("UNK", "Unknown"),
            ("R:UNRECOGNIZED", "Other"),
        ],
    )
    def test_category_mapping(self, label, expected):
        """Verify category mapping."""
        assert get_error_category(label) == expected

    @pytest.mark.parametrize(
        "label, expected",
        [
            ("M:DET", "Insertion"),
            ("U:PREP", "Deletion"),
            ("R:VERB:SVA", "Replacement"),
            ("UNKNOWN", "Unknown"),
        ],
    )
    def test_edit_type_mapping(self, label, expected):
        """Verify edit type mapping."""
        assert get_edit_type(label) == expected

    @pytest.mark.parametrize(
        "original, corrected, expected_category",
        [
            (
                "She go to college every day.",
                "She goes to college every day.",
                "Subject-verb agreement",
            ),
            (
                "I have seen him yesterday.",
                "I saw him yesterday.",
                "Verb tense/aspect",
            ),
            (
                "He bought an university book.",
                "He bought a university book.",
                "Articles/determiners",
            ),
            (
                "I am interested on NLP.",
                "I am interested in NLP.",
                "Prepositions",
            ),
            (
                "She bought three book.",
                "She bought three books.",
                "Noun number",
            ),
            (
                "I like very much this book.",
                "I like this book very much.",
                "Word order",
            ),
        ],
    )
    def test_actual_classification(
        self,
        original,
        corrected,
        expected_category,
    ):
        """Verify actual classification."""
        errors = classify_errors(original, corrected)

        assert errors

        assert expected_category in {error["category"] for error in errors}

        for error in errors:
            assert 0 <= error["start"] <= error["end"] <= len(original)

            assert original[error["start"] : error["end"]] == error["incorrect"]

    def test_replacement_offsets(self):
        """Verify replacement offsets."""
        errors = classify_errors(
            "She go to college.",
            "She goes to college.",
        )

        error = errors[0]

        assert error["incorrect"] == "go"
        assert error["replacement"] == "goes"
        assert error["start"] == 4
        assert error["end"] == 6
        assert error["edit_type"] == "Replacement"

    def test_insertion_offsets(self):
        """Verify insertion offsets."""
        original = "She bought book."

        errors = classify_errors(
            original,
            "She bought a book.",
        )

        insertion = next(error for error in errors if error["edit_type"] == "Insertion")

        assert insertion["incorrect"] == ""
        assert insertion["replacement"] == "a"
        assert insertion["start"] == insertion["end"]
        assert insertion["start"] == original.index("book")

    def test_deletion_offsets(self):
        """Verify deletion offsets."""
        original = "She discussed about the proposal."

        errors = classify_errors(
            original,
            "She discussed the proposal.",
        )

        deletion = next(error for error in errors if error["edit_type"] == "Deletion")

        assert deletion["incorrect"] == "about"
        assert deletion["replacement"] == ""

        assert original[deletion["start"] : deletion["end"]] == "about"

    def test_unchanged_sentence(self):
        """Verify unchanged sentence."""
        sentence = "The students completed their assignments."

        assert classify_errors(sentence, sentence) == []

    @pytest.mark.parametrize(
        "original, corrected",
        [
            (None, "Correct sentence."),
            ("Original sentence.", None),
            (123, "Correct sentence."),
            ("Original sentence.", 123),
        ],
    )
    def test_invalid_classification_input(
        self,
        original,
        corrected,
    ):
        """Verify invalid classification input."""
        with pytest.raises(TypeError):
            classify_errors(original, corrected)

    def test_annotator_cache(self):
        """Verify annotator cache."""
        assert get_annotator() is get_annotator()


# ============================================================
# 3. Spelling checker tests
# ============================================================


class TestSpellChecker:
    """Test dictionary lookup, candidate generation and spelling safeguards."""

    def test_dictionary_loading(self, dictionary_path):
        """Verify dictionary loading."""
        dictionary = load_dictionary(dictionary_path)

        assert dictionary["receive"] == 100
        assert dictionary["book"] == 100
        assert dictionary["look"] == 90

    def test_dictionary_cache(self, dictionary_path):
        """Verify dictionary cache."""
        assert load_dictionary(dictionary_path) is load_dictionary(dictionary_path)

    def test_missing_dictionary(self, tmp_path):
        """Verify missing dictionary."""
        with pytest.raises(FileNotFoundError):
            load_dictionary(str(tmp_path / "missing.txt"))

    def test_empty_dictionary(self, tmp_path):
        """Verify empty dictionary."""
        path = tmp_path / "empty.txt"

        path.write_text(
            "",
            encoding="utf-8",
        )

        with pytest.raises(ValueError):
            load_dictionary(str(path))

    def test_edit_distance_candidates(self):
        """Verify edit distance candidates."""
        candidates = edit_distance_1("book")

        assert "bok" in candidates
        assert "books" in candidates
        assert "look" in candidates
        assert "obok" in candidates
        assert "book" not in candidates

    @pytest.mark.parametrize(
        "original, expected",
        [
            ("recieve", "receive"),
            ("assignmnt", "assignment"),
            ("grammmar", "grammar"),
            ("languaje", "language"),
            ("boook", "book"),
            ("book", "book"),
            ("kook", "kook"),
            ("bok", "bok"),
            ("zzzzzz", "zzzzzz"),
        ],
    )
    def test_spelling_candidates(
        self,
        spell_checker,
        original,
        expected,
    ):
        """Verify spelling candidates."""
        assert spell_checker.suggest_word(original) == expected

    @pytest.mark.parametrize(
        "word",
        [
            "Utsav",
            "NLP",
            "nlp",
            "pytorch",
            "Python3",
            "api",
            "dataset",
            "café",
            "user@example.com",
            "https://example.com",
            "well-known",
            "a" * 41,
        ],
    )
    def test_protected_words(self, spell_checker, word):
        """Verify protected words."""
        assert spell_checker.is_protected(word)

        assert spell_checker.suggest_word(word) == word

    def test_custom_protected_terms(self, dictionary_path):
        """Verify custom protected terms."""
        checker = SpellChecker(
            dictionary_path,
            protected_terms=["recieve"],
        )

        assert checker.suggest_word("recieve") == "recieve"

    def test_multiple_suggestions(self, spell_checker):
        """Verify multiple suggestions."""
        original = "Please recieve the assignmnt."

        suggestions = spell_checker.suggest(original)

        assert len(suggestions) == 2

        assert [suggestion["replacement"] for suggestion in suggestions] == [
            "receive",
            "assignment",
        ]

        for suggestion in suggestions:
            assert (
                original[suggestion["start"] : suggestion["end"]]
                == suggestion["incorrect"]
            )

    def test_punctuation_offsets(self, spell_checker):
        """Verify punctuation offsets."""
        original = 'Please "recieve" this.'

        suggestions = spell_checker.suggest(original)

        assert len(suggestions) == 1

        suggestion = suggestions[0]

        assert original[suggestion["start"] : suggestion["end"]] == "recieve"

    def test_compound_tokens(self, spell_checker):
        """Verify compound tokens."""
        assert (
            spell_checker.suggest(
                "recieve@example.com https://recieve.com " "recieve-word recieve123"
            )
            == []
        )

    def test_correct_sentence(self, spell_checker):
        """Verify correct sentence."""
        assert spell_checker.suggest("Please receive the assignment.") == []

    @pytest.mark.parametrize("value", [None, 123, []])
    def test_invalid_spelling_input(
        self,
        spell_checker,
        value,
    ):
        """Verify invalid spelling input."""
        with pytest.raises(TypeError):
            spell_checker.suggest(value)

    @pytest.mark.parametrize(
        "parameters",
        [
            {"min_frequency": 0},
            {"min_frequency": -1},
            {"confidence_ratio": 0.5},
        ],
    )
    def test_invalid_configuration(
        self,
        dictionary_path,
        parameters,
    ):
        """Verify invalid configuration."""
        with pytest.raises(ValueError):
            SpellChecker(
                dictionary_path,
                **parameters,
            )


# ============================================================
# 4. Correction guard tests
# ============================================================


class TestCorrectionGuard:
    """Test correction acceptance and meaning-preservation safeguards."""

    @pytest.mark.parametrize(
        "original, proposed",
        [
            (
                "She go to college every day.",
                "She goes to college every day.",
            ),
            (
                "He bought an university book.",
                "He bought a university book.",
            ),
            (
                "I am interested on NLP.",
                "I am interested in NLP.",
            ),
            (
                "She bought three book.",
                "She bought three books.",
            ),
            (
                "I have seen him yesterday.",
                "I saw him yesterday.",
            ),
            (
                "I like very much this book.",
                "I like this book very much.",
            ),
            (
                "The list of items are ready.",
                "The list of items is ready.",
            ),
            (
                "The items on the list is ready.",
                "The items on the list are ready.",
            ),
            (
                "Each of the students have a book.",
                "Each of the students has a book.",
            ),
            (
                "The students in the classroom has a book.",
                "The students in the classroom have a book.",
            ),
        ],
    )
    def test_accept_valid_corrections(
        self,
        guard,
        original,
        proposed,
    ):
        """Verify acceptance of valid corrections."""
        result = guard.evaluate(original, proposed)

        assert result["accepted"] is True
        assert result["corrected"] == proposed
        assert result["changed"] is True

    @pytest.mark.parametrize(
        "original, proposed",
        [
            (
                "Utsav submitted the report.",
                "Akesh submitted the report.",
            ),
            (
                "The cost is 500 rupees.",
                "The cost is 600 rupees.",
            ),
            (
                "She does not like cricket.",
                "She likes cricket.",
            ),
            (
                "She likes cricket.",
                "She does not like cricket.",
            ),
            (
                "She likes cricket.",
                "She likes football.",
            ),
            (
                "The meeting is tomorrow.",
                "The meeting is today.",
            ),
            (
                "Please send the report.",
                "The weather is pleasant this morning.",
            ),
            (
                "The report is complete.",
                "",
            ),
            (
                "She go to college.",
                "Corrected sentence: She goes to college.",
            ),
            (
                "Please contact user@example.com.",
                "Please contact admin@example.com.",
            ),
            (
                "Please use Python3.",
                "Please use Python2.",
            ),
            (
                "The NLP model is ready.",
                "The AI model is ready.",
            ),
            (
                "The report is complete.",
                "The document has been fully finalized.",
            ),
        ],
    )
    def test_reject_unsafe_corrections(
        self,
        guard,
        original,
        proposed,
    ):
        """Verify rejection of unsafe corrections."""
        result = guard.evaluate(original, proposed)

        assert result["accepted"] is False
        assert result["corrected"] == original
        assert result["changed"] is False

    @pytest.mark.parametrize(
        "original, proposed, expected_reason",
        [
            (
                "The cost is 500.",
                "The cost is 600.",
                "numeric_content_changed",
            ),
            (
                "She likes cricket.",
                "She does not like cricket.",
                "negation_changed",
            ),
            (
                "Please contact user@example.com.",
                "Please contact admin@example.com.",
                "identifier_changed",
            ),
            (
                "She goes to college.",
                "",
                "empty_output",
            ),
            (
                "She go to college.",
                "Correction: She goes to college.",
                "unexpected_output_format",
            ),
        ],
    )
    def test_rejection_reason(
        self,
        guard,
        original,
        proposed,
        expected_reason,
    ):
        """Verify rejection reason."""
        result = guard.evaluate(original, proposed)

        assert result["accepted"] is False
        assert result["reason"] == expected_reason

    def test_unchanged_control(self, guard):
        """Verify unchanged control."""
        original = "The students completed their assignments."

        result = guard.evaluate(original, original)

        assert result["accepted"] is True
        assert result["changed"] is False
        assert result["reason"] == "unchanged"
        assert result["edit_ratio"] == 0.0

    @pytest.mark.parametrize(
        "ratio",
        [0, -0.1, 1.1, 2],
    )
    def test_invalid_threshold(self, ratio):
        """Verify invalid threshold."""
        with pytest.raises(ValueError):
            CorrectionGuard(max_edit_ratio=ratio)

    @pytest.mark.parametrize(
        "original, proposed",
        [
            (None, "Sentence."),
            ("Sentence.", None),
            (123, "Sentence."),
            ("Sentence.", 123),
        ],
    )
    def test_invalid_guard_input(
        self,
        guard,
        original,
        proposed,
    ):
        """Verify invalid guard input."""
        with pytest.raises(TypeError):
            guard.evaluate(original, proposed)

    @pytest.mark.xfail(
        reason=(
            "Known limitation: noun-number correction may " "alter intended quantity."
        ),
        strict=False,
    )
    def test_preserve_ambiguous_noun_number(self, guard):
        """Check preservation of ambiguous noun number."""
        result = guard.evaluate(
            "She is reading book.",
            "She is reading books.",
        )

        assert result["accepted"] is False

    def test_preserve_semantic_roles(self, guard):
        """Check preservation of semantic roles."""
        result = guard.evaluate(
            "John likes Mary.",
            "Mary likes John.",
        )

        assert result["accepted"] is False

    @pytest.mark.xfail(
        reason=("Negation counts do not guarantee " "preservation of negation scope."),
        strict=False,
    )
    def test_preserve_negation_scope(self, guard):
        """Check preservation of negation scope."""
        result = guard.evaluate(
            "John did not say Mary was ready.",
            "John did say Mary was not ready.",
        )

        assert result["accepted"] is False


# ============================================================
# 5. Correction explanation tests
# ============================================================


class TestExplanations:
    """Test explanations generated for classified edits."""

    @pytest.mark.parametrize(
        "incorrect, replacement, category, expected_action",
        [
            (
                "go",
                "goes",
                "Subject-verb agreement",
                "Replace 'go' with 'goes'.",
            ),
            (
                "",
                "a",
                "Articles/determiners",
                "Insert 'a'.",
            ),
            (
                "about",
                "",
                "Prepositions",
                "Remove 'about'.",
            ),
            (
                "word",
                "words",
                "Noun number",
                "Replace 'word' with 'words'.",
            ),
        ],
    )
    def test_explanation_operations(
        self,
        incorrect,
        replacement,
        category,
        expected_action,
    ):
        """Verify explanation operations."""
        explanation = generate_explanation(
            {
                "incorrect": incorrect,
                "replacement": replacement,
                "category": category,
            }
        )

        assert explanation.startswith(expected_action)
        assert len(explanation) > len(expected_action)

    def test_unknown_category(self):
        """Verify unknown category."""
        explanation = generate_explanation(
            {
                "incorrect": "word",
                "replacement": "words",
                "category": "Unrecognized category",
            }
        )

        assert "grammatical adjustment" in explanation


# ============================================================
# 6. Integrated pipeline tests
# ============================================================


class TestIntegratedPipeline:
    """Test the integrated pipeline using deterministic model candidates."""

    def test_single_sentence(self, pipeline):
        """Verify single sentence."""
        response = pipeline.correct_text("She go to college every day.")

        assert response["corrected_text"] == ("She goes to college every day.")

        assert response["summary"]["total_sentences"] == 1
        assert response["summary"]["corrected_sentences"] == 1
        assert response["summary"]["total_errors"] == 1

        result = response["results"][0]

        assert result["has_error"] is True
        assert result["changed"] is True
        assert result["status"] == "corrected"
        assert result["guard"]["accepted"] is True

    def test_multiple_sentences(self, pipeline):
        """Verify multiple sentences."""
        response = pipeline.correct_text(
            "She go to college every day. " "They was playing cricket."
        )

        assert response["corrected_text"] == (
            "She goes to college every day. " "They were playing cricket."
        )

        assert response["summary"]["total_sentences"] == 2
        assert response["summary"]["corrected_sentences"] == 2

        assert [result["sentence_id"] for result in response["results"]] == [1, 2]

    def test_correct_control(self, pipeline):
        """Verify correct control."""
        sentence = "The students completed their assignments."

        response = pipeline.correct_text(sentence)

        result = response["results"][0]

        assert response["corrected_text"] == sentence
        assert result["has_error"] is False
        assert result["errors"] == []
        assert result["changed"] is False
        assert result["status"] == "no_correction_suggested"

    def test_rejected_correction(self, pipeline):
        """Verify rejected correction."""
        response = pipeline.correct_text("The cost is 500 rupees.")

        result = response["results"][0]

        assert response["corrected_text"] == ("The cost is 500 rupees.")

        assert result["status"] == "correction_rejected"
        assert result["guard"]["accepted"] is False

        assert result["guard"]["proposed_correction"] == ("The cost is 600 rupees.")

        assert response["summary"]["rejected_corrections"] == 1
        assert response["summary"]["total_errors"] == 0

    def test_mixed_guard_decisions(self, pipeline):
        """Verify mixed guard decisions."""
        response = pipeline.correct_text(
            "She go to college every day. " "The cost is 500 rupees."
        )

        assert response["corrected_text"] == (
            "She goes to college every day. " "The cost is 500 rupees."
        )

        assert response["summary"]["corrected_sentences"] == 1
        assert response["summary"]["rejected_corrections"] == 1

    def test_guard_disabled(self, mock_engine):
        """Verify guard disabled."""
        unguarded = GrammarCorrectionPipeline(
            engine=mock_engine,
            enable_guard=False,
        )

        response = unguarded.correct_text("The cost is 500 rupees.")

        assert response["corrected_text"] == ("The cost is 600 rupees.")

        result = response["results"][0]

        assert result["guard"]["enabled"] is False
        assert result["guard"]["reason"] == "guard_disabled"

    def test_whitespace_preservation(self, pipeline):
        """Verify whitespace preservation."""
        original = "  She go to college every day.  "

        response = pipeline.correct_text(original)

        assert response["original_text"] == original

        assert response["normalized_text"] == ("She go to college every day.")

    def test_json_serialization(self, pipeline):
        """Verify json serialization."""
        response = pipeline.correct_text("She go to college every day.")

        serialized = json.dumps(
            response,
            allow_nan=False,
        )

        assert json.loads(serialized) == response

    def test_response_contract(self, pipeline):
        """Verify response contract."""
        response = pipeline.correct_text("She go to college every day.")

        expected_keys = {
            "original_text",
            "normalized_text",
            "corrected_text",
            "model",
            "configuration",
            "offset_reference",
            "summary",
            "results",
        }

        assert expected_keys <= response.keys()

        expected_result_keys = {
            "sentence_id",
            "original",
            "corrected",
            "has_error",
            "error_category",
            "error_categories",
            "error_count",
            "errors",
            "status",
            "changed",
            "spelling_suggestions",
            "guard",
        }

        assert expected_result_keys <= (response["results"][0].keys())

    def test_sentence_relative_offsets(self, pipeline):
        """Verify sentence relative offsets."""
        response = pipeline.correct_text(
            "She go to college every day. " "They was playing cricket."
        )

        assert response["offset_reference"] == ("sentence_original")

        for result in response["results"]:
            for error in result["errors"]:
                assert (
                    result["original"][error["start"] : error["end"]]
                    == error["incorrect"]
                )

                assert error["explanation"].strip()

    def test_optional_spelling_integration(
        self,
        dictionary_path,
    ):
        """Verify optional spelling integration."""
        engine = MockCorrectionEngine()

        spelling_pipeline = GrammarCorrectionPipeline(
            engine=engine,
            dictionary_path=dictionary_path,
        )

        original = "Please recieve the assignment."

        response = spelling_pipeline.correct_text(original)

        assert response["configuration"]["spelling_enabled"]

        suggestions = response["results"][0]["spelling_suggestions"]

        assert len(suggestions) == 1
        assert suggestions[0]["replacement"] == "receive"

        # Suggestions must not automatically modify text.
        assert response["corrected_text"] == original

    def test_spelling_disabled_by_default(self, pipeline):
        """Verify spelling disabled by default."""
        response = pipeline.correct_text("She go to college every day.")

        assert not response["configuration"]["spelling_enabled"]

        assert response["results"][0]["spelling_suggestions"] == []

    def test_one_model_call_per_sentence(
        self,
        pipeline,
        mock_engine,
    ):
        """Verify one model call per sentence."""
        pipeline.correct_text(
            "She go to college every day. " "They was playing cricket."
        )

        assert mock_engine.calls == [
            "She go to college every day.",
            "They was playing cricket.",
        ]

    @pytest.mark.parametrize("value", ["", "   ", "\n\t"])
    def test_empty_input(self, pipeline, value):
        """Verify empty input."""
        with pytest.raises(ValueError):
            pipeline.correct_text(value)

    @pytest.mark.parametrize(
        "value",
        [None, 123, [], {}, True],
    )
    def test_invalid_input(self, pipeline, value):
        """Verify invalid input."""
        with pytest.raises(TypeError):
            pipeline.correct_text(value)

    def test_empty_candidate_guarded(self):
        """Verify empty candidate guarded."""
        engine = MockCorrectionEngine(
            {
                "She go to college.": "",
            }
        )

        pipeline = GrammarCorrectionPipeline(
            engine=engine,
            enable_guard=True,
        )

        response = pipeline.correct_text("She go to college.")

        assert response["corrected_text"] == ("She go to college.")

        assert response["results"][0]["guard"]["reason"] == ("empty_output")

    def test_empty_candidate_unguarded(self):
        """Verify empty candidate unguarded."""
        engine = MockCorrectionEngine(
            {
                "She go to college.": "",
            }
        )

        pipeline = GrammarCorrectionPipeline(
            engine=engine,
            enable_guard=False,
        )

        with pytest.raises(RuntimeError):
            pipeline.correct_text("She go to college.")

    def test_model_exception_propagation(self):
        """Verify model exception propagation."""

        class FailingEngine:
            """Simulate a model inference failure."""

            def correct_sentence(self, sentence):
                """Raise a simulated model inference failure."""
                raise RuntimeError("Model inference failed.")

        pipeline = GrammarCorrectionPipeline(
            engine=FailingEngine(),
        )

        with pytest.raises(
            RuntimeError,
            match="Model inference failed.",
        ):
            pipeline.correct_text("She go to college.")


# ============================================================
# 7. Public interface and caching tests
# ============================================================


class TestPublicInterface:
    """Test public correction delegation and pipeline caching."""

    def test_public_interface_delegation(
        self,
        monkeypatch,
        pipeline,
    ):
        """Verify public interface delegation."""
        monkeypatch.setattr(
            grammar_pipeline,
            "get_pipeline",
            lambda: pipeline,
        )

        response = correct_text("She go to college every day.")

        assert response["corrected_text"] == ("She goes to college every day.")

    def test_pipeline_cache(self, monkeypatch):
        """Verify pipeline cache."""
        calls = []

        def mock_factory(*_args, **_kwargs):
            """Record model construction and return a mock engine."""
            calls.append(1)
            return MockCorrectionEngine()

        grammar_pipeline.get_pipeline.cache_clear()

        monkeypatch.setattr(
            grammar_pipeline,
            "GrammarCorrectionEngine",
            mock_factory,
        )

        try:
            first = grammar_pipeline.get_pipeline()
            second = grammar_pipeline.get_pipeline()

            assert first is second
            assert len(calls) == 1

        finally:
            grammar_pipeline.get_pipeline.cache_clear()

    def test_public_interface_invalid_input(
        self,
        monkeypatch,
        pipeline,
    ):
        """Verify public interface invalid input."""
        monkeypatch.setattr(
            grammar_pipeline,
            "get_pipeline",
            lambda: pipeline,
        )

        with pytest.raises(ValueError):
            correct_text("")

        with pytest.raises(TypeError):
            correct_text(None)
