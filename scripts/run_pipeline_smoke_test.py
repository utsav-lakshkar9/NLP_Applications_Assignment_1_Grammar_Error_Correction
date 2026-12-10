
"""Validate the integrated NLP pipeline using controlled outputs."""

import csv
import json
import sys

from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.nlp.grammar_pipeline import GrammarCorrectionPipeline


OUTPUT_DIR = ROOT / "results" / "nlp"


class MockCorrectionEngine:
    """Return controlled candidates for integration testing."""

    model_name = "Mock correction engine"

    CORRECTIONS = {
        "She go to college every day.":
            "She goes to college every day.",

        "They was playing cricket.":
            "They were playing cricket.",

        "He bought an university book.":
            "He bought a university book.",

        "I am interested on NLP.":
            "I am interested in NLP.",

        "She bought three book.":
            "She bought three books.",

        "I have seen him yesterday.":
            "I saw him yesterday.",

        "I like very much this book.":
            "I like this book very much.",

        "The cost is 500 rupees.":
            "The cost is 600 rupees.",

        "She does not like cricket.":
            "She likes cricket.",
    }

    def correct_sentence(self, sentence):
        return self.CORRECTIONS.get(
            sentence,
            sentence,
        )


TEST_CASES = [
    {
        "category": "Subject-verb agreement",
        "input": "She go to college every day.",
        "expected": "She goes to college every day.",
        "sentences": 1,
        "errors": 1,
        "rejections": 0,
    },
    {
        "category": "Articles/determiners",
        "input": "He bought an university book.",
        "expected": "He bought a university book.",
        "sentences": 1,
        "errors": 1,
        "rejections": 0,
    },
    {
        "category": "Prepositions",
        "input": "I am interested on NLP.",
        "expected": "I am interested in NLP.",
        "sentences": 1,
        "errors": 1,
        "rejections": 0,
    },
    {
        "category": "Noun number",
        "input": "She bought three book.",
        "expected": "She bought three books.",
        "sentences": 1,
        "errors": 1,
        "rejections": 0,
    },
    {
        "category": "Verb tense",
        "input": "I have seen him yesterday.",
        "expected": "I saw him yesterday.",
        "sentences": 1,
        "errors": 1,
        "rejections": 0,
    },
    {
        "category": "Word order",
        "input": "I like very much this book.",
        "expected": "I like this book very much.",
        "sentences": 1,
        "errors": 1,
        "rejections": 0,
    },
    {
        "category": "Correct control",
        "input": "The students completed their assignments.",
        "expected": "The students completed their assignments.",
        "sentences": 1,
        "errors": 0,
        "rejections": 0,
    },
    {
        "category": "Multiple sentences",
        "input": (
            "She go to college every day. "
            "They was playing cricket."
        ),
        "expected": (
            "She goes to college every day. "
            "They were playing cricket."
        ),
        "sentences": 2,
        "errors": 2,
        "rejections": 0,
    },
    {
        "category": "Whitespace normalization",
        "input": "  She go to college every day.  ",
        "expected": "She goes to college every day.",
        "sentences": 1,
        "errors": 1,
        "rejections": 0,
    },
    {
        "category": "Numeric protection",
        "input": "The cost is 500 rupees.",
        "expected": "The cost is 500 rupees.",
        "sentences": 1,
        "errors": 0,
        "rejections": 1,
    },
    {
        "category": "Negation protection",
        "input": "She does not like cricket.",
        "expected": "She does not like cricket.",
        "sentences": 1,
        "errors": 0,
        "rejections": 1,
    },
    {
        "category": "Mixed accepted and rejected corrections",
        "input": (
            "She go to college every day. "
            "The cost is 500 rupees."
        ),
        "expected": (
            "She goes to college every day. "
            "The cost is 500 rupees."
        ),
        "sentences": 2,
        "errors": 1,
        "rejections": 1,
    },
]


def validate_response(response, case):
    """Validate the response contract and correction details."""

    summary = response["summary"]

    offsets_valid = all(
        0 <= error["start"] <= error["end"]
        <= len(result["original"])
        and result["original"][
            error["start"]:error["end"]
        ] == error["incorrect"]
        for result in response["results"]
        for error in result["errors"]
    )

    explanations_valid = all(
        bool(error["explanation"].strip())
        for result in response["results"]
        for error in result["errors"]
    )

    serializable = True

    try:
        json.dumps(response)

    except (TypeError, ValueError):
        serializable = False

    checks = {
        "corrected_text_valid": (
            response["corrected_text"]
            == case["expected"]
        ),
        "sentence_count_valid": (
            summary["total_sentences"]
            == case["sentences"]
        ),
        "error_count_valid": (
            summary["total_errors"]
            == case["errors"]
        ),
        "rejection_count_valid": (
            summary["rejected_corrections"]
            == case["rejections"]
        ),
        "offsets_valid": offsets_valid,
        "explanations_valid": explanations_valid,
        "json_serializable": serializable,
        "original_text_preserved": (
            response["original_text"] == case["input"]
        ),
    }

    return checks


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    pipeline = GrammarCorrectionPipeline(
        engine=MockCorrectionEngine(),
        enable_guard=True,
    )

    results = []
    detailed_responses = []

    for test_id, case in enumerate(
        TEST_CASES,
        start=1,
    ):
        start = perf_counter()

        response = pipeline.correct_text(
            case["input"]
        )

        elapsed = perf_counter() - start

        checks = validate_response(
            response,
            case,
        )

        passed = all(checks.values())

        results.append({
            "test_id": test_id,
            "test_category": case["category"],
            "original_text": case["input"],
            "expected_correction": case["expected"],
            "actual_correction": response["corrected_text"],
            **checks,
            "status": "PASS" if passed else "FAIL",
            "latency_seconds": round(elapsed, 6),
        })

        detailed_responses.append({
            "test_id": test_id,
            "test_category": case["category"],
            "response": response,
            "checks": checks,
        })

        print(
            f"[{'PASS' if passed else 'FAIL'}] "
            f"{test_id}: {case['category']}"
        )

    invalid_input_cases = [
        ("Empty string", "", ValueError),
        ("Whitespace only", "   ", ValueError),
        ("None input", None, TypeError),
        ("Numeric input", 123, TypeError),
    ]

    invalid_input_results = []

    for category, value, expected_error in invalid_input_cases:
        try:
            pipeline.correct_text(value)

        except expected_error:
            passed = True

        except Exception:
            passed = False

        else:
            passed = False

        invalid_input_results.append({
            "test_category": category,
            "input": value,
            "expected_exception": expected_error.__name__,
            "status": "PASS" if passed else "FAIL",
        })

        print(
            f"[{'PASS' if passed else 'FAIL'}] "
            f"{category}"
        )

    passed_count = sum(
        row["status"] == "PASS"
        for row in results
    )

    invalid_passed = sum(
        row["status"] == "PASS"
        for row in invalid_input_results
    )

    total_cases = (
        len(results) + len(invalid_input_results)
    )

    total_passed = passed_count + invalid_passed

    summary = {
        "experiment": "Integrated NLP pipeline smoke test",
        "evaluation_type": "Controlled model-output integration test",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": "Mock correction engine",
        "guard_enabled": True,
        "total_test_cases": total_cases,
        "passed": total_passed,
        "failed": total_cases - total_passed,
        "test_pass_rate": round(
            total_passed / total_cases, 4
        ),
        "pipeline_cases": len(results),
        "pipeline_cases_passed": passed_count,
        "invalid_input_cases": len(invalid_input_results),
        "invalid_input_cases_passed": invalid_passed,
        "all_offsets_valid": all(
            row["offsets_valid"]
            for row in results
        ),
        "all_explanations_valid": all(
            row["explanations_valid"]
            for row in results
        ),
        "all_responses_serializable": all(
            row["json_serializable"]
            for row in results
        ),
        "invalid_input_results": invalid_input_results,
    }

    csv_path = (
        OUTPUT_DIR / "pipeline_smoke_test_results.csv"
    )

    with csv_path.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(results)

    summary_path = (
        OUTPUT_DIR / "pipeline_smoke_test_summary.json"
    )

    with summary_path.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    responses_path = (
        OUTPUT_DIR / "pipeline_smoke_test_responses.json"
    )

    with responses_path.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            detailed_responses,
            file,
            indent=4,
        )

    print("\n=== Pipeline Smoke Test Summary ===")
    print(json.dumps(summary, indent=4))

    print("\nResults saved:")
    print(csv_path)
    print(summary_path)
    print(responses_path)


if __name__ == "__main__":
    main()
