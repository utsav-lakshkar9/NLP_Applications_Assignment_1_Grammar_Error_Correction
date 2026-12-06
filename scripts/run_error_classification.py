
"""Evaluate and persist ERRANT error classification results."""

import csv
import json
import sys

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.nlp.error_classifier import classify_errors


OUTPUT_DIR = ROOT / "results" / "nlp"

TEST_CASES = [
    (
        "She go to college every day.",
        "She goes to college every day.",
        "VERB:SVA",
    ),
    (
        "I have seen him yesterday.",
        "I saw him yesterday.",
        "VERB:TENSE",
    ),
    (
        "He bought an university book.",
        "He bought a university book.",
        "DET",
    ),
    (
        "I am interested on NLP.",
        "I am interested in NLP.",
        "PREP",
    ),
    (
        "John lost she keys.",
        "John lost his keys.",
        "PRON",
    ),
    (
        "I like very much this book.",
        "I like this book very much.",
        "WO",
    ),
    (
        "She bought three book.",
        "She bought three books.",
        "NOUN:NUM",
    ),
    (
        "The students completed their assignments.",
        "The students completed their assignments.",
        None,
    ),
]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = []
    category_counts = Counter()

    for test_id, (original, corrected, expected) in enumerate(
        TEST_CASES, start=1
    ):
        start = perf_counter()

        errors = classify_errors(original, corrected)

        elapsed = perf_counter() - start

        categories = [
            error["errant_category"]
            for error in errors
        ]

        normalized_categories = [
            category.split(":", 1)[1]
            if ":" in category
            else category
            for category in categories
        ]

        if expected is None:
            passed = not errors
        else:
            passed = expected in normalized_categories

        offsets_valid = all(
            0 <= error["start"] <= error["end"] <= len(original)
            and original[error["start"]:error["end"]]
            == error["incorrect"]
            for error in errors
        )

        passed = passed and offsets_valid

        category_counts.update(normalized_categories)

        results.append({
            "test_id": test_id,
            "original_sentence": original,
            "corrected_sentence": corrected,
            "expected_category": expected or "",
            "predicted_categories": ";".join(categories),
            "error_count": len(errors),
            "errors": json.dumps(errors, ensure_ascii=False),
            "offsets_valid": offsets_valid,
            "status": "PASS" if passed else "FAIL",
            "latency_seconds": round(elapsed, 4),
        })

        print(f"\nTest {test_id}")
        print("Original:", original)
        print("Corrected:", corrected)
        print("Expected category:", expected)
        print("Detected categories:", categories)
        print("Status:", "PASS" if passed else "FAIL")

    passed_count = sum(
        row["status"] == "PASS"
        for row in results
    )

    summary = {
        "experiment": "ERRANT error classification",
        "evaluation_type": "Gold-pair development smoke test",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_test_cases": len(results),
        "passed": passed_count,
        "failed": len(results) - passed_count,
        "test_pass_rate": round(
            passed_count / len(results), 4
        ),
        "category_distribution": dict(category_counts),
        "all_offsets_valid": all(
            row["offsets_valid"]
            for row in results
        ),
    }

    csv_path = OUTPUT_DIR / "error_classification_results.csv"

    with csv_path.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )
        writer.writeheader()
        writer.writerows(results)

    json_path = OUTPUT_DIR / "error_classification_summary.json"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4, ensure_ascii=False)

    print("\n=== Classification Summary ===")
    print(json.dumps(summary, indent=4))

    print("\nResults saved:")
    print(csv_path)
    print(json_path)


if __name__ == "__main__":
    main()
