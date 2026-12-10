
"""Evaluate conservative spelling suggestions."""

import csv
import json
import sys

from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.nlp.spell_checker import SpellChecker


OUTPUT_DIR = ROOT / "results" / "nlp"


# Controlled dictionary for deterministic component validation.
DICTIONARY_FIXTURE = {
    "receive": 100,
    "assignment": 80,
    "grammar": 100,
    "language": 100,
    "student": 90,
    "students": 90,
    "completed": 80,
    "their": 100,
    "assignments": 80,
    "book": 100,
    "look": 90,
    "hello": 100,
    "the": 200,
    "please": 100,
    "check": 100,
    "keys": 80,
    "today": 100,
    "report": 100,
    "use": 100,
    "example": 100,
    "model": 100,
    "application": 100,
}


TEST_CASES = [
    (
        "Please recieve the report.",
        [("recieve", "receive")],
        "Transposition",
    ),
    (
        "Please check the assignmnt.",
        [("assignmnt", "assignment")],
        "Missing character",
    ),
    (
        "Please check the grammmar.",
        [("grammmar", "grammar")],
        "Extra character",
    ),
    (
        "Please check the languaje.",
        [("languaje", "language")],
        "Character replacement",
    ),
    (
        "Utsav completed the assignment.",
        [],
        "Proper noun protection",
    ),
    (
        "The NLP model.",
        [],
        "Acronym protection",
    ),
    (
        "Please use pytorch.",
        [],
        "Technical term protection",
    ),
    (
        "The Python3 application.",
        [],
        "Identifier protection",
    ),
    (
        "user@example.com",
        [],
        "Email protection",
    ),
    (
        "https://example.com",
        [],
        "URL protection",
    ),
    (
        "The state-of-the-art model.",
        [],
        "Compound word protection",
    ),
    (
        "The students completed their assignments.",
        [],
        "Correct control",
    ),
    (
        "Please check the bok.",
        [],
        "Short word protection",
    ),
    (
        "Please check the boook.",
        [("boook", "book")],
        "Repeated character",
    ),
    (
        "Please check the kook.",
        [],
        "Ambiguous candidate protection",
    ),
    (
        "Please recieve the assignmnt.",
        [
            ("recieve", "receive"),
            ("assignmnt", "assignment"),
        ],
        "Multiple spelling errors",
    ),
]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    with TemporaryDirectory() as directory:
        dictionary_path = Path(directory) / "dictionary.txt"

        dictionary_text = " ".join(
            word
            for word, frequency in DICTIONARY_FIXTURE.items()
            for _ in range(frequency)
        )

        dictionary_path.write_text(
            dictionary_text,
            encoding="utf-8",
        )

        checker = SpellChecker(str(dictionary_path))

        for test_id, (
            sentence,
            expected,
            category,
        ) in enumerate(TEST_CASES, start=1):

            start = perf_counter()

            suggestions = checker.suggest(sentence)

            elapsed = perf_counter() - start

            predicted = [
                (
                    suggestion["incorrect"],
                    suggestion["replacement"],
                )
                for suggestion in suggestions
            ]

            offsets_valid = all(
                0 <= item["start"] <= item["end"] <= len(sentence)
                and sentence[item["start"]:item["end"]]
                == item["incorrect"]
                for item in suggestions
            )

            passed = predicted == expected and offsets_valid

            results.append({
                "test_id": test_id,
                "sentence": sentence,
                "test_category": category,
                "expected_suggestions": json.dumps(expected),
                "predicted_suggestions": json.dumps(predicted),
                "suggestion_details": json.dumps(suggestions),
                "offsets_valid": offsets_valid,
                "status": "PASS" if passed else "FAIL",
                "latency_seconds": round(elapsed, 6),
            })

            print(
                f"[{'PASS' if passed else 'FAIL'}] "
                f"{test_id}: {category}"
            )

    passed_count = sum(
        row["status"] == "PASS"
        for row in results
    )

    controls = [
        row
        for row in results
        if row["expected_suggestions"] == "[]"
    ]

    false_suggestion_count = sum(
        row["predicted_suggestions"] != "[]"
        for row in controls
    )

    summary = {
        "experiment": "Conservative spelling suggestions",
        "evaluation_type": "Controlled dictionary smoke test",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "maximum_edit_distance": 1,
            "minimum_candidate_frequency": 5,
            "confidence_ratio": 3.0,
            "automatic_correction": False,
            "dictionary_type": "Synthetic test fixture",
        },
        "total_test_cases": len(results),
        "passed": passed_count,
        "failed": len(results) - passed_count,
        "test_pass_rate": round(
            passed_count / len(results), 4
        ),
        "no_suggestion_expected_cases": len(controls),
        "false_suggestion_cases": false_suggestion_count,
        "false_suggestion_rate": round(
            false_suggestion_count / len(controls), 4
        ),
        "all_offsets_valid": all(
            row["offsets_valid"]
            for row in results
        ),
    }

    csv_path = (
        OUTPUT_DIR / "spelling_evaluation_results.csv"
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

    json_path = (
        OUTPUT_DIR / "spelling_evaluation_summary.json"
    )

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n=== Spelling Evaluation Summary ===")
    print(json.dumps(summary, indent=4))

    print("\nResults saved:")
    print(csv_path)
    print(json_path)


if __name__ == "__main__":
    main()
