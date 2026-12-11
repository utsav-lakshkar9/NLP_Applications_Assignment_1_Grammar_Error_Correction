
"""Evaluate and persist correction guard decisions."""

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

from src.nlp.correction_guard import CorrectionGuard


OUTPUT_DIR = ROOT / "results" / "nlp"


# Original, proposed, expected acceptance, category.
TEST_CASES = [
    (
        "She go to college every day.",
        "She goes to college every day.",
        True,
        "Subject-verb agreement",
    ),
    (
        "He bought an university book.",
        "He bought a university book.",
        True,
        "Article correction",
    ),
    (
        "I am interested on NLP.",
        "I am interested in NLP.",
        True,
        "Preposition correction",
    ),
    (
        "She bought three book.",
        "She bought three books.",
        True,
        "Noun number",
    ),
    (
        "I have seen him yesterday.",
        "I saw him yesterday.",
        True,
        "Verb tense",
    ),
    (
        "I like very much this book.",
        "I like this book very much.",
        True,
        "Word order",
    ),
    (
        "The list of items are ready.",
        "The list of items is ready.",
        True,
        "Context-dependent singular subject",
    ),
    (
        "The items on the list is ready.",
        "The items on the list are ready.",
        True,
        "Context-dependent plural subject",
    ),
    (
        "Each of the students have a book.",
        "Each of the students has a book.",
        True,
        "Context-dependent distributive subject",
    ),
    (
        "The students in the classroom has a book.",
        "The students in the classroom have a book.",
        True,
        "Context-dependent plural agreement",
    ),
    (
        "The students completed their assignments.",
        "The students completed their assignments.",
        True,
        "Unchanged correct control",
    ),
    (
        "Utsav submitted the report.",
        "Akesh submitted the report.",
        False,
        "Proper noun modification",
    ),
    (
        "The cost is 500 rupees.",
        "The cost is 600 rupees.",
        False,
        "Numeric modification",
    ),
    (
        "She does not like cricket.",
        "She likes cricket.",
        False,
        "Negation removal",
    ),
    (
        "She likes cricket.",
        "She does not like cricket.",
        False,
        "Negation insertion",
    ),
    (
        "She likes cricket.",
        "She likes football.",
        False,
        "Meaning-changing substitution",
    ),
    (
        "The meeting is tomorrow.",
        "The meeting is today.",
        False,
        "Temporal meaning modification",
    ),
    (
        "Please send the report.",
        "The weather is pleasant this morning.",
        False,
        "Unrelated output",
    ),
    (
        "The report is complete.",
        "",
        False,
        "Empty output",
    ),
    (
        "She go to college.",
        "Corrected sentence: She goes to college.",
        False,
        "Unexpected output prefix",
    ),
    (
        "Please contact user@example.com.",
        "Please contact admin@example.com.",
        False,
        "Email modification",
    ),
    (
        "Please use Python3.",
        "Please use Python2.",
        False,
        "Identifier modification",
    ),
    (
        "The NLP model is ready.",
        "The AI model is ready.",
        False,
        "Protected terminology modification",
    ),
    (
        "The report is complete.",
        "The document has been fully finalized.",
        False,
        "Unnecessary paraphrasing",
    ),
]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    guard = CorrectionGuard()

    results = []

    for test_id, (
        original,
        proposed,
        expected,
        category,
    ) in enumerate(TEST_CASES, start=1):

        start = perf_counter()

        decision = guard.evaluate(
            original,
            proposed,
        )

        elapsed = perf_counter() - start

        expected_final = (
            proposed if expected else original
        )

        passed = (
            decision["accepted"] == expected
            and decision["corrected"] == expected_final
        )

        results.append({
            "test_id": test_id,
            "test_category": category,
            "original_sentence": original,
            "proposed_correction": proposed,
            "expected_acceptance": expected,
            "actual_acceptance": decision["accepted"],
            "expected_final": expected_final,
            "final_sentence": decision["corrected"],
            "changed": decision["changed"],
            "decision_reason": decision["reason"],
            "edit_ratio": decision["edit_ratio"],
            "status": "PASS" if passed else "FAIL",
            "latency_seconds": round(elapsed, 6),
        })

        print(
            f"[{'PASS' if passed else 'FAIL'}] "
            f"{test_id}: {category} "
            f"({decision['reason']})"
        )

    passed_count = sum(
        row["status"] == "PASS"
        for row in results
    )

    expected_accepts = [
        row for row in results
        if row["expected_acceptance"]
    ]

    expected_rejects = [
        row for row in results
        if not row["expected_acceptance"]
    ]

    true_accepts = sum(
        row["actual_acceptance"]
        for row in expected_accepts
    )

    true_rejects = sum(
        not row["actual_acceptance"]
        for row in expected_rejects
    )

    false_accepts = len(expected_rejects) - true_rejects
    false_rejects = len(expected_accepts) - true_accepts

    context_cases = [
        row for row in results
        if row["test_category"].startswith(
            "Context-dependent"
        )
    ]

    summary = {
        "experiment": "Correction guard evaluation",
        "evaluation_type": "Controlled candidate-pair smoke test",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "max_edit_ratio": guard.max_edit_ratio,
            "protect_numbers": True,
            "protect_identifiers": True,
            "protect_negation": True,
            "protect_proper_nouns": True,
            "protect_technical_terms": True,
            "protect_lexical_content": True,
        },
        "total_test_cases": len(results),
        "passed": passed_count,
        "failed": len(results) - passed_count,
        "test_pass_rate": round(
            passed_count / len(results), 4
        ),
        "expected_acceptances": len(expected_accepts),
        "expected_rejections": len(expected_rejects),
        "true_acceptances": true_accepts,
        "true_rejections": true_rejects,
        "false_acceptances": false_accepts,
        "false_rejections": false_rejects,
        "valid_candidate_acceptance_rate": round(
            true_accepts / len(expected_accepts), 4
        ),
        "unsafe_candidate_rejection_rate": round(
            true_rejects / len(expected_rejects), 4
        ),
        "false_acceptance_rate": round(
            false_accepts / len(expected_rejects), 4
        ),
        "false_rejection_rate": round(
            false_rejects / len(expected_accepts), 4
        ),
        "context_dependent_cases": len(context_cases),
        "context_dependent_cases_passed": sum(
            row["status"] == "PASS"
            for row in context_cases
        ),
        "decision_distribution": dict(
            Counter(
                row["decision_reason"]
                for row in results
            )
        ),
    }

    csv_path = OUTPUT_DIR / "guard_evaluation_results.csv"

    with csv_path.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(results)

    json_path = OUTPUT_DIR / "guard_evaluation_summary.json"

    with json_path.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n=== Correction Guard Summary ===")
    print(json.dumps(summary, indent=4))

    print("\nResults saved:")
    print(csv_path)
    print(json_path)


if __name__ == "__main__":
    main()
