
"""Run and record baseline T5 grammar correction experiments."""

import csv
import json
import platform
import sys

from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import torch
import transformers


ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.nlp.correction_engine import GrammarCorrectionEngine


OUTPUT_DIR = ROOT / "results" / "nlp"

TEST_CASES = [
    (
        "She go to college every day.",
        "She goes to college every day.",
        "Subject-verb agreement",
    ),
    (
        "He have completed the assignment.",
        "He has completed the assignment.",
        "Subject-verb agreement",
    ),
    (
        "They was playing cricket.",
        "They were playing cricket.",
        "Subject-verb agreement",
    ),
    (
        "I am interested on NLP.",
        "I am interested in NLP.",
        "Preposition",
    ),
    (
        "Each student have submitted the report.",
        "Each student has submitted the report.",
        "Subject-verb agreement",
    ),
    (
        "The results of the experiment is significant.",
        "The results of the experiment are significant.",
        "Subject-verb agreement",
    ),
    (
        "She discussed about the research proposal.",
        "She discussed the research proposal.",
        "Preposition",
    ),
    (
        "He bought an university book.",
        "He bought a university book.",
        "Article",
    ),
    (
        "I have seen him yesterday.",
        "I saw him yesterday.",
        "Verb tense",
    ),
    (
        "The students completed their assignments.",
        "The students completed their assignments.",
        "Correct control",
    ),
]


def run_baseline(engine_factory=GrammarCorrectionEngine):
    """Execute baseline inference and save experimental results."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    start = perf_counter()

    engine = engine_factory()

    loading_time = perf_counter() - start

    print("=== Model Information ===")
    print("Model:", engine.model_name)
    print("Device:", getattr(engine, "device", "Not reported"))
    print(f"Loading time: {loading_time:.3f}s")

    results = []

    print(f"\n=== {engine.model_name} Grammar Correction ===")

    for test_id, (original, expected, category) in enumerate(
        TEST_CASES, start=1
    ):
        start = perf_counter()

        predicted = engine.correct_sentence(original)

        latency = perf_counter() - start

        changed = original != predicted
        exact_match = predicted == expected
        has_error = original != expected

        if exact_match:
            status = "PASS"
            failure_type = ""
        elif not has_error:
            status = "FAIL"
            failure_type = "Overcorrection"
        elif not changed:
            status = "FAIL"
            failure_type = "Missed correction"
        else:
            status = "FAIL"
            failure_type = "Non-exact correction"

        results.append({
            "test_id": test_id,
            "original_sentence": original,
            "expected_correction": expected,
            "predicted_correction": predicted,
            "error_category": category,
            "has_error": has_error,
            "changed": changed,
            "exact_match": exact_match,
            "status": status,
            "failure_type": failure_type,
            "latency_seconds": round(latency, 4),
        })

        print(f"\nTest {test_id}: {status}")
        print("Original: ", original)
        print("Expected: ", expected)
        print("Predicted:", predicted)
        print(f"Latency:   {latency:.3f}s")

    return engine, loading_time, results


def generate_summary(engine,loading_time,results,experiment="T5 baseline",configuration="Pretrained T5 without safeguards",
    model_config=None,):
    """Calculate baseline performance and latency statistics."""

    total = len(results)

    passed = sum(row["exact_match"] for row in results)

    incorrect_sentences = [
        row for row in results if row["has_error"]
    ]

    control_sentences = [
        row for row in results if not row["has_error"]
    ]

    corrected = sum(
        row["exact_match"] for row in incorrect_sentences
    )

    overcorrected = sum(
        row["changed"] for row in control_sentences
    )

    missed = sum(
        row["failure_type"] == "Missed correction"
        for row in results
    )

    latencies = [
        row["latency_seconds"] for row in results
    ]

    return {
        "experiment": experiment,
        "configuration": configuration,
        "evaluation_type": "Illustrative development smoke test",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
        },
        "model": {
            "name": engine.model_name,
            "device": getattr(engine, "device", "Not reported"),
            "loading_time_seconds": round(loading_time, 4),
            **(
                model_config if model_config is not None else {
                    "num_beams": 4,
                    "do_sample": False,
                    "max_input_tokens": 512,
                    "max_new_tokens": 512,
                }
            ),
        },
        "performance": {
            "total_test_cases": total,
            "passed": passed,
            "failed": total - passed,
            "exact_match_accuracy": round(passed / total, 4),
            "incorrect_sentences": len(incorrect_sentences),
            "correct_control_sentences": len(control_sentences),
            "successfully_corrected": corrected,
            "missed_corrections": missed,
            "overcorrected": overcorrected,
            "correction_success_rate": round(
                corrected / len(incorrect_sentences), 4
            ),
            "overcorrection_rate": round(
                overcorrected / len(control_sentences), 4
            ),
        },
        "latency": {
            "total_seconds": round(sum(latencies), 4),
            "mean_seconds": round(mean(latencies), 4),
            "median_seconds": round(median(latencies), 4),
            "min_seconds": min(latencies),
            "max_seconds": max(latencies),
            "first_inference_seconds": latencies[0],
            "mean_excluding_first_seconds": round(
                mean(latencies[1:]), 4
            ),
        },
    }


def save_results(results,summary,output_prefix="t5_baseline",):
    """Save detailed CSV results and JSON summary."""

    csv_path = OUTPUT_DIR / f"{output_prefix}_results.csv"

    json_path = OUTPUT_DIR / f"{output_prefix}_summary.json"

    with csv_path.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=list(results[0].keys())
        )
        writer.writeheader()
        writer.writerows(results)

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4, ensure_ascii=False)

    print("\n=== Baseline Summary ===")
    print(json.dumps(summary, indent=4))

    print("\n=== Generated Files ===")
    print(csv_path)
    print(json_path)


def main():
    engine, loading_time, results = run_baseline()

    summary = generate_summary(
        engine, loading_time, results
    )

    save_results(results, summary)


if __name__ == "__main__":
    main()
