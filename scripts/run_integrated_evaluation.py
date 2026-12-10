
"""Compare basic and guarded T5 using shared model candidates."""

import csv
import json
import platform
import sys

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import torch
import transformers


ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_t5_baseline import TEST_CASES as BASELINE_CASES

from src.nlp.correction_engine import GrammarCorrectionEngine
from src.nlp.grammar_pipeline import GrammarCorrectionPipeline


OUTPUT_DIR = ROOT / "results" / "nlp"


CONTEXT_CASES = [
    (
        "The list of items are ready.",
        "The list of items is ready.",
        "Subject-verb agreement",
    ),
    (
        "The items on the list is ready.",
        "The items on the list are ready.",
        "Subject-verb agreement",
    ),
    (
        "Each of the students have a book.",
        "Each of the students has a book.",
        "Subject-verb agreement",
    ),
    (
        "The students in the classroom has a book.",
        "The students in the classroom have a book.",
        "Subject-verb agreement",
    ),
]


ADDITIONAL_CASES = [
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
    (
        "Him is my best friend.",
        "He is my best friend.",
        "Pronouns",
    ),
    (
        "She is reading book.",
        "She is reading a book.",
        "Articles/determiners",
    ),
]


CONTROL_SENTENCES = [
    "Utsav submitted the report yesterday.",
    "The cost is 500 rupees.",
    "She does not like cricket.",
    "The NLP model is ready.",
    "Please contact user@example.com.",
    "John likes Mary.",
]


def build_test_cases():
    """Combine baseline and additional development cases."""

    cases = []

    groups = [
        ("Baseline", BASELINE_CASES),
        ("Context-dependent", CONTEXT_CASES),
        ("Additional grammar", ADDITIONAL_CASES),
        (
            "Meaning preservation",
            [
                (sentence, sentence, "Correct control")
                for sentence in CONTROL_SENTENCES
            ],
        ),
    ]

    for group, group_cases in groups:
        for original, expected, category in group_cases:
            cases.append({
                "test_id": len(cases) + 1,
                "test_group": group,
                "original_sentence": original,
                "expected_correction": expected,
                "error_category": category,
                "has_error": original != expected,
            })

    return cases


class SharedCandidateEngine:
    """Replay one actual T5 candidate in both configurations."""

    def __init__(self, model_name):
        self.model_name = model_name
        self.original = None
        self.candidate = None

    def set_candidate(self, original, candidate):
        self.original = original
        self.candidate = candidate

    def correct_sentence(self, sentence):
        if sentence != self.original:
            raise ValueError(
                "Replay input does not match the generated candidate."
            )

        return self.candidate


def validate_response(response):
    """Validate offsets, explanations and JSON serialization."""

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

    try:
        json.dumps(response, allow_nan=False)
        serializable = True

    except (TypeError, ValueError):
        serializable = False

    return {
        "offsets_valid": offsets_valid,
        "explanations_valid": explanations_valid,
        "json_serializable": serializable,
    }


def evaluate_configuration(pipeline, original):
    """Evaluate a pipeline using the shared model candidate."""

    start = perf_counter()

    response = pipeline.correct_text(original)

    processing_latency = perf_counter() - start

    if len(response["results"]) != 1:
        raise ValueError(
            "Expected one sentence per evaluation case."
        )

    return response, processing_latency


def get_failure_type(original, expected, predicted):
    """Categorize deviations from the reference correction."""

    if predicted == expected:
        return ""

    if original == expected:
        return "Overcorrection"

    if predicted == original:
        return "Missed correction"

    return "Non-exact correction"


def run_evaluation():
    """Run T5 once per case and compare both configurations."""

    start = perf_counter()

    model = GrammarCorrectionEngine()

    loading_time = perf_counter() - start

    shared_engine = SharedCandidateEngine(
        model_name=model.model_name
    )

    start = perf_counter()

    basic_pipeline = GrammarCorrectionPipeline(
        engine=shared_engine,
        enable_guard=False,
    )

    guarded_pipeline = GrammarCorrectionPipeline(
        engine=shared_engine,
        enable_guard=True,
    )

    pipeline_loading_time = perf_counter() - start

    print("Model:", model.model_name)
    print("Device:", model.device)
    print(f"Model loading: {loading_time:.4f}s")
    print(
        f"Pipeline initialization: "
        f"{pipeline_loading_time:.4f}s"
    )

    results = []
    detailed_responses = []

    for case in build_test_cases():

        original = case["original_sentence"]
        expected = case["expected_correction"]

        start = perf_counter()

        candidate = model.correct_sentence(original)

        inference_latency = perf_counter() - start

        shared_engine.set_candidate(
            original,
            candidate,
        )

        # Alternate evaluation order to reduce systematic
        # first-configuration timing bias.
        if case["test_id"] % 2:
            basic, basic_latency = evaluate_configuration(
                basic_pipeline,
                original,
            )

            guarded, guarded_latency = evaluate_configuration(
                guarded_pipeline,
                original,
            )

        else:
            guarded, guarded_latency = evaluate_configuration(
                guarded_pipeline,
                original,
            )

            basic, basic_latency = evaluate_configuration(
                basic_pipeline,
                original,
            )

        basic_prediction = basic["corrected_text"]
        guarded_prediction = guarded["corrected_text"]

        basic_exact = basic_prediction == expected
        guarded_exact = guarded_prediction == expected

        guard_decision = guarded["results"][0]["guard"]

        rejected = not guard_decision["accepted"]

        if guarded_exact and not basic_exact:
            impact = "Improved"

        elif basic_exact and not guarded_exact:
            impact = "Degraded"

        elif basic_prediction != guarded_prediction:
            impact = "Changed without exact-match improvement"

        else:
            impact = "Unchanged"

        basic_checks = validate_response(basic)
        guarded_checks = validate_response(guarded)

        row = {
            **case,
            "model_candidate": candidate,
            "basic_correction": basic_prediction,
            "guarded_correction": guarded_prediction,
            "basic_exact_match": basic_exact,
            "guarded_exact_match": guarded_exact,
            "basic_changed": basic_prediction != original,
            "guarded_changed": guarded_prediction != original,
            "basic_failure_type": get_failure_type(
                original,
                expected,
                basic_prediction,
            ),
            "guarded_failure_type": get_failure_type(
                original,
                expected,
                guarded_prediction,
            ),
            "guard_accepted": guard_decision["accepted"],
            "guard_rejected": rejected,
            "guard_reason": guard_decision["reason"],
            "guard_edit_ratio": guard_decision["edit_ratio"],
            "guard_impact": impact,
            "reference_correct_candidate_rejected": (
                rejected and candidate == expected
            ),
            "non_exact_candidate_rejected": (
                rejected and candidate != expected
            ),
            "basic_error_count": basic["summary"]["total_errors"],
            "guarded_error_count": guarded["summary"]["total_errors"],
            "basic_response_valid": all(basic_checks.values()),
            "guarded_response_valid": all(guarded_checks.values()),
            "inference_seconds": round(inference_latency, 6),
            "basic_processing_seconds": round(basic_latency, 6),
            "guarded_processing_seconds": round(guarded_latency, 6),
            "basic_estimated_total_seconds": round(
                inference_latency + basic_latency, 6
            ),
            "guarded_estimated_total_seconds": round(
                inference_latency + guarded_latency, 6
            ),
        }

        results.append(row)

        detailed_responses.append({
            "test_id": case["test_id"],
            "test_group": case["test_group"],
            "expected_correction": expected,
            "model_candidate": candidate,
            "basic_response": basic,
            "guarded_response": guarded,
            "basic_checks": basic_checks,
            "guarded_checks": guarded_checks,
        })

        print(
            f"\nTest {case['test_id']}: "
            f"{case['test_group']}"
        )
        print("Original: ", original)
        print("Expected: ", expected)
        print("Basic:    ", basic_prediction)
        print("Guarded:  ", guarded_prediction)
        print("Guard:    ", guard_decision["reason"])
        print("Impact:   ", impact)

    return (
        model,
        loading_time,
        pipeline_loading_time,
        results,
        detailed_responses,
    )


def configuration_metrics(results, prefix):
    """Calculate comparable exact-match performance metrics."""

    incorrect = [
        row for row in results
        if row["has_error"]
    ]

    controls = [
        row for row in results
        if not row["has_error"]
    ]

    passed = sum(
        row[f"{prefix}_exact_match"]
        for row in results
    )

    successfully_corrected = sum(
        row[f"{prefix}_exact_match"]
        for row in incorrect
    )

    overcorrected = sum(
        row[f"{prefix}_changed"]
        for row in controls
    )

    missed = sum(
        row[f"{prefix}_failure_type"]
        == "Missed correction"
        for row in incorrect
    )

    non_exact = sum(
        row[f"{prefix}_failure_type"]
        == "Non-exact correction"
        for row in incorrect
    )

    processing_latencies = [
        row[f"{prefix}_processing_seconds"]
        for row in results
    ]

    total_latencies = [
        row[f"{prefix}_estimated_total_seconds"]
        for row in results
    ]

    return {
        "total_test_cases": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "exact_match_accuracy": round(
            passed / len(results), 4
        ),
        "incorrect_sentences": len(incorrect),
        "correct_control_sentences": len(controls),
        "successfully_corrected": successfully_corrected,
        "missed_corrections": missed,
        "non_exact_corrections": non_exact,
        "overcorrected": overcorrected,
        "correction_success_rate": round(
            successfully_corrected / len(incorrect), 4
        ),
        "overcorrection_rate": round(
            overcorrected / len(controls), 4
        ),
        "all_responses_valid": all(
            row[f"{prefix}_response_valid"]
            for row in results
        ),
        "latency": {
            "mean_processing_seconds": round(
                mean(processing_latencies), 6
            ),
            "median_processing_seconds": round(
                median(processing_latencies), 6
            ),
            "mean_estimated_total_seconds": round(
                mean(total_latencies), 6
            ),
            "median_estimated_total_seconds": round(
                median(total_latencies), 6
            ),
            "mean_estimated_warm_seconds": round(
                mean(total_latencies[1:]), 6
            ),
        },
    }


def group_metrics(results):
    """Calculate exact-match results by development test group."""

    groups = list(dict.fromkeys(
        row["test_group"]
        for row in results
    ))

    summary = {}

    for group in groups:
        subset = [
            row for row in results
            if row["test_group"] == group
        ]

        basic_passed = sum(
            row["basic_exact_match"]
            for row in subset
        )

        guarded_passed = sum(
            row["guarded_exact_match"]
            for row in subset
        )

        summary[group] = {
            "total_cases": len(subset),
            "basic_passed": basic_passed,
            "guarded_passed": guarded_passed,
            "basic_exact_match_accuracy": round(
                basic_passed / len(subset), 4
            ),
            "guarded_exact_match_accuracy": round(
                guarded_passed / len(subset), 4
            ),
        }

    return summary


def generate_summary(
    model,
    loading_time,
    pipeline_loading_time,
    results,
):
    """Generate a comparative experiment summary."""

    basic = configuration_metrics(
        results,
        "basic",
    )

    guarded = configuration_metrics(
        results,
        "guarded",
    )

    rejected = sum(
        row["guard_rejected"]
        for row in results
    )

    correct_candidates = sum(
        row["model_candidate"] == row["expected_correction"]
        for row in results
    )

    correct_candidates_rejected = sum(
        row["reference_correct_candidate_rejected"]
        for row in results
    )

    inference_latencies = [
        row["inference_seconds"]
        for row in results
    ]

    return {
        "experiment": "Basic versus guarded T5",
        "evaluation_type": (
            "Integrated development evaluation"
        ),
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "environment": {
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "python_version": platform.python_version(),
            "torch_version": str(torch.__version__),
            "transformers_version": transformers.__version__,
        },
        "model": {
            "name": model.model_name,
            "device": model.device,
            "num_beams": 4,
            "do_sample": False,
            "max_input_tokens": 512,
            "max_new_tokens": 512,
            "loading_time_seconds": round(
                loading_time, 6
            ),
            "pipeline_initialization_seconds": round(
                pipeline_loading_time, 6
            ),
        },
        "methodology": {
            "shared_model_candidates": True,
            "model_inferences_per_case": 1,
            "spelling_enabled": False,
            "guard_max_edit_ratio": 0.45,
            "single_reference_exact_match": True,
            "formal_unseen_evaluation": False,
        },
        "basic_t5": basic,
        "guarded_t5": guarded,
        "guard_analysis": {
            "total_candidates": len(results),
            "accepted": len(results) - rejected,
            "rejected": rejected,
            "rejection_rate": round(
                rejected / len(results), 4
            ),
            "reference_correct_candidates": correct_candidates,
            "reference_correct_candidates_rejected": (
                correct_candidates_rejected
            ),
            "reference_based_false_rejection_rate": (
                round(
                    correct_candidates_rejected
                    / correct_candidates,
                    4,
                )
                if correct_candidates
                else None
            ),
            "non_exact_candidates_rejected": sum(
                row["non_exact_candidate_rejected"]
                for row in results
            ),
            "improved_cases": sum(
                row["guard_impact"] == "Improved"
                for row in results
            ),
            "degraded_cases": sum(
                row["guard_impact"] == "Degraded"
                for row in results
            ),
            "impact_distribution": dict(Counter(
                row["guard_impact"]
                for row in results
            )),
            "decision_distribution": dict(Counter(
                row["guard_reason"]
                for row in results
            )),
            "exact_match_change_percentage_points": round(
                (
                    guarded["passed"] - basic["passed"]
                ) / len(results) * 100,
                4,
            ),
            "overcorrections_prevented": sum(
                not row["has_error"]
                and row["basic_changed"]
                and not row["guarded_changed"]
                for row in results
            ),
        },
        "shared_inference_latency": {
            "total_seconds": round(
                sum(inference_latencies), 6
            ),
            "mean_seconds": round(
                mean(inference_latencies), 6
            ),
            "median_seconds": round(
                median(inference_latencies), 6
            ),
            "first_inference_seconds": inference_latencies[0],
            "mean_excluding_first_seconds": round(
                mean(inference_latencies[1:]), 6
            ),
        },
        "group_performance": group_metrics(results),
    }


def save_results(results, summary, detailed_responses):
    """Persist all comparative experimental results."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = (
        OUTPUT_DIR / "integrated_evaluation_results.csv"
    )

    summary_path = (
        OUTPUT_DIR / "integrated_evaluation_summary.json"
    )

    responses_path = (
        OUTPUT_DIR / "integrated_evaluation_responses.json"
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

    with summary_path.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    with responses_path.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            detailed_responses,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    print("\n=== Integrated Evaluation Summary ===")
    print(json.dumps(summary, indent=4))

    print("\n=== Generated Files ===")
    print(csv_path)
    print(summary_path)
    print(responses_path)


def main():
    (
        model,
        loading_time,
        pipeline_loading_time,
        results,
        detailed_responses,
    ) = run_evaluation()

    summary = generate_summary(
        model,
        loading_time,
        pipeline_loading_time,
        results,
    )

    save_results(
        results,
        summary,
        detailed_responses,
    )


if __name__ == "__main__":
    main()
