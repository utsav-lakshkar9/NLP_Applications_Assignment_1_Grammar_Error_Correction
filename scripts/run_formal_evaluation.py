"""Evaluate basic and guarded T5 on a frozen formal test dataset."""

import csv
import hashlib
import json
import platform
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from time import perf_counter

from scripts.run_integrated_evaluation import (
    SharedCandidateEngine,
    evaluate_configuration,
    get_failure_type,
    validate_response,
)
from src.nlp.correction_engine import GrammarCorrectionEngine
from src.nlp.error_classifier import get_annotator
from src.nlp.grammar_pipeline import GrammarCorrectionPipeline

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "evaluation" / "test_sentences.json"
OUTPUT_DIR = ROOT / "results" / "evaluation"

EXPECTED_SHA256 = "22563d46ce2cd82ff99e67a7d9f557953" "154c5627ae917b122b2a23ff33a46ec"

CONFIGURATIONS = ("basic", "guarded")


def load_dataset():
    """Load and validate the frozen evaluation dataset."""

    content = DATASET_PATH.read_bytes()
    fingerprint = hashlib.sha256(content).hexdigest()

    if fingerprint != EXPECTED_SHA256:
        raise ValueError("The frozen evaluation dataset has changed.")

    cases = json.loads(content)

    if len(cases) != 40:
        raise ValueError("Expected exactly 40 evaluation cases.")

    if len({case["id"] for case in cases}) != 40:
        raise ValueError("Duplicate evaluation IDs detected.")

    if len({case["original"] for case in cases}) != 40:
        raise ValueError("Duplicate evaluation inputs detected.")

    incorrect = sum(case["original"] != case["reference"] for case in cases)

    if incorrect != 28:
        raise ValueError("Expected 28 incorrect sentences.")

    for case in cases:
        is_control = case["category"] == "correct_control"
        unchanged = case["original"] == case["reference"]

        if is_control != unchanged:
            raise ValueError(f"Inconsistent control label: {case['id']}")

    return cases


def extract_edits(original, corrected):
    """Extract ERRANT token spans and replacement strings."""

    if original == corrected:
        return Counter()

    annotator = get_annotator()

    original_doc = annotator.parse(original, tokenise=True)
    corrected_doc = annotator.parse(corrected, tokenise=True)

    edits = annotator.annotate(
        original_doc,
        corrected_doc,
    )

    return Counter(
        (
            edit.o_start,
            edit.o_end,
            edit.c_str,
        )
        for edit in edits
    )


def calculate_edit_counts(gold_edits, predicted_edits):
    """Count matching, incorrect and missed edits."""

    return {
        "tp": sum((gold_edits & predicted_edits).values()),
        "fp": sum((predicted_edits - gold_edits).values()),
        "fn": sum((gold_edits - predicted_edits).values()),
    }


def safe_divide(numerator, denominator):
    """Return zero when a metric denominator is zero."""

    return numerator / denominator if denominator else 0.0


def calculate_prf(tp, fp, fn):
    """Calculate edit-level precision, recall and F0.5."""

    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)

    f05 = safe_divide(
        1.25 * precision * recall,
        0.25 * precision + recall,
    )

    return {
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f0_5": round(f05, 6),
    }


def serialize_edits(edits):
    """Convert edit counters into JSON-compatible records."""

    return [
        {
            "start_token": start,
            "end_token": end,
            "replacement": replacement,
            "count": count,
        }
        for (start, end, replacement), count in edits.items()
    ]


def evaluate_prediction(case, response, gold_edits):
    """Score one configuration against the frozen reference."""

    original = case["original"]
    reference = case["reference"]
    predicted = response["corrected_text"]

    predicted_edits = extract_edits(original, predicted)

    counts = calculate_edit_counts(
        gold_edits,
        predicted_edits,
    )

    return {
        "prediction": predicted,
        "exact_match": predicted == reference,
        "changed": predicted != original,
        "failure_type": get_failure_type(
            original,
            reference,
            predicted,
        ),
        "predicted_edit_count": sum(predicted_edits.values()),
        **counts,
        "response_valid": all(validate_response(response).values()),
        "predicted_edits": serialize_edits(predicted_edits),
    }


def evaluate_case(case, model, shared_engine, pipelines):
    """Generate one T5 candidate and score both configurations."""

    original = case["original"]
    reference = case["reference"]

    gold_edits = extract_edits(original, reference)

    if original != reference and not gold_edits:
        raise ValueError(f"No reference edits extracted for {case['id']}.")

    start = perf_counter()
    candidate = model.correct_sentence(original)
    inference_seconds = perf_counter() - start

    shared_engine.set_candidate(original, candidate)

    row = {
        **case,
        "has_error": original != reference,
        "gold_edit_count": sum(gold_edits.values()),
        "model_candidate": candidate,
        "inference_seconds": round(inference_seconds, 6),
    }

    details = {
        **case,
        "gold_edits": serialize_edits(gold_edits),
        "model_candidate": candidate,
    }

    for name, pipeline in pipelines.items():
        response, processing_seconds = evaluate_configuration(
            pipeline,
            original,
        )

        metrics = evaluate_prediction(
            case,
            response,
            gold_edits,
        )

        for key, value in metrics.items():
            if key != "predicted_edits":
                row[f"{name}_{key}"] = value

        row[f"{name}_processing_seconds"] = round(
            processing_seconds,
            6,
        )

        details[name] = {
            "response": response,
            "evaluation": metrics,
        }

    guard = details["guarded"]["response"]["results"][0]["guard"]

    row["guard_accepted"] = guard["accepted"]
    row["guard_reason"] = guard["reason"]
    row["guard_edit_ratio"] = guard["edit_ratio"]

    row["guard_changed_output"] = row["basic_prediction"] != row["guarded_prediction"]

    if row["guarded_exact_match"] and not row["basic_exact_match"]:
        row["guard_impact"] = "Improved"

    elif row["basic_exact_match"] and not row["guarded_exact_match"]:
        row["guard_impact"] = "Degraded"

    elif row["guard_changed_output"]:
        row["guard_impact"] = "Changed without exact-match improvement"

    else:
        row["guard_impact"] = "Unchanged"

    return row, details


def configuration_metrics(rows, name):
    """Calculate corpus-level metrics for one configuration."""

    tp = sum(row[f"{name}_tp"] for row in rows)
    fp = sum(row[f"{name}_fp"] for row in rows)
    fn = sum(row[f"{name}_fn"] for row in rows)

    incorrect = [row for row in rows if row["has_error"]]
    controls = [row for row in rows if not row["has_error"]]

    exact_matches = sum(row[f"{name}_exact_match"] for row in rows)

    corrected = sum(row[f"{name}_exact_match"] for row in incorrect)

    overcorrected = sum(row[f"{name}_changed"] for row in controls)

    missed = sum(not row[f"{name}_changed"] for row in incorrect)

    return {
        "total_sentences": len(rows),
        "incorrect_sentences": len(incorrect),
        "correct_controls": len(controls),
        "gold_edits": tp + fn,
        "predicted_edits": tp + fp,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        **calculate_prf(tp, fp, fn),
        "exact_matches": exact_matches,
        "exact_match_accuracy": round(safe_divide(exact_matches, len(rows)), 6),
        "successfully_corrected": corrected,
        "correction_success_rate": round(safe_divide(corrected, len(incorrect)), 6),
        "missed_corrections": missed,
        "non_exact_corrections": (len(incorrect) - corrected - missed),
        "overcorrected_controls": overcorrected,
        "overcorrection_rate": round(safe_divide(overcorrected, len(controls)), 6),
        "control_preservation_rate": round(
            safe_divide(
                len(controls) - overcorrected,
                len(controls),
            ),
            6,
        ),
        "all_responses_valid": all(row[f"{name}_response_valid"] for row in rows),
        "mean_processing_seconds": round(
            mean(row[f"{name}_processing_seconds"] for row in rows),
            6,
        ),
    }


def category_metrics(rows):
    """Calculate performance for each intended error category."""

    categories = sorted({row["category"] for row in rows})

    return {
        category: {
            name: configuration_metrics(
                [row for row in rows if row["category"] == category],
                name,
            )
            for name in CONFIGURATIONS
        }
        for category in categories
    }


def guard_metrics(rows):
    """Summarize the observed effect of the correction guard."""

    rejected = sum(not row["guard_accepted"] for row in rows)

    return {
        "total_candidates": len(rows),
        "accepted": len(rows) - rejected,
        "rejected": rejected,
        "rejection_rate": round(safe_divide(rejected, len(rows)), 6),
        "output_changes": sum(row["guard_changed_output"] for row in rows),
        "improved_cases": sum(row["guard_impact"] == "Improved" for row in rows),
        "degraded_cases": sum(row["guard_impact"] == "Degraded" for row in rows),
        "reference_correct_candidates_rejected": sum(
            not row["guard_accepted"] and row["model_candidate"] == row["reference"]
            for row in rows
        ),
        "overcorrections_prevented": sum(
            not row["has_error"] and row["basic_changed"] and not row["guarded_changed"]
            for row in rows
        ),
        "decision_distribution": dict(Counter(row["guard_reason"] for row in rows)),
        "impact_distribution": dict(Counter(row["guard_impact"] for row in rows)),
    }


def generate_summary(model, loading_seconds, rows):
    """Build the formal evaluation summary."""

    return {
        "experiment": "Formal grammatical error correction evaluation",
        "group_id": 160,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "path": "evaluation/test_sentences.json",
            "sha256": EXPECTED_SHA256,
            "total_sentences": len(rows),
            "incorrect_sentences": sum(row["has_error"] for row in rows),
            "correct_controls": sum(not row["has_error"] for row in rows),
            "category_distribution": dict(Counter(row["category"] for row in rows)),
        },
        "environment": {
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "python_version": platform.python_version(),
            "torch_version": version("torch"),
            "transformers_version": version("transformers"),
            "errant_version": version("errant"),
            "spacy_version": version("spacy"),
        },
        "model": {
            "name": model.model_name,
            "device": model.device,
            "num_beams": 4,
            "do_sample": False,
            "max_input_tokens": 512,
            "max_new_tokens": 512,
            "loading_seconds": round(loading_seconds, 6),
        },
        "methodology": {
            "shared_model_candidates": True,
            "model_inferences_per_sentence": 1,
            "spelling_enabled": False,
            "guard_max_edit_ratio": 0.45,
            "single_reference": True,
            "edit_matching": ("ERRANT original token span and replacement text"),
            "aggregation": "Corpus-level micro-averaging",
            "beta": 0.5,
            "zero_denominator_policy": "Return zero",
            "overcorrection_definition": ("Any textual change to a correct control"),
            "dataset_provenance": (
                "Newly authored, separate from development examples"
            ),
        },
        "configurations": {
            name: configuration_metrics(rows, name) for name in CONFIGURATIONS
        },
        "category_performance": category_metrics(rows),
        "guard_analysis": guard_metrics(rows),
        "inference_latency": {
            "total_seconds": round(
                sum(row["inference_seconds"] for row in rows),
                6,
            ),
            "mean_seconds": round(
                mean(row["inference_seconds"] for row in rows),
                6,
            ),
        },
    }


def write_csv(filename, rows):
    """Write evaluation records to a CSV file."""

    with (OUTPUT_DIR / filename).open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0]),
        )
        writer.writeheader()
        writer.writerows(rows)


def write_json(filename, data):
    """Write structured evaluation evidence."""

    (OUTPUT_DIR / filename).write_text(
        json.dumps(
            data,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def save_results(rows, details, summary):
    """Persist formal evaluation results and comparisons."""

    write_csv("formal_evaluation_results.csv", rows)

    write_json(
        "formal_evaluation_responses.json",
        details,
    )

    write_json(
        "formal_evaluation_summary.json",
        summary,
    )

    comparison = [
        {
            "configuration": name,
            **summary["configurations"][name],
        }
        for name in CONFIGURATIONS
    ]

    write_csv("configuration_comparison.csv", comparison)


def print_summary(summary):
    """Display the main evaluation metrics."""

    print("\n========== FORMAL EVALUATION SUMMARY ==========")

    for name, metrics in summary["configurations"].items():
        print(f"\nConfiguration: {name.upper()}")

        for key in (
            "tp",
            "fp",
            "fn",
            "precision",
            "recall",
            "f0_5",
            "exact_match_accuracy",
            "correction_success_rate",
            "overcorrection_rate",
            "missed_corrections",
            "non_exact_corrections",
            "all_responses_valid",
        ):
            print(f"{key}: {metrics[key]}")

    print("\nGuard analysis:")

    print(
        json.dumps(
            summary["guard_analysis"],
            indent=4,
        )
    )

    print("\nResults saved to:", OUTPUT_DIR)


def main():
    """Run the formal comparison without overwriting prior results."""

    cases = load_dataset()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_files = (
        "formal_evaluation_results.csv",
        "formal_evaluation_responses.json",
        "formal_evaluation_summary.json",
        "configuration_comparison.csv",
    )

    if any((OUTPUT_DIR / filename).exists() for filename in output_files):
        raise FileExistsError(
            "Formal evaluation results already exist. "
            "Preserve or archive them before rerunning."
        )

    print("Dataset validation: PASS")
    print("Evaluation sentences:", len(cases))
    print("Loading pretrained T5 model...")

    start = perf_counter()
    model = GrammarCorrectionEngine()
    loading_seconds = perf_counter() - start

    shared_engine = SharedCandidateEngine(model_name=model.model_name)

    pipelines = {
        "basic": GrammarCorrectionPipeline(
            engine=shared_engine,
            enable_guard=False,
        ),
        "guarded": GrammarCorrectionPipeline(
            engine=shared_engine,
            enable_guard=True,
        ),
    }

    print("Model:", model.model_name)
    print("Device:", model.device)

    rows = []
    details = []

    for case in cases:
        row, detail = evaluate_case(
            case,
            model,
            shared_engine,
            pipelines,
        )

        rows.append(row)
        details.append(detail)

        print(f"\n{case['id']} | {case['category']}")
        print("Original:", case["original"])
        print("Reference:", case["reference"])
        print("Basic:", row["basic_prediction"])
        print("Guarded:", row["guarded_prediction"])
        print("Guard:", row["guard_reason"])

    summary = generate_summary(
        model,
        loading_seconds,
        rows,
    )

    save_results(rows, details, summary)
    print_summary(summary)


if __name__ == "__main__":
    main()
