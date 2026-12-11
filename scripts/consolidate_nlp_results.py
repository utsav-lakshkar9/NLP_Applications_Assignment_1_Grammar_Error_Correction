"""Consolidate NLP experimental results without rerunning inference."""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "nlp"


def load_summary(prefix):
    """Load the persisted JSON summary for an experiment prefix."""
    path = RESULTS_DIR / f"{prefix}_summary.json"

    with path.open(encoding="utf-8") as file:
        return json.load(file)


def save_csv(filename, rows):
    """Write comparison rows to CSV and return the output path."""
    path = RESULTS_DIR / filename

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)

    return path


def save_json(filename, data):
    """Write summary data to JSON and return the output path."""
    path = RESULTS_DIR / filename

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
        )

    return path


def build_model_comparison(summaries):
    """Build model performance and latency rows from baseline summaries."""
    configurations = [
        ("t5_baseline", "T5 Base", "Primary"),
        ("qwen2_5_3b_baseline", "Qwen 2.5 3B", "Alternative"),
        ("llm_baseline", "TinyLlama", "Rejected"),
    ]

    rows = []

    for prefix, label, decision in configurations:
        summary = summaries[prefix]

        performance = summary["performance"]
        latency = summary["latency"]

        rows.append(
            {
                "model": label,
                "model_identifier": summary["model"]["name"],
                "total_cases": performance["total_test_cases"],
                "exact_matches": performance["passed"],
                "exact_match_accuracy": (performance["exact_match_accuracy"]),
                "correction_success_rate": (performance["correction_success_rate"]),
                "overcorrection_rate": (performance["overcorrection_rate"]),
                "mean_latency_seconds": latency["mean_seconds"],
                "median_latency_seconds": latency["median_seconds"],
                "warm_mean_latency_seconds": (latency["mean_excluding_first_seconds"]),
                "first_inference_seconds": (latency["first_inference_seconds"]),
                "deployment_decision": decision,
                "source": f"{prefix}_summary.json",
            }
        )

    return rows


def build_experiment_comparison(summaries):
    """Collect component and pipeline metrics from saved summaries."""
    rows = []

    def add(
        experiment,
        evaluation_type,
        metric,
        passed,
        total,
        source,
        notes,
    ):
        """Append an experiment metric row with its calculated success rate."""
        rows.append(
            {
                "experiment": experiment,
                "evaluation_type": evaluation_type,
                "metric": metric,
                "passed": passed,
                "total": total,
                "rate": round(passed / total, 6),
                "source": source,
                "notes": notes,
            }
        )

    experiments = [
        (
            "error_classification",
            "ERRANT classification",
            "Gold-pair development test",
            "Category agreement",
            "One category-label disagreement.",
        ),
        (
            "spelling_evaluation",
            "Spelling safeguards",
            "Controlled dictionary test",
            "Test pass rate",
            "Synthetic dictionary; suggestions only.",
        ),
        (
            "guard_v1_evaluation",
            "Correction guard V1",
            "Controlled candidate-pair test",
            "Decision agreement",
            "Historical guard configuration.",
        ),
        (
            "guard_evaluation",
            "Correction guard V2",
            "Controlled candidate-pair test",
            "Decision agreement",
            "Final guard configuration.",
        ),
        (
            "pipeline_smoke_test",
            "Integrated pipeline",
            "Controlled model-output test",
            "Test pass rate",
            "Mock model; actual NLP components.",
        ),
    ]

    for prefix, label, kind, metric, notes in experiments:
        summary = summaries[prefix]

        add(
            label,
            kind,
            metric,
            summary["passed"],
            summary["total_test_cases"],
            f"{prefix}_summary.json",
            notes,
        )

    integrated = summaries["integrated_evaluation"]

    for key, label in [
        ("basic_t5", "Basic T5"),
        ("guarded_t5", "Guarded T5"),
    ]:
        result = integrated[key]

        add(
            label,
            "Actual model inference",
            "Exact-match accuracy",
            result["passed"],
            result["total_test_cases"],
            "integrated_evaluation_summary.json",
            "Shared candidates; development evaluation.",
        )

    context = integrated["group_performance"]["Context-dependent"]

    add(
        "Context-dependent correction",
        "Actual model inference",
        "Exact-match accuracy",
        context["guarded_passed"],
        context["total_cases"],
        "integrated_evaluation_summary.json",
        "Sentence-level context.",
    )

    guard = summaries["guard_evaluation"]

    add(
        "Unsafe candidate rejection",
        "Controlled candidate-pair test",
        "Rejection rate",
        guard["true_rejections"],
        guard["expected_rejections"],
        "guard_evaluation_summary.json",
        "Does not establish general semantic safety.",
    )

    tests = summaries["nlp_test"]["test_results"]

    ordinary_total = (
        tests["total_test_cases"]
        - tests["expected_failures"]
        - tests["unexpected_passes"]
        - tests["skipped"]
    )

    add(
        "Automated regression testing",
        "Unit and integration tests",
        "Ordinary test pass rate",
        tests["passed"],
        ordinary_total,
        "nlp_test_summary.json",
        (
            f'{tests["expected_failures"]} documented '
            "expected failures excluded from denominator."
        ),
    )

    return rows


def build_consolidated_summary(
    summaries,
    models,
    experiments,
):
    """Assemble development metrics, configuration and limitations."""
    integrated = summaries["integrated_evaluation"]
    testing = summaries["nlp_test"]

    modules = testing["coverage"]["modules"]

    excluded_modules = {
        "src/nlp/correction_engine.py",
        "src/nlp/llm_corrector.py",
    }

    targeted_modules = {
        name: metrics
        for name, metrics in modules.items()
        if name not in excluded_modules
    }

    covered = sum(metrics["covered_lines"] for metrics in targeted_modules.values())

    statements = sum(metrics["num_statements"] for metrics in targeted_modules.values())

    basic_latency = integrated["basic_t5"]["latency"]
    guarded_latency = integrated["guarded_t5"]["latency"]

    overhead = (
        guarded_latency["mean_processing_seconds"]
        - basic_latency["mean_processing_seconds"]
    )

    overhead_percentage = overhead / basic_latency["mean_estimated_total_seconds"] * 100

    return {
        "experiment": "Consolidated NLP development results",
        "phase": "14G",
        "group_id": 160,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": {
            "generated_from_existing_results": True,
            "additional_model_inference": False,
            "formal_unseen_evaluation": False,
            "source_files": [f"{prefix}_summary.json" for prefix in summaries],
        },
        "model_comparison": models,
        "experiment_comparison": experiments,
        "selected_configuration": {
            "model": integrated["model"]["name"],
            "guard_enabled": True,
            "guard_max_edit_ratio": (integrated["methodology"]["guard_max_edit_ratio"]),
            "num_beams": integrated["model"]["num_beams"],
            "do_sample": integrated["model"]["do_sample"],
            "max_input_tokens": (integrated["model"]["max_input_tokens"]),
            "max_new_tokens": (integrated["model"]["max_new_tokens"]),
            "error_classifier": "ERRANT",
            "spelling_enabled_by_default": False,
            "spelling_automatic_correction": False,
            "public_interface": "src.nlp.correct_text",
            "device_priority": ["cuda", "mps", "cpu"],
        },
        "integrated_evaluation": {
            "basic_t5": integrated["basic_t5"],
            "guarded_t5": integrated["guarded_t5"],
            "guard_analysis": integrated["guard_analysis"],
            "group_performance": (integrated["group_performance"]),
            "guard_processing_overhead_ms": round(
                overhead * 1000,
                4,
            ),
            "estimated_total_latency_increase_percentage": (
                round(overhead_percentage, 4)
            ),
        },
        "automated_testing": {
            "results": testing["test_results"],
            "terminal_summary": (testing["pytest_terminal_summary"]),
            "overall_coverage": (testing["coverage"]["overall"]),
            "targeted_application_coverage": {
                "covered_lines": covered,
                "num_statements": statements,
                "percent_covered": round(
                    covered / statements * 100,
                    4,
                ),
                "excluded_modules": sorted(excluded_modules),
            },
            "module_coverage": modules,
        },
        "known_limitations": [
            "Development datasets are small and overlapping.",
            "Exact match uses a single reference correction.",
            "ERRANT category ambiguity may affect agreement.",
            "Guard accepted all actual T5 candidates in the "
            "integrated development evaluation.",
            "Ambiguous noun-number changes may alter meaning.",
            "Negation counts do not guarantee scope preservation.",
            "Spelling evaluation uses a synthetic dictionary.",
            "Mock-based regression tests do not exercise " "actual model generation.",
            "Formal unseen evaluation remains a separate task.",
        ],
    }


def main():
    """Combine persisted development metrics into comparison reports."""
    prefixes = [
        "t5_baseline",
        "llm_baseline",
        "qwen2_5_3b_baseline",
        "error_classification",
        "spelling_evaluation",
        "guard_v1_evaluation",
        "guard_evaluation",
        "pipeline_smoke_test",
        "integrated_evaluation",
        "nlp_test",
    ]

    summaries = {prefix: load_summary(prefix) for prefix in prefixes}

    models = build_model_comparison(summaries)

    experiments = build_experiment_comparison(summaries)

    summary = build_consolidated_summary(
        summaries,
        models,
        experiments,
    )

    paths = [
        save_csv(
            "consolidated_model_comparison.csv",
            models,
        ),
        save_csv(
            "consolidated_experiment_results.csv",
            experiments,
        ),
        save_json(
            "consolidated_nlp_summary.json",
            summary,
        ),
    ]

    print("=== Phase 14G: Consolidated NLP Results ===")

    print("\nModel comparison:")

    for model in models:
        print(
            f'{model["model"]}: '
            f'{model["exact_match_accuracy"]:.2%} | '
            f'{model["mean_latency_seconds"] * 1000:.2f} ms | '
            f'{model["deployment_decision"]}'
        )

    print("\nExperimental results:")

    for experiment in experiments:
        print(
            f'{experiment["experiment"]}: '
            f'{experiment["passed"]}/'
            f'{experiment["total"]} '
            f'({experiment["rate"]:.2%})'
        )

    print("\nSelected configuration:")

    print(
        json.dumps(
            summary["selected_configuration"],
            indent=4,
        )
    )

    print("\nGenerated artifacts:")

    for path in paths:
        print(path)

    print("\nNo additional model inference performed.")


if __name__ == "__main__":
    main()
