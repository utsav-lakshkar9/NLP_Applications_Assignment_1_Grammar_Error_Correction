"""Display and persist Phase 14D and 14E evaluation reports."""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "nlp"


def main():
    """Print a report from persisted integrated evaluation results."""
    with (RESULTS_DIR / "integrated_evaluation_summary.json").open(
        encoding="utf-8"
    ) as file:
        summary = json.load(file)

    df = pd.read_csv(RESULTS_DIR / "integrated_evaluation_results.csv")

    metrics = [
        "total_test_cases",
        "passed",
        "failed",
        "exact_match_accuracy",
        "successfully_corrected",
        "missed_corrections",
        "non_exact_corrections",
        "overcorrected",
        "correction_success_rate",
        "overcorrection_rate",
    ]

    comparison = pd.DataFrame(
        {
            "Basic T5": {key: summary["basic_t5"][key] for key in metrics},
            "Guarded T5": {key: summary["guarded_t5"][key] for key in metrics},
        }
    )

    columns = [
        "test_id",
        "original_sentence",
        "expected_correction",
        "basic_correction",
        "guarded_correction",
        "guard_reason",
        "guard_impact",
    ]

    affected = df[
        (~df["basic_exact_match"]) | (~df["guarded_exact_match"]) | df["guard_rejected"]
    ]

    context = df[df["test_group"] == "Context-dependent"]

    report = "\n".join(
        [
            "=" * 80,
            "PHASE 14D AND 14E — INTEGRATED EVALUATION REPORT",
            "=" * 80,
            "\nSource experiment timestamp:",
            summary["timestamp_utc"],
            "\n=== Model Configuration ===",
            json.dumps(summary["model"], indent=4),
            "\n=== Execution Environment ===",
            json.dumps(summary["environment"], indent=4),
            "\n=== Phase 14D: Comparative Performance ===",
            comparison.to_string(),
            "\n=== Guard Analysis ===",
            json.dumps(summary["guard_analysis"], indent=4),
            "\n=== Group Performance ===",
            pd.DataFrame(summary["group_performance"]).T.to_string(),
            "\n=== Failed or Guard-Affected Cases ===",
            (
                affected[columns].to_string(index=False)
                if not affected.empty
                else "No failed or rejected cases."
            ),
            "\n=== Phase 14E: Context-dependent Corrections ===",
            context[columns + ["guarded_exact_match"]].to_string(index=False),
            "\n=== Context-dependent Performance ===",
            json.dumps(
                summary["group_performance"]["Context-dependent"],
                indent=4,
            ),
            "\n=== Shared Inference Latency ===",
            json.dumps(
                summary["shared_inference_latency"],
                indent=4,
            ),
            "\n=== Configuration Latency Comparison ===",
            pd.DataFrame(
                {
                    "Basic T5": summary["basic_t5"]["latency"],
                    "Guarded T5": summary["guarded_t5"]["latency"],
                }
            ).to_string(),
            "\n=== Report provenance ===",
            "Generated from persisted experimental results.",
            "No additional model inference was performed.",
            "=" * 80,
        ]
    )

    output_path = RESULTS_DIR / "integrated_evaluation_report.txt"

    output_path.write_text(
        report + "\n",
        encoding="utf-8",
    )

    print(report)
    print(f"\nReport saved: {output_path}")


if __name__ == "__main__":
    main()
