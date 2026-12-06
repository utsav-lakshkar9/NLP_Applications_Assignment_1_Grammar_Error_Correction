
"""Prepare structured grammar correction datasets from BEA-2019 M2 files."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data/processed/ABCN.dev.gold.sent.m2"
OUTPUT_DIR = ROOT / "data/processed"


TARGET_CATEGORIES = {
    "VERB:SVA": "Subject-verb agreement",
    "VERB:TENSE": "Verb tense",
    "DET": "Articles and determiners",
    "PREP": "Prepositions",
    "PRON": "Pronoun errors",
    "WO": "Word order",
    "NOUN:NUM": "Noun number",
}


def parse_m2(file_path):
    """Parse source sentences and annotator-specific M2 edits."""
    records = []
    current = None

    with file_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.rstrip("\r\n")

            if line.startswith("S "):
                if current is not None:
                    records.append(current)

                current = {
                    "sentence_id": len(records) + 1,
                    "tokens": line[2:].split(),
                    "annotations": defaultdict(list),
                }

            elif line.startswith("A "):
                if current is None:
                    raise ValueError(
                        f"Annotation without sentence at line {line_number}"
                    )

                fields = line[2:].split("|||")

                if len(fields) != 6:
                    raise ValueError(
                        f"Invalid annotation at line {line_number}"
                    )

                start, end = map(int, fields[0].split())

                edit = {
                    "start": start,
                    "end": end,
                    "category": fields[1],
                    "replacement": fields[2],
                    "annotator_id": fields[5],
                }

                current["annotations"][fields[5]].append(edit)

            elif line.strip():
                raise ValueError(
                    f"Unexpected M2 record at line {line_number}"
                )

    if current is not None:
        records.append(current)

    return records


def get_target_category(category):
    """Map ERRANT categories to assignment-specific categories."""
    prefix, separator, base = category.partition(":")

    if separator and prefix in {"M", "R", "U"}:
        category = base

    return TARGET_CATEGORIES.get(category, "Other")


def get_edit_type(category):
    """Identify the ERRANT edit operation."""
    prefix = category.split(":")[0]

    return {
        "M": "Insertion",
        "R": "Replacement",
        "U": "Deletion",
        "noop": "No operation",
    }.get(prefix, "Unknown")


def validate_edits(tokens, edits):
    """Validate token spans and detect overlapping edits."""
    previous_end = 0

    for edit in sorted(
        edits, key=lambda e: (e["start"], e["end"])
    ):
        start = edit["start"]
        end = edit["end"]

        if not 0 <= start <= end <= len(tokens):
            raise ValueError(f"Invalid token span: {edit}")

        if start < previous_end:
            raise ValueError(f"Overlapping annotation: {edit}")

        previous_end = end


def apply_edits(tokens, edits):
    """Reconstruct the corrected sentence using gold annotations."""
    corrected_tokens = tokens.copy()

    validate_edits(tokens, edits)

    # Apply edits from right to left to preserve token offsets.
    ordered_edits = sorted(
        edits,
        key=lambda e: (e["start"], e["end"]),
        reverse=True,
    )

    for edit in ordered_edits:
        replacement = edit["replacement"]

        if replacement == "-NONE-":
            replacement = ""

        corrected_tokens[
            edit["start"]:edit["end"]
        ] = replacement.split()

    return " ".join(corrected_tokens)


def prepare_dataset(records):
    """
    Generate sentence-level and edit-level datasets.

    The original/corrected sentence-pair structure follows
    the Grammar Correction NN webinar (Nov 2026).

    M2 parsing and gold edit reconstruction are additional
    implementations specific to the BEA-2019 dataset.
    """
    sentence_rows = []
    edit_rows = []

    annotation_counts = Counter()
    target_counts = Counter()

    for record in records:
        tokens = record["tokens"]
        sentence_id = record["sentence_id"]

        original_sentence = " ".join(tokens)

        if not record["annotations"]:
            raise ValueError(
                f"Missing annotations for sentence {sentence_id}"
            )

        # Keep annotations from different annotators separate.
        for annotator_id, annotations in record["annotations"].items():

            annotation_counts.update(
                edit["category"] for edit in annotations
            )

            actual_edits = [
                edit for edit in annotations
                if edit["category"] != "noop"
            ]

            if actual_edits and len(actual_edits) != len(annotations):
                raise ValueError(
                    f"Mixed noop and actual edits: sentence {sentence_id}, "
                    f"annotator {annotator_id}"
                )

            for edit in annotations:
                if edit["category"] == "noop":
                    if (edit["start"], edit["end"]) != (-1, -1):
                        raise ValueError(
                            f"Invalid noop annotation: {edit}"
                        )

            try:
                corrected_sentence = apply_edits(
                    tokens, actual_edits
                )
            except ValueError as exc:
                raise ValueError(
                    f"Sentence {sentence_id}, "
                    f"annotator {annotator_id}: {exc}"
                ) from exc

            error_categories = sorted({
                edit["category"] for edit in actual_edits
            })

            target_categories = sorted({
                get_target_category(edit["category"])
                for edit in actual_edits
                if get_target_category(edit["category"]) != "Other"
            })

            sentence_rows.append({
                "sentence_id": sentence_id,
                "annotator_id": annotator_id,
                "original_sentence": original_sentence,
                "corrected_sentence": corrected_sentence,
                "has_error": bool(actual_edits),
                "error_count": len(actual_edits),
                "error_categories": ";".join(error_categories),
                "target_categories": ";".join(target_categories),
                "token_count": len(tokens),
            })

            for edit in actual_edits:
                start = edit["start"]
                end = edit["end"]
                category = edit["category"]

                target_category = get_target_category(category)

                if target_category != "Other":
                    target_counts[target_category] += 1

                edit_rows.append({
                    "sentence_id": sentence_id,
                    "annotator_id": annotator_id,
                    "start_token": start,
                    "end_token": end,
                    "original_text": " ".join(tokens[start:end]),
                    "replacement_text": (
                        "" if edit["replacement"] == "-NONE-"
                        else edit["replacement"]
                    ),
                    "edit_type": get_edit_type(category),
                    "errant_category": category,
                    "target_category": target_category,
                })

    error_rows = sum(
        row["has_error"] for row in sentence_rows
    )

    sentence_status = defaultdict(list)

    for row in sentence_rows:
        sentence_status[row["sentence_id"]].append(
            row["has_error"]
        )

    summary = {
        "total_source_sentences": len(records),
        "total_sentence_annotator_pairs": len(sentence_rows),
        "total_annotations": sum(annotation_counts.values()),
        "total_actual_edits": len(edit_rows),
        "noop_annotations": annotation_counts["noop"],
        "sentence_pairs_with_errors": error_rows,
        "sentence_pairs_without_errors": (
            len(sentence_rows) - error_rows
        ),
        "unique_sentences_with_any_error": sum(
            any(status) for status in sentence_status.values()
        ),
        "unique_sentences_without_any_error": sum(
            not any(status) for status in sentence_status.values()
        ),
        "target_category_coverage": len(target_counts),
        "target_category_distribution": dict(
            target_counts.most_common()
        ),
        "errant_category_distribution": dict(
            annotation_counts.most_common()
        ),
        "validation": {
            "annotation_format": "PASS",
            "token_span_validation": "PASS",
            "overlapping_edit_validation": "PASS",
            "annotator_separation": "PASS",
            "minimum_four_categories": (
                "PASS" if len(target_counts) >= 4 else "FAIL"
            ),
        },
    }

    assert (
        summary["total_actual_edits"]
        + summary["noop_annotations"]
        == summary["total_annotations"]
    ), "Annotation count mismatch"

    assert sum(
        row["error_count"] for row in sentence_rows
    ) == len(edit_rows), "Edit count mismatch"

    summary["validation"]["annotation_count_consistency"] = "PASS"

    return sentence_rows, edit_rows, summary


def write_csv(file_path, rows):
    """Write structured records to a CSV file."""
    if not rows:
        raise ValueError(f"No records to write: {file_path}")

    with file_path.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Prepare the BEA-2019 grammar correction dataset."
    )

    parser.add_argument(
        "--input", type=Path, default=INPUT_FILE
    )

    parser.add_argument(
        "--output-dir", type=Path, default=OUTPUT_DIR
    )

    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(
            f"M2 dataset not found: {args.input}"
        )

    print("=== BEA-2019 Dataset Preparation ===")
    print(f"Input: {args.input}")

    records = parse_m2(args.input)

    sentences, edits, summary = prepare_dataset(records)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    write_csv(
        args.output_dir / "gec_sentences.csv",
        sentences,
    )

    write_csv(
        args.output_dir / "gec_edits.csv",
        edits,
    )

    summary_path = args.output_dir / "dataset_summary.json"

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4, ensure_ascii=False)

    print(json.dumps(summary, indent=4, ensure_ascii=False))

    print("\n=== Generated Files ===")
    print(args.output_dir / "gec_sentences.csv")
    print(args.output_dir / "gec_edits.csv")
    print(summary_path)

    print("\nDataset preparation completed successfully.")


if __name__ == "__main__":
    main()
