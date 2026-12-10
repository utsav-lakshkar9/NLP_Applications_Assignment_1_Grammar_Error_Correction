
"""Run NLP regression tests and persist execution reports."""

import json
import platform
import subprocess
import sys
import xml.etree.ElementTree as ET
import re

from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "results" / "nlp"


def parse_test_results(xml_path):
    """Extract test outcomes from the JUnit XML report."""

    root = ET.parse(xml_path).getroot()

    test_cases = root.findall(".//testcase")

    counts = {
        "passed": 0,
        "failed": 0,
        "errors": 0,
        "skipped": 0,
        "expected_failures": 0,
        "unexpected_passes": 0,
    }

    failures = []
    expected_failures = []

    for case in test_cases:
        name = case.get("name", "")
        class_name = case.get("classname", "")

        failure = case.find("failure")
        error = case.find("error")
        skipped = case.find("skipped")

        if failure is not None:
            counts["failed"] += 1

            failures.append({
                "test": name,
                "class": class_name,
                "message": failure.get("message", ""),
            })

        elif error is not None:
            counts["errors"] += 1

            failures.append({
                "test": name,
                "class": class_name,
                "message": error.get("message", ""),
            })

        elif skipped is not None:
            if skipped.get("type") == "pytest.xfail":
                counts["expected_failures"] += 1

                expected_failures.append({
                    "test": name,
                    "class": class_name,
                    "reason": skipped.get("message", ""),
                })

            else:
                counts["skipped"] += 1

        else:
            counts["passed"] += 1

    return {
        "total_test_cases": len(test_cases),
        **counts,
        "failure_details": failures,
        "expected_failure_details": expected_failures,
    }


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    text_path = OUTPUT_DIR / "nlp_test_results.txt"
    xml_path = OUTPUT_DIR / "nlp_test_results.xml"
    summary_path = OUTPUT_DIR / "nlp_test_summary.json"
    coverage_path = OUTPUT_DIR / "nlp_test_coverage.json"

    # Remove previous generated reports to avoid reading
    # stale results if the new test execution fails.
    for path in (
        text_path,
        xml_path,
        summary_path,
        coverage_path,
    ):
        path.unlink(missing_ok=True)

    command = [
        sys.executable,
        "-m",
        "pytest",
        "tests/test_nlp_engine.py",
        "-v",
        "-ra",
        "--color=no",
        f"--junitxml={xml_path}",
        "--cov=src.nlp",
        "--cov-report=term-missing",
        f"--cov-report=json:{coverage_path}",
    ]

    print("=== NLP Automated Testing ===")
    print("Python:", sys.version.split()[0])
    print("Platform:", platform.platform())
    print("Command:", " ".join(command))

    start = perf_counter()

    output_lines = []

    with text_path.open(
        "w",
        encoding="utf-8",
    ) as log:

        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        for line in process.stdout:
            print(line, end="")

            log.write(line)
            log.flush()

            output_lines.append(line)

        return_code = process.wait()

    elapsed = perf_counter() - start

    summary = {
        "experiment": "NLP automated regression testing",
        "phase": "14F",
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "environment": {
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "python_version": platform.python_version(),
        },
        "configuration": {
            "model_inference": "Mock correction engine",
            "actual_errant_classifier": True,
            "actual_correction_guard": True,
            "spelling_dictionary": "Synthetic fixture",
        },
        "execution": {
            "exit_code": return_code,
            "duration_seconds": round(elapsed, 4),
            "successful": return_code == 0,
        },
    }

    if xml_path.is_file():
        summary["test_results"] = parse_test_results(
            xml_path
        )

        # JUnit XML can represent non-strict XPASS
        # as ordinary passed cases. Preserve the
        # authoritative terminal summary separately.
        terminal_summary = [
            line.strip()
            for line in output_lines
            if line.startswith("=")
            and any(
                word in line
                for word in (
                    " passed",
                    " failed",
                    " xfailed",
                    " xpassed",
                    " skipped",
                    " error",
                )
            )
        ]

        summary["pytest_terminal_summary"] = (
            terminal_summary[-1]
            if terminal_summary
            else None
        )

        # JUnit XML may count non-strict XPASS as PASSED.
        # Reconcile the aggregate counts with pytest's terminal summary.
        if terminal_summary:
            terminal_counts = dict(
                (status, int(count))
                for count, status in re.findall(
                    r"\b(\d+)\s+"
                    r"(xpassed|xfailed|passed|failed|skipped|errors?)\b",
                    terminal_summary[-1],
                )
            )

            results = summary["test_results"]

            results["passed"] = terminal_counts.get(
                "passed", 0
            )

            results["unexpected_passes"] = terminal_counts.get(
                "xpassed", 0
            )

            results["expected_failures"] = terminal_counts.get(
                "xfailed", 0
            )
        
    else:
        summary["test_results"] = None

    if coverage_path.is_file():
        with coverage_path.open(
            encoding="utf-8"
        ) as file:
            coverage = json.load(file)

        summary["coverage"] = {
            "overall": coverage["totals"],
            "modules": {
                name: details["summary"]
                for name, details
                in coverage["files"].items()
            },
        }

    else:
        summary["coverage"] = None

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n=== Generated Test Artifacts ===")

    for path in (
        text_path,
        xml_path,
        summary_path,
        coverage_path,
    ):
        if path.is_file():
            print(path)

    print(f"\nTest execution exit code: {return_code}")
    print(f"Total execution time: {elapsed:.4f}s")

    return return_code


if __name__ == "__main__":
    sys.exit(main())
