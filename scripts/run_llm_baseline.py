"""Run and record webinar-based LLM grammar correction experiments."""

import argparse
import sys
from pathlib import Path

from scripts.run_t5_baseline import (  # noqa: E402
    generate_summary,
    run_baseline,
    save_results,
)
from src.nlp.llm_corrector import (  # noqa: E402
    ALLOWED_MODELS,
    DEFAULT_MODEL,
    LLMCorrector,
)

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    """Run the selected local LLM baseline and save its metrics."""
    parser = argparse.ArgumentParser(
        description="Evaluate Ollama-based grammar correction."
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        choices=sorted(ALLOWED_MODELS),
        help="Approved Ollama model name",
    )

    parser.add_argument(
        "--ollama-url",
        default="http://localhost:11434",
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
    )

    parser.add_argument(
        "--output-prefix",
        default="qwen2_5_3b_baseline",
    )

    args = parser.parse_args()
    # Protect historical experiment results.
    if args.output_prefix == "llm_baseline":
        parser.error(
            "The llm_baseline prefix is reserved for " "historical TinyLlama results."
        )

    def create_engine():
        """Construct the selected local LLM correction engine."""
        return LLMCorrector(
            model_name=args.model,
            ollama_url=args.ollama_url,
            timeout=args.timeout,
        )

    engine, loading_time, results = run_baseline(engine_factory=create_engine)

    summary = generate_summary(
        engine=engine,
        loading_time=loading_time,
        results=results,
        experiment="LLM baseline",
        configuration=(
            "Webinar-based Ollama grammar correction "
            "without external correction safeguards"
        ),
        model_config={
            "backend": "Ollama",
            "temperature": 0,
            "seed": 42,
            "num_predict": 512,
            "timeout_seconds": args.timeout,
            "prompt_based_safeguards": True,
        },
    )

    # Ollama loads model weights during the first request,
    # not when the Python wrapper is initialized.
    summary["model"]["initialization_time_seconds"] = summary["model"].pop(
        "loading_time_seconds"
    )

    summary["model"]["initialization_note"] = (
        "Python wrapper initialization only. "
        "First inference may include Ollama model loading."
    )

    save_results(
        results=results,
        summary=summary,
        output_prefix=args.output_prefix,
    )


if __name__ == "__main__":
    main()
