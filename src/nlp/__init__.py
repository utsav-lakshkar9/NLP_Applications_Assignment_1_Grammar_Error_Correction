"""Public interface for the grammar correction package."""


def correct_text(text: str) -> dict:
    """Correct input text using the default NLP pipeline."""
    from .grammar_pipeline import correct_text as run_pipeline

    return run_pipeline(text)


__all__ = ["correct_text"]
