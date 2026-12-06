
"""LLM-based spelling and grammar correction using Ollama."""

import requests

from .preprocessing import preprocess_text


DEFAULT_MODEL = "qwen2.5:3b"
DEFAULT_OLLAMA_URL = "http://localhost:11434"

ALLOWED_MODELS = frozenset({
    DEFAULT_MODEL,
})


def validate_model(model: str) -> None:
    """Reject unapproved models before initiating inference."""
    if model not in ALLOWED_MODELS:
        raise ValueError(
            f"Model '{model}' is not approved for inference. "
            f"Allowed models: {', '.join(sorted(ALLOWED_MODELS))}"
        )

def check_spelling_grammar(
    sentence: str,
    model: str = DEFAULT_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    timeout: int = 60,
) -> str:
    """
    Perform spelling and grammar correction using Ollama.

    Adapted from the Spelling and Grammar Correction LLM
    webinar (November 2026).

    Enhancements:
    - Grammar-preserving preprocessing.
    - Meaning preservation instructions.
    - Overcorrection prevention instructions.
    - Deterministic generation settings.
    - Request timeout and structured exception handling.
    """
    validate_model(model)
    sentence = preprocess_text(sentence)

    if not sentence:
        return ""

    # Adapted from the webinar's prompt construction.
    prompt = f"""Please perform spell check and grammar check
on the following sentence.

Follow these rules:
- Correct only grammatical and spelling errors.
- Preserve the original meaning.
- Preserve names, numbers and factual information.
- Do not unnecessarily paraphrase the sentence.
- If the sentence is correct, return it unchanged.
- Provide only the corrected sentence without explanations.

Sentence:
{sentence}

Corrected sentence:"""

    # Adapted from the webinar's request payload.
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0,
            "seed": 42,
            "num_predict": 512,
        },
    }

    try:
        # Reuse the webinar's Ollama REST API integration.
        response = requests.post(
            f"{ollama_url.rstrip('/')}/api/generate",
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=timeout,
        )

        response.raise_for_status()

        result = response.json()

        corrected_text = result.get("response", "").strip()

        if not corrected_text:
            raise RuntimeError(
                "Ollama returned an empty correction."
            )

        return corrected_text

    except requests.exceptions.ConnectionError as exc:
        raise RuntimeError(
            "Could not connect to Ollama. "
            "Ensure the Ollama server is running."
        ) from exc

    except requests.exceptions.Timeout as exc:
        raise RuntimeError(
            "Ollama grammar correction request timed out."
        ) from exc

    except requests.exceptions.JSONDecodeError as exc:
        raise RuntimeError(
            "Invalid JSON response from Ollama."
        ) from exc

    except requests.exceptions.RequestException as exc:
        raise RuntimeError(
            f"Ollama request failed: {exc}"
        ) from exc


class LLMCorrector:
    """Provide a configurable LLM grammar correction interface."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        ollama_url: str = DEFAULT_OLLAMA_URL,
        timeout: int = 60,
    ):
        validate_model(model_name)

        self.model_name = model_name
        self.ollama_url = ollama_url
        self.timeout = timeout        

    def correct_sentence(self, sentence: str) -> str:
        """Return the corrected sentence."""
        return check_spelling_grammar(
            sentence=sentence,
            model=self.model_name,
            ollama_url=self.ollama_url,
            timeout=self.timeout,
        )
