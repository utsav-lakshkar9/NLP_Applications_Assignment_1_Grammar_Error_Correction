
"""Pretrained grammar correction engine using T5."""

import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
)

from .preprocessing import preprocess_text


DEFAULT_MODEL = "vennify/t5-base-grammar-correction"


class GrammarCorrectionEngine:
    """Perform grammar correction using pretrained T5."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str | None = None,
    ):
        self.model_name = model_name
        self.device = device or self._get_device()

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name
        )

        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            self.model_name
        ).to(self.device)

        self.model.eval()

    @staticmethod
    def _get_device() -> str:
        """Select the available hardware accelerator."""
        if torch.cuda.is_available():
            return "cuda"

        if torch.backends.mps.is_available():
            return "mps"

        return "cpu"

    @torch.inference_mode()
    def correct_sentence(self, sentence: str) -> str:
        """Generate a corrected version of an input sentence."""
        sentence = preprocess_text(sentence)

        if not sentence:
            return ""

        prompt = f"grammar: {sentence}"

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=False,
        ).to(self.device)

        if inputs["input_ids"].shape[1] > 512:
            raise ValueError(
                "Input exceeds the supported token limit."
            )

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=512,
            num_beams=4,
            do_sample=False,
        )

        corrected = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True,
        ).strip()

        if not corrected:
            raise RuntimeError(
                "Model generated an empty correction."
            )

        return corrected
