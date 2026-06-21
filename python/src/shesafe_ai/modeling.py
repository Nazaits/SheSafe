"""Hugging Face inference wrapper for SheSafe risk models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from shesafe_ai.categories import RISK_CATEGORIES


class RiskDetector:
    """Load a fine-tuned multi-label classifier and return risk probabilities."""

    def __init__(
        self,
        model_dir: str | Path,
        max_length: int = 512,
        truncation_side: str = "left",
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Install ML dependencies first: python -m pip install -r requirements.txt"
            ) from exc

        self._torch = torch
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.tokenizer.truncation_side = truncation_side
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.eval()

        id2label = getattr(self.model.config, "id2label", None) or {}
        self.categories = _labels_from_config(id2label)

    def predict_text(self, text: str) -> dict[str, float]:
        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        with self._torch.no_grad():
            logits = self.model(**encoded).logits[0]
            probabilities = self._torch.sigmoid(logits).tolist()
        return {
            category: float(probabilities[index])
            for index, category in enumerate(self.categories)
        }


def _labels_from_config(id2label: dict[Any, Any]) -> tuple[str, ...]:
    if not id2label:
        return RISK_CATEGORIES

    labels: list[str] = []
    for index in range(len(id2label)):
        label = id2label.get(index, id2label.get(str(index)))
        if not isinstance(label, str):
            return RISK_CATEGORIES
        labels.append(label)
    return tuple(labels)
