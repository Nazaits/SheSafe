"""Evaluate a fine-tuned SheSafe risk detector on held-out windows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from shesafe_ai.categories import RISK_CATEGORIES
from shesafe_ai.modeling import RiskDetector
from shesafe_ai.schema import TrainingWindow, load_training_windows
from shesafe_ai.windows import format_chat_window


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a SheSafe risk detector.")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--test", required=True, help="Held-out test windows JSON/JSONL path.")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--truncation-side", choices=("left", "right"), default="left")
    parser.add_argument("--predictions-out", help="Optional JSON file for per-window predictions.")
    args = parser.parse_args()

    windows = load_training_windows(args.test)
    detector = RiskDetector(
        args.model_dir,
        max_length=args.max_length,
        truncation_side=args.truncation_side,
    )
    predictions = predict_windows(detector, windows)
    metrics = compute_metrics(windows, predictions, threshold=args.threshold)
    payload = {
        "model_dir": args.model_dir,
        "test_path": args.test,
        "threshold": args.threshold,
        "num_windows": len(windows),
        "metrics": metrics,
    }

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if args.predictions_out:
        write_predictions(Path(args.predictions_out), windows, predictions, threshold=args.threshold)


def predict_windows(
    detector: RiskDetector,
    windows: list[TrainingWindow],
) -> list[dict[str, float]]:
    predictions: list[dict[str, float]] = []
    for window in windows:
        text = format_chat_window(window.messages)
        predictions.append(detector.predict_text(text))
    return predictions


def compute_metrics(
    windows: list[TrainingWindow],
    predictions: list[dict[str, float]],
    threshold: float = 0.5,
) -> dict[str, Any]:
    if len(windows) != len(predictions):
        raise ValueError("windows and predictions must have the same length")
    if not windows:
        raise ValueError("Cannot evaluate an empty dataset")

    per_label: dict[str, dict[str, float]] = {}
    total_tp = total_fp = total_fn = 0
    exact_matches = 0

    for category in RISK_CATEGORIES:
        tp = fp = fn = tn = 0
        for window, scores in zip(windows, predictions, strict=True):
            expected = window.labels[category] >= 0.5
            predicted = scores.get(category, 0.0) >= threshold
            if expected and predicted:
                tp += 1
            elif not expected and predicted:
                fp += 1
            elif expected and not predicted:
                fn += 1
            else:
                tn += 1

        total_tp += tp
        total_fp += fp
        total_fn += fn
        per_label[category] = metric_block(tp, fp, fn, tn)

    for window, scores in zip(windows, predictions, strict=True):
        expected_set = {category for category, value in window.labels.items() if value >= 0.5}
        predicted_set = {
            category
            for category in RISK_CATEGORIES
            if scores.get(category, 0.0) >= threshold
        }
        if expected_set == predicted_set:
            exact_matches += 1

    macro_f1 = sum(label_metrics["f1"] for label_metrics in per_label.values()) / len(per_label)
    micro = metric_block(total_tp, total_fp, total_fn, tn=0)
    return {
        "micro_precision": micro["precision"],
        "micro_recall": micro["recall"],
        "micro_f1": micro["f1"],
        "macro_f1": macro_f1,
        "exact_match": exact_matches / len(windows),
        "per_label": per_label,
    }


def metric_block(tp: int, fp: int, fn: int, tn: int) -> dict[str, float]:
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    accuracy = safe_div(tp + tn, tp + fp + fn + tn)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
    }


def safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def write_predictions(
    path: Path,
    windows: list[TrainingWindow],
    predictions: list[dict[str, float]],
    threshold: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for window, scores in zip(windows, predictions, strict=True):
        rows.append(
            {
                "id": window.id,
                "expected": window.labels,
                "probabilities": scores,
                "predicted": {
                    category: int(scores.get(category, 0.0) >= threshold)
                    for category in RISK_CATEGORIES
                },
            }
        )
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
