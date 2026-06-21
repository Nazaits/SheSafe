"""Fine-tune a Hugging Face sequence classifier for multi-label risk detection."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any

from shesafe_ai.categories import RISK_CATEGORIES
from shesafe_ai.schema import load_training_windows
from shesafe_ai.windows import format_chat_window


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a SheSafe risk detector.")
    parser.add_argument("--train", required=True, help="Training windows JSON/JSONL path.")
    parser.add_argument("--eval", help="Optional validation windows JSON/JSONL path.")
    parser.add_argument("--model-name", default="FacebookAI/xlm-roberta-base")
    parser.add_argument("--output-dir", default="models/risk-detector")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument(
        "--truncation-side",
        choices=("left", "right"),
        default="left",
        help="Use left to preserve the latest messages when a window exceeds max length.",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Debug escape hatch. By default training refuses to run without CUDA.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = train_model(
        train_path=Path(args.train),
        eval_path=Path(args.eval) if args.eval else None,
        model_name=args.model_name,
        output_dir=Path(args.output_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        truncation_side=args.truncation_side,
        require_cuda=not args.allow_cpu,
        seed=args.seed,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def train_model(
    train_path: Path,
    eval_path: Path | None,
    model_name: str,
    output_dir: Path,
    epochs: float,
    batch_size: int,
    learning_rate: float,
    max_length: int,
    truncation_side: str,
    require_cuda: bool,
    seed: int,
) -> dict[str, Any]:
    try:
        import torch
        from sklearn.metrics import f1_score, precision_score, recall_score
        from torch.utils.data import DataLoader
        from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Install ML dependencies first: python -m pip install -r requirements.txt"
        ) from exc

    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    torch.manual_seed(seed)
    cuda_available = torch.cuda.is_available()
    if require_cuda and not cuda_available:
        raise RuntimeError(
            "CUDA is not available in this PyTorch environment. Refusing to train on CPU. "
            "Install a CUDA-enabled PyTorch build and verify "
            "`python -c \"import torch; print(torch.cuda.is_available())\"` prints True. "
            "Use --allow-cpu only for tiny debugging runs, not model training."
        )
    device = torch.device("cuda" if cuda_available else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.truncation_side = truncation_side
    train_dataset = _tokenized_dataset(torch, tokenizer, train_path, max_length)
    eval_dataset = _tokenized_dataset(torch, tokenizer, eval_path, max_length) if eval_path else None

    config = AutoConfig.from_pretrained(
        model_name,
        num_labels=len(RISK_CATEGORIES),
        problem_type="multi_label_classification",
        id2label={index: label for index, label in enumerate(RISK_CATEGORIES)},
        label2id={label: index for index, label in enumerate(RISK_CATEGORIES)},
    )
    model = AutoModelForSequenceClassification.from_pretrained(model_name, config=config)
    model.to(device)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    eval_loader = (
        DataLoader(eval_dataset, batch_size=batch_size, shuffle=False)
        if eval_dataset is not None
        else None
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    epoch_count = math.ceil(epochs)
    best_state = None
    best_micro_f1 = -1.0
    history: list[dict[str, Any]] = []

    for epoch in range(epoch_count):
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total_loss += float(loss.detach().cpu())

            if step == 1 or step % 10 == 0 or step == len(train_loader):
                print(
                    f"epoch {epoch + 1}/{epoch_count} "
                    f"step {step}/{len(train_loader)} "
                    f"loss {float(loss.detach().cpu()):.4f}",
                    flush=True,
                )

        epoch_summary: dict[str, Any] = {
            "epoch": epoch + 1,
            "train_loss": total_loss / max(1, len(train_loader)),
        }
        if eval_loader is not None:
            metrics = evaluate_model(
                torch=torch,
                model=model,
                loader=eval_loader,
                device=device,
                f1_score=f1_score,
                precision_score=precision_score,
                recall_score=recall_score,
            )
            epoch_summary["eval"] = metrics
            if metrics["micro_f1"] > best_micro_f1:
                best_micro_f1 = metrics["micro_f1"]
                best_state = copy.deepcopy(model.state_dict())
            print(
                f"epoch {epoch + 1}/{epoch_count} eval "
                f"micro_f1 {metrics['micro_f1']:.4f} "
                f"macro_f1 {metrics['macro_f1']:.4f}",
                flush=True,
            )
        history.append(epoch_summary)

    if best_state is not None:
        model.load_state_dict(best_state)

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    _write_categories(output_dir)

    return {
        "model_name": model_name,
        "output_dir": str(output_dir),
        "device": str(device),
        "train_windows": len(train_dataset),
        "eval_windows": len(eval_dataset) if eval_dataset is not None else 0,
        "epochs": epoch_count,
        "batch_size": batch_size,
        "history": history,
    }


def _tokenized_dataset(
    torch: Any,
    tokenizer: Any,
    path: Path,
    max_length: int,
) -> Any:
    windows = load_training_windows(path)
    texts = [format_chat_window(window.messages) for window in windows]
    labels = [[window.labels[category] for category in RISK_CATEGORIES] for window in windows]
    encodings = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
    )

    class RiskWindowDataset(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return len(labels)

        def __getitem__(self, index: int) -> dict[str, Any]:
            item = {
                key: torch.tensor(value[index])
                for key, value in encodings.items()
            }
            item["labels"] = torch.tensor(labels[index], dtype=torch.float32)
            return item

    return RiskWindowDataset()


def evaluate_model(
    torch: Any,
    model: Any,
    loader: Any,
    device: Any,
    f1_score: Any,
    precision_score: Any,
    recall_score: Any,
) -> dict[str, float]:
    model.eval()
    all_predictions = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            labels = batch["labels"].cpu().numpy()
            inputs = {key: value.to(device) for key, value in batch.items()}
            logits = model(**inputs).logits
            probabilities = torch.sigmoid(logits).cpu().numpy()
            predictions = (probabilities >= 0.5).astype(int)
            all_predictions.append(predictions)
            all_labels.append(labels.astype(int))

    import numpy as np

    labels_array = np.concatenate(all_labels, axis=0)
    predictions_array = np.concatenate(all_predictions, axis=0)
    return {
        "micro_f1": f1_score(labels_array, predictions_array, average="micro", zero_division=0),
        "macro_f1": f1_score(labels_array, predictions_array, average="macro", zero_division=0),
        "micro_precision": precision_score(
            labels_array,
            predictions_array,
            average="micro",
            zero_division=0,
        ),
        "micro_recall": recall_score(
            labels_array,
            predictions_array,
            average="micro",
            zero_division=0,
        ),
    }


def _write_categories(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "risk_categories.json"
    path.write_text(
        json.dumps({"categories": list(RISK_CATEGORIES)}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
