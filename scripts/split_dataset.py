"""Create deterministic train/validation/test splits for SheSafe training windows."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from shesafe_ai.categories import RISK_CATEGORIES
from shesafe_ai.schema import load_jsonl, load_training_windows


DEFAULT_INPUT = ROOT / "data" / "private" / "training_windows_v0.jsonl"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "private" / "splits"


def main() -> None:
    parser = argparse.ArgumentParser(description="Split SheSafe windows into train/eval/test.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--eval-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records = load_jsonl(args.input)
    splits = split_records(
        records=records,
        train_ratio=args.train_ratio,
        eval_ratio=args.eval_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, split_records_ in splits.items():
        path = output_dir / f"{split_name}.json"
        path.write_text(
            json.dumps(split_records_, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        load_training_windows(path)

    print(f"Wrote splits to {output_dir}")
    for split_name in ("train", "eval", "test"):
        print_summary(split_name, splits[split_name])


def split_records(
    records: list[dict[str, Any]],
    train_ratio: float,
    eval_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[dict[str, Any]]]:
    if not records:
        raise ValueError("No records to split")
    total_ratio = train_ratio + eval_ratio + test_ratio
    if abs(total_ratio - 1.0) > 0.0001:
        raise ValueError("Split ratios must add up to 1.0")

    rng = random.Random(seed)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[primary_group(record)].append(record)

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "eval": [], "test": []}
    for group_records in groups.values():
        shuffled = list(group_records)
        rng.shuffle(shuffled)
        train_count, eval_count = split_counts(
            count=len(shuffled),
            train_ratio=train_ratio,
            eval_ratio=eval_ratio,
        )
        splits["train"].extend(shuffled[:train_count])
        splits["eval"].extend(shuffled[train_count : train_count + eval_count])
        splits["test"].extend(shuffled[train_count + eval_count :])

    for split_records_ in splits.values():
        rng.shuffle(split_records_)
    return splits


def primary_group(record: dict[str, Any]) -> str:
    value = str(record.get("primary_category") or "").strip()
    if value:
        return value

    labels = record.get("labels", {})
    if not isinstance(labels, dict):
        return "unknown"
    positives = [category for category in RISK_CATEGORIES if labels.get(category)]
    if not positives:
        return "safe"
    if len(positives) == 1:
        return positives[0]
    return "mixed"


def split_counts(count: int, train_ratio: float, eval_ratio: float) -> tuple[int, int]:
    if count == 1:
        return 1, 0
    if count == 2:
        return 1, 1

    train_count = max(1, round(count * train_ratio))
    eval_count = max(1, round(count * eval_ratio))
    if train_count + eval_count >= count:
        train_count = max(1, count - 2)
        eval_count = 1
    return train_count, eval_count


def print_summary(split_name: str, records: list[dict[str, Any]]) -> None:
    primary = Counter(primary_group(record) for record in records)
    labels = Counter()
    lengths = []
    for record in records:
        lengths.append(len(record["messages"]))
        for category, value in record["labels"].items():
            if value:
                labels[category] += 1

    print(
        f"{split_name}: {len(records)} records, "
        f"messages min={min(lengths)} max={max(lengths)} avg={sum(lengths) / len(lengths):.1f}"
    )
    print(f"  primary: {dict(sorted(primary.items()))}")
    print(f"  labels: {dict(sorted(labels.items()))}")


if __name__ == "__main__":
    main()
