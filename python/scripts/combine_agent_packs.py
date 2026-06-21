"""Combine synthetic generator output with hand-authored agent packs."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from shesafe_ai.categories import RISK_CATEGORIES
from shesafe_ai.schema import parse_training_window


DEFAULT_BASE = ROOT / "data" / "private" / "training_windows_v0.jsonl"
DEFAULT_PACK_DIR = ROOT / "data" / "private" / "agent_packs"
DEFAULT_OUTPUT = ROOT / "data" / "private" / "training_windows_v0.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge agent-authored synthetic data packs.")
    parser.add_argument("--base", default=str(DEFAULT_BASE))
    parser.add_argument("--pack-dir", default=str(DEFAULT_PACK_DIR))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--procedural-count",
        type=int,
        default=24,
        help="Number of procedural baseline records to keep. Use 0 for agent-only.",
    )
    parser.add_argument(
        "--target-count",
        type=int,
        help="Optional total target. If set, procedural count is reduced to fit the target.",
    )
    parser.add_argument("--base-limit", type=int, help="Deprecated alias for --procedural-count.")
    args = parser.parse_args()

    base_path = Path(args.base)
    pack_dir = Path(args.pack_dir)
    output_path = Path(args.output)

    base_records = load_record_array(base_path)
    pack_records = load_pack_records(pack_dir)

    if not pack_records:
        raise SystemExit(f"No agent pack records found in {pack_dir}")

    if args.base_limit is not None:
        base_limit = args.base_limit
    elif args.target_count is not None:
        base_limit = min(args.procedural_count, max(0, args.target_count - len(pack_records)))
    else:
        base_limit = args.procedural_count

    merged = base_records[:base_limit] + pack_records
    merged = normalize_ids(merged)
    validate_records(merged)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(merged, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Wrote {len(merged)} records to {output_path}")
    print(f"  base records kept: {min(base_limit, len(base_records))}")
    print(f"  agent records added: {len(pack_records)}")
    print_summary(merged)


def load_record_array(path: Path) -> list[dict[str, Any]]:
    records = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(records, list):
        raise ValueError(f"{path} must contain a JSON array")
    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise ValueError(f"{path}: item {index} must be a JSON object")
    return records


def load_pack_records(pack_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not pack_dir.exists():
        return records

    for path in sorted(pack_dir.glob("*.json")):
        pack_records = load_record_array(path)
        for record in pack_records:
            record = dict(record)
            record["agent_pack"] = path.stem
            records.append(record)
    return records


def normalize_ids(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, record in enumerate(records, start=1):
        copy = dict(record)
        record_id = str(copy.get("id") or f"synthetic_merged_{index:04d}")
        if record_id in seen:
            record_id = f"{record_id}_{index:04d}"
        seen.add(record_id)
        copy["id"] = record_id
        copy["synthetic"] = True
        copy["language"] = normalize_language(copy.get("language"))
        copy["register"] = normalize_register(copy.get("register"))
        copy["conversation_context"] = normalize_context(copy.get("conversation_context"))
        copy["primary_category"] = normalize_primary_category(copy.get("primary_category"), copy)
        copy["window_message_count"] = len(copy.get("messages", []))
        normalized.append(copy)
    return normalized


def normalize_language(value: Any) -> str:
    text = str(value or "mixed").strip().lower().replace("-", "_").replace(" ", "_")
    if text in {"sr", "sr_latn", "sr_latin", "serbian", "serbian_latin", "serbian_latin"}:
        return "sr_latin"
    if text in {"english", "en_us", "en_gb", "en"}:
        return "en"
    if text in {"mixed", "mix", "serbian_english", "sr_en"}:
        return "mixed"
    return "mixed"


def normalize_register(value: Any) -> str:
    text = str(value or "casual").strip().lower().replace("-", "_").replace(" ", "_")
    if text in {"casual", "slang", "plain", "long_form"}:
        return text
    if text in {"longform", "formal", "reflective"}:
        return "long_form"
    if text in {"neutral", "normal"}:
        return "plain"
    return "casual"


def normalize_context(value: Any) -> str:
    text = str(value or "existing_conversation").strip().lower().replace("-", "_").replace(" ", "_")
    if text in {"from_scratch", "scratch", "new", "new_conversation"}:
        return "from_scratch"
    if text in {"existing", "existing_conversation", "ongoing", "mid_conversation"}:
        return "existing_conversation"
    return "existing_conversation"


def normalize_primary_category(value: Any, record: dict[str, Any]) -> str:
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if text in {"safe", "safe_normal", "normal"}:
        return "safe"
    if text in set(RISK_CATEGORIES):
        return text
    if text in {"mixed", "mixed_escalation", "combined", "combined_secrecy_isolation"}:
        return "mixed"

    labels = record.get("labels", {})
    if not isinstance(labels, dict):
        return "mixed"
    positives = [category for category in RISK_CATEGORIES if labels.get(category)]
    if not positives:
        return "safe"
    if len(positives) == 1:
        return positives[0]
    return "mixed"


def validate_records(records: list[dict[str, Any]]) -> None:
    for index, record in enumerate(records, start=1):
        parse_training_window(record, fallback_id=f"record_{index}")
        messages = record.get("messages")
        if not isinstance(messages, list):
            raise ValueError(f"{record.get('id', index)} is missing messages")
        if not 20 <= len(messages) <= 50:
            raise ValueError(
                f"{record.get('id', index)} has {len(messages)} messages; expected 20-50"
            )
        labels = record.get("labels", {})
        if not isinstance(labels, dict):
            raise ValueError(f"{record.get('id', index)} is missing labels")
        for category in RISK_CATEGORIES:
            labels.setdefault(category, 0)


def print_summary(records: list[dict[str, Any]]) -> None:
    primary = Counter(str(record.get("primary_category", "unknown")) for record in records)
    languages = Counter(str(record.get("language", "unknown")) for record in records)
    registers = Counter(str(record.get("register", "unknown")) for record in records)
    contexts = Counter(str(record.get("conversation_context", "unknown")) for record in records)
    labels = Counter()
    lengths = [len(record["messages"]) for record in records]
    for record in records:
        for category, value in record["labels"].items():
            if value:
                labels[category] += 1

    print(
        "  message counts: "
        f"min={min(lengths)} max={max(lengths)} avg={sum(lengths) / len(lengths):.1f}"
    )
    print(f"  primary: {dict(sorted(primary.items()))}")
    print(f"  languages: {dict(sorted(languages.items()))}")
    print(f"  registers: {dict(sorted(registers.items()))}")
    print(f"  contexts: {dict(sorted(contexts.items()))}")
    print(f"  positive labels: {dict(sorted(labels.items()))}")


if __name__ == "__main__":
    main()
