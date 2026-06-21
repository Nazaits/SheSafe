"""Command-line prediction for saved conversation events."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from shesafe_ai.alerts import build_alert
from shesafe_ai.heuristics import heuristic_scores
from shesafe_ai.modeling import RiskDetector
from shesafe_ai.schema import load_events
from shesafe_ai.windows import dedupe_events, format_chat_window, latest_window


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict SheSafe risk scores.")
    parser.add_argument("--input", required=True, help="JSONL conversation events path.")
    parser.add_argument("--username", required=True, help="Conversation username to score.")
    parser.add_argument("--model-dir", help="Fine-tuned model directory.")
    parser.add_argument("--max-messages", type=int, default=40)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument(
        "--truncation-side",
        choices=("left", "right"),
        default="left",
        help="Use left to preserve the latest messages when a window exceeds max length.",
    )
    parser.add_argument(
        "--heuristic",
        action="store_true",
        help="Use the tiny rule baseline instead of a fine-tuned model.",
    )
    args = parser.parse_args()

    events = dedupe_events(load_events(args.input))
    messages = latest_window(events, username=args.username, max_messages=args.max_messages)
    if not messages:
        raise SystemExit(f"No messages found for username {args.username!r}")

    text = format_chat_window(messages)
    if args.heuristic:
        probabilities = heuristic_scores(text)
    else:
        if not args.model_dir:
            raise SystemExit("Provide --model-dir or use --heuristic for the demo baseline.")
        probabilities = RiskDetector(
            Path(args.model_dir),
            max_length=args.max_length,
            truncation_side=args.truncation_side,
        ).predict_text(text)

    alert = build_alert(probabilities)
    payload = {
        "username": args.username,
        "window_size": len(messages),
        "probabilities": probabilities,
        "alert": {
            "level": alert.level,
            "triggered_categories": alert.triggered_categories,
            "message": alert.message,
        },
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
