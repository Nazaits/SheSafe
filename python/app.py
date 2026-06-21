from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from shesafe.analyzer import RiskAnalyzer
from shesafe.companion import CatCompanion
from shesafe.models import MessageEvent
from shesafe.storage import MessageStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SheSafe prototype: store chat messages and flag risky interactions."
    )
    parser.add_argument("--sender", default="unknown", help="Who sent the message.")
    parser.add_argument("--app", default="demo", help="Source app name, e.g. WhatsApp.")
    parser.add_argument("--message", help="Single message to ingest.")
    parser.add_argument("--file", help="Text file with one message per line to ingest.")
    parser.add_argument(
        "--data-dir",
        default=str(ROOT / "data" / "local"),
        help="Directory used for local prototype storage.",
    )
    parser.add_argument(
        "--show-buffer",
        action="store_true",
        help="Print the recent rolling context after ingesting.",
    )
    return parser


def ingest_event(
    store: MessageStore,
    analyzer: RiskAnalyzer,
    companion: CatCompanion,
    event: MessageEvent,
) -> None:
    stored = store.append(event)
    if not stored:
        print("Duplicate event skipped.")
        return

    recent_messages = store.recent_messages()
    assessment = analyzer.assess(recent_messages)
    print(f"\nStored: {event.sender}: {event.text}")
    print(f"Risk: {assessment.level.upper()} ({assessment.score}/100)")

    if assessment.reasons:
        print("Signals:")
        for reason in assessment.reasons:
            print(f"- {reason}")

    print(f"Companion: {companion.respond(assessment)}")


def iter_file_messages(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    store = MessageStore(Path(args.data_dir))
    analyzer = RiskAnalyzer()
    companion = CatCompanion()

    if args.message:
        ingest_event(
            store,
            analyzer,
            companion,
            MessageEvent(sender=args.sender, text=args.message, source_app=args.app),
        )

    if args.file:
        for text in iter_file_messages(Path(args.file)):
            ingest_event(
                store,
                analyzer,
                companion,
                MessageEvent(sender=args.sender, text=text, source_app=args.app),
            )

    if not args.message and not args.file:
        print("Interactive mode. Type a message and press Enter. Ctrl+C to exit.")
        try:
            while True:
                text = input("\nMessage> ").strip()
                if text:
                    ingest_event(
                        store,
                        analyzer,
                        companion,
                        MessageEvent(sender=args.sender, text=text, source_app=args.app),
                    )
        except KeyboardInterrupt:
            print("\nBye.")

    if args.show_buffer:
        print("\nRecent rolling buffer:")
        for message in store.recent_messages():
            print(f"- {message.sender}: {message.text}")


if __name__ == "__main__":
    main()
