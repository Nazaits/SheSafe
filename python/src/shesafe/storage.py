from __future__ import annotations

import json
from collections import deque
from pathlib import Path

from shesafe.models import MessageEvent


class MessageStore:
    def __init__(self, data_dir: Path, rolling_limit: int = 50) -> None:
        self.data_dir = data_dir
        self.rolling_limit = rolling_limit
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.text_path = self.data_dir / "messages.txt"
        self.jsonl_path = self.data_dir / "messages.jsonl"
        self.seen_path = self.data_dir / "seen_hashes.txt"

    def append(self, event: MessageEvent) -> bool:
        if self._has_seen(event.fingerprint):
            return False

        with self.text_path.open("a", encoding="utf-8") as text_file:
            text_file.write(
                f"[{event.timestamp}] {event.source_app} | {event.sender}: {event.text}\n"
            )

        with self.jsonl_path.open("a", encoding="utf-8") as jsonl_file:
            jsonl_file.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")

        with self.seen_path.open("a", encoding="utf-8") as seen_file:
            seen_file.write(event.fingerprint + "\n")

        return True

    def recent_messages(self) -> list[MessageEvent]:
        if not self.jsonl_path.exists():
            return []

        events: deque[MessageEvent] = deque(maxlen=self.rolling_limit)
        with self.jsonl_path.open("r", encoding="utf-8") as jsonl_file:
            for line in jsonl_file:
                if not line.strip():
                    continue
                payload = json.loads(line)
                events.append(
                    MessageEvent(
                        sender=payload["sender"],
                        text=payload["text"],
                        source_app=payload.get("source_app", "unknown"),
                        timestamp=payload["timestamp"],
                    )
                )
        return list(events)

    def _has_seen(self, fingerprint: str) -> bool:
        if not self.seen_path.exists():
            return False
        return fingerprint in set(self.seen_path.read_text(encoding="utf-8").splitlines())
