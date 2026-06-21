"""Data loading and validation helpers for chat events and training windows."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterable

from shesafe_ai.categories import RISK_CATEGORIES


@dataclass(frozen=True)
class ChatMessage:
    sender: str
    message: str


@dataclass(frozen=True)
class ConversationEvent:
    username: str
    sender: str
    message: str
    timestamp: str | None = None
    source: str | None = None
    message_id: str | None = None


@dataclass(frozen=True)
class TrainingWindow:
    id: str
    messages: list[ChatMessage]
    labels: dict[str, float]


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    stripped_text = text.strip()
    if not stripped_text:
        return []

    if stripped_text.startswith("["):
        try:
            array_records = json.loads(stripped_text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} is not valid JSON") from exc
        if not isinstance(array_records, list):
            raise ValueError(f"{path} must contain a JSON array or JSONL objects")
        for index, record in enumerate(array_records, start=1):
            if not isinstance(record, dict):
                raise ValueError(f"{path}: item {index} must be a JSON object")
        return array_records

    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            record = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number} is not valid JSON") from exc
        if not isinstance(record, dict):
            raise ValueError(f"{path}:{line_number} must contain a JSON object")
        records.append(record)
    return records


def normalize_sender(sender: str) -> str:
    value = sender.strip().lower()
    if value in {"me", "self", "user", "mine"}:
        return "me"
    if value in {"them", "other", "partner", "friend", "sender"}:
        return "them"
    raise ValueError(f"Unsupported sender value: {sender!r}")


def parse_message(record: dict[str, Any]) -> ChatMessage:
    sender = record.get("sender")
    message = record.get("message")
    if not isinstance(sender, str) or not sender.strip():
        raise ValueError("Message is missing a non-empty 'sender'")
    if not isinstance(message, str) or not message.strip():
        raise ValueError("Message is missing a non-empty 'message'")
    return ChatMessage(sender=normalize_sender(sender), message=message.strip())


def parse_event(record: dict[str, Any]) -> ConversationEvent:
    username = record.get("username")
    if not isinstance(username, str) or not username.strip():
        raise ValueError("Conversation event is missing a non-empty 'username'")
    message = parse_message(record)
    return ConversationEvent(
        username=username.strip(),
        sender=message.sender,
        message=message.message,
        timestamp=_optional_str(record.get("timestamp")),
        source=_optional_str(record.get("source")),
        message_id=_optional_str(record.get("message_id")),
    )


def parse_labels(record: dict[str, Any]) -> dict[str, float]:
    labels = record.get("labels")
    if not isinstance(labels, dict):
        raise ValueError("Training window is missing a 'labels' object")

    parsed: dict[str, float] = {}
    for category in RISK_CATEGORIES:
        value = labels.get(category, 0.0)
        if isinstance(value, bool):
            value = float(value)
        if isinstance(value, int | float):
            score = float(value)
        else:
            raise ValueError(f"Label {category!r} must be numeric")
        if score < 0.0 or score > 1.0:
            raise ValueError(f"Label {category!r} must be between 0 and 1")
        parsed[category] = score
    return parsed


def parse_training_window(record: dict[str, Any], fallback_id: str) -> TrainingWindow:
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("Training window is missing a non-empty 'messages' list")

    window_id = record.get("id", fallback_id)
    if not isinstance(window_id, str) or not window_id.strip():
        raise ValueError("Training window id must be a non-empty string")

    return TrainingWindow(
        id=window_id.strip(),
        messages=[parse_message(message) for message in messages],
        labels=parse_labels(record),
    )


def load_events(path: str | Path) -> list[ConversationEvent]:
    return [parse_event(record) for record in load_jsonl(path)]


def load_training_windows(path: str | Path) -> list[TrainingWindow]:
    windows: list[TrainingWindow] = []
    for index, record in enumerate(load_jsonl(path), start=1):
        try:
            windows.append(parse_training_window(record, fallback_id=f"window_{index}"))
        except ValueError as exc:
            raise ValueError(f"{path}: window {index}: {exc}") from exc
    return windows


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def ensure_known_categories(probabilities: dict[str, float]) -> dict[str, float]:
    return {category: float(probabilities.get(category, 0.0)) for category in RISK_CATEGORIES}


def iter_text(records: Iterable[ChatMessage]) -> Iterable[str]:
    for record in records:
        yield record.message
