"""Conversation window construction and formatting."""

from __future__ import annotations

from collections.abc import Iterable

from shesafe_ai.schema import ChatMessage, ConversationEvent


def format_chat_window(messages: Iterable[ChatMessage]) -> str:
    lines: list[str] = []
    for message in messages:
        speaker = "ME" if message.sender == "me" else "THEM"
        lines.append(f"[{speaker}] {message.message}")
    return "\n".join(lines)


def latest_window(
    events: Iterable[ConversationEvent],
    username: str,
    max_messages: int = 40,
) -> list[ChatMessage]:
    if max_messages <= 0:
        raise ValueError("max_messages must be positive")

    filtered = [
        ChatMessage(sender=event.sender, message=event.message)
        for event in events
        if event.username == username
    ]
    return filtered[-max_messages:]


def event_fingerprint(event: ConversationEvent) -> str:
    stable_id = event.message_id or ""
    return "|".join(
        [
            event.username,
            event.sender,
            event.message,
            event.timestamp or "",
            event.source or "",
            stable_id,
        ]
    )


def dedupe_events(events: Iterable[ConversationEvent]) -> list[ConversationEvent]:
    seen: set[str] = set()
    deduped: list[ConversationEvent] = []
    for event in events:
        fingerprint = event_fingerprint(event)
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        deduped.append(event)
    return deduped
