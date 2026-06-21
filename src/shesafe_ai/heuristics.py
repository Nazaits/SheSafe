"""Tiny rule baseline for UI demos before a fine-tuned model exists."""

from __future__ import annotations

from shesafe_ai.categories import RISK_CATEGORIES


KEYWORDS: dict[str, tuple[str, ...]] = {
    "love_bombing": ("soulmate", "perfect for me", "volim te najvise", "samo ti"),
    "secrecy": ("nemoj nikome", "dont tell anyone", "keep this secret", "da krijemo"),
    "isolation": ("tvoje drugarice", "your friends are jealous", "ne treba ti niko"),
    "boundary_pressure": ("ako mi verujes", "prove it", "nemoj da si dete", "come on"),
    "sexual_pressure": ("posalji sliku", "send pics", "samo jednu", "hot picture"),
    "threat_blackmail": ("poslacu svima", "i will expose", "ucenic", "blackmail"),
}


def heuristic_scores(text: str) -> dict[str, float]:
    lowered = text.lower()
    scores: dict[str, float] = {}
    for category in RISK_CATEGORIES:
        hits = sum(1 for keyword in KEYWORDS.get(category, ()) if keyword in lowered)
        scores[category] = min(0.95, hits * 0.45)
    return scores
