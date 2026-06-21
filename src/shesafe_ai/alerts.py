"""Convert risk probabilities into companion-friendly alert payloads."""

from __future__ import annotations

from dataclasses import dataclass

from shesafe_ai.categories import DISPLAY_NAMES, RISK_CATEGORIES
from shesafe_ai.schema import ensure_known_categories


DEFAULT_THRESHOLDS: dict[str, float] = {
    "love_bombing": 0.75,
    "secrecy": 0.65,
    "isolation": 0.65,
    "boundary_pressure": 0.70,
    "sexual_pressure": 0.65,
    "threat_blackmail": 0.50,
}


@dataclass(frozen=True)
class RiskAlert:
    level: str
    triggered_categories: dict[str, float]
    message: str


def build_alert(
    probabilities: dict[str, float],
    thresholds: dict[str, float] | None = None,
) -> RiskAlert:
    thresholds = thresholds or DEFAULT_THRESHOLDS
    normalized = ensure_known_categories(probabilities)
    triggered = {
        category: score
        for category, score in normalized.items()
        if score >= thresholds.get(category, 1.0)
    }

    if not triggered:
        return RiskAlert(
            level="none",
            triggered_categories={},
            message="I do not see a strong risk signal in the latest messages.",
        )

    level = _alert_level(triggered)
    message = _companion_copy(level, triggered)
    return RiskAlert(level=level, triggered_categories=triggered, message=message)


def _alert_level(triggered: dict[str, float]) -> str:
    if triggered.get("threat_blackmail", 0.0) >= DEFAULT_THRESHOLDS["threat_blackmail"]:
        return "high"
    if triggered.get("sexual_pressure", 0.0) >= 0.80:
        return "high"
    if len(triggered) >= 2:
        return "medium"
    return "low"


def _companion_copy(level: str, triggered: dict[str, float]) -> str:
    names = _category_list(triggered)
    if level == "high":
        return (
            "I am worried about this pattern. I noticed possible "
            f"{names}. You do not have to handle this alone, and you do not owe anyone "
            "a response that makes you feel unsafe."
        )
    if level == "medium":
        return (
            "Small check-in: this chat has a few pressure signals, especially "
            f"{names}. It may help to slow down and trust your boundary."
        )
    return (
        "Gentle note: I noticed a possible pressure signal around "
        f"{names}. You are allowed to pause, say no, or ask someone you trust."
    )


def _category_list(triggered: dict[str, float]) -> str:
    ordered = [
        DISPLAY_NAMES[category]
        for category in RISK_CATEGORIES
        if category in triggered
    ]
    if len(ordered) == 1:
        return ordered[0]
    return ", ".join(ordered[:-1]) + f", and {ordered[-1]}"
