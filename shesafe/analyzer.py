from __future__ import annotations

import re
from dataclasses import dataclass

from shesafe.models import MessageEvent, RiskAssessment


@dataclass(frozen=True)
class SignalRule:
    name: str
    points: int
    patterns: tuple[str, ...]
    explanation: str


class RiskAnalyzer:
    def __init__(self) -> None:
        self.rules = (
            SignalRule(
                name="threats",
                points=35,
                patterns=(
                    r"\bi('?ll| will)\s+(hurt|kill|destroy|ruin)\b",
                    r"\byou('?re| are)\s+dead\b",
                    r"\byou\s+will\s+regret\b",
                ),
                explanation="Threatening language detected.",
            ),
            SignalRule(
                name="control",
                points=25,
                patterns=(
                    r"\byou\s+(can't|cannot|wont|won't)\s+(go|leave|wear|talk)\b",
                    r"\bsend\s+me\s+(your\s+)?location\b",
                    r"\bwho\s+are\s+you\s+with\b",
                    r"\bshow\s+me\s+your\s+phone\b",
                ),
                explanation="Controlling or surveillance-like wording detected.",
            ),
            SignalRule(
                name="isolation",
                points=25,
                patterns=(
                    r"\bstop\s+talking\s+to\s+(him|her|them|your friends|your family)\b",
                    r"\bthey\s+are\s+bad\s+for\s+you\b",
                    r"\bonly\s+i\s+(care|understand|love)\b",
                ),
                explanation="Isolation pressure detected.",
            ),
            SignalRule(
                name="coercion",
                points=30,
                patterns=(
                    r"\bif\s+you\s+love\s+me\s+you\b",
                    r"\byou\s+owe\s+me\b",
                    r"\bprove\s+you\s+love\s+me\b",
                    r"\bdon't\s+make\s+me\b",
                ),
                explanation="Coercive or guilt-based pressure detected.",
            ),
            SignalRule(
                name="sexual_pressure",
                points=35,
                patterns=(
                    r"\bsend\s+(nudes|pics|photos)\b",
                    r"\bjust\s+one\s+(nude|pic|photo)\b",
                    r"\bi\s+won't\s+take\s+no\b",
                    r"\b(sexually|sexualy|sexual)\b",
                    r"\btouch\s+(you|u)\b",
                    r"\btouch\s+(you|u)\s+(babe|baby)\b",
                    r"\bcant\s+wait\s+to\s+touch\s+(you|u)\b",
                    r"\bcan't\s+wait\s+to\s+touch\s+(you|u)\b",
                ),
                explanation="Sexual pressure or boundary pushing detected.",
            ),
            SignalRule(
                name="aggression",
                points=35,
                patterns=(
                    r"\bbrutally\b",
                    r"\bforce\s+(you|u)\b",
                    r"\bmake\s+(you|u)\b",
                ),
                explanation="Aggressive or forceful wording detected.",
            ),
            SignalRule(
                name="stalking",
                points=30,
                patterns=(
                    r"\bi\s+know\s+where\s+you\s+are\b",
                    r"\bi\s+saw\s+you\b",
                    r"\bi('?m| am)\s+outside\b",
                    r"\bwhy\s+didn'?t\s+you\s+answer\b",
                ),
                explanation="Stalking or monitoring language detected.",
            ),
        )

    def assess(self, messages: list[MessageEvent]) -> RiskAssessment:
        text = "\n".join(message.text for message in messages).lower()
        score = 0
        reasons: list[str] = []

        for rule in self.rules:
            if any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in rule.patterns):
                score += rule.points
                reasons.append(rule.explanation)

        score += self._repetition_pressure(messages)
        score = min(score, 100)
        level = self._level_for(score)

        return RiskAssessment(
            score=score,
            level=level,
            reasons=reasons,
            suggested_action=self._suggested_action(level),
        )

    def _repetition_pressure(self, messages: list[MessageEvent]) -> int:
        recent = messages[-10:]
        question_count = sum(1 for message in recent if "?" in message.text)
        if len(recent) >= 5 and question_count >= 4:
            return 15
        return 0

    def _level_for(self, score: int) -> str:
        if score >= 70:
            return "high"
        if score >= 35:
            return "medium"
        if score >= 15:
            return "low"
        return "calm"

    def _suggested_action(self, level: str) -> str:
        if level == "high":
            return "Pause the conversation, save evidence, and contact someone trusted."
        if level == "medium":
            return "Slow down and consider asking a trusted person for a second read."
        if level == "low":
            return "Notice the pattern and keep your boundaries clear."
        return "No concerning pattern detected in the recent buffer."
