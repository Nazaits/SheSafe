from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from hashlib import sha256


@dataclass(frozen=True)
class MessageEvent:
    sender: str
    text: str
    source_app: str = "unknown"
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    @property
    def fingerprint(self) -> str:
        normalized = " ".join(self.text.lower().split())
        raw = f"{self.sender}|{self.source_app}|{normalized}"
        return sha256(raw.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, str]:
        data = asdict(self)
        data["fingerprint"] = self.fingerprint
        return data


@dataclass(frozen=True)
class RiskAssessment:
    score: int
    level: str
    reasons: list[str]
    suggested_action: str
