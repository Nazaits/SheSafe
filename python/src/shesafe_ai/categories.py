"""Risk category definitions shared by training and inference."""

RISK_CATEGORIES: tuple[str, ...] = (
    "love_bombing",
    "secrecy",
    "isolation",
    "boundary_pressure",
    "sexual_pressure",
    "threat_blackmail",
)

DISPLAY_NAMES: dict[str, str] = {
    "love_bombing": "love bombing",
    "secrecy": "secrecy pressure",
    "isolation": "isolation pressure",
    "boundary_pressure": "boundary pressure",
    "sexual_pressure": "sexual pressure",
    "threat_blackmail": "threat or blackmail",
}
