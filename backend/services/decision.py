from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DecisionResult:
    action: str
    alert_level: str  # low | medium | high


_VIOLENCE_HINTS = (
    "fight",
    "punch",
    "kick",
    "boxing",
    "wrestl",
    "shoot",
    "gun",
    "weapon",
    "stab",
    "assault",
    "violence",
    "brawl",
    "martial",
)


def decide_action_severity(*, raw_label: str, confidence: float) -> DecisionResult:
    """
    Map model output label + confidence to unified action string and alert_level.
    """
    label = (raw_label or "unknown").strip().lower()
    action = label.replace("_", " ")
    low = confidence < 0.25
    violent = any(h in action for h in _VIOLENCE_HINTS)

    if low:
        return DecisionResult(action=action or "neutral", alert_level="low")

    if violent:
        if confidence >= 0.55:
            level = "high"
        elif confidence >= 0.35:
            level = "medium"
        else:
            level = "low"
        return DecisionResult(action=action, alert_level=level)

    # elevated motion / sports-like but not explicitly violent keywords
    if confidence >= 0.65 and any(
        x in action for x in ("running", "jogging", "jumping", "climbing", "swimming")
    ):
        return DecisionResult(action=action, alert_level="medium")

    return DecisionResult(action=action, alert_level="low")
