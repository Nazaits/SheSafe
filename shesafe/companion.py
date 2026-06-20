from __future__ import annotations

from shesafe.models import RiskAssessment


class CatCompanion:
    def respond(self, assessment: RiskAssessment) -> str:
        if assessment.level == "high":
            return (
                "Hey, tiny paw tap: this feels serious. You do not have to answer right "
                f"now. {assessment.suggested_action}"
            )
        if assessment.level == "medium":
            return (
                "Soft whisker alert: something here may be pushing your boundaries. "
                f"{assessment.suggested_action}"
            )
        if assessment.level == "low":
            return (
                "Small tail flick: I noticed a possible early warning sign. "
                f"{assessment.suggested_action}"
            )
        return "All calm from my basket right now. I will keep watching the recent messages."
