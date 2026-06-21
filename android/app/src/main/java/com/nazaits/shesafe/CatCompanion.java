package com.nazaits.shesafe;

public class CatCompanion {
    public String respond(RiskAssessment assessment) {
        if ("high".equals(assessment.level)) {
            return "Paw tap: this feels serious. You do not have to answer right now. "
                    + assessment.suggestedAction;
        }
        if ("medium".equals(assessment.level)) {
            return "Whisker alert: something here may be pushing your boundaries. "
                    + assessment.suggestedAction;
        }
        if ("low".equals(assessment.level)) {
            return "Small tail flick: I noticed a possible early warning sign. "
                    + assessment.suggestedAction;
        }
        return "The companion cat is calm right now and watching recent messages.";
    }
}
