package com.nazaits.shesafe;

import java.util.List;

public class RiskAssessment {
    public final int score;
    public final String level;
    public final List<String> reasons;
    public final String suggestedAction;

    public RiskAssessment(int score, String level, List<String> reasons, String suggestedAction) {
        this.score = score;
        this.level = level;
        this.reasons = reasons;
        this.suggestedAction = suggestedAction;
    }
}
