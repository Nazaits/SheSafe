package com.nazaits.shesafe;

import java.util.List;

public class SignalRule {
    public final int points;
    public final List<String> patterns;
    public final String explanation;

    public SignalRule(int points, List<String> patterns, String explanation) {
        this.points = points;
        this.patterns = patterns;
        this.explanation = explanation;
    }
}
