package com.nazaits.shesafe.demo;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

public class DemoRiskResult {
    public final DemoTriggerStage stage;
    public final String category;
    public final List<String> matches;

    public DemoRiskResult(DemoTriggerStage stage, String category, List<String> matches) {
        this.stage = stage;
        this.category = category;
        this.matches = Collections.unmodifiableList(new ArrayList<>(matches));
    }

    public static DemoRiskResult none() {
        return new DemoRiskResult(DemoTriggerStage.NONE, "", new ArrayList<>());
    }
}
