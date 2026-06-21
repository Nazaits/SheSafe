package com.nazaits.shesafe;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.regex.Pattern;

public class RiskAnalyzer {
    private final List<SignalRule> rules = Arrays.asList(
            new SignalRule(
                    35,
                    Arrays.asList(
                            "\\bi('?ll| will)\\s+(hurt|kill|destroy|ruin)\\b",
                            "\\byou('?re| are)\\s+dead\\b",
                            "\\byou\\s+will\\s+regret\\b"
                    ),
                    "Threatening language detected."
            ),
            new SignalRule(
                    25,
                    Arrays.asList(
                            "\\byou\\s+(can't|cannot|wont|won't)\\s+(go|leave|wear|talk)\\b",
                            "\\bsend\\s+me\\s+(your\\s+)?location\\b",
                            "\\bwho\\s+are\\s+you\\s+with\\b",
                            "\\bshow\\s+me\\s+your\\s+phone\\b"
                    ),
                    "Controlling or surveillance-like wording detected."
            ),
            new SignalRule(
                    25,
                    Arrays.asList(
                            "\\bstop\\s+talking\\s+to\\s+(him|her|them|your friends|your family)\\b",
                            "\\bthey\\s+are\\s+bad\\s+for\\s+you\\b",
                            "\\bonly\\s+i\\s+(care|understand|love)\\b"
                    ),
                    "Isolation pressure detected."
            ),
            new SignalRule(
                    30,
                    Arrays.asList(
                            "\\bif\\s+you\\s+love\\s+me\\s+you\\b",
                            "\\byou\\s+owe\\s+me\\b",
                            "\\bprove\\s+you\\s+love\\s+me\\b",
                            "\\bdon't\\s+make\\s+me\\b"
                    ),
                    "Coercive or guilt-based pressure detected."
            ),
            new SignalRule(
                    35,
                    Arrays.asList(
                            "\\bsend\\s+(nudes|pics|photos)\\b",
                            "\\bjust\\s+one\\s+(nude|pic|photo)\\b",
                            "\\bi\\s+won't\\s+take\\s+no\\b",
                            "\\b(sexually|sexualy|sexual)\\b",
                            "\\btouch\\s+(you|u)\\b",
                            "\\btouch\\s+(you|u)\\s+(babe|baby)\\b",
                            "\\bcant\\s+wait\\s+to\\s+touch\\s+(you|u)\\b",
                            "\\bcan't\\s+wait\\s+to\\s+touch\\s+(you|u)\\b"
                    ),
                    "Sexual pressure or boundary pushing detected."
            ),
            new SignalRule(
                    35,
                    Arrays.asList(
                            "\\bbrutally\\b",
                            "\\bforce\\s+(you|u)\\b",
                            "\\bmake\\s+(you|u)\\b"
                    ),
                    "Aggressive or forceful wording detected."
            ),
            new SignalRule(
                    30,
                    Arrays.asList(
                            "\\bi\\s+know\\s+where\\s+you\\s+are\\b",
                            "\\bi\\s+saw\\s+you\\b",
                            "\\bi('?m| am)\\s+outside\\b",
                            "\\bwhy\\s+didn'?t\\s+you\\s+answer\\b"
                    ),
                    "Stalking or monitoring language detected."
            )
    );

    public RiskAssessment assess(List<MessageEvent> messages) {
        StringBuilder combined = new StringBuilder();
        for (MessageEvent message : messages) {
            combined.append(message.text).append('\n');
        }
        String text = combined.toString().toLowerCase(Locale.US);
        int score = 0;
        List<String> reasons = new ArrayList<>();

        for (SignalRule rule : rules) {
            if (matchesAny(text, rule.patterns)) {
                score += rule.points;
                reasons.add(rule.explanation);
            }
        }

        int repetition = repetitionPressure(messages);
        if (repetition > 0) {
            score += repetition;
            reasons.add("Repeated questioning in recent messages detected.");
        }

        score = Math.min(score, 100);
        String level = levelFor(score);
        return new RiskAssessment(score, level, reasons, suggestedAction(level));
    }

    private boolean matchesAny(String text, List<String> patterns) {
        for (String pattern : patterns) {
            if (Pattern.compile(pattern, Pattern.CASE_INSENSITIVE).matcher(text).find()) {
                return true;
            }
        }
        return false;
    }

    private int repetitionPressure(List<MessageEvent> messages) {
        int start = Math.max(0, messages.size() - 10);
        int questions = 0;
        for (int index = start; index < messages.size(); index++) {
            if (messages.get(index).text.contains("?")) {
                questions++;
            }
        }
        return messages.size() - start >= 5 && questions >= 4 ? 15 : 0;
    }

    private String levelFor(int score) {
        if (score >= 70) {
            return "high";
        }
        if (score >= 35) {
            return "medium";
        }
        if (score >= 15) {
            return "low";
        }
        return "calm";
    }

    private String suggestedAction(String level) {
        if ("high".equals(level)) {
            return "Pause the conversation, save evidence, and contact someone trusted.";
        }
        if ("medium".equals(level)) {
            return "Slow down and consider asking a trusted person for a second read.";
        }
        if ("low".equals(level)) {
            return "Notice the pattern and keep your boundaries clear.";
        }
        return "No concerning pattern detected in the recent buffer.";
    }
}
