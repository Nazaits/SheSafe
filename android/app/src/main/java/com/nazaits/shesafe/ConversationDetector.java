package com.nazaits.shesafe;

import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

public class ConversationDetector {
    private final Map<String, String> lastConversationByApp = new HashMap<>();

    public boolean isChatThread(String sourceApp, List<String> visibleTexts) {
        if (visibleTexts == null || visibleTexts.isEmpty()) {
            return false;
        }

        boolean hasComposer = false;
        boolean hasCallAction = false;
        for (String text : visibleTexts) {
            if (text == null) {
                continue;
            }
            String lower = text.toLowerCase(Locale.US)
                    .replace("\u200e", "")
                    .replace("…", "...")
                    .trim();
            if (lower.contains("message") || lower.contains("type a message")
                    || lower.contains("voice message")) {
                hasComposer = true;
            }
            if (lower.equals("audio call") || lower.equals("video call")
                    || lower.contains("voice call")) {
                hasCallAction = true;
            }
        }

        String app = sourceApp.toLowerCase(Locale.US);
        if (app.contains("instagram")) {
            return hasComposer && hasCallAction;
        }
        if (app.contains("whatsapp") || app.contains("telegram") || app.contains("viber")) {
            return hasComposer;
        }
        return false;
    }

    public String detect(String sourceApp, List<String> visibleTexts) {
        String detected = detectFromVisibleTexts(sourceApp, visibleTexts);
        if (detected != null) {
            lastConversationByApp.put(sourceApp, detected);
            return detected;
        }
        return "Unknown chat";
    }

    public String fromNotificationTitle(String sourceApp, String title) {
        String conversation = cleanCandidate(title);
        if (conversation == null) {
            conversation = "Unknown chat";
        }
        lastConversationByApp.put(sourceApp, conversation);
        return conversation;
    }

    private String detectFromVisibleTexts(String sourceApp, List<String> visibleTexts) {
        if (visibleTexts == null || visibleTexts.isEmpty()) {
            return null;
        }

        String app = sourceApp.toLowerCase(Locale.US);
        int callIndex = firstIndexOf(visibleTexts, "Audio call", "Video call");
        if (callIndex > 0) {
            for (int index = callIndex - 1; index >= 0 && index >= callIndex - 16; index--) {
                String candidate = cleanCandidate(visibleTexts.get(index));
                if (candidate != null) {
                    return candidate;
                }
            }
        }

        if (app.contains("whatsapp") || app.contains("telegram") || app.contains("viber")) {
            for (int index = 0; index < Math.min(12, visibleTexts.size()); index++) {
                String candidate = cleanCandidate(visibleTexts.get(index));
                if (candidate != null) {
                    return candidate;
                }
            }
        }

        return null;
    }

    private int firstIndexOf(List<String> texts, String... needles) {
        for (int index = 0; index < texts.size(); index++) {
            for (String needle : needles) {
                if (needle.equalsIgnoreCase(texts.get(index).trim())) {
                    return index;
                }
            }
        }
        return -1;
    }

    private String cleanCandidate(String text) {
        if (text == null) {
            return null;
        }
        String value = text.replace("\u200e", "").trim();
        String lower = value.toLowerCase(Locale.US);
        if (value.length() < 2 || value.length() > 60) {
            return null;
        }
        if (MessageClassifier.isUiChrome(lower)) {
            return null;
        }
        if (lower.matches("\\d{1,2}:\\d{2}\\s?(am|pm)?") || lower.matches("\\d+[mh]")) {
            return null;
        }
        if (!value.matches(".*[\\p{L}\\p{N}].*")) {
            return null;
        }
        return value;
    }
}
