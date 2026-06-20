package com.nazaits.shesafe;

import java.util.Locale;

public final class MessageClassifier {
    private MessageClassifier() {
    }

    public static boolean isMessageLike(String text) {
        if (text == null) {
            return false;
        }

        String value = text.trim();
        String lower = value.toLowerCase(Locale.US);

        if (value.length() < 3 || value.length() > 280) {
            return false;
        }
        if (!value.matches(".*[\\p{L}\\p{N}].*")) {
            return false;
        }
        if (isTimeOrCounter(lower) || isUiChrome(lower)) {
            return false;
        }
        if (looksLikeInboxPreview(lower) || looksLikeSystemDescription(lower)) {
            return false;
        }

        int wordCount = value.split("\\s+").length;
        boolean sentenceLike = wordCount >= 2;
        boolean riskyKeyword = lower.matches(".*\\b(sex|sexual|sexualy|sexually|touch|brutal|brutally|hurt|kill|location|nudes|pics|force|regret|answer|love me)\\b.*");

        return sentenceLike || riskyKeyword;
    }

    public static boolean isUiChrome(String lower) {
        String cleaned = lower.replace("\u200e", "").trim();
        return cleaned.equals("send")
                || cleaned.equals("back")
                || cleaned.equals("search")
                || cleaned.equals("reels")
                || cleaned.equals("home")
                || cleaned.equals("profile")
                || cleaned.equals("camera")
                || cleaned.equals("like")
                || cleaned.equals("follow")
                || cleaned.equals("messages")
                || cleaned.equals("requests")
                || cleaned.equals("profile picture")
                || cleaned.equals("add note")
                || cleaned.equals("new message")
                || cleaned.equals("audio call")
                || cleaned.equals("video call")
                || cleaned.equals("blend add")
                || cleaned.equals("forward message")
                || cleaned.equals("riff cutout icon")
                || cleaned.equals("stickers")
                || cleaned.equals("loading...")
                || cleaned.equals("loading…")
                || cleaned.equals("message")
                || cleaned.equals("photo")
                || cleaned.equals("voice message, press and hold to record")
                || cleaned.contains("type a message")
                || cleaned.contains("message...")
                || cleaned.contains("message…")
                || cleaned.contains("active now")
                || cleaned.contains("active ")
                || cleaned.contains("profile picture")
                || cleaned.contains("sent a photo")
                || cleaned.contains("online")
                || cleaned.contains("instagram")
                || cleaned.contains("whatsapp")
                || cleaned.contains("followers")
                || cleaned.contains("following")
                || cleaned.contains("posts")
                || cleaned.contains("open ")
                || cleaned.contains("unlocked")
                || cleaned.contains("total ram")
                || cleaned.contains("play store")
                || cleaned.contains("local apps");
    }

    private static boolean looksLikeInboxPreview(String lower) {
        String cleaned = lower.replace("\u200e", "").trim();
        return cleaned.contains(", unread,")
                || cleaned.matches(".*[,،].*\\s·\\s.*")
                || cleaned.matches(".*[,،].*\\s\\d+[mh]$")
                || cleaned.contains("reacted ")
                || cleaned.contains("seen by ");
    }

    private static boolean looksLikeSystemDescription(String lower) {
        String cleaned = lower.replace("\u200e", "").trim();
        return cleaned.contains("profile picture of")
                || cleaned.contains("posted a ")
                || cleaned.contains("suggested reel")
                || cleaned.contains("more actions")
                || cleaned.contains("turn sound on")
                || cleaned.contains("comment")
                || cleaned.contains("send post")
                || cleaned.contains("add to saved")
                || cleaned.contains("search for ")
                || cleaned.contains("uninstalling will remove");
    }

    private static boolean isTimeOrCounter(String lower) {
        String cleaned = lower.replace("\u200e", "").trim();
        return cleaned.matches("\\d{1,2}:\\d{2}\\s?(am|pm)?")
                || cleaned.matches("\\d+[mh]")
                || cleaned.matches("\\d+[,.]?\\d*")
                || cleaned.matches("\\d+\\s+of\\s+\\d+")
                || cleaned.equals("now");
    }
}
