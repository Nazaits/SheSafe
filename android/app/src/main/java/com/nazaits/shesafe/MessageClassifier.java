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

    /**
     * Non-message clutter that rides along inside an open chat: Instagram date/time dividers
     * ("YESTERDAY 11:44 AM") and reply/status markers ("Replied to you"). Used by the archive so
     * these never land in a contact's file as if they were real messages.
     *
     * <p>Date patterns are fully anchored so a genuine message that merely mentions a day or time
     * (e.g. "meet me July 4" or "call me at 9:00") is NOT filtered out.
     */
    public static boolean isConversationNoise(String text) {
        if (text == null) {
            return true;
        }
        String c = text.replace("‎", "").trim().toLowerCase(Locale.US);
        if (c.isEmpty()) {
            return true;
        }

        // Reply / reaction / status markers
        if (c.equals("replied to you")
                || c.startsWith("you replied")
                || c.startsWith("replied to ")
                || c.contains("to your message")
                || c.contains("to your story")
                || c.contains("reacted ")) {
            return true;
        }

        // Instagram UI chrome / inbox-preview clutter that rides inside the chat
        // view and the thread list. These leaked into archives as fake messages,
        // diluting the model's scoring window with non-conversation text.
        if (isInstagramUiNoise(c)) {
            return true;
        }

        // Standalone date / time dividers (anchored full-string match only)
        String day = "(yesterday|today|monday|tuesday|wednesday|thursday|friday|saturday|sunday"
                + "|mon|tue|wed|thu|fri|sat|sun)";
        String month = "(january|february|march|april|may|june|july|august|september|october"
                + "|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)";
        String time = "\\d{1,2}:\\d{2}\\s?(am|pm)?";
        return c.matches(day + "(\\s+" + time + ")?")
                || c.matches(month + "\\s+\\d{1,2},?(\\s+" + time + ")?")
                || c.matches(time);
    }

    /**
     * Instagram surfaces a lot of non-message text inside and around a chat: status
     * lines ("Sent 24m ago"), system notices ("turned on disappearing messages"),
     * the notes/story/song bars, reel shares, and inbox thread previews (which end
     * in " ·" and often carry a contact name). Any of these landing in a contact's
     * archive dilutes the model's window, so they are rejected at capture time.
     */
    public static boolean isInstagramUiNoise(String lower) {
        String c = lower.replace("‎", "").trim();
        if (c.isEmpty()) {
            return true;
        }
        // Inbox thread previews render as "... ·" (message/name + a middot separator).
        if (c.endsWith("·") || c.contains(" · ")) {
            return true;
        }
        // Relative-time and unread markers.
        if (c.matches(".*\\bsent\\s+(just now|\\d+\\s*[mhd]\\s+ago|\\d+\\s*(minutes?|hours?|days?)\\s+ago).*")
                || c.matches("\\d+\\s*(minutes?|hours?|days?)\\s+ago")
                || c.matches("\\d+\\+?\\s+new\\s+messages?")
                || c.equals("just now")
                || c.matches("active\\s+(now|\\d+\\s*[mh]\\s+ago)")) {
            return true;
        }
        // System notices and share/compose UI.
        String[] fragments = {
            "disappearing message", "turned on disappearing", "turned off disappearing",
            "your note", "add a note", "note to self", "your story", "add to story",
            "try sharing a song", "sharing a song", "location off", "location on",
            "sent a reel", "sent a photo", "sent an attachment", "sent a voice",
            "shared a reel", "shared a post", "shared a story", "sent a gif",
            "replied to your story", "reacted to your", "liked a message",
        };
        for (String f : fragments) {
            if (c.contains(f)) {
                return true;
            }
        }
        return false;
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
                || cleaned.equals("view profile")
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
