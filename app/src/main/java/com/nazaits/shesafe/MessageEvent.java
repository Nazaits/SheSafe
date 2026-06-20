package com.nazaits.shesafe;

import org.json.JSONException;
import org.json.JSONObject;

import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Instant;
import java.util.Locale;

public class MessageEvent {
    public final String sender;
    public final String text;
    public final String sourceApp;
    public final String conversation;
    public final String timestamp;

    public MessageEvent(String sender, String text, String sourceApp) {
        this(sender, text, sourceApp, "Unknown chat", Instant.now().toString());
    }

    public MessageEvent(String sender, String text, String sourceApp, String timestamp) {
        this(sender, text, sourceApp, "Unknown chat", timestamp);
    }

    public MessageEvent(
            String sender,
            String text,
            String sourceApp,
            String conversation,
            String timestamp
    ) {
        this.sender = sender == null || sender.trim().isEmpty() ? "unknown" : sender.trim();
        this.text = text == null ? "" : text.trim();
        this.sourceApp = sourceApp == null || sourceApp.trim().isEmpty() ? "unknown" : sourceApp.trim();
        this.conversation = conversation == null || conversation.trim().isEmpty()
                ? "Unknown chat"
                : conversation.trim();
        this.timestamp = timestamp == null ? Instant.now().toString() : timestamp;
    }

    public String fingerprint() {
        String normalized = text.toLowerCase(Locale.US).replaceAll("\\s+", " ").trim();
        return sha256(sender + "|" + sourceApp + "|" + conversation + "|" + normalized);
    }

    public JSONObject toJson() throws JSONException {
        JSONObject object = new JSONObject();
        object.put("sender", sender);
        object.put("text", text);
        object.put("source_app", sourceApp);
        object.put("conversation", conversation);
        object.put("timestamp", timestamp);
        object.put("fingerprint", fingerprint());
        return object;
    }

    public static MessageEvent fromJson(String line) throws JSONException {
        JSONObject object = new JSONObject(line);
        return new MessageEvent(
                object.optString("sender", "unknown"),
                object.optString("text", ""),
                object.optString("source_app", "unknown"),
                object.optString("conversation", "Unknown chat"),
                object.optString("timestamp", Instant.now().toString())
        );
    }

    private static String sha256(String value) {
        try {
            MessageDigest digest = MessageDigest.getInstance("SHA-256");
            byte[] bytes = digest.digest(value.getBytes());
            StringBuilder builder = new StringBuilder();
            for (byte item : bytes) {
                builder.append(String.format("%02x", item));
            }
            return builder.toString();
        } catch (NoSuchAlgorithmException error) {
            throw new IllegalStateException("SHA-256 is unavailable", error);
        }
    }
}
