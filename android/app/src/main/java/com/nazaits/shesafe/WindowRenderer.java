package com.nazaits.shesafe;

import java.time.Duration;
import java.time.Instant;
import java.util.List;
import java.util.Locale;

/**
 * Renders recent messages into the exact text format the model was trained on
 * (python/scripts/build_dataset_v1.py::render): one "sender: text" line per
 * message, with time-gap marker lines. Any change here MUST be mirrored in the
 * Python renderer, or training and inference silently diverge.
 */
public final class WindowRenderer {

    public static final int WINDOW_MESSAGES = 40;

    private WindowRenderer() {
    }

    /**
     * Renders an archive window (senders already normalized to me/them by the
     * capture pipeline). No gap markers: the archive orders by position and
     * exposes no per-message timestamps.
     */
    public static String renderArchive(List<ContactArchive.Line> lines) {
        StringBuilder builder = new StringBuilder();
        for (ContactArchive.Line line : lines) {
            if (builder.length() > 0) {
                builder.append('\n');
            }
            builder.append("me".equals(line.sender) ? "me" : "them")
                    .append(": ").append(line.message);
        }
        return builder.toString();
    }

    public static String render(List<MessageEvent> messages) {
        int start = Math.max(0, messages.size() - WINDOW_MESSAGES);
        StringBuilder builder = new StringBuilder();
        Instant previous = null;
        for (int i = start; i < messages.size(); i++) {
            MessageEvent event = messages.get(i);
            Instant current = parse(event.timestamp);
            String marker = gapMarker(previous, current);
            if (marker != null) {
                builder.append(marker).append('\n');
            }
            if (current != null) {
                previous = current;
            }
            builder.append(normalizeSender(event.sender)).append(": ")
                    .append(event.text).append('\n');
        }
        if (builder.length() > 0) {
            builder.setLength(builder.length() - 1);
        }
        return builder.toString();
    }

    /**
     * The capture layer cannot yet detect message direction (known v1 gap), so
     * anything not explicitly the user maps to "them" — conservative, since
     * risk categories describe the other party's behavior.
     */
    private static String normalizeSender(String sender) {
        String value = sender == null ? "" : sender.trim().toLowerCase(Locale.US);
        if (value.equals("me") || value.equals("self") || value.equals("ja")
                || value.equals("you")) {
            return "me";
        }
        return "them";
    }

    private static String gapMarker(Instant previous, Instant current) {
        if (previous == null || current == null) {
            return null;
        }
        long hours = Duration.between(previous, current).toHours();
        if (hours >= 24) {
            return "[pauza " + (hours / 24) + " dana]";
        }
        if (hours >= 4) {
            return "[pauza " + hours + "h]";
        }
        return null;
    }

    private static Instant parse(String timestamp) {
        try {
            return Instant.parse(timestamp);
        } catch (Exception error) {
            return null;
        }
    }
}
