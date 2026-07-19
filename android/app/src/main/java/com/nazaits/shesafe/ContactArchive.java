package com.nazaits.shesafe;

import android.content.Context;

import org.json.JSONException;
import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Instant;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Full local archive of Instagram DMs, one JSONL file per contact, kept in chronological order.
 *
 * <p>Each Instagram contact who chats with the protected user gets exactly one file under
 * {@code getFilesDir()/contacts/instagram__<contact>_<hash>.jsonl}. Every message (incoming and
 * outgoing) is stored as one JSON line, oldest first and newest last, so the file order equals
 * conversation order — which is exactly the order the Python risk model reads
 * (windows.latest_window takes the last N lines).
 *
 * <p>Because messages are scraped from the screen (not a real API), a single scrape only shows a
 * window of the conversation. {@link #mergeScrape} stitches successive scrapes together using the
 * messages they share as anchors, so scrolling up to reveal older history inserts those messages in
 * the right place instead of appending them out of order. The line schema matches the pipeline's
 * ConversationEvent (see python/src/shesafe_ai/schema.py): {@code {username, sender, message,
 * timestamp, source, message_id}} — the {@code timestamp} is first-seen (capture) time and is
 * metadata only; ordering comes from the line position.
 */
public class ContactArchive {
    private static final String SOURCE = "instagram";
    private static final String DIR = "contacts";

    private final File contactsDir;
    /** Per-file in-memory view, loaded lazily from disk; the file on disk stays the source of truth. */
    private final Map<String, Conversation> cache = new HashMap<>();

    public ContactArchive(Context context) {
        Context app = context.getApplicationContext();
        this.contactsDir = new File(app.getFilesDir(), DIR);
    }

    /**
     * Merge one screen scrape of a contact's chat into their archive, preserving chronological order.
     *
     * @param username the contact's display name (as shown at the top of the Instagram chat)
     * @param scrape   the messages currently visible, already sorted oldest-first (top of screen to
     *                 bottom); each carries its "me"/"them" direction
     */
    public boolean mergeScrape(String username, List<Line> scrape) {
        if (scrape == null || scrape.isEmpty()) {
            return false;
        }
        String contact = username == null || username.trim().isEmpty()
                ? "Unknown chat"
                : username.trim();
        String fileName = fileNameFor(contact);
        Conversation conv = cache.get(fileName);
        if (conv == null) {
            conv = load(new File(contactsDir, fileName));
            cache.put(fileName, conv);
        }

        boolean changed = false;
        int i = 0;
        int size = scrape.size();
        while (i < size) {
            String id = idOf(contact, scrape.get(i));
            if (conv.ids.contains(id)
                    || conv.textKeys.contains(textKey(contact, scrape.get(i).message))) {
                i++;
                continue;
            }
            // A run of consecutive not-yet-stored messages, in chronological order.
            List<Entry> run = new ArrayList<>();
            HashSet<String> runIds = new HashSet<>();
            HashSet<String> runTextKeys = new HashSet<>();
            int runStart = i;
            while (i < size) {
                Line line = scrape.get(i);
                String rid = idOf(contact, line);
                String rtk = textKey(contact, line.message);
                if (conv.ids.contains(rid) || runIds.contains(rid)
                        || conv.textKeys.contains(rtk) || runTextKeys.contains(rtk)) {
                    break;
                }
                run.add(new Entry(direction(line.sender), line.message.trim(), Instant.now().toString(), rid));
                runIds.add(rid);
                runTextKeys.add(rtk);
                i++;
            }
            if (run.isEmpty()) {
                i++;
                continue;
            }

            int pos;
            if (i < size) {
                // Insert the run right before the next already-known message (its successor anchor).
                int anchor = indexOfId(conv.entries, idOf(contact, scrape.get(i)));
                pos = anchor < 0 ? conv.entries.size() : anchor;
            } else if (runStart > 0) {
                // Run sits at the bottom of this scrape: place it after the last known message.
                int anchor = indexOfId(conv.entries, idOf(contact, scrape.get(runStart - 1)));
                pos = anchor < 0 ? conv.entries.size() : anchor + 1;
            } else {
                // Whole scrape is new (e.g. first time opening the chat): append in order.
                pos = conv.entries.size();
            }

            conv.entries.addAll(pos, run);
            for (Entry entry : run) {
                conv.ids.add(entry.messageId);
                conv.textKeys.add(textKey(contact, entry.message));
            }
            changed = true;
        }

        if (changed) {
            rewrite(new File(contactsDir, fileName), conv, contact);
        }
        return changed;
    }

    /**
     * Read side for the on-device model: the display names of every contact that has an archive.
     * Reads fresh from disk (the file is the source of truth), so it is safe to call from anywhere.
     */
    public List<String> listContacts() {
        List<String> out = new ArrayList<>();
        File[] files = contactsDir.listFiles();
        if (files == null) {
            return out;
        }
        for (File file : files) {
            if (!file.getName().endsWith(".jsonl")) {
                continue;
            }
            String username = firstUsername(file);
            if (username != null && !out.contains(username)) {
                out.add(username);
            }
        }
        return out;
    }

    /**
     * Read side for the on-device model: the latest {@code maxMessages} messages for a contact, in
     * chronological order (oldest first, newest last) — mirrors python windows.latest_window. Reads
     * fresh from disk. Returns an empty list if the contact has no archive.
     */
    public List<Line> window(String username, int maxMessages) {
        Conversation conv = load(new File(contactsDir, fileNameFor(username)));
        List<Line> lines = new ArrayList<>();
        for (Entry entry : conv.entries) {
            lines.add(new Line(entry.sender, entry.message));
        }
        if (maxMessages > 0 && lines.size() > maxMessages) {
            return new ArrayList<>(lines.subList(lines.size() - maxMessages, lines.size()));
        }
        return lines;
    }

    private String firstUsername(File file) {
        try (BufferedReader reader = new BufferedReader(
                new InputStreamReader(new FileInputStream(file), StandardCharsets.UTF_8))) {
            String line;
            while ((line = reader.readLine()) != null) {
                String trimmed = line.trim();
                if (trimmed.isEmpty()) {
                    continue;
                }
                String username = new JSONObject(trimmed).optString("username", "").trim();
                return username.isEmpty() ? null : username;
            }
        } catch (IOException | JSONException ignored) {
            // Unreadable file: treat as no contact.
        }
        return null;
    }

    /**
     * Turns a contact display name into a safe, unique file name: instagram__<slug>_<hash>.jsonl
     *
     * <p>The slug keeps Unicode letters/digits (so Cyrillic names stay readable) and the short
     * hash of the name guarantees that two different contacts never share a file — even when both
     * names are emoji-only or otherwise reduce to an empty slug.
     */
    static String fileNameFor(String username) {
        String name = username == null ? "" : username.trim();
        String slug = name.toLowerCase(Locale.US)
                .replaceAll("[^\\p{L}\\p{N}]+", "_")
                .replaceAll("^_+|_+$", "");
        if (slug.length() > 40) {
            slug = slug.substring(0, 40);
        }
        if (slug.isEmpty()) {
            slug = "c";
        }
        String hash = sha256(name.toLowerCase(Locale.US)).substring(0, 8);
        return SOURCE + "__" + slug + "_" + hash + ".jsonl";
    }

    private Conversation load(File file) {
        Conversation conv = new Conversation();
        if (!file.exists()) {
            return conv;
        }
        try (BufferedReader reader = new BufferedReader(
                new InputStreamReader(new FileInputStream(file), StandardCharsets.UTF_8))) {
            String line;
            while ((line = reader.readLine()) != null) {
                String trimmed = line.trim();
                if (trimmed.isEmpty()) {
                    continue;
                }
                try {
                    JSONObject object = new JSONObject(trimmed);
                    String sender = direction(object.optString("sender", "them"));
                    String message = object.optString("message", "").trim();
                    if (message.isEmpty()) {
                        continue;
                    }
                    String timestamp = object.optString("timestamp", Instant.now().toString());
                    String contact = object.optString("username", "");
                    String messageId = object.optString("message_id", "");
                    if (messageId.isEmpty()) {
                        messageId = fingerprint(contact, sender, message);
                    }
                    // Text-level check also drops historical flip-duplicates on
                    // load, so already-poisoned archives self-heal in memory
                    // (and on disk at the next rewrite).
                    if (conv.ids.add(messageId)
                            && conv.textKeys.add(textKey(contact, message))) {
                        conv.entries.add(new Entry(sender, message, timestamp, messageId));
                    }
                } catch (JSONException ignored) {
                    // Skip an unreadable line rather than losing the whole archive.
                }
            }
        } catch (IOException error) {
            throw new IllegalStateException("Could not read contact archive", error);
        }
        return conv;
    }

    private void rewrite(File file, Conversation conv, String displayName) {
        try {
            if (!contactsDir.exists() && !contactsDir.mkdirs()) {
                throw new IOException("Could not create contacts directory");
            }
            // Write to a temp file and swap, so a crash mid-write can't corrupt the archive.
            File temp = new File(file.getParentFile(), file.getName() + ".tmp");
            try (FileOutputStream stream = new FileOutputStream(temp, false)) {
                for (Entry entry : conv.entries) {
                    JSONObject object = new JSONObject();
                    object.put("username", displayName);
                    object.put("sender", entry.sender);
                    object.put("message", entry.message);
                    object.put("timestamp", entry.timestamp);
                    object.put("source", SOURCE);
                    object.put("message_id", entry.messageId);
                    stream.write((object.toString() + "\n").getBytes(StandardCharsets.UTF_8));
                }
            }
            if (file.exists() && !file.delete()) {
                throw new IOException("Could not replace archive file");
            }
            if (!temp.renameTo(file)) {
                throw new IOException("Could not finalize archive file");
            }
        } catch (IOException | JSONException error) {
            throw new IllegalStateException("Could not write contact archive", error);
        }
    }

    private static int indexOfId(List<Entry> entries, String messageId) {
        for (int index = 0; index < entries.size(); index++) {
            if (entries.get(index).messageId.equals(messageId)) {
                return index;
            }
        }
        return -1;
    }

    private static String idOf(String contact, Line line) {
        return fingerprint(contact, direction(line.sender), line.message.trim());
    }

    /** Sender-independent identity — see Conversation.textKeys for why. */
    private static String textKey(String username, String message) {
        String normalized = message.toLowerCase(Locale.US).replaceAll("\\s+", " ").trim();
        return sha256(username + "|" + normalized);
    }

    private static String direction(String sender) {
        return "me".equals(sender) ? "me" : "them";
    }

    private static String fingerprint(String username, String sender, String message) {
        String normalized = message.toLowerCase(Locale.US).replaceAll("\\s+", " ").trim();
        return sha256(username + "|" + sender + "|" + normalized);
    }

    private static String sha256(String value) {
        try {
            MessageDigest digest = MessageDigest.getInstance("SHA-256");
            byte[] bytes = digest.digest(value.getBytes(StandardCharsets.UTF_8));
            StringBuilder builder = new StringBuilder();
            for (byte item : bytes) {
                builder.append(String.format("%02x", item));
            }
            return builder.toString();
        } catch (NoSuchAlgorithmException error) {
            throw new IllegalStateException("SHA-256 is unavailable", error);
        }
    }

    /** One archived message, in the order it belongs in the conversation. */
    private static final class Entry {
        final String sender;
        final String message;
        final String timestamp;
        final String messageId;

        Entry(String sender, String message, String timestamp, String messageId) {
            this.sender = sender;
            this.message = message;
            this.timestamp = timestamp;
            this.messageId = messageId;
        }
    }

    /** In-memory ordered view of one contact's archive file. */
    private static final class Conversation {
        final List<Entry> entries = new ArrayList<>();
        final HashSet<String> ids = new HashSet<>();
        // Direction-blind identity: sender comes from live bubble alignment,
        // which flips mid-scroll-animation, so the same message can arrive as
        // both "me" and "them". Text-level keys stop that double-store; the
        // accepted trade is that an identical text from the other side
        // collapses too (same-side repeats already collapse by design).
        final HashSet<String> textKeys = new HashSet<>();
    }

    /** A single visible message handed in from the accessibility scrape (already direction-tagged). */
    public static final class Line {
        public final String sender;
        public final String message;

        public Line(String sender, String message) {
            this.sender = sender;
            this.message = message;
        }
    }
}
