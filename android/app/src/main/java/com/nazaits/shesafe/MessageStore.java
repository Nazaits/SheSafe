package com.nazaits.shesafe;

import android.content.Context;
import android.content.SharedPreferences;

import org.json.JSONException;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileOutputStream;
import java.io.FileReader;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.List;

public class MessageStore {
    private static final String PREFS = "shesafe_store";
    private static final String SEEN_PREFIX = "seen_";
    private static final int ROLLING_LIMIT = 50;

    private final Context context;
    private final File textFile;
    private final File jsonlFile;
    private final SharedPreferences prefs;

    public MessageStore(Context context) {
        this.context = context.getApplicationContext();
        this.textFile = new File(this.context.getFilesDir(), "messages.txt");
        this.jsonlFile = new File(this.context.getFilesDir(), "messages.jsonl");
        this.prefs = this.context.getSharedPreferences(PREFS, Context.MODE_PRIVATE);
    }

    public boolean append(MessageEvent event) {
        if (event.text.trim().isEmpty()) {
            return false;
        }
        String fingerprint = event.fingerprint();
        if (prefs.getBoolean(SEEN_PREFIX + fingerprint, false)) {
            return false;
        }

        try {
            String readableLine = "[" + event.timestamp + "] " + event.sourceApp + " | "
                    + event.conversation + " | "
                    + event.sender + ": " + event.text;
            appendLine(textFile, readableLine);
            appendLine(jsonlFile, event.toJson().toString());
            PublicLogExporter.append(context, readableLine);
            prefs.edit().putBoolean(SEEN_PREFIX + fingerprint, true).apply();
            return true;
        } catch (IOException | JSONException error) {
            throw new IllegalStateException("Could not store message", error);
        }
    }

    public List<MessageEvent> recentMessages() {
        ArrayDeque<MessageEvent> events = new ArrayDeque<>();
        if (!jsonlFile.exists()) {
            return new ArrayList<>();
        }

        try (BufferedReader reader = new BufferedReader(new FileReader(jsonlFile))) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.trim().isEmpty()) {
                    continue;
                }
                events.addLast(MessageEvent.fromJson(line));
                while (events.size() > ROLLING_LIMIT) {
                    events.removeFirst();
                }
            }
        } catch (IOException | JSONException error) {
            throw new IllegalStateException("Could not read recent messages", error);
        }
        return new ArrayList<>(events);
    }

    public List<MessageEvent> allMessages() {
        List<MessageEvent> events = new ArrayList<>();
        if (!jsonlFile.exists()) {
            return events;
        }

        try (BufferedReader reader = new BufferedReader(new FileReader(jsonlFile))) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (!line.trim().isEmpty()) {
                    events.add(MessageEvent.fromJson(line));
                }
            }
        } catch (IOException | JSONException error) {
            throw new IllegalStateException("Could not read message dashboard", error);
        }
        return events;
    }

    public void clear() {
        if (textFile.exists()) {
            textFile.delete();
        }
        if (jsonlFile.exists()) {
            jsonlFile.delete();
        }
        PublicLogExporter.clear(context);
        prefs.edit().clear().apply();
    }

    private void appendLine(File file, String line) throws IOException {
        try (FileOutputStream stream = new FileOutputStream(file, true)) {
            stream.write((line + "\n").getBytes(StandardCharsets.UTF_8));
        }
    }
}
