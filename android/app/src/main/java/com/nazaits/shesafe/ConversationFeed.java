package com.nazaits.shesafe;

import android.content.Context;

import java.util.List;

/**
 * The read API the on-device grooming-risk model uses to consume archived Instagram conversations.
 *
 * <p>SheSafe captures and stores DMs (see {@link ContactArchive}); this class is the single, stable
 * entry point the model team calls to pull that data in the exact shape the model expects. It does
 * not run any model itself.
 *
 * <p>Typical use from the model side:
 * <pre>
 *   ConversationFeed feed = new ConversationFeed(context);
 *   for (String contact : feed.contacts()) {
 *       String modelInput = feed.formatWindow(contact);   // "[THEM] ...\n[ME] ..." newest last
 *       float[] risk = yourOnDeviceModel.score(modelInput);
 *   }
 * </pre>
 *
 * <p>To score in near-real-time, register a {@link android.content.BroadcastReceiver} for
 * {@link #ACTION_CONVERSATION_UPDATED}; SheSafe broadcasts it (with extra {@link #EXTRA_USERNAME})
 * whenever a contact's archive gains new messages.
 *
 * <p>{@link #formatWindow} produces byte-for-byte the same string as the training pipeline's
 * {@code windows.format_chat_window} (python/src/shesafe_ai/windows.py), so there is no train/serve
 * skew: feed its output straight into the tokenizer.
 */
public class ConversationFeed {

    /** Broadcast action fired when a contact's archive gains new messages. Explicit to this app. */
    public static final String ACTION_CONVERSATION_UPDATED = "com.nazaits.shesafe.CONVERSATION_UPDATED";
    /** String extra on {@link #ACTION_CONVERSATION_UPDATED}: the contact whose archive changed. */
    public static final String EXTRA_USERNAME = "username";
    /** Default conversation window size, matching the pipeline's latest_window default. */
    public static final int DEFAULT_WINDOW = 40;

    private final ContactArchive archive;

    public ConversationFeed(Context context) {
        this.archive = new ContactArchive(context);
    }

    /** Display names of every contact that currently has an archived conversation. */
    public List<String> contacts() {
        return archive.listContacts();
    }

    /** The latest {@link #DEFAULT_WINDOW} messages for a contact, oldest first, newest last. */
    public List<ContactArchive.Line> window(String contact) {
        return window(contact, DEFAULT_WINDOW);
    }

    /** The latest {@code maxMessages} messages for a contact, oldest first, newest last. */
    public List<ContactArchive.Line> window(String contact, int maxMessages) {
        return archive.window(contact, maxMessages);
    }

    /** Model-ready string for a contact's latest window: {@code [ME]/[THEM]} lines joined by \n. */
    public String formatWindow(String contact) {
        return formatWindow(contact, DEFAULT_WINDOW);
    }

    /** Model-ready string for a contact's latest {@code maxMessages}: {@code [ME]/[THEM]} lines. */
    public String formatWindow(String contact, int maxMessages) {
        StringBuilder builder = new StringBuilder();
        for (ContactArchive.Line line : window(contact, maxMessages)) {
            if (builder.length() > 0) {
                builder.append('\n');
            }
            builder.append("me".equals(line.sender) ? "[ME] " : "[THEM] ").append(line.message);
        }
        return builder.toString();
    }
}
