package com.nazaits.shesafe;

import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.os.Build;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Bridges the archive team's capture pipeline to the on-device model.
 *
 * Listens for {@link ConversationFeed#ACTION_CONVERSATION_UPDATED}, debounces
 * per contact (captures arrive in bursts while a chat is on screen), then on a
 * background thread pulls the contact's latest window via {@link ConversationFeed},
 * renders it in the model's training format, scores it, and hands the
 * {@link RiskAssessment} to the listener on the main thread.
 *
 * Deliberately consumes {@code feed.window(...)} (structured lines) instead of
 * {@code feed.formatWindow(...)}: the [ME]/[THEM] format matches the OLD python
 * pipeline, while the shipped model was trained on WindowRenderer's "me:/them:"
 * lines. Rendering stays on our side to preserve train/serve parity.
 */
public final class ArchiveRiskScorer implements AutoCloseable {

    public interface Listener {
        void onAssessment(String contact, RiskAssessment assessment);
    }

    private static final String TAG = "SheSafeArchiveScorer";
    private static final long DEBOUNCE_MS = 2000;

    private final Context context;
    private final ConversationFeed feed;
    private final Listener listener;
    private final ModelRiskAnalyzer neural;
    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private final Handler mainHandler = new Handler(Looper.getMainLooper());
    private final Map<String, Runnable> pending = new HashMap<>();

    private final BroadcastReceiver receiver = new BroadcastReceiver() {
        @Override
        public void onReceive(Context ignored, Intent intent) {
            String contact = intent.getStringExtra(ConversationFeed.EXTRA_USERNAME);
            if (contact != null && !contact.trim().isEmpty()) {
                scheduleScore(contact.trim());
            }
        }
    };

    public ArchiveRiskScorer(Context context, ConversationFeed feed, Listener listener) {
        this.context = context.getApplicationContext();
        this.feed = feed;
        this.listener = listener;
        this.neural = new ModelRiskAnalyzer(this.context);

        IntentFilter filter = new IntentFilter(ConversationFeed.ACTION_CONVERSATION_UPDATED);
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            this.context.registerReceiver(receiver, filter, Context.RECEIVER_NOT_EXPORTED);
        } else {
            this.context.registerReceiver(receiver, filter);
        }
        Log.i(TAG, "listening for archive updates");
    }

    /**
     * Score a contact's current window on demand — even with no new messages —
     * so entering an already-archived risky chat still refreshes the overlay.
     * Debounced like the broadcast path, so rapid chat-switching is cheap.
     */
    public void requestScore(String contact) {
        if (contact != null && !contact.trim().isEmpty()) {
            scheduleScore(contact.trim());
        }
    }

    private synchronized void scheduleScore(String contact) {
        Runnable existing = pending.remove(contact);
        if (existing != null) {
            mainHandler.removeCallbacks(existing);
        }
        Runnable task = () -> {
            synchronized (this) {
                pending.remove(contact);
            }
            executor.submit(() -> score(contact));
        };
        pending.put(contact, task);
        mainHandler.postDelayed(task, DEBOUNCE_MS);
    }

    private void score(String contact) {
        try {
            List<ContactArchive.Line> window =
                    feed.window(contact, WindowRenderer.WINDOW_MESSAGES);
            if (window.isEmpty()) {
                return;
            }
            String text = WindowRenderer.renderArchive(window);
            long start = System.nanoTime();
            RiskAssessment assessment = neural.assessWindowText(text);
            if (assessment == null) {
                Log.w(TAG, "model unavailable, skipping '" + contact + "'");
                return;
            }
            Log.i(TAG, "scored '" + contact + "' (" + window.size() + " msgs, "
                    + (System.nanoTime() - start) / 1_000_000 + " ms): level="
                    + assessment.level + " score=" + assessment.score
                    + " reasons=" + assessment.reasons);
            mainHandler.post(() -> listener.onAssessment(contact, assessment));
        } catch (Throwable error) {
            Log.w(TAG, "scoring failed for '" + contact + "'", error);
        }
    }

    @Override
    public void close() {
        try {
            context.unregisterReceiver(receiver);
        } catch (IllegalArgumentException ignored) {
            // Already unregistered.
        }
        executor.shutdown();
    }
}
