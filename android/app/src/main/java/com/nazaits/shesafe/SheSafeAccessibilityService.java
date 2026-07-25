package com.nazaits.shesafe;

import android.accessibilityservice.AccessibilityService;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.graphics.Rect;
import android.os.Build;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;
import android.view.accessibility.AccessibilityEvent;
import android.view.accessibility.AccessibilityNodeInfo;
import android.view.accessibility.AccessibilityWindowInfo;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class SheSafeAccessibilityService extends AccessibilityService {
    private static final String TAG = "SheSafeAccess";
    private static final int MAX_NODE_TEXTS = 80;
    private static final String INSTAGRAM_PACKAGE = "com.instagram.android";
    private PetOverlayController overlay;
    private MessageStore store;
    private ContactArchive archive;
    private ConversationFeed feed;
    private RiskAnalyzer analyzer;
    private ArchiveRiskScorer archiveScorer;
    private ConversationDetector conversationDetector;
    // Overlay state is driven ONLY by the neural score of the conversation the user is currently
    // viewing. These fields are touched ONLY on the scrape thread (scrapeExecutor, declared below).
    private String currentConversation;
    private RiskAssessment currentAssessment;
    // Last neural assessment per conversation, so re-opening a chat shows its
    // known risk instantly instead of resetting to calm until a re-score lands.
    private final Map<String, RiskAssessment> assessmentByConversation = new HashMap<>();

    // Persistence (archive merge + file rewrite, message-store writes) runs here — OFF the
    // accessibility/main thread — so the cat's animation on the main thread never stutters no
    // matter how much capturing/archiving is happening.
    private final ExecutorService persistExecutor = Executors.newSingleThreadExecutor();
    // Throttle the expensive per-event work (tree walks + archiving) to a few times a second.
    private static final long HEAVY_THROTTLE_MS = 300L;
    private long lastHeavyMs = 0L;
    // The screen read — getRootInActiveWindow + the node-tree walk — is a BINDER call into the
    // observed app's process. While Instagram is busy loading/animating a DM, those calls BLOCK the
    // caller for up to a couple of seconds. So the whole read runs on this single background thread,
    // NEVER the UI thread — the main thread stays free to animate Sena and to show/hide her promptly.
    // (This was the real cause of the "everything lags for seconds" behaviour on-device.)
    private final ExecutorService scrapeExecutor = Executors.newSingleThreadExecutor();
    private final Handler mainHandler = new Handler(Looper.getMainLooper());
    // Coalesce: at most one scan queued at a time, so an event burst collapses to a single read.
    private final java.util.concurrent.atomic.AtomicBoolean scanQueued =
            new java.util.concurrent.atomic.AtomicBoolean(false);
    // Mirror of overlay visibility, readable off the main thread (the overlay itself is only ever
    // touched on the main thread). Drives the show/hide decisions made on the scrape thread.
    private volatile boolean senaShown = false;

    // Watchdog: while Sena is visible, re-check every ~WATCHDOG_MS whether we're still inside a DM,
    // so she hides fast even on low-event screens like reels. This timer is cheap (main thread) — it
    // just pokes a scrape-thread scan; it does no node work itself.
    private static final long WATCHDOG_MS = 200L;
    private final Handler watchdogHandler = new Handler(Looper.getMainLooper());
    // Hide only after "not in a chat" holds for this long, so a single flaky detection frame
    // (or a momentary null window root) can't pop Sena off and straight back on. Scrape-thread only.
    private static final long HIDE_GRACE_MS = 200L;
    private long notChatSince = 0L;

    // ---------------------------------------------------------------------------------------------
    // DEV DEMO HARNESS — summon Sena and cycle her states WITHOUT Instagram, for testing on an
    // emulator. Triggered by the "DEMO SENA (DEV)" button in the dashboard (a same-app broadcast).
    // Remove this block + the button in MainActivity/activity_main.xml before a real release.
    public static final String ACTION_DEV_DEMO = "com.nazaits.shesafe.DEV_DEMO";
    private static final String[] DEMO_LEVELS = {"calm", "low", "medium", "high"};
    private static final long DEMO_STEP_MS = 2600L;
    private volatile boolean demoMode = false;
    private int demoIndex = 0;
    private final Handler demoHandler = new Handler(Looper.getMainLooper());
    private final BroadcastReceiver demoReceiver = new BroadcastReceiver() {
        @Override
        public void onReceive(Context context, Intent intent) {
            String mode = intent.getStringExtra("mode");
            if ("stop".equals(mode)) {
                stopDemo();
            } else if ("start".equals(mode)) {
                startDemo();
            } else if (demoMode) {
                stopDemo();
            } else {
                startDemo();
            }
        }
    };
    private final Runnable demoRunnable = new Runnable() {
        @Override
        public void run() {
            if (!demoMode || overlay == null) {
                return;
            }
            String level = DEMO_LEVELS[demoIndex % DEMO_LEVELS.length];
            demoIndex++;
            overlay.showRisk(new RiskAssessment(0, level,
                    java.util.Arrays.asList("DEV demo"), "demo"));
            demoHandler.postDelayed(this, DEMO_STEP_MS);
        }
    };

    private void startDemo() {
        if (overlay == null) {
            return;
        }
        demoMode = true;
        // Suspend the normal show/hide machinery so it can't fight the demo overlay.
        watchdogHandler.removeCallbacks(chatWatchdog);
        scanQueued.set(false);
        demoIndex = 0;
        demoHandler.removeCallbacks(demoRunnable);
        demoHandler.post(demoRunnable);
        Log.i(TAG, "DEV demo started");
    }

    private void stopDemo() {
        demoMode = false;
        demoHandler.removeCallbacks(demoRunnable);
        senaShown = false;
        if (overlay != null) {
            overlay.hide();
        }
        Log.i(TAG, "DEV demo stopped");
    }
    // ------------------------------------------------------------------ end DEV DEMO HARNESS ------

    @Override
    protected void onServiceConnected() {
        super.onServiceConnected();
        overlay = new PetOverlayController(this);
        store = new MessageStore(this);
        archive = new ContactArchive(this);
        feed = new ConversationFeed(this);
        // Hot path stays regex: assess() runs per captured message on the
        // accessibility thread, where a ~200ms neural call per message would
        // stall capture. The neural model scores archive windows instead, off
        // the broadcast, debounced and on a background thread (ArchiveRiskScorer).
        analyzer = new RiskAnalyzer();
        archiveScorer = new ArchiveRiskScorer(this, feed, (contact, assessment) -> {
            if (contact == null) {
                return;
            }
            // Re-post onto the scrape thread so the shared detection state (assessmentByConversation,
            // currentConversation, currentAssessment) is only ever touched there. The overlay call is
            // marshalled back to the main thread inside showOverlay.
            scrapeExecutor.execute(() -> {
                assessmentByConversation.put(contact, assessment);
                // Only the conversation currently on screen may drive the cat; a background re-score
                // of some other contact must not hijack it.
                if (contact.equals(currentConversation)) {
                    currentAssessment = assessment;
                    showOverlay(assessment);
                }
            });
        });
        conversationDetector = new ConversationDetector();

        // DEV DEMO HARNESS: listen for the dashboard's demo toggle (same-app broadcast). Remove for release.
        IntentFilter demoFilter = new IntentFilter(ACTION_DEV_DEMO);
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            registerReceiver(demoReceiver, demoFilter, Context.RECEIVER_NOT_EXPORTED);
        } else {
            registerReceiver(demoReceiver, demoFilter);
        }
    }

    @Override
    public void onAccessibilityEvent(AccessibilityEvent event) {
        if (event == null || demoMode) {
            return; // DEV demo owns the overlay; ignore live screen events while it runs.
        }
        CharSequence pkg = event.getPackageName();
        String packageName = pkg == null ? null : pkg.toString();
        // Only bother scanning when there's a decision to make: we're on a monitored app (maybe a
        // chat → show), or Sena is already up (maybe we left → hide). Otherwise ignore. This handler
        // stays trivially cheap so accessibility-event delivery is never blocked; the actual read is
        // done on the scrape thread.
        if (MonitoredApps.isMonitored(packageName) || senaShown) {
            postScan();
        }
    }

    /** Queue one screen read on the scrape thread, coalescing an event burst to a single pending scan. */
    private void postScan() {
        if (scanQueued.compareAndSet(false, true)) {
            scrapeExecutor.execute(scanTask);
        }
    }

    private final Runnable scanTask = new Runnable() {
        @Override
        public void run() {
            scanQueued.set(false);
            if (demoMode) {
                return;
            }
            try {
                processScreen();
            } catch (Throwable error) {
                Log.w(TAG, "screen read failed", error);
            }
        }
    };

    /**
     * One consolidated read of what's on screen — detect the chat, decide show/hide, and (throttled)
     * archive. Runs ONLY on {@link #scrapeExecutor}; every overlay change is marshalled to the main
     * thread via {@link #showOverlay}/{@link #hideOverlay}. The binder tree-walk here may block for a
     * while when Instagram is busy — that's fine, it's off the UI thread.
     */
    private void processScreen() {
        List<String> texts = new ArrayList<>();
        String packageName = null;
        AccessibilityNodeInfo root = getRootInActiveWindow();
        if (root != null) {
            CharSequence rootPackage = root.getPackageName();
            packageName = rootPackage == null ? null : rootPackage.toString();
            if (MonitoredApps.isMonitored(packageName)) {
                collectText(root, texts, new HashSet<>());
            }
            root.recycle();
        }

        if (!MonitoredApps.isMonitored(packageName)) {
            // Foreground isn't a monitored app (or the window was momentarily null). Hide only if the
            // monitored app is genuinely gone from the whole screen — the keyboard opening over a DM
            // keeps Instagram in the window list, so this won't wrongly hide her.
            if (senaShown && !isMonitoredAppOnScreen()) {
                leaveApp();
            }
            return;
        }

        if (texts.isEmpty()) {
            return;
        }

        String sourceApp = MonitoredApps.friendlyName(packageName);
        if (!conversationDetector.isChatThread(sourceApp, texts)) {
            // Not inside a DM (feed, reels, explore, inbox). Hide after a short grace so a single
            // flaky frame doesn't pop her off and straight back on.
            maybeHide();
            return;
        }

        // Confirmed inside a chat — cancel any pending hide and keep the watchdog alive so she still
        // hides fast the moment we leave, even if Instagram stops emitting events.
        notChatSince = 0L;
        armWatchdog();

        String conversation = conversationDetector.detect(sourceApp, texts);
        boolean conversationChanged = !"Unknown chat".equals(conversation)
                && !conversation.equals(currentConversation);
        if (conversationChanged) {
            currentConversation = conversation;
            currentAssessment = assessmentByConversation.get(conversation);
            archiveScorer.requestScore(conversation);
        }

        // Show her on entry, or re-show in this conversation's last-known state on a chat switch.
        if (!senaShown || conversationChanged) {
            showOverlay(currentAssessment);
        }

        // Throttle the heavy capture/archive work (second tree walk + file I/O) to a few times a second.
        long now = System.currentTimeMillis();
        if (now - lastHeavyMs < HEAVY_THROTTLE_MS) {
            return;
        }
        lastHeavyMs = now;

        // Instagram only for now: archive every message (both directions) to this contact's file.
        // Skip until we know who the chat is with, so we never dump into one "Unknown chat" bucket.
        if (INSTAGRAM_PACKAGE.equals(packageName) && !"Unknown chat".equals(conversation)) {
            archiveInstagramMessages(conversation);
        }

        List<MessageEvent> toPersist = new ArrayList<>();
        for (String text : texts) {
            if (MessageClassifier.isMessageLike(text)) {
                MessageEvent message = new MessageEvent(
                        "Open chat risk", text, sourceApp, conversation, null);
                if (analyzer.assess(java.util.Arrays.asList(message)).score >= 15) {
                    toPersist.add(message);
                }
            }
        }
        if (!toPersist.isEmpty()) {
            persistExecutor.submit(() -> {
                for (MessageEvent message : toPersist) {
                    store.append(message);
                }
            });
        }
    }

    /** Show Sena (marshalled to the main thread); records visibility for the off-thread decisions. */
    private void showOverlay(RiskAssessment assessment) {
        senaShown = true;
        mainHandler.post(() -> {
            // Re-check senaShown: if a hide/teardown was posted after this show, honour it (FIFO) and
            // don't re-add the bubble after it was torn down.
            if (overlay == null || !senaShown) {
                return;
            }
            if (assessment != null) {
                overlay.showRisk(assessment);
            } else {
                overlay.showCalm();
            }
        });
    }

    /** Hide Sena (marshalled to the main thread) and stop the watchdog. */
    private void hideOverlay() {
        senaShown = false;
        watchdogHandler.removeCallbacks(chatWatchdog);
        mainHandler.post(() -> {
            if (overlay != null) {
                overlay.hide();
            }
        });
    }

    /** We left the monitored app entirely — clear conversation state and hide. */
    private void leaveApp() {
        currentConversation = null;
        currentAssessment = null;
        notChatSince = 0L;
        hideOverlay();
    }

    // While Sena is up, poke a scrape-thread scan every WATCHDOG_MS so she still hides quickly on
    // screens that stop emitting events (e.g. reels). Cheap: does no node work on the main thread.
    private final Runnable chatWatchdog = new Runnable() {
        @Override
        public void run() {
            if (!senaShown) {
                return; // nothing to guard
            }
            postScan();
            watchdogHandler.postDelayed(this, WATCHDOG_MS);
        }
    };

    /**
     * Hide Sena once "not in a chat" has held for {@link #HIDE_GRACE_MS}, so a single flaky frame
     * (bad detection, momentary null root) can't pop her off and back on. Scrape thread only.
     */
    private void maybeHide() {
        if (!senaShown) {
            return;
        }
        long now = System.currentTimeMillis();
        if (notChatSince == 0L) {
            notChatSince = now;
            return;
        }
        if (now - notChatSince >= HIDE_GRACE_MS) {
            hideOverlay();
            currentConversation = null;
            currentAssessment = null;
            notChatSince = 0L;
        }
    }

    /** Keep the hide-watchdog running while Sena is on screen (idempotent). Handler is thread-safe. */
    private void armWatchdog() {
        watchdogHandler.removeCallbacks(chatWatchdog);
        watchdogHandler.postDelayed(chatWatchdog, WATCHDOG_MS);
    }

    /** True if any window currently on screen belongs to a monitored app (e.g. Instagram). */
    private boolean isMonitoredAppOnScreen() {
        List<AccessibilityWindowInfo> windows;
        try {
            windows = getWindows();
        } catch (Exception error) {
            return false;
        }
        if (windows == null) {
            return false;
        }
        boolean found = false;
        for (AccessibilityWindowInfo window : windows) {
            if (!found) {
                AccessibilityNodeInfo root = window.getRoot();
                if (root != null) {
                    CharSequence pkg = root.getPackageName();
                    if (pkg != null && MonitoredApps.isMonitored(pkg.toString())) {
                        found = true;
                    }
                    root.recycle();
                }
            }
            window.recycle();
        }
        return found;
    }

    @Override
    public void onInterrupt() {
        // onInterrupt runs on the main thread, so the overlay can be torn down directly here.
        watchdogHandler.removeCallbacks(chatWatchdog);
        demoMode = false;
        demoHandler.removeCallbacks(demoRunnable);
        senaShown = false;
        scanQueued.set(false);
        if (overlay != null) {
            overlay.hide();
        }
    }

    @Override
    public void onDestroy() {
        senaShown = false;
        if (overlay != null) {
            overlay.hide();
        }
        if (archiveScorer != null) {
            archiveScorer.close();
        }
        watchdogHandler.removeCallbacks(chatWatchdog);
        demoHandler.removeCallbacks(demoRunnable);
        try {
            unregisterReceiver(demoReceiver);
        } catch (IllegalArgumentException ignored) {
            // Receiver was never registered (service torn down before onServiceConnected).
        }
        scrapeExecutor.shutdown();
        persistExecutor.shutdown();
        super.onDestroy();
    }

    private void collectText(
            AccessibilityNodeInfo node,
            List<String> output,
            Set<String> seen
    ) {
        if (node == null || output.size() >= MAX_NODE_TEXTS) {
            return;
        }

        addNodeText(node.getText(), output, seen);
        addNodeText(node.getContentDescription(), output, seen);

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            addNodeText(node.getHintText(), output, seen);
            addNodeText(node.getTooltipText(), output, seen);
        }

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            addNodeText(node.getPaneTitle(), output, seen);
        }

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            addNodeText(node.getStateDescription(), output, seen);
        }

        for (int index = 0; index < node.getChildCount(); index++) {
            AccessibilityNodeInfo child = node.getChild(index);
            collectText(child, output, seen);
            if (child != null) {
                child.recycle();
            }
        }
    }

    /**
     * Instagram-only: re-read the active chat, tag each message as "me" or "them" by its
     * on-screen alignment, and append it to this contact's archive file. The archive keeps
     * every message; the risky-only {@link MessageStore} above still feeds the dashboard/overlay.
     *
     * <p>Capture is scoped structurally to the {@code message_list} RecyclerView (the only
     * container that holds real message bubbles). This excludes the header contact name, the
     * composer, the notes/story trays, and — critically — the inbox thread list, which has no
     * {@code message_list} at all, so browsing the inbox archives nothing instead of dumping
     * other contacts' names into this file.
     */
    private void archiveInstagramMessages(String conversation) {
        AccessibilityNodeInfo root = getRootInActiveWindow();
        if (root == null) {
            return;
        }
        try {
            Rect screen = new Rect();
            root.getBoundsInScreen(screen);
            if (screen.width() <= 0) {
                return;
            }
            List<AccessibilityNodeInfo> lists =
                    root.findAccessibilityNodeInfosByViewId(INSTAGRAM_PACKAGE + ":id/message_list");
            if (lists == null || lists.isEmpty()) {
                // No message thread on screen (e.g. the inbox) — capture nothing.
                return;
            }
            List<CapturedMessage> messages = new ArrayList<>();
            for (AccessibilityNodeInfo list : lists) {
                collectMessageNodes(list, messages, new HashSet<>(), screen, conversation);
                list.recycle();
            }
            // Sort into on-screen order (top -> bottom = oldest -> newest) so the scrape we hand to
            // the archive is chronological; the archive stitches scrapes together from there.
            java.util.Collections.sort(messages, (a, b) ->
                    a.top != b.top ? Integer.compare(a.top, b.top) : Integer.compare(a.left, b.left));
            List<ContactArchive.Line> lines = new ArrayList<>();
            for (CapturedMessage message : messages) {
                lines.add(new ContactArchive.Line(message.sender, message.text));
            }
            final String convo = conversation;
            // Merge + file rewrite happen off the main thread so capture never blocks the cat.
            persistExecutor.submit(() -> {
                if (archive.mergeScrape(convo, lines)) {
                    notifyModel(convo);
                }
            });
        } finally {
            root.recycle();
        }
    }

    /**
     * Tell the on-device model a contact's archive changed, so it can re-score. The model team
     * listens for {@link ConversationFeed#ACTION_CONVERSATION_UPDATED} and then pulls the fresh
     * window via {@link ConversationFeed}.
     */
    private void notifyModel(String conversation) {
        Intent intent = new Intent(ConversationFeed.ACTION_CONVERSATION_UPDATED);
        intent.setPackage(getPackageName());
        intent.putExtra(ConversationFeed.EXTRA_USERNAME, conversation);
        sendBroadcast(intent);
        // Debug only: show exactly what the model would receive. Logs message content, so this
        // should be removed or gated before a production release.
        Log.d(TAG, "Model feed updated for '" + conversation + "'\n" + feed.formatWindow(conversation));
    }

    private void collectMessageNodes(
            AccessibilityNodeInfo node,
            List<CapturedMessage> output,
            Set<String> seen,
            Rect screen,
            String conversation
    ) {
        if (node == null || output.size() >= MAX_NODE_TEXTS) {
            return;
        }

        CharSequence raw = node.getText();
        if (raw != null) {
            String value = raw.toString().trim();
            Rect bounds = new Rect();
            node.getBoundsInScreen(bounds);
            if (!value.isEmpty()
                    && value.length() <= 500
                    && !value.equalsIgnoreCase(conversation)
                    && !isActionLog(node)
                    && !isFullWidth(bounds, screen)
                    && seen.add(value)
                    && MessageClassifier.isMessageLike(value)
                    && !MessageClassifier.isConversationNoise(value)) {
                output.add(new CapturedMessage(value, directionFor(bounds, screen), bounds.top, bounds.left));
            }
        }

        for (int index = 0; index < node.getChildCount(); index++) {
            AccessibilityNodeInfo child = node.getChild(index);
            collectMessageNodes(child, output, seen, screen, conversation);
            if (child != null) {
                child.recycle();
            }
        }
    }

    /**
     * Date dividers ("YESTERDAY 9:34 AM") and system logs span the full thread width; real
     * message bubbles are always indented on at least one side. Reject anything that touches
     * both edges (within an ~8% margin).
     */
    private boolean isFullWidth(Rect bounds, Rect screen) {
        int margin = Math.max(1, screen.width() / 12);
        return bounds.left <= screen.left + margin && bounds.right >= screen.right - margin;
    }

    /**
     * Instagram tags system notices ("... turned on disappearing messages") with the
     * {@code message_action_log} view id; they are not conversation content.
     */
    private boolean isActionLog(AccessibilityNodeInfo node) {
        CharSequence id = node.getViewIdResourceName();
        return id != null && id.toString().endsWith("message_action_log");
    }

    /**
     * Direction from bubble alignment: outgoing ("me") bubbles hug the right edge, incoming
     * ("them") hug the left. Whichever edge the bubble sits closer to wins; ties (centered or
     * full-width text) fall back to "them", the safer default for risk assessment.
     */
    private String directionFor(Rect bubble, Rect screen) {
        int leftGap = Math.max(0, bubble.left - screen.left);
        int rightGap = Math.max(0, screen.right - bubble.right);
        return rightGap < leftGap ? "me" : "them";
    }

    private static final class CapturedMessage {
        final String text;
        final String sender;
        final int top;
        final int left;

        CapturedMessage(String text, String sender, int top, int left) {
            this.text = text;
            this.sender = sender;
            this.top = top;
            this.left = left;
        }
    }

    private void addNodeText(CharSequence text, List<String> output, Set<String> seen) {
        if (text == null || output.size() >= MAX_NODE_TEXTS) {
            return;
        }
        String value = text.toString().trim();
        if (!value.isEmpty() && value.length() <= 500 && seen.add(value)) {
            output.add(value);
        }
    }

}
