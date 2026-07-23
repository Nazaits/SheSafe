package com.nazaits.shesafe;

import android.accessibilityservice.AccessibilityService;
import android.content.Intent;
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
    private String activeMonitoredPackage;
    // Overlay state is driven ONLY by the neural score of the conversation the
    // user is currently viewing — never by the per-event regex pass, which
    // flickered the cat to "medium" on any keyword-bearing frame. These two
    // fields are touched only on the accessibility/main thread.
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
    // Watchdog: while Sena is visible, re-check every ~200ms whether we're still inside a DM, so
    // she hides fast even on low-event screens like reels (which barely emit accessibility events).
    private static final long WATCHDOG_MS = 200L;
    private final Handler watchdogHandler = new Handler(Looper.getMainLooper());
    // Hide only after "not in a chat" holds for this long, so a single flaky detection frame
    // (or a momentary null window root) can't pop Sena off and straight back on.
    private static final long HIDE_GRACE_MS = 350L;
    private long notChatSince = 0L;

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
            assessmentByConversation.put(contact, assessment);
            // Only the conversation currently on screen may drive the cat; a
            // background re-score of some other contact must not hijack it.
            if (contact.equals(currentConversation)) {
                currentAssessment = assessment;
                if (overlay != null) {
                    overlay.showRisk(assessment);
                }
            }
        });
        conversationDetector = new ConversationDetector();
    }

    @Override
    public void onAccessibilityEvent(AccessibilityEvent event) {
        if (event == null) {
            return;
        }

        String packageName = event.getPackageName() == null
                ? null
                : event.getPackageName().toString();

        if (!MonitoredApps.isMonitored(packageName)) {
            // An unmonitored window came to the front (home screen, another app, or the on-screen
            // keyboard). Hide Sena only if the monitored app is genuinely gone from the screen —
            // checking the window list keeps the keyboard popping up over a chat from wrongly
            // hiding her.
            if (event.getEventType() == AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED
                    && activeMonitoredPackage != null
                    && !isMonitoredAppOnScreen()) {
                activeMonitoredPackage = null;
                currentConversation = null;
                currentAssessment = null;
                notChatSince = 0L;
                if (overlay != null && overlay.isVisible()) {
                    overlay.hide();
                }
            }
            return;
        }

        activeMonitoredPackage = packageName;

        // Detection (which DM we're in → show/hide) runs on EVERY event, so leaving a chat hides
        // her instantly. Only the expensive archiving further down is throttled.
        List<String> texts = new ArrayList<>();
        collectEventText(event, texts);

        AccessibilityNodeInfo root = getRootInActiveWindow();
        if (root != null) {
            CharSequence rootPackage = root.getPackageName();
            if (rootPackage != null && !MonitoredApps.isMonitored(rootPackage.toString())) {
                root.recycle();
                return;
            }
            collectText(root, texts, new HashSet<>());
            root.recycle();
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

        // Confirmed inside a chat — cancel any pending hide and keep the watchdog alive so she
        // still hides fast the moment we leave, even if Instagram stops emitting events.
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

        // Inside a chat: make sure Sena is present, in this conversation's last-known state —
        // this both shows her on entry and re-shows her if she was torn down (interrupt/rebind).
        if (overlay != null && (!overlay.isVisible() || conversationChanged)) {
            if (currentAssessment != null) {
                overlay.showRisk(currentAssessment);
            } else {
                overlay.showCalm();
            }
        }

        // Throttle the heavy capture/persist work (second tree walk + file I/O) to a few times a
        // second so it never saturates the main thread; detection + show/hide above run every frame.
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

        List<MessageEvent> currentBatch = new ArrayList<>();
        List<MessageEvent> toPersist = new ArrayList<>();

        for (String text : texts) {
            if (MessageClassifier.isMessageLike(text)) {
                MessageEvent message = new MessageEvent(
                        "Open chat risk",
                        text,
                        sourceApp,
                        conversation,
                        null
                );
                currentBatch.add(message);
                RiskAssessment singleMessageRisk = analyzer.assess(java.util.Arrays.asList(message));
                if (singleMessageRisk.score >= 15) {
                    toPersist.add(message);
                }
            }
        }
        if (!toPersist.isEmpty()) {
            // Dashboard-store writes also go off the main thread.
            persistExecutor.submit(() -> {
                for (MessageEvent message : toPersist) {
                    store.append(message);
                }
            });
        }

        Log.d(TAG, "Captured " + texts.size() + " text values from "
                + packageName + ", evaluated " + currentBatch.size()
                + " open-chat candidates and persisted risky text only");
        // Overlay is intentionally NOT updated here — the neural ArchiveRiskScorer
        // drives it off the archive-update broadcast (stable, debounced).
    }

    private final Runnable chatWatchdog = new Runnable() {
        @Override
        public void run() {
            if (overlay == null || !overlay.isVisible()) {
                return; // nothing to guard
            }
            if (isCurrentlyInChat()) {
                notChatSince = 0L;
            } else if (maybeHide()) {
                return; // hidden after the grace — stop watching until she's shown again
            }
            watchdogHandler.postDelayed(this, WATCHDOG_MS);
        }
    };

    /**
     * Hide Sena only once "not in a chat" has held for {@link #HIDE_GRACE_MS}, so a single flaky
     * frame (bad detection, momentary null root) can't pop her off and back on. Returns true if
     * she was actually hidden.
     */
    private boolean maybeHide() {
        if (overlay == null || !overlay.isVisible()) {
            return false;
        }
        long now = System.currentTimeMillis();
        if (notChatSince == 0L) {
            notChatSince = now;
            return false;
        }
        if (now - notChatSince >= HIDE_GRACE_MS) {
            overlay.hide();
            currentConversation = null;
            notChatSince = 0L;
            return true;
        }
        return false;
    }

    /** Keep the hide-watchdog running while Sena is on screen (idempotent). */
    private void armWatchdog() {
        watchdogHandler.removeCallbacks(chatWatchdog);
        watchdogHandler.postDelayed(chatWatchdog, WATCHDOG_MS);
    }

    /** Fresh check of the active window: are we inside a monitored-app chat thread right now? */
    private boolean isCurrentlyInChat() {
        AccessibilityNodeInfo root = getRootInActiveWindow();
        if (root == null) {
            return false;
        }
        try {
            CharSequence pkg = root.getPackageName();
            if (pkg == null || !MonitoredApps.isMonitored(pkg.toString())) {
                return false;
            }
            List<String> texts = new ArrayList<>();
            collectText(root, texts, new HashSet<>());
            return conversationDetector.isChatThread(
                    MonitoredApps.friendlyName(pkg.toString()), texts);
        } finally {
            root.recycle();
        }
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
        for (AccessibilityWindowInfo window : windows) {
            AccessibilityNodeInfo root = window.getRoot();
            if (root == null) {
                continue;
            }
            CharSequence pkg = root.getPackageName();
            boolean monitored = pkg != null && MonitoredApps.isMonitored(pkg.toString());
            root.recycle();
            if (monitored) {
                return true;
            }
        }
        return false;
    }

    @Override
    public void onInterrupt() {
        // The overlay is torn down, so drop the active-app tracker too — otherwise the next
        // event in the same app looks like "already entered" and the cat never comes back.
        activeMonitoredPackage = null;
        watchdogHandler.removeCallbacks(chatWatchdog);
        if (overlay != null) {
            overlay.hide();
        }
    }

    @Override
    public void onDestroy() {
        if (overlay != null) {
            overlay.hide();
        }
        if (archiveScorer != null) {
            archiveScorer.close();
        }
        watchdogHandler.removeCallbacks(chatWatchdog);
        persistExecutor.shutdown();
        super.onDestroy();
    }

    private void collectEventText(AccessibilityEvent event, List<String> output) {
        for (CharSequence item : event.getText()) {
            addText(item, output);
        }
        addText(event.getContentDescription(), output);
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

    private void addText(CharSequence text, List<String> output) {
        if (text == null || output.size() >= MAX_NODE_TEXTS) {
            return;
        }
        String value = text.toString().trim();
        if (!value.isEmpty() && value.length() <= 500) {
            output.add(value);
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
