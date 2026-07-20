package com.nazaits.shesafe;

import android.accessibilityservice.AccessibilityService;
import android.content.Intent;
import android.graphics.Rect;
import android.os.Build;
import android.util.Log;
import android.view.accessibility.AccessibilityEvent;
import android.view.accessibility.AccessibilityNodeInfo;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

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
            if (event.getEventType() == AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED
                    && activeMonitoredPackage != null
                    && overlay != null) {
                activeMonitoredPackage = null;
                currentConversation = null;
                currentAssessment = null;
                overlay.hide();
            }
            return;
        }

        // Show the cat once on entering a monitored app, in its last-known state
        // (calm until the neural model has scored the current conversation).
        boolean enteredApp = !packageName.equals(activeMonitoredPackage);
        activeMonitoredPackage = packageName;
        if (overlay != null && enteredApp) {
            if (currentAssessment != null) {
                overlay.showRisk(currentAssessment);
            } else {
                overlay.showCalm();
            }
        }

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
            // A non-chat screen (inbox, feed) within the app: keep the overlay in
            // its last stable state — do NOT touch it, so a flaky detection frame
            // cannot flicker the cat.
            return;
        }
        String conversation = conversationDetector.detect(sourceApp, texts);

        // Switched to a different conversation: show its last known risk instantly
        // (from cache), then request a fresh score of its current window — so an
        // already-archived risky chat lights the cat even with no new messages.
        if (!"Unknown chat".equals(conversation) && !conversation.equals(currentConversation)) {
            currentConversation = conversation;
            currentAssessment = assessmentByConversation.get(conversation);
            if (overlay != null) {
                if (currentAssessment != null) {
                    overlay.showRisk(currentAssessment);
                } else {
                    overlay.showCalm();
                }
            }
            archiveScorer.requestScore(conversation);
        }

        // Instagram only for now: archive every message (both directions) to this contact's file.
        // Skip until we know who the chat is with, so we never dump into one "Unknown chat" bucket.
        if (INSTAGRAM_PACKAGE.equals(packageName) && !"Unknown chat".equals(conversation)) {
            archiveInstagramMessages(conversation);
        }

        List<MessageEvent> currentBatch = new ArrayList<>();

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
                    store.append(message);
                }
            }
        }

        Log.d(TAG, "Captured " + texts.size() + " text values from "
                + packageName + ", evaluated " + currentBatch.size()
                + " open-chat candidates and persisted risky text only");
        // Overlay is intentionally NOT updated here — the neural ArchiveRiskScorer
        // drives it off the archive-update broadcast (stable, debounced).
    }

    @Override
    public void onInterrupt() {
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
            if (archive.mergeScrape(conversation, lines)) {
                notifyModel(conversation);
            }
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
