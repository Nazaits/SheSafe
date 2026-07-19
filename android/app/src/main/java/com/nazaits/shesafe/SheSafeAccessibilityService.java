package com.nazaits.shesafe;

import android.accessibilityservice.AccessibilityService;
import android.content.Intent;
import android.graphics.Rect;
import android.os.Build;
import android.util.Log;
import android.view.accessibility.AccessibilityEvent;
import android.view.accessibility.AccessibilityNodeInfo;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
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
            if (overlay != null) {
                overlay.showRisk(assessment);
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
                overlay.hide();
            }
            return;
        }

        activeMonitoredPackage = packageName;
        if (overlay != null) {
            overlay.showCalm();
        }

        List<String> texts = new ArrayList<>();
        collectEventText(event, texts);

        AccessibilityNodeInfo root = getRootInActiveWindow();
        if (root != null) {
            CharSequence rootPackage = root.getPackageName();
            if (rootPackage != null && !MonitoredApps.isMonitored(rootPackage.toString())) {
                root.recycle();
                renderCurrentRisk();
                return;
            }
            collectText(root, texts, new HashSet<>());
            root.recycle();
        }

        if (texts.isEmpty()) {
            Log.d(TAG, "No text exposed by " + packageName + " event=" + event.getEventType());
            renderCurrentRisk();
            return;
        }

        List<MessageEvent> currentBatch = new ArrayList<>();
        String sourceApp = MonitoredApps.friendlyName(packageName);
        if (!conversationDetector.isChatThread(sourceApp, texts)) {
            Log.d(TAG, "Ignored non-chat screen from " + packageName);
            renderHighestRisk(currentBatch);
            return;
        }
        String conversation = conversationDetector.detect(sourceApp, texts);

        // Instagram only for now: archive every message (both directions) to this contact's file.
        // Skip until we know who the chat is with, so we never dump into one "Unknown chat" bucket.
        if (INSTAGRAM_PACKAGE.equals(packageName) && !"Unknown chat".equals(conversation)) {
            archiveInstagramMessages(conversation);
        }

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
        renderHighestRisk(currentBatch);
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
            List<CapturedMessage> messages = new ArrayList<>();
            collectMessageNodes(root, messages, new HashSet<>(), screen, conversation);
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
            if (!value.isEmpty()
                    && value.length() <= 500
                    && !value.equalsIgnoreCase(conversation)
                    && seen.add(value)
                    && MessageClassifier.isMessageLike(value)
                    && !MessageClassifier.isConversationNoise(value)) {
                Rect bounds = new Rect();
                node.getBoundsInScreen(bounds);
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

    private void renderCurrentRisk() {
        RiskAssessment assessment = analyzer.assess(store.recentMessages());
        if (overlay != null) {
            overlay.showRisk(assessment);
        }
    }

    private void renderHighestRisk(List<MessageEvent> currentBatch) {
        RiskAssessment batchAssessment = analyzer.assess(currentBatch);
        if (overlay != null) {
            overlay.showRisk(batchAssessment);
        }
    }

}
