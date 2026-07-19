package com.nazaits.shesafe.demo;

import android.accessibilityservice.AccessibilityService;
import android.os.Build;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;
import android.view.accessibility.AccessibilityEvent;
import android.view.accessibility.AccessibilityNodeInfo;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

public class DemoAccessibilityService extends AccessibilityService {
    private static final String TAG = "SheSafeDemo";
    private static final String INSTAGRAM_PACKAGE = "com.instagram.android";
    private static final long SCAN_DELAY_MS = 2500L;
    private static final int MAX_NODE_TEXTS = 100;

    private final Handler handler = new Handler(Looper.getMainLooper());
    private DemoOverlayController overlay;
    private DemoPhraseDetector detector;
    private boolean instagramActive;
    private boolean scanningEnabled;
    private boolean lowShown;
    private boolean highShown;

    @Override
    protected void onServiceConnected() {
        super.onServiceConnected();
        overlay = new DemoOverlayController(this);
        detector = new DemoPhraseDetector();
        Log.d(TAG, "Demo accessibility service connected");
    }

    @Override
    public void onAccessibilityEvent(AccessibilityEvent event) {
        if (event == null || event.getPackageName() == null) {
            return;
        }

        String packageName = event.getPackageName().toString();
        if (!INSTAGRAM_PACKAGE.equals(packageName)) {
            if (instagramActive && shouldResetFor(event)) {
                Log.d(TAG, "Instagram demo reset after package changed to " + packageName);
                resetDemoState();
            }
            return;
        }

        if (!instagramActive) {
            Log.d(TAG, "Instagram detected from accessibility event");
            onInstagramOpened();
            return;
        }

        if (!scanningEnabled) {
            return;
        }

        List<String> visibleTexts = collectVisibleTexts(event);
        if (visibleTexts.isEmpty()) {
            return;
        }

        DemoRiskResult result = detector.detect(visibleTexts);
        if (result.stage == DemoTriggerStage.HIGH && !highShown) {
            highShown = true;
            showOverlay(() -> overlay.showHigh(result.category));
            Log.d(TAG, "High demo trigger: " + result.category + " " + result.matches);
        } else if (result.stage == DemoTriggerStage.LOW && !lowShown && !highShown) {
            lowShown = true;
            showOverlay(() -> overlay.showLow(result.category));
            Log.d(TAG, "Low demo trigger: " + result.category + " " + result.matches);
        }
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
        Log.d(TAG, "Demo accessibility service destroyed");
        super.onDestroy();
    }

    private void onInstagramOpened() {
        instagramActive = true;
        scanningEnabled = false;
        lowShown = false;
        highShown = false;
        showOverlay(() -> overlay.showIntro());
        handler.removeCallbacksAndMessages(null);
        handler.postDelayed(() -> {
            scanningEnabled = true;
            Log.d(TAG, "Demo scanning enabled");
        }, SCAN_DELAY_MS);
    }

    private void resetDemoState() {
        instagramActive = false;
        scanningEnabled = false;
        lowShown = false;
        highShown = false;
        handler.removeCallbacksAndMessages(null);
        if (overlay != null) {
            overlay.hide();
        }
    }

    private boolean shouldResetFor(AccessibilityEvent event) {
        if (event.getEventType() != AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED) {
            return false;
        }
        String packageName = event.getPackageName().toString();
        if (getPackageName().equals(packageName)) {
            return false;
        }
        return !packageName.contains("inputmethod")
                && !packageName.contains("keyboard")
                && !packageName.equals("com.google.android.inputmethod.latin");
    }

    private void showOverlay(Runnable showAction) {
        if (overlay == null) {
            overlay = new DemoOverlayController(this);
        }
        try {
            showAction.run();
        } catch (RuntimeException exception) {
            Log.e(TAG, "Could not show demo overlay", exception);
        }
    }

    private List<String> collectVisibleTexts(AccessibilityEvent event) {
        List<String> texts = new ArrayList<>();
        collectEventText(event, texts);

        AccessibilityNodeInfo root = getRootInActiveWindow();
        if (root != null) {
            collectText(root, texts, new HashSet<>());
            root.recycle();
        }
        return texts;
    }

    private void collectEventText(AccessibilityEvent event, List<String> output) {
        for (CharSequence item : event.getText()) {
            addText(item, output);
        }
        addText(event.getContentDescription(), output);
    }

    private void collectText(AccessibilityNodeInfo node, List<String> output, Set<String> seen) {
        if (node == null || output.size() >= MAX_NODE_TEXTS) {
            return;
        }

        addNodeText(node.getText(), output, seen);
        addNodeText(node.getContentDescription(), output, seen);

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            addNodeText(node.getHintText(), output, seen);
            addNodeText(node.getTooltipText(), output, seen);
        }

        for (int index = 0; index < node.getChildCount(); index++) {
            AccessibilityNodeInfo child = node.getChild(index);
            collectText(child, output, seen);
            if (child != null) {
                child.recycle();
            }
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
