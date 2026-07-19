package com.nazaits.shesafe.demo;

import android.accessibilityservice.AccessibilityService;
import android.graphics.Color;
import android.graphics.PixelFormat;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;
import android.view.Gravity;
import android.view.View;
import android.view.WindowManager;
import android.widget.LinearLayout;
import android.widget.TextView;

public class DemoOverlayController {
    private static final String TAG = "SheSafeDemo";

    private final AccessibilityService service;
    private final WindowManager windowManager;
    private final Handler handler = new Handler(Looper.getMainLooper());
    private LinearLayout bubble;
    private DemoCompanionView companionView;
    private TextView messageText;
    private final Runnable hideRunnable = this::hide;

    public DemoOverlayController(AccessibilityService service) {
        this.service = service;
        this.windowManager = (WindowManager) service.getSystemService(AccessibilityService.WINDOW_SERVICE);
    }

    public void showIntro() {
        show(
                "I'm here. I'll quietly watch for unsafe patterns.",
                "#C7355B",
                true,
                false
        );
        handler.removeCallbacks(hideRunnable);
        handler.postDelayed(hideRunnable, 1300);
    }

    public void showLow(String category) {
        show(
                "Gentle check-in: this may be an early sign of " + category
                        + ". You're allowed to slow down and keep your boundaries.",
                "#B54708",
                false,
                false
        );
    }

    public void showHigh(String category) {
        show(
                "This feels unsafe. Pressure for private images or threats can escalate quickly. "
                        + "You do not owe anyone a photo. StopNCII.org can help protect intimate images "
                        + "without uploading the image itself.",
                "#B42318",
                false,
                true
        );
    }

    public void hide() {
        if (bubble != null) {
            try {
                windowManager.removeView(bubble);
            } catch (IllegalArgumentException exception) {
                Log.w(TAG, "Demo overlay was already removed", exception);
            }
            bubble = null;
            companionView = null;
            messageText = null;
        }
    }

    private void show(String message, String color, boolean wave, boolean alert) {
        handler.removeCallbacks(hideRunnable);
        ensureBubble();
        bubble.setBackgroundColor(Color.parseColor(color));
        companionView.setWave(wave);
        companionView.setAlert(alert);
        messageText.setText(message);
        bubble.setVisibility(View.VISIBLE);
    }

    private void ensureBubble() {
        if (bubble != null) {
            return;
        }

        bubble = new LinearLayout(service);
        bubble.setOrientation(LinearLayout.HORIZONTAL);
        bubble.setGravity(Gravity.CENTER_VERTICAL);
        bubble.setPadding(14, 12, 16, 12);

        companionView = new DemoCompanionView(service);
        bubble.addView(companionView);

        messageText = new TextView(service);
        messageText.setTextColor(Color.WHITE);
        messageText.setTextSize(14);
        messageText.setMaxWidth(560);
        messageText.setPadding(10, 0, 0, 0);
        bubble.addView(messageText);

        WindowManager.LayoutParams params = new WindowManager.LayoutParams(
                WindowManager.LayoutParams.WRAP_CONTENT,
                WindowManager.LayoutParams.WRAP_CONTENT,
                WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY,
                WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE
                        | WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL,
                PixelFormat.TRANSLUCENT
        );
        params.gravity = Gravity.BOTTOM | Gravity.CENTER_HORIZONTAL;
        params.y = 90;
        windowManager.addView(bubble, params);
        Log.d(TAG, "Demo overlay added");
    }
}
