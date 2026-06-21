package com.nazaits.shesafe;

import android.accessibilityservice.AccessibilityService;
import android.content.Intent;
import android.graphics.Color;
import android.graphics.PixelFormat;
import android.view.Gravity;
import android.view.WindowManager;
import android.widget.LinearLayout;
import android.widget.TextView;

public class PetOverlayController {
    private final AccessibilityService service;
    private final WindowManager windowManager;
    private LinearLayout bubble;
    private TextView catFace;
    private TextView statusText;

    public PetOverlayController(AccessibilityService service) {
        this.service = service;
        this.windowManager = (WindowManager) service.getSystemService(AccessibilityService.WINDOW_SERVICE);
    }

    public void showCalm() {
        showOrUpdate("=^.^=", "watching", "#C7355B");
    }

    public void showRisk(RiskAssessment assessment) {
        if ("high".equals(assessment.level)) {
            showOrUpdate("=O.O=", "high risk", "#B42318");
        } else if ("medium".equals(assessment.level)) {
            showOrUpdate("=o.o=", "check this", "#B54708");
        } else if ("low".equals(assessment.level)) {
            showOrUpdate("=^.^;=", "notice", "#C7355B");
        } else {
            showCalm();
        }
    }

    public void hide() {
        if (bubble != null) {
            windowManager.removeView(bubble);
            bubble = null;
        }
    }

    private void showOrUpdate(String face, String label, String color) {
        if (bubble == null) {
            bubble = new LinearLayout(service);
            bubble.setOrientation(LinearLayout.VERTICAL);
            bubble.setGravity(Gravity.CENTER);
            bubble.setPadding(18, 10, 18, 10);

            catFace = new TextView(service);
            catFace.setTextColor(Color.WHITE);
            catFace.setTextSize(18);
            catFace.setGravity(Gravity.CENTER);
            catFace.setIncludeFontPadding(false);

            statusText = new TextView(service);
            statusText.setTextColor(Color.WHITE);
            statusText.setTextSize(11);
            statusText.setGravity(Gravity.CENTER);
            statusText.setIncludeFontPadding(false);

            bubble.addView(catFace);
            bubble.addView(statusText);

            WindowManager.LayoutParams params = new WindowManager.LayoutParams(
                    WindowManager.LayoutParams.WRAP_CONTENT,
                    WindowManager.LayoutParams.WRAP_CONTENT,
                    WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY,
                    WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE
                            | WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL
                            | WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
                    PixelFormat.TRANSLUCENT
            );
            params.gravity = Gravity.BOTTOM | Gravity.END;
            params.x = 24;
            params.y = 120;
            windowManager.addView(bubble, params);
            bubble.setOnClickListener(view -> openDashboard());
        }

        catFace.setText(face);
        statusText.setText(label);
        bubble.setBackgroundColor(Color.parseColor(color));
    }

    private void openDashboard() {
        Intent intent = new Intent(service, MainActivity.class);
        intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_SINGLE_TOP);
        service.startActivity(intent);
    }
}
