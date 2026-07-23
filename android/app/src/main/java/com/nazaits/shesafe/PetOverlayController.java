package com.nazaits.shesafe;

import android.accessibilityservice.AccessibilityService;
import android.content.Intent;
import android.content.res.AssetManager;
import android.content.res.Resources;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Color;
import android.graphics.PixelFormat;
import android.graphics.drawable.BitmapDrawable;
import android.graphics.drawable.Drawable;
import android.os.Handler;
import android.os.Looper;
import android.util.DisplayMetrics;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.View;
import android.view.ViewConfiguration;
import android.view.WindowManager;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.TextView;

import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * The floating "Sena" companion overlay. Sena is an animated pixel-art cat whose expression conveys
 * the current risk of the conversation on screen; the AI ({@link ModelRiskAnalyzer} via
 * {@link ArchiveRiskScorer}) supplies a {@link RiskAssessment} whose level drives her state:
 * calm→calm, low→notice, medium→concern, high→protect.
 *
 * <p>Frames live in {@code assets/sena/<state>_<n>.png} plus a {@code <state>_blink.png}. They are
 * true pixel sprites, drawn with bitmap filtering off so they stay crisp when scaled up. Motion is
 * frame-based (tail sway, ear-twitch, sweat-bead, angry tail-lash) with an occasional blink, on a
 * main-thread {@link Handler} loop.
 */
public class PetOverlayController {
    private static final String[] STATES = {"calm", "notice", "concern", "protect"};
    private static final Map<String, Integer> SPEED = new HashMap<>();
    private static final Map<String, Integer> COLOR = new HashMap<>();
    private static final Map<String, String> LABEL = new HashMap<>();
    static {
        SPEED.put("calm", 620); SPEED.put("notice", 420); SPEED.put("concern", 300); SPEED.put("protect", 180);
        COLOR.put("calm", 0xFF2FA98F); COLOR.put("notice", 0xFFE0A028); COLOR.put("concern", 0xFFEA7E2E); COLOR.put("protect", 0xFFDE3F46);
        LABEL.put("calm", "sve u redu"); LABEL.put("notice", "pazim"); LABEL.put("concern", "uspori malo"); LABEL.put("protect", "čuvam te");
    }

    private final AccessibilityService service;
    private final WindowManager windowManager;
    private final Map<String, Drawable[]> loops = new HashMap<>();
    private final Map<String, Drawable> blinks = new HashMap<>();

    private LinearLayout bubble;
    private ImageView senaView;
    private TextView statusText;
    private final Handler handler = new Handler(Looper.getMainLooper());

    private String state = "calm";
    private Drawable[] curLoop;
    private Drawable curBlink;
    private int curSpeed = 620;
    private int frameIndex = 0;
    private boolean blinking = false;
    private boolean running = false;

    public PetOverlayController(AccessibilityService service) {
        this.service = service;
        this.windowManager = (WindowManager) service.getSystemService(AccessibilityService.WINDOW_SERVICE);
        loadFrames();
        curLoop = loops.get("calm");
        curBlink = blinks.get("calm");
    }

    public void showCalm() {
        setState("calm");
    }

    public void showRisk(RiskAssessment assessment) {
        setState(stateFor(assessment == null ? "calm" : assessment.level));
    }

    /** True while Sena's bubble is attached to the window. */
    public boolean isVisible() {
        return bubble != null;
    }

    public void hide() {
        stopAnimation();
        if (bubble != null) {
            windowManager.removeView(bubble);
            bubble = null;
            senaView = null;
            statusText = null;
        }
    }

    private String stateFor(String level) {
        if ("high".equals(level)) return "protect";
        if ("medium".equals(level)) return "concern";
        if ("low".equals(level)) return "notice";
        return "calm";
    }

    private void setState(String next) {
        ensureBubble();
        this.state = next;
        this.curLoop = loops.get(next);
        this.curBlink = blinks.get(next);
        this.curSpeed = SPEED.containsKey(next) ? SPEED.get(next) : 500;
        this.frameIndex = 0;
        this.blinking = false;
        if (senaView != null && curLoop != null && curLoop.length > 0) {
            senaView.setImageDrawable(curLoop[0]);
        }
        if (statusText != null) {
            statusText.setText(LABEL.containsKey(next) ? LABEL.get(next) : "");
            statusText.setTextColor(COLOR.containsKey(next) ? COLOR.get(next) : Color.WHITE);
        }
    }

    private void ensureBubble() {
        if (bubble != null) {
            return;
        }
        Resources res = service.getResources();
        float density = res.getDisplayMetrics().density;
        int spriteW = Math.round(112 * density);
        int spriteH = Math.round(spriteW * 65f / 52f); // sprite is 52x65

        bubble = new LinearLayout(service);
        bubble.setOrientation(LinearLayout.VERTICAL);
        bubble.setGravity(Gravity.CENTER);

        senaView = new ImageView(service);
        senaView.setScaleType(ImageView.ScaleType.FIT_CENTER);
        senaView.setLayoutParams(new LinearLayout.LayoutParams(spriteW, spriteH));

        statusText = new TextView(service);
        statusText.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        statusText.setGravity(Gravity.CENTER);
        statusText.setIncludeFontPadding(false);
        statusText.setShadowLayer(4f, 0f, 1f, 0x99000000);

        bubble.addView(senaView);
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
        DisplayMetrics metrics = res.getDisplayMetrics();
        params.gravity = Gravity.TOP | Gravity.START;
        if (savedX >= 0) {
            params.x = savedX;
            params.y = savedY;
        } else {
            params.x = metrics.widthPixels - spriteW - Math.round(16 * density);
            params.y = Math.round(metrics.heightPixels * 0.60f);
        }
        windowManager.addView(bubble, params);
        attachDrag(params, metrics);

        startAnimation();
    }

    // Remembered position so Sena stays where the user last dragged her, across hide/show.
    private int savedX = -1;
    private int savedY = -1;

    /**
     * Lets the user drag Sena anywhere on screen. A tap (no drag) opens the dashboard — tapping
     * never changes her expression.
     */
    private void attachDrag(WindowManager.LayoutParams params, DisplayMetrics metrics) {
        final int slop = ViewConfiguration.get(service).getScaledTouchSlop();
        bubble.setOnTouchListener(new View.OnTouchListener() {
            int startX, startY;
            float downX, downY;
            boolean moved;

            @Override
            public boolean onTouch(View v, MotionEvent e) {
                switch (e.getActionMasked()) {
                    case MotionEvent.ACTION_DOWN:
                        startX = params.x;
                        startY = params.y;
                        downX = e.getRawX();
                        downY = e.getRawY();
                        moved = false;
                        return true;
                    case MotionEvent.ACTION_MOVE:
                        int dx = (int) (e.getRawX() - downX);
                        int dy = (int) (e.getRawY() - downY);
                        if (Math.abs(dx) > slop || Math.abs(dy) > slop) {
                            moved = true;
                        }
                        if (moved) {
                            int maxX = Math.max(0, metrics.widthPixels - v.getWidth());
                            int maxY = Math.max(0, metrics.heightPixels - v.getHeight());
                            params.x = Math.min(Math.max(0, startX + dx), maxX);
                            params.y = Math.min(Math.max(0, startY + dy), maxY);
                            savedX = params.x;
                            savedY = params.y;
                            if (bubble != null) {
                                windowManager.updateViewLayout(bubble, params);
                            }
                        }
                        return true;
                    case MotionEvent.ACTION_UP:
                        if (!moved) {
                            openDashboard();
                        }
                        return true;
                    default:
                        return false;
                }
            }
        });
    }

    private void startAnimation() {
        if (running) {
            return;
        }
        running = true;
        handler.postDelayed(loopRunnable, curSpeed);
        handler.postDelayed(blinkRunnable, 3000);
    }

    private void stopAnimation() {
        running = false;
        handler.removeCallbacks(loopRunnable);
        handler.removeCallbacks(blinkRunnable);
    }

    private final Runnable loopRunnable = new Runnable() {
        @Override
        public void run() {
            if (!running) {
                return;
            }
            if (senaView != null && curLoop != null && curLoop.length > 0 && !blinking) {
                frameIndex = (frameIndex + 1) % curLoop.length;
                senaView.setImageDrawable(curLoop[frameIndex]);
            }
            handler.postDelayed(this, curSpeed);
        }
    };

    private final Runnable blinkRunnable = new Runnable() {
        @Override
        public void run() {
            if (!running) {
                return;
            }
            if (senaView != null && curBlink != null) {
                blinking = true;
                senaView.setImageDrawable(curBlink);
                handler.postDelayed(() -> blinking = false, 130);
            }
            long next = ("protect".equals(state) ? 5000 : 3200) + (long) (Math.random() * 1800);
            handler.postDelayed(this, next);
        }
    };

    private void loadFrames() {
        AssetManager am = service.getAssets();
        Resources res = service.getResources();
        for (String st : STATES) {
            List<Drawable> frames = new ArrayList<>();
            for (int i = 0; ; i++) {
                Drawable d = loadAsset(am, res, "sena/" + st + "_" + i + ".png");
                if (d == null) {
                    break;
                }
                frames.add(d);
            }
            loops.put(st, frames.toArray(new Drawable[0]));
            blinks.put(st, loadAsset(am, res, "sena/" + st + "_blink.png"));
        }
    }

    private Drawable loadAsset(AssetManager am, Resources res, String path) {
        BitmapFactory.Options opts = new BitmapFactory.Options();
        opts.inScaled = false; // keep native pixel dimensions
        try (InputStream is = am.open(path)) {
            Bitmap bmp = BitmapFactory.decodeStream(is, null, opts);
            if (bmp == null) {
                return null;
            }
            BitmapDrawable d = new BitmapDrawable(res, bmp);
            d.setFilterBitmap(false); // nearest-neighbour: crisp pixels when scaled up
            return d;
        } catch (IOException error) {
            return null;
        }
    }

    private void openDashboard() {
        Intent intent = new Intent(service, MainActivity.class);
        intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_SINGLE_TOP);
        service.startActivity(intent);
    }
}
