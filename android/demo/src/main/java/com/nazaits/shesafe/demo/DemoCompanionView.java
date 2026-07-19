package com.nazaits.shesafe.demo;

import android.animation.ValueAnimator;
import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.RectF;
import android.view.View;
import android.view.animation.AccelerateDecelerateInterpolator;

public class DemoCompanionView extends View {
    private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private float pulse;
    private float wave;
    private boolean alert;

    public DemoCompanionView(Context context) {
        super(context);
        setLayerType(View.LAYER_TYPE_SOFTWARE, null);
        ValueAnimator animator = ValueAnimator.ofFloat(0f, 1f);
        animator.setDuration(1400);
        animator.setRepeatCount(ValueAnimator.INFINITE);
        animator.setRepeatMode(ValueAnimator.REVERSE);
        animator.setInterpolator(new AccelerateDecelerateInterpolator());
        animator.addUpdateListener(animation -> {
            pulse = (float) animation.getAnimatedValue();
            invalidate();
        });
        animator.start();
    }

    public void setWave(boolean enabled) {
        wave = enabled ? 1f : 0f;
        alert = false;
        invalidate();
    }

    public void setAlert(boolean enabled) {
        alert = enabled;
        wave = 0f;
        invalidate();
    }

    @Override
    protected void onMeasure(int widthMeasureSpec, int heightMeasureSpec) {
        setMeasuredDimension(110, 110);
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        float bob = (pulse - 0.5f) * 6f;
        float cx = getWidth() / 2f;
        float cy = getHeight() / 2f + bob;

        paint.setStyle(Paint.Style.FILL);
        paint.setShadowLayer(10f, 0f, 4f, Color.argb(60, 0, 0, 0));
        paint.setColor(alert ? Color.rgb(196, 38, 52) : Color.rgb(199, 53, 91));
        canvas.drawOval(new RectF(cx - 34, cy - 26, cx + 34, cy + 36), paint);

        paint.clearShadowLayer();
        Path leftEar = new Path();
        leftEar.moveTo(cx - 30, cy - 20);
        leftEar.lineTo(cx - 19, cy - 46);
        leftEar.lineTo(cx - 7, cy - 22);
        leftEar.close();
        canvas.drawPath(leftEar, paint);

        Path rightEar = new Path();
        rightEar.moveTo(cx + 30, cy - 20);
        rightEar.lineTo(cx + 19, cy - 46);
        rightEar.lineTo(cx + 7, cy - 22);
        rightEar.close();
        canvas.drawPath(rightEar, paint);

        paint.setColor(Color.WHITE);
        float eyeHeight = alert ? 7f : Math.max(2f, 8f - pulse * 5f);
        canvas.drawOval(new RectF(cx - 19, cy - 7, cx - 9, cy - 7 + eyeHeight), paint);
        canvas.drawOval(new RectF(cx + 9, cy - 7, cx + 19, cy - 7 + eyeHeight), paint);

        paint.setColor(Color.WHITE);
        Path nose = new Path();
        nose.moveTo(cx, cy + 6);
        nose.lineTo(cx - 5, cy + 13);
        nose.lineTo(cx + 5, cy + 13);
        nose.close();
        canvas.drawPath(nose, paint);

        paint.setStyle(Paint.Style.STROKE);
        paint.setStrokeWidth(4f);
        paint.setStrokeCap(Paint.Cap.ROUND);
        paint.setColor(Color.WHITE);
        canvas.drawArc(new RectF(cx - 13, cy + 8, cx, cy + 24), 20, 120, false, paint);
        canvas.drawArc(new RectF(cx, cy + 8, cx + 13, cy + 24), 40, 120, false, paint);

        paint.setStyle(Paint.Style.FILL);
        paint.setColor(alert ? Color.rgb(143, 35, 70) : Color.rgb(255, 203, 216));
        float pawX = cx + 36;
        float pawY = cy + 8 - wave * (12f + pulse * 10f);
        canvas.drawOval(new RectF(pawX - 9, pawY - 12, pawX + 9, pawY + 12), paint);
    }
}
