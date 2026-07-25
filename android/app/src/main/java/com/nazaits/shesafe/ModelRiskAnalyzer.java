package com.nazaits.shesafe;

import android.content.Context;
import android.util.Log;

import java.util.ArrayList;
import java.util.List;

/**
 * Neural risk analyzer: renders the recent window, scores it with the on-device
 * model, and maps the 7 category probabilities onto the existing RiskAssessment
 * contract. If the model fails to load or infer, it degrades to the regex rules
 * in RiskAnalyzer (super) so the app never loses its safety net.
 *
 * v1 thresholds are UNCALIBRATED placeholders — proper per-category calibration
 * happens after the data scale-up (docs/mvp-ai-decisions.md section 7).
 */
public class ModelRiskAnalyzer extends RiskAnalyzer {

    private static final String TAG = "SheSafeModelAnalyzer";
    // Calibrated for the risk-v2 (0.82 macro-AP) model, whose probabilities are
    // sharp: safe windows sit ~0.02-0.05, genuine risk lands ~0.45-0.95. The old
    // v1 thresholds (0.35/0.60/0.85) were tuned for a model that output a flat
    // ~0.44 on everything and badly under-fired here. Per-category calibration
    // from the eval set is a later refinement.
    // Tuned more sensitive (2026-07): a child-safety companion should err toward warning.
    // The shipped model under-fires on the sexual-pressure / threat categories, so borderline
    // grooming was landing a level too low. Lowered so Sena escalates on lower model confidence.
    private static final float REASON_THRESHOLD = 0.20f;
    private static final float MEDIUM_THRESHOLD = 0.35f;
    private static final float HIGH_THRESHOLD = 0.55f;

    // When false, the Serbian keyword safety-net is bypassed so we can measure the neural model's
    // detection ON ITS OWN (a diagnostic toggle used during device testing). Shipped value: true.
    private static final boolean USE_KEYWORDS = true;

    private static final String[] CATEGORY_COPY = {
            "Intense affection pressure pattern (love bombing)",
            "Secrecy pressure pattern",
            "Isolation pressure pattern",
            "Pushing after a stated no (boundary pressure)",
            "Sexual pressure pattern",
            "Threatening or blackmailing pattern",
            "Monitoring or controlling pattern",
    };

    private RiskModel model;

    public ModelRiskAnalyzer(Context context) {
        try {
            model = RiskModel.shared(context);
            Log.i(TAG, "neural analyzer active");
        } catch (Throwable error) {
            model = null;
            Log.w(TAG, "model unavailable, falling back to regex rules", error);
        }
    }

    @Override
    public RiskAssessment assess(List<MessageEvent> messages) {
        if (model == null || messages.isEmpty()) {
            return super.assess(messages);
        }
        RiskAssessment neural = assessWindowText(WindowRenderer.render(messages));
        return neural != null ? neural : super.assess(messages);
    }

    /**
     * Scores an already-rendered window (WindowRenderer format). Returns null
     * when the model is unavailable or inference fails — callers with access
     * to raw messages should then fall back to the regex rules.
     */
    public RiskAssessment assessWindowText(String window) {
        if (window == null || window.trim().isEmpty()) {
            return null;
        }
        // Serbian grooming keyword safety-net — evaluated regardless of the model, unless the
        // USE_KEYWORDS test toggle disables it so we can measure the model on its own.
        KeywordSignals.Result kw = USE_KEYWORDS ? KeywordSignals.assess(window) : null;

        if (model == null) {
            // Model unavailable: fall back to the keyword net alone so blatant phrases still fire.
            if (kw == null) {
                return null;
            }
            return keywordAssessment(kw, "model offline");
        }
        try {
            float[] probabilities = model.score(window);

            float top = 0f;
            List<String> reasons = new ArrayList<>();
            for (int i = 0; i < probabilities.length; i++) {
                top = Math.max(top, probabilities[i]);
                if (probabilities[i] >= REASON_THRESHOLD) {
                    reasons.add(CATEGORY_COPY[i] + " — model confidence "
                            + Math.round(probabilities[i] * 100) + "%");
                }
            }

            int score = Math.round(top * 100);
            String level = levelFor(top);

            // Floor the level when clear Serbian grooming phrases appear (the model under-fires on
            // blatant Serbian). Keywords can only RAISE the level, never lower it.
            if (kw != null && rank(kw.level) > rank(level)) {
                level = kw.level;
                score = Math.max(score, floorScore(kw.level));
                reasons.add(kw.category);
            }

            Log.i(TAG, "window scored: level=" + level + " top=" + top
                    + (kw != null ? " kw=" + kw.level : ""));
            return new RiskAssessment(score, level, reasons, actionFor(level));
        } catch (Exception error) {
            Log.w(TAG, "inference failed", error);
            // Even if inference fails, honor the keyword safety-net.
            return kw != null ? keywordAssessment(kw, "inference failed") : null;
        }
    }

    private RiskAssessment keywordAssessment(KeywordSignals.Result kw, String note) {
        Log.i(TAG, "keyword floor: level=" + kw.level + " (" + note + ")");
        List<String> reasons = new ArrayList<>();
        reasons.add(kw.category);
        return new RiskAssessment(floorScore(kw.level), kw.level, reasons, actionFor(kw.level));
    }

    private static int rank(String level) {
        if ("high".equals(level)) return 3;
        if ("medium".equals(level)) return 2;
        if ("low".equals(level)) return 1;
        return 0;
    }

    private static int floorScore(String level) {
        if ("high".equals(level)) return 72;
        if ("medium".equals(level)) return 48;
        if ("low".equals(level)) return 22;
        return 0;
    }

    private String levelFor(float top) {
        if (top >= HIGH_THRESHOLD) {
            return "high";
        }
        if (top >= MEDIUM_THRESHOLD) {
            return "medium";
        }
        if (top >= REASON_THRESHOLD) {
            return "low";
        }
        return "calm";
    }

    private String actionFor(String level) {
        if ("high".equals(level)) {
            return "Pause the conversation, save evidence, and contact someone trusted.";
        }
        if ("medium".equals(level)) {
            return "Slow down and consider asking a trusted person for a second read.";
        }
        if ("low".equals(level)) {
            return "Notice the pattern and keep your boundaries clear.";
        }
        return "No concerning pattern detected in the recent buffer.";
    }
}
