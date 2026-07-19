package com.nazaits.shesafe;

import static org.junit.Assert.assertTrue;

import android.content.Context;
import android.util.Log;

import androidx.test.ext.junit.runners.AndroidJUnit4;
import androidx.test.platform.app.InstrumentationRegistry;

import org.json.JSONArray;
import org.json.JSONObject;
import org.junit.Test;
import org.junit.runner.RunWith;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;

/**
 * Phase 6 e2e device test: raw window STRINGS through the production RiskModel
 * (tokenizer graph -> remap -> int8 classifier), validated against desktop
 * probabilities and benchmarked. Model/tokenizer/remap load from the APP apk
 * assets — the exact artifacts the app ships; only the fixture lives in the
 * test apk.
 *
 * Run:  gradlew :app:connectedDebugAndroidTest
 * Read: adb logcat -d -s SHESAFE_SMOKE
 */
@RunWith(AndroidJUnit4.class)
public class ModelSmokeTest {

    private static final String TAG = "SHESAFE_SMOKE";

    @Test
    public void modelScoresStringsOnDevice() throws Exception {
        Context testContext = InstrumentationRegistry.getInstrumentation().getContext();
        Context appContext = InstrumentationRegistry.getInstrumentation().getTargetContext();

        JSONObject fixture = new JSONObject(new String(
                readAll(testContext.getAssets().open("device_fixture.json")),
                StandardCharsets.UTF_8));
        JSONArray windows = fixture.getJSONArray("windows");

        long t0 = System.nanoTime();
        RiskModel model = new RiskModel(appContext);
        Log.i(TAG, "RiskModel init " + (System.nanoTime() - t0) / 1_000_000 + " ms");

        double maxDiff = 0.0;
        for (int w = 0; w < windows.length(); w++) {
            JSONObject win = windows.getJSONObject(w);
            float[] probs = model.score(win.getString("text"));
            JSONArray logits = win.getJSONArray("desktop_logits");
            StringBuilder line = new StringBuilder(win.getString("id")).append(" probs [");
            for (int i = 0; i < probs.length; i++) {
                double expected = 1.0 / (1.0 + Math.exp(-logits.getDouble(i)));
                maxDiff = Math.max(maxDiff, Math.abs(probs[i] - expected));
                line.append(String.format(java.util.Locale.US, "%.3f ", probs[i]));
            }
            Log.i(TAG, line.append(']').toString());
        }
        Log.i(TAG, "parity: max |device - desktop| probability diff = " + maxDiff);

        String bench = windows.getJSONObject(0).getString("text");
        for (int i = 0; i < 3; i++) {
            model.score(bench);
        }
        long[] times = new long[20];
        for (int i = 0; i < times.length; i++) {
            long start = System.nanoTime();
            model.score(bench);
            times[i] = (System.nanoTime() - start) / 1_000_000;
        }
        Arrays.sort(times);
        Log.i(TAG, "e2e latency_ms (tokenize+infer, full window): median="
                + times[times.length / 2] + " min=" + times[0]
                + " max=" + times[times.length - 1]);

        model.close();
        assertTrue("device/desktop probability divergence too large: " + maxDiff,
                maxDiff < 0.15);
    }

    private static byte[] readAll(InputStream stream) throws Exception {
        ByteArrayOutputStream buffer = new ByteArrayOutputStream();
        byte[] chunk = new byte[1 << 16];
        int read;
        while ((read = stream.read(chunk)) != -1) {
            buffer.write(chunk, 0, read);
        }
        stream.close();
        return buffer.toByteArray();
    }
}
