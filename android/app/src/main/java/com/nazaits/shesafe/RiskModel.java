package com.nazaits.shesafe;

import android.content.Context;
import android.util.Log;

import org.json.JSONArray;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.nio.LongBuffer;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.Map;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.extensions.OrtxPackage;

/**
 * On-device risk scorer: raw window text in, 7 sigmoid probabilities out.
 *
 * Two ONNX sessions (see python/scripts/export_model_v1.py):
 *   1. tokenizer_graph.onnx — XLM-R SentencePiece serialized as a graph
 *      (needs the onnxruntime-extensions custom-op library), string -> HF ids.
 *   2. risk_v1_int8.onnx — vocab-trimmed MiniLM classifier, remapped ids -> logits.
 * Java glue between them: right-truncate to SEQ_LEN (matching training),
 * remap HF ids to trimmed embedding rows, run the classifier.
 */
public final class RiskModel implements AutoCloseable {

    private static final String TAG = "SheSafeRiskModel";
    public static final String[] CATEGORIES = {
            "love_bombing", "secrecy", "isolation", "boundary_pressure",
            "sexual_pressure", "threat_blackmail", "monitoring_control",
    };
    private static final int SEQ_LEN = 256;
    private static final long EOS_HF_ID = 2L;  // XLM-R </s>

    private static volatile RiskModel sharedInstance;

    private final OrtEnvironment environment;
    private final OrtSession tokenizerSession;
    private final OrtSession modelSession;
    private final int[] remap;

    /**
     * Process-wide instance: the model weighs ~40 MB and several components
     * (accessibility service scorer, dashboard) need it. Never closed.
     */
    public static RiskModel shared(Context context) throws Exception {
        if (sharedInstance == null) {
            synchronized (RiskModel.class) {
                if (sharedInstance == null) {
                    sharedInstance = new RiskModel(context);
                }
            }
        }
        return sharedInstance;
    }

    public RiskModel(Context context) throws Exception {
        long start = System.nanoTime();
        Context app = context.getApplicationContext();
        environment = OrtEnvironment.getEnvironment();

        OrtSession.SessionOptions tokenizerOptions = new OrtSession.SessionOptions();
        tokenizerOptions.registerCustomOpLibrary(OrtxPackage.getLibraryPath());
        tokenizerSession = environment.createSession(
                readAsset(app, "tokenizer_graph.onnx"), tokenizerOptions);

        OrtSession.SessionOptions modelOptions = new OrtSession.SessionOptions();
        modelOptions.setIntraOpNumThreads(2);
        modelSession = environment.createSession(
                readAsset(app, "risk_v1_int8.onnx"), modelOptions);

        JSONArray table = new JSONArray(new String(
                readAsset(app, "vocab_remap.json"), StandardCharsets.UTF_8));
        remap = new int[table.length()];
        for (int i = 0; i < remap.length; i++) {
            remap[i] = table.getInt(i);
        }
        Log.i(TAG, "initialized in " + (System.nanoTime() - start) / 1_000_000 + " ms");
    }

    /** Scores one rendered window. Returns probabilities aligned with CATEGORIES. */
    public float[] score(String windowText) throws Exception {
        long[] hfIds = tokenize(windowText);

        // Right-truncation identical to training-side tokenizer(truncation=True):
        // [<s>] + tokens[:SEQ_LEN-2] + [</s>]
        if (hfIds.length > SEQ_LEN) {
            long[] cut = new long[SEQ_LEN];
            System.arraycopy(hfIds, 0, cut, 0, SEQ_LEN - 1);
            cut[SEQ_LEN - 1] = EOS_HF_ID;
            hfIds = cut;
        }

        long[] rows = new long[hfIds.length];
        long[] mask = new long[hfIds.length];
        for (int i = 0; i < hfIds.length; i++) {
            int id = (int) hfIds[i];
            rows[i] = (id >= 0 && id < remap.length) ? remap[id] : remap[remap.length - 1];
            mask[i] = 1L;
        }

        long[] shape = {1, rows.length};
        try (OnnxTensor ids = OnnxTensor.createTensor(environment, LongBuffer.wrap(rows), shape);
             OnnxTensor attention = OnnxTensor.createTensor(environment, LongBuffer.wrap(mask), shape)) {
            Map<String, OnnxTensor> feeds = new HashMap<>();
            feeds.put("input_ids", ids);
            feeds.put("attention_mask", attention);
            try (OrtSession.Result result = modelSession.run(feeds)) {
                float[][] logits = (float[][]) result.get(0).getValue();
                float[] probabilities = new float[logits[0].length];
                for (int i = 0; i < probabilities.length; i++) {
                    probabilities[i] = (float) (1.0 / (1.0 + Math.exp(-logits[0][i])));
                }
                return probabilities;
            }
        }
    }

    private long[] tokenize(String text) throws Exception {
        try (OnnxTensor input = OnnxTensor.createTensor(
                environment, new String[]{text}, new long[]{1});
             OrtSession.Result result = tokenizerSession.run(
                     java.util.Collections.singletonMap(
                             tokenizerSession.getInputNames().iterator().next(), input))) {
            Object value = result.get(0).getValue();
            if (value instanceof int[]) {
                int[] flat = (int[]) value;
                long[] out = new long[flat.length];
                for (int i = 0; i < flat.length; i++) {
                    out[i] = flat[i];
                }
                return out;
            }
            if (value instanceof long[]) {
                return (long[]) value;
            }
            if (value instanceof int[][]) {
                int[][] nested = (int[][]) value;
                long[] out = new long[nested[0].length];
                for (int i = 0; i < out.length; i++) {
                    out[i] = nested[0][i];
                }
                return out;
            }
            throw new IllegalStateException(
                    "Unexpected tokenizer output type: " + value.getClass());
        }
    }

    private static byte[] readAsset(Context context, String name) throws Exception {
        try (InputStream stream = context.getAssets().open(name)) {
            ByteArrayOutputStream buffer = new ByteArrayOutputStream();
            byte[] chunk = new byte[1 << 16];
            int read;
            while ((read = stream.read(chunk)) != -1) {
                buffer.write(chunk, 0, read);
            }
            return buffer.toByteArray();
        }
    }

    @Override
    public void close() {
        try {
            tokenizerSession.close();
            modelSession.close();
        } catch (Exception ignored) {
            // Session teardown failures are not actionable at shutdown.
        }
    }
}
