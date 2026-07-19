"""Phase 4 (v1): export the trained risk-v1 checkpoint for Android.

Steps: load trained trimmed checkpoint -> ONNX fp32 -> dynamic int8 ->
desktop ORT sanity inference -> try fusing the tokenizer into the graph
(onnxruntime-extensions gen_processing_models; failure is non-fatal, the
fallback is on-device tokenization + the remap table) -> stage assets for
the app and the instrumentation test.

Run:  .venv-ml/Scripts/python.exe python/scripts/export_model_v1.py
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CKPT = REPO / "python" / "models" / "risk-v1"
OUT = REPO / "python" / "models" / "risk-v1-export"
TEST_ASSETS = REPO / "android" / "app" / "src" / "androidTest" / "assets"
APP_ASSETS = REPO / "android" / "app" / "src" / "main" / "assets"
DATA_V1 = REPO / "python" / "data" / "private" / "v1"

CATEGORIES = [
    "love_bombing", "secrecy", "isolation", "boundary_pressure",
    "sexual_pressure", "threat_blackmail", "monitoring_control",
]
SEQ_LEN = 256

report: dict = {}


def log(msg: str) -> None:
    print(msg, flush=True)


def export_onnx():
    import torch
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(
        CKPT, attn_implementation="eager", torch_dtype=torch.float32)
    model.eval()

    class Wrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids, attention_mask):
            return self.inner(input_ids=input_ids, attention_mask=attention_mask).logits

    fp32 = OUT / "risk_v1_fp32.onnx"
    dummy = torch.ones(1, SEQ_LEN, dtype=torch.long)
    torch.onnx.export(
        Wrapper(model).eval(), (dummy, dummy), str(fp32),
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        dynamic_axes={"input_ids": {0: "b", 1: "s"},
                      "attention_mask": {0: "b", 1: "s"}, "logits": {0: "b"}},
        opset_version=17, dynamo=False)
    report["fp32_mb"] = round(fp32.stat().st_size / 1e6, 1)
    log(f"fp32 onnx {report['fp32_mb']} MB")
    return fp32


def quantize(fp32: Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    int8 = OUT / "risk_v1_int8.onnx"
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QUInt8,
                     per_channel=True, extra_options={"EnableSubgraph": True})
    report["int8_mb"] = round(int8.stat().st_size / 1e6, 1)
    log(f"int8 onnx {report['int8_mb']} MB")
    return int8


def fixture_windows() -> list[tuple[str, str, dict]]:
    """(id, rendered_text, labels) for parity fixture: eval windows + samples."""
    rows = []
    for line in (DATA_V1 / "eval.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    picks = []
    risky = [r for r in rows if r["labels"]["threat_blackmail"] >= 0.5]
    monitoring = [r for r in rows if r["labels"]["monitoring_control"] >= 0.5]
    safe = [r for r in rows if all(v == 0 for v in r["labels"].values())]
    for pool, tag in ((risky, "threat"), (monitoring, "monitoring"), (safe, "safe")):
        if pool:
            picks.append((f"eval_{tag}_{pool[0]['id']}", pool[0]["text"], pool[0]["labels"]))
    long_text = picks[0][1] if picks else "me: cao\nthem: cao"
    return [("bench_full_256", (long_text + "\n") * 6, {})] + picks


def run_desktop(int8: Path):
    import onnxruntime as ort
    from transformers import XLMRobertaTokenizer

    # Hub, NOT checkpoint: transformers 5 does not round-trip the SPM file for
    # slow tokenizers — a CKPT-loaded tokenizer silently degenerates (near-all
    # <unk>), which masqueraded as "constant model outputs" in earlier exports.
    tok = XLMRobertaTokenizer.from_pretrained("microsoft/Multilingual-MiniLM-L12-H384")
    remap = np.load(CKPT / "vocab_remap.npy").astype(np.int64)
    pad_new = int(remap[tok.pad_token_id]) if tok.pad_token_id is not None else 0

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(int8), opts, providers=["CPUExecutionProvider"])

    windows = []
    times = []
    for wid, text, labels in fixture_windows():
        enc = tok(text, truncation=True, max_length=SEQ_LEN)["input_ids"]
        ids = remap[np.asarray(enc, dtype=np.int64)]
        mask = np.ones(len(ids), dtype=np.int64)
        pad = SEQ_LEN - len(ids)
        ids = np.concatenate([ids, np.full(pad, pad_new, dtype=np.int64)])
        mask = np.concatenate([mask, np.zeros(pad, dtype=np.int64)])
        t0 = time.perf_counter()
        logits = sess.run(None, {"input_ids": ids[None], "attention_mask": mask[None]})[0][0]
        times.append((time.perf_counter() - t0) * 1000)
        probs = 1 / (1 + np.exp(-logits))
        log(f"  {wid}: " + " ".join(
            f"{c}={p:.2f}" for c, p in zip(CATEGORIES, probs)))
        if labels:
            log(f"    expected>=0.5: {[c for c in CATEGORIES if labels.get(c, 0) >= 0.5]}")
        windows.append({"id": wid, "text": text, "input_ids": ids.tolist(),
                        "attention_mask": mask.tolist(),
                        "desktop_logits": [round(float(v), 6) for v in logits]})
    report["desktop_latency_ms"] = round(statistics.median(times), 1)
    log(f"desktop latency median {report['desktop_latency_ms']} ms")
    return windows


def build_tokenizer_graph() -> Path:
    """Serialize the XLM-R SentencePiece tokenizer as its own ONNX graph.

    The device runs two sessions: tokenizer_graph.onnx (string -> HF ids) and
    risk_v1_int8.onnx (remapped ids -> logits), with trivial Java glue between
    (left-truncate to SEQ_LEN, remap via vocab_remap, pad). Parity is asserted
    here against the HF tokenizer on real windows.
    """
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnxruntime_extensions import gen_processing_models, get_library_path
    from transformers import XLMRobertaTokenizer

    # Hub-loaded, not CKPT-loaded: the checkpoint serializes via tokenizer.json
    # and drops the vocab_file attribute ort-extensions needs to reach the SPM
    # blob. Training never modifies the tokenizer, so hub == checkpoint.
    tok = XLMRobertaTokenizer.from_pretrained("microsoft/Multilingual-MiniLM-L12-H384")
    pre, _ = gen_processing_models(tok, pre_kwargs={})
    path = OUT / "tokenizer_graph.onnx"
    onnx.save(pre, str(path))

    so = ort.SessionOptions()
    so.register_custom_ops_library(get_library_path())
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    checked = 0
    for _, text, _ in fixture_windows():
        graph_ids = sess.run(None, {in_name: np.array([text])})[0].flatten().tolist()
        hf_ids = tok(text)["input_ids"]
        assert graph_ids == hf_ids, f"tokenizer parity FAILED on window ({len(graph_ids)} vs {len(hf_ids)} ids)"
        checked += 1
    report["tokenizer_graph"] = (
        f"OK ({path.stat().st_size / 1e6:.1f} MB, parity {checked}/{checked} windows)")
    log(f"tokenizer graph OK, parity {checked}/{checked}")
    return path


def stage_assets(int8: Path, tok_graph: Path, windows: list[dict]) -> None:
    import shutil

    TEST_ASSETS.mkdir(parents=True, exist_ok=True)
    APP_ASSETS.mkdir(parents=True, exist_ok=True)
    # Only the fixture goes into the test apk; the device test exercises the
    # app's own staged assets through the production RiskModel class.
    (TEST_ASSETS / "device_fixture.json").write_text(
        json.dumps({"seq_len": SEQ_LEN, "windows": windows}))
    shutil.copy2(int8, APP_ASSETS / "risk_v1_int8.onnx")
    shutil.copy2(tok_graph, APP_ASSETS / "tokenizer_graph.onnx")
    remap = np.load(CKPT / "vocab_remap.npy").astype(np.int32)
    (APP_ASSETS / "vocab_remap.json").write_text(json.dumps(remap.tolist()))
    (APP_ASSETS / "model_meta.json").write_text(json.dumps({
        "categories": CATEGORIES, "seq_len": SEQ_LEN,
        "window_messages": 40, "stride": 10,
        "line_format": "<sender>: <text>",
        "gap_markers": {">=24h": "[pauza {days} dana]", ">=4h": "[pauza {hours}h]"},
    }, indent=2))
    log(f"assets staged: test={TEST_ASSETS} app={APP_ASSETS}")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    fp32 = export_onnx()
    int8 = quantize(fp32)
    windows = run_desktop(int8)
    tok_graph = build_tokenizer_graph()
    stage_assets(int8, tok_graph, windows)
    report["total_seconds"] = round(time.time() - t0, 1)
    (OUT / "export_report.json").write_text(json.dumps(report, indent=2))
    log(f"EXPORT DONE in {report['total_seconds']}s: {json.dumps(report)}")
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    sys.exit(main())
