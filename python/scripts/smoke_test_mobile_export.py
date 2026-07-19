"""Phase 1.5 smoke test: prove the mobile export chain works with an UNTRAINED model.

Chain under test:
    jhu-clsp/mmBERT-small (blank 7-label head)
    -> embedding trim 256k -> 32k rows (remap strategy: full Gemma-2 tokenizer kept,
       old-id -> new-row int32 table applied in preprocessing; the escape-hatch path
       from docs/mvp-ai-decisions.md section 2, chosen for the smoke test because it
       is provably lossless on kept tokens. True BPE tokenizer surgery is a Phase 4
       optimization on top of this.)
    -> ONNX export (fp32) -> dynamic int8 quantization
    -> ONNX Runtime CPU inference on real code-switched sample windows
    -> size / latency / tokenizer-sanity report.

The model is untrained: predictions are garbage BY DESIGN. We are testing pipes,
not water. Every stage prints PASS/FAIL; summary lands in models/smoke/report.json.

Run:  .venv-ml/Scripts/python.exe python/scripts/smoke_test_mobile_export.py
"""

from __future__ import annotations

import json
import statistics
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "python" / "models" / "smoke"
MODEL_ID = "jhu-clsp/mmBERT-small"
NUM_LABELS = 7
VOCAB_KEEP = 32768
SEQ_LEN = 256

LABELS = [
    "love_bombing", "secrecy", "isolation", "boundary_pressure",
    "sexual_pressure", "threat_blackmail", "monitoring_control",
]

# Held-out sentences (NOT in the frequency corpus) to estimate real-world
# remap loss on unseen code-switched chat.
HELDOUT = [
    "gde si bre cele veceri, zasto se ne javljas nikome",
    "iskreno bio je super dan, idemo opet sutra ako mozes",
    "posalji mi lokaciju odmah ili cu da poludim",
    "honestly ne znam sta da radim sa njim vise",
    "ma opusti se, samo sam hteo da znam jesi li ok",
    "daj mi sifru od instagrama ako nemas sta da krijes",
    "vidimo se posle treninga, javi kad krenes",
    "you know da te volim, ali ovo nije okej",
]

report: dict = {"model": MODEL_ID, "stages": {}}


def stage(name: str):
    def wrap(fn):
        def run(*a, **k):
            t0 = time.time()
            print(f"\n=== STAGE: {name} ===", flush=True)
            try:
                out = fn(*a, **k)
                report["stages"][name] = {"status": "PASS", "seconds": round(time.time() - t0, 1)}
                print(f"=== PASS: {name} ({time.time() - t0:.1f}s) ===", flush=True)
                return out
            except Exception as exc:
                report["stages"][name] = {
                    "status": "FAIL", "seconds": round(time.time() - t0, 1),
                    "error": f"{type(exc).__name__}: {exc}",
                }
                print(f"=== FAIL: {name}: {exc} ===", flush=True)
                traceback.print_exc()
                raise
        return run
    return wrap


def load_records(path: Path) -> list[dict]:
    """Array-or-JSONL loader, mirroring shesafe_ai.schema.load_jsonl tolerance."""
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return []
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


@stage("collect_corpus")
def collect_corpus() -> list[str]:
    texts: list[str] = []
    packs = REPO / "python" / "data" / "private" / "agent_packs"
    if packs.exists():
        for path in sorted(packs.glob("*.json")):
            for record in load_records(path):
                for msg in record.get("messages", []):
                    texts.append(msg["message"])
    for rel in ("samples/training_windows.jsonl", "private/training_windows_v0.jsonl"):
        path = REPO / "python" / "data" / rel
        if path.exists():
            for record in load_records(path):
                for msg in record.get("messages", []):
                    texts.append(msg["message"])
    if not texts:
        raise RuntimeError("no corpus text found - check data paths")
    print(f"corpus: {len(texts)} messages", flush=True)
    return texts


def window_to_text(messages: list[dict]) -> str:
    # Mirrors the planned windows.py format: sender-prefixed lines, newest last.
    return "\n".join(f"{m['sender']}: {m['message']}" for m in messages)


@stage("load_model")
def load_model():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        num_labels=NUM_LABELS,
        problem_type="multi_label_classification",
        attn_implementation="eager",  # safest graph for ONNX tracing
        torch_dtype=torch.float32,
    )
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    emb = model.get_input_embeddings()
    report["orig_params_m"] = round(n_params / 1e6, 1)
    report["orig_vocab"] = emb.num_embeddings
    print(f"loaded: {n_params/1e6:.1f}M params, vocab {emb.num_embeddings}, "
          f"hidden {emb.embedding_dim}", flush=True)
    return tokenizer, model


@stage("trim_embeddings")
def trim_embeddings(tokenizer, model, corpus: list[str]):
    import torch

    emb = model.get_input_embeddings()
    orig_vocab, hidden = emb.num_embeddings, emb.embedding_dim

    # 1. Token frequency over the in-domain corpus.
    freq: Counter = Counter()
    for text in corpus:
        freq.update(tokenizer(text, add_special_tokens=False)["input_ids"])

    # 2. Kept set: specials + byte-fallback tokens + corpus tokens + low-id fill.
    keep: set[int] = set(i for i in tokenizer.all_special_ids if i is not None and i >= 0)
    byte_ids = tokenizer.convert_tokens_to_ids([f"<0x{i:02X}>" for i in range(256)])
    keep.update(i for i in byte_ids if isinstance(i, int) and 0 <= i < orig_vocab)
    n_bytes = len(keep)
    for tok_id, _ in freq.most_common():
        if len(keep) >= VOCAB_KEEP:
            break
        keep.add(tok_id)
    fill_id = 0
    while len(keep) < VOCAB_KEEP and fill_id < orig_vocab:
        keep.add(fill_id)  # low ids ~ high global frequency in BPE vocabs
        fill_id += 1
    kept = sorted(keep)[:VOCAB_KEEP]
    print(f"kept {len(kept)} ids ({n_bytes} special/byte, {len(freq)} corpus-observed)", flush=True)

    # 3. Remap table old-id -> new-row; unseen ids collapse to <unk> row.
    unk_old = tokenizer.unk_token_id
    if unk_old is None or unk_old not in keep:
        unk_old = kept[0]
    remap = np.full(orig_vocab, -1, dtype=np.int64)
    for new, old in enumerate(kept):
        remap[old] = new
    unk_new = int(remap[unk_old])
    remap[remap == -1] = unk_new

    # 4. New embedding matrix by gathering kept rows.
    with torch.no_grad():
        new_emb = torch.nn.Embedding(VOCAB_KEEP, hidden,
                                     padding_idx=None, dtype=emb.weight.dtype)
        new_emb.weight.copy_(emb.weight[torch.tensor(kept)])
    model.set_input_embeddings(new_emb)
    model.config.vocab_size = VOCAB_KEEP
    if getattr(model.config, "pad_token_id", None) is not None:
        model.config.pad_token_id = int(remap[model.config.pad_token_id])

    n_params = sum(p.numel() for p in model.parameters())
    report["trimmed_params_m"] = round(n_params / 1e6, 1)
    print(f"trimmed model: {n_params/1e6:.1f}M params", flush=True)

    np.save(OUT_DIR / "vocab_remap.npy", remap.astype(np.int32))
    (OUT_DIR / "vocab_kept_ids.json").write_text(json.dumps(kept))
    return remap, int(remap[tokenizer.pad_token_id]) if tokenizer.pad_token_id is not None else 0


def encode(tokenizer, remap: np.ndarray, texts: list[str], pad_new: int, seq_len: int = SEQ_LEN):
    ids_batch, mask_batch = [], []
    for text in texts:
        enc = tokenizer(text, truncation=True, max_length=seq_len)
        ids = remap[np.asarray(enc["input_ids"], dtype=np.int64)]
        mask = np.ones(len(ids), dtype=np.int64)
        pad = seq_len - len(ids)
        ids = np.concatenate([ids, np.full(pad, pad_new, dtype=np.int64)])
        mask = np.concatenate([mask, np.zeros(pad, dtype=np.int64)])
        ids_batch.append(ids)
        mask_batch.append(mask)
    return np.stack(ids_batch), np.stack(mask_batch)


@stage("torch_sanity_forward")
def torch_sanity(tokenizer, model, remap, pad_new):
    import torch

    samples = REPO / "python" / "data" / "samples" / "training_windows.jsonl"
    windows = [window_to_text(json.loads(l)["messages"])
               for l in samples.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    ids, mask = encode(tokenizer, remap, windows, pad_new)
    with torch.no_grad():
        logits = model(input_ids=torch.from_numpy(ids),
                       attention_mask=torch.from_numpy(mask)).logits
    assert logits.shape == (len(windows), NUM_LABELS), logits.shape
    assert torch.isfinite(logits).all(), "non-finite logits"
    print(f"logits shape {tuple(logits.shape)}, all finite", flush=True)
    return windows


@stage("onnx_export")
def onnx_export(model):
    import torch

    fp32_path = OUT_DIR / "model_fp32.onnx"

    class Wrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids, attention_mask):
            return self.inner(input_ids=input_ids, attention_mask=attention_mask).logits

    wrapper = Wrapper(model).eval()
    dummy_ids = torch.ones(1, SEQ_LEN, dtype=torch.long)
    dummy_mask = torch.ones(1, SEQ_LEN, dtype=torch.long)
    try:
        torch.onnx.export(
            wrapper, (dummy_ids, dummy_mask), str(fp32_path),
            input_names=["input_ids", "attention_mask"], output_names=["logits"],
            dynamic_axes={"input_ids": {0: "batch", 1: "seq"},
                          "attention_mask": {0: "batch", 1: "seq"},
                          "logits": {0: "batch"}},
            opset_version=17, dynamo=False,
        )
        report["export_path"] = "legacy_tracer"
    except Exception as exc:
        print(f"legacy tracer failed ({exc}); retrying with dynamo=True", flush=True)
        onnx_prog = torch.onnx.export(
            wrapper, (dummy_ids, dummy_mask), dynamo=True,
            input_names=["input_ids", "attention_mask"], output_names=["logits"],
            dynamic_shapes={"input_ids": {0: "batch", 1: "seq"},
                            "attention_mask": {0: "batch", 1: "seq"}},
        )
        onnx_prog.save(str(fp32_path))
        report["export_path"] = "dynamo"

    size_mb = fp32_path.stat().st_size / 1e6
    report["fp32_onnx_mb"] = round(size_mb, 1)
    print(f"fp32 onnx: {size_mb:.1f} MB via {report['export_path']}", flush=True)
    return fp32_path


@stage("quantize_int8")
def quantize(fp32_path: Path):
    from onnxruntime.quantization import QuantType, quantize_dynamic

    int8_path = OUT_DIR / "model_int8.onnx"
    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QUInt8,
                     per_channel=True, extra_options={"EnableSubgraph": True})
    size_mb = int8_path.stat().st_size / 1e6
    report["int8_onnx_mb"] = round(size_mb, 1)
    print(f"int8 onnx: {size_mb:.1f} MB", flush=True)
    return int8_path


@stage("ort_inference")
def ort_inference(int8_path: Path, tokenizer, remap, pad_new, windows: list[str]):
    import onnxruntime as ort

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2  # mirror the planned Android config
    sess = ort.InferenceSession(str(int8_path), sess_opts, providers=["CPUExecutionProvider"])

    ids, mask = encode(tokenizer, remap, windows, pad_new)
    feeds1 = {"input_ids": ids[:1], "attention_mask": mask[:1]}

    for _ in range(3):  # warmup
        sess.run(None, feeds1)
    times = []
    for _ in range(20):
        t0 = time.perf_counter()
        logits = sess.run(None, feeds1)[0]
        times.append((time.perf_counter() - t0) * 1000)
    assert logits.shape == (1, NUM_LABELS) and np.isfinite(logits).all()

    probs = 1 / (1 + np.exp(-sess.run(None, {"input_ids": ids, "attention_mask": mask})[0]))
    report["latency_ms_seq256_b1_median"] = round(statistics.median(times), 1)
    report["latency_note"] = "desktop CPU 2 threads; expect ~2-4x slower on mid-range phone"
    print(f"latency seq256 b1: median {statistics.median(times):.1f} ms "
          f"(min {min(times):.1f}, max {max(times):.1f})", flush=True)
    print("sigmoid outputs (UNTRAINED - garbage expected):", flush=True)
    for w, p in zip(windows, probs):
        head = w.splitlines()[0][:40]
        print(f"  [{head}...] " + " ".join(f"{l}={v:.2f}" for l, v in zip(LABELS, p)), flush=True)


@stage("tokenizer_sanity")
def tokenizer_sanity(tokenizer, remap, unused_pad):
    kept_ids = set(json.loads((OUT_DIR / "vocab_kept_ids.json").read_text()))
    stats = {}
    total_tokens = 0
    total_lost = 0
    total_words = 0
    for text in HELDOUT:
        enc = tokenizer(text, add_special_tokens=False)["input_ids"]
        lost = sum(1 for i in enc if i not in kept_ids)
        total_tokens += len(enc)
        total_lost += lost
        total_words += len(text.split())
    stats["heldout_fertility_tokens_per_word"] = round(total_tokens / total_words, 2)
    stats["heldout_remap_loss_pct"] = round(100 * total_lost / max(total_tokens, 1), 2)
    report["tokenizer"] = stats
    print(f"held-out fertility: {stats['heldout_fertility_tokens_per_word']} tok/word "
          f"| tokens lost to remap: {stats['heldout_remap_loss_pct']}%", flush=True)
    # Loss above a few percent on held-out chat would mean the smoke corpus is too
    # small for a real vocab choice -- fine for the smoke test, noted for Phase 4
    # where the trim corpus is the full 24k-window dataset.


@stage("tokenizer_fusion_probe")
def fusion_probe():
    # Stretch goal: can onnxruntime-extensions build a tokenizer graph for this
    # tokenizer family at all? Failure here is INFORMATIVE, not blocking -- the
    # remap path + Rust tokenizers JNI remains the shipping fallback.
    from onnxruntime_extensions import gen_processing_models  # noqa: F401
    import onnxruntime_extensions
    report["ort_extensions_version"] = onnxruntime_extensions.__version__
    print(f"onnxruntime-extensions {onnxruntime_extensions.__version__} importable; "
          "full Gemma-2 fusion attempt deferred to Phase 4", flush=True)


def main() -> int:
    # Windows consoles default to cp1252; never let a print kill the pipeline.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    hard_fail = False
    try:
        tokenizer, model = load_model()
        corpus = collect_corpus()
        remap, pad_new = trim_embeddings(tokenizer, model, corpus)
        windows = torch_sanity(tokenizer, model, remap, pad_new)
        fp32 = onnx_export(model)
        int8 = quantize(fp32)
        ort_inference(int8, tokenizer, remap, pad_new, windows)
        tokenizer_sanity(tokenizer, remap, pad_new)
    except Exception:
        traceback.print_exc()
        hard_fail = True
    try:
        fusion_probe()
    except Exception:
        pass  # stretch goal only

    report["total_seconds"] = round(time.time() - t0, 1)
    report["verdict"] = "FAIL" if hard_fail else "PASS"
    (OUT_DIR / "report.json").write_text(json.dumps(report, indent=2))
    print("\n" + "=" * 60, flush=True)
    print(f"SMOKE TEST VERDICT: {report['verdict']}  "
          f"(report: {OUT_DIR / 'report.json'})", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return 1 if hard_fail else 0


if __name__ == "__main__":
    sys.exit(main())
