"""Phase 3 (v1): trim-then-finetune mmBERT-small on dataset v1.

Pipeline-proof training run: small data (877 train windows), CPU fp32 is fine.
Vocab is trimmed 256k->32k BEFORE training (docs/mvp-ai-decisions.md section 2)
using token frequencies from the v1 corpus itself. Saves the best checkpoint by
macro average-precision on eval, plus the remap table the exporter and the app
need.

Run:  .venv-ml/Scripts/python.exe python/scripts/train_v1.py
Out:  python/models/risk-v1/  (HF checkpoint + vocab_remap.npy + report)
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DATA_DIR = REPO / "python" / "data" / "private" / "v1"
OUT_DIR = REPO / "python" / "models" / "risk-v1"

# v1 uses the decision-doc fallback model: its XLM-R SentencePiece tokenizer can
# be fused into an ONNX graph (proven MATCH vs HF ids), unlike mmBERT's Gemma-2
# BPE which onnxruntime-extensions cannot yet serialize. mmBERT returns when the
# tokenizer story matures (docs/mvp-ai-decisions.md section 2 trigger fired).
MODEL_ID = "microsoft/Multilingual-MiniLM-L12-H384"
CATEGORIES = [
    "love_bombing", "secrecy", "isolation", "boundary_pressure",
    "sexual_pressure", "threat_blackmail", "monitoring_control",
]
VOCAB_KEEP = 32768
SEQ_LEN = 256
BATCH = 16
# MiniLM needs more optimization pressure than mmBERT did: at 4 epochs / 3e-5
# it collapsed to base-rate (constant) predictions; loss was still descending.
EPOCHS = 40
LR = 5e-5
WARMUP_FRAC = 0.06
SEED = 42


def load_split(name: str) -> list[dict]:
    rows = []
    for line in (DATA_DIR / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def trim_vocab(tokenizer, model, corpus: list[str]):
    import torch

    emb = model.get_input_embeddings()
    orig_vocab, hidden = emb.num_embeddings, emb.embedding_dim
    freq: Counter = Counter()
    for text in corpus:
        freq.update(tokenizer(text, add_special_tokens=False)["input_ids"])

    keep: set[int] = set(i for i in tokenizer.all_special_ids if i is not None and i >= 0)
    byte_ids = tokenizer.convert_tokens_to_ids([f"<0x{i:02X}>" for i in range(256)])
    keep.update(i for i in byte_ids if isinstance(i, int) and 0 <= i < orig_vocab)
    for tok_id, _ in freq.most_common():
        if len(keep) >= VOCAB_KEEP:
            break
        keep.add(tok_id)
    fill = 0
    while len(keep) < VOCAB_KEEP and fill < orig_vocab:
        keep.add(fill)
        fill += 1
    kept = sorted(keep)[:VOCAB_KEEP]

    unk_old = tokenizer.unk_token_id
    if unk_old is None or unk_old not in set(kept):
        unk_old = kept[0]
    remap = np.full(orig_vocab, -1, dtype=np.int64)
    for new, old in enumerate(kept):
        remap[old] = new
    remap[remap == -1] = int(remap[unk_old])

    with torch.no_grad():
        new_emb = torch.nn.Embedding(VOCAB_KEEP, hidden, dtype=emb.weight.dtype)
        new_emb.weight.copy_(emb.weight[torch.tensor(kept)])
    model.set_input_embeddings(new_emb)
    model.config.vocab_size = VOCAB_KEEP
    if getattr(model.config, "pad_token_id", None) is not None:
        model.config.pad_token_id = int(remap[model.config.pad_token_id])
    print(f"vocab trimmed to {len(kept)} ({len(freq)} corpus-observed)", flush=True)
    return remap, kept


def encode_rows(tokenizer, remap, rows: list[dict], pad_new: int):
    encoded = []
    for row in rows:
        ids = tokenizer(row["text"], truncation=True, max_length=SEQ_LEN)["input_ids"]
        encoded.append({
            "ids": remap[np.asarray(ids, dtype=np.int64)],
            "labels": np.array([row["labels"][c] for c in CATEGORIES], dtype=np.float32),
        })
    return encoded


def batches(encoded: list[dict], batch_size: int, pad_new: int, shuffle: bool,
            rng: random.Random):
    import torch

    order = list(range(len(encoded)))
    if shuffle:
        rng.shuffle(order)
    for start in range(0, len(order), batch_size):
        chunk = [encoded[i] for i in order[start:start + batch_size]]
        maxlen = max(len(c["ids"]) for c in chunk)
        ids = np.full((len(chunk), maxlen), pad_new, dtype=np.int64)
        mask = np.zeros((len(chunk), maxlen), dtype=np.int64)
        for i, c in enumerate(chunk):
            ids[i, :len(c["ids"])] = c["ids"]
            mask[i, :len(c["ids"])] = 1
        labels = np.stack([c["labels"] for c in chunk])
        yield (torch.from_numpy(ids), torch.from_numpy(mask),
               torch.from_numpy(labels))


def average_precision(scores: np.ndarray, targets: np.ndarray) -> float | None:
    pos = targets >= 0.5
    n_pos = int(pos.sum())
    if n_pos == 0:
        return None
    order = np.argsort(-scores)
    hits, precisions = 0, []
    for rank, idx in enumerate(order, start=1):
        if pos[idx]:
            hits += 1
            precisions.append(hits / rank)
    return float(np.mean(precisions))


def evaluate(model, encoded, pad_new, device):
    import torch

    model.eval()
    all_scores, all_targets = [], []
    with torch.no_grad():
        for ids, mask, labels in batches(encoded, BATCH, pad_new, False, random.Random(0)):
            ids, mask = ids.to(device), mask.to(device)
            logits = model(input_ids=ids, attention_mask=mask).logits.cpu()
            all_scores.append(torch.sigmoid(logits).numpy())
            all_targets.append(labels.numpy())
    scores = np.concatenate(all_scores)
    targets = np.concatenate(all_targets)
    per_cat = {c: average_precision(scores[:, i], targets[:, i])
               for i, c in enumerate(CATEGORIES)}
    valid = [v for v in per_cat.values() if v is not None]
    macro = float(np.mean(valid)) if valid else 0.0
    model.train()
    return macro, per_cat


def main() -> int:
    import torch
    from transformers import AutoModelForSequenceClassification, XLMRobertaTokenizer

    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    train_rows, eval_rows = load_split("train"), load_split("eval")
    print(f"train {len(train_rows)} / eval {len(eval_rows)}", flush=True)

    # Explicit class: AutoTokenizer misresolves this checkpoint, and the slow
    # sentencepiece-backed tokenizer is the one gen_processing_models can fuse.
    tokenizer = XLMRobertaTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, num_labels=len(CATEGORIES),
        problem_type="multi_label_classification",
        attn_implementation="sdpa", torch_dtype=torch.float32,
        id2label={i: c for i, c in enumerate(CATEGORIES)},
        label2id={c: i for i, c in enumerate(CATEGORIES)},
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""),
          flush=True)

    corpus = [r["text"] for r in train_rows + eval_rows + load_split("test")]
    remap, kept = trim_vocab(tokenizer, model, corpus)
    pad_new = int(remap[tokenizer.pad_token_id]) if tokenizer.pad_token_id is not None else 0

    train_enc = encode_rows(tokenizer, remap, train_rows, pad_new)
    eval_enc = encode_rows(tokenizer, remap, eval_rows, pad_new)

    # pos_weight = clamp(neg/pos, 1, 10); categories with no positives get 1.0.
    # Cap raised from the doc's 4.0 for v1's tiny positive counts — at 4.0 the
    # model stayed near-prior (timid constant logits). Revisit at data scale-up.
    targets = np.stack([e["labels"] for e in train_enc]) >= 0.5
    pos = targets.sum(axis=0)
    neg = len(train_enc) - pos
    pos_weight = torch.tensor(
        [min(max(float(n) / float(p), 1.0), 10.0) if p > 0 else 1.0
         for p, n in zip(pos, neg)], dtype=torch.float32)
    print("pos_weight:", [round(float(w), 2) for w in pos_weight], flush=True)
    model.to(device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))

    steps_per_epoch = math.ceil(len(train_enc) / BATCH)
    total_steps = steps_per_epoch * EPOCHS
    warmup = max(1, int(total_steps * WARMUP_FRAC))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

    def lr_lambda(step):
        if step < warmup:
            return step / warmup
        return max(0.0, (total_steps - step) / (total_steps - warmup))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    model.train()
    history, best_macro, step = [], -1.0, 0
    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        epoch_loss = 0.0
        for ids, mask, labels in batches(train_enc, BATCH, pad_new, True, rng):
            ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(input_ids=ids, attention_mask=mask).logits
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            epoch_loss += float(loss.detach())
            step += 1
            if step % 10 == 0:
                print(f"epoch {epoch} step {step}/{total_steps} "
                      f"loss {float(loss):.4f} ({(time.time() - t0):.0f}s)", flush=True)
        macro, per_cat = evaluate(model, eval_enc, pad_new, device)
        history.append({"epoch": epoch, "train_loss": epoch_loss / steps_per_epoch,
                        "eval_macro_ap": macro, "eval_ap": per_cat})
        print(f"== epoch {epoch}: loss {epoch_loss / steps_per_epoch:.4f} "
              f"macro-AP {macro:.4f} ==", flush=True)
        print(json.dumps({k: (round(v, 3) if v is not None else None)
                          for k, v in per_cat.items()}), flush=True)
        if macro > best_macro:
            best_macro = macro
            model.save_pretrained(OUT_DIR)
            tokenizer.save_pretrained(OUT_DIR)
            np.save(OUT_DIR / "vocab_remap.npy", remap.astype(np.int32))
            (OUT_DIR / "vocab_kept_ids.json").write_text(json.dumps(kept))
            print(f"saved best checkpoint (macro-AP {macro:.4f})", flush=True)

    (OUT_DIR / "training_report.json").write_text(json.dumps({
        "model": MODEL_ID, "categories": CATEGORIES, "seq_len": SEQ_LEN,
        "batch": BATCH, "epochs": EPOCHS, "lr": LR,
        "best_eval_macro_ap": best_macro, "history": history,
        "total_seconds": round(time.time() - t0, 1),
    }, indent=2))
    print(f"DONE in {(time.time() - t0) / 60:.1f} min; best macro-AP {best_macro:.4f}",
          flush=True)
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    sys.exit(main())
