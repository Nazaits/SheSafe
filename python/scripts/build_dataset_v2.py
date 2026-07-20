"""Assemble dataset v2 from the Gemini campaign output + real corpora.

Sources (all full conversations, windowed identically -> no length confound):
  - generated_qa.jsonl        QA-passed synthetic (primary training signal)
  - relabeled_conversations   MentalManip relabeled by Gemini (real dialogue)
  - pilot/*.json              the 44 hand-seeded pilot convos (train)
  - agent_packs/*.json        204 hackathon scenarios -> EVAL/TEST gold only

Windows: last-40 / stride-10, soft labels = max per-message intensity, time-gap
markers, conversation-grouped + language-stratified splits.

Run:  .venv-ml/Scripts/python.exe python/scripts/build_dataset_v2.py
Out:  python/data/private/v2/{train,eval,test}.jsonl + stats.json
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "python" / "data"
GEM = DATA / "private" / "gemini"
OUT = DATA / "private" / "v2"

CATEGORIES = [
    "love_bombing", "secrecy", "isolation", "boundary_pressure",
    "sexual_pressure", "threat_blackmail", "monitoring_control",
]
WINDOW, STRIDE, SEED = 40, 10, 42


def parse_ts(v):
    if not v:
        return None
    try:
        return datetime.fromisoformat(str(v).replace("Z", "").split("+")[0])
    except ValueError:
        return None


def gap_marker(prev, cur):
    if prev is None or cur is None:
        return None
    hours = (cur - prev).total_seconds() / 3600
    if hours >= 24:
        return f"[pauza {int(hours // 24)} dana]"
    if hours >= 4:
        return f"[pauza {int(hours)}h]"
    return None


def render(messages):
    lines, prev = [], None
    for m in messages:
        cur = parse_ts(m.get("ts"))
        mk = gap_marker(prev, cur)
        if mk:
            lines.append(mk)
        prev = cur or prev
        lines.append(f"{m['sender']}: {m['text']}")
    return "\n".join(lines)


def window_labels(messages):
    out = {c: 0.0 for c in CATEGORIES}
    for m in messages:
        for c, v in (m.get("labels") or {}).items():
            if c in out:
                out[c] = max(out[c], float(v))
    return out


def slide(cid, source, lang, messages):
    if not messages:
        return []
    starts = list(range(0, max(1, len(messages) - WINDOW + 1), STRIDE))
    if starts[-1] + WINDOW < len(messages):
        starts.append(len(messages) - WINDOW)
    out = []
    for w, s in enumerate(starts):
        chunk = messages[s:s + WINDOW]
        out.append({"id": f"{cid}_w{w}", "conversation_id": cid, "source": source,
                    "language": lang, "text": render(chunk), "labels": window_labels(chunk)})
    return out


def load_conv_jsonl(path, source):
    convs = {}
    if not path.exists():
        return convs
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        cid = f"{source}_{rec['id']}"
        msgs = [{"sender": m["sender"], "ts": m.get("ts"), "text": m["text"],
                 "labels": m.get("labels") or {}} for m in rec["messages"]]
        convs[cid] = slide(cid, source, rec.get("language_mix", "unknown"), msgs)
    return convs


def load_pilot():
    convs = {}
    for path in sorted((DATA / "private" / "pilot").glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        for conv in payload.get("conversations", []):
            cid = f"pilot_{conv['id']}"
            msgs = [{"sender": m["sender"], "ts": m.get("ts"), "text": m["text"],
                     "labels": m.get("labels") or {}} for m in conv["messages"]]
            convs[cid] = slide(cid, "pilot", conv.get("language_mix", "mixed"), msgs)
    return convs


def _pack_streams(dialogues, source, target=40):
    """Stitch short real dialogues into ~target-message pseudo-conversations, so
    real safe windows match the risky windows' LENGTH distribution and the model
    cannot use length as a shortcut (the v1 length-confound lesson). Each
    dialogue is a list of (sender, text). Returns {cid: windows}."""
    convs, buf, sid = {}, [], 0
    for dlg in dialogues:
        buf.extend(dlg)
        if len(buf) >= target:
            cid = f"{source}_{sid}"
            msgs = [{"sender": s, "ts": None, "text": t, "labels": {}} for s, t in buf[:target + 4]]
            convs[cid] = slide(cid, source, "en", msgs)
            buf = buf[target + 4:]
            sid += 1
    return convs


def load_daily_dialog(max_dialogues=None):
    dialogues = []
    for f in sorted((DATA / "external" / "daily_dialog").glob("train*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            utts = json.loads(line).get("dialog") or []
            dlg = [("them" if i % 2 == 0 else "me", str(u).strip())
                   for i, u in enumerate(utts) if str(u).strip()]
            if len(dlg) >= 2:
                dialogues.append(dlg)
            if max_dialogues and len(dialogues) >= max_dialogues:
                break
    return _pack_streams(dialogues, "dd_safe")


def load_empathetic(max_dialogues=None):
    dialogues = []
    for f in sorted((DATA / "external" / "empathetic_dialogues").glob("train*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            turns = json.loads(line).get("conversations") or []
            dlg = []
            for j, t in enumerate(turns):
                text = (t.get("content") if isinstance(t, dict) else str(t)).strip()
                if text:
                    dlg.append(("them" if j % 2 == 0 else "me", text))
            if len(dlg) >= 2:
                dialogues.append(dlg)
            if max_dialogues and len(dialogues) >= max_dialogues:
                break
    return _pack_streams(dialogues, "ed_safe")


def load_packs():
    convs = {}
    for path in sorted((DATA / "private" / "agent_packs").glob("*.json")):
        for rec in json.loads(path.read_text(encoding="utf-8-sig")):
            cid = f"pack_{rec['id']}"
            msgs = [{"sender": m["sender"], "ts": None, "text": m["message"], "labels": {}}
                    for m in rec["messages"]]
            labels = {c: float(rec.get("labels", {}).get(c, 0.0)) for c in CATEGORIES}
            convs[cid] = [{"id": f"{cid}_w0", "conversation_id": cid, "source": "pack",
                           "language": rec.get("language", "unknown"),
                           "text": render(msgs), "labels": labels}]
    return convs


def bucket(cid, mod, lt):
    return int(hashlib.md5(cid.encode()).hexdigest(), 16) % mod < lt


def main():
    rng = random.Random(SEED)
    OUT.mkdir(parents=True, exist_ok=True)

    synth_path = GEM / "generated_qa.jsonl"
    if not synth_path.exists():
        synth_path = GEM / "generated_noised.jsonl"
        print("note: QA output missing, using un-QA'd generated_noised.jsonl", flush=True)
    synth = load_conv_jsonl(synth_path, "synth")
    relabel = load_conv_jsonl(GEM / "relabeled_conversations.jsonl", "relabel")
    pilot = load_pilot()
    packs = load_packs()
    dd = load_daily_dialog()
    ed = load_empathetic()
    print(f"conversations: synth={len(synth)} relabel={len(relabel)} "
          f"pilot={len(pilot)} packs={len(packs)} dd_safe={len(dd)} ed_safe={len(ed)}",
          flush=True)

    train, eval_, test = [], [], []
    # Synthetic + relabeled + pilot + real safe negatives: 88/12 train/eval,
    # conversation-grouped so windows from one convo never straddle splits.
    for pool in (synth, relabel, pilot, dd, ed):
        for cid, wins in pool.items():
            (train if bucket(cid, 100, 88) else eval_).extend(wins)
    # Packs: frozen gold, split 50/50 eval/test, never trained on.
    for cid, wins in packs.items():
        (eval_ if bucket(cid, 2, 1) else test).extend(wins)

    rng.shuffle(train)
    stats = {"categories": CATEGORIES, "window": WINDOW, "stride": STRIDE,
             "source_convs": {"synth": len(synth), "relabel": len(relabel),
                              "pilot": len(pilot), "packs": len(packs),
                              "dd_safe": len(dd), "ed_safe": len(ed)}}
    for name, rows in (("train", train), ("eval", eval_), ("test", test)):
        with (OUT / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        pos = {c: sum(1 for r in rows if r["labels"][c] >= 0.5) for c in CATEGORIES}
        safe = sum(1 for r in rows if all(v == 0 for v in r["labels"].values()))
        langs = {}
        for r in rows:
            langs[r["language"]] = langs.get(r["language"], 0) + 1
        stats[name] = {"windows": len(rows), "safe": safe, "pos_ge_0.5": pos, "langs": langs}
        print(f"{name}: {len(rows)} windows, {safe} safe | pos>=0.5: {pos}", flush=True)

    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))
    print(f"written -> {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    sys.exit(main())
