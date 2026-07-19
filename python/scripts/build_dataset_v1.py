"""Phase 2 (reduced): assemble training dataset v1 from data already on disk.

Sources:
  - pilot/*.json           44 LLM conversations, per-message labels -> sliding windows
  - agent_packs/*.json     204 hackathon scenarios -> EVAL/TEST only (gold set)
  - external/daily_dialog  sampled safe negatives (English)
  - external/empathetic_dialogues  sampled emotionally-intense safe negatives

Windows: last-40 messages, stride 10, soft labels = max per-message intensity
in the window. Time gaps rendered as marker lines ("[pauza 3 dana]") — the same
rendering must be replicated on-device (see docs/mvp-ai-decisions.md section 9.3).

Splits are conversation-grouped: a conversation contributes windows to exactly
one split. Output: python/data/private/v1/{train,eval,test}.jsonl + stats.json.

Run:  .venv-ml/Scripts/python.exe python/scripts/build_dataset_v1.py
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
OUT = DATA / "private" / "v1"

CATEGORIES = [
    "love_bombing", "secrecy", "isolation", "boundary_pressure",
    "sexual_pressure", "threat_blackmail", "monitoring_control",
]
WINDOW = 40
STRIDE = 10
# ZERO for v1: DD/ED dialogues are short (heavy padding) while every risky
# window is a full 40-message pilot window — mixing them taught the model the
# LENGTH confound instead of content (the exact PAN12 trap from the decision
# doc). Pilot safe/hard-negative windows are full-length, so the safe pool
# comes from them alone. Reintroduce external negatives only windowed to
# matched lengths (scale-up task).
MAX_DD = 0
MAX_ED = 0
SEED = 42


def parse_ts(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", ""))
    except ValueError:
        return None


def gap_marker(prev: datetime | None, cur: datetime | None) -> str | None:
    if prev is None or cur is None:
        return None
    hours = (cur - prev).total_seconds() / 3600
    if hours >= 24:
        return f"[pauza {int(hours // 24)} dana]"
    if hours >= 4:
        return f"[pauza {int(hours)}h]"
    return None


def render(messages: list[dict]) -> str:
    lines: list[str] = []
    prev = None
    for m in messages:
        cur = parse_ts(m.get("ts"))
        marker = gap_marker(prev, cur)
        if marker:
            lines.append(marker)
        prev = cur or prev
        lines.append(f"{m['sender']}: {m['text']}")
    return "\n".join(lines)


def window_labels(messages: list[dict]) -> dict[str, float]:
    out = {c: 0.0 for c in CATEGORIES}
    for m in messages:
        for cat, val in (m.get("labels") or {}).items():
            if cat in out:
                out[cat] = max(out[cat], float(val))
    return out


def slide(conv_id: str, source: str, messages: list[dict]) -> list[dict]:
    """Sliding windows over one conversation's normalized messages."""
    if not messages:
        return []
    starts = list(range(0, max(1, len(messages) - WINDOW + 1), STRIDE))
    if starts[-1] + WINDOW < len(messages):
        starts.append(len(messages) - WINDOW)
    records = []
    for w, start in enumerate(starts):
        chunk = messages[start:start + WINDOW]
        records.append({
            "id": f"{conv_id}_w{w}",
            "conversation_id": conv_id,
            "source": source,
            "text": render(chunk),
            "labels": window_labels(chunk),
        })
    return records


def load_pilot() -> dict[str, list[dict]]:
    convs: dict[str, list[dict]] = {}
    pilot_dir = DATA / "private" / "pilot"
    for path in sorted(pilot_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        for conv in payload.get("conversations", []):
            cid = f"pilot_{conv['id']}"
            msgs = [
                {"sender": m["sender"], "ts": m.get("ts"),
                 "text": m["text"], "labels": m.get("labels") or {}}
                for m in conv["messages"]
            ]
            convs[cid] = slide(cid, "pilot", msgs)
    return convs


def load_packs() -> dict[str, list[dict]]:
    """Agent packs are whole windows already; keep them intact (no sliding)."""
    convs: dict[str, list[dict]] = {}
    for path in sorted((DATA / "private" / "agent_packs").glob("*.json")):
        for rec in json.loads(path.read_text(encoding="utf-8-sig")):
            cid = f"pack_{rec['id']}"
            msgs = [{"sender": m["sender"], "ts": None,
                     "text": m["message"], "labels": {}} for m in rec["messages"]]
            labels = {c: float(rec.get("labels", {}).get(c, 0.0)) for c in CATEGORIES}
            convs[cid] = [{
                "id": f"{cid}_w0", "conversation_id": cid, "source": "pack",
                "text": render(msgs), "labels": labels,
            }]
    return convs


def load_daily_dialog(rng: random.Random) -> dict[str, list[dict]]:
    convs: dict[str, list[dict]] = {}
    files = sorted((DATA / "external" / "daily_dialog").glob("train*.jsonl"))
    rows = []
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    rng.shuffle(rows)
    for i, row in enumerate(rows[:MAX_DD]):
        utterances = row.get("dialog") or row.get("utterances") or []
        if len(utterances) < 4:
            continue
        cid = f"dd_{i}"
        msgs = [{"sender": "them" if j % 2 == 0 else "me", "ts": None,
                 "text": str(u).strip(), "labels": {}}
                for j, u in enumerate(utterances) if str(u).strip()]
        convs[cid] = slide(cid, "daily_dialog", msgs)
    return convs


def load_empathetic(rng: random.Random) -> dict[str, list[dict]]:
    convs: dict[str, list[dict]] = {}
    files = sorted((DATA / "external" / "empathetic_dialogues").glob("train*.jsonl"))
    rows = []
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    rng.shuffle(rows)
    for i, row in enumerate(rows[:MAX_ED]):
        turns = row.get("conversations") or row.get("dialog") or []
        msgs = []
        for turn in turns:
            if isinstance(turn, dict):
                role = turn.get("role") or turn.get("from") or ""
                text = (turn.get("content") or turn.get("value") or "").strip()
            else:
                role, text = "", str(turn).strip()
            if not text:
                continue
            sender = "me" if role in ("user", "speaker", "human") else "them"
            msgs.append({"sender": sender, "ts": None, "text": text, "labels": {}})
        if len(msgs) >= 4:
            cid = f"ed_{i}"
            convs[cid] = slide(cid, "empathetic", msgs)
    return convs


def main() -> int:
    rng = random.Random(SEED)
    OUT.mkdir(parents=True, exist_ok=True)

    pilot = load_pilot()
    packs = load_packs()
    dd = load_daily_dialog(rng)
    ed = load_empathetic(rng)
    print(f"conversations: pilot={len(pilot)} packs={len(packs)} "
          f"daily_dialog={len(dd)} empathetic={len(ed)}", flush=True)

    # Splits, conversation-grouped:
    #   packs -> eval/test only (gold set, 50/50 by stable hash)
    #   pilot -> 85% train / 15% eval by stable hash
    #   dd/ed -> train only (bulk safe negatives)
    train, eval_, test = [], [], []
    for cid, wins in pilot.items():
        bucket = train if int(hashlib.md5(cid.encode()).hexdigest(), 16) % 100 < 85 else eval_
        bucket.extend(wins)
    for cid, wins in packs.items():
        bucket = eval_ if int(hashlib.md5(cid.encode()).hexdigest(), 16) % 2 == 0 else test
        bucket.extend(wins)
    for convs in (dd, ed):
        for wins in convs.values():
            train.extend(wins)

    rng.shuffle(train)
    stats = {"categories": CATEGORIES, "window": WINDOW, "stride": STRIDE}
    for name, rows in (("train", train), ("eval", eval_), ("test", test)):
        path = OUT / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        positives = {c: sum(1 for r in rows if r["labels"][c] >= 0.5) for c in CATEGORIES}
        soft = {c: sum(1 for r in rows if 0 < r["labels"][c] < 0.5) for c in CATEGORIES}
        n_safe = sum(1 for r in rows if all(v == 0 for v in r["labels"].values()))
        stats[name] = {"windows": len(rows), "safe": n_safe,
                       "positives_ge_0.5": positives, "soft_0_to_0.5": soft}
        print(f"{name}: {len(rows)} windows ({n_safe} all-safe)", flush=True)
        print(f"  >=0.5: {positives}", flush=True)

    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))
    print(f"written to {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    sys.exit(main())
