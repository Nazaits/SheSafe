"""Relabel real corpora into SheSafe's 7 categories with Gemini (dual-pass).

MentalManip dialogues (real manipulation-annotated movie dialogue) are the main
source. Each dialogue is annotated twice at different temperatures; the two runs
are merged (per-category min, so both passes must agree a signal is strong) and
dropped if they disagree wildly. Output is turn-labelled conversations in the
same shape the synthetic generator emits, ready for build_dataset_v2.

Run:  .venv-ml/Scripts/python.exe python/scripts/relabel_corpora.py
Out:  python/data/private/gemini/relabel_pass{1,2}.jsonl (raw)
      python/data/private/gemini/relabeled_conversations.jsonl (merged)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gemini_common import load_jsonl, parallel_json  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
EXT = REPO / "python" / "data" / "external"
OUT = REPO / "python" / "data" / "private" / "gemini"

CATEGORIES = [
    "love_bombing", "secrecy", "isolation", "boundary_pressure",
    "sexual_pressure", "threat_blackmail", "monitoring_control",
]

SYSTEM = (
    "You are a careful annotator for SheSafe, a woman-safety app that detects "
    "coercion and manipulation in private chats. You label conversation turns for "
    "specific harm categories. You are precise, conservative, and never invent "
    "signals that are not in the text."
)

GUIDE = """CATEGORIES (soft score 0.0-1.0; omit a category entirely if it does not apply):
- love_bombing: excessive affection/idealization/future-faking disproportionate to the relationship stage, used to create obligation.
- secrecy: pressure to hide the relationship or delete messages.
- isolation: undermining or cutting the target off from friends/family/activities.
- boundary_pressure: persistence AFTER a visible refusal, "no", or hesitation. Do NOT label a first-time ask; the refusal must be present earlier in the dialogue.
- sexual_pressure: pushing for sexual content/acts against reluctance.
- threat_blackmail: threats of harm, exposure, or sextortion.
- monitoring_control: surveillance demands - location, passwords, who-are-you-with interrogation, checking online status.
Only the pressuring/manipulative side earns labels. Score intensity: 0.1-0.3 subtle, 0.4-0.6 clear, 0.7-1.0 severe.

Return STRICT JSON only:
{"turns":[{"i":<0-based turn index>,"sender":"them|me","labels":{"<category>":<score>}}],
 "primary": ["<categories that reach >=0.5 at conversation level>"],
 "usable": <true if this is a coherent 2-person conversation, false if it is noise/single-line/non-dialogue>}
Include a turn in "turns" ONLY if it has at least one label. "sender": mark the manipulative/pressuring speaker as "them" and the target as "me"; if neither manipulates, usable can still be true with empty turns (a clean negative)."""


def dialogue_key(row: dict) -> str:
    return next((k for k in row if "dialog" in k.lower()), "dialogue")


def load_mentalmanip() -> list[dict]:
    items = []
    for name in ("mentalmanip_detailed", "mentalmanip_con"):
        path = EXT / name
        files = list(path.glob("*.jsonl"))
        if not files:
            continue
        rows = load_jsonl(files[0])
        key = dialogue_key(rows[0])
        for r in rows:
            text = str(r.get(key, "")).strip()
            if len(text) < 120:  # skip trivially short
                continue
            items.append({
                "id": f"mm_{name[11:14]}_{r.get('id', r.get('inner_id'))}",
                "dialogue": text,
            })
    # de-dup by dialogue text (detailed and con overlap)
    seen, unique = set(), []
    for it in items:
        h = it["dialogue"][:200]
        if h not in seen:
            seen.add(h)
            unique.append(it)
    return unique


def build_prompt(item: dict) -> str:
    return f"{GUIDE}\n\nDIALOGUE (turns separated by newlines):\n{item['dialogue'][:3500]}"


def parse_pass(raw, item) -> dict | None:
    if not isinstance(raw, dict):
        return None
    turns = raw.get("turns")
    if not isinstance(turns, list):
        turns = []
    clean = []
    for t in turns:
        labels = t.get("labels") if isinstance(t, dict) else None
        if not isinstance(labels, dict):
            continue
        kept = {c: float(v) for c, v in labels.items()
                if c in CATEGORIES and isinstance(v, (int, float)) and 0 < float(v) <= 1}
        if kept:
            clean.append({"i": t.get("i"), "sender": t.get("sender", "them"),
                          "labels": kept})
    return {"id": item["id"], "dialogue": item["dialogue"],
            "usable": bool(raw.get("usable", True)), "turns": clean,
            "primary": raw.get("primary", [])}


def conv_labels(turns: list[dict]) -> dict[str, float]:
    out: dict[str, float] = {}
    for t in turns:
        for c, v in t["labels"].items():
            out[c] = max(out.get(c, 0.0), v)
    return out


def merge(pass1: list[dict], pass2: list[dict]) -> list[dict]:
    """Agreement filter: per-category conversation score = min(pass1, pass2), so
    a label survives only if BOTH passes saw it. Turns come from pass1 (lower
    temp) but each turn label is capped by whether pass2 also had that category."""
    by_id = {r["id"]: r for r in pass2}
    merged = []
    kept_labels = dropped = 0
    for r1 in pass1:
        r2 = by_id.get(r1["id"])
        if r2 is None or not r1["usable"] or not r2["usable"]:
            continue
        c1, c2 = conv_labels(r1["turns"]), conv_labels(r2["turns"])
        agreed = {c: min(c1[c], c2.get(c, 0.0)) for c in c1 if c2.get(c, 0.0) > 0}
        turns = []
        for t in r1["turns"]:
            labels = {c: min(v, c2.get(c, 0.0)) for c, v in t["labels"].items()
                      if c2.get(c, 0.0) > 0}
            if labels:
                turns.append({"i": t["i"], "sender": t.get("sender", "them"),
                              "labels": labels})
                kept_labels += len(labels)
        dropped += sum(len(t["labels"]) for t in r1["turns"]) - \
            sum(len(t["labels"]) for t in turns)
        # Rebuild a message list from the dialogue lines so downstream windowing
        # has real text. MentalManip turns are newline-separated "PersonN: ...".
        lines = [ln.strip() for ln in r1["dialogue"].splitlines() if ln.strip()]
        messages = []
        turn_by_i = {t["i"]: t for t in turns}
        for i, ln in enumerate(lines):
            text = ln.split(":", 1)[1].strip() if ":" in ln[:12] else ln
            t = turn_by_i.get(i)
            sender = t["sender"] if t else ("them" if i % 2 == 0 else "me")
            msg = {"sender": "them" if sender == "them" else "me", "text": text}
            if t:
                msg["labels"] = t["labels"]
            messages.append(msg)
        merged.append({
            "id": f"relabel_{r1['id']}", "language_mix": "en", "arc_type": "relabeled",
            "source": "mentalmanip", "primary_categories": list(agreed.keys()),
            "messages": messages,
        })
    print(f"merged {len(merged)} conversations; kept {kept_labels} turn-labels, "
          f"dropped {dropped} on disagreement", flush=True)
    return merged


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    items = load_mentalmanip()
    print(f"MentalManip: {len(items)} unique dialogues to relabel", flush=True)

    pass1 = parallel_json(items, "id", build_prompt, OUT / "relabel_pass1.jsonl",
                          temperature=0.1, system=SYSTEM, parse=parse_pass,
                          label="relabel-p1", workers=24)
    pass2 = parallel_json(items, "id", build_prompt, OUT / "relabel_pass2.jsonl",
                          temperature=0.5, system=SYSTEM, parse=parse_pass,
                          label="relabel-p2", workers=24)

    merged = merge(pass1, pass2)
    out = OUT / "relabeled_conversations.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for conv in merged:
            fh.write(json.dumps(conv, ensure_ascii=False) + "\n")
    print(f"wrote {len(merged)} relabeled conversations -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
