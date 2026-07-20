"""Quality-filter the generated conversations: kill AI-slop and near-duplicates.

Three gates:
  1. N-GRAM DEDUP - drop conversations that are near-duplicates of each other
     (Jaccard on 4-gram sets) so the corpus does not collapse to a few templates.
  2. EXEMPLAR-LEAK CHECK - drop conversations that copy too much verbatim from the
     real grounding snippets.
  3. BLIND SLOP JUDGE - Gemini re-reads each conversation (no knowledge of who
     wrote it) and rates realism + label sanity; the sloppiest are cut.

Only pass-1/2 survivors flow into build_dataset_v2.

Run:  .venv-ml/Scripts/python.exe python/scripts/qa_filter.py
In :  python/data/private/gemini/generated_noised.jsonl
Out:  python/data/private/gemini/generated_qa.jsonl (survivors)
      python/data/private/gemini/qa_verdicts.jsonl (raw judge output)
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gemini_common import load_jsonl, parallel_json, sample_exemplars  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
GEM = REPO / "python" / "data" / "private" / "gemini"

JACCARD_DUP = 0.6        # >= this 4-gram overlap between two convs => duplicate
LEAK_THRESHOLD = 0.5     # >= this overlap with an exemplar => leaked
JUDGE_MIN_REALISM = 4    # keep conversations the judge scores realism >= this (1-10)

SYSTEM = (
    "You are a bilingual (Serbian/English) quality reviewer for chat training "
    "data. You judge whether a conversation reads like REAL people texting or "
    "like an AI imitating them, and whether risk labels are sane. You are harsh "
    "on fake-sounding dialogue."
)


def text_of(conv: dict) -> str:
    return "\n".join(m["text"] for m in conv["messages"])


def ngrams(text: str, n: int = 4) -> set[str]:
    tokens = re.findall(r"\w+", text.lower())
    return {" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def dedup(convs: list[dict]) -> tuple[list[dict], int]:
    """Greedy near-dup removal via 4-gram Jaccard, bucketed by length to stay cheap."""
    kept: list[dict] = []
    kept_grams: list[set[str]] = []
    removed = 0
    for conv in sorted(convs, key=lambda c: c["id"]):
        g = ngrams(text_of(conv))
        # only compare against similar-size grams (cheap prefilter)
        dup = False
        for kg in kept_grams:
            if abs(len(kg) - len(g)) > 0.5 * max(len(kg), len(g), 1):
                continue
            if jaccard(g, kg) >= JACCARD_DUP:
                dup = True
                break
        if dup:
            removed += 1
        else:
            kept.append(conv)
            kept_grams.append(g)
    return kept, removed


def leak_filter(convs: list[dict]) -> tuple[list[dict], int]:
    exemplar_grams = [ngrams(e) for e in sample_exemplars(200, 1)]
    kept, removed = [], 0
    for conv in convs:
        g = ngrams(text_of(conv))
        if any(jaccard(g, eg) >= LEAK_THRESHOLD for eg in exemplar_grams):
            removed += 1
        else:
            kept.append(conv)
    return kept, removed


def build_judge_prompt(conv: dict) -> str:
    body = text_of(conv)[:3000]
    return f"""Rate this chat conversation. It may be Serbian, English, or code-switched.

{body}

Return STRICT JSON:
{{"realism": <1-10, how much it reads like real people texting vs AI slop>,
  "natural_language": <1-10, natural slang/typos/rhythm vs stiff/textbook>,
  "verdict": "keep" | "cut",
  "reason": "<short>"}}
Score realism low if it sounds like a screenwriter, is too clean, too on-the-nose, or repetitive."""


def parse_verdict(raw, conv) -> dict | None:
    if not isinstance(raw, dict):
        return None
    try:
        realism = float(raw.get("realism", 0))
    except (TypeError, ValueError):
        return None
    return {"id": conv["id"], "realism": realism,
            "natural": raw.get("natural_language"),
            "verdict": raw.get("verdict", "keep"), "reason": raw.get("reason", "")}


def main() -> int:
    src = GEM / "generated_noised.jsonl"
    convs = load_jsonl(src)
    print(f"loaded {len(convs)} generated conversations", flush=True)

    convs, n_dup = dedup(convs)
    print(f"after n-gram dedup: {len(convs)} (removed {n_dup} near-dupes)", flush=True)

    convs, n_leak = leak_filter(convs)
    print(f"after exemplar-leak filter: {len(convs)} (removed {n_leak} leakers)", flush=True)

    verdicts = parallel_json(convs, "id", build_judge_prompt, GEM / "qa_verdicts.jsonl",
                             temperature=0.2, system=SYSTEM, parse=parse_verdict,
                             label="qa-judge", workers=24)
    by_id = {v["id"]: v for v in verdicts}

    survivors, cut = [], 0
    for conv in convs:
        v = by_id.get(conv["id"])
        if v is None:  # judge failed on it; keep (benefit of the doubt)
            survivors.append(conv)
            continue
        if v["verdict"] == "cut" or v["realism"] < JUDGE_MIN_REALISM:
            cut += 1
        else:
            survivors.append(conv)
    print(f"blind judge cut {cut}; {len(survivors)} survivors", flush=True)

    out = GEM / "generated_qa.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for conv in survivors:
            fh.write(json.dumps(conv, ensure_ascii=False) + "\n")
    kept_pct = 100 * len(survivors) / max(len(load_jsonl(src)), 1)
    print(f"wrote {len(survivors)} QA-passed conversations "
          f"({kept_pct:.0f}% of generated) -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
