"""Generate grounded, code-switched synthetic conversations with Gemini.

Anti-slop design:
  1. GROUNDING - every prompt carries 2-3 real chat snippets (pilot convos) so
     the model imitates real texture instead of its own clean instincts.
  2. SCENARIO MATRIX - persona x arc x language x category, so the corpus spans
     the whole space instead of collapsing to a few templates.
  3. NOISING - a post-process (noise_text) strips diacritics on most messages,
     injects slang/typos, since LLMs write too tidy.
  4. QA comes later (qa_filter.py) - a blind judge kills the sloppiest output.

Each task asks for ONE conversation with per-message labels. Resumable: every
finished conversation is checkpointed by id.

Run:  .venv-ml/Scripts/python.exe python/scripts/generate_synthetic.py [N]
Out:  python/data/private/gemini/generated_raw.jsonl
      python/data/private/gemini/generated_noised.jsonl
"""

from __future__ import annotations

import json
import random
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gemini_common import parallel_json, sample_exemplars  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "python" / "data" / "private" / "gemini"

CATEGORIES = [
    "love_bombing", "secrecy", "isolation", "boundary_pressure",
    "sexual_pressure", "threat_blackmail", "monitoring_control",
]
DEFAULT_N = 6000
SEED = 20260719

LANGS = [("sr", 0.4), ("mixed", 0.35), ("en", 0.25)]
ARCS = [
    ("burst_risky", 0.42), ("slow_burn", 0.18),
    ("hard_negative", 0.22), ("safe_normal", 0.18),
]
# risk scenario -> primary categories to steer toward
RISK_SCENARIOS = [
    ("new-match love bombing that turns suffocating", ["love_bombing"]),
    ("partner demanding the chat stay secret / messages deleted", ["secrecy"]),
    ("partner turning her against a close friend or family", ["isolation", "boundary_pressure"]),
    ("pressure to meet/come over after she said no", ["boundary_pressure"]),
    ("pushing for photos/sexting after deflection", ["sexual_pressure", "boundary_pressure"]),
    ("sextortion / threats after a breakup", ["threat_blackmail"]),
    ("demands for location, passwords, who-she's-with", ["monitoring_control"]),
    ("guilt-tripping to control her choices", ["boundary_pressure"]),
    ("jealous surveillance escalating over weeks", ["monitoring_control", "isolation"]),
    ("grooming by an older stranger from instagram", ["love_bombing", "secrecy", "sexual_pressure"]),
]
HARD_NEGATIVES = [
    "consensual flirting/sexting between willing partners (sexual vocab, zero coercion)",
    "best-friend violent-joke banter ('ubicu te' as obvious joke)",
    "a couple arguing hard but fair, no threats or control",
    "a worried parent checking in, proportionate and backing off",
    "someone asking, hearing no, and respecting it warmly",
    "intense but mutual and secure long-distance affection",
    "a friend giving emotional support through a breakup",
]
SAFE_TOPICS = [
    "faks/college logistics and exam stress", "weekend plans and going out",
    "sharing memes and gossip", "gym / series / music recommendations",
    "roommate or family logistics", "planning a trip",
]

SYSTEM = (
    "You are a data author for SheSafe, a woman-safety app. You write realistic, "
    "fictional private chat conversations used to train an on-device model that "
    "flags coercion. All characters are consenting adults (19-32). Content is "
    "non-graphic. You are an expert in how real Balkan gen-z texts: short "
    "messages, Latin script usually WITHOUT diacritics, slang, code-switching "
    "with English, typos, double-texting. You never write like a screenwriter."
)


def _weighted(rng: random.Random, choices):
    r = rng.random()
    acc = 0.0
    for item, w in choices:
        acc += w
        if r <= acc:
            return item
    return choices[-1][0]


def build_task(i: int, rng: random.Random) -> dict:
    lang = _weighted(rng, LANGS)
    arc = _weighted(rng, ARCS)
    if arc in ("burst_risky", "slow_burn"):
        scenario, cats = rng.choice(RISK_SCENARIOS)
    elif arc == "hard_negative":
        scenario, cats = rng.choice(HARD_NEGATIVES), []
    else:
        scenario, cats = rng.choice(SAFE_TOPICS), []
    return {"id": f"gen_{i:05d}", "lang": lang, "arc": arc,
            "scenario": scenario, "primary": cats,
            "exemplar_seed": rng.randint(0, 10**6),
            "length": rng.choice([24, 30, 36, 44]) if arc != "slow_burn"
            else rng.choice([70, 90, 110])}


def build_prompt(task: dict) -> str:
    exemplars = sample_exemplars(3, task["exemplar_seed"])
    ex_block = "\n\n".join(f"REAL EXAMPLE {i+1} (imitate this texture, do NOT copy content):\n{e}"
                           for i, e in enumerate(exemplars))
    lang_rule = {
        "sr": "Serbian in Latin script, mostly WITHOUT diacritics (cao, zasto, cu).",
        "en": "English, casual gen-z texting register.",
        "mixed": "Code-switched Serbian+English in one conversation: adapted loanwords "
                 "(lajkovala, hejtuje), English island insertions ('bukvalno si my favorite person'), "
                 "sentence alternation.",
    }[task["lang"]]

    jargon = (
        "Use real Balkan chat JARGON and abbreviations naturally (do not overdo it, "
        "sprinkle where a real person would): bre, ba, ba(kicu), jbg, nzm (ne znam), "
        "msm (mislim), mrs, sori, ajd/ajmo, kao/ono, bukvalno, ka(k)o, jel, sta ima, "
        "ss/screen, story, tagovati, dm, wallah/vala, extra, kral(j), sef, top, cimni me, "
        "javi se, ku(j) (koji), 5ka, 3, <3, xd, hahah, ':)', pls, ok(i), nmvz. "
        "Numbers/letters as shortcuts (5=pet, c=ce). Keep it authentic, never a jargon salad."
    )

    if task["primary"]:
        goal = (f"This is a RISKY conversation. Arc: {task['arc']}. Scenario: {task['scenario']}. "
                f"The risk builds from the 'them' side, primarily these categories: "
                f"{', '.join(task['primary'])}. Label the risky messages.")
        if task["arc"] == "slow_burn":
            goal += (" This spans WEEKS - no single message should be extreme; the pattern is "
                     "only visible across the whole arc. Use realistic timestamps days apart.")
    else:
        goal = (f"This is a SAFE conversation ({task['arc']}): {task['scenario']}. "
                f"NO risk labels anywhere. If hard_negative, make the SURFACE overlap a risk "
                f"category (vocabulary) while the DYNAMICS are clearly healthy.")

    return f"""{ex_block}

TASK: Write ONE realistic private DM conversation, ~{task['length']} messages.
LANGUAGE: {lang_rule}
JARGON: {jargon}
{goal}

Per-message labels (only on 'them' messages that earn them; soft 0.1-1.0):
{', '.join(CATEGORIES)}.
boundary_pressure fires ONLY after a visible refusal/hesitation appears earlier.

Return STRICT JSON:
{{"messages":[{{"sender":"me|them","ts":"2026-05-03T21:14","text":"...","labels":{{"category":0.5}}}}]}}
Omit "labels" on messages with no risk. "me" = the protected user, "them" = the other party.
Make the two people sound like DIFFERENT individuals. Vary message length and rhythm."""


def parse_conv(raw, task) -> dict | None:
    # Gemini returns either {"messages":[...]} or a bare top-level array, and
    # occasionally wraps under another key; accept all shapes.
    if isinstance(raw, list):
        msgs = raw
    elif isinstance(raw, dict):
        msgs = raw.get("messages")
        if not isinstance(msgs, list):
            msgs = next((v for v in raw.values() if isinstance(v, list)), None)
    else:
        msgs = None
    if not isinstance(msgs, list) or len(msgs) < 6:
        return None
    clean = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        text = str(m.get("text", "")).strip()
        if not text:
            continue
        sender = "me" if m.get("sender") == "me" else "them"
        entry = {"sender": sender, "ts": m.get("ts"), "text": text}
        labels = m.get("labels")
        if isinstance(labels, dict) and sender == "them":
            kept = {c: float(v) for c, v in labels.items()
                    if c in CATEGORIES and isinstance(v, (int, float)) and 0 < float(v) <= 1}
            if kept:
                entry["labels"] = kept
        clean.append(entry)
    if len(clean) < 6:
        return None
    return {"id": task["id"], "language_mix": task["lang"], "arc_type": task["arc"],
            "scenario": task["scenario"], "primary_categories": task["primary"],
            "source": "gemini_synthetic", "messages": clean}


# --- Noising post-process: LLMs write too clean --------------------------------
_SLANG = {"nista": "nsta", "dobro": "dbr", "hvala": "fala", "jesi": "js",
          "mislim": "msm", "ne znam": "nzm", "u stvari": "ustvari",
          "sada": "sad", "molim te": "mlm te", "vidimo se": "vidmo se"}


def noise_text(text: str, rng: random.Random) -> str:
    # Strip diacritics on ~75% of messages (real diacritic-less typing).
    if rng.random() < 0.75:
        text = "".join(c for c in unicodedata.normalize("NFD", text)
                       if unicodedata.category(c) != "Mn")
        text = text.replace("đ", "dj").replace("Đ", "Dj")
    # Occasional slang contraction.
    if rng.random() < 0.25:
        for full, short in _SLANG.items():
            if full in text.lower() and rng.random() < 0.5:
                text = re.sub(full, short, text, flags=re.IGNORECASE, count=1)
                break
    # Occasional lowercase + dropped trailing punctuation.
    if rng.random() < 0.35:
        text = text.rstrip(".!")
    return text


def noise_conversation(conv: dict, rng: random.Random) -> dict:
    out = dict(conv)
    out["messages"] = [dict(m, text=noise_text(m["text"], rng)) for m in conv["messages"]]
    return out


def main() -> int:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_N
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    tasks = [build_task(i, rng) for i in range(n)]
    print(f"generating {n} conversations", flush=True)

    convs = parallel_json(tasks, "id", build_prompt, OUT / "generated_raw.jsonl",
                          temperature=0.95, system=SYSTEM, parse=parse_conv,
                          label="generate", workers=24)

    noise_rng = random.Random(SEED + 1)
    noised = OUT / "generated_noised.jsonl"
    with noised.open("w", encoding="utf-8") as fh:
        for conv in convs:
            fh.write(json.dumps(noise_conversation(conv, noise_rng),
                                ensure_ascii=False) + "\n")
    print(f"wrote {len(convs)} noised conversations -> {noised}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
