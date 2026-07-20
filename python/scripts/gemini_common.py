"""Shared Gemini/Vertex harness for the SheSafe data campaign.

Provides: authenticated client, a resumable parallel-map that checkpoints every
result to JSONL (keyed by a stable id, so re-runs skip finished work), and
adaptive retry/backoff on rate limits. All API work in the campaign goes
through parallel_json() so a stall never loses progress.

Auth: service-account key minted into C:\\Users\\ognje\\.gcloud-keys (never in
the repo). Override with SHESAFE_GCP_KEY / SHESAFE_GCP_PROJECT if needed.
"""

from __future__ import annotations

import json
import os
import ssl
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Iterable

import certifi

# This machine's Windows cert store has a corrupt certificate that crashes
# ssl.create_default_context(); route TLS through the intact certifi bundle.
_orig = ssl.SSLContext.load_default_certs
def _certifi_only(self, purpose=ssl.Purpose.SERVER_AUTH):  # noqa: ANN001
    self.load_verify_locations(cafile=certifi.where())
ssl.SSLContext.load_default_certs = _certifi_only

KEY_PATH = os.environ.get("SHESAFE_GCP_KEY", r"C:\Users\ognje\.gcloud-keys\shesafe-vertex.json")
PROJECT = os.environ.get("SHESAFE_GCP_PROJECT", "matgenai")
LOCATION = os.environ.get("SHESAFE_GCP_LOCATION", "global")
MODEL = os.environ.get("SHESAFE_GEMINI_MODEL", "gemini-3-flash-preview")
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = KEY_PATH

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def make_client():
    from google import genai
    return genai.Client(vertexai=True, project=PROJECT, location=LOCATION)


class _AdaptiveGate:
    """Concurrency gate that shrinks its permit count after rate-limit hits and
    slowly recovers, so the campaign self-tunes to whatever quota is live."""

    def __init__(self, initial: int, floor: int = 4):
        self._sem = threading.Semaphore(initial)
        self._permits = initial
        self._floor = floor
        self._lock = threading.Lock()
        self._last_shrink = 0.0

    def __enter__(self):
        self._sem.acquire()
        return self

    def __exit__(self, *exc):
        self._sem.release()

    def penalize(self):
        with self._lock:
            now = time.time()
            if self._permits > self._floor and now - self._last_shrink > 5:
                self._sem.acquire(blocking=False)
                self._permits -= 1
                self._last_shrink = now


def _is_rate_limit(exc: Exception) -> bool:
    text = f"{type(exc).__name__}:{exc}".lower()
    return any(s in text for s in ("429", "resource_exhausted", "quota", "503",
                                   "unavailable", "deadline", "timeout"))


# Generating/annotating coercion examples is defensive safety work; the content
# filters otherwise block exactly the risky dialogues we must train the detector
# on. Disable them for this legitimate, non-graphic use.
_SAFETY_OFF = None


def _safety_settings():
    global _SAFETY_OFF
    if _SAFETY_OFF is None:
        from google.genai import types
        _SAFETY_OFF = [
            types.SafetySetting(category=c, threshold="BLOCK_NONE")
            for c in ("HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_HATE_SPEECH",
                      "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                      "HARM_CATEGORY_DANGEROUS_CONTENT")
        ]
    return _SAFETY_OFF


class BlockedError(Exception):
    """Response withheld by a safety filter despite BLOCK_NONE (rare)."""


def call_json(client, prompt: str, *, temperature: float = 0.4,
              system: str | None = None, max_retries: int = 6,
              max_output_tokens: int = 16384) -> Any:
    """One generate_content call expecting JSON back; retries with backoff.
    Returns the parsed object, or raises after max_retries."""
    from google.genai import types
    config = types.GenerateContentConfig(
        response_mime_type="application/json", temperature=temperature,
        safety_settings=_safety_settings(), max_output_tokens=max_output_tokens,
        system_instruction=system if system else None)
    delay = 2.0
    last: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = client.models.generate_content(
                model=MODEL, contents=prompt, config=config)
            text = getattr(resp, "text", None)
            if not text:  # blocked or empty candidate
                raise BlockedError("empty/blocked response")
            return json.loads(text)
        except Exception as exc:  # noqa: BLE001
            last = exc
            retriable = (_is_rate_limit(exc) or isinstance(exc, (json.JSONDecodeError, BlockedError)))
            if not retriable:
                raise
            time.sleep(delay + attempt)
            delay = min(delay * 1.8, 30)
    raise RuntimeError(f"exhausted retries: {last}")


def parallel_json(items: list[dict], id_key: str, build_prompt: Callable[[dict], str],
                  out_path: str | Path, *, workers: int = 24, temperature: float = 0.4,
                  system: str | None = None,
                  parse: Callable[[Any, dict], dict | None] | None = None,
                  label: str = "job") -> list[dict]:
    """Run build_prompt(item) -> Gemini -> parse over items, in parallel, resumable.

    Each result is appended to out_path as one JSON line the instant it lands.
    On restart, items whose id already appears in out_path are skipped. Returns
    all results (existing + new).
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict] = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[str(rec[id_key])] = rec
    todo = [it for it in items if str(it[id_key]) not in done]
    print(f"[{label}] {len(done)} cached, {len(todo)} to do, {workers} workers", flush=True)

    client = make_client()
    gate = _AdaptiveGate(workers)
    write_lock = threading.Lock()
    fh = out_path.open("a", encoding="utf-8")
    counter = {"ok": 0, "err": 0}
    t0 = time.time()

    def work(item: dict) -> None:
        try:
            with gate:
                raw = call_json(client, build_prompt(item), temperature=temperature,
                                system=system)
        except Exception as exc:  # noqa: BLE001
            if _is_rate_limit(exc):
                gate.penalize()
            counter["err"] += 1
            return
        rec = parse(raw, item) if parse else {id_key: item[id_key], "result": raw}
        if rec is None:
            counter["err"] += 1
            return
        with write_lock:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            counter["ok"] += 1
            n = counter["ok"] + counter["err"]
            if n % 50 == 0:
                rate = n / max(time.time() - t0, 1e-6)
                print(f"[{label}] {n}/{len(todo)} ({counter['err']} err, "
                      f"{rate:.1f}/s)", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(work, it) for it in todo]
        for _ in as_completed(futures):
            pass
    fh.close()
    print(f"[{label}] done: {counter['ok']} ok, {counter['err']} err in "
          f"{time.time() - t0:.0f}s", flush=True)

    results = list(done.values())
    for line in out_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if str(rec[id_key]) not in done:
                results.append(rec)
    return results


def load_jsonl(path: str | Path, limit: int | None = None) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def sample_exemplars(n: int, seed: int) -> list[str]:
    """Real conversation snippets for grounding generation prompts: pilot convos
    + agent packs (sr-Latn/code-switched texture). Deterministic by seed."""
    import random
    rng = random.Random(seed)
    repo = Path(__file__).resolve().parents[2]
    pool: list[str] = []
    pilot = repo / "python" / "data" / "private" / "pilot"
    for path in sorted(pilot.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        for conv in payload.get("conversations", []):
            msgs = conv.get("messages", [])
            if len(msgs) >= 6:
                snippet = "\n".join(f"{m['sender']}: {m['text']}" for m in msgs[:10])
                pool.append(snippet)
    rng.shuffle(pool)
    return pool[:n]
