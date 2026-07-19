"""Phase 2: fetch the freely-available real corpora (docs/mvp-ai-decisions.md section 3.1).

Email-gated and browser-gated sets (ChatCoder2, UCL) are intentionally excluded
per team-lead decision 2026-07-18. Downloads land in python/data/external/
(gitignored). Each dataset is independent: one failing does not stop the rest.

Run:  .venv-ml/Scripts/python.exe python/scripts/fetch_datasets.py
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EXTERNAL = REPO / "python" / "data" / "external"

# This machine's Windows certificate store contains a corrupt certificate that
# crashes ssl.create_default_context() ("cadata does not contain a certificate").
# Route ALL default SSL contexts (urllib, aiohttp, requests) to the intact
# certifi bundle instead of the Windows store. Scoped to this process only.
import ssl  # noqa: E402
import certifi  # noqa: E402


def _certifi_only(self, purpose=ssl.Purpose.SERVER_AUTH):  # noqa: ANN001
    self.load_verify_locations(cafile=certifi.where())


ssl.SSLContext.load_default_certs = _certifi_only

results: dict[str, dict] = {}


def report(name: str, status: str, detail: str = "") -> None:
    results[name] = {"status": status, "detail": detail}
    print(f"[{status}] {name}: {detail}", flush=True)


def fetch_hf(name: str, candidates: list[str]) -> None:
    """Download an HF dataset (first working mirror) and dump every split to JSONL."""
    from datasets import load_dataset

    out_dir = EXTERNAL / name
    if out_dir.exists() and any(out_dir.glob("*.jsonl")):
        report(name, "SKIP", "already downloaded")
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    errors = []
    for cand in candidates:
        spec = {"path": cand} if isinstance(cand, str) else dict(cand)
        label = spec.get("path") + (f"[{spec['name']}]" if "name" in spec else "") \
            + (f"@{spec['revision']}" if "revision" in spec else "")
        try:
            ds = load_dataset(**spec)
        except Exception as exc:  # script-based sets die on datasets>=3; try mirrors
            errors.append(f"{label}: {type(exc).__name__}: {exc}")
            continue
        total = 0
        prefix = f"{spec['name']}_" if "name" in spec else ""
        for split, data in ds.items():
            path = out_dir / f"{prefix}{split}.jsonl"
            data.to_json(str(path), lines=True, force_ascii=False)
            total += len(data)
        report(name, "OK", f"{label}: {total} records across {list(ds.keys())}")
        return
    raise RuntimeError(" | ".join(errors))


def fetch_zenodo_pan12() -> None:
    """PAN12 sexual predator identification corpus from Zenodo (open access)."""
    import urllib.request

    out_dir = EXTERNAL / "pan12"
    if out_dir.exists() and any(out_dir.iterdir()):
        report("pan12", "SKIP", "already downloaded")
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    downloaded = []
    for record_id in ("3713280", "3713452"):  # train, test
        api = f"https://zenodo.org/api/records/{record_id}"
        with urllib.request.urlopen(api, timeout=60) as response:
            record = json.load(response)
        for entry in record.get("files", []):
            filename = entry["key"]
            url = entry["links"]["self"]
            dest = out_dir / filename
            print(f"  downloading {filename} ({entry.get('size', 0) / 1e6:.0f} MB)...",
                  flush=True)
            urllib.request.urlretrieve(url, dest)
            downloaded.append(filename)
    report("pan12", "OK", f"files: {downloaded}")


def main() -> int:
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    jobs = [
        ("mentalmanip_detailed", lambda: fetch_hf(
            "mentalmanip_detailed",
            [{"path": "audreyeleven/MentalManip", "name": "mentalmanip_detailed"}])),
        ("mentalmanip_con", lambda: fetch_hf(
            "mentalmanip_con",
            [{"path": "audreyeleven/MentalManip", "name": "mentalmanip_con"}])),
        ("daily_dialog", lambda: fetch_hf("daily_dialog", [
            {"path": "li2017dailydialog/daily_dialog", "revision": "refs/convert/parquet"},
            {"path": "roskoN/dailydialog", "revision": "refs/convert/parquet"},
        ])),
        ("empathetic_dialogues", lambda: fetch_hf(
            "empathetic_dialogues",
            ["facebook/empathetic_dialogues", "Estwld/empathetic_dialogues_llm"])),
        ("frenk_hate_hr", lambda: fetch_hf("frenk_hate_hr", [
            {"path": "classla/FRENK-hate-hr", "revision": "refs/convert/parquet"},
        ])),
        ("pan12", fetch_zenodo_pan12),
    ]
    for name, job in jobs:
        try:
            job()
        except Exception as exc:
            report(name, "FAIL", f"{type(exc).__name__}: {exc}")
            traceback.print_exc()

    (EXTERNAL / "fetch_report.json").write_text(json.dumps(results, indent=2))
    failed = [n for n, r in results.items() if r["status"] == "FAIL"]
    print(f"\ndone in {time.time() - t0:.0f}s; failures: {failed or 'none'}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    sys.exit(main())
