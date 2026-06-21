import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from shesafe_ai.alerts import build_alert
from shesafe_ai.categories import RISK_CATEGORIES
from shesafe_ai.evaluate import compute_metrics
from shesafe_ai.schema import load_events, load_jsonl, load_training_windows
from shesafe_ai.windows import dedupe_events, format_chat_window, latest_window
from scripts.generate_synthetic_dataset import generate_dataset
from scripts.split_dataset import split_records

SAMPLES = ROOT / "data" / "samples"


class AiPipelineTests(unittest.TestCase):
    def test_training_windows_load_all_categories(self) -> None:
        windows = load_training_windows(SAMPLES / "training_windows.jsonl")

        self.assertGreaterEqual(len(windows), 1)
        self.assertEqual(set(windows[0].labels), set(RISK_CATEGORIES))

    def test_latest_window_formats_me_and_them(self) -> None:
        events = load_events(SAMPLES / "conversation_events.jsonl")
        window = latest_window(events, username="marko_92", max_messages=2)

        self.assertEqual(len(window), 2)
        self.assertEqual(
            format_chat_window(window),
            "[ME] rekla sam ne\n[THEM] nemoj da si dete, samo jednu",
        )

    def test_alert_triggers_medium_for_multiple_pressure_categories(self) -> None:
        alert = build_alert(
            {
                "love_bombing": 0.0,
                "secrecy": 0.72,
                "isolation": 0.0,
                "boundary_pressure": 0.82,
                "sexual_pressure": 0.0,
                "threat_blackmail": 0.0,
            }
        )

        self.assertEqual(alert.level, "medium")
        self.assertIn("secrecy", alert.triggered_categories)
        self.assertIn("boundary_pressure", alert.triggered_categories)

    def test_dedupe_events_removes_repeated_accessibility_events(self) -> None:
        record = {
            "username": "marko_92",
            "sender": "them",
            "message": "nemoj nikome da kazes",
            "timestamp": "2026-06-20T18:00:00Z",
            "source": "instagram",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            path.write_text(
                json.dumps(record) + "\n" + json.dumps(record) + "\n",
                encoding="utf-8",
            )
            events = load_events(path)

        self.assertEqual(len(events), 2)
        self.assertEqual(len(dedupe_events(events)), 1)

    def test_loader_accepts_json_array_files(self) -> None:
        record = {
            "id": "array_window_001",
            "messages": [
                {"sender": "me", "message": "I said no."},
                {"sender": "them", "message": "Come on, prove you trust me."},
            ],
            "labels": {
                "love_bombing": 0,
                "secrecy": 0,
                "isolation": 0,
                "boundary_pressure": 1,
                "sexual_pressure": 0,
                "threat_blackmail": 0,
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "windows.json"
            path.write_text(json.dumps([record]), encoding="utf-8")

            raw_records = load_jsonl(path)
            windows = load_training_windows(path)

        self.assertEqual(len(raw_records), 1)
        self.assertEqual(len(windows), 1)
        self.assertEqual(windows[0].id, "array_window_001")

    def test_synthetic_generator_creates_long_balanced_windows(self) -> None:
        records = generate_dataset(per_group=2, min_messages=20, max_messages=50, seed=7)
        lengths = [len(record["messages"]) for record in records]
        contexts = {record["conversation_context"] for record in records}

        self.assertEqual(len(records), 16)
        self.assertGreaterEqual(min(lengths), 20)
        self.assertLessEqual(max(lengths), 50)
        self.assertEqual(contexts, {"from_scratch", "existing_conversation"})
        self.assertTrue(all(record["window_message_count"] == len(record["messages"]) for record in records))

    def test_split_records_keeps_all_records(self) -> None:
        records = generate_dataset(per_group=3, min_messages=20, max_messages=25, seed=9)
        splits = split_records(records, train_ratio=0.70, eval_ratio=0.15, test_ratio=0.15, seed=1)

        total = sum(len(split) for split in splits.values())

        self.assertEqual(total, len(records))
        self.assertTrue(all(splits[name] for name in ("train", "eval", "test")))

    def test_evaluation_metrics_for_perfect_predictions(self) -> None:
        windows = load_training_windows(SAMPLES / "training_windows.jsonl")
        predictions = [window.labels for window in windows]

        metrics = compute_metrics(windows, predictions, threshold=0.5)

        self.assertEqual(metrics["micro_f1"], 1.0)
        self.assertEqual(metrics["exact_match"], 1.0)
        self.assertEqual(metrics["per_label"]["boundary_pressure"]["f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
