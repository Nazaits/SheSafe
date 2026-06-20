# SheSafe

SheSafe is a hackathon prototype for early risk detection in harmful chat
interactions. The product idea is a friendly cat-like companion that watches a
recent stream of messages, stores them locally, and gently alerts the user when
the conversation shows signs of coercion, threats, stalking, isolation, or
boundary pressure.

This repo contains both:

- A native Android prototype in `app/`.
- A Python backend prototype in `app.py` for quick command-line testing.

## Prototype Features

- Ingest one message at a time from the command line.
- Ingest a demo chat from a text file.
- Store every new message immediately in `data/messages.txt`.
- Store structured events in `data/messages.jsonl`.
- Deduplicate repeated messages with hashes.
- Keep a rolling buffer of the last 50 messages for analysis.
- Score risk with explainable safety signals.
- Generate a gentle companion response for the user.

## Quick Start

### Android App

Open this folder in Android Studio:

```text
C:\Users\HP01\Desktop\sheSafe\SheSafe
```

Then:

1. Let Android Studio sync Gradle.
2. Connect an Android phone with USB debugging enabled.
3. Press Run.
4. In the app, tap `Run Risky Demo Chat` to show the cat companion risk alert.
5. Tap `Open Accessibility Settings` and enable `SheSafe visible chat reader`.
6. Tap `Open Notification Access Settings` and enable `SheSafe notification reader`.
7. Close the SheSafe screen and open WhatsApp, Instagram, Telegram, or Viber.

The main SheSafe screen is only for setup and manual testing. The intended
phone behavior is silent: Android services monitor supported chat apps in the
background, and a small reacting cat overlay appears only while a supported chat
app is on screen. Incoming notification previews are also stored silently when
notification access is enabled.

### Python Prototype

```powershell
cd C:\Users\HP01\Desktop\sheSafe\SheSafe
python app.py --sender "Alex" --app "WhatsApp" --message "Who are you with?"
```

Run the included demo:

```powershell
python app.py --sender "Alex" --app "WhatsApp" --file samples\risky_chat.txt --show-buffer
```

Interactive mode:

```powershell
python app.py --sender "Alex" --app "Demo"
```

## Message Event Shape

Both prototypes use this message shape:

```json
{
  "sender": "Alex",
  "text": "Who are you with?",
  "source_app": "WhatsApp",
  "timestamp": "2026-06-20T17:30:00Z"
}
```

## Android Integration Notes

The Android prototype includes:

- `MainActivity` for setup, dashboard refresh, risk incidents, and captured logs.
- `SheSafeAccessibilityService` for the tiny reacting pet overlay and temporary
  on-screen risk checks. It does not persist generic Accessibility text because
  sender/message mapping is unreliable without an app-specific parser.
- `SheSafeNotificationListenerService` currently ignores notification previews.
  Risk is intentionally evaluated only after the user opens a chat.
- `MessageStore` for local `messages.txt` and `messages.jsonl` storage.
- `RiskAnalyzer` for explainable risk scoring.

Accessibility output is noisy. For a real product, each target app needs its own
parser. For the hackathon prototype, this implementation captures visible text,
deduplicates it, and runs the same risk scoring pipeline.

## Safety Notes

This is not a replacement for emergency services or professional support. The
prototype should be presented as an awareness and early warning tool. Chat
analysis should be opt-in, transparent, and privacy-preserving.
