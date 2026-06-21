# SheSafe

SheSafe is a companion-style mobile app prototype for early risk detection in
harmful chat interactions. The product idea is a friendly cat-like assistant
that reviews the user's own conversations, detects pressure patterns, and
surfaces gentle warnings before situations escalate.

## Repository Layout

```text
android/   Native Android prototype and Gradle project.
python/    Python CLI prototype plus AI data, training, and inference pipeline.
```

The project is intentionally split this way so mobile app work and model/data
experiments can evolve without crowding each other.

## Android Prototype

Open `android/` in Android Studio, let Gradle sync, connect a phone with USB
debugging enabled, and press Run.

The Android prototype includes setup screens, a small reacting cat overlay,
local message storage, supported-app monitoring, and explainable risk scoring.
The intended phone behavior is quiet until the app detects pressure patterns in
a supported chat context.

## Python Workspace

Go to `python/` for the local command-line prototype, sample data, tests, and
AI model pipeline.

```powershell
cd python
python -m pip install -e .
```

Run the lightweight CLI prototype:

```powershell
python app.py --sender "Alex" --app "WhatsApp" --file data\samples\risky_chat.txt --show-buffer
```

Run the tests:

```powershell
$env:PYTHONPATH='src'
python -m unittest discover -s tests
```

See [python/README.md](python/README.md) for Python setup and
[python/data/README.md](python/data/README.md) for dataset formats.

## Risk Signals

The AI pipeline predicts multi-label risk categories from recent chat windows:

- `love_bombing`
- `secrecy`
- `isolation`
- `boundary_pressure`
- `sexual_pressure`
- `threat_blackmail`

The prototype surfaces companion copy gently and non-threateningly, with the
goal of helping the user notice coercion, secrecy, isolation, threats, or
boundary pressure without making the assistant feel alarming.

## Safety Notes

This is not a replacement for emergency services or professional support. The
prototype should be presented as an awareness and early warning tool. Chat
analysis should be opt-in, transparent, and privacy-preserving.
