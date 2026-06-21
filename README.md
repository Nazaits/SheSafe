# SheSafe

SheSafe is a companion-style mobile app prototype for early risk detection in
harmful chat interactions. The product idea is a friendly cat-like assistant
that reviews the user's own conversations, detects pressure patterns, and
surfaces gentle warnings before situations escalate.

This repository currently contains:

- A native Android prototype in `app/`.
- A lightweight Python command-line prototype in `app.py` and `shesafe/`.
- A Python AI pipeline in `src/shesafe_ai/` for data formatting, training,
  inference, evaluation, and companion-friendly alerts.

## Risk Signals

The AI pipeline predicts multi-label risk categories from recent chat windows:

- `love_bombing`
- `secrecy`
- `isolation`
- `boundary_pressure`
- `sexual_pressure`
- `threat_blackmail`

The Android and lightweight Python prototypes also include explainable rule
signals for threats, control, isolation, coercion, sexual pressure, aggression,
and stalking.

## Android Prototype

Open this folder in Android Studio, let Gradle sync, connect a phone with USB
debugging enabled, and press Run.

The main SheSafe screen is for setup and manual testing. The intended phone
behavior is silent: Android services monitor supported chat apps in the
background, and a small reacting cat overlay appears only while a supported chat
app is on screen.

## Python Prototype

Run a single message through the command-line prototype:

```powershell
python app.py --sender "Alex" --app "WhatsApp" --message "Who are you with?"
```

Run the included demo:

```powershell
python app.py --sender "Alex" --app "WhatsApp" --file samples\risky_chat.txt --show-buffer
```

## AI Setup

Use a virtual environment before installing ML dependencies. If your local
Python install has package issues, use Python 3.11 or 3.12 for the model stack.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

Install the full ML stack when you are ready to train or run a fine-tuned model:

```powershell
python -m pip install -r requirements.txt
```

For training, use a CUDA-enabled PyTorch install. The training command refuses
CPU training by default.

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')"
```

## Data Format

Training data is JSONL or a JSON array, one chat window per record:

```json
{"id":"example_001","messages":[{"sender":"me","message":"I said no."},{"sender":"them","message":"Come on, prove you trust me."}],"labels":{"love_bombing":0,"secrecy":0,"isolation":0,"boundary_pressure":1,"sexual_pressure":0,"threat_blackmail":0}}
```

Raw user conversations should stay local and must not be committed. The
`data/raw/`, `data/private/`, `models/`, and `runs/` paths are ignored by git.

See [data/README.md](data/README.md) for the dataset layout.

## Train

Create private train/validation/test splits:

```powershell
$env:PYTHONPATH='src'
python scripts/split_dataset.py
```

Start with XLM-R as the first multilingual baseline:

```powershell
python -c "import torch; assert torch.cuda.is_available(), 'CUDA is required for training'"
python -m shesafe_ai.training `
  --train data/private/splits/train.json `
  --eval data/private/splits/eval.json `
  --model-name FacebookAI/xlm-roberta-base `
  --output-dir models/risk-detector-xlm-r-v0 `
  --epochs 3 `
  --batch-size 2 `
  --truncation-side left
```

For Serbian and mixed Serbian-English data, good first model candidates are:

- `FacebookAI/xlm-roberta-base` for a robust multilingual baseline
- `classla/bcms-bertic` for Bosnian/Croatian/Montenegrin/Serbian-focused text

## Evaluate

Evaluate on the held-out test split:

```powershell
python -m shesafe_ai.evaluate `
  --model-dir models/risk-detector-xlm-r-v0 `
  --test data/private/splits/test.json `
  --predictions-out runs/xlm-r-v0-test-predictions.json
```

## Predict

After a model is fine-tuned:

```powershell
python -m shesafe_ai.predict `
  --model-dir models/risk-detector-xlm-r-v0 `
  --input data/samples/conversation_events.jsonl `
  --username marko_92 `
  --truncation-side left
```

For the demo baseline:

```powershell
python -m shesafe_ai.predict `
  --heuristic `
  --input data/samples/conversation_events.jsonl `
  --username marko_92
```

## Verify

The lightweight checks do not require installing the ML stack:

```powershell
$env:PYTHONPATH='src'
python -m unittest discover -s tests
```

## Safety Notes

This is not a replacement for emergency services or professional support. The
prototype should be presented as an awareness and early warning tool. Chat
analysis should be opt-in, transparent, and privacy-preserving.
