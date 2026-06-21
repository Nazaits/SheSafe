# SheSafe

SheSafe is an early risk detection companion for harmful chat interactions.
The long-term product is a mobile app with a friendly cat-like assistant that
reviews the user's own conversations, detects pressure patterns, and surfaces
gentle warnings before situations escalate.

This branch starts the AI implementation: data formatting, training, inference,
and alerting.

## AI Scope

The first model predicts multi-label risk categories from a recent chat window:

- `love_bombing`
- `secrecy`
- `isolation`
- `boundary_pressure`
- `sexual_pressure`
- `threat_blackmail`

The input is the latest 20-40 messages from both sides of a conversation,
formatted as:

```text
[ME] necu da saljem slike
[THEM] ma daj, ako mi verujes posalji
[ME] rekla sam ne
[THEM] nemoj da si dete, samo jednu
```

The model output is a probability for each category. The app then converts
those probabilities into a companion warning only when thresholds are crossed.

## Setup

Use a virtual environment before installing ML dependencies. If your local
Python install has package issues, use Python 3.11 or 3.12 for the model stack.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

Install the full ML stack when you are ready to train or run a fine-tuned model.
For training, use a CUDA-enabled PyTorch install. The project training command
refuses CPU training by default.

```powershell
python -m pip install -r requirements.txt
```

Verify GPU availability before training:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')"
```

If that prints `False`, do not train. Install the CUDA build from the official
PyTorch selector: https://pytorch.org/get-started/locally/

## Data Format

Training data is JSONL, one chat window per line:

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

The model is downloaded automatically by Hugging Face Transformers the first
time training runs.

## Evaluate

Evaluate on the held-out test split:

```powershell
python -m shesafe_ai.evaluate `
  --model-dir models/risk-detector-xlm-r-v0 `
  --test data/private/splits/test.json `
  --predictions-out runs/xlm-r-v0-test-predictions.json
```

Then train the Serbian-focused follow-up:

```powershell
python -c "import torch; assert torch.cuda.is_available(), 'CUDA is required for training'"
python -m shesafe_ai.training `
  --train data/private/splits/train.json `
  --eval data/private/splits/eval.json `
  --model-name classla/bcms-bertic `
  --output-dir models/risk-detector-bertic-v0 `
  --epochs 3 `
  --batch-size 2 `
  --truncation-side left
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

## Verify

The lightweight checks do not require installing the ML stack:

```powershell
python -m unittest discover -s tests
```
