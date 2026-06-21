# SheSafe Python Workspace

This folder contains the local Python tooling for SheSafe:

- `app.py`: standard-library CLI prototype for ingesting messages and showing a
  friendly companion response.
- `src/shesafe/`: reusable code for the lightweight CLI prototype.
- `src/shesafe_ai/`: AI data, model, prediction, evaluation, and alert helpers.
- `scripts/`: dataset generation, merge, and split utilities.
- `data/`: safe sample fixtures plus ignored local/private data.
- `tests/`: lightweight unit tests.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

Install the optional ML stack only when training or running a fine-tuned model:

```powershell
python -m pip install -r requirements.txt
```

## CLI Prototype

```powershell
python app.py --sender "Alex" --app "WhatsApp" --message "Who are you with?"
python app.py --sender "Alex" --app "WhatsApp" --file data\samples\risky_chat.txt --show-buffer
```

Local CLI logs are written to `data/local/`, which is ignored by git.

## Verify

```powershell
$env:PYTHONPATH='src'
python -m unittest discover -s tests
```
