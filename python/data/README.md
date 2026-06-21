# SheSafe Data

Do not commit real user conversations.

Recommended local layout:

```text
data/
  samples/       Safe toy examples for tests and demos.
  local/         Local CLI prototype message logs. Ignored by git.
  raw/           Private exported or collected messages. Ignored by git.
  private/       Any sensitive hand-labeled data. Ignored by git.
  processed/     Generated train/validation splits. Ignored by git.
```

## Raw Conversation Event Format

For live/mobile ingestion, each message can start in a minimal event format:

```json
{"username":"marko_92","sender":"them","message":"nemoj nikome da kazes","timestamp":"2026-06-20T18:00:00Z","source":"instagram"}
```

Required fields:

- `username`: conversation identifier or other participant handle
- `sender`: `me` or `them`
- `message`: message text

Optional fields:

- `timestamp`
- `source`
- `message_id`

## Training Window Format

The model trains on windows, not single messages:

```json
{"id":"window_001","messages":[{"sender":"me","message":"No."},{"sender":"them","message":"If you trust me, send it."}],"labels":{"love_bombing":0,"secrecy":0,"isolation":0,"boundary_pressure":1,"sexual_pressure":1,"threat_blackmail":0}}
```

Labels may be `0`/`1` or probabilities between `0.0` and `1.0`.

The loader accepts either classic JSONL records or one JSON array of records.
The private synthetic dataset is stored as a JSON array so it can be opened with
normal JSON formatters.

## Window and Token Strategy

Real conversations can run for hundreds or thousands of messages. BERT-like
encoder models usually accept about 512 subword tokens at once, so the first
training strategy is not "feed the whole relationship into BERT." Instead:

- store full raw conversations separately when available
- train on 20-50 message windows
- include both `from_scratch` windows and `existing_conversation` windows
- use sliding windows over long chats at inference time
- aggregate risk over recent windows so slow escalation is still visible
- default to left truncation for model inputs, preserving the latest messages
  when a 20-50 message window still exceeds the model token limit

The synthetic records include metadata such as `source_conversation_message_count`,
`window_start_index`, `window_message_count`, `conversation_context`, `language`,
and `register`. The current trainer only reads `messages` and `labels`, but the
metadata is useful for analysis and future splitting.

## Agent-Authored Packs

More natural synthetic examples can be kept as JSON arrays under:

```text
data/private/agent_packs/
```

Each pack should use the same training-window schema. Merge packs into the
private training file with:

```powershell
cd python
$env:PYTHONPATH='src'
python scripts/combine_agent_packs.py
```

The combiner keeps a subset of the procedural baseline and appends the
agent-authored conversations after validating every record.

By default, the combiner keeps only 24 procedural records. Use this for a fully
agent-authored private dataset:

```powershell
cd python
$env:PYTHONPATH='src'
python scripts/combine_agent_packs.py --procedural-count 0
```

## Splits

Create train/validation/test splits with:

```powershell
cd python
$env:PYTHONPATH='src'
python scripts/split_dataset.py
```

The default split is 70% train, 15% validation, and 15% test. Files are written
to `data/private/splits/`, which is ignored by git.

## Synthetic Starter Dataset

Generate the first local synthetic dataset with:

```powershell
cd python
$env:PYTHONPATH='src'
python scripts/generate_synthetic_dataset.py
```

This creates `data/private/training_windows_v0.jsonl`, which is ignored by git.
By default it generates 240 records with 20-50 messages per window.
