# Feeding the on-device model

SheSafe captures Instagram DMs and stores each contact's conversation, in chronological order, as
a per-contact JSONL file. This document is for the team building the **on-device grooming-risk
model**: it describes how to read that data. SheSafe does **not** run the model — it only provides
the data and a "new messages" signal.

## Read API — `ConversationFeed`

Everything you need is on `com.nazaits.shesafe.ConversationFeed` (runs in-process, in this app):

```java
ConversationFeed feed = new ConversationFeed(context);

for (String contact : feed.contacts()) {
    // Model-ready string: "[THEM] ...\n[ME] ..." — oldest first, newest last.
    String modelInput = feed.formatWindow(contact);        // latest 40 messages (default)
    // or feed.formatWindow(contact, 60) for a bigger window.

    float[] scores = yourModel.score(modelInput);          // your code
}
```

- `List<String> contacts()` — display names of every contact with an archive.
- `List<ContactArchive.Line> window(contact [, maxMessages])` — the latest N messages as
  `{sender, message}`, oldest→newest. `sender` is `"me"` (protected user) or `"them"` (contact).
- `String formatWindow(contact [, maxMessages])` — the same window rendered as `[ME]/[THEM]` lines.

### Train/serve parity

`formatWindow()` produces **byte-for-byte** the same string as the training pipeline's
`windows.format_chat_window` (`python/src/shesafe_ai/windows.py`), and the window is the last N
messages just like `windows.latest_window`. Feed its output straight into your tokenizer — no
reformatting needed.

## When to run — update broadcast

Whenever a contact's archive gains new messages, SheSafe sends an explicit in-app broadcast:

```java
IntentFilter filter = new IntentFilter(ConversationFeed.ACTION_CONVERSATION_UPDATED);
registerReceiver(new BroadcastReceiver() {
    @Override public void onReceive(Context c, Intent i) {
        String contact = i.getStringExtra(ConversationFeed.EXTRA_USERNAME);
        String modelInput = new ConversationFeed(c).formatWindow(contact);
        // score and surface the result
    }
}, filter, Context.RECEIVER_NOT_EXPORTED);
```

- Action: `ConversationFeed.ACTION_CONVERSATION_UPDATED` (`"com.nazaits.shesafe.CONVERSATION_UPDATED"`)
- Extra: `ConversationFeed.EXTRA_USERNAME` — the contact whose conversation changed.

The broadcast is scoped to this app (`setPackage`), so it is not visible to other apps.

## Raw files (if you prefer reading disk directly)

- Location: `context.getFilesDir()/contacts/instagram__<slug>_<hash>.jsonl` (app-private).
- One JSON object per line, oldest first, newest last:
  ```json
  {"username":"goxi_figures","sender":"them","message":"Aj mi posalji sliku","timestamp":"...","source":"instagram","message_id":"..."}
  ```
- `sender`: `"me"` or `"them"`. `timestamp` is capture time (metadata only) — **order comes from
  line position, not timestamp**. `message_id` is a stable per-message hash.

Prefer the `ConversationFeed` API over parsing files, so storage details can change without
breaking you.

## Not included (by design)

Model export/quantization, the tokenizer, and inference are the model team's responsibility.
SheSafe currently covers **Instagram only**; other messengers will be added once this is stable.
