# SheSafe MVP — AI Decision Document

**Date:** 2026-07-18 · **Author:** tech-lead synthesizer (merge of 3 repo audits + 4 research surveys)
**Scope:** on-device multi-label coercion-risk classifier over sliding DM windows, code-switched Serbian(Latin, no diacritics)/English, trained on a GTX 1060 Max-Q 6GB, deployed int8 on mid-range Android.

---

## 1. Current state

### What exists
- **Python pipeline** (`python/src/shesafe_ai/`): real, working v0 code — schema/loader (`schema.py`), window formatting (`windows.py`), training loop (`training.py`), inference (`modeling.py`, `predict.py`), metrics (`evaluate.py`), alert thresholds (`alerts.py`), keyword baseline (`heuristics.py`), plus `python/scripts/{generate_synthetic_dataset,combine_agent_packs,split_dataset}.py` and 8 unit tests.
- **A trained checkpoint** at `models/risk-detector-xlm-r-v0`: fp32 XLM-R-base, **1.1 GB** — ~22x over the on-device budget, no export path. Keep only as an offline sanity baseline; it will never ship.
- **Data** (`python/data/private/`): 228 windows total — **204 high-quality agent-pack scenarios** (`agent_packs/`, realistic code-switched DM register, ~1/3 sr-Latn / 1/3 en / 1/3 mixed, 98.5% unique messages, deliberate hard negatives in the safe packs) + 24 templated procedural records (junk).
- **Android `:app`** (`android/app/`, Java, zero external deps): Accessibility screen-scraping of WhatsApp/Instagram/Telegram/Viber (`SheSafeAccessibilityService.java`), storage (`MessageStore.java`), English-only regex scorer (`RiskAnalyzer.java`), overlay cat (`PetOverlayController.java`), dashboard (`MainActivity.java`).
- **Android `:demo`** (untracked): scripted hackathon demo whose `DemoPhraseDetector.java` has the repo's only Serbian trigger phrases (5 of 6 categories, NFD diacritic normalization) and a much nicer animated companion (`DemoCompanionView.java`) — harvest both into `:app`.

### What's reusable
- The 6-category schema, soft-label-capable loader (`schema.py:104-121` accepts floats in [0,1]), BCE multi-label training skeleton, alert copy, and eval-metric bones.
- The **204 agent-pack scenarios** — as a frozen gold eval seed set and as few-shot style exemplars for LLM generation (not bulk training data).
- The Android **`RiskAnalyzer.assess(List<MessageEvent>) → RiskAssessment`** choke point — the single integration point already called from `SheSafeAccessibilityService` (lines 96, 186, 193) and `MainActivity.strongestAssessment()`.
- `:demo`'s Serbian phrase lists + `normalize()` (NFD strip, đ→dj) and companion view.

### Key gaps (blocking)
1. **No mobile export path at all** — zero ONNX/TFLite/quantization code; base model (XLM-R 278M) is fundamentally incompatible with the ~50 MB budget.
2. **No LLM data tooling** — generator is deterministic templates (3 sequences/category, fabricated `language` metadata at `generate_synthetic_dataset.py:142`, train/test template leakage); no relabeling pipeline for real corpora.
3. **No sliding windows** — inference is one last-40-messages window (`windows.py:18-31`); no stride, no aggregation, no persistence rule; training windows are authored whole.
4. **Android can't feed a model**: only messages scoring ≥15 on the regex heuristic are persisted (`SheSafeAccessibilityService.java:96-99`), sender is hardcoded to `"Open chat risk"` (line 89), storage is global not per-conversation, and everything runs on the accessibility main thread.
5. **Bugs to fix**: `normalize_sender` crashes on real contact names (`schema.py:70-76`); `alerts.py:53` ignores custom thresholds for level assignment; `combine_agent_packs.py` default output overwrites its default input; whole-corpus static padding in `training.py:198-203`; **`PublicLogExporter.java` writes captured intimate messages in plaintext to public Downloads — delete immediately**; Gradle wrapper 9.3.0 vs AGP 8.7.3 is an unvalidated combo (pin Gradle 8.9-8.11).
6. **Label-quality debt**: boundary_pressure stamped on 157/228 windows (three v2 packs set it on every scenario); `mixed_escalation_001..010` carry all six labels = 1; only 37 safe windows (16%) vs a >95%-safe real-world stream.

---

## 2. Base model decision

### Primary: `jhu-clsp/mmBERT-small` (MIT), vocab-trimmed 256k → 32k **before** fine-tuning
- 140M params = 42M non-embedding (22 layers, H=384, RoPE, ModernBERT arch) + 98M embedding (Gemma-2 tokenizer, 256k vocab). Serbian (srp, both scripts), Croatian, Bosnian explicitly in training data; best small-model quality on both multilingual and English benchmarks (XNLI 73.6, XTREME 68.6, GLUE 84.7) — strong English matters for code-switching.
- **Size math:** trim to 32,768 tokens → 42M + 32,768×384 ≈ 12.6M = **~54.6M params → ~54-56 MB dynamic-int8 ONNX** (+1-2 MB tokenizer). Contingency trims: 24k → ~51 MB; 16k → ~47 MB. The ~50 MB budget was stated as "ideally under" — accept ~55 MB for v1, retrim to 24k only if product demands a hard cap.
- **VRAM:** ~3.4 GB at seq256/batch16 fp32 AdamW — fits the 6 GB GTX 1060 comfortably.
- **Mitigations:** pin `transformers>=4.49` + `attn_implementation="sdpa"` (no FlashAttention on Pascal); `optimum>=1.24` for export; **dynamic int8 only** (static quantization reportedly collapses ModernBERT); no `--optimize` graph fusion.

### Fallback: `microsoft/Multilingual-MiniLM-L12-H384`, trimmed to ~35k
- 21M transformer + 13.4M trimmed embedding ≈ **~35M params → ~35 MB int8**. Plain-BERT graph = the most battle-tested ONNX mobile path; SentencePiece-unigram trimming fully supported by vocabtrimmer/TextPruner. ~1.5 XTREME / ~6 GLUE points behind mmBERT-small. Load tokenizer explicitly as `XLMRobertaTokenizer` (AutoTokenizer fails on this checkpoint). Swap is one line in the training script.
- **Trigger for fallback:** the day-1 end-to-end smoke test (export→quantize→tokenize-parity→Android inference on an untrained trimmed mmBERT-small) fails or drags past ~3 days of debugging, or trimmed-Gemma-2 tokenizer fertility on 1k real code-switched messages is materially worse than trimmed XLM-R's.

### Teacher/annotator (server-side only): `classla/bcms-bertic`
Best BCS competence (8.4B words) but ~110 MB int8 with zero trim headroom and unproven on English code-switching — use as a second annotator/agreement filter in the labeling pipeline, never on device.

**Rejected:** xlm-roberta-base (~112 MB trimmed; doesn't fit 6 GB untrimmed), mdeberta-v3-base (no small variant exists; doesn't fit), distilbert-base-multilingual (worst accuracy/byte, ~70 MB trimmed), EuroBERT-210m (no Serbian), CroSloEngual BERT (~124 MB).

**Trimming rules:** trim the pretrained model before fine-tuning; keep all special tokens; vocab a multiple of 64; mine token frequencies from ~200k in-domain texts (agent packs + synthetic corpus + ReLDI-sr tweets + English chat), not Wikipedia; keep both diacritized and stripped variants in the frequency corpus. Escape hatch if BPE surgery misbehaves: full tokenizer + 250k-entry int32 old-id→new-row remap table (~1 MB) in the app.

---

## 3. Data plan

### 3.1 Real datasets — obtain in this order
1. **MentalManip** — https://huggingface.co/datasets/audreyeleven/MentalManip (zero friction, today). 4,000 multi-turn manipulation-annotated dialogues → LLM-relabel into our categories (boundary_pressure, threat_blackmail, love_bombing coverage).
2. **PAN12 Sexual Predator Identification** — https://zenodo.org/records/3713280 (+ test sibling record; ~91 MB train, currently open — if it flips to request mode, apply immediately). Role: **negatives = in-domain chat safe windows at scale; positives = escalation-trajectory and phrasing seeds for synthesis + the eval protocol**, not bulk verbatim training text (dated 2000s register, 1,430-vs-121-turn length confound).
3. **UCL 6-class psychological-abuse Reddit set** — UCL RDR DOI 10.5522/04/31587925.v1 (browser download; scripted fetch is bot-blocked). Near-1:1 taxonomy match. Use to calibrate LLM-annotator prompts against expert labels and mine authentic coercion phrasing — do not train the window classifier on it.
4. **DailyDialog + EmpatheticDialogues** — HF (`li2017dailydialog/daily_dialog`, `facebook/empathetic_dialogues`). Safe negatives; EmpatheticDialogues doubles as hard negatives (emotionally intense but benign — critical for love_bombing FP control). Translate/adapt a slice into noised code-switched register.
5. **FRENK-hate-hr** — https://huggingface.co/datasets/classla/FRENK-hate-hr (CLARIN ACA NC license). Hard-negative toxicity vocabulary / optional aux head only — **never relabeled into coercion categories** (wrong genre).
6. **ChatCoder2** — chatcoder.com is dead; email matthias.vogt@campus.tu-berlin.de (eSPD) and/or April Kontostathis (Ursinus). Then reconstruct **PANC** with the MIT scripts at https://gitlab.com/early-sexual-predator-detection/eSPD-datasets and adopt its segment-based early-detection eval protocol.
7. **ReLDI-NormTagNER-sr 3.0** — CLARIN.SI handle 11356/1794 (supersedes 2.1) — raw↔normalized pairs to build the noising dictionary; **OpenSubtitles-sr** — http://opus.nlpl.eu/OpenSubtitles-v2018.php — bulk colloquial Serbian for negatives and style grounding. Optional: Schrading Reddit abuse set (https://nicschrading.com/data/); contact AbCoSER + arXiv 2506.09992 authors for Serbian eval data.

### 3.2 Relabeling pipeline (new code: `scripts/relabel_llm.py`)
- Frontier instruct LLM annotator with a written guideline doc per category (definitions, positive/negative exemplars from agent packs, edge-case adjudication rules). **Calibrate the prompt against the UCL expert labels first**; require per-message (turn-level) tags + window-level soft scores.
- Dual-annotator agreement filter: frontier LLM + BERTić fine-tuned on the first synthetic batch (Serbian side) / the LLM run twice at different temperatures (English side). Disagreements → human adjudication queue. Budget for ~50% of model "errors" being label errors (Besedo) — guideline quality dominates.

### 3.3 Synthetic generation spec (new code: `scripts/generate_llm_dataset.py`; replaces the template generator)
- **Generator:** frontier instruct LLM (YugoGPT base is unusable for controlled generation). Persona cards (age, relationship stage, code-switch ratio, topic) × scenario scripts driven by O'Connell grooming stages and MentalManip technique definitions; risky arcs escalate over multi-day timestamps (love_bombing → isolation → secrecy sequences).
- **Long-arc conversations (time-series requirement, added 2026-07-18):** a dedicated slice (~15-20% of conversations) spans weeks-to-months of simulated timestamps — slow-burn escalation where **no single window exceeds mild intensity** but the trajectory is unmistakable (sustained 0.25-0.4 soft scores, stage transitions across weeks) — paired with equally long *healthy* relationships (sustained affection, boundaries respected, consensual intimacy) as hard negatives, so temporal aggregation cannot learn "long + affectionate = predator". Time gaps rendered as explicit markers in window text (`[pauza 3 dana]`, see §9.3).
- **Turn-level labels at generation time**: each message tagged with category + stage; window labels derived by aggregation as **soft floats** (e.g., fraction/recency-weight of risky turns) — the schema and loss already support this.
- **Code-switching scripted explicitly** per the anglicism literature: adapted loanwords (lajkovati, hejtuje), unadapted island insertions ("bukvalno si my favorite person"), full-sentence alternation, English + Serbian acronyms (btw/omg/brt/nzm/msm/dns). Target 1/3 sr-Latn / 1/3 en / 1/3 mixed, with the tag **verified by a language detector on the text**, never assigned round-robin.
- **Noising post-process** (LLMs emit clean standard Serbian): strip diacritics everywhere, keep ~20-30% diacritized as augmentation; inject slang/typos/vowel drops from a dictionary mined from ReLDI raw↔normalized pairs + Vukajlija; dedupe punctuation.
- **Hard negatives as first-class generation targets** (~50% of the safe pool): consensual flirting and sexting, jokes/dark humor ("ubicu te" banter), heated-but-fair arguments, generic rudeness without coercion, intense-but-healthy affection, boundaries stated *and respected* (extend the `safe_normal_v2` pattern), emotional-support conversations.
- **Confound control:** same personas, lengths, and topics across positive and negative classes — risk must differ by behavior, not surface statistics (PANC's length confound is the cautionary tale).

### 3.4 Target size and balance
- **~6,000 conversations (60-200 messages each) → sliding windows (40 msgs, stride 10) → ~24,000 training windows** + eval/test. Mix: ~70% LLM-synthetic, ~20% PAN12-negative-derived safe windows, ~10% relabeled MentalManip/PANC windows (translated/adapted where used for sr).
- **Balance:** ~50% safe (half of those hard negatives), ~12k positive windows spread ≈1.5-2k per category across **7 categories** (monitoring_control added, §6), with realistic co-occurrence; deliberately boost threat_blackmail and monitoring_control (currently rarest). Eval keeps realistic skew instead (§7).
- **Splits:** grouped by source conversation (mandatory — multiple windows per conversation now exist), stratified by language and primary category. Rerun `combine_agent_packs.py --procedural-count 0`; discard the 24 procedural records; relabel `mixed_escalation_*` and the boundary_pressure-stamped v2 packs under the new guidelines; reserve the 204 agent packs for eval/few-shot, not training.

---

## 4. Training plan (GTX 1060 Max-Q, 6 GB)

Upgrades to `python/src/shesafe_ai/training.py`:
- **Precision:** fp32 (Pascal fp16 compute is 1/64 rate — AMP saves memory, not time). `attn_implementation="sdpa"`, `transformers>=4.49`.
- **Seq length 256, truncation_side left** (keeps newest messages); dynamic per-batch padding collator + length-grouped batching (replace the whole-corpus static padding).
- **Batch 16** (grad-accum 8×2 or gradient checkpointing as fallback if a config runs tight).
- **Optimizer:** AdamW lr 3e-5 (small model), linear schedule with 6% warmup, weight decay 0.01, grad clip 1.0, seed 42.
- **Loss:** BCEWithLogits on soft labels with per-category `pos_weight` = min(neg/pos, 4.0).
- **Epochs 3-5**, model selection by **macro PR-AUC** on the grouped eval split (not micro-F1@0.5); per-language eval slices logged every epoch.
- **Expected wall-clock:** ~24k windows / batch 16 ≈ 1,500 steps/epoch; ~6×42M non-emb params×4,096 tokens ≈ 1 TFLOP/step → ~0.5-0.8 s/step on the 1060 Max-Q → **~15-25 min/epoch, ≤2 h per full run including eval; a 4-6 config hyperparameter sweep fits overnight.** VRAM ~3.4 GB (trimmed mmBERT-small) / ~2.5 GB (trimmed MiniLM).
- Also fix: `normalize_sender` (map unknown senders to `them` instead of raising), `alerts._alert_level` threshold override bug, `--epochs` float-ceil surprise.

---

## 5. Deployment pipeline

**Chain:** vocab-trim → fine-tune → `optimum-cli export onnx --task text-classification` → `ORTQuantizer` with `AutoQuantizationConfig.arm64(is_static=False, per_channel=True)` (dynamic weight-only int8, ~4x shrink) → fuse the exact trimmed tokenizer into the graph via `onnxruntime_extensions.gen_processing_models` + `onnx.compose.merge_models` → single **`shesafe_e2e.onnx`** (string in → 7 sigmoid probs out). Export with **dynamic sequence axes; pad to length buckets 64/128/256** (median window is short → median latency well under 100 ms).

**Gate:** automated tokenizer-parity test — 2-5k real code-switched windows through the HF fast tokenizer vs the fused ORT op; assert identical ids. On divergence: keep the same quantized model, swap tokenization to the **HF `tokenizers` Rust crate compiled via cargo-ndk to JNI** (bit-exact `tokenizer.json`). Secondary runtime fallback: ai-edge-torch/LiteRT with PT2E dynamic int8. Avoid: ExecuTorch (encoder-side early-adopter tax), MediaPipe TextClassifier (English-only tooling), NNAPI (deprecated since Android 15 — CPU EP is the plan).

**Android integration (`android/app/`):**
1. Prereqs: pin Gradle wrapper to 8.9-8.11 (AGP 8.7.3); **delete `PublicLogExporter.java`**; remove the score≥15 persistence gate in `SheSafeAccessibilityService.java:96-99` and store full per-conversation context (ring buffer, e.g. last 200 msgs per conversation key) in `MessageStore.java`; implement sender direction (message-bubble layout/alignment heuristics) to replace the hardcoded `"Open chat risk"` sender; drop the SharedPreferences dedup that eats repeated messages (repetition is a coercion signal).
2. Dependencies (first external deps in the module): `com.microsoft.onnxruntime:onnxruntime-android:1.27.0` + `com.microsoft.onnxruntime:onnxruntime-extensions-android:0.13.0`; model in `assets/` with `androidResources { noCompress "onnx" }` (~6-9 MB runtime + ~55 MB model — trivial vs the 200 MB Play limit).
3. New `ModelRiskAnalyzer.java` implementing the existing **`assess(List<MessageEvent>) → RiskAssessment`** contract (extended with per-category probabilities), swapped in at the three call sites (`SheSafeAccessibilityService` lines 96/186/193, `MainActivity.strongestAssessment()`); regex `RiskAnalyzer` retained only as a load-failure fallback. `OrtSession` created once at Application scope with `registerCustomOpLibrary(OrtxPackage.getLibraryPath())`, 2 intra-op threads; inference on a single-thread background executor, debounced to the stride (re-score every ~10 new messages), never on the accessibility main thread.
4. Alerting layer implements the k-of-n persistence rule (§7) per conversation; harvest `:demo`'s `DemoPhraseDetector.normalize()` and `DemoCompanionView` into `:app`.
5. Benchmark on a real Snapdragon 6/7-series device early: expected ~80-250 ms per seq-256 window; anything under ~300 ms is fine for background scoring.

---

## 6. Taxonomy verdict

**Keep the 6 core categories — they map cleanly onto validated frameworks** (love_bombing ≈ relationship-forming/persuasion-seduction; secrecy ≈ O'Connell risk-assessment; isolation ≈ exclusivity; sexual_pressure ≈ sexual stage/digital sexual coercion; threat_blackmail ≈ intimidation/sextortion; boundary_pressure ≈ persistent coercion). Changes:

1. **Add `monitoring_control` as a 7th category now** (location demands, password demands, constant check-ins, who-are-you-with interrogation). It is a pillar of every coercive-control and digital-dating-abuse taxonomy, highly textual and detectable in DMs — and since the entire dataset is being regenerated anyway, adding it now is nearly free while retrofitting later means a full relabel. (Whether the UI surfaces it in MVP is a product call — open question.)
2. **Tighten boundary_pressure**: positive only when there is persistence after an expressed "no"/hesitation/deflection — not a generic "risky" co-flag. Relabel the v2 packs accordingly (currently 157/228 positives, unlearnable as a distinct signal). Guilt-tripping folds into boundary_pressure via guidelines.
3. **Defer gaslighting** to v2 (largest MentalManip cluster but highest FP risk and hardest labeling).
4. **Record a binary auxiliary `platform_move/meetup` flag in data metadata** (high-precision grooming stage: "predji na Snap", meetup/contact requests) — not a model output in MVP, but labeled so v2 can use it.
5. Retire the legacy 7-rule `shesafe.analyzer` taxonomy and level scale; one taxonomy across Python and Android.

---

## 7. Eval & calibration plan

**Metrics** (extend `evaluate.py`): per-category P/R/F1 **and PR-AUC**, macro PR-AUC (model selection), per-language slices (sr_latin/en/mixed, tag verified by detector), category-confusion matrix, and **stream-level metrics**: simulated conversation replay with the persistence rule — alert precision/recall per conversation, median alert latency in messages after the first genuinely risky turn (ERDE-style latency awareness), and % of alerts fired during innocuous stages.

**Eval assets (frozen, never trained on):**
- **Gold set:** the 204 agent-pack scenarios, relabeled under the new guidelines (fix `mixed_escalation`, boundary_pressure policy) + ~400 freshly human-written/curated code-switched windows targeting per-category hard negatives.
- **Realistic stream set:** ~100 held-out full conversations from generator-disjoint prompt seeds/personas at realistic skew (≥90% safe), for persistence-rule and FP-budget measurement.
- **English early-detection benchmark:** PANC segments (once ChatCoder2 arrives) under the eSPD protocol — our only real-coercion ground truth.

**Calibration & thresholds:** per-category temperature scaling on eval logits, then per-category thresholds set to precision floors on the gold set — threat_blackmail ≥0.90, sexual_pressure ≥0.85, others ≥0.80 — and read off recall. Alert policy (replaces the single hardcoded `alerts.py` table): **threat_blackmail alerts on 1 high-confidence or 2-of-last-10 windows; sexual_pressure 2-of-10; love_bombing, isolation, secrecy, boundary_pressure, monitoring_control 3-of-10** (sustained-pattern categories must not fire on one window).

**False-positive budget (SIGNED OFF 2026-07-18 at the looser tier):** on the realistic stream set, **≥95% of purely-safe conversations produce zero alerts** over a full simulated 7-day replay (team lead chose sensitivity over the proposed 98%), and ≤10% of alerts fire during innocuous stages. Report both downsampled and full-imbalance numbers; single-threshold window F1 alone is banned as a headline metric (it lied for eSPD baselines).

---

## 8. Risks, ranked

1. **Synthetic-to-real domain gap.** No real code-switched Serbian coercion data exists anywhere; nearly all positives will be LLM-synthetic. *Mitigate:* ground style in ReLDI-sr/OpenSubtitles/Vukajlija noising, seed phrasing from UCL/PAN12/MentalManip, human-review a sample of every generation batch, and validate on the real-data PANC benchmark (English) as a floor.
2. **Label quality.** Production audits attribute ~50% of "model errors" to annotation errors; our v0 data already shows label bleed. *Mitigate:* written guidelines, LLM+BERTić agreement filtering, human adjudication, UCL-calibrated prompts.
3. **False positives on benign intimacy** (consensual flirting/sexting, affection, dark humor) — the dominant failure mode in all prior art (GPT-4 mislabeled 312/899 MentalManip negatives). *Mitigate:* hard negatives at ~1:1 with positives in training, persistence rule, precision-floor thresholds, FP budget as a release gate.
4. **mmBERT export/quantization path** (no graph fusion support, static-int8 collapse, Gemma-2 BPE trim surgery, Pascal SDPA quirks). *Mitigate:* day-1 end-to-end smoke test on an untrained trimmed model before any data/training investment; MiniLM fallback is a one-line swap.
5. **Android capture pipeline can't currently feed the model** (risky-only storage gate, no sender direction, global store, main-thread scoring) — model quality is irrelevant if inputs are garbage. *Mitigate:* prereq fixes in §5 are on the critical path, parallel to data work; sender-direction heuristics on scraped UIs are genuinely hard and need early spike work.
6. **Leakage recurrence.** v0 metrics were template memorization. *Mitigate:* conversation-grouped splits enforced in `split_dataset.py`, generator-disjoint eval seeds, dedup/near-dup checks in the data QA step.
7. **Privacy/safety hazards in the current app** (plaintext public log export, unbounded storage of intimate messages). *Mitigate:* delete `PublicLogExporter.java` now; encrypted-at-rest storage decision before any beta.
8. **Licensing** — FRENK (CLARIN ACA NC), DailyDialog (CC BY-NC-SA), EmpatheticDialogues (CC BY-NC), PAN12 (research-only) all restrict commercial use. *Mitigate:* keep NC-derived text out of the shipped model's training set or get a licensing ruling (open question).
9. **Size budget miss** (~55 MB vs "ideally under 50"). Low risk: 24k-vocab retrim (~51 MB) and MiniLM (~35 MB) are ready contingencies.
10. **Latency on low-end devices.** Low risk (~80-250 ms envelope), but benchmark on real hardware in week 1; length bucketing is the main lever.

---

## 9. Whole-chat ingestion & conversation risk state (addendum, 2026-07-18)

**Requirement from team lead:** the AI must ingest the *entire* DM history per contact, not just recent messages. A separate engineer is building per-DM local message storage; the AI pipeline consumes its output.

**Architecture (satisfies whole-chat coverage without a long-context model):**
1. **Backfill pass** — on first access to a DM, window the full history (40 msgs, stride 10 — overlapping, every message scored in ~4 contexts) and score all windows in one background batch. Progress is persisted per conversation (last-scored window index) so backfill is resumable.
2. **Incremental mode** — after backfill, re-score every ~10 new messages (debounced to the stride).
3. **Time-gap markers in window text** — time gaps between messages are rendered as explicit tokens in the window (`[pauza 3 dana]`, `[isti dan, 02:14]`) so the encoder reads conversational pacing (obsessive barrages vs. sparse check-ins). Generator emits timestamps; the same formatting is applied at train and inference time (must be identical — parity-tested in `windows.py`).
4. **Per-conversation risk state** (the temporal layer — replaces "last 40 messages" as the alert input). Window outputs are treated as **continuous evidence, not verdicts**; the state integrates them over the entire history since message #1:
   - per-category running max + cumulative fired-window counts (never forgets);
   - per-category slow-decay EWMA (a slow-burn pattern of sustained 0.25-0.4 scores over months accumulates past the alert line; a single odd message decays away);
   - **escalation-arc detector**: full category time-course retained, and a trajectory rule over the documented grooming stage order (love_bombing → isolation/secrecy → sexual_pressure → threat_blackmail) fires a trajectory alert when stages fire *in sequence across weeks*, even if each stage was individually mild — the explicit "from where it started to where it is now" view;
   - the k-of-n persistence rules (§7) read from this state.
5. **v2 learned temporal model:** a tiny GRU (10³-10⁴ params, minutes to train on CPU, trivial on-device) over the *sequence* of (7 window scores + time features: gap lengths, message rate, initiation asymmetry); its hidden state carries whole-chat context in O(1) per new window. Deferred from MVP only because the eval harness must exist first to prove it beats the deterministic state; its training data (long-arc synthetic conversations with turn-level labels, §3.3) is already produced in Phase 2, so no data regeneration is needed.
6. Rationale for not doing a literal whole-history forward pass: no on-device encoder accepts 100k+ tokens; local coercion signals dilute at that length; per-message re-scoring of full history is a battery killer. Sliding windows + persistent temporal aggregation is the eSPD-standard stream approach — conversation-level risk is a time-series problem over window-level text scores.

**Storage contract needed from the DM-storage engineer (draft, to be agreed):**
- One append-only store per conversation, stable `conversation_id` (per contact per app).
- Record fields: `message_id` (stable, unique), `conversation_id`, `sender` (`me`/`them` — direction is mandatory, the model is direction-sensitive), `text`, `timestamp` (epoch ms), `app_source`.
- Ordering by timestamp with stable tie-break; edits/deletes appended as new records, never in-place mutation (window cache invalidation depends on this).
- Read API for the analyzer: "give me messages [i, j) of conversation X" + "count of conversation X" — enough for windowing and resumable backfill.

---

## 10. Phase 1.5 smoke test — MEASURED results (2026-07-18)

Full export chain proven end-to-end with an untrained model (`python/scripts/smoke_test_mobile_export.py` + `android/app/src/androidTest/.../ModelSmokeTest.java`):

| Metric | Predicted (§2) | Measured |
|---|---|---|
| Trimmed params (32k vocab) | ~54.6M | **54.9M** |
| int8 ONNX size | 54–56 MB | **56.4 MB** |
| ONNX export | risky | legacy tracer, first try |
| int8 quantization | may collapse | clean (220.3 → 56.4 MB) |
| Laptop CPU latency (seq256, b1, 2 threads) | — | 240 ms median |
| **Mi 10T (SD865) latency** (same setting) | 80–250 ms hoped | **361 ms median** (354–365) |
| Device model load / session create | — | 647 ms / 1.35 s (one-time) |
| sr-Latn fertility | — | 1.57 tok/word |
| Vocab-trim loss, held-out chat | few % OK | 1.72% (will shrink with the real trim corpus) |
| Device-vs-desktop parity | — | max logit diff 1.64, signs/ordering preserved (untrained-weights noise; strict prob-space gate on the trained model in Phase 4) |

**Implications:** mmBERT-small path CONFIRMED, no fallback needed. 361 ms is the full-256-token worst case; with §5 length bucketing (median window 64–128 tokens) typical background scoring lands ~100–200 ms — acceptable for debounced every-10-messages scoring. Session is created once at app scope.

**Build learnings encoded in the repo:** Gradle pinned 8.11.1; `android.useAndroidX=true`; debug builds use `applicationIdSuffix ".dev"` (ghost `com.nazaits.shesafe` registration with a foreign signature lives in the phone's work profile and blocks the base id); ORT must be `debugImplementation` (instrumentation runs in the app process, which must dlopen the .so); MIUI requires "Install via USB" enabled.

---

## 11. v1 pipeline-proof — SHIPPED TO DEVICE (2026-07-19)

Per team-lead redirect (session limits): pipeline completion prioritized over model quality; data scale-up deferred.

**What shipped:** MiniLM-based `risk-v1` (the §2 fallback — its trigger fired: ort-extensions cannot serialize mmBERT's Gemma-2 BPE, while XLM-R SentencePiece fuses cleanly, ids bit-identical). Trained on 109 length-balanced pilot windows (GTX 1060, torch 2.6+cu118 — newer torch dropped Pascal), best eval macro-AP 0.42. Exported: 35.0 MB int8 ONNX + 5.1 MB tokenizer graph, desktop latency ~90-115 ms. Android: `RiskModel` (two ORT sessions + remap glue), `WindowRenderer` (mirrors Python renderer — MUST stay in sync), `ModelRiskAnalyzer` (extends regex analyzer as fallback), wired at both call sites. **Device-verified on Mi 10T: parity max prob diff 0.0057, e2e 226 ms/full window, app installed with neural analyzer active.**

**Landmines encountered (do not re-step):** transformers 5 does not round-trip slow-tokenizer SPM files through save_pretrained — always load the tokenizer from the hub for export/fixtures; mixing short external dialogues (DD/ED) with long pilot windows teaches the LENGTH CONFOUND (the §3.1 PAN12 warning, reproduced) — external negatives must be windowed to matched lengths; MiniLM needs ~40 epochs/5e-5 at this data scale; MIUI silently reverts "Install via USB"; the connected-test harness uninstalls the app afterward.

**v1 debt (scale-up round):** 3 pilot generators + full QA panel never ran (session cap); real corpora fetched but unused (no relabeling); thresholds uncalibrated placeholders (0.35/0.60/0.85 on max prob); capture pipeline still has the §5 prereq gaps (sender direction, per-conversation store, risky-only persistence gate); conversation risk state (§9) not yet implemented — assess() still scores only the recent buffer; mmBERT-small (better model, +0.06 AP at equal data) returns when its tokenizer ships.

## Appendix A — Headline choices (summary)
- Base model: jhu-clsp/mmBERT-small vocab-trimmed 256k->32k before fine-tuning (~54M params, ~55 MB dynamic-int8); fallback microsoft/Multilingual-MiniLM-L12-H384 trimmed to ~35k (~35 MB); classla/bcms-bertic as server-side teacher/annotator only
- Datasets, in order: MentalManip (HF audreyeleven/MentalManip) -> PAN12 (Zenodo 3713280) -> UCL 6-class psychological-abuse set (DOI 10.5522/04/31587925.v1) -> DailyDialog + EmpatheticDialogues (HF) -> FRENK-hate-hr (HF) -> ChatCoder2 via author email + PANC reconstruction (eSPD GitLab) -> ReLDI-NormTagNER-sr 3.0 + OpenSubtitles-sr
- Deployment runtime: ONNX Runtime Android 1.27.0 + onnxruntime-extensions-android 0.13.x, CPU EP (NNAPI deprecated), dynamic weight-only int8 via ORTQuantizer arm64 per-channel, model shipped in APK assets with noCompress; new ModelRiskAnalyzer behind the existing RiskAnalyzer.assess() contract
- Tokenizer: trim-before-finetune on in-domain chat frequencies; fuse the trimmed tokenizer into the ONNX graph via gen_processing_models (single string-in/logits-out shesafe_e2e.onnx), gated by an ids-parity test on 2-5k code-switched windows; HF tokenizers Rust-JNI fallback
- Window: last 40 messages capped at 256 tokens, stride 10, per-category k-of-n persistence alerting (threat_blackmail 1-2 windows, sexual_pressure 2-of-10, sustained-pattern categories 3-of-10)
- Data plan: ~24k training windows from ~6k conversations (~70% LLM-synthetic code-switched, ~20% PAN12-derived safe, ~10% relabeled MentalManip/PANC); ~50% safe (half hard negatives), ~1.5-2k positives per category across 7 labels (monitoring_control added); turn-level labels aggregated to soft window labels; conversation-grouped language-stratified splits; 204 agent packs frozen as gold eval

## Appendix B — Open questions (RESOLVED with team lead, 2026-07-18)
- Synthetic generation + relabeling engine: **Claude agent workflows in-session** (no external API budget); outputs frozen in git for reproducibility.
- Licensing stance: **research/MVP-only for now** — NC/research datasets may be used freely; a commercial pivot later requires retraining without NC-derived data (accepted debt).
- Taxonomy/UI: **7 categories (monitoring_control added), all surfaced in the UI**; overall "unsafe" score derived from category outputs (max / noisy-OR), no separate binary head.
- False-positive budget: **approved at the looser 95% tier** (see §7) — team lead prioritizes sensitivity for the MVP.
- NEW requirement folded in: whole-chat ingestion via backfill + conversation risk state (§9); per-DM storage contract to be agreed with the storage engineer.

## Appendix C — Conflicts between recon reports and how they were resolved
- Sequence length / window size: prior-art report recommended 40-50 messages at ~512 tokens (and current training.py uses 512); base-models and deployment reports sized VRAM and latency at seq 256. Resolved: 40 messages capped at 256 tokens with stride 10 — chat messages are short so 40 msgs typically fits in 256 tokens, and seq 256 halves latency and VRAM while keeping the prior-art message count and the persistence-rule design.
- Model size vs budget: base-models computes mmBERT-small@32k-vocab at ~54-56 MB int8 (over the ~50 MB 'ideal'), while the deployment report assumed a 30-40 MB model. Resolved: the budget was stated as soft ('ideally under ~50MB'); accept ~55 MB for v1 with ready contingencies (24k-vocab retrim ~51 MB, MiniLM fallback ~35 MB) rather than sacrificing the best accuracy-per-byte model up front.
- PAN12's role: the datasets report ranks it #1 as the training backbone (relabel positives into the 6 categories); the prior-art report warns its positives are dated 2000s chat-room English with a massive length confound (1,430 vs 121 turns). Resolved: obtain it first, but use negatives as in-domain safe windows, positives only as trajectory/phrasing seeds for synthesis and for the PANC early-detection eval protocol — not as bulk verbatim positive training text; fixed-size windowing neutralizes the length confound.
- Taxonomy: project context fixes 6 categories; prior-art strongly recommends adding monitoring_control and possibly guilt_gaslighting. Resolved: add monitoring_control as a 7th label now because the whole dataset is being regenerated anyway (retrofitting later = full relabel); fold guilt-tripping into a tightened boundary_pressure definition; defer gaslighting to v2 (highest FP risk per MentalManip). UI surfacing left to the human lead.
- Turn-level vs window-level modeling: prior-art shows turn-level supervision + alert policy (SCoRL) beats window classification 6x on latency-F1, but the MVP scope, current codebase, and mobile budget are window-level. Resolved: MVP ships the window-level multi-label classifier, but synthetic data is generated with per-message labels aggregated into soft window labels, so a v2 turn-level model needs no data regeneration; the k-of-n persistence rule captures most of the alert-policy benefit now.
- Base model: current code and the only trained checkpoint use FacebookAI/xlm-roberta-base (python audit), which the base-models report rejects (~112 MB trimmed int8, does not fit 6 GB untrimmed). Resolved: replaced by mmBERT-small; the XLM-R v0 checkpoint is retained only as an offline sanity baseline and never ships.
- On-device tokenizer: deployment report prefers the fused ORT-Extensions tokenizer; base-models flags Gemma-2 BPE trim surgery as the risky step and offers a 250k-entry remap-table escape hatch. Resolved: fused tokenizer is primary because it serializes the trimmed tokenizer by construction, gated by a hard ids-parity test; Rust tokenizers-JNI is the drop-in fallback; the remap table is last resort only if BPE trimming itself misbehaves.
- FRENK usage: datasets report says obtain it as an auxiliary toxicity head and BCS hard negatives; prior-art says do not relabel FRENK into coercion categories (public-comment aggression, wrong genre). Resolved: both, consistently — obtain it, restrict use to hard-negative/toxicity vocabulary and optional aux head, never relabel into the 7 coercion categories.
- ReLDI-NormTagNER-sr version: datasets report cites 2.1 (CLARIN handle 11356/1240), prior-art cites 3.0 (~90k tokens, handle 11356/1794). Resolved: use 3.0 (11356/1794) — it supersedes 2.1 and carries the same raw-to-normalized annotations needed for the noising dictionary.

## Appendix D — Sources consulted
- https://zenodo.org/records/3713280
- https://gitlab.com/early-sexual-predator-detection/eSPD-datasets
- https://early-sexual-predator-detection.gitlab.io/
- https://aclanthology.org/2021.acl-long.386/
- https://arxiv.org/html/2503.06627
- https://ceur-ws.org/Vol-1178/CLEF2012wn-PAN-KontostathisEt2012.pdf
- https://en.wikipedia.org/wiki/Perverted-Justice.com
- https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge
- https://huggingface.co/datasets/google/jigsaw_toxicity_pred
- https://scholar.harvard.edu/malmasi/olid
- https://sites.google.com/site/offensevalsharedtask/solid
- https://arxiv.org/abs/2004.14454
- https://arxiv.org/pdf/1508.06257
- https://doi.org/10.1177/08944393261435087
- https://journals.sagepub.com/doi/10.1177/08944393261435087
- https://rdr.ucl.ac.uk/articles/dataset/Expert-Annotated_Reddit_Posts_on_Six_Classes_of_Psychological_Abuse/31587925/1
- https://nicschrading.com/data/
- https://aclanthology.org/D15-1309.pdf
- https://aclanthology.org/2024.acl-long.206/
- https://huggingface.co/datasets/audreyeleven/MentalManip
- https://github.com/audreycs/MentalManip
- https://github.com/Betawolf/scamdiggerprofiles
- https://arxiv.org/html/2512.16280v1
- https://huggingface.co/datasets/BothBosu/Scammer-Conversation
- https://www.clarin.si/repository/xmlui/handle/11356/1433
- https://huggingface.co/datasets/classla/FRENK-hate-hr
- https://drops.dagstuhl.de/entities/document/10.4230/OASIcs.LDK.2021.13
- https://arxiv.org/abs/2506.09992
- https://www.clarin.si/repository/xmlui/handle/11356/1240
- https://vukbatanovic.github.io/SentiComments.SR/
- http://opus.nlpl.eu/OpenSubtitles-v2018.php
- https://github.com/PolyAI-LDN/conversational-datasets/tree/master/opensubtitles
- https://huggingface.co/datasets/facebook/empathetic_dialogues
- https://huggingface.co/jhu-clsp/mmBERT-small
- https://huggingface.co/blog/mmbert
- https://arxiv.org/html/2509.06888v1
- https://huggingface.co/microsoft/Multilingual-MiniLM-L12-H384
- https://github.com/microsoft/unilm/tree/master/minilm
- https://huggingface.co/classla/bcms-bertic
- https://huggingface.co/classla/bcms-bertic/resolve/main/config.json
- https://arxiv.org/abs/2104.09243
- https://huggingface.co/distilbert/distilbert-base-multilingual-cased
- https://huggingface.co/FacebookAI/xlm-roberta-base
- https://huggingface.co/microsoft/mdeberta-v3-base
- https://huggingface.co/EuroBERT/EuroBERT-210m
- https://arxiv.org/abs/2503.05500
- https://github.com/asahi417/lm-vocab-trimmer
- https://arxiv.org/abs/2305.15020
- https://aclanthology.org/2023.findings-emnlp.981/
- https://huggingface.co/blog/lbourdois/introduction-to-trimming
- https://aclanthology.org/2022.acl-demo.4/
- https://github.com/airaria/TextPruner
- https://arxiv.org/abs/2010.05609
- https://github.com/Geotrend-research/smaller-transformers
- https://github.com/huggingface/transformers/issues/35879
- https://github.com/huggingface/optimum/issues/2177
- https://huggingface.co/blog/tugrulkaya/running-large-transformer-models-on-mobile
- https://huggingface.co/EMBEDDIA/crosloengual-bert
- https://arxiv.org/pdf/2006.07890
- https://www.mdpi.com/2076-3417/15/13/7491
- https://arxiv.org/pdf/2103.13309
- https://arxiv.org/pdf/2004.12376
- https://onnxruntime.ai/docs/tutorials/mobile/
- https://mvnrepository.com/artifact/com.microsoft.onnxruntime/onnxruntime-android
- https://central.sonatype.com/artifact/com.microsoft.onnxruntime/onnxruntime-extensions-android
- https://onnxruntime.ai/docs/extensions/
- https://github.com/microsoft/onnxruntime-extensions/blob/main/tutorials/bert_e2e.py
- https://github.com/microsoft/onnxruntime-extensions/issues/164
- https://github.com/microsoft/onnxruntime-extensions/issues/798
- https://huggingface.co/docs/optimum-onnx/en/onnxruntime/usage_guides/quantization
- https://onnxruntime.ai/docs/execution-providers/NNAPI-ExecutionProvider.html
- https://developer.android.com/ndk/guides/neuralnetworks
- https://ai.google.dev/edge/litert/overview
- https://github.com/google-ai-edge/litert-torch
- https://ai.google.dev/edge/litert/conversion/pytorch/overview
- https://medium.com/axinc-ai/quantization-with-ai-edge-torch-1efe17b93cd7
- https://ai.google.dev/edge/litert/android/play_services
- https://ai.google.dev/edge/litert/next/android_kotlin
- https://github.com/pytorch/executorch/releases
- https://docs.pytorch.org/executorch/stable/using-executorch-android.html
- https://central.sonatype.com/artifact/org.pytorch/executorch-android
- https://github.com/meta-pytorch/tokenizers
- https://github.com/pytorch/executorch/issues/13863
- https://swmansion.com/blog/exporting-ai-models-on-android-with-xnnpack-and-executorch-3e70cff51c59/
- https://developers.google.com/edge/mediapipe/solutions/text/text_classifier
- https://developers.google.com/mediapipe/solutions/customization/text_classifier
- https://github.com/huggingface/tokenizers
- https://github.com/shubham0204/Sentence-Embeddings-Android
- https://discuss.huggingface.co/t/on-device-sentence-embeddings-with-all-minilm-l6-v2-in-android/94841
- https://mozilla.github.io/application-services/book/android-faqs.html
- https://arxiv.org/pdf/2004.02984
- https://blog.tensorflow.org/2021/09/faster-quantized-inference-with-xnnpack.html
- https://huggingface.co/blog/tlogandesigns/using-ml-to-flag-fair-housing-violations
- https://aihub.qualcomm.com/mobile/models
- https://developer.android.com/google/play/on-device-ai
- https://developer.android.com/guide/playcore/asset-delivery
- https://support.google.com/googleplay/android-developer/answer/9859372
- https://github.com/microsoft/onnxruntime/issues/27513
- https://www.clarin.si/repository/xmlui/handle/11356/1794
- https://www.clarin.si/repository/xmlui/handle/11356/1462
- https://github.com/clarinsi/redi
- https://aclanthology.org/2018.clib-1.7/
- https://aclanthology.org/L16-1573.pdf
- https://aclanthology.org/2021.bsnlp-1.5/
- https://link.springer.com/article/10.1007/s10579-018-9425-z
- https://www.clarin.si/repository/xmlui/handle/11356/1733
- https://arxiv.org/pdf/2110.15248
- https://arxiv.org/pdf/2308.04255
- https://huggingface.co/gordicaleksa/YugoGPT
- https://en.wikipedia.org/wiki/Vukajlija
- https://gospeakserbian.com/serbian-language-12-must-know-serbian-abbreviations/
- https://www.academia.edu/37974244/ENGLISH_LOANWORDS_IN_THE_INTERNET_COMMUNICATION_IN_SERBIAN
- https://arxiv.org/html/2503.06627v1
- https://ceur-ws.org/Vol-1178/CLEF2012wn-PAN-InchesEt2012.pdf
- https://aclanthology.org/W13-1607.pdf
- https://arxiv.org/html/2405.16584v1
- https://www.sciencedirect.com/science/article/pii/S0950705122011327
- https://medium.com/besedo-engineering/grooming-detection-part-3-a-bert-multiclass-model-experiment-ddbd4ecda3c5
- https://www.journalstudiesanthropology.ro/en/systematic-review-grooming-behavior-in-cases-of-child-sexual-abuse-stages-of-the-process-relation-dynamics-and-prevention/
- https://arxiv.org/pdf/2512.04104
- https://aifs.gov.au/resources/practice-guides/technology-facilitated-coercive-control
- https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10858624/
- https://www.bark.us/blog/advanced-content-monitoring/
- https://www.aura.com/parental-controls
- https://erisk.irlab.org/
- https://cetas.turing.ac.uk/publications/automating-deception-ais-evolving-role-romance-fraud
