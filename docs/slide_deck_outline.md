# Slide Deck Outline — Speech-to-Speech Translation (S2ST)

**P13 · NLP in Industry final assignment · Le Dinh Minh Quan (23127460) · package `s2st`**

A ~12-slide presentation outline. Talking points per slide are bullets; trim to fit the time budget. Quote live numbers from `s2st evaluate` rather than memorizing them.

---

### Slide 1 — Title
- **Speech-to-Speech Translation (S2ST):** speak in French, hear it back in English.
- A *controllable cascade*, not a black box: Whisper ASR -> trainable MT core -> SpeechT5 TTS.
- Author: Le Dinh Minh Quan (23127460). Package: `s2st`. Default direction FR -> EN (configurable).

### Slide 2 — Business problem
- Real-time cross-language conversation (support desks, travel, accessibility, meetings) needs *spoken* output, not just text.
- End-to-end S2ST models exist but are opaque: when output is wrong you cannot tell *why*, and many carry non-commercial licenses.
- Industry needs: error attribution, license clarity, and the ability to improve quality with abundant single-task data.

### Slide 3 — Proposed solution
- A **cascade** of three stages; only the **MT core is fine-tuned** (the NLP heart). ASR and TTS stay pretrained and frozen.
- Why cascade over end-to-end: controllable, **error-attributable** (know if ASR vs MT vs TTS failed), license-clean, leverages plentiful single-task corpora.
- A deterministic **agent (FSM)** wraps the cascade with quality gates; SeamlessM4T is an *optional* end-to-end engine, never the default.

### Slide 4 — System architecture
- Pipeline: `audio -> Whisper (ASR) -> text -> MT core -> text -> SpeechT5 (TTS) -> audio`.
- Uniform tool contract + **ToolTrace** audit log across every stage for full traceability.
- Runs **offline** on numpy/scikit-learn/pyyaml/pydantic only; heavy deps (torch, transformers) load lazily. Config via env vars (`S2ST_*`, `HF_HOME`).

### Slide 5 — Data & languages
| Role | Dataset | License |
|---|---|---|
| Speech translation | `fixie-ai/covost2` (fr_en) | CC-BY-NC-4.0 (flag) |
| Text MT fine-tuning | `Helsinki-NLP/opus-100` (en-fr) | unknown (flag) |
| Evaluation | `google/fleurs` (fr_fr) | CC-BY-4.0 (permissive) |
- CoVoST2 is a self-contained mirror (audio + source `sentence` + `translation`) — no separate Common Voice mp3s.
- **Offline seed:** original fr->en sentence pairs + a fr->en dictionary, so everything runs with no audio/torch/network.

### Slide 6 — The trainable MT core
- Default **`facebook/m2m100_418M`** (MIT, ~484M, many-to-many): set `tokenizer.src_lang` + `forced_bos_token_id=get_lang_id(tgt)`.
- Alternatives: NLLB-200-distilled-600M (CC-BY-NC flag), mBART-50-mmt, single-pair `opus-mt-fr-en` (Apache, 75M, cheapest).
- Trained with HF **Seq2SeqTrainer**: bf16/tf32, `predict_with_generate`, label smoothing, **metric = chrF**, resume-safe `get_last_checkpoint`. Effective batch ~32 via grad-accum; T4 falls back to fp16.
- **Baselines to beat:** zero-shot MT (un-fine-tuned core = the floor), dictionary word-lookup, identity copy-source.

### Slide 7 — Agentic component (deterministic FSM, 5 decisions)
- **D1 Input routing:** audio vs text (text skips ASR); long input >400 chars -> segment + translate sentence-wise.
- **D2 ASR-quality gate:** confidence < 0.55 -> `needs_review` (don't translate garbage); empty transcript -> fail fast.
- **D3 Translation verification:** round-trip back-translation chrF < 0.30 -> flag low-confidence (skipped if no reverse translator).
- **D4 Audio-QA gate:** synthesized seconds-per-char outside [0.02, 0.25] -> flag / re-synth.
- **D5 Final-confidence gate:** combine signals; below 0.4 -> `needs_review`. Optional LLM brain (off by default) only adds a QA note — never edits the translation.

### Slide 8 — Evaluation results
- **Headline:** chrF (+ BLEU) on MT output via sacrebleu (pure-python fallback offline).
- **Full pipeline:** ASR-BLEU (synthesize -> re-ASR -> BLEU vs reference); **WER** for ASR.
- Verified offline seed: MT (dictionary stand-in) **chrF ~80** vs identity floor **chrF ~26**; on Colab the fine-tuned m2m100 beats the zero-shot baseline.
- Also reported: cascade latency and agent **needs-review rate**. Run **`s2st evaluate`** for live numbers.

### Slide 9 — Deployment
- **FastAPI:** `POST /translate-text`, `POST /translate-speech` (audio upload; registered only when `python-multipart` present), `POST /transcribe`, `GET /healthz` `/version`.
- **Gradio** demo: text + mic/file tabs, with the live decision trace shown to the user.
- **Docker + HF Space** (needs ffmpeg + libsndfile for real audio). Metadata-only request logging.

### Slide 10 — Continual learning & monitoring
- Collect domain `(transcript, translation)` pairs -> re-fine-tune MT (resume-safe) -> **promote only if held-out chrF is non-regressing** -> new `model_version`.
- ASR/TTS are **versioned and swapped**, not trained.
- Monitor chrF/BLEU + human-review rate + latency. A **rising needs-review rate = drift** signal.

### Slide 11 — Ethics, privacy & risks
- Translation is an **aid:** low-confidence output is flagged for human review, never presented as verified.
- Speech is sensitive **PII:** metadata-only logging, neutral synthetic voice (not a clone).
- **License hygiene:** CoVoST2 / MMS / Seamless = CC-BY-NC (non-commercial flag); clean commercial path = m2m100 (MIT) + SpeechT5 (MIT) + Whisper (Apache).

### Slide 12 — Takeaways & future work
- A cascade buys **controllability, attribution, and license clarity** — and the agent makes failures visible instead of silent.
- Only one stage is trained, yet the whole system is measurable end-to-end (chrF, ASR-BLEU, WER, latency, review rate).
- **Future:** more language pairs, streaming/low-latency synthesis, optional Seamless end-to-end engine, richer LLM-QA annotations, broader drift monitoring.
