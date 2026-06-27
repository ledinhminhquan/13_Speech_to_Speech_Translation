# models/

Trained artifacts live here (and under `S2ST_MODEL_DIR`) and are **git-ignored** —
nothing large is committed.

- `mt/<version>/` — the fine-tuned MT core (HF format) + `model_meta.json`;
  `mt/latest` points at the newest version.
- `mt/dictionary_mt.json` — the persisted dictionary MT baseline / offline fallback.

The ASR (Whisper) and TTS (SpeechT5) models are **pretrained, not trained here** — they
are downloaded to the HF cache on first use.

Rebuild with:
```bash
s2st train-baseline      # dictionary baseline (no GPU)
s2st train-mt            # fine-tune the MT core (GPU)
```
