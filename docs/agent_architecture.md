# Agent Architecture

The `s2st` agent is a **deterministic finite-state machine (FSM)**, not an LLM controller. Given the same inputs and the same models it always takes the same path, so every translation is reproducible and auditable. The agent orchestrates the cascade (Whisper ASR -> trainable MT core -> SpeechT5 TTS) and enforces a **fail-soft posture**: when any signal is weak it *flags the output for human review* rather than presenting an unverified translation as correct.

## Uniform tool contract + ToolTrace audit

Every stage (ASR, MT, back-translation, TTS) is wrapped in a uniform tool contract: a typed call with named inputs returning a typed result plus structured metadata (confidence signals, timings). Each invocation appends a record to a **ToolTrace** — an ordered audit log of which tools ran, with what arguments, what they returned, and how long they took. The trace travels with the result so the API, Gradio demo, and evaluation harness can all explain *why* a given decision was made and *which* stage was responsible for an error.

## The five decisions (D1-D5)

| ID | Gate | Rule / threshold | Action when triggered |
|----|------|------------------|-----------------------|
| **D1** | Input routing | Audio vs text; input length > 400 chars | Text input skips ASR; long input is segmented and translated sentence-wise |
| **D2** | ASR-quality gate | ASR confidence `< 0.55` (avg_logprob < -1.0 or no_speech_prob > 0.6); empty transcript | Mark `needs_review` and do not translate garbage; empty transcript fails fast |
| **D3** | Translation-verification gate | Round-trip back-translation chrF `< 0.30` | Flag output low-confidence (skipped entirely when no reverse translator is configured) |
| **D4** | Audio-QA gate | Synthesized seconds-per-char outside `[0.02, 0.25]` | Flag and/or re-synthesize the audio |
| **D5** | Final-confidence gate | Combined signal `< 0.4` | Mark `needs_review` |

D1 shapes the route; D2 protects the MT core from feeding on bad transcripts; D3 cross-checks the translation against itself; D4 sanity-checks the synthesized waveform; D5 fuses all upstream signals into one headline confidence. No gate ever silently drops content — it either fails fast (empty transcript) or attaches a review flag that propagates to the caller.

## Optional LLM QA brain (OFF by default)

An optional LLM brain (`anthropic`, disabled by default, deterministic rule fallback) **only annotates a QA note** on the result. It **may** describe likely error sources or summarize the trace; it **may not** edit, rewrite, or override the translation, and it never changes any D1-D5 decision. The pipeline is fully functional and deterministic with the brain off.

## Fail-soft posture

The agent's contract is *flag, never ship garbage*. Low-confidence output is surfaced as `needs_review` for a human, never as a verified translation. A rising needs-review rate is also the primary drift signal in monitoring. Run `s2st evaluate` for live needs-review rate, per-gate trigger counts, and latency.
