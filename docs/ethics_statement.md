# Ethics & Responsible AI — Speech-to-Speech Translation (`s2st`)

P13 of the NLP-in-Industry final assignment — Le Dinh Minh Quan (23127460). This statement governs the cascade system **Whisper ASR -> fine-tuned MT core -> SpeechT5 TTS** (default French -> English).

## Core posture: a translation AID, not an oracle

`s2st` produces *assistive* translations, never verified ones. Every output carries a confidence judgement from the deterministic agent FSM, and any output below threshold is **flagged for human review** rather than presented as authoritative. This is enforced in code, not policy: the agent never auto-approves uncertain text.

- **D2 ASR gate** — confidence < 0.55 -> `needs_review`; an empty transcript fails fast instead of translating garbage.
- **D3 verification gate** — round-trip back-translation chrF < 0.30 flags low-confidence translations.
- **D4 audio QA** — synthesized seconds-per-char outside [0.02, 0.25] flags malformed speech.
- **D5 final gate** — combined signal < 0.4 -> `needs_review`.

A **rising needs-review rate is treated as drift**, not noise (see monitoring). Run `s2st evaluate` for live needs-review and quality numbers.

## Risks and mitigations

| Risk | Where it bites | Mitigation |
|------|----------------|------------|
| **Mistranslation harm** | Medical, legal, emergency use where a wrong word is dangerous | Cascade design makes errors *attributable* (ASR vs MT vs TTS); low-confidence output is flagged, never shipped as final; documentation states this is not a certified translation. |
| **Bias** across languages, dialects, gender, accent | ASR and MT under-serve non-standard speech | Per-direction evaluation on `google/fleurs` (permissive CC-BY-4.0); confidence gates catch low-quality transcription before it propagates; failures surface as review, not silent error. |
| **Voice & consent** | TTS could imitate a person | Output uses a **neutral synthetic voice** (fixed CMU-Arctic x-vector / MMS), explicitly **not a clone**; no speaker enrollment or voice capture. |
| **Privacy / PII** | Speech is sensitive personal data | **Metadata-only logging** (durations, gate outcomes, model version) — no raw audio or transcripts retained by default. |
| **License misuse** | Shipping non-commercial assets in a product | CoVoST2, NLLB, MMS, and SeamlessM4T are **CC-BY-NC and flagged**; the clean commercial path is **m2m100 (MIT) + SpeechT5 (MIT) + Whisper (Apache)**. SeamlessM4T is opt-in, never default. |

## Human-in-the-loop

The system is designed to *route work to humans*, not replace them. The optional LLM brain (Anthropic, **off by default**, rule fallback) may only annotate a QA note — **it never edits the translation**. Reviewers see the full `ToolTrace` audit and decision trace (also surfaced in the Gradio demo), so every flag is explainable. In continual learning, reviewed `(transcript, translation)` pairs feed re-fine-tuning, and a new model is **promoted only if held-out chrF is non-regressing**.

## Intended and out-of-scope use

**Intended:** drafting and triage of translations with human oversight. **Out of scope without a qualified human reviewer:** medical, legal, safety-critical, or high-stakes interpreting. `s2st` is an aid to a translator, not a substitute for one.
