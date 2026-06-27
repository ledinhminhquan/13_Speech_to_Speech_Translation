"""s2st — a Speech-to-Speech Translation system (cascade ASR -> MT -> TTS).

Translate spoken input in one language into spoken output in another by chaining
three stages:

* **ASR** (pretrained Whisper) — source audio -> source transcript (+ a confidence);
* **MT** (the TRAINABLE NLP core) — source transcript -> target translation
  (fine-tuned seq2seq, e.g. ``facebook/m2m100_418M``); a zero-shot/dictionary baseline
  is the floor it must beat;
* **TTS** (pretrained SpeechT5 / MMS) — target translation -> target audio.

A deterministic **agent** (FSM, decisions D1-D5) orchestrates the cascade with explicit
quality gates: input routing, an ASR-quality gate, a translation-verification gate
(round-trip back-translation), and an audio-QA gate. The cascade is *controllable and
error-attributable* (each stage is inspectable) — the reason we prefer it over an
end-to-end model; ``facebook/seamless-m4t-v2-large`` is supported as an optional
end-to-end engine. Everything degrades gracefully so the package, the agent, and the
tests run on numpy/scikit-learn alone (a dictionary MT + text passthrough ASR + a
placeholder TTS stand in for torch/transformers/audio).
"""

__version__ = "1.0.0"

__all__ = ["__version__"]
