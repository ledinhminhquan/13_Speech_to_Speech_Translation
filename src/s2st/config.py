"""Typed configuration + YAML loader for the s2st speech-to-speech translation system.

Single source of truth for the cascade: the ASR front-end (Whisper), the **trainable
MT core** (+ a zero-shot/dictionary baseline), the TTS back-end (SpeechT5/MMS), the
agent decision thresholds (D1-D5), the datasets, and serving. Paths come from
environment variables so nothing is hard-coded. Default direction: French -> English
(configurable via ``DataConfig.src_lang`` / ``tgt_lang``).

Environment overrides
---------------------
* ``S2ST_ARTIFACTS_DIR`` – base for data/models/runs (Drive on Colab)
* ``S2ST_DATA_DIR``      – dataset cache / processed
* ``S2ST_MODEL_DIR``     – trained models (the fine-tuned MT core)
* ``S2ST_RUN_DIR``       – eval/benchmark/analysis JSON + synthesized audio
* ``HF_HOME``            – HuggingFace cache
* ``S2ST_LLM_API_KEY``   – optional key for the LLM agent brain

Verified ids (confirmed on the HF Hub during research — keep exact):
  data   facebook/covost2 (config "fr_en": audio/sentence/translation) · google/fleurs (eval)
  mt     facebook/m2m100_418M (MIT, default) · facebook/nllb-200-distilled-600M (CC-BY-NC, flag) ·
         Helsinki-NLP/opus-mt-fr-en (single-pair) — see docs/DESIGN_BRIEF.md
  asr    openai/whisper-base (default) / openai/whisper-large-v3 (H100) — multilingual
  tts    microsoft/speecht5_tts + speecht5_hifigan + Matthijs/cmu-arctic-xvectors (MIT, English out) ;
         facebook/mms-tts-* (CC-BY-NC, flag) for non-English targets
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


def _env(key: str, default: Optional[str] = None) -> Optional[str]:
    v = os.environ.get(key)
    return v if v not in (None, "") else default


def artifacts_dir() -> Path:
    return Path(_env("S2ST_ARTIFACTS_DIR", "artifacts")).expanduser()


def data_dir() -> Path:
    return Path(_env("S2ST_DATA_DIR", str(artifacts_dir() / "data"))).expanduser()


def model_dir() -> Path:
    return Path(_env("S2ST_MODEL_DIR", str(artifacts_dir() / "models"))).expanduser()


def run_dir() -> Path:
    return Path(_env("S2ST_RUN_DIR", str(artifacts_dir() / "runs"))).expanduser()


def audio_dir() -> Path:
    return run_dir() / "audio"


# ─────────────────────────────────────────────────────────────────────────────
# Sub-configs
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class DataConfig:
    """Speech-translation dataset + a text MT corpus + the eval set."""
    # PRIMARY speech-translation (VERIFIED): fixie-ai/covost2 (self-contained mirror with
    # embedded audio; avoids sourcing Common Voice mp3s). config "<src>_<tgt>".
    # license CC-BY-NC-4.0 -> NON-COMMERCIAL flag.
    st_dataset: str = "fixie-ai/covost2"
    st_config: str = "fr_en"
    audio_col: str = "audio"
    src_text_col: str = "sentence"      # source transcript
    tgt_text_col: str = "translation"   # target translation
    # text MT corpus to (also) fine-tune the MT core without audio
    mt_dataset: str = "Helsinki-NLP/opus-100"
    mt_config: str = "en-fr"
    # eval set
    eval_dataset: str = "google/fleurs"
    # languages
    src_lang: str = "fr"
    tgt_lang: str = "en"
    use_hf: bool = True
    max_train_samples: int = 40000
    max_eval_samples: int = 2000
    seed: int = 42


@dataclass
class AsrConfig:
    """Pretrained ASR front-end (Whisper). Source audio -> source transcript."""
    model: str = "openai/whisper-small"       # Apache, multilingual; -base (light) / -large-v3 (H100)
    chunk_length_s: int = 30
    return_timestamps: bool = True
    language: str = "fr"
    enabled: bool = True


@dataclass
class MtConfig:
    """The TRAINABLE MT core (the NLP heart) + a baseline."""
    base_model: str = "facebook/m2m100_418M"  # MIT, many-to-many. alt nllb-200-distilled-600M (CC-BY-NC)
    src_lang: str = "fr"
    tgt_lang: str = "en"
    max_source_length: int = 128
    max_target_length: int = 128
    num_beams: int = 4
    # training (HF Seq2SeqTrainer)
    num_train_epochs: int = 3
    learning_rate: float = 3.0e-5
    per_device_train_batch_size: int = 16
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    label_smoothing: float = 0.1
    bf16: bool = True
    fp16: bool = False
    tf32: bool = True
    eval_steps: int = 500
    save_steps: int = 500
    seed: int = 42
    output_subdir: str = "mt"
    baseline_filename: str = "dictionary_mt.json"

    @property
    def output_dir(self) -> Path:
        return model_dir() / self.output_subdir

    @property
    def baseline_path(self) -> Path:
        return self.output_dir / self.baseline_filename


@dataclass
class TtsConfig:
    """Pretrained TTS back-end. Target translation -> target audio."""
    backend: str = "auto"                  # auto -> speecht5 -> placeholder
    speecht5_model: str = "microsoft/speecht5_tts"          # MIT (English out)
    speecht5_vocoder: str = "microsoft/speecht5_hifigan"
    speecht5_processor: str = "microsoft/speecht5_tts"
    xvectors: str = "Matthijs/cmu-arctic-xvectors"          # MIT speaker embeddings
    mms_model_template: str = "facebook/mms-tts-{lang3}"    # CC-BY-NC, non-English targets (flag)
    sample_rate: int = 16000
    max_chars_per_chunk: int = 480
    voice: str = "narrator"


@dataclass
class AgentConfig:
    """Cascade-agent decision thresholds (D1-D5) + optional LLM brain."""
    # D1 — input routing / segmentation
    long_char_threshold: int = 400     # above this -> segment + map over sentences
    # D2 — ASR quality gate
    asr_min_confidence: float = 0.55   # below this -> flag/needs_review (don't translate garbage)
    # D3 — translation verification gate (round-trip back-translation)
    verify_enabled: bool = True
    verify_min_chrf: float = 0.30      # round-trip chrF below this -> flag/low-confidence
    # D4 — audio-QA gate
    audio_min_sec_per_char: float = 0.02   # synthesized too short for the text -> re-synth/flag
    audio_max_sec_per_char: float = 0.25   # too long -> flag
    # D5 — final confidence floor
    min_final_confidence: float = 0.4
    # optional cloud brain (off by default; the agent runs fully on rules)
    llm_fallback_enabled: bool = False
    llm_model: str = "claude-haiku-4-5-20251001"
    llm_api_key_env: str = "S2ST_LLM_API_KEY"


@dataclass
class ServingConfig:
    model_version: str = "v1"
    api_title: str = "Speech-to-Speech Translation API"
    api_version: str = "1.0.0"
    log_requests: bool = True
    request_log_subdir: str = "request_logs"
    max_text_chars: int = 20000

    @property
    def request_log_path(self) -> Path:
        return run_dir() / self.request_log_subdir / "requests.jsonl"


@dataclass
class AppConfig:
    project_title: str = "Speech-to-Speech Translation System"
    author: str = "Le Dinh Minh Quan"
    student_id: str = "23127460"
    data: DataConfig = field(default_factory=DataConfig)
    asr: AsrConfig = field(default_factory=AsrConfig)
    mt: MtConfig = field(default_factory=MtConfig)
    tts: TtsConfig = field(default_factory=TtsConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    serving: ServingConfig = field(default_factory=ServingConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_SECTIONS = {"data": DataConfig, "asr": AsrConfig, "mt": MtConfig, "tts": TtsConfig,
             "agent": AgentConfig, "serving": ServingConfig}


def _build(cls, raw: Optional[Dict[str, Any]]):
    raw = raw or {}
    known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    return cls(**{k: v for k, v in raw.items() if k in known})


def load_config(path: Optional[str | os.PathLike] = None) -> AppConfig:
    raw: Dict[str, Any] = {}
    if path is not None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Config not found: {p}")
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    top = {k: raw[k] for k in ("project_title", "author", "student_id") if k in raw}
    sections = {name: _build(cls, raw.get(name)) for name, cls in _SECTIONS.items()}
    return AppConfig(**top, **sections)


def save_config(cfg: AppConfig, path: str | os.PathLike) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False, allow_unicode=True), encoding="utf-8")


def ensure_dirs() -> Dict[str, Path]:
    dirs = {"artifacts": artifacts_dir(), "data": data_dir(), "models": model_dir(),
            "runs": run_dir(), "audio": audio_dir()}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


__all__ = ["DataConfig", "AsrConfig", "MtConfig", "TtsConfig", "AgentConfig", "ServingConfig",
           "AppConfig", "load_config", "save_config", "ensure_dirs",
           "artifacts_dir", "data_dir", "model_dir", "run_dir", "audio_dir"]
