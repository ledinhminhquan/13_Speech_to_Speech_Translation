"""Translation-pair loading (CoVoST 2 text / OPUS) with seed fallback.

For training/evaluating the MT core we need (source, target) **text** pairs. We read
them from CoVoST 2's transcript+translation columns (the speech-translation domain,
no audio decode needed when only the text columns are accessed via streaming) or from
a text MT corpus (OPUS-100), falling back to the built-in seed so everything runs with
no network. ``datasets`` is imported lazily. The audio path (real ASR/TTS) is exercised
at serve/demo time; here we keep the trainable NLP core (MT) testable offline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from ..config import AppConfig
from ..logging_utils import get_logger
from . import samples

logger = get_logger(__name__)


@dataclass
class Pair:
    id: str
    src: str
    tgt: str

    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.id, "src": self.src, "tgt": self.tgt}


def _from_covost(cfg: AppConfig, split: str, cap: int) -> List[Pair]:
    from datasets import load_dataset  # lazy
    dc = cfg.data
    ds = load_dataset(dc.st_dataset, dc.st_config, split=split, streaming=True,
                      trust_remote_code=True)
    out: List[Pair] = []
    for i, r in enumerate(ds):
        if len(out) >= cap:
            break
        src = str(r.get(dc.src_text_col, "") or "").strip()
        tgt = str(r.get(dc.tgt_text_col, "") or "").strip()
        if src and tgt:
            out.append(Pair(id=f"{split}{i:06d}", src=src[:1000], tgt=tgt[:1000]))
    return out


def _from_opus(cfg: AppConfig, split: str, cap: int) -> List[Pair]:
    from datasets import load_dataset  # lazy
    dc = cfg.data
    ds = load_dataset(dc.mt_dataset, dc.mt_config, split=split, streaming=True)
    out: List[Pair] = []
    for i, r in enumerate(ds):
        if len(out) >= cap:
            break
        tr = r.get("translation") or {}
        src = str(tr.get(dc.src_lang, "") or "").strip()
        tgt = str(tr.get(dc.tgt_lang, "") or "").strip()
        if src and tgt:
            out.append(Pair(id=f"{split}{i:06d}", src=src[:1000], tgt=tgt[:1000]))
    return out


def load_pairs(cfg: AppConfig, split: str = "train", limit: Optional[int] = None) -> List[Pair]:
    """Load (src, tgt) text pairs; CoVoST 2 -> OPUS -> seed."""
    dc = cfg.data
    cap = limit or (dc.max_train_samples if split == "train" else dc.max_eval_samples)
    if dc.use_hf:
        for name, loader in (("covost2", _from_covost), ("opus", _from_opus)):
            try:
                out = loader(cfg, split, cap)
                if len(out) > 2:
                    logger.info("Loaded %d %s pairs from %s", len(out), split, name)
                    return out
            except Exception as exc:
                logger.warning("Could not load %s pairs (%s).", name, exc)
    return load_seed_pairs()


def load_seed_pairs() -> List[Pair]:
    return [Pair(id=p["id"], src=p["src"], tgt=p["tgt"]) for p in samples.pairs()]


def seed_split(seed: int = 42, eval_frac: float = 0.3):
    import random
    items = load_seed_pairs()
    rng = random.Random(seed)
    rng.shuffle(items)
    n_eval = max(2, int(len(items) * eval_frac))
    return items[n_eval:], items[:n_eval]


def load_eval_pairs(cfg: AppConfig, limit: Optional[int] = None) -> List[Pair]:
    """Held-out pairs for MT evaluation (CoVoST 2 test/validation, or the seed)."""
    if cfg.data.use_hf:
        for split in ("test", "validation"):
            try:
                out = load_pairs(cfg, split=split, limit=limit or cfg.data.max_eval_samples)
                if len(out) > 2:
                    return out
            except Exception:
                continue
    _, ev = seed_split(cfg.data.seed)
    return ev


__all__ = ["Pair", "load_pairs", "load_seed_pairs", "seed_split", "load_eval_pairs"]
