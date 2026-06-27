"""Prefetch + sanity-check the datasets (no large files committed).

Streaming probes confirm the speech-translation + MT + eval datasets are reachable and
report their schema WITHOUT downloading them in full (CoVoST 2 / Common Voice audio and
OPUS are large — never materialize them just to check). Degrades gracefully: the
built-in seed always works.
"""

from __future__ import annotations

from typing import Any, Dict

from ..config import AppConfig
from ..logging_utils import get_logger

logger = get_logger(__name__)


def _probe(loader) -> Dict[str, Any]:
    try:
        return {"ok": True, **loader()}
    except Exception as exc:  # pragma: no cover - network dependent
        return {"ok": False, "error": str(exc)}


def download_all(cfg: AppConfig) -> Dict[str, Any]:
    out: Dict[str, Any] = {"covost2": {}, "opus": {}, "fleurs": {}, "seed": {}}
    dc = cfg.data

    def covost_probe():
        from datasets import load_dataset
        ds = load_dataset(dc.st_dataset, dc.st_config, split="train", streaming=True,
                          trust_remote_code=True)
        first = next(iter(ds))
        return {"dataset": dc.st_dataset, "config": dc.st_config, "reachable": True,
                "columns": list(first.keys())}

    def opus_probe():
        from datasets import load_dataset
        ds = load_dataset(dc.mt_dataset, dc.mt_config, split="train", streaming=True)
        first = next(iter(ds))
        return {"dataset": dc.mt_dataset, "config": dc.mt_config, "reachable": True,
                "columns": list(first.keys())}

    def fleurs_probe():
        from datasets import load_dataset
        # fleurs configs are named like "<lang>_<region>" (e.g. the French source side is "fr_fr")
        ds = load_dataset(dc.eval_dataset, "fr_fr", split="validation", streaming=True,
                          trust_remote_code=True)
        first = next(iter(ds))
        return {"dataset": dc.eval_dataset, "reachable": True, "columns": list(first.keys())}

    out["covost2"] = _probe(covost_probe)
    out["opus"] = _probe(opus_probe)
    out["fleurs"] = _probe(fleurs_probe)

    from . import samples
    out["seed"] = {"ok": True, "pairs": len(samples.pairs()), "dict_size": len(samples.dictionary())}
    logger.info("download_all: covost2=%s opus=%s fleurs=%s seed=%d pairs",
                out["covost2"].get("ok"), out["opus"].get("ok"), out["fleurs"].get("ok"),
                out["seed"]["pairs"])
    return out


__all__ = ["download_all"]
