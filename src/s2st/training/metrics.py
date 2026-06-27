"""Translation + speech metrics.

* **chrF** (headline) and **BLEU** for MT quality — via ``sacrebleu`` when available,
  with self-contained pure-python fallbacks so metrics compute with no heavy deps.
* **WER** for the ASR stage.
* **ASR-BLEU** helper for the full speech-to-speech pipeline (synthesize -> re-ASR ->
  BLEU vs reference); the re-ASR step is supplied by the caller.

chrF is the headline because it is robust to tokenization and correlates well at the
sentence level on small eval sets.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, List, Sequence

_WORD = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def _tok(s: str) -> List[str]:
    return _WORD.findall((s or "").lower())


# ─────────────────────────────────────────────────────────────────────────────
# chrF (character n-gram F-score, beta=2)
# ─────────────────────────────────────────────────────────────────────────────

def _char_ngrams(s: str, n: int) -> Counter:
    s = re.sub(r"\s+", "", s or "")
    return Counter(s[i:i + n] for i in range(len(s) - n + 1)) if len(s) >= n else Counter()


def chrf(hyps: Sequence[str], refs: Sequence[str], max_n: int = 6, beta: float = 2.0) -> float:
    """Corpus chrF (0..100). Pure python; matches sacrebleu's spirit, not exact ties."""
    try:
        import sacrebleu
        return float(sacrebleu.corpus_chrf(list(hyps), [list(refs)]).score)
    except Exception:
        pass
    precisions, recalls = [], []
    for n in range(1, max_n + 1):
        tp = h = r = 0
        for hyp, ref in zip(hyps, refs):
            hn, rn = _char_ngrams(hyp, n), _char_ngrams(ref, n)
            tp += sum((hn & rn).values())
            h += sum(hn.values())
            r += sum(rn.values())
        if h:
            precisions.append(tp / h)
        if r:
            recalls.append(tp / r)
    if not precisions or not recalls:
        return 0.0
    p = sum(precisions) / len(precisions)
    r = sum(recalls) / len(recalls)
    if p + r == 0:
        return 0.0
    b2 = beta * beta
    f = (1 + b2) * p * r / (b2 * p + r)
    return round(100.0 * f, 4)


# ─────────────────────────────────────────────────────────────────────────────
# BLEU
# ─────────────────────────────────────────────────────────────────────────────

def bleu(hyps: Sequence[str], refs: Sequence[str], max_n: int = 4) -> float:
    """Corpus BLEU (0..100). sacrebleu when available, else a standard fallback."""
    try:
        import sacrebleu
        return float(sacrebleu.corpus_bleu(list(hyps), [list(refs)]).score)
    except Exception:
        pass
    weights = [1.0 / max_n] * max_n
    p_log = 0.0
    hyp_len = ref_len = 0
    clipped = [0] * max_n
    total = [0] * max_n
    for hyp, ref in zip(hyps, refs):
        ht, rt = _tok(hyp), _tok(ref)
        hyp_len += len(ht)
        ref_len += len(rt)
        for n in range(1, max_n + 1):
            hng = Counter(tuple(ht[i:i + n]) for i in range(len(ht) - n + 1))
            rng = Counter(tuple(rt[i:i + n]) for i in range(len(rt) - n + 1))
            clipped[n - 1] += sum((hng & rng).values())
            total[n - 1] += max(0, len(ht) - n + 1)
    for n in range(max_n):
        if total[n] == 0:
            return 0.0
        prec = clipped[n] / total[n]
        if prec == 0:
            return 0.0
        p_log += weights[n] * math.log(prec)
    bp = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / max(1, hyp_len))
    return round(100.0 * bp * math.exp(p_log), 4)


# ─────────────────────────────────────────────────────────────────────────────
# WER
# ─────────────────────────────────────────────────────────────────────────────

def wer(hyps: Sequence[str], refs: Sequence[str]) -> float:
    """Word error rate (0..1) over a corpus (Levenshtein on word sequences)."""
    tot_err = tot_words = 0
    for hyp, ref in zip(hyps, refs):
        h, r = _tok(hyp), _tok(ref)
        tot_words += len(r)
        tot_err += _levenshtein(h, r)
    return round(tot_err / max(1, tot_words), 4)


def _levenshtein(a: Sequence[str], b: Sequence[str]) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def translation_metrics(hyps: Sequence[str], refs: Sequence[str]) -> Dict[str, Any]:
    return {"chrf": chrf(hyps, refs), "bleu": bleu(hyps, refs), "n": len(hyps)}


__all__ = ["chrf", "bleu", "wer", "translation_metrics"]
