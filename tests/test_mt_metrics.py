"""Unit tests for the MT translators + the chrF/BLEU/WER metrics."""

from __future__ import annotations

from s2st.mt.translator import DictionaryTranslator
from s2st.training.metrics import chrf, bleu, wer, translation_metrics
from s2st.data import samples


def test_dictionary_translator_translates():
    mt = DictionaryTranslator()
    out = mt.translate("Le president a signe un nouvel accord commercial.")
    assert "president" in out.lower()
    assert isinstance(out, str) and len(out) > 0


def test_chrf_bleu_ordering():
    refs = ["the cat sleeps on the couch"]
    good = ["the cat sleeps on the couch"]
    bad = ["completely unrelated words here"]
    assert chrf(good, refs) > chrf(bad, refs)
    assert bleu(good, refs) > bleu(bad, refs)
    assert chrf(good, refs) > 95.0    # exact match -> near 100


def test_wer():
    assert wer(["the cat sat"], ["the cat sat"]) == 0.0
    assert wer(["the dog sat"], ["the cat sat"]) > 0.0
    assert wer(["", ], ["the cat sat"]) == 1.0


def test_dictionary_beats_identity_on_seed():
    mt = DictionaryTranslator()
    src = samples.src_texts()
    refs = samples.tgt_texts()
    dict_chrf = translation_metrics(mt.translate_batch(src), refs)["chrf"]
    identity_chrf = translation_metrics(list(src), refs)["chrf"]
    assert dict_chrf > identity_chrf      # word lookup beats copying the French
