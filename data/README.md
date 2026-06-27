# data/

Placeholder — **no large data is committed**. Datasets are fetched on demand from the
Hugging Face Hub and cached under the artifacts dir (`S2ST_DATA_DIR`, default
`artifacts/data/`).

Verify reachability with streaming probes (no full download):
```bash
s2st data
```

Datasets (see `docs/data_card.md` for the full card):

| id | role | license / flag |
|---|---|---|
| `fixie-ai/covost2` (`fr_en`) | speech-translation (audio+transcript+translation) | **CC-BY-NC-4.0 → non-commercial** |
| `Helsinki-NLP/opus-100` (`en-fr`) | text MT corpus (fine-tune) | unknown |
| `google/fleurs` (`fr_fr`) | speech eval | CC-BY-4.0 (permissive) |

The offline seed corpus in `src/s2st/data/samples.py` (fr→en pairs + a dictionary) lets
the whole pipeline run with **no network, no audio, no GPU**.
