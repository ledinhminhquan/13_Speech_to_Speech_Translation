# Sample data

Tiny, committed samples for trying the system without any download.

- `sample_source.txt` — French source sentences (one per line). Translate them:
  ```bash
  s2st translate --text "$(head -1 sample_data/sample_source.txt)"
  ```
- `sample_translate_request.json` — an example body for `POST /translate-text`.

The full offline corpus (fr→en pairs + a dictionary) lives in
`src/s2st/data/samples.py`. For real audio, point `--audio` / `POST /translate-speech`
at a `.wav`/`.mp3` file (needs the `[ml]`+`[audio]` extras and ffmpeg).
