# Deploying s2st as a Hugging Face Space (Docker SDK)

The repo ships a `Dockerfile` that runs the FastAPI service + the Gradio demo (`/ui`).

1. Create a new Space → **Docker** SDK (blank template).
2. Push this repo to the Space. The root `Dockerfile` is used (it installs ffmpeg +
   libsndfile for real Whisper/audio I/O).
3. Expose port **8000** (the API; the demo is mounted at `/ui`). To serve only the demo,
   set the Space `CMD`/`app_port` to run `python app/gradio_app.py` on **7860**.
4. (Optional) Space **secret** `S2ST_LLM_API_KEY` enables the LLM QA-note brain. It is
   **OFF by default** and the agent runs fully on rules without it.

## Notes
- The image installs core + serving + report extras. The heavy ML/audio libs (torch /
  transformers / sentencepiece / soundfile) are optional; without them the Space answers
  in **degraded mode** (dictionary MT + passthrough ASR [text only] + placeholder TTS) —
  useful for a light text-translation demo.
- To serve a *trained* MT core, mount/copy the artifacts dir and point
  `S2ST_ARTIFACTS_DIR` at it (or bake it into the image); the cascade then loads the
  fine-tuned model + the pretrained Whisper/SpeechT5.
- Endpoints: `GET /healthz`, `GET /version`, `POST /translate-text`,
  `POST /translate-speech` (multipart), `POST /transcribe`.
- **License note:** the default commercial-clean stack is m2m100 (MIT) + SpeechT5 (MIT) +
  Whisper (Apache). CoVoST 2 (training data), MMS-TTS (non-English voices), and SeamlessM4T
  are **CC-BY-NC (non-commercial)** — do not ship them in a commercial Space.
- The monitor flags low-confidence output for human review — it never presents unreviewed
  machine output as a verified translation.
