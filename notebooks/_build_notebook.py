"""Generate the H100 AUTOPILOT Colab notebook as valid .ipynb JSON.

Run:  python notebooks/_build_notebook.py
Produces: notebooks/S2ST_Colab_Training_H100_AUTOPILOT.ipynb

Building from a Python generator guarantees valid JSON. Mirrors the resume-safe,
GPU-auto-profiling, Colab-safe-install pattern proven in P02-P12.
"""

from __future__ import annotations

import json
from pathlib import Path

NB = "S2ST_Colab_Training_H100_AUTOPILOT.ipynb"


def md(*lines):
    return {"cell_type": "markdown", "metadata": {}, "source": list(lines)}


def code(*lines):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": list(lines)}


cells = []

cells.append(md(
    "# 🗣️ Speech-to-Speech Translation — Colab Training (H100 AUTOPILOT, resume-safe)\n",
    "\n",
    "Fine-tunes the **MT core** (the only trainable stage: HF Seq2SeqTrainer, chrF/BLEU) of a cascade\n",
    "**Whisper ASR -> MT -> SpeechT5 TTS**. ASR and TTS are pretrained/frozen.\n",
    "\n",
    "**How to use:** set the controls in cell 0, then **Runtime -> Run all**. Resume-safe (re-run cell 10).\n",
    "Auto-adapts H100/A100/L4/T4. Default direction French -> English.\n",
    "\n",
    "> The system flags low-confidence output for human review; it never presents unreviewed output as final.\n",
))

cells.append(code(
    "#@title 0) Controls - set these, then `Runtime -> Run all`  { display-mode: \"form\" }\n",
    "GIT_REPO_URL = \"https://github.com/ledinhminhquan/s2st\"  #@param {type:\"string\"}\n",
    "GIT_BRANCH   = \"main\"  #@param {type:\"string\"}\n",
    "USE_DRIVE    = True     #@param {type:\"boolean\"}\n",
    "DRIVE_SUBDIR = \"s2st\"   #@param {type:\"string\"}\n",
    "\n",
    "# --- MT core (trainable) / data / direction ---\n",
    "MT_BASE      = \"facebook/m2m100_418M\"  #@param [\"facebook/m2m100_418M\", \"facebook/nllb-200-distilled-600M\", \"Helsinki-NLP/opus-mt-fr-en\", \"facebook/mbart-large-50-many-to-many-mmt\"]\n",
    "SRC_LANG     = \"fr\"  #@param {type:\"string\"}\n",
    "TGT_LANG     = \"en\"  #@param {type:\"string\"}\n",
    "ST_DATASET   = \"fixie-ai/covost2\"  #@param {type:\"string\"}\n",
    "ST_CONFIG    = \"fr_en\"  #@param {type:\"string\"}\n",
    "MT_DATASET   = \"Helsinki-NLP/opus-100\"  #@param {type:\"string\"}\n",
    "MT_CONFIG    = \"en-fr\"  #@param {type:\"string\"}\n",
    "ASR_MODEL    = \"openai/whisper-small\"  #@param [\"openai/whisper-small\", \"openai/whisper-base\", \"openai/whisper-large-v3\"]\n",
    "MAX_TRAIN_SAMPLES = 40000  #@param {type:\"integer\"}\n",
    "EPOCHS       = 3       #@param {type:\"integer\"}\n",
    "RUN_AUTOPILOT = True  #@param {type:\"boolean\"}\n",
    "HF_TOKEN     = \"\"      #@param {type:\"string\"}\n",
    "print('Controls set. MT =', MT_BASE, '| direction =', SRC_LANG, '->', TGT_LANG, '| data =', ST_DATASET, ST_CONFIG)\n",
))

cells.append(code(
    "#@title 1) Check the GPU\n",
    "import subprocess\n",
    "print(subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout or 'No GPU - Runtime>Change runtime type>GPU')\n",
))

cells.append(code(
    "#@title 2) Mount Drive + artifact paths & HF caches  (BEFORE importing torch)\n",
    "import os\n",
    "ART = '/content/artifacts'\n",
    "if USE_DRIVE:\n",
    "    try:\n",
    "        from google.colab import drive\n",
    "        drive.mount('/content/drive')\n",
    "        ART = f'/content/drive/MyDrive/{DRIVE_SUBDIR}/artifacts'\n",
    "    except Exception as e:\n",
    "        print('Drive mount skipped:', e)\n",
    "os.makedirs(ART, exist_ok=True)\n",
    "os.environ['S2ST_ARTIFACTS_DIR'] = ART\n",
    "os.environ['HF_HOME'] = f'{ART}/hf_cache'\n",
    "os.makedirs(os.environ['HF_HOME'], exist_ok=True)\n",
    "if HF_TOKEN:\n",
    "    os.environ['HF_TOKEN'] = HF_TOKEN; os.environ['HUGGING_FACE_HUB_TOKEN'] = HF_TOKEN\n",
    "print('Artifacts ->', ART)\n",
))

cells.append(code(
    "#@title 3) System audio deps (ffmpeg + libsndfile, for Whisper / audio I/O)\n",
    "!apt-get -qq install -y ffmpeg libsndfile1 > /dev/null && echo 'ffmpeg + libsndfile ready'\n",
))

cells.append(code(
    "#@title 4) Get the project source (git clone, or copy from Drive)\n",
    "import os\n",
    "os.chdir('/content')\n",
    "if os.path.isdir('/content/s2st'):\n",
    "    os.chdir('/content/s2st'); os.system('git pull')\n",
    "elif GIT_REPO_URL and 'ledinhminhquan' not in GIT_REPO_URL:\n",
    "    os.system(f'git clone -b {GIT_BRANCH} {GIT_REPO_URL} /content/s2st'); os.chdir('/content/s2st')\n",
    "else:\n",
    "    drive_src = f'/content/drive/MyDrive/{DRIVE_SUBDIR}/s2st'\n",
    "    if os.path.isdir(drive_src):\n",
    "        os.system(f'cp -r {drive_src} /content/s2st'); os.chdir('/content/s2st')\n",
    "    else:\n",
    "        raise SystemExit('Set GIT_REPO_URL to your repo, or upload the project to Drive at ' + drive_src)\n",
    "print('cwd =', os.getcwd()); print(sorted(os.listdir('.'))[:20])\n",
))

cells.append(code(
    "#@title 5) Install dependencies (Colab-safe: NEVER reinstall torch)\n",
    "!pip -q install -r requirements_colab.txt\n",
    "!pip -q install -e . --no-deps\n",
    "print('deps installed')\n",
))

cells.append(code(
    "#@title 6) Verify environment + performance knobs (TF32)\n",
    "import torch\n",
    "print('torch', torch.__version__, '| CUDA', torch.cuda.is_available())\n",
    "if torch.cuda.is_available():\n",
    "    torch.backends.cuda.matmul.allow_tf32 = True\n",
    "    torch.backends.cudnn.allow_tf32 = True\n",
    "    print('GPU:', torch.cuda.get_device_name(0))\n",
    "import s2st, transformers, datasets\n",
    "print('s2st', s2st.__version__, '| transformers', transformers.__version__)\n",
))

cells.append(code(
    "#@title 7) Auto GPU profile (MT fine-tune batch + precision; eff. batch ~32)\n",
    "import torch\n",
    "name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'\n",
    "n = name.upper()\n",
    "if 'H100' in n:     BATCH, ACC = 32, 1\n",
    "elif 'A100' in n:   BATCH, ACC = 16, 2\n",
    "elif 'L4' in n:     BATCH, ACC = 8,  4\n",
    "elif 'T4' in n:     BATCH, ACC = 4,  8\n",
    "else:               BATCH, ACC = 4,  8\n",
    "if any(k in MT_BASE.lower() for k in ('600m','nllb','mbart','madlad','large')): BATCH = max(2, BATCH // 2)\n",
    "BF16 = torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False\n",
    "FP16 = (not BF16) and torch.cuda.is_available()\n",
    "TF32 = ('H100' in n or 'A100' in n or 'L4' in n)\n",
    "print(f'GPU={name} -> batch={BATCH} grad_accum={ACC} precision={\"bf16\" if BF16 else (\"fp16\" if FP16 else \"fp32\")}')\n",
))

cells.append(code(
    "#@title 8) Write the Colab training config  (configs/train_colab.yaml)\n",
    "import yaml, os\n",
    "cfg = {\n",
    "  'project_title': 'Speech-to-Speech Translation System', 'author': 'Le Dinh Minh Quan', 'student_id': '23127460',\n",
    "  'data': {'st_dataset': ST_DATASET, 'st_config': ST_CONFIG, 'mt_dataset': MT_DATASET, 'mt_config': MT_CONFIG,\n",
    "           'eval_dataset': 'google/fleurs', 'src_lang': SRC_LANG, 'tgt_lang': TGT_LANG, 'use_hf': True,\n",
    "           'max_train_samples': int(MAX_TRAIN_SAMPLES), 'max_eval_samples': 2000, 'seed': 42},\n",
    "  'asr': {'model': ASR_MODEL, 'language': SRC_LANG, 'enabled': True},\n",
    "  'mt': {'base_model': MT_BASE, 'src_lang': SRC_LANG, 'tgt_lang': TGT_LANG, 'max_source_length': 128,\n",
    "         'max_target_length': 128, 'num_beams': 4, 'num_train_epochs': int(EPOCHS), 'learning_rate': 3.0e-5,\n",
    "         'per_device_train_batch_size': int(BATCH), 'label_smoothing': 0.1,\n",
    "         'bf16': bool(BF16), 'fp16': bool(FP16), 'tf32': bool(TF32), 'eval_steps': 500, 'save_steps': 500},\n",
    "  'tts': {'backend': 'auto', 'sample_rate': 16000},\n",
    "  'agent': {'asr_min_confidence': 0.55, 'verify_min_chrf': 0.30, 'min_final_confidence': 0.4},\n",
    "}\n",
    "os.makedirs('configs', exist_ok=True)\n",
    "yaml.safe_dump(cfg, open('configs/train_colab.yaml','w'), sort_keys=False)\n",
    "print(open('configs/train_colab.yaml').read())\n",
))

cells.append(code(
    "#@title 9) Sanity-check the datasets (streaming probe)\n",
    "!PYTHONPATH=src python -m s2st.cli --config configs/train_colab.yaml data\n",
))

cells.append(md(
    "## ONE BUTTON - autopilot (resume-safe)\n",
    "Persists the dictionary baseline, fine-tunes the MT core, evaluates chrF/BLEU vs baselines, runs\n",
    "error analysis + a latency benchmark, and writes **report.pdf + slides.pptx + grading + bundle**.\n",
    "Re-run to resume from the last checkpoint.\n",
))

cells.append(code(
    "#@title 10) ONE BUTTON autopilot  (re-run to resume)\n",
    "import os\n",
    "if RUN_AUTOPILOT:\n",
    "    os.system('PYTHONPATH=src python -m s2st.cli --config configs/train_colab.yaml autopilot '\n",
    "              f'--limit {int(MAX_TRAIN_SAMPLES)}')\n",
    "else:\n",
    "    print('RUN_AUTOPILOT is off - use the individual steps below.')\n",
))

cells.append(md("## Individual steps (optional) - idempotent + resume-safe\n"))

cells.append(code(
    "#@title 11a) Fine-tune the MT core (resumes from the last checkpoint)\n",
    "!PYTHONPATH=src python -m s2st.cli --config configs/train_colab.yaml train-mt --limit $MAX_TRAIN_SAMPLES --base-model \"$MT_BASE\"\n",
))

cells.append(code(
    "#@title 11b) Baseline + evaluate (chrF/BLEU vs zero-shot/dictionary/identity) + tune\n",
    "!PYTHONPATH=src python -m s2st.cli --config configs/train_colab.yaml train-baseline\n",
    "!PYTHONPATH=src python -m s2st.cli --config configs/train_colab.yaml evaluate\n",
    "!PYTHONPATH=src python -m s2st.cli --config configs/train_colab.yaml tune\n",
))

cells.append(code(
    "#@title 12) Diagnostics: eval summary + model metadata\n",
    "import json, glob, os\n",
    "rd = os.path.join(os.environ['S2ST_ARTIFACTS_DIR'], 'runs', 'eval', 'latest.json')\n",
    "if os.path.exists(rd):\n",
    "    print(json.dumps(json.load(open(rd)).get('summary', {}), indent=2))\n",
    "for m in glob.glob(os.path.join(os.environ['S2ST_ARTIFACTS_DIR'], 'models', 'mt', '*', 'model_meta.json')):\n",
    "    print(m); print(json.dumps(json.load(open(m)), indent=2)[:500])\n",
))

cells.append(md("## Test the trained model\n"))

cells.append(code(
    "#@title 13) Translate text + (optional) speech with the trained MT core\n",
    "!PYTHONPATH=src python -m s2st.cli --config configs/train_colab.yaml translate --text \"Le president a signe un nouvel accord commercial.\"\n",
    "print('\\n--- to translate an audio file (uncomment + point at a .wav/.mp3 in the source language) ---')\n",
    "# !PYTHONPATH=src python -m s2st.cli --config configs/train_colab.yaml translate --audio /content/sample.wav --synth\n",
))

cells.append(code(
    "#@title 14) Locate deliverables (report.pdf + slides.pptx + bundle)\n",
    "import glob, os\n",
    "base = os.environ['S2ST_ARTIFACTS_DIR']\n",
    "for pat in ['submission/*/report.pdf', 'submission/*/slides.pptx', 'submission/*/submission_bundle.zip']:\n",
    "    for f in glob.glob(os.path.join(base, pat)):\n",
    "        print(round(os.path.getsize(f)/1024, 1), 'KB', f)\n",
))

cells.append(code(
    "#@title 15) (Optional) Serve the API + Gradio demo\n",
    "# !PYTHONPATH=src python -m s2st.cli --config configs/infer.yaml serve --ui --port 7860\n",
    "print('Uncomment to serve. On Colab add a tunnel (e.g. cloudflared) to expose :7860.')\n",
))

cells.append(md(
    "## Final checklist\n",
    "- [ ] GPU profile picked a sensible batch/precision\n",
    "- [ ] `train-mt` wrote `models/mt/<version>/`; `train-baseline` wrote `dictionary_mt.json`\n",
    "- [ ] `evaluate` shows the fine-tuned MT core **beating the zero-shot / dictionary / identity** baselines on **chrF**\n",
    "- [ ] (optional) ASR-BLEU on a held-out FLEURS slice for the full speech->speech pipeline\n",
    "- [ ] `report.pdf` + `slides.pptx` + `submission_bundle.zip` exist under `artifacts/submission/`\n",
    "- [ ] Remember: low-confidence output is **flagged for human review**; CoVoST2/MMS/Seamless are CC-BY-NC (non-commercial)\n",
))


def main():
    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "toc_visible": True},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    out = Path(__file__).resolve().parent / NB
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    json.loads(out.read_text(encoding="utf-8"))
    print(f"wrote {out}  ({len(cells)} cells)")


if __name__ == "__main__":
    main()
