"""Command-line interface — the single entrypoint for the s2st system.

    s2st <command> [options]

Commands: data, train-mt, train-baseline, tune, evaluate, translate, transcribe,
demo-agent, serve, benchmark, error-analysis, monitor-log, generate-report,
generate-slides, autopilot, grade.

All console output is ASCII-only (Windows cp1252 safe); stdout stays pipeable JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from .config import AppConfig, ensure_dirs, load_config
from .logging_utils import get_logger

logger = get_logger(__name__)

TITLE = "Speech-to-Speech Translation System"
AUTHOR = "Le Dinh Minh Quan"


def _load(args) -> AppConfig:
    cfg = load_config(args.config) if getattr(args, "config", None) else AppConfig()
    ensure_dirs()
    return cfg


def _read_text(val: str) -> str:
    if not val:
        return ""
    p = Path(val)
    return p.read_text(encoding="utf-8").strip() if p.exists() and p.suffix in (".txt", ".md") else val


def cmd_data(args):
    from .data.download_dataset import download_all
    print(json.dumps(download_all(_load(args)), indent=2, ensure_ascii=False))


def cmd_train_mt(args):
    from .training.train_mt import train_mt
    print(json.dumps(train_mt(_load(args), limit=args.limit, base_model=args.base_model), indent=2))


def cmd_train_baseline(args):
    from .training.train_baseline import train_baseline
    print(json.dumps(train_baseline(_load(args), limit=args.limit), indent=2, ensure_ascii=False))


def cmd_tune(args):
    from .training.tune import tune
    print(json.dumps(tune(_load(args), load_model=not args.fast), indent=2))


def cmd_evaluate(args):
    from .training.evaluate import evaluate
    print(json.dumps(evaluate(_load(args), load_model=not args.fast).get("summary", {}), indent=2, ensure_ascii=False))


def cmd_translate(args):
    from .agent.s2st_agent import S2STAgent
    agent = S2STAgent(_load(args), load_model=not args.fast)
    is_audio = args.audio or None
    source = args.audio if args.audio else _read_text(args.text)
    job = agent.run(source, is_audio=is_audio, synth=args.synth, save=not args.no_save)
    print(json.dumps(job.to_dict(), indent=2, ensure_ascii=False))


def cmd_transcribe(args):
    from .asr.transcriber import transcribe_input
    res = transcribe_input(args.audio, _load(args).asr, is_audio=True)
    print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))


def cmd_demo_agent(args):
    from .agent.s2st_agent import S2STAgent
    from .data import samples
    agent = S2STAgent(_load(args), load_model=not args.fast)
    for p in samples.pairs()[:6]:
        job = agent.run(p["src"], is_audio=False, synth=False, save=False)
        sd = job.to_dict()
        print(f"\nFR: {p['src']}")
        print(f"  -> {sd['translation']}")
        print(f"  gold: {p['tgt']}")
        print(f"  conf={sd['confidence']} needs_review={sd['needs_review']} "
              f"decisions={[(d['id'],d['branch']) for d in sd['decisions']]}")


def cmd_serve(args):
    import os
    import uvicorn
    if args.config:
        os.environ["S2ST_INFER_CONFIG"] = str(args.config)
    target = "s2st.api.app_combined:app" if args.ui else "s2st.api.main:app"
    uvicorn.run(target, host=args.host, port=args.port, reload=False)


def cmd_benchmark(args):
    from .analysis.latency import benchmark
    print(json.dumps(benchmark(_load(args), n=args.n, warmup=args.warmup), indent=2))


def cmd_error_analysis(args):
    from .analysis.error_analysis import error_analysis
    print(json.dumps(error_analysis(_load(args)), indent=2, ensure_ascii=False))


def cmd_monitor_log(args):
    from .monitoring.drift_report import monitoring_report
    print(json.dumps(monitoring_report(_load(args), log_path=args.log), indent=2))


def cmd_generate_report(args):
    from .autoreport.report_pdf import generate_report
    print("Report ->", generate_report(_load(args), title=args.title, author=args.author))


def cmd_generate_slides(args):
    from .autoreport.slides_pptx import generate_slides
    print("Slides ->", generate_slides(_load(args), title=args.title, author=args.author))


def cmd_autopilot(args):
    from .automation.autopilot import run_autopilot
    print(json.dumps(run_autopilot(_load(args), title=args.title, author=args.author,
                                   train=not args.no_train, limit=args.limit), indent=2))


def cmd_grade(args):
    from .grading.checklist import build_checklist
    repo = Path(args.repo) if args.repo else Path(__file__).resolve().parents[2]
    print(json.dumps(build_checklist(repo), indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="s2st", description=TITLE)
    p.add_argument("--config", help="Path to a YAML config")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("data", help="prefetch/sanity-check the datasets (streaming probes)")
    sp.set_defaults(func=cmd_data)
    sp = sub.add_parser("train-mt", help="fine-tune the MT core (Seq2SeqTrainer, chrF/BLEU)")
    sp.add_argument("--limit", type=int, default=None); sp.add_argument("--base-model", default=None)
    sp.set_defaults(func=cmd_train_mt)
    sp = sub.add_parser("train-baseline", help="persist the dictionary MT baseline (no GPU)")
    sp.add_argument("--limit", type=int, default=None); sp.set_defaults(func=cmd_train_baseline)
    sp = sub.add_parser("tune", help="decoding-parameter search (num_beams)")
    sp.add_argument("--fast", action="store_true"); sp.set_defaults(func=cmd_tune)
    sp = sub.add_parser("evaluate", help="MT chrF/BLEU vs baselines + agent demo")
    sp.add_argument("--fast", action="store_true"); sp.set_defaults(func=cmd_evaluate)
    sp = sub.add_parser("translate", help="translate text (or audio with --audio) end-to-end")
    sp.add_argument("--text", default=""); sp.add_argument("--audio", default="")
    sp.add_argument("--synth", action="store_true"); sp.add_argument("--no-save", action="store_true")
    sp.add_argument("--fast", action="store_true"); sp.set_defaults(func=cmd_translate)
    sp = sub.add_parser("transcribe", help="ASR only (audio -> transcript)")
    sp.add_argument("--audio", required=True); sp.set_defaults(func=cmd_transcribe)
    sp = sub.add_parser("demo-agent", help="run the cascade agent on the seed pairs")
    sp.add_argument("--fast", action="store_true"); sp.set_defaults(func=cmd_demo_agent)
    sp = sub.add_parser("serve", help="start the FastAPI server (+ --ui for the Gradio demo)")
    sp.add_argument("--host", default="0.0.0.0"); sp.add_argument("--port", type=int, default=8000)
    sp.add_argument("--ui", action="store_true"); sp.set_defaults(func=cmd_serve)
    sp = sub.add_parser("benchmark", help="latency benchmark of the cascade agent")
    sp.add_argument("--n", type=int, default=20); sp.add_argument("--warmup", type=int, default=2)
    sp.set_defaults(func=cmd_benchmark)
    sp = sub.add_parser("error-analysis", help="per-pair translation error analysis")
    sp.set_defaults(func=cmd_error_analysis)
    sp = sub.add_parser("monitor-log", help="production monitoring report from the request log")
    sp.add_argument("--log", default=None); sp.set_defaults(func=cmd_monitor_log)
    sp = sub.add_parser("generate-report", help="generate the PDF report")
    sp.add_argument("--title", default=TITLE); sp.add_argument("--author", default=AUTHOR)
    sp.set_defaults(func=cmd_generate_report)
    sp = sub.add_parser("generate-slides", help="generate the PPTX slides")
    sp.add_argument("--title", default=TITLE); sp.add_argument("--author", default=AUTHOR)
    sp.set_defaults(func=cmd_generate_slides)
    sp = sub.add_parser("autopilot", help="one-button: train -> eval -> analysis -> report+slides")
    sp.add_argument("--title", default=TITLE); sp.add_argument("--author", default=AUTHOR)
    sp.add_argument("--no-train", action="store_true"); sp.add_argument("--limit", type=int, default=None)
    sp.set_defaults(func=cmd_autopilot)
    sp = sub.add_parser("grade", help="rubric completeness self-check")
    sp.add_argument("--repo", default=None); sp.set_defaults(func=cmd_grade)
    return p


def main(argv: Optional[list] = None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
