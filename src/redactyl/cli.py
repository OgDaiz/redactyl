"""Command line: `redactyl serve` runs the proxy, `redactyl redact` tries the detector."""

from __future__ import annotations

import argparse
import json
import logging
import sys

from . import __version__


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", help="TOML config file (env vars REDACTYL_* also work)")
    p.add_argument("--model", dest="model_dir", help="directory with model.onnx, tokenizer.json, labels.json")
    p.add_argument("--mode", choices=["tag", "synthetic"], help="placeholder style (default: tag)")
    p.add_argument("--threshold", type=float, help="model confidence threshold (default 0.5)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="redactyl", description="Local PII/secret redacting proxy for LLM APIs")
    ap.add_argument("--version", action="version", version=f"redactyl {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="run the proxy")
    _add_common(s)
    s.add_argument("--host")
    s.add_argument("--port", type=int)
    s.add_argument("--openai-upstream")
    s.add_argument("--anthropic-upstream")

    r = sub.add_parser("redact", help="redact text from an argument or stdin and print it")
    _add_common(r)
    r.add_argument("text", nargs="?", help="text to redact (default: read stdin)")
    r.add_argument("--json", action="store_true", help="print JSON including detected spans")

    d = sub.add_parser("download-model", help="download the released model (~41 MB) to the local cache")
    d.add_argument("--dest", help="where to put it (default: ~/.cache/redactyl/models/<name>)")

    a = ap.parse_args(argv)
    if a.cmd == "download-model":
        from .download import download_model

        path = download_model(a.dest)
        print(path)
        return 0

    from .config import Settings
    from .download import default_model_dir

    overrides = {k: getattr(a, k, None) for k in ("model_dir", "mode", "threshold", "host", "port",
                                                     "openai_upstream", "anthropic_upstream")}
    settings = Settings.load(a.config, **overrides)
    if settings.model_dir is None and (default_model_dir() / "labels.json").exists():
        settings.model_dir = str(default_model_dir())  # picked up after `redactyl download-model`
    logging.basicConfig(level=settings.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if a.cmd == "serve":
        import uvicorn

        from .proxy import create_app

        app = create_app(settings)
        print(f"redactyl {__version__} listening on http://{settings.host}:{settings.port}", file=sys.stderr)
        print(f"  OPENAI_BASE_URL=http://{settings.host}:{settings.port}/openai/v1", file=sys.stderr)
        print(f"  ANTHROPIC_BASE_URL=http://{settings.host}:{settings.port}/anthropic", file=sys.stderr)
        uvicorn.run(app, host=settings.host, port=settings.port, log_level=settings.log_level)
        return 0

    from .detectors import build_detector
    from .redactor import Redactor

    text = a.text if a.text is not None else sys.stdin.read()
    red = Redactor(build_detector(settings.model_dir, settings.threshold, settings.disabled, settings.allow), settings.mode)
    vault = red.new_vault()
    (out,), counts = red.redact_many([text], vault)
    if a.json:
        spans = [{"start": sp.start, "end": sp.end, "entity": sp.entity.value, "score": round(sp.score, 3),
                  "source": sp.source, "text": sp.text(text)} for sp in red.detect(text)]
        print(json.dumps({"redacted": out, "entities": dict(counts), "spans": spans}, indent=2, ensure_ascii=False))
    else:
        print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
