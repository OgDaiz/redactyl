"""Evaluate redactyl: span-level precision/recall/F1 and, more importantly, leak rate.

Leak rate = share of gold sensitive characters that would still be sent to the
cloud LLM. For a privacy tool this matters more than exact span boundaries.

    python training/evaluate.py --model models/redactyl-ner/onnx --data data/test.jsonl
    python training/evaluate.py --model models/redactyl-ner/onnx --data training/eval/realistic.jsonl

Accepted formats per line:
    {"text": ..., "spans": [{"start": 0, "end": 5, "label": "PERSON"}, ...]}
    {"text": ..., "pii": [["Ada Lovelace", "PERSON"], ...]}     (every occurrence counts)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from redactyl.detectors import build_detector  # noqa: E402


def gold_spans(row: dict) -> list[tuple[int, int, str]]:
    if "spans" in row:
        return [(s["start"], s["end"], s["label"]) for s in row["spans"]]
    out = []
    for value, label in row["pii"]:
        for m in re.finditer(re.escape(value), row["text"]):
            out.append((m.start(), m.end(), label))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="ONNX model dir (omit to evaluate rules only)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--show-errors", type=int, default=0)
    a = ap.parse_args()

    det = build_detector(a.model, a.threshold)
    rows = [json.loads(l) for l in Path(a.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    tp, fp, fn = defaultdict(int), defaultdict(int), defaultdict(int)
    gold_chars = leaked_chars = 0
    over_chars = total_chars = 0
    errors = []
    t0 = time.perf_counter()
    for row in rows:
        text = row["text"]
        gold = set(gold_spans(row))
        pred_spans = det.detect(text)
        pred = {(s.start, s.end, s.entity.value) for s in pred_spans}
        # labels the gold set doesn't annotate (e.g. rule types in synthetic data) are not counted as FP
        gold_labels = {g[2] for g in gold} | {"PERSON", "ADDRESS", "MEDICAL_CONDITION", "MEDICATION"}
        for p in pred:
            if p in gold:
                tp[p[2]] += 1
            elif p[2] in gold_labels:
                fp[p[2]] += 1
        for g in gold - pred:
            fn[g[2]] += 1
        covered = set()
        for s in pred_spans:
            covered.update(range(s.start, s.end))
        gchars = set()
        for s, e, _ in gold:
            gchars.update(range(s, e))
        gold_chars += len(gchars)
        leaked = gchars - covered
        leaked_chars += len(leaked)
        over_chars += len(covered - gchars)
        total_chars += len(text)
        if leaked and len(errors) < a.show_errors:
            errors.append((text, sorted(gold - pred), sorted(pred - gold)))
    dt = time.perf_counter() - t0

    labels = sorted(set(tp) | set(fn) | set(fp))
    print(f"{'entity':<24}{'P':>8}{'R':>8}{'F1':>8}{'support':>9}")
    TP = FP = FN = 0
    for l in labels:
        p = tp[l] / max(tp[l] + fp[l], 1)
        r = tp[l] / max(tp[l] + fn[l], 1)
        f = 2 * p * r / max(p + r, 1e-9)
        TP, FP, FN = TP + tp[l], FP + fp[l], FN + fn[l]
        print(f"{l:<24}{p:>8.3f}{r:>8.3f}{f:>8.3f}{tp[l] + fn[l]:>9}")
    p, r = TP / max(TP + FP, 1), TP / max(TP + FN, 1)
    print(f"{'micro (exact spans)':<24}{p:>8.3f}{r:>8.3f}{2 * p * r / max(p + r, 1e-9):>8.3f}{TP + FN:>9}")
    print(f"\nleak rate (sensitive chars NOT redacted): {leaked_chars / max(gold_chars, 1):.2%}")
    print(f"over-redaction (non-sensitive chars redacted): {over_chars / max(total_chars - gold_chars, 1):.2%}")
    print(f"latency: {1000 * dt / max(len(rows), 1):.1f} ms/example on this machine ({len(rows)} examples)")
    for text, missed, extra in errors:
        print("\n---", text[:300].replace("\n", " "), "\n  missed:", [(text[s:e], l) for s, e, l in missed],
              "\n  extra: ", [(text[s:e], l) for s, e, l in extra])


if __name__ == "__main__":
    main()
