"""Detectors find sensitive spans; `Ensemble` merges their output."""

from __future__ import annotations

import logging
from typing import Iterable, Protocol

from ..entities import Span
from .rules import PRIORITY, RuleDetector

log = logging.getLogger("redactyl")


class Detector(Protocol):
    name: str

    def detect(self, text: str) -> list[Span]: ...


def resolve_overlaps(spans: Iterable[Span]) -> list[Span]:
    """Keep a non-overlapping set: secrets beat rules beat the model, then longer wins."""
    ranked = sorted(spans, key=lambda s: (-PRIORITY.get(s.source, 0), -len(s), -s.score, s.start))
    kept: list[Span] = []
    for sp in ranked:
        if all(sp.end <= k.start or sp.start >= k.end for k in kept):
            kept.append(sp)
    return sorted(kept, key=lambda s: s.start)


class Ensemble:
    def __init__(self, detectors: list[Detector], allow: Iterable[str] = ()):
        self.detectors = detectors
        self.allow = {a.casefold() for a in allow}

    def detect(self, text: str) -> list[Span]:
        found: list[Span] = []
        for d in self.detectors:
            found.extend(d.detect(text))
        spans = resolve_overlaps(found)
        if self.allow:
            spans = [s for s in spans if s.text(text).casefold() not in self.allow]
        return spans


def build_detector(
    model_dir: str | None = None,
    threshold: float = 0.5,
    disabled: Iterable[str] = (),
    allow: Iterable[str] = (),
) -> Ensemble:
    detectors: list[Detector] = [RuleDetector(disabled=disabled)]
    if model_dir:
        from .model import ModelDetector

        detectors.append(ModelDetector(model_dir, threshold=threshold))
    else:
        log.warning("No model configured: running rules only (names, addresses and health terms will NOT be caught).")
    return Ensemble(detectors, allow=allow)


__all__ = ["Detector", "Ensemble", "RuleDetector", "build_detector", "resolve_overlaps"]
