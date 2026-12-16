"""Redact text into placeholders, and rehydrate responses back into real values."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, OrderedDict
from typing import Iterable

from .detectors import Ensemble, resolve_overlaps
from .entities import Entity, Span
from .vault import BARE_TAG_RE, TAG_RE, Vault

_MIN_PROPAGATE_LEN = 3


class _SpanCache:
    """Chat clients resend the whole history every turn; don't re-run the model on it."""

    def __init__(self, size: int = 4096):
        self.size = size
        self._d: OrderedDict[str, list[Span]] = OrderedDict()

    def get_or(self, text: str, fn) -> list[Span]:
        k = hashlib.blake2b(text.encode("utf-8", "surrogatepass"), digest_size=16).hexdigest()
        if k in self._d:
            self._d.move_to_end(k)
            return self._d[k]
        v = fn(text)
        self._d[k] = v
        if len(self._d) > self.size:
            self._d.popitem(last=False)
        return v


class Redactor:
    def __init__(self, detector: Ensemble, mode: str = "tag", cache_size: int = 4096):
        if mode not in ("tag", "synthetic"):
            raise ValueError("mode must be 'tag' or 'synthetic'")
        self.detector = detector
        self.mode = mode
        self._cache = _SpanCache(cache_size)

    def new_vault(self, seed: int | None = None) -> Vault:
        return Vault(mode=self.mode, seed=seed)

    def detect(self, text: str) -> list[Span]:
        return self._cache.get_or(text, self.detector.detect)

    def redact_many(self, texts: list[str], vault: Vault) -> tuple[list[str], Counter[str]]:
        """Redact several strings that belong to one request with one shared vault.

        Placeholders are numbered in order of first appearance, so as the chat
        history grows, earlier turns keep the same placeholders: redaction is
        stable from request to request (and provider prompt caching keeps working).
        """
        for t in texts:
            vault.reserve_from(t)
        spans_per = [self.detect(t) for t in texts]
        for t, spans in zip(texts, spans_per):
            for sp in spans:
                vault.placeholder_for(sp.entity, sp.text(t))

        # Anything found once is redacted everywhere it appears, even where a
        # detector missed it (e.g. a name mentioned again without context).
        known = [(v, e) for v, e in vault.known_values() if len(v) >= _MIN_PROPAGATE_LEN]
        prop_re = None
        if known:
            known.sort(key=lambda x: -len(x[0]))
            ent_of = {v.casefold(): e for v, e in known}
            prop_re = re.compile(
                "|".join(rf"(?<!\w){re.escape(v)}(?!\w)" for v, _ in known), re.IGNORECASE
            )

        out: list[str] = []
        counts: Counter[str] = Counter()
        for t, spans in zip(texts, spans_per):
            all_spans = list(spans)
            if prop_re is not None:
                for m in prop_re.finditer(t):
                    # lowest priority: a detector's own (usually longer) span wins on overlap
                    all_spans.append(Span(m.start(), m.end(), ent_of[m.group(0).casefold()], 1.0, "propagated"))
                all_spans = resolve_overlaps(all_spans)
            out.append(self._apply(t, all_spans, vault, counts))
        return out, counts

    def redact(self, text: str, vault: Vault | None = None) -> tuple[str, Vault]:
        vault = vault or self.new_vault()
        (red,), _ = self.redact_many([text], vault)
        return red, vault

    @staticmethod
    def _apply(text: str, spans: Iterable[Span], vault: Vault, counts: Counter[str]) -> str:
        parts: list[str] = []
        pos = 0
        for sp in sorted(spans, key=lambda s: s.start):
            parts.append(text[pos : sp.start])
            parts.append(vault.placeholder_for(sp.entity, sp.text(text)))
            counts[sp.entity.value] += 1
            pos = sp.end
        parts.append(text[pos:])
        return "".join(parts)


# --------------------------------------------------------------------------- #
# rehydration
# --------------------------------------------------------------------------- #


def _json_escape(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)[1:-1]


class Rehydrator:
    """Swap placeholders in an LLM response back to the real values.

    Tolerant of what LLMs do to placeholders: ``[PERSON_1]``, ``[person_1]``,
    ``[PERSON 1]``, ``[ PERSON-1 ]`` and bare ``PERSON_1`` all resolve.
    Unknown placeholders are left untouched.
    """

    def __init__(self, vault: Vault):
        self.vault = vault
        surf = vault.surfaces()
        self._surfaces = surf
        self._surf_re = (
            re.compile("|".join(rf"(?<!\w){re.escape(s)}(?!\w)" for s in sorted(surf, key=len, reverse=True)))
            if surf
            else None
        )
        self.max_surface = max((len(s) for s in surf), default=0)

    def __call__(self, text: str, json_escape: bool = False) -> str:
        return self.rehydrate(text, json_escape)

    def rehydrate(self, text: str, json_escape: bool = False) -> str:
        if not self.vault or not text:
            return text
        enc = _json_escape if json_escape else (lambda s: s)

        def tag_sub(m: re.Match[str]) -> str:
            real = self.vault.lookup_tag(m.group(1), m.group(2))
            return enc(real) if real is not None else m.group(0)

        def bare_sub(m: re.Match[str]) -> str:
            if m.group(1) not in _ENTITY_VALUES:
                return m.group(0)
            real = self.vault.lookup_tag(m.group(1), m.group(2))
            return enc(real) if real is not None else m.group(0)

        text = TAG_RE.sub(tag_sub, text)
        text = BARE_TAG_RE.sub(bare_sub, text)
        if self._surf_re is not None:
            text = self._surf_re.sub(lambda m: enc(self._surfaces[m.group(0)]), text)
        return text


_ENTITY_VALUES = frozenset(e.value for e in Entity)
