"""Rehydrate a streamed response whose placeholders may be split across chunks.

``[PER`` + ``SON_1]`` must come out as the real name, so we hold back any tail
of the buffer that could still grow into a placeholder, and release it as soon
as it can't.
"""

from __future__ import annotations

import re

from .redactor import Rehydrator

_MAX_TAG = 48
# a tail that might still become "[ENTITY_12]" or a bare "ENTITY_12"
_OPEN_BRACKET_TAIL = re.compile(r"\[[^\[\]\n]{0,%d}$" % _MAX_TAG)
_BARE_TAIL = re.compile(r"(?<![\w])[A-Z][A-Z_]*_?\d{0,4}$")


class StreamRehydrator:
    def __init__(self, rehydrator: Rehydrator, json_escape: bool = False):
        self.r = rehydrator
        self.json_escape = json_escape
        self.buf = ""

    def _hold_from(self, buf: str) -> int:
        cut = len(buf)
        m = _OPEN_BRACKET_TAIL.search(buf)
        if m:
            cut = min(cut, m.start())
        m = _BARE_TAIL.search(buf)
        if m:
            cut = min(cut, m.start())
        # synthetic fakes: hold any suffix that is a prefix of a fake value
        if self.r.max_surface:
            lo = max(0, len(buf) - self.r.max_surface)
            for i in range(lo, len(buf)):
                tail = buf[i:]
                if any(s.startswith(tail) for s in self.r._surfaces):
                    cut = min(cut, i)
                    break
        # a word still being typed could become a whole-word fake ("Ma" -> "Maya")
        return cut

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self.buf += chunk
        cut = self._hold_from(self.buf)
        ready, self.buf = self.buf[:cut], self.buf[cut:]
        return self.r.rehydrate(ready, self.json_escape) if ready else ""

    def flush(self) -> str:
        out, self.buf = self.r.rehydrate(self.buf, self.json_escape), ""
        return out
