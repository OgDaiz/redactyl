"""The vault maps placeholders to the real values for the life of one request.

Two placeholder styles:

* ``tag``       -> ``[PERSON_1]``, ``[EMAIL_2]``. Unambiguous, survives the LLM
                   rewording around it, and tells the LLM what kind of thing it is.
* ``synthetic`` -> realistic fakes (``Maya Okafor``, ``maya.okafor@example.com``).
                   Reads naturally to the LLM; used for names, emails and phones.
                   Every other type still uses tags, because swapping a diagnosis
                   or an API key for a "realistic" one would change the meaning.

Nothing in the vault is ever logged or written to disk.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

from .entities import Entity

TAG_RE = re.compile(r"\[\s*([A-Za-z]+(?:_[A-Za-z]+)*)[ _-]?(\d{1,4})\s*\]")
BARE_TAG_RE = re.compile(r"(?<![\w\[])([A-Z]+(?:_[A-Z]+)*)_(\d{1,4})(?![\w\]])")
_ENTITY_NAMES = {e.value for e in Entity}

_FIRST = (
    "Maya Leon Amara Tobias Ines Kofi Priya Mateo Hana Elias Zara Niko Lena Omar Sade Felix Yara Arjun "
    "Clara Idris Noor Ravi Mila Tariq Esme Kenji Aisha Bruno Freya Dario"
).split()
_LAST = (
    "Okafor Lindqvist Moreau Tanaka Haddad Petrov Alvarez Novak Mensah Kowalski Duarte Rahman Byrne "
    "Ferreira Nakamura Adeyemi Larsen Castillo Varga Osei Brennan Silva Kaur Fischer Abara Romano"
).split()


@dataclass
class Vault:
    mode: str = "tag"
    seed: int | None = None
    to_real: dict[str, str] = field(default_factory=dict)       # placeholder -> real
    _by_value: dict[tuple[str, str], str] = field(default_factory=dict)
    _counters: dict[str, int] = field(default_factory=dict)
    _reserved: set[str] = field(default_factory=set)
    _partials: dict[str, str] = field(default_factory=dict)    # fake first/last name -> real part
    entity_of: dict[str, Entity] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    # -------------------------------------------------------------- #

    def reserve_from(self, text: str) -> None:
        """Never hand out a placeholder that already appears in the user's own text."""
        for m in TAG_RE.finditer(text):
            self._reserved.add(f"[{m.group(1).upper()}_{int(m.group(2))}]")
        if self.mode == "synthetic":
            self._reserved.add(text)  # synthetic fakes are checked by substring below

    def _taken(self, candidate: str) -> bool:
        if candidate in self.to_real:
            return True
        if candidate.startswith("["):
            return candidate in self._reserved
        return any(candidate in r for r in self._reserved)

    def placeholder_for(self, entity: Entity, value: str) -> str:
        key = (entity.value, value.casefold())
        if key in self._by_value:
            return self._by_value[key]
        ph = None
        if self.mode == "synthetic":
            ph = self._synthetic(entity, value)
        if ph is None:
            while True:
                n = self._counters.get(entity.value, 0) + 1
                self._counters[entity.value] = n
                ph = f"[{entity.value}_{n}]"
                if not self._taken(ph):
                    break
        self._by_value[key] = ph
        self.to_real[ph] = value
        self.entity_of[ph] = entity
        return ph

    def _synthetic(self, entity: Entity, value: str) -> str | None:
        for _ in range(50):
            if entity is Entity.PERSON:
                first, last = self._rng.choice(_FIRST), self._rng.choice(_LAST)
                parts = value.split()
                fake = f"{first} {last}" if len(parts) > 1 else first
                if self._taken(fake) or first in self._partials or last in self._partials:
                    continue
                if len(parts) > 1:
                    self._partials[first] = parts[0]
                    self._partials[last] = parts[-1]
                return fake
            if entity is Entity.EMAIL:
                fake = f"{self._rng.choice(_FIRST).lower()}.{self._rng.choice(_LAST).lower()}{self._rng.randint(1, 99)}@example.com"
            elif entity is Entity.PHONE:
                fake = f"+1-555-01{self._rng.randint(0, 99):02d}"  # 555-0100..0199 is reserved for fiction
            else:
                return None
            if not self._taken(fake):
                return fake
        return None

    # -------------------------------------------------------------- #

    def known_values(self) -> list[tuple[str, Entity]]:
        return [(real, self.entity_of[ph]) for ph, real in self.to_real.items()]

    def surfaces(self) -> dict[str, str]:
        """Every literal string that should be swapped back, mapped to its real value."""
        out = {ph: real for ph, real in self.to_real.items() if not ph.startswith("[")}
        out.update(self._partials)
        return out

    def lookup_tag(self, name: str, num: str) -> str | None:
        return self.to_real.get(f"[{name.upper()}_{int(num)}]")

    def __len__(self) -> int:
        return len(self.to_real)

    def __repr__(self) -> str:  # never leak values into logs/tracebacks
        return f"Vault(mode={self.mode!r}, entries={len(self)})"
