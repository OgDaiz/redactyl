"""Settings, from environment variables (REDACTYL_*) or a TOML file."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field, fields
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib


@dataclass
class Settings:
    host: str = "127.0.0.1"
    port: int = 8787
    openai_upstream: str = "https://api.openai.com/v1"
    anthropic_upstream: str = "https://api.anthropic.com/v1"
    model_dir: str | None = None
    threshold: float = 0.5
    mode: str = "tag"                       # "tag" | "synthetic"
    disabled: list[str] = field(default_factory=list)   # rule names or entity types to skip
    allow: list[str] = field(default_factory=list)      # literal values never to redact
    fail_closed: bool = True                # refuse requests if detection crashes
    passthrough_unknown: bool = False       # forward POSTs to routes we don't understand
    timeout: float = 600.0
    log_level: str = "info"

    @classmethod
    def load(cls, path: str | os.PathLike[str] | None = None, **overrides) -> "Settings":
        data: dict = {}
        path = path or os.environ.get("REDACTYL_CONFIG")
        if path:
            data.update(tomllib.loads(Path(path).read_text(encoding="utf-8")))
        for f in fields(cls):
            env = os.environ.get(f"REDACTYL_{f.name.upper()}")
            if env is None:
                continue
            if f.type in ("int",) or isinstance(f.default, int) and not isinstance(f.default, bool):
                data[f.name] = int(env)
            elif isinstance(f.default, bool):
                data[f.name] = env.lower() in ("1", "true", "yes", "on")
            elif isinstance(f.default, float):
                data[f.name] = float(env)
            elif f.name in ("disabled", "allow"):
                data[f.name] = [x.strip() for x in env.split(",") if x.strip()]
            else:
                data[f.name] = env
        data.update({k: v for k, v in overrides.items() if v is not None})
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown settings: {sorted(unknown)}")
        s = cls(**data)
        if s.mode not in ("tag", "synthetic"):
            raise ValueError("mode must be 'tag' or 'synthetic'")
        return s
