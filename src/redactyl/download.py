"""Fetch the released model: `redactyl download-model`."""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

MODEL_NAME = "redactyl-ner-v0.1"
MODEL_URL = f"https://github.com/OgDaiz/redactyl/releases/download/v0.1.0/{MODEL_NAME}.zip"
MODEL_SHA256 = "bdc3f51e8bbbfe155f02ad94e9790c66b3ad7d174c0d3f5d00952586cdb0dc8f"


def default_model_dir() -> Path:
    base = Path(os.environ.get("REDACTYL_HOME", Path.home() / ".cache" / "redactyl"))
    return base / "models" / MODEL_NAME


def download_model(dest: Path | None = None, url: str = MODEL_URL, sha256: str | None = MODEL_SHA256) -> Path:
    dest = Path(dest) if dest else default_model_dir()
    if (dest / "labels.json").exists():
        print(f"model already present at {dest}", file=sys.stderr)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        zpath = Path(tmp) / "model.zip"
        print(f"downloading {url}", file=sys.stderr)
        h = hashlib.sha256()
        with zpath.open("wb") as f:
            if url.startswith("file:"):  # local file (tests, offline mirrors)
                from urllib.request import url2pathname
                from urllib.parse import urlparse

                data = Path(url2pathname(urlparse(url).path)).read_bytes()
                h.update(data)
                f.write(data)
            else:
                # httpx bundles certifi's CA store, which avoids the SSL failures that
                # Python's urllib hits on some Windows machines
                import httpx

                with httpx.stream("GET", url, follow_redirects=True, timeout=60) as r:
                    if r.status_code == 404:
                        raise RuntimeError(f"model not found at {url} (has the release been published?)")
                    r.raise_for_status()
                    for chunk in r.iter_bytes(1 << 20):
                        h.update(chunk)
                        f.write(chunk)
        if sha256 and h.hexdigest() != sha256:
            raise RuntimeError(f"checksum mismatch for {url}: got {h.hexdigest()}")
        out = Path(tmp) / "x"
        with zipfile.ZipFile(zpath) as z:
            for m in z.namelist():  # refuse path traversal
                if Path(m).is_absolute() or ".." in Path(m).parts:
                    raise RuntimeError(f"unsafe path in archive: {m}")
            z.extractall(out)
        inner = next(p.parent for p in out.rglob("labels.json"))
        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(inner), str(dest))
    print(f"model saved to {dest}", file=sys.stderr)
    return dest
