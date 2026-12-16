import hashlib
import zipfile

import pytest

from redactyl import download


def _zip(tmp_path, members):
    z = tmp_path / "m.zip"
    with zipfile.ZipFile(z, "w") as f:
        for name, data in members.items():
            f.writestr(name, data)
    return z


def test_download_extract_and_checksum(tmp_path):
    z = _zip(tmp_path, {"redactyl-ner-v0.1/labels.json": "[]", "redactyl-ner-v0.1/tokenizer.json": "{}"})
    sha = hashlib.sha256(z.read_bytes()).hexdigest()
    dest = download.download_model(tmp_path / "out", url=z.as_uri(), sha256=sha)
    assert (dest / "labels.json").read_text() == "[]"
    with pytest.raises(RuntimeError, match="checksum"):
        download.download_model(tmp_path / "out2", url=z.as_uri(), sha256="0" * 64)


def test_rejects_path_traversal(tmp_path):
    z = _zip(tmp_path, {"../evil.txt": "x", "m/labels.json": "[]"})
    with pytest.raises(RuntimeError, match="unsafe"):
        download.download_model(tmp_path / "out", url=z.as_uri(), sha256=None)
