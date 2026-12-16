"""Contextual detector: a small token-classification model run with ONNX Runtime.

The runtime needs only `onnxruntime` + `tokenizers` (no PyTorch), so the proxy
stays light and CPU-only. A model directory contains:

    model.onnx        token classifier (int8-quantized by training/export_onnx.py)
    tokenizer.json    Hugging Face fast tokenizer
    labels.json       ["O", "B-PERSON", "I-PERSON", ...]
"""

from __future__ import annotations

import json
import re
import os
from pathlib import Path

import numpy as np

from ..entities import Entity, Span


class ModelDetector:
    name = "model"

    def __init__(
        self,
        model_dir: str | os.PathLike[str],
        threshold: float = 0.5,
        max_length: int = 256,
        stride: int = 64,
        threads: int | None = None,
    ):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        d = Path(model_dir)
        onnx_path = d / "model.int8.onnx" if (d / "model.int8.onnx").exists() else d / "model.onnx"
        self.labels: list[str] = json.loads((d / "labels.json").read_text(encoding="utf-8"))
        self.tokenizer = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}
        self.threshold = threshold
        self.max_length = max_length
        self.stride = stride
        self.cls_id = self.tokenizer.token_to_id("[CLS]")
        self.sep_id = self.tokenizer.token_to_id("[SEP]")
        if self.cls_id is None:  # BPE-style tokenizers (RoBERTa/ModernBERT)
            self.cls_id = self.tokenizer.token_to_id("<s>")
            self.sep_id = self.tokenizer.token_to_id("</s>")

    # ------------------------------------------------------------------ #

    def _run(self, ids: list[int]) -> np.ndarray:
        arr = np.array([[self.cls_id, *ids, self.sep_id]], dtype=np.int64)
        feeds = {"input_ids": arr}
        if "attention_mask" in self.input_names:
            feeds["attention_mask"] = np.ones_like(arr)
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.zeros_like(arr)
        logits = self.session.run(None, feeds)[0][0, 1:-1]
        e = np.exp(logits - logits.max(-1, keepdims=True))
        return e / e.sum(-1, keepdims=True)

    def detect(self, text: str) -> list[Span]:
        if not text.strip():
            return []
        enc = self.tokenizer.encode(text, add_special_tokens=False)
        ids, offsets = enc.ids, enc.offsets
        n = len(ids)
        if n == 0:
            return []
        window = self.max_length - 2
        probs = np.zeros((n, len(self.labels)), dtype=np.float32)
        counts = np.zeros((n, 1), dtype=np.float32)
        start = 0
        while True:
            end = min(start + window, n)
            probs[start:end] += self._run(ids[start:end])
            counts[start:end] += 1
            if end == n:
                break
            start = end - self.stride
        probs /= counts
        return self._decode(text, probs, offsets)

    def _decode(self, text: str, probs: np.ndarray, offsets: list[tuple[int, int]]) -> list[Span]:
        spans: list[Span] = []
        cur_ent: str | None = None
        cur_start = cur_end = 0
        cur_scores: list[float] = []

        def flush() -> None:
            nonlocal cur_ent
            if cur_ent is not None:
                score = float(np.mean(cur_scores))
                if score >= self.threshold:
                    s, e = cur_start, cur_end
                    while s < e and text[s].isspace():
                        s += 1
                    while e > s and text[e - 1] in " \t\n.,;:!?)\"'":
                        e -= 1
                    if e > s:
                        spans.append(Span(s, e, Entity(cur_ent), score, "model"))
            cur_ent = None

        for i, (s, e) in enumerate(offsets):
            if s == e:
                continue
            k = int(probs[i].argmax())
            label = self.labels[k]
            if label == "O":
                flush()
                continue
            prefix, ent = label.split("-", 1)
            continues_word = i > 0 and offsets[i - 1][1] == s
            if cur_ent == ent and (prefix == "I" or continues_word):
                cur_end = e
                cur_scores.append(float(probs[i, k]))
            else:
                flush()
                cur_ent, cur_start, cur_end, cur_scores = ent, s, e, [float(probs[i, k])]
        flush()
        return self._snap_to_words(text, spans)

    @staticmethod
    def _snap_to_words(text: str, spans: list[Span]) -> list[Span]:
        """Extend spans that end mid-word (sub-token boundary) to the full word."""
        out = []
        for sp in spans:
            s, e = sp.start, sp.end
            while s > 0 and text[s - 1].isalnum():
                s -= 1
            while e < len(text) and text[e].isalnum():
                e += 1
            if sp.entity is Entity.PERSON:
                s = _trim_person_prefix(text, s, e)
            elif sp.entity is Entity.ADDRESS:
                e = _trim_address_suffix(text, s, e)
            if e - s < 2:  # single characters ("I") are noise, never useful PII
                continue
            out.append(Span(s, e, sp.entity, sp.score, sp.source))
        return out


# Words the model sometimes pulls into a name span: "coworker Yusuf", "yo jake", "Pastor Okeke".
# The title/role itself is not identifying, so leave it visible to the LLM.
_LEAD_WORDS = frozenset(
    """employee coworker co-worker colleague manager boss client customer patient pt tenant landlord
    applicant candidate witness doctor dr dr. mr mr. mrs mrs. ms ms. miss mx prof prof. professor sir madam
    pastor rev rev. reverend father mother sister brother aunt auntie uncle cousin grandma grandpa granny
    nana mum mom dad son daughter wife husband girlfriend boyfriend friend partner baby chief engr engr.
    alhaji alhaja mallam yo hey hi hello dear thanks thank to from cc my our your his her their the""".split()
)


_ADDRESS_WORDS = frozenset(
    """street st road rd avenue ave lane ln way close crescent drive dr court ct place pl boulevard blvd
    terrace square sq estate layout phase apt apartment flat suite unit floor block plot house rue
    strasse straße calle via north south east west""".split()
)


def _trim_address_suffix(text: str, s: int, e: int) -> int:
    """'5 Opebi Road takes' -> '5 Opebi Road' (unless the whole text is lowercase)."""
    if text.islower():
        return e
    while True:
        m = re.search(r"\s+([a-z][a-z'-]*)$", text[s:e])
        if not m or m.group(1) in _ADDRESS_WORDS:
            return e
        e = s + m.start()


def _trim_person_prefix(text: str, s: int, e: int) -> int:
    while True:
        m = re.match(r"([^\s]+)\s+", text[s:e])
        if not m:
            return s
        word = m.group(1)
        rest = text[s + m.end() : e]
        if word.casefold() in _LEAD_WORDS or (word[:1].islower() and rest[:1].isupper()):
            s += m.end()
        else:
            return s
