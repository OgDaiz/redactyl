"""Find the user-content strings in OpenAI / Anthropic payloads, and rewrite them.

Rather than hard-coding every API schema, we walk the JSON:

* **requests**: strings under content-bearing keys (``content``, ``text``,
  ``input``, ``prompt``, ``system``, ``instructions``, ``arguments`` ...) are
  redacted, including everything nested below them (tool inputs, tool results).
* **responses**: every string is passed through the rehydrator, except
  structural fields (ids, model names, ...). Only placeholders change.

Thinking / reasoning blocks are left alone in both directions: providers sign
them, and a modified block would be rejected when the client sends it back.
"""

from __future__ import annotations

import copy
from collections import Counter
from typing import Any, Callable

from .redactor import Redactor, Rehydrator
from .vault import Vault

CONTENT_KEYS = frozenset(
    {"content", "text", "input", "prompt", "system", "instructions", "arguments", "output", "messages", "refusal"}
)
STRUCTURAL_KEYS = frozenset(
    {
        "id", "type", "role", "model", "object", "name", "tool_use_id", "tool_call_id", "call_id", "item_id",
        "stop_reason", "finish_reason", "stop_sequence", "signature", "media_type", "cache_control", "status",
        "index", "created", "system_fingerprint", "service_tier", "encrypted_content",
    }
)
# binary-ish payloads: skip (and scanning megabytes of base64 is slow)
OPAQUE_KEYS = frozenset({"image_url", "source", "data", "file_data", "input_audio", "file", "image", "audio"})
OPAQUE_TYPES = frozenset({"thinking", "redacted_thinking", "reasoning", "image", "document", "input_image", "input_file"})
JSON_STRING_KEYS = frozenset({"arguments", "partial_json"})

Path = tuple[Any, ...]


def _collect_request_strings(node: Any, inside: bool, path: Path, out: list[tuple[Path, str]]) -> None:
    if isinstance(node, dict):
        if node.get("type") in OPAQUE_TYPES:
            return
        for k, v in node.items():
            if k in OPAQUE_KEYS or k in STRUCTURAL_KEYS:
                continue
            _collect_request_strings(v, inside or k in CONTENT_KEYS, (*path, k), out)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            _collect_request_strings(v, inside, (*path, i), out)
    elif isinstance(node, str) and inside:
        out.append((path, node))


def _set(root: Any, path: Path, value: Any) -> None:
    for p in path[:-1]:
        root = root[p]
    root[path[-1]] = value


def redact_request(body: dict, redactor: Redactor, vault: Vault) -> tuple[dict, Counter[str]]:
    found: list[tuple[Path, str]] = []
    for k, v in body.items():
        if k in OPAQUE_KEYS or k in STRUCTURAL_KEYS:
            continue
        _collect_request_strings(v, k in CONTENT_KEYS, (k,), found)
    if not found:
        return body, Counter()
    new_texts, counts = redactor.redact_many([s for _, s in found], vault)
    out = copy.deepcopy(body)
    for (path, _), t in zip(found, new_texts):
        _set(out, path, t)
    return out, counts


def rehydrate_obj(node: Any, r: Rehydrator, key: str | None = None) -> Any:
    if isinstance(node, dict):
        if node.get("type") in OPAQUE_TYPES:
            return node
        return {k: (v if k in STRUCTURAL_KEYS else rehydrate_obj(v, r, k)) for k, v in node.items()}
    if isinstance(node, list):
        return [rehydrate_obj(v, r, key) for v in node]
    if isinstance(node, str):
        return r.rehydrate(node, json_escape=key in JSON_STRING_KEYS)
    return node


# --------------------------------------------------------------------------- #
# streaming (SSE)
# --------------------------------------------------------------------------- #

from .stream import StreamRehydrator  # noqa: E402

Event = tuple[str | None, Any]  # (event name, parsed JSON data or raw str)


class StreamTransformer:
    """Rewrites a provider's SSE stream event by event.

    Text deltas are fed through per-block ``StreamRehydrator`` buffers; any
    other event first flushes pending buffers (as synthetic delta events of the
    right shape) and is then rehydrated whole.
    """

    def __init__(self, rehydrator: Rehydrator):
        self.r = rehydrator
        self._bufs: dict[Any, StreamRehydrator] = {}
        self._make: dict[Any, Callable[[str], Event]] = {}

    def _feed(self, key: Any, text: str, json_escape: bool, make: Callable[[str], Event]) -> str:
        b = self._bufs.get(key)
        if b is None:
            b = self._bufs[key] = StreamRehydrator(self.r, json_escape)
        self._make[key] = make
        return b.feed(text)

    def _flush(self, pred: Callable[[Any], bool] = lambda k: True) -> list[Event]:
        out = []
        for k in [k for k in self._bufs if pred(k)]:
            txt = self._bufs.pop(k).flush()
            make = self._make.pop(k)
            if txt:
                out.append(make(txt))
        return out

    # ------------------------------------------------------------------ #

    def process(self, event: str | None, data: Any) -> list[Event]:
        if not isinstance(data, dict):  # e.g. OpenAI's "[DONE]"
            return [*self._flush(), (event, data)]
        etype = data.get("type") or event

        # ---- Anthropic messages ----
        if etype == "content_block_delta":
            d = data.get("delta") or {}
            idx = data.get("index")
            if d.get("type") == "text_delta":
                d["text"] = self._feed(("a", idx), d.get("text", ""), False, self._anthropic_make(event, idx, "text_delta", "text"))
                return [(event, data)] if d["text"] else []
            if d.get("type") == "input_json_delta":
                d["partial_json"] = self._feed(("a", idx), d.get("partial_json", ""), True,
                                               self._anthropic_make(event, idx, "input_json_delta", "partial_json"))
                return [(event, data)] if d["partial_json"] else []
            return [(event, data)]  # thinking / signature deltas pass through untouched
        if etype == "content_block_stop":
            return [*self._flush(lambda k: k == ("a", data.get("index"))), (event, data)]

        # ---- OpenAI Responses API ----
        if isinstance(etype, str) and etype.startswith("response.") and etype.endswith(".delta") and isinstance(data.get("delta"), str):
            json_mode = "arguments" in etype
            key = ("r", etype, data.get("item_id"), data.get("output_index"), data.get("content_index"))
            if "reasoning" in etype:
                return [(event, data)]
            tmpl = {k: v for k, v in data.items() if k not in ("delta", "sequence_number", "obfuscation")}
            data["delta"] = self._feed(key, data["delta"], json_mode, lambda t, e=event, tm=tmpl: (e, {**tm, "delta": t}))
            return [(event, data)] if data["delta"] else []

        # ---- OpenAI Chat Completions ----
        if data.get("object") == "chat.completion.chunk" or ("choices" in data and not etype):
            return self._chat_chunk(event, data)

        # anything else: flush, then rehydrate the whole event
        return [*self._flush(), (event, rehydrate_obj(data, self.r))]

    def finish(self) -> list[Event]:
        return self._flush()

    # ------------------------------------------------------------------ #

    @staticmethod
    def _anthropic_make(event: str | None, idx: Any, dtype: str, field: str) -> Callable[[str], Event]:
        return lambda t: (event or "content_block_delta", {"type": "content_block_delta", "index": idx, "delta": {"type": dtype, field: t}})

    def _chat_chunk(self, event: str | None, data: dict) -> list[Event]:
        meta = {k: data[k] for k in ("id", "object", "created", "model") if k in data}

        def make_content(i: int, fld: str) -> Callable[[str], Event]:
            return lambda t: (event, {**meta, "choices": [{"index": i, "delta": {fld: t}, "finish_reason": None}]})

        def make_tool(i: int, j: int) -> Callable[[str], Event]:
            return lambda t: (event, {**meta, "choices": [{"index": i, "delta": {"tool_calls": [{"index": j, "function": {"arguments": t}}]}, "finish_reason": None}]})

        for ch in data.get("choices") or []:
            i = ch.get("index", 0)
            d = ch.get("delta")
            if isinstance(d, dict):
                for fld in ("content", "refusal"):
                    if isinstance(d.get(fld), str):
                        d[fld] = self._feed(("c", i, fld), d[fld], False, make_content(i, fld))
                for tc in d.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    if isinstance(fn.get("arguments"), str):
                        fn["arguments"] = self._feed(("c", i, "tool", tc.get("index", 0)), fn["arguments"], True, make_tool(i, tc.get("index", 0)))
            if ch.get("finish_reason"):
                # release everything still held for this choice inside this same chunk
                d = ch.setdefault("delta", {})
                for k in [k for k in self._bufs if k[0] == "c" and k[1] == i]:
                    tail = self._bufs.pop(k).flush()
                    self._make.pop(k)
                    if not tail:
                        continue
                    if k[2] == "tool":
                        tcs = d.setdefault("tool_calls", [])
                        tc = next((t for t in tcs if t.get("index", 0) == k[3]), None)
                        if tc is None:
                            tcs.append({"index": k[3], "function": {"arguments": tail}})
                        else:
                            fn = tc.setdefault("function", {})
                            fn["arguments"] = (fn.get("arguments") or "") + tail
                    else:
                        d[k[2]] = (d.get(k[2]) or "") + tail
        return [(event, data)]
