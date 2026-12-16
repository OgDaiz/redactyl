import json

import httpx
import pytest
from fastapi.testclient import TestClient

from redactyl.config import Settings
from redactyl.proxy import create_app

SECRET_TEXT = "I'm Ada Lovelace, email ada@lovelace.io, key sk-proj-ABCdef1234567890GHIjklmnop"
LEAKS = ("Ada Lovelace", "ada@lovelace.io", "sk-proj-ABCdef")


class Upstream:
    """Fake LLM API: records what it received and echoes placeholders back."""

    def __init__(self, stream=False, kind="openai", chunk=3):
        self.stream, self.kind, self.chunk = stream, kind, chunk
        self.seen = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.seen = request
        body = json.loads(request.content)
        text = json.dumps(body)
        assert not any(l in text for l in LEAKS), "PII leaked upstream!"
        reply = "Hello [PERSON_1]! I will email [EMAIL_1]."
        args = json.dumps({"to": "[EMAIL_1]", "name": "[PERSON_1]"})
        if self.kind == "anthropic":
            if not self.stream:
                return httpx.Response(200, json={
                    "id": "msg_1", "type": "message", "role": "assistant", "model": "claude",
                    "content": [{"type": "text", "text": reply},
                                {"type": "tool_use", "id": "tu_1", "name": "send", "input": {"to": "[EMAIL_1]"}}],
                    "stop_reason": "end_turn"})
            ev = [("message_start", {"type": "message_start", "message": {"id": "m", "content": [], "model": "claude"}}),
                  ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})]
            ev += [("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": reply[i:i + self.chunk]}})
                   for i in range(0, len(reply), self.chunk)]
            ev += [("content_block_stop", {"type": "content_block_stop", "index": 0}),
                   ("content_block_start", {"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "t", "name": "send", "input": {}}})]
            ev += [("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": args[i:i + self.chunk]}})
                   for i in range(0, len(args), self.chunk)]
            ev += [("content_block_stop", {"type": "content_block_stop", "index": 1}),
                   ("message_stop", {"type": "message_stop"})]
            sse = "".join(f"event: {e}\ndata: {json.dumps(d)}\n\n" for e, d in ev)
            return httpx.Response(200, content=sse.encode(), headers={"content-type": "text/event-stream"})
        if not self.stream:
            return httpx.Response(200, json={
                "id": "c1", "object": "chat.completion", "model": "gpt",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {
                    "role": "assistant", "content": reply,
                    "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "send", "arguments": args}}]}}]})
        chunks = [{"id": "c", "object": "chat.completion.chunk", "model": "gpt",
                   "choices": [{"index": 0, "delta": {"content": reply[i:i + self.chunk]}, "finish_reason": None}]}
                  for i in range(0, len(reply), self.chunk)]
        chunks.append({"id": "c", "object": "chat.completion.chunk", "model": "gpt",
                       "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
        sse = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, content=sse.encode(), headers={"content-type": "text/event-stream"})


@pytest.fixture
def make_client(redactor):
    def _make(upstream: Upstream, **kw):
        app = create_app(Settings(**kw), redactor=redactor, transport=httpx.MockTransport(upstream))
        return TestClient(app)
    return _make


def _sse(text):
    out = []
    for block in text.strip().split("\n\n"):
        data = [l[6:] for l in block.splitlines() if l.startswith("data: ")]
        if data:
            out.append(data[0])
    return out


def test_openai_nonstream(make_client):
    up = Upstream()
    with make_client(up) as c:
        r = c.post("/openai/v1/chat/completions", headers={"Authorization": "Bearer sk-test-user-key-123456789"},
                   json={"model": "gpt", "messages": [{"role": "user", "content": SECRET_TEXT}]})
    assert r.status_code == 200
    msg = r.json()["choices"][0]["message"]
    assert msg["content"] == "Hello Ada Lovelace! I will email ada@lovelace.io."
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"to": "ada@lovelace.io", "name": "Ada Lovelace"}
    assert up.seen.url == "https://api.openai.com/v1/chat/completions"
    assert up.seen.headers["authorization"] == "Bearer sk-test-user-key-123456789"  # auth untouched
    assert int(r.headers["x-redactyl-redacted"]) == 3


def test_openai_stream(make_client):
    up = Upstream(stream=True, chunk=2)
    with make_client(up) as c:
        r = c.post("/v1/chat/completions", json={"model": "gpt", "stream": True,
                                                 "messages": [{"role": "user", "content": [{"type": "text", "text": SECRET_TEXT}]}]})
    events = _sse(r.text)
    assert events[-1] == "[DONE]"
    text = "".join((json.loads(e)["choices"][0]["delta"].get("content") or "") for e in events[:-1])
    assert text == "Hello Ada Lovelace! I will email ada@lovelace.io."


def test_anthropic_nonstream(make_client):
    up = Upstream(kind="anthropic")
    with make_client(up) as c:
        r = c.post("/anthropic/v1/messages", headers={"x-api-key": "k", "anthropic-version": "2023-06-01"},
                   json={"model": "claude", "max_tokens": 10, "system": SECRET_TEXT,
                         "messages": [{"role": "user", "content": SECRET_TEXT}]})
    body = r.json()
    assert body["content"][0]["text"] == "Hello Ada Lovelace! I will email ada@lovelace.io."
    assert body["content"][1]["input"] == {"to": "ada@lovelace.io"}
    assert up.seen.url == "https://api.anthropic.com/v1/messages"


@pytest.mark.parametrize("chunk", [1, 2, 5])
def test_anthropic_stream(make_client, chunk):
    up = Upstream(kind="anthropic", stream=True, chunk=chunk)
    with make_client(up) as c:
        r = c.post("/v1/messages", json={"model": "claude", "max_tokens": 10, "stream": True,
                                         "messages": [{"role": "user", "content": SECRET_TEXT}]})
    text, args = "", ""
    stops_seen = 0
    for e in _sse(r.text):
        d = json.loads(e)
        if d["type"] == "content_block_delta":
            assert stops_seen == d["index"], "delta arrived after its block was closed"
            text += d["delta"].get("text", "")
            args += d["delta"].get("partial_json", "")
        if d["type"] == "content_block_stop":
            stops_seen += 1
    assert text == "Hello Ada Lovelace! I will email ada@lovelace.io."
    assert json.loads(args) == {"to": "ada@lovelace.io", "name": "Ada Lovelace"}


def test_thinking_blocks_forwarded_unmodified(redactor):
    # Signed thinking blocks must round-trip byte-for-byte or the provider rejects them.
    seen = {}

    def upstream(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"type": "message", "content": [
            {"type": "thinking", "thinking": "about [PERSON_1]", "signature": "sig2"}]})

    thinking = {"type": "thinking", "thinking": "the user is [PERSON_1]", "signature": "sig"}
    app = create_app(Settings(), redactor=redactor, transport=httpx.MockTransport(upstream))
    with TestClient(app) as c:
        r = c.post("/v1/messages", json={"model": "c", "max_tokens": 5, "messages": [
            {"role": "user", "content": "I'm Ada Lovelace"},
            {"role": "assistant", "content": [thinking, {"type": "text", "text": "Hi Ada Lovelace"}]}]})
    assistant = seen["body"]["messages"][1]["content"]
    assert assistant[0] == thinking
    assert assistant[1]["text"] == "Hi [PERSON_1]"
    assert r.json()["content"][0]["thinking"] == "about [PERSON_1]"  # left as-is in the response too


def test_unknown_post_refused(make_client):
    with make_client(Upstream()) as c:
        r = c.post("/openai/v1/files", json={"x": SECRET_TEXT})
    assert r.status_code == 403


def test_redact_endpoint(make_client):
    with make_client(Upstream()) as c:
        r = c.post("/redactyl/redact", json={"text": SECRET_TEXT})
    assert r.json()["entities"] == {"PERSON": 1, "EMAIL": 1, "API_KEY": 1}


def test_fail_closed(make_client, redactor, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("model crashed")
    monkeypatch.setattr(redactor, "redact_many", boom)
    up = Upstream()
    with make_client(up) as c:
        r = c.post("/v1/chat/completions", json={"model": "g", "messages": [{"role": "user", "content": SECRET_TEXT}]})
    assert r.status_code == 500 and up.seen is None
