"""The HTTP proxy: redact -> forward -> rehydrate.

Point an OpenAI or Anthropic SDK at it:

    OPENAI_BASE_URL=http://127.0.0.1:8787/openai/v1
    ANTHROPIC_BASE_URL=http://127.0.0.1:8787/anthropic

(Plain ``/v1/...`` also works: ``/v1/messages*`` goes to Anthropic, the rest to OpenAI.)
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from contextlib import asynccontextmanager
from typing import AsyncIterator

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.concurrency import run_in_threadpool

from . import __version__
from .config import Settings
from .detectors import build_detector
from .payloads import StreamTransformer, redact_request, rehydrate_obj
from .redactor import Redactor, Rehydrator

log = logging.getLogger("redactyl")

REDACT_ROUTES = {
    "chat/completions", "completions", "responses", "embeddings", "moderations",
    "messages", "messages/count_tokens",
}
HOP_HEADERS = {
    "host", "content-length", "accept-encoding", "connection", "keep-alive", "transfer-encoding",
    "te", "trailer", "upgrade", "proxy-authorization", "proxy-connection",
}
DROP_RESPONSE_HEADERS = {"content-length", "content-encoding", "transfer-encoding", "connection"}


def _err(status: int, msg: str) -> JSONResponse:
    return JSONResponse({"error": {"type": "redactyl_error", "message": msg}}, status_code=status)


def _fmt_counts(c: Counter[str]) -> str:
    return " ".join(f"{k}={v}" for k, v in sorted(c.items())) or "nothing"


# --------------------------------------------------------------------------- #
# SSE helpers
# --------------------------------------------------------------------------- #


async def _sse_events(lines: AsyncIterator[str]) -> AsyncIterator[tuple[str | None, str]]:
    event: str | None = None
    data: list[str] = []
    async for line in lines:
        line = line.rstrip("\r")
        if line == "":
            if data:
                yield event, "\n".join(data)
            event, data = None, []
        elif line.startswith(":"):
            continue
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip(" ") if line[5:6] == " " else line[5:])
    if data:
        yield event, "\n".join(data)


def _sse_encode(event: str | None, data) -> bytes:
    payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    head = f"event: {event}\n" if event else ""
    return f"{head}data: {payload}\n\n".encode("utf-8")


# --------------------------------------------------------------------------- #
# app
# --------------------------------------------------------------------------- #


def create_app(settings: Settings | None = None, redactor: Redactor | None = None,
               transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    settings = settings or Settings.load()
    if redactor is None:
        detector = build_detector(settings.model_dir, settings.threshold, settings.disabled, settings.allow)
        redactor = Redactor(detector, mode=settings.mode)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.client = httpx.AsyncClient(timeout=httpx.Timeout(settings.timeout, connect=15.0), transport=transport)
        yield
        await app.state.client.aclose()

    app = FastAPI(title="redactyl", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.settings = settings
    app.state.redactor = redactor

    @app.get("/healthz")
    async def healthz():
        has_model = any(d.name == "model" for d in redactor.detector.detectors)
        return {"ok": True, "version": __version__, "model_loaded": has_model, "mode": redactor.mode}

    @app.post("/redactyl/redact")
    async def redact_endpoint(payload: dict):
        """Local debugging aid: see what would be sent upstream. Never forwards anything."""
        text = payload.get("text", "")
        vault = redactor.new_vault()
        (red,), counts = await run_in_threadpool(redactor.redact_many, [text], vault)
        return {"redacted": red, "entities": dict(counts)}

    async def handle(request: Request, base: str, path: str) -> Response:
        path = path.strip("/")
        url = f"{base.rstrip('/')}/{path}"
        if request.url.query:
            url += f"?{request.url.query}"
        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_HEADERS}
        headers["accept-encoding"] = "identity"
        client: httpx.AsyncClient = request.app.state.client

        if request.method != "POST":
            up = await client.request(request.method, url, headers=headers)
            return Response(up.content, up.status_code, {k: v for k, v in up.headers.items() if k.lower() not in DROP_RESPONSE_HEADERS})

        if path not in REDACT_ROUTES and not settings.passthrough_unknown:
            return _err(403, f"redactyl does not know how to redact POST /{path}; refusing to forward it. "
                             "Set REDACTYL_PASSTHROUGH_UNKNOWN=true to allow.")
        raw = await request.body()
        if path not in REDACT_ROUTES:
            up = await client.post(url, content=raw, headers=headers)
            return Response(up.content, up.status_code, {k: v for k, v in up.headers.items() if k.lower() not in DROP_RESPONSE_HEADERS})

        try:
            body = json.loads(raw)
        except ValueError:
            return _err(400, "request body is not JSON")

        vault = redactor.new_vault()
        try:
            red_body, counts = await run_in_threadpool(redact_request, body, redactor, vault)
        except Exception:
            log.exception("redaction failed")
            if settings.fail_closed:
                return _err(500, "redaction failed; the request was NOT forwarded")
            red_body, counts = body, Counter()
        log.info("POST /%s redacted %s", path, _fmt_counts(counts))
        rehydrator = Rehydrator(vault)
        out_headers = {"x-redactyl-redacted": str(sum(counts.values()))}

        req = client.build_request("POST", url, json=red_body, headers=headers)
        up = await client.send(req, stream=True)
        resp_headers = {k: v for k, v in up.headers.items() if k.lower() not in DROP_RESPONSE_HEADERS}
        resp_headers.update(out_headers)
        ctype = up.headers.get("content-type", "")

        if "text/event-stream" in ctype:
            transformer = StreamTransformer(rehydrator)

            async def gen() -> AsyncIterator[bytes]:
                try:
                    async for event, data in _sse_events(up.aiter_lines()):
                        try:
                            parsed = json.loads(data)
                        except ValueError:
                            parsed = data
                        for e, d in transformer.process(event, parsed):
                            yield _sse_encode(e, d)
                    for e, d in transformer.finish():
                        yield _sse_encode(e, d)
                finally:
                    await up.aclose()

            return StreamingResponse(gen(), status_code=up.status_code, headers=resp_headers, media_type="text/event-stream")

        content = await up.aread()
        await up.aclose()
        if "json" in ctype:
            try:
                data = rehydrate_obj(json.loads(content), rehydrator)
                content = json.dumps(data, ensure_ascii=False).encode("utf-8")
            except ValueError:
                pass
        else:
            content = rehydrator.rehydrate(content.decode("utf-8", "replace")).encode("utf-8")
        return Response(content, up.status_code, resp_headers)

    methods = ["GET", "POST", "DELETE"]

    @app.api_route("/openai/v1/{path:path}", methods=methods)
    async def openai_route(request: Request, path: str):
        return await handle(request, settings.openai_upstream, path)

    @app.api_route("/anthropic/v1/{path:path}", methods=methods)
    async def anthropic_route(request: Request, path: str):
        return await handle(request, settings.anthropic_upstream, path)

    @app.api_route("/v1/{path:path}", methods=methods)
    async def auto_route(request: Request, path: str):
        base = settings.anthropic_upstream if path.strip("/").startswith("messages") else settings.openai_upstream
        return await handle(request, base, path)

    return app
