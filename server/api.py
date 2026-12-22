"""
OpenAI-compatible FastAPI server for DeepSeek.

Point any OpenAI client at http://localhost:8000/v1 :

    from openai import OpenAI
    client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
    r = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": "Hello!"}],
    )

Endpoints:
    GET  /v1/models
    POST /v1/chat/completions   (stream=true supported)
    GET  /healthz

Requests under /v1 are rate limited per client IP (default 30/min, set via
RATE_LIMIT_PER_MINUTE); /healthz is exempt.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time

from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from deepseek.auth import LoginRequired
from deepseek.client import DeepSeekClient

from .config import (
    MODEL_MAP,
    RATE_LIMIT_PER_MINUTE,
    SERVER_INTERACTIVE_LOGIN,
    TRUST_PROXY_HEADERS,
    is_known_model,
    resolve_model_type,
)
from .openai_format import (
    buffered_stream,
    completion_response,
    tool_completion,
    messages_to_prompt,
    stream_chunks,
    stream_error,
)
from .ratelimit import RateLimiter, install_rate_limit
from .schemas import ChatCompletionRequest

app = FastAPI(title="DeepSeek OpenAI-compatible API", version="0.1.0")
install_rate_limit(
    app,
    RateLimiter(limit=RATE_LIMIT_PER_MINUTE, window=60.0),
    trust_forwarded=TRUST_PROXY_HEADERS,
)

# One shared client (and its signed-in session) built lazily on first use.
_client: DeepSeekClient | None = None
_client_lock = threading.Lock()

# Set once DeepSeek rejects the login. Clients retry 5xx errors, so without this
# every retry would hit DeepSeek again with a dead session.
_signed_out = False
_SIGNED_OUT_MESSAGE = ("DeepSeek signed this session out. Log in again with "
                       "`python -m deepseek.auth`, then restart the server.")


def get_client() -> DeepSeekClient:
    """Build (once) the shared client and its signed-in session.

    Session resolution: cached file → headless capture off the persistent
    profile. If neither works and SERVER_INTERACTIVE_LOGIN is on (the default),
    it opens a visible browser window so you can sign in — the triggering
    request blocks until you finish. If interactive login is off, it raises
    `LoginRequired`, which the endpoint turns into an actionable 503.

    This touches Playwright's sync API, so callers must invoke it OFF the event
    loop (via run_in_threadpool); calling it inside the asyncio loop raises
    "Playwright Sync API inside the asyncio loop"."""
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                _client = DeepSeekClient(allow_interactive=SERVER_INTERACTIVE_LOGIN)
    return _client


log = logging.getLogger("uvicorn.error")


def _error(message: str, status: int = 500, err_type: str = "server_error"):
    global _signed_out
    if "INVALID_TOKEN" in message:
        _signed_out = True
        message, status, err_type = _SIGNED_OUT_MESSAGE, 401, "authentication_error"
        log.error(message)
    if status >= 500:
        # print the cause (and traceback) here too: some clients only show "500"
        log.error(message, exc_info=True)
    return JSONResponse(
        status_code=status,
        content={"error": {"message": message, "type": err_type}},
    )


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/v1/models")
def list_models():
    created = int(time.time())
    return {
        "object": "list",
        "data": [
            {"id": name, "object": "model", "created": created, "owned_by": "deepseek"}
            for name in MODEL_MAP
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest):
    if _signed_out:
        return _error(_SIGNED_OUT_MESSAGE, status=401, err_type="authentication_error")

    if not req.messages:
        return _error("`messages` must not be empty", status=400, err_type="invalid_request_error")

    if not is_known_model(req.model):
        return _error(
            f"The model `{req.model}` does not exist. Available models: "
            f"{', '.join(MODEL_MAP)}",
            status=404, err_type="model_not_found",
        )

    # A thread's model is fixed when it's created, so on resume we ignore `model`
    # (the OpenAI SDK always sends one) and let the existing thread's model stand.
    model_type = None if req.conversation_id else resolve_model_type(req.model)
    prompt = messages_to_prompt(req.messages, req.tools, req.tool_choice)
    use_tools = bool(req.tools) and req.tool_choice != "none"
    # debugging aid: save what the client sent and what went to DeepSeek
    dump = os.getenv("DUMP_REQUEST")
    if dump and req.tools:
        with open(dump, "w", encoding="utf-8") as f:
            json.dump({"messages": [m.model_dump(exclude_none=True) for m in req.messages],
                       "tools": req.tools, "prompt_sent": prompt}, f,
                      indent=2, ensure_ascii=False)
    log.info("request: %d messages, %d tools, prompt %d characters",
             len(req.messages), len(req.tools or []), len(prompt))

    try:
        # Off the event loop: get_client() uses Playwright's sync API, which
        # errors if run inside the asyncio loop.
        client = await run_in_threadpool(get_client)
    except LoginRequired as e:
        return _error(str(e), status=503, err_type="login_required")
    except Exception as e:  # session/login failure
        return _error(f"Failed to initialise DeepSeek session: {e}")

    if req.stream and not use_tools:
        # Open the thread before responding, so failures here (bad session,
        # DeepSeek errors) still get a real HTTP status instead of a 200 stream.
        try:
            stream = await run_in_threadpool(
                client.stream, prompt, req.conversation_id,
                model_type, req.thinking, req.search,
            )
        except LoginRequired as e:
            return _error(str(e), status=503, err_type="login_required")
        except Exception as e:
            return _error(f"DeepSeek request failed: {e}")

        def gen():
            # Headers are already sent by now, so report a mid-stream failure
            # as an error frame (the OpenAI SDK raises on it) rather than
            # silently dropping the connection.
            try:
                yield from stream_chunks(req.model, stream)
            except Exception as e:
                yield from stream_error(f"DeepSeek request failed: {e}")

        return StreamingResponse(gen(), media_type="text/event-stream")

    try:
        reply = await run_in_threadpool(
            client.chat, prompt, req.conversation_id,
            model_type, req.thinking, req.search,
        )
    except LoginRequired as e:
        return _error(str(e), status=503, err_type="login_required")
    except Exception as e:
        return _error(f"DeepSeek request failed: {e}")

    if not use_tools:
        return completion_response(req.model, reply.text, prompt,
                                   reply.conversation_id, reply.reasoning)
    resp = tool_completion(req.model, reply.text, prompt, req.tools,
                           reply.conversation_id, reply.reasoning)
    if req.stream:
        return StreamingResponse(buffered_stream(resp), media_type="text/event-stream")
    return resp
