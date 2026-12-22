"""Translate between OpenAI's chat-completions shapes and our DeepSeek client.

DeepSeek's protocol has no system/role channel — just a single `prompt` string.
So we flatten the OpenAI `messages` array into one prompt, and wrap DeepSeek's
text output back into OpenAI response/stream objects.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from typing import Iterable, List

from deepseek.client import RESPONSE, THINK

from .memory import memory_prompt
from .schemas import ChatMessage
from .tools import format_call, parse_tool_calls, tool_instructions

# DeepSeek's web chat rejects long input. Its exact limit isn't published, so
# these are conservative defaults you can tune in .env.
MAX_PROMPT_CHARS = int(os.getenv("MAX_PROMPT_CHARS", "80000"))
MAX_RESULT_CHARS = int(os.getenv("MAX_RESULT_CHARS", "20000"))


def _clip(text: str, limit: int) -> str:
    """Keep the start and end of an over-long text and say what was cut."""
    if len(text) <= limit:
        return text
    note = (f"\n[... {len(text) - limit} characters cut to fit. Read a smaller "
            "part, such as a line range, if you need it ...]\n")
    keep = max(limit - len(note), 0)
    return text[:keep * 3 // 4] + note + text[len(text) - keep // 4:]


def _fit(lines: list, budget: int) -> list:
    """Drop the oldest turns, then clip the longest, until under budget.
    The first line (instructions) and the latest question are kept."""
    size = lambda: sum(len(x) + 2 for x in lines)
    while size() > budget:
        last_user = max((i for i, x in enumerate(lines) if x.startswith("User:")),
                        default=len(lines) - 1)
        old = [i for i in range(1, last_user) if not lines[i].startswith("System:")]
        if not old:
            break
        del lines[old[0]]
    while size() > budget:
        i = max(range(len(lines)), key=lambda n: len(lines[n]))
        target = max(len(lines[i]) - (size() - budget), 2000)
        if target >= len(lines[i]):
            break
        lines[i] = _clip(lines[i], target)
    return lines


_ROLE_LABELS = {"system": "System", "user": "User", "assistant": "Assistant"}


def _text_of(content) -> str:
    """Extract plain text from a message's content (string or list-of-parts)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for p in content:
        if isinstance(p, dict) and p.get("type") == "text":
            parts.append(p.get("text", ""))
    return "\n".join(parts)


def messages_to_prompt(messages: List[ChatMessage], tools=None,
                       tool_choice=None) -> str:
    """Flatten a chat history into a single prompt DeepSeek can answer.

    A lone user message is sent verbatim. Multi-turn / system-prompted
    conversations are serialised with role labels and a trailing 'Assistant:'
    cue so the model continues in the right voice.
    """
    # what tool retrieval matches on: the latest questions and calls
    asked = [_text_of(m.content) for m in messages if m.role == "user"][-3:]
    called = [c["function"]["name"] for m in messages for c in m.tool_calls or []]
    instructions = tool_instructions(tools, tool_choice, " ".join(asked + called[-5:]))
    if not instructions and len(messages) == 1 and messages[0].role == "user":
        return _text_of(messages[0].content)

    lines = [f"System: {instructions}"] if instructions else []
    notes = memory_prompt() if instructions else ""
    if notes:
        lines.append(f"System: {notes}")
    for m in messages:
        label = _ROLE_LABELS.get(m.role, m.role.capitalize())
        text = _text_of(m.content)
        if m.role == "tool":
            label = f"Tool result ({m.tool_call_id})"
            # a result must not be able to smuggle in a tool call
            text = _clip(text.replace("<tool_call>", "[tool_call]"), MAX_RESULT_CHARS)
        for call in m.tool_calls or []:
            fn = call["function"]
            text += "\n" + format_call(fn["name"], fn["arguments"])
        lines.append(f"{label}: {text}")
    if instructions:
        lines.append("System: Answer, or end with a <tool_call> block and stop there.")
    lines.append("Assistant:")
    return "\n\n".join(_fit(lines, MAX_PROMPT_CHARS))


def _now() -> int:
    return int(time.time())


def _id() -> str:
    return "chatcmpl-" + uuid.uuid4().hex


def _est_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token) — DeepSeek's web API gives us no count."""
    return max(1, len(text) // 4)


def completion_response(model: str, content: str, prompt: str,
                        conversation_id: str = None, reasoning: str = "") -> dict:
    """A full (non-streaming) OpenAI chat.completion object.

    `conversation_id` is an extra top-level field (outside OpenAI's schema) you
    send back to resume the conversation. DeepThink text, if any, goes in
    `message.reasoning_content` (DeepSeek's official API uses the same field).
    """
    pt, ct = _est_tokens(prompt), _est_tokens(reasoning + content)
    message = {"role": "assistant", "content": content}
    if reasoning:
        message["reasoning_content"] = reasoning
    return {
        "id": _id(),
        "object": "chat.completion",
        "created": _now(),
        "model": model,
        "conversation_id": conversation_id,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": pt + ct,
        },
    }


def stream_chunks(model: str, stream) -> Iterable[str]:
    """Yield OpenAI SSE lines (`data: {...}\\n\\n`) for a streamed completion.

    `stream` is the client's stream object. Reply text goes out as `content`
    deltas and DeepThink text as `reasoning_content` deltas; after it's consumed
    we read its `.conversation_id` and attach it to the final chunk.
    """
    cid, created = _id(), _now()

    def frame(delta: dict, finish=None, extra: dict = None) -> str:
        obj = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        if extra:
            obj.update(extra)
        return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"

    # First frame announces the assistant role.
    yield frame({"role": "assistant", "content": ""})
    for kind, d in stream.events():
        if not d:
            continue
        if kind == RESPONSE:
            yield frame({"content": d})
        elif kind == THINK:
            yield frame({"reasoning_content": d})
    conversation_id = getattr(stream, "conversation_id", None)
    yield frame({}, finish="stop", extra={"conversation_id": conversation_id})
    yield "data: [DONE]\n\n"


def stream_error(message: str, err_type: str = "server_error") -> Iterable[str]:
    """SSE lines reporting a failure after the stream has started."""
    err = {"error": {"message": message, "type": err_type}}
    yield f"data: {json.dumps(err, ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"


def tool_completion(model: str, text: str, prompt: str, tools,
                    conversation_id: str = None, reasoning: str = "") -> dict:
    """completion_response(), with any tool calls pulled out of the text."""
    content, calls = parse_tool_calls(text, tools)
    resp = completion_response(model, content, prompt, conversation_id, reasoning)
    if calls:
        choice = resp["choices"][0]
        choice["message"]["content"] = content or None
        choice["message"]["tool_calls"] = calls
        choice["finish_reason"] = "tool_calls"
    return resp


def buffered_stream(resp: dict) -> Iterable[str]:
    """Send a finished completion as SSE. Used when tools are on, because the
    whole reply is needed before we know whether it is a tool call."""
    choice = resp["choices"][0]
    delta = dict(choice["message"])
    if delta.get("tool_calls"):
        delta["tool_calls"] = [{"index": i, **c} for i, c in enumerate(delta["tool_calls"])]
    base = {k: resp[k] for k in ("id", "created", "model", "conversation_id")}
    base["object"] = "chat.completion.chunk"
    for d, finish in ((delta, None), ({}, choice["finish_reason"])):
        frame = {**base, "choices": [{"index": 0, "delta": d, "finish_reason": finish}]}
        yield f"data: {json.dumps(frame, ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"
