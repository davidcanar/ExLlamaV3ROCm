"""Ergo-1.1T chat prompt renderer (exact port of Amazon-FMR/Ergo-bf16 chat_template.jinja).

Drop-in sibling of ds41_chat.py for ds41_serve.py / tp3_serve.py.
"""
from __future__ import annotations

import json
from typing import Any

from ds41_chat import (
    ChatFormatError,
    ChatOptions,
    DEFAULT_EFFORT,
    chat_options,
    resolve_effort,
)

BOS = "<bos>"
EOS = "<ctrl100>"
THINK_OPEN = "<ctrl1>"
THINK_CLOSE = "<ctrl2>"
CALL_OPEN = "<ctrl3>"
CALL_CLOSE = "<ctrl4>"

LABELS = {
    "system": "System",
    "developer": "System",
    "user": "User",
    "assistant": "Assistant",
    "tool": "CodeExecutor",
    "function": "CodeExecutor",
}

DEFAULT_SYSTEM_PROMPT = (
    "You are Ergo, a model built by Amazon. You are a helpful agent that is good at everything. "
    "Do not present yourself as a real human being; act as a helpful assistant."
)


def _text_of(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") == "text":
                parts.append(str(part.get("text", "")))
            else:
                ptype = part.get("type") if isinstance(part, dict) else type(part).__name__
                raise ChatFormatError(f"Ergo supports text content only, got {ptype}")
        return "".join(parts)
    raise ChatFormatError(f"Unsupported content type: {type(content).__name__}")


def _tool_definitions(tools: list[dict[str, Any]]) -> str:
    definitions: list[dict[str, Any]] = []
    for tool in tools:
        fn = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(fn, dict) or not fn.get("name"):
            raise ChatFormatError("Each tool must have a function object with a name")
        params = fn.get("parameters")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            raise ChatFormatError("Tool parameters must be a JSON object")
        schema: dict[str, Any] = {}
        if "type" not in params:
            schema["type"] = "object"
            if "properties" not in params:
                schema["properties"] = {}
        for k, v in params.items():
            schema[k] = v
            if k == "type" and "properties" not in params:
                schema["properties"] = {}
        definitions.append({
            "type": "function",
            "function": {
                "name": fn["name"],
                "description": fn.get("description") or "",
                "parameters": schema,
            },
        })
    encoded = json.dumps(definitions, ensure_ascii=False, separators=(",", ":"), sort_keys=False)
    return f"\nThe tool definition is:\n\n```json\n{encoded}\n```"


def render_chat(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    *,
    thinking: bool = True,
    reasoning_effort: Any = DEFAULT_EFFORT,
    drop_thinking: bool = True,
    add_generation_prompt: bool = True,
    add_bos: bool = True,
) -> str:
    if not isinstance(messages, list):
        raise ChatFormatError("messages must be a list")

    out: list[str] = []
    started = False
    pending_tools = tools if tools else None

    def emit_turn(msg: dict[str, Any]) -> None:
        nonlocal started, pending_tools
        role = msg.get("role")
        if role not in LABELS:
            raise ChatFormatError(f"Unsupported Ergo chat role: {role}")
        prefix = ("\n" if started else "") + LABELS[role] + "<ctrl0>"
        started = True
        if role == "assistant":
            rc = _text_of(msg.get("reasoning_content"))
            ct = _text_of(msg.get("content"))
            body = f"<ctrl1>{rc}<ctrl2>{ct}"
            for call in msg.get("tool_calls") or []:
                fn = call.get("function") or {}
                name = fn.get("name", "")
                args = fn.get("arguments")
                if args is None or args == "":
                    args = {}
                if isinstance(args, str):
                    body += f'<ctrl3>{{"name":{json.dumps(name, ensure_ascii=False)},"arguments":{args}}}<ctrl4>'
                else:
                    payload = json.dumps({"name": name, "arguments": args}, ensure_ascii=False, separators=(",", ":"))
                    body += f"<ctrl3>{payload}<ctrl4>"
        else:
            body = _text_of(msg.get("content"))
            if LABELS[role] == "System" and pending_tools:
                body += _tool_definitions(pending_tools)
                pending_tools = None
        out.append(f"{prefix}{body}<ctrl100>")

    has_system = any(m.get("role") in ("system", "developer") for m in messages)
    if not has_system:
        emit_turn({"role": "system", "content": DEFAULT_SYSTEM_PROMPT})

    answered = False
    n = len(messages)
    for i, msg in enumerate(messages):
        role = msg.get("role")
        if role in ("tool", "function") and answered:
            continue
        answered = False
        emit_turn(msg)
        if role == "assistant" and msg.get("tool_calls"):
            answered = True
            results: list[dict[str, Any]] = []
            for nxt in messages[i + 1 :]:
                if nxt.get("role") not in ("tool", "function"):
                    break
                results.append(nxt)
            call_ids: list[Any] = []
            for c in msg.get("tool_calls") or []:
                cid = c.get("id")
                if cid is not None and cid not in call_ids:
                    call_ids.append(cid)
            for cid in call_ids:
                for res in results:
                    if res.get("tool_call_id") == cid:
                        emit_turn(res)
            for res in results:
                if res.get("tool_call_id") not in call_ids:
                    emit_turn(res)

    if add_generation_prompt:
        out.append("\nAssistant<ctrl0><ctrl1>" + ("" if thinking else "<ctrl2>"))

    return (BOS if add_bos else "") + "".join(out)


def render_chat_vl(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    **kw: Any,
) -> tuple[str, list[dict[str, Any]]]:
    return render_chat(messages, tools, **kw), []
