"""The OpenAI-shaped request pieces the gateway still reads: messages, client tools and reasoning options.

The gateway serves only its native protocol (NATIVE_PROTOCOL.md); the OpenAI shapes belong to the proxy. The native
`turn` is converted to the message shape below so that the checks and the framing of every model's template stay in
one place (a native-shaped core is later work).
"""
from __future__ import annotations

import json

from . import images
from .chat_templates import QWEN3_5_EFFORT
from .mcp_orchestration import MAX_RESULT_BYTES


def message_text(content, pictures=False):
    """A message's text. With `pictures`, an `image_url` or `video_url` part (a base64 data URL) is a marker
    (images.py)."""
    if isinstance(content, str):
        return images.clean(content)
    if isinstance(content, list):
        parts = []
        for part in content:
            if not isinstance(part, dict):
                raise ValueError("only text, image_url and video_url message content is supported")
            kind = part.get("type")
            if kind in ("image_url", "video_url") and pictures:
                url = part.get(kind)
                url = url.get("url") if isinstance(url, dict) else url
                try:
                    if kind == "image_url":
                        parts.append(images.add(images.decode_url(url)))
                    else:
                        parts.append(images.add(images.decode_video_url(url), video=True))
                except images.ImageError as exc:
                    raise ValueError(str(exc)) from exc
                continue
            if kind != "text":
                raise ValueError("pictures and videos are only accepted in user messages"
                                 if kind in ("image_url", "video_url")
                                 else "only text, image_url and video_url message content is supported")
            text = part.get("text")
            if not isinstance(text, str):
                raise ValueError("text content parts must contain a string")
            parts.append(images.clean(text))
        return "".join(parts)
    raise ValueError("message content must be a string or an array of text parts")


def _client_calls(calls):
    """The calls of an assistant message as the JSON of a "tool_calls" message: [{"name", "arguments"}]."""
    if not isinstance(calls, list) or not calls:
        raise ValueError("tool_calls must be a non-empty array")
    result = []
    for call in calls:
        function = call.get("function") if isinstance(call, dict) else None
        if not isinstance(function, dict) or not isinstance(function.get("name"), str) or not function["name"]:
            raise ValueError("each tool call needs a function name")
        arguments = function.get("arguments", "")
        if isinstance(arguments, str):
            arguments = json.loads(arguments) if arguments.strip() else {}
        if not isinstance(arguments, dict):
            raise ValueError("tool call arguments must be a JSON object")
        result.append({"name": function["name"], "arguments": arguments})
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def chat_messages(messages, structured=False):
    """The request's messages as (role, text) pairs.

    A tool result is a user message holding its JSON, which the models that take client-owned tools through that
    framing read back. With `structured` (the Qwen3.8 template, which has the roles itself) it is a "tool" message,
    and the calls of an assistant message follow it as a "tool_calls" message.
    """
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty array")
    result = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("each message must be an object")
        role = message.get("role")
        if role not in ("system", "developer", "user", "assistant", "tool"):
            raise ValueError("unsupported message role: %s" % role)
        content = message.get("content")
        if role == "assistant" and message.get("tool_calls") is not None:
            if content is not None and not isinstance(content, str):
                raise ValueError("assistant tool-call content must be a string or null")
            result.append(("assistant", images.clean(content or "")))
            if structured:
                result.append(("tool_calls", _client_calls(message["tool_calls"])))
        elif role == "tool":
            tool_id = message.get("tool_call_id")
            if not isinstance(tool_id, str) or not tool_id:
                raise ValueError("tool messages require tool_call_id")
            payload = json.dumps({
                "tool_call_id": tool_id,
                "content": message_text(content),
            }, ensure_ascii=True)
            if len(payload.encode("utf-8")) > MAX_RESULT_BYTES:
                raise ValueError("tool result exceeds 256 KiB")
            result.append(("tool", message_text(content)) if structured else ("user", payload))
        else:
            result.append((role, message_text(content, role == "user")))
    if result[-1][0] != "user" and not (structured and result[-1][0] == "tool"):
        raise ValueError("the last message must come from the user or a tool")
    names = [name for _, content in result for name in images.names(content)]
    if len(names) > images.MAX_IMAGES:
        raise ValueError("a request takes at most %d pictures and videos" % images.MAX_IMAGES)
    if sum(images.is_video_name(name) for name in names) > images.MAX_VIDEOS:
        raise ValueError("a request takes at most %d videos" % images.MAX_VIDEOS)
    return result


def client_tools(body):
    tools = body.get("tools", [])
    if not isinstance(tools, list):
        raise ValueError("tools must be an array")
    normalized = []
    names = set()
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            raise ValueError("only function tools are supported")
        function = tool.get("function")
        if (not isinstance(function, dict) or
                not isinstance(function.get("name"), str) or
                not function["name"] or function["name"] in names or
                not isinstance(function.get("parameters", {}), dict)):
            raise ValueError("function tools require distinct names and object parameters")
        names.add(function["name"])
        normalized.append(tool)
    choice = body.get("tool_choice", "auto")
    if choice not in ("auto", "none", "required") and not (
            isinstance(choice, dict) and choice.get("type") == "function"
            and isinstance(choice.get("function"), dict)
            and choice["function"].get("name") in names):
        raise ValueError("invalid tool_choice")
    if normalized and choice == "none":
        return []
    return normalized


def reasoning_options(body):
    """The request's (thinking, effort) for a model with a switchable reasoning mode; None where absent.

    Both are read from the top level of the body or from `chat_template_kwargs`, which is where
    Qwen's own tooling puts `enable_thinking`.
    """
    kwargs = body.get("chat_template_kwargs", {})
    if not isinstance(kwargs, dict):
        raise ValueError("chat_template_kwargs must be an object")
    thinking = kwargs.get("enable_thinking", body.get("enable_thinking"))
    effort = kwargs.get("reasoning_effort", body.get("reasoning_effort"))
    if thinking is not None and not isinstance(thinking, bool):
        raise ValueError("enable_thinking must be true or false")
    if effort is not None and (not isinstance(effort, str) or effort not in QWEN3_5_EFFORT):
        raise ValueError("reasoning_effort must be one of %s" % ", ".join(QWEN3_5_EFFORT))
    return thinking, effort
