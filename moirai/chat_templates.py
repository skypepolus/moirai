"""Shared model chat-template catalog supplied by the ananke repository."""
from __future__ import annotations

import json
import os
from pathlib import Path


def catalog_path():
    configured = os.environ.get("ANANKE_CHAT_TEMPLATES")
    candidates = [
        Path(configured) if configured else None,
        Path(__file__).resolve().parents[2] / "ananke" / "chat_templates.json",
        Path(__file__).resolve().parents[3] / "ananke" / "chat_templates.json",
    ]
    for path in candidates:
        if path is not None and path.is_file():
            return path
    return None


def load_catalog():
    path = catalog_path()
    if path is None:
        return {}
    with path.open(encoding="utf-8") as source:
        return json.load(source)


CATALOG = load_catalog()


def render_chatml_segments(model, messages):
    spec = CATALOG.get(model)
    if spec is None or spec["style"] != "chatml":
        return None
    messages = list(messages)
    if not any(role == "system" for role, _ in messages) and spec.get("default_system"):
        messages.insert(0, ("system", spec["default_system"]))
    segments = []
    for role, content in messages:
        segments.extend([
            ("control", "<|im_start|>"),
            ("text", "%s\n%s" % (role, content)),
            ("control", "<|im_end|>"),
            ("text", "\n"),
        ])
    segments.extend([("control", "<|im_start|>"), ("text", "assistant\n")])
    return segments


def _roles(messages):
    """Messages with the developer role folded into system."""
    return [("system" if role == "developer" else role, content)
            for role, content in messages]


def _split_system(messages):
    """The leading system message's text (or None) and the remaining messages."""
    messages = _roles(messages)
    if messages and messages[0][0] == "system":
        return messages[0][1], messages[1:]
    return None, messages


def render(model, messages):
    spec = CATALOG.get(model)
    if spec is None:
        return None

    style = spec["style"]
    default_system = spec.get("default_system")
    if style == "chatml":
        return "".join(text for _, text in render_chatml_segments(model, messages))

    if style == "chatml_no_system":
        parts = ["<|im_start|>%s\n%s<|im_end|>\n" % (role, content)
                 for role, content in _roles(messages)]
        parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    if style == "chatml_empty_system":
        thinking = spec.get("thinking")
        system, rest = _split_system(messages)
        parts = ["<|im_start|>system\n%s<|im_end|>\n" % (system or "")]
        for role, content in rest:
            if role == "assistant" and thinking:
                # Earlier replies carry no reasoning; the template marks that.
                content = "<think></think>" + content
            parts.append("<|im_start|>%s\n%s<|im_end|>\n" % (role, content))
        parts.append("<|im_start|>assistant\n<think>\n" if thinking
                     else "<|im_start|>assistant\n")
        return "".join(parts)

    if style == "deepseek":
        messages = _roles(messages)
        system = ""
        for role, content in messages:
            if role == "system":
                system = content
        parts = ["<｜begin▁of▁sentence｜>", system]
        for role, content in messages:
            if role == "assistant":
                content = content.split("</think>")[-1]
                parts.append("<｜Assistant｜>%s<｜end▁of▁sentence｜>" % content)
            elif role == "user":
                parts.append("<｜User｜>%s" % content)
        parts.append("<｜Assistant｜><think>\n")
        return "".join(parts)

    if style == "deepseek_v2":
        parts = ["<｜begin▁of▁sentence｜>"]
        for role, content in _roles(messages):
            if role == "user":
                parts.append("User: %s\n\n" % content)
            elif role == "assistant":
                parts.append("Assistant: %s<｜end▁of▁sentence｜>" % content)
            else:
                parts.append("%s\n\n" % content)
        parts.append("Assistant:")
        return "".join(parts)

    if style == "granite_h":
        system, rest = _split_system(messages)
        parts = ["<|start_of_role|>system<|end_of_role|>%s<|end_of_text|>\n"
                 % (system if system is not None else default_system)]
        for role, content in rest:
            if role == "system":
                continue
            parts.append("<|start_of_role|>%s<|end_of_role|>%s<|end_of_text|>\n"
                         % (role, content))
        parts.append("<|start_of_role|>assistant<|end_of_role|>")
        return "".join(parts)

    if style == "falcon":
        parts = []
        for role, content in _roles(messages):
            if role == "assistant":
                parts.append("<|assistant|>\n%s<|endoftext|>\n" % content)
            else:
                parts.append("<|%s|>\n%s\n" % (role, content))
        parts.append("<|assistant|>\n")
        return "".join(parts)

    if style == "bitnet":
        parts = ["<|begin_of_text|>"]
        for role, content in _roles(messages):
            parts.append("%s: %s<|eot_id|>" % (role.capitalize(), content.strip()))
        parts.append("Assistant: ")
        return "".join(parts)

    if style == "base":
        user = messages[-1][1] if messages[-1][0] == "user" else ""
        return "<|startoftext|>%s" % user

    if style == "rwkv":
        parts = []
        for role, content in messages:
            if role in ("system", "developer"):
                parts.append("System: %s\n\n" % content)
            elif role == "user":
                parts.append("User: %s\n\n" % content)
            elif role == "assistant":
                parts.append("Assistant: %s\n\n" % content)
            elif role == "tool":
                parts.append("User: Function output:\n%s\n\n" % content)
        parts.append("Assistant: <think></think")
        return "".join(parts)

    if style == "mistral":
        # Mistral v3: the system text joins the last user turn.
        messages = _roles(messages)
        system = "\n\n".join(c for r, c in messages if r == "system")
        turns = [(r, c) for r, c in messages if r != "system"]
        last_user = max((i for i, (r, _) in enumerate(turns) if r == "user"),
                        default=None)
        parts = ["<s>"]
        for index, (role, content) in enumerate(turns):
            if role == "assistant":
                parts.append("%s</s>" % content)
            else:
                if index == last_user and system:
                    content = system + "\n\n" + content
                parts.append("[INST]%s[/INST]" % content)
        return "".join(parts)

    return None


# Templates whose tool-call syntax Moirai can both prompt for and parse.
CLIENT_TOOL_TEMPLATES = ("granite-4.0-h-small", "rwkv7-1.5b-20260805")


def capabilities(template):
    """What the gateway can offer for a model with this chat template."""
    style = CATALOG.get(template, {}).get("style")
    return {
        "client_tools": template in CLIENT_TOOL_TEMPLATES,
        "mcp_orchestration": style in ("granite_h", "rwkv"),
        "history_memory": template == "granite-4.0-h-small",
        "compaction": style in ("chatml", "granite_h"),
    }
