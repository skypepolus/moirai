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


def render(model, messages):
    spec = CATALOG.get(model)
    if spec is None:
        return None

    style = spec["style"]
    default_system = spec.get("default_system")
    if style == "chatml":
        return "".join(text for _, text in render_chatml_segments(model, messages))

    if style == "chatml_no_system":
        parts = []
        for role, content in messages:
            if role in ("system", "developer"):
                continue
            if role == "assistant":
                parts.append("<|im_start|>assistant\n%s<|im_end|>\n" % content)
            else:
                parts.append("<|im_start|>%s\n%s<|im_end|>\n" % (role, content))
        parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    if style == "chatml_empty_system":
        parts = ["<|im_start|>system\n<|im_end|>\n"]
        for role, content in messages:
            if role in ("system", "developer"):
                continue
            if role == "assistant":
                parts.append("<|im_start|>assistant\n%s<|im_end|>\n" % content)
            else:
                parts.append("<|im_start|>%s\n%s<|im_end|>\n" % (role, content))
        if spec.get("thinking"):
            parts.append("<|im_start|>assistant\n<think>\n")
        else:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    if style == "deepseek":
        parts = ["<｜begin▁of▁sentence｜>"]
        for role, content in messages:
            if role in ("system", "developer"):
                continue
            if role == "assistant":
                parts.append("<｜Assistant｜>%s" % content)
            else:
                parts.append("<｜User｜>%s" % content)
        parts.append("<｜Assistant｜><think>\n")
        return "".join(parts)

    if style == "deepseek_v2":
        user = messages[-1][1] if messages[-1][0] == "user" else ""
        return "<｜begin▁of▁sentence｜>User: %s\n\nAssistant:" % user

    if style == "granite_h":
        parts = []
        if default_system:
            parts.append("<|start_of_role|>system<|end_of_role|>%s<|end_of_text|>\n" % default_system)
        for role, content in messages:
            if role in ("system", "developer"):
                continue
            parts.append("<|start_of_role|>%s<|end_of_role|>%s<|end_of_text|>\n" % (role, content))
        parts.append("<|start_of_role|>assistant<|end_of_role|>")
        return "".join(parts)

    if style == "falcon":
        user = messages[-1][1] if messages[-1][0] == "user" else ""
        return "<|user|>\n%s\n<|assistant|>\n" % user

    if style == "bitnet":
        user = messages[-1][1] if messages[-1][0] == "user" else ""
        return "<|begin_of_text|>User: %s<|eot_id|>Assistant: " % user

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
        user = messages[-1][1] if messages[-1][0] == "user" else ""
        return "<s>[INST]%s[/INST]" % user

    return None
