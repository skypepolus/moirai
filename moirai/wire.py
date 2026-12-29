"""Client side of the Moirae transport (ananke/docs/PROTOCOL.md)."""
from __future__ import annotations

import codecs
import re

SOH, STX, ETX, EOT = 0x01, 0x02, 0x03, 0x04
ACK, NAK, ETB, CAN = 0x06, 0x15, 0x17, 0x18
SUB, FS, GS, RS, US = 0x1A, 0x1C, 0x1D, 0x1E, 0x1F
PROGRESS, PREFILL = 0x0E, 0x0F


def _is_text_byte(c: int) -> bool:
    return 0x07 <= c <= 0x0D or 0x20 <= c <= 0x7E


def encode_message(text: str) -> bytes:
    """Frame one user turn for the input frontend: STX segments ETX."""
    out = bytearray([STX])
    run = bytearray()

    def flush() -> None:
        if run:
            out.append(RS)
            out.extend(run)
            out.append(SUB)
            run.clear()

    for ch in text:
        raw = ch.encode("utf-8", "replace")
        if len(raw) > 1 or _is_text_byte(raw[0]):
            run.extend(raw)
        else:
            flush()
            out.extend([US])
            out.extend(b"\\x%02X" % raw[0])
            out.append(SUB)
    flush()
    out.append(ETX)
    return bytes(out)


def encode_segments(segments) -> bytes:
    """Frame trusted control tokens separately from untrusted text."""
    out = bytearray([STX])
    for kind, value in segments:
        if kind == "text":
            out.extend(encode_message(value)[1:-1])
        elif kind == "control":
            name = value.encode("utf-8")
            if not name or any(not (_is_text_byte(byte) or byte >= 0x80) for byte in name):
                raise ValueError("invalid control token name")
            out.append(GS)
            out.extend(name)
            out.append(SUB)
        elif kind == "image":
            if not re.fullmatch(r"[0-9a-fv][0-9a-f]{31}", value):
                raise ValueError("invalid picture name")
            out.append(FS)
            out.extend(value.encode("ascii"))
            out.append(SUB)
        else:
            raise ValueError("unsupported segment kind: %s" % kind)
    out.append(ETX)
    return bytes(out)


def image_names(frame: bytes):
    """The picture names (FS name SUB) of a framed message."""
    return [part.split(bytes([SUB]), 1)[0].decode("ascii") for part in frame.split(bytes([FS]))[1:]]


class ReplyParser:
    """Turns the output frontend's byte stream into events.

    Events are tuples: ("ready",), ("begin",), ("text", str), ("control", name),
    ("progress" | "prefill", current, total), ("end", "ETX" | "ETB" | "CAN") and ("eot",).
    """

    _ENDS = {ETX: "ETX", ETB: "ETB", CAN: "CAN"}

    def __init__(self) -> None:
        self._in_reply = False
        self._segment = None
        self._buf = bytearray()
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")

    def feed(self, data: bytes):
        for b in data:
            if self._segment is not None:
                if b == SUB:
                    yield from self._finish_segment()
                else:
                    self._buf.append(b)
                continue
            if not self._in_reply:
                if b == STX:
                    self._in_reply = True
                    yield ("begin",)
                elif b == SOH:
                    yield ("ready",)
                elif b == EOT:
                    yield ("eot",)
                elif b in (PROGRESS, PREFILL):
                    self._segment = b
                    self._buf.clear()
                continue
            if b in (RS, GS, US):
                self._segment = b
                self._buf.clear()
            elif b in self._ENDS:
                tail = self._decoder.decode(b"", final=True)
                if tail:
                    yield ("text", tail)
                self._decoder.reset()
                self._in_reply = False
                yield ("end", self._ENDS[b])

    def _finish_segment(self):
        kind, data = self._segment, bytes(self._buf)
        self._segment = None
        if kind in (PROGRESS, PREFILL):
            if re.fullmatch(rb"[0-9]{1,20}/[0-9]{1,20}", data):
                current, total = (int(value) for value in data.split(b"/"))
                if current <= total and 0 < total < 1 << 64:
                    yield ("progress" if kind == PROGRESS else "prefill", current, total)
                    return
            yield ("protocol_error", "invalid replay progress")
            return
        if kind == RS:
            text = self._decoder.decode(data)
        elif kind == US:
            text = ""
            if data[:2] == b"\\x":
                try:
                    text = self._decoder.decode(bytes([int(data[2:4], 16)]))
                except ValueError:
                    pass
        else:
            # The frontend writes a held incomplete character as bytes before a control token, so it
            # ends here and must not join the text that follows.
            tail = self._decoder.decode(b"", final=True)
            self._decoder.reset()
            if tail:
                yield ("text", tail)
            yield ("control", data.decode("utf-8", "replace"))
            return
        if text:
            yield ("text", text)
