"""Recorded native-protocol exchanges (tests/native/*.json), run against every gateway that serves the protocol.

A recording is one gateway (its environment and fixture options) and a list of steps. A step sends one frame (or raw bytes,
or nothing) and says which frames come back:

    {"gateway": {"env": {...}, "options": {...}},
     "steps": [{"send": {...}, "expect": [{...}], "save": {"cid": "0.conversation"}}]}

Frames are compared as parsed JSON. An expected object must be a subset of the actual one (so a message that a gateway words
differently, or a key a gateway adds, does not matter unless the recording names it); a list must have the same length. A
string that starts with "~" is a regular expression (DOTALL) the whole actual string must match; "${name}" is replaced by
what an earlier step saved ("${name.lower}" lower-cased). Consecutive `text` frames (and `reasoning` frames) are merged
before comparing: how a reply is cut into pieces is each gateway's own.
"""
import json
import os
from pathlib import Path
import re
import socket
import struct
import unittest

from tests.test_parity import GatewayFixture

RECORDINGS = Path(__file__).resolve().parent / "native"
# The Python gateway serves the protocol; add "c" to run the recordings against the C gateway as well.
IMPLEMENTATIONS = tuple(os.environ.get("TEST_NATIVE_IMPLEMENTATIONS", "python,c").split(","))


def connect(path):
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(60)
    sock.connect(path)
    return sock


def read_frame(sock):
    header = b""
    while len(header) < 4:
        chunk = sock.recv(4 - len(header))
        if not chunk:
            return None
        header += chunk
    length, body = struct.unpack(">I", header)[0], b""
    while len(body) < length:
        body += sock.recv(length - len(body))
    return json.loads(body)


def exchange(path, raw=None, request=None, idle=False):
    """The frames the gateway answers a request, raw bytes or a silence with, until it closes the connection."""
    sock = connect(path)
    try:
        if raw is not None:
            sock.sendall(raw)
        elif request is not None:
            body = json.dumps(request).encode()
            sock.sendall(struct.pack(">I", len(body)) + body)
        frames = []
        while True:
            frame = read_frame(sock)
            if frame is None:
                return frames
            frames.append(frame)
    finally:
        sock.close()


def merged(frames):
    """The frames with consecutive `text` (and `reasoning`) frames made one."""
    result = []
    for frame in frames:
        if result and frame.get("event") in ("text", "reasoning") and result[-1].get("event") == frame["event"]:
            result[-1] = dict(result[-1], text=result[-1]["text"] + frame["text"])
        else:
            result.append(dict(frame))
    return result


def lookup(frames, path):
    value = frames
    for part in path.split("."):
        value = value[int(part)] if isinstance(value, list) else value[part]
    return value


def substitute(value, saved):
    if isinstance(value, str):
        def replace(match):
            name, _, option = match.group(1).partition(".")
            text = str(saved[name])
            return text.lower() if option == "lower" else text
        return re.sub(r"\$\{([a-z_.]+)\}", replace, value)
    if isinstance(value, list):
        return [substitute(item, saved) for item in value]
    if isinstance(value, dict):
        return {key: substitute(item, saved) for key, item in value.items()}
    return value


def mismatch(expected, actual, where="frame"):
    """None when `actual` matches `expected` (see the module's description), else what differs."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return "%s: expected an object, got %r" % (where, actual)
        for key, value in expected.items():
            if key not in actual:
                return "%s: no %r in %r" % (where, key, actual)
            found = mismatch(value, actual[key], "%s.%s" % (where, key))
            if found:
                return found
        return None
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return "%s: expected %d item(s), got %r" % (where, len(expected), actual)
        for index, (want, got) in enumerate(zip(expected, actual)):
            found = mismatch(want, got, "%s[%d]" % (where, index))
            if found:
                return found
        return None
    if isinstance(expected, str) and expected.startswith("~"):
        if isinstance(actual, str) and re.fullmatch(expected[1:], actual, re.DOTALL):
            return None
        return "%s: %r does not match %s" % (where, actual, expected)
    return None if expected == actual and type(expected) is type(actual) else "%s: expected %r, got %r" % (
        where, expected, actual)


def recordings():
    return sorted(RECORDINGS.glob("*.json"))


class RecordedExchanges(unittest.TestCase):
    pass


def make_test(path, implementation):
    def test(self):
        recording = json.loads(path.read_text())
        gateway = recording.get("gateway", {})
        fixture = GatewayFixture(implementation, gateway.get("env", {}), native=True, **gateway.get("options", {}))
        self.addCleanup(fixture.close)
        saved = {}
        for number, step in enumerate(recording["steps"], 1):
            note = "%s, %s, step %d (%s)" % (path.stem, implementation, number, step.get("note", ""))
            if "send" in step:
                frames = exchange(fixture.socket, request=substitute(step["send"], saved))
            elif "raw_hex" in step:
                frames = exchange(fixture.socket, raw=bytes.fromhex(step["raw_hex"]))
            else:
                frames = exchange(fixture.socket)    # connects and says nothing
            frames = merged(frames)
            for name, where in step.get("save", {}).items():    # saved first: the same step may expect what it saves
                try:
                    saved[name] = lookup(frames, where)
                except (KeyError, IndexError, TypeError):
                    self.fail("%s: nothing at %s in\n%s" % (note, where, json.dumps(frames, indent=1)))
            found = mismatch(substitute(step["expect"], saved), frames, "frames")
            self.assertIsNone(found, "%s: %s\n%s" % (note, found, json.dumps(frames, indent=1)))
    return test


for _path in recordings():
    for _implementation in IMPLEMENTATIONS:
        setattr(RecordedExchanges, "test_%s_%s" % (_path.stem, _implementation), make_test(_path, _implementation))


if __name__ == "__main__":
    unittest.main()
