"""The native protocol (NATIVE_PROTOCOL.md) from a client's side: frames over the gateway's Unix socket.

Standard library only, and nothing from the gateway: the proxy, `moirai-chat` and any other client share it.
"""
from __future__ import annotations

import json
import os
import select
import socket
import struct

PROTOCOL = 1
MAX_FRAME = 32 * 1024 * 1024


class Unavailable(Exception):
    """The gateway cannot be reached on its socket (it is not running, or went away mid-request)."""


class BadRequest(Exception):
    pass


# ---- the native protocol, from the client's side ----

def default_socket(home=None, use_suite_home=True):
    if home is not None:
        root = os.path.join(os.path.abspath(os.path.expanduser(home)), ".moirai")
    else:
        root = os.environ.get("MOIRAI_PATH")
        if not root:
            suite = os.environ.get("MYTH_OF_ER_HOME") if use_suite_home else None
            root = os.path.join(suite, ".moirai") if suite else "~/.moirai"
    return os.path.join(os.path.expanduser(root), "run", "moirai.sock")


def _read_exactly(sock, count):
    data = bytearray()
    while len(data) < count:
        chunk = sock.recv(count - len(data))
        if not chunk:
            raise Unavailable("the gateway closed the connection")
        data.extend(chunk)
    return bytes(data)


class Exchange:
    """One native exchange: a request frame out, then frames in until the gateway closes. `close()` before the end
    detaches (the gateway finishes the reply on its own)."""

    def __init__(self, path, request, timeout=None):
        self.pending = []
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            self.sock.settimeout(10)
            self.sock.connect(path)
            body = json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            if len(body) > MAX_FRAME:
                raise BadRequest("the request is larger than the gateway takes")
            self.sock.sendall(struct.pack(">I", len(body)) + body)
            self.sock.settimeout(timeout)
        except (OSError, BadRequest) as error:
            self.close()
            if isinstance(error, BadRequest):
                raise
            raise Unavailable("the gateway is not available: %s" % error) from None

    def unread(self, frame):
        self.pending.append(frame)

    def wait(self, seconds):
        """Whether a frame can be read within `seconds` (a closed connection can: its end is what is read)."""
        if self.pending:
            return True
        try:
            return bool(select.select([self.sock], [], [], seconds)[0])
        except (OSError, ValueError):
            return True    # closed under us: reading says so

    def frame(self):
        """The next frame, or None when the gateway has closed the connection."""
        if self.pending:
            return self.pending.pop()
        try:
            header = self.sock.recv(4)
            if not header:
                return None
            if len(header) < 4:
                header += _read_exactly(self.sock, 4 - len(header))
            length = struct.unpack(">I", header)[0]
            if not 0 < length <= MAX_FRAME:
                raise Unavailable("the gateway sent a bad frame")
            return json.loads(_read_exactly(self.sock, length).decode("utf-8"))
        except (OSError, ValueError) as error:
            raise Unavailable("the gateway is not available: %s" % error) from None

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


class Gateway:
    def __init__(self, path):
        self.path = path
        self._default = None

    def unary(self, request, timeout=60):
        exchange = Exchange(
            self.path, dict({"v": PROTOCOL}, **request), timeout)
        try:
            frame = exchange.frame()
        finally:
            exchange.close()
        if frame is None:
            raise Unavailable("the gateway closed the connection")
        return frame

    def turn(self, request):
        return Exchange(self.path, dict({"v": PROTOCOL, "op": "turn"}, **request))

    def default_model(self):
        if self._default is None:
            reply = self.unary({"op": "models"})
            if not reply.get("ok"):
                raise Unavailable("the gateway did not list its models")
            self._default = reply["default"]
        return self._default
