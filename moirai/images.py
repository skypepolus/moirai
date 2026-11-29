"""Pictures in chat messages.

A request carries a picture as a `data:` URL in an `image_url` content part. The gateway keeps the bytes in
a bounded in-memory store under the SHA-256 of the bytes and puts a marker in the message text, where the
picture belongs: OPEN, the first 32 hex digits of the hash, CLOSE. Messages, conversation records and
summaries then hold only that marker; the bytes are put in the engine session (images/incoming/<name>, for
the input frontend's `FS name SUB` segment) when a prompt that holds the marker is sent.

Message text never holds OPEN or CLOSE: clean() removes them from every text the gateway takes from a
client and from a model's reply, so only add() makes a marker, and a client cannot name a picture it did not
send. The same names, limits and store are in the C gateway (src/images.c).
"""
import base64
import binascii
import collections
import hashlib
import os
import re
import tempfile
import threading

OPEN, CLOSE = "\ue002", "\ue003"
MARKER = re.compile(OPEN + "([0-9a-f]{32})" + CLOSE)
PLACEHOLDER = "[picture]"

MAX_IMAGE_BYTES = 16 * 1024 * 1024
MAX_IMAGES = 16  # per request
STORE_BYTES = 256 * 1024 * 1024
# What a picture costs a context window at most: the 1,310,720-pixel default limit of the input frontend is
# 1,280 tokens, plus <|vision_start|> and <|vision_end|>.
IMAGE_TOKENS = 1282

_lock = threading.Lock()
_store = collections.OrderedDict()
_size = 0


class ImageError(ValueError):
    pass


def clean(text):
    """The text without the characters a marker is made of."""
    return text.replace(OPEN, "").replace(CLOSE, "")


def kind(data):
    """The picture format the bytes start like, or None."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    if data[:2] == b"BM":
        return "bmp"
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        return "tiff"
    return None


def decode_url(url):
    """The bytes of a base64 `data:image/...` URL. Pictures are never fetched from the network."""
    if not isinstance(url, str):
        raise ImageError("image_url must hold a string url")
    head, comma, payload = url.partition(",")
    if not comma or not head.startswith("data:image/") or not head.endswith(";base64"):
        raise ImageError("only base64 data:image/... URLs are supported for pictures")
    if len(payload) > (MAX_IMAGE_BYTES * 4) // 3 + 4:
        raise ImageError("a picture exceeds %d MiB" % (MAX_IMAGE_BYTES >> 20))
    try:
        data = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ImageError("a picture is not valid base64") from exc
    if not data or len(data) > MAX_IMAGE_BYTES:
        raise ImageError("a picture is empty or exceeds %d MiB" % (MAX_IMAGE_BYTES >> 20))
    if kind(data) is None:
        raise ImageError("a picture is not a PNG, JPEG, GIF, WebP, BMP or TIFF image")
    return data


def add(data):
    """Keeps the picture and returns its marker."""
    global _size
    name = hashlib.sha256(data).hexdigest()[:32]
    with _lock:
        if name in _store:
            _store.move_to_end(name)
        else:
            _store[name] = data
            _size += len(data)
            while _size > STORE_BYTES and len(_store) > 1:
                _, dropped = _store.popitem(last=False)
                _size -= len(dropped)
    return OPEN + name + CLOSE


def get(name):
    with _lock:
        data = _store.get(name)
        if data is not None:
            _store.move_to_end(name)
        return data


def names(text):
    """The pictures a text holds, in order."""
    return MARKER.findall(text)


def placeholder(text):
    """The text with each picture as "[picture]", for what cannot see them: summaries and searches."""
    return MARKER.sub(PLACEHOLDER, text)


def without_pictures(text):
    """The text and the number of pictures it held, for a count of tokens."""
    return MARKER.subn("", text)


def stage(session_directory, name):
    """Puts the picture where the input frontend reads it: <session>/images/incoming/<name>."""
    data = get(name)
    if data is None:
        raise ImageError("a picture of this conversation is no longer available; send it again")
    directory = os.path.join(session_directory, "images", "incoming")
    os.makedirs(directory, mode=0o700, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=directory, prefix=".incoming-")
    try:
        with os.fdopen(descriptor, "wb") as target:
            target.write(data)
        os.replace(temporary, os.path.join(directory, name))
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
