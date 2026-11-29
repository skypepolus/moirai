"""Pictures and videos in chat messages.

A request carries a picture as a `data:` URL in an `image_url` content part, and a video (MP4 or QuickTime) as
one in a `video_url` part. The gateway keeps the bytes in a bounded in-memory store under the SHA-256 of the
bytes and puts a marker in the message text, where the picture belongs: OPEN, the first 32 hex digits of the
hash, CLOSE. A video's name is "v" and the first 31 hex digits, so the two kinds cannot be mistaken for each
other and a video's cost in tokens is known from its marker. Messages, conversation records and summaries then
hold only that marker; the bytes are put in the engine session (images/incoming/<name>, for the input
frontend's `FS name SUB` segment) when a prompt that holds the marker is sent. The frontend tells a video from
a picture by what the file holds.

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
MARKER = re.compile(OPEN + "([0-9a-fv][0-9a-f]{31})" + CLOSE)
PLACEHOLDER = "[picture]"
VIDEO_PLACEHOLDER = "[video]"

MAX_IMAGE_BYTES = 16 * 1024 * 1024
MAX_VIDEO_BYTES = 20 * 1024 * 1024
MAX_IMAGES = 16  # pictures and videos per request
MAX_VIDEOS = 2   # of them
STORE_BYTES = 256 * 1024 * 1024
# What a picture costs a context window at most: the 1,310,720-pixel default limit of the input frontend is
# 1,280 tokens, plus <|vision_start|> and <|vision_end|>.
IMAGE_TOKENS = 1282
# What a video is counted as: a clip of half a minute at 640 x 360 takes about 7,000 tokens (a group of 220 pads
# and the time for every second), a short one a few thousand. The gateway does not decode it; the engine refuses
# one that does not fit the window.
VIDEO_TOKENS = 8192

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


def is_video(data):
    """True when the bytes start like an MP4 or QuickTime movie: a size, then the name of an atom."""
    return len(data) > 12 and data[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip")


def is_video_name(name):
    return name.startswith("v")


def _decode_data_url(url, mime, limit, noun):
    if not isinstance(url, str):
        raise ImageError("%s must hold a string url" % ("image_url" if mime == "image" else "video_url"))
    head, comma, payload = url.partition(",")
    if not comma or not head.startswith("data:%s/" % mime) or not head.endswith(";base64"):
        raise ImageError("only base64 data:%s/... URLs are supported for %ss" % (mime, noun))
    if len(payload) > (limit * 4) // 3 + 4:
        raise ImageError("a %s exceeds %d MiB" % (noun, limit >> 20))
    try:
        data = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ImageError("a %s is not valid base64" % noun) from exc
    if not data or len(data) > limit:
        raise ImageError("a %s is empty or exceeds %d MiB" % (noun, limit >> 20))
    return data


def decode_url(url):
    """The bytes of a base64 `data:image/...` URL. Pictures are never fetched from the network."""
    data = _decode_data_url(url, "image", MAX_IMAGE_BYTES, "picture")
    if kind(data) is None:
        raise ImageError("a picture is not a PNG, JPEG, GIF, WebP, BMP or TIFF image")
    return data


def decode_video_url(url):
    """The bytes of a base64 `data:video/...` URL. Videos are never fetched from the network."""
    data = _decode_data_url(url, "video", MAX_VIDEO_BYTES, "video")
    if not is_video(data):
        raise ImageError("a video is not an MP4 or QuickTime movie")
    return data


def add(data, video=False):
    """Keeps the picture (or the video) and returns its marker."""
    global _size
    name = hashlib.sha256(data).hexdigest()[:32]
    if video:
        name = "v" + name[:31]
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
    """The pictures and videos a text holds, in order."""
    return MARKER.findall(text)


def placeholder(text):
    """The text with each picture as "[picture]" and each video as "[video]", for what cannot see them:
    summaries and searches."""
    return MARKER.sub(lambda match: VIDEO_PLACEHOLDER if is_video_name(match.group(1)) else PLACEHOLDER, text)


def without_pictures(text):
    """The text without its markers, and what they cost a window in tokens."""
    tokens = [0]

    def cost(match):
        tokens[0] += VIDEO_TOKENS if is_video_name(match.group(1)) else IMAGE_TOKENS
        return ""

    return MARKER.sub(cost, text), tokens[0]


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
