"""The gateway's prompt must tokenize like the model's own input frontend does.

Each model's frontend has its chat template built in. For one user message, the
tokens it produces from `--prompt` must equal the tokens produced from the
gateway's framed prompt (`--raw`). If the gateway sends a special token such as
<|im_end|> as ordinary text, the model sees different tokens and answers badly:
Granite 4.2 and Mamba-Codestral ran on into invented turns that way.

Needs the Moirae frontends (installed under ~/.moirae/bin or built in ../moirae/build) and
their vocabularies; models without them are skipped. Dummy datagram sockets stand in for the
backend and the output frontend.
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from moirai import wire  # noqa: E402
from moirai.chat_templates import CATALOG, render_segments  # noqa: E402

REAL = Path.home() / ".moirae"
BUILD = ROOT.parent / "moirae" / "build"
# catalog template -> (frontend binary prefix, installed directory, build directory)
FRONTENDS = {
    "granite-4.2-8b": ("granite", REAL / "bin/granite-4.2/8b", BUILD / "granite-4.2/8b"),
    "mamba-codestral-7b": ("codestral", REAL / "bin/mamba-codestral-7b", BUILD / "mamba-codestral-7b"),
    "granite-4.0-h-small": ("granite_h", REAL / "bin/granite-4.0-h-small", BUILD / "granite-4.0-h-small"),
    "deepseek-r1-distill-qwen-32b": ("deepseek", REAL / "bin/deepseek-r1-distill-qwen-32b",
                                     BUILD / "deepseek-r1-distill-qwen-32b"),
    "deepseek-v2-lite-chat": ("deepseek_v2", REAL / "bin/deepseek-v2-lite-chat", BUILD / "deepseek-v2-lite-chat"),
    "kanana-2-30b-a3b-instruct": ("kanana", REAL / "bin/kanana-2-30b-a3b", BUILD / "kanana-2-30b-a3b"),
    "bitnet-b1.58-2b-4t": ("bitnet", REAL / "bin/bitnet-b1.58-2b-4t", BUILD / "bitnet-b1.58-2b-4t"),
    "falcon3-10b-instruct": ("falcon3", REAL / "bin/falcon3-10b-instruct-1.58bit",
                             BUILD / "falcon3-10b-instruct-1.58bit"),
    "jamba-v0.1": ("jamba", REAL / "bin/jamba-v0.1", BUILD / "jamba-v0.1"),
    "zamba2-7b-instruct": ("zamba2", REAL / "bin/zamba2-7b-instruct", BUILD / "zamba2-7b-instruct"),
}
TEXT = "What is 2 plus 2? Answer briefly."


def read_tokens(path):
    data = path.read_bytes()
    tokens = [int.from_bytes(data[i:i + 4], "little") for i in range(0, len(data), 4)]
    while tokens and tokens[-1] == 0:
        tokens.pop()
    return tokens


class TemplateTokenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Unix socket paths are short, and the frontends find their files under HOME.
        cls.home = Path(tempfile.mkdtemp(prefix="tt-", dir="/tmp"))
        (cls.home / ".moirae").mkdir()
        for name in ("bin", "models", "weights"):
            if (REAL / name).exists():
                (cls.home / ".moirae" / name).symlink_to(REAL / name)
        cls.env = dict(os.environ, HOME=str(cls.home))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.home, ignore_errors=True)

    def tokens(self, prefix, directory, arguments, stdin=None):
        created = subprocess.run([str(directory / f"{prefix}_session_create")], env=self.env,
                                 capture_output=True, text=True, check=True).stdout.strip()
        session = self.home / ".moirae" / "session" / created
        sockets = []
        for name in ("backend.sock", "output.sock"):
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            sock.bind(str(session / name))
            sockets.append(sock)
        try:
            result = subprocess.run([str(directory / f"{prefix}_input_frontend"), "--session-id", created,
                                     *arguments], input=stdin, env=self.env, capture_output=True, timeout=60)
        finally:
            for sock in sockets:
                sock.close()
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        return read_tokens(session / "history.tokens")

    def test_gateway_prompt_tokenizes_like_the_frontend_template(self):
        checked = 0
        for template, (prefix, installed, built) in FRONTENDS.items():
            directory = next((d for d in (built, installed) if (d / f"{prefix}_input_frontend").exists()
                              and (d / f"{prefix}_session_create").exists()), None)
            if directory is None or template not in CATALOG:
                continue
            with self.subTest(template=template):
                direct = self.tokens(prefix, directory, ["--prompt", TEXT])
                framed = wire.encode_segments(render_segments(template, [("user", TEXT)]))
                self.assertEqual(self.tokens(prefix, directory, ["--raw"], framed), direct)
                checked += 1
        if not checked:
            self.skipTest("no Moirae frontends are installed or built")


if __name__ == "__main__":
    unittest.main()
