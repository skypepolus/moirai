"""The C WordPiece tokenizer must match the Hugging Face fast tokenizer exactly."""
import os
import random
import subprocess
import sys
import tempfile
import unicodedata
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.expanduser(os.environ.get("MOIRAI_MINILM_DIR", "~/.moirae/models/all-MiniLM-L6-v2"))

SANITIZER = {"asan": ["-fsanitize=address,undefined", "-fno-sanitize-recover=undefined", "-g"],
             "tsan": ["-fsanitize=thread", "-g"]}.get(os.environ.get("MOIRAI_SANITIZE", ""), [])

SAMPLES = [
    "", " ", "Hello, world!", "The quick brown fox jumps over the lazy dog.",
    "naïve café Ünïcödé ŞİŁ İstanbul ǅ ß ﬁ", "Ångström ångström", "한국어 문장입니다 각 힣",
    "日本語のテキスト 中文文本 𠀀𪛖", "a[CLS]b [SEP] [PAD][UNK] [MASK]x [cls] [MASK",
    "tab\tnew\nline\r\nreturn\x00nul\u00adsoft\ufffdrepl\u200bzero", "emoji 😀🎉 and \U0001F9D1\u200d\U0001F4BB",
    "punct!?.,;:'\"()[]{}<>@#$%^&*-_=+/\\|~`", "x" * 150, "ab" * 60 + " tail", "unbelievably unaffable",
    "e\u0301 a\u0308 \u0915\u094d\u0937 \u0627\u0644\u0639\u0631\u0628\u064a\u0629", "𝒜𝓑𝓒 ½ ² ① ㎏ ℃",
    "   leading and trailing   ", "snake_case camelCase kebab-case 12,345.67 3.14",
]


def corpus():
    generator = random.Random(7)
    blocks = [(0x20, 0x7E), (0xA0, 0x24F), (0x300, 0x36F), (0x370, 0x5FF), (0x900, 0xDFF),
              (0x1100, 0x11FF), (0x2000, 0x2BFF), (0x3000, 0x30FF), (0x4E00, 0x4F00),
              (0xAC00, 0xAC80), (0xFE00, 0xFFEF), (0x1F300, 0x1F400), (0x20000, 0x20040)]
    texts = list(SAMPLES)
    for _ in range(400):
        pieces = []
        for _ in range(generator.randint(1, 40)):
            low, high = generator.choice(blocks)
            code = generator.randint(low, high)
            # Code points assigned after Unicode 3.2 are classified differently by
            # different library versions, so the comparison stays on stable ones.
            if (unicodedata.category(chr(code)) in ("Cs", "Cn") or
                    (code < 0x10000 and unicodedata.ucd_3_2_0.category(chr(code)) == "Cn")):
                continue
            pieces.append(chr(code))
            if generator.random() < 0.2:
                pieces.append(" ")
        texts.append("".join(pieces))
    return texts


def build_driver(directory):
    binary = os.path.join(directory, "wordpiece_dump")
    sources = [os.path.join(ROOT, "tests", "wordpiece_dump.c"),
               os.path.join(ROOT, "src", "wordpiece.c"), os.path.join(ROOT, "src", "buf.c")]
    command = ["xcrun", "--sdk", "macosx", "clang"] if sys.platform == "darwin" else ["cc"]
    subprocess.run(command + ["-std=c99", "-D_POSIX_C_SOURCE=200809L", "-D_DARWIN_C_SOURCE",
                              "-D_DEFAULT_SOURCE", "-O1", *SANITIZER, *sources, "-o", binary],
                   check=True, capture_output=True)
    return binary


@unittest.skipUnless(os.path.isfile(os.path.join(MODEL_DIR, "vocab.txt")), "MiniLM model is not installed")
class WordPieceParityTests(unittest.TestCase):
    def test_matches_fast_tokenizer(self):
        try:
            from transformers import AutoTokenizer
        except ImportError:
            self.skipTest("transformers is not installed")
        reference = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, use_fast=True)
        texts = corpus()
        with tempfile.TemporaryDirectory() as directory:
            binary = build_driver(directory)
            run = subprocess.run([binary, os.path.join(MODEL_DIR, "vocab.txt")],
                                 input="".join(text.encode().hex() + "\n" for text in texts),
                                 capture_output=True, text=True, check=True)
        lines = run.stdout.split("\n")[:-1]
        self.assertEqual(len(lines), len(texts))
        for text, line in zip(texts, lines):
            encoded = reference(text, add_special_tokens=False, return_offsets_mapping=True)
            expected = " ".join("%d:%d:%d" % (token, start, end) for token, (start, end)
                                in zip(encoded["input_ids"], encoded["offset_mapping"]))
            self.assertEqual(line, expected, repr(text))


if __name__ == "__main__":
    unittest.main()
