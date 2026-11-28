import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from moirai import filehash
from moirai.history_vectors import _fingerprint
from moirai.ownership import OwnershipError


class FileHashTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        filehash.clear()
        # A file written a moment ago is never trusted from the cache; these tests age their files instead.
        self.racy = filehash.RACY_SECONDS
        filehash.RACY_SECONDS = 0

    def tearDown(self):
        filehash.RACY_SECONDS = self.racy
        filehash.clear()
        self.directory.cleanup()

    def hashed(self, call):
        before = filehash.hashed_bytes()
        value = call()
        return value, filehash.hashed_bytes() - before

    def test_an_unchanged_file_is_hashed_once(self):
        path = self.root / "weights"
        path.write_bytes(b"x" * 5000)
        expected = hashlib.sha256(b"x" * 5000).hexdigest()
        self.assertEqual(self.hashed(lambda: filehash.sha256_file(path)), (expected, 5000))
        self.assertEqual(self.hashed(lambda: filehash.sha256_file(path)), (expected, 0))

    def test_a_file_that_changed_is_hashed_again_even_when_its_size_and_mtime_are_kept(self):
        path = self.root / "weights"
        path.write_bytes(b"a" * 100)
        stamp = os.stat(path)
        first = filehash.sha256_file(path)
        path.write_bytes(b"b" * 100)
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))  # ctime still moves, so the key does too
        second, read = self.hashed(lambda: filehash.sha256_file(path))
        self.assertEqual(second, hashlib.sha256(b"b" * 100).hexdigest())
        self.assertNotEqual(first, second)
        self.assertEqual(read, 100)

    def test_a_file_written_just_now_is_not_trusted_from_the_cache(self):
        filehash.RACY_SECONDS = 3600
        path = self.root / "weights"
        path.write_bytes(b"x" * 10)
        self.assertEqual(self.hashed(lambda: filehash.sha256_file(path))[1], 10)
        self.assertEqual(self.hashed(lambda: filehash.sha256_file(path))[1], 10)

    def test_a_missing_file_or_a_directory_is_an_error(self):
        with self.assertRaises(OwnershipError):
            filehash.sha256_file(self.root / "absent")
        with self.assertRaises(OwnershipError):
            filehash.sha256_file(self.root)

    def test_weights_digests_split_the_header_from_the_rest(self):
        path = self.root / "weights.aot"
        body = bytes(range(256)) * 20
        path.write_bytes(b"H" * 64 + body)
        header, rest, whole = filehash.weights_digests(path)
        self.assertEqual(header, b"H" * 64)
        self.assertEqual(rest, hashlib.sha256(body).digest()[:16])
        self.assertEqual(whole, hashlib.sha256(b"H" * 64 + body).hexdigest())
        self.assertEqual(self.hashed(lambda: filehash.weights_digests(path))[1], 0)
        self.assertEqual(self.hashed(lambda: filehash.sha256_file(path))[1], len(body) + 64,
                         "the two hashes are remembered separately")

    def test_a_model_directory_fingerprint_keeps_its_value_and_is_computed_once(self):
        model = self.root / "model"
        (model / "sub").mkdir(parents=True)
        (model / "config.json").write_bytes(b"{}")
        (model / "sub" / "vocab.txt").write_bytes(b"one\ntwo\n")
        reference = hashlib.sha256()
        for name, data in (("config.json", b"{}"), ("sub/vocab.txt", b"one\ntwo\n")):
            reference.update(name.encode() + b"\0" + data + b"\0")
        _, value = _fingerprint(str(model))
        self.assertEqual(value, reference.hexdigest())
        self.assertEqual(self.hashed(lambda: _fingerprint(str(model)))[1], 0)
        (model / "sub" / "vocab.txt").write_bytes(b"one\nTWO\n")
        changed, read = self.hashed(lambda: _fingerprint(str(model))[1])
        self.assertNotEqual(changed, value)
        self.assertEqual(read, 2 + 8)
        (model / "new.txt").write_bytes(b"!")
        self.assertNotEqual(_fingerprint(str(model))[1], changed, "a new file changes the fingerprint")


if __name__ == "__main__":
    unittest.main()
