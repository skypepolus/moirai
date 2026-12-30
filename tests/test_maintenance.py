import contextlib
import errno
import fcntl
import io
import json
import os
import socket
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from moirai import history, history_vectors, maintenance
from moirai.conversation import Conversation
from moirai.coordinator import Session
from moirai.ownership import OwnershipError, SessionOwnership, maintenance_lock


ROOT = Path(__file__).resolve().parents[1]
FAKE = str(ROOT / "tests" / "fake_moirae.py")
SOURCE = "1234567890ABCDEF"
ENGINE = "FEDCBA0987654321"
ORPHAN = "0123456789ABCDEF"


class MaintenanceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.owners = self.root / "owners"
        self.engines = self.root / "engines"
        self.other = self.root / "other"
        for path in (self.owners, self.engines, self.other):
            path.mkdir(mode=0o700)
        cmd = lambda role: [sys.executable, FAKE, role]
        self.model = {role: cmd(role) for role in ("session_create", "backend", "shutdown")}
        self.model.update(input_frontend=cmd("input"), output_frontend=cmd("output"),
                          chat_template="qwen2.5-32b")
        self.config = self.root / "config.json"
        self.config.write_text(json.dumps({"models": {"fake": self.model},
                                           "session_root": str(self.engines),
                                           "ownership_root": str(self.owners),
                                           "ready_timeout": 5, "reply_timeout": 5}))
        self.env = dict(os.environ, FAKE_MOIRAE_ROOT=str(self.engines))

    def engine(self, session_id):
        directory = self.engines / session_id
        directory.mkdir(mode=0o700)
        for name in ("context.meta", "backend.lock"):
            (directory / name).touch(mode=0o600)
        return directory

    def test_fake_engine_exits_when_its_gateway_parent_disappears(self):
        session_id = "ABCDEF0123456789"
        session = self.engine(session_id)
        launcher = (
            "import subprocess,sys;"
            "p=[sys.executable,sys.argv[1],'backend','--session-id',sys.argv[2]];"
            "subprocess.Popen(p,stdout=subprocess.DEVNULL,env=dict(__import__('os').environ));"
            "p[2]='output';"
            "subprocess.Popen(p,stdout=subprocess.DEVNULL,env=dict(__import__('os').environ))"
        )
        subprocess.run([sys.executable, "-c", launcher, FAKE, session_id], env=self.env,
                       check=True, timeout=5)
        pids = []
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            paths = [session / "backend.pid", session / "output.pid"]
            if all(path.exists() for path in paths):
                pids = [int(path.read_text()) for path in paths]
                break
            time.sleep(0.02)
        self.assertEqual(len(pids), 2)

        def alive(pid):
            try:
                os.kill(pid, 0)
                return True
            except ProcessLookupError:
                return False

        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and any(alive(pid) for pid in pids):
            time.sleep(0.02)
        try:
            self.assertFalse(any(alive(pid) for pid in pids))
        finally:
            for pid in pids:
                if alive(pid):
                    os.kill(pid, 9)
        self.assertFalse((session / "backend.sock").exists())

    def source(self):
        self.engine(ENGINE)
        owner = SessionOwnership(str(self.owners), ENGINE, "fake", self.model,
                                 str(self.engines), new=True, conversation_id=SOURCE)
        owner.save("active", 1)
        owner.close()
        (self.owners / SOURCE).mkdir(mode=0o700)
        conversation = Conversation(str(self.owners), SOURCE, create=True)
        conversation.data["title"] = "Recovered title"
        conversation.data["messages"] = [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "answer", "controls": []},
        ]
        conversation.add_link(SimpleNamespace(id=ENGINE, model="fake", cfg=self.model),
                              str(self.engines), 2)
        conversation.begin("unfinished", True)
        conversation.close()
        return self.owners / SOURCE / "conversation.json"

    def state_source(self, kind):
        templates = {
            "qwen": "qwen3.8-27b",
            "muse": "muse-glimmer-1.5-30b",
            "rwkv": "rwkv7-1.5b-20260805",
            "granite": "granite-4.2-30b-512k-kivi8-g128",
        }
        self.model["chat_template"] = templates[kind]
        source = self.source()
        conversation = json.loads(source.read_text())
        conversation.update(status="clean", pending=False, pending_user=None)
        source.write_text(json.dumps(conversation))
        owner = self.owners / ENGINE / "session.json"
        record = json.loads(owner.read_text())
        record["status"] = "clean"
        owner.write_text(json.dumps(record, sort_keys=True))

        end = 12
        meta = struct.pack(
            "<8sIIQQQQIIQI128sI64s32s",
            b"MOIRAE01", 4, 296, int(ENGINE, 16),
            0, end, 64, 128, 0, 0, 0, b"",
            0, b"test-model", b"fp16")
        (self.engines / ENGINE / "context.meta").write_bytes(meta)
        (self.engines / ENGINE / "history.tokens").write_bytes(
            struct.pack("<%dI" % 64, *range(64)))
        if kind == "rwkv":
            payload = b"C" * 4 + b"T" * 4 + b"W" * 4 + b"F" * 4
            header = struct.pack(
                "<8sIIQIIIIII64sQQQQQ",
                b"RWKVST03", 3, 152, end,
                1, 1, 1, 1, 4, 0, b"R" * 64,
                4, 4, 4, 4, 0)
            (self.engines / ENGINE / "rwkv.state").write_bytes(header + payload)
        elif kind == "granite":
            payload = b"granite-kv-state"
            header = struct.pack(
                "<8sIIQQQIIQQ",
                b"GRNTUR02", 2, 64, 0, end, 123, 0, 1,
                len(payload), 1024)
            (self.engines / ENGINE / "attention.kv").write_bytes(
                header + payload + bytes(32))
        else:
            payload = b"SSSSCCCC"
            header = struct.pack(
                "<8sIIIIQQQ32s",
                b"MAMBAST1", 1, 80, 0, 1, end, 4, 4, b"M" * 32)
            (self.engines / ENGINE / "mamba.state").write_bytes(header + payload)
            (self.engines / ENGINE / "attention.kv").write_bytes(b"parent-kv-state")
            patches = self.engines / ENGINE / "images"
            patches.mkdir(mode=0o700)
            (patches / "3.patches").write_bytes(b"image-patches")
        self.config.write_text(json.dumps({
            "models": {"fake": self.model},
            "session_root": str(self.engines),
            "ownership_root": str(self.owners),
            "ready_timeout": 5, "reply_timeout": 5,
        }))
        return source

    def write_history_indexes(self):
        directory = self.owners / SOURCE
        messages, digest = history._snapshot(str(directory), SOURCE)
        full = directory / history.INDEX_NAME
        with sqlite3.connect(full) as db:
            db.execute("CREATE TABLE metadata (version INTEGER NOT NULL, "
                       "conversation_id TEXT NOT NULL, digest TEXT NOT NULL)")
            db.execute("CREATE VIRTUAL TABLE messages USING fts5("
                       "position UNINDEXED, role UNINDEXED, content)")
            db.execute("INSERT INTO metadata VALUES (?, ?, ?)",
                       (history.INDEX_VERSION, SOURCE, digest))
            db.executemany("INSERT INTO messages VALUES (?, ?, ?)",
                           ((i, message["role"], message["content"])
                            for i, message in enumerate(messages)))
        full.chmod(0o600)
        vector = directory / history_vectors.INDEX_NAME
        with sqlite3.connect(vector) as db:
            db.execute("CREATE TABLE metadata (version INTEGER NOT NULL, "
                       "conversation_id TEXT NOT NULL, digest TEXT NOT NULL, "
                       "model TEXT NOT NULL)")
            db.execute("CREATE TABLE chunks (position INTEGER NOT NULL, "
                       "start INTEGER NOT NULL, end INTEGER NOT NULL, "
                       "vector BLOB NOT NULL)")
            db.execute("CREATE TABLE progress (message_count INTEGER NOT NULL)")
            db.execute("INSERT INTO metadata VALUES (?, ?, ?, ?)",
                       (history_vectors.INDEX_VERSION, SOURCE, digest, "embedding-v1"))
            db.execute("INSERT INTO progress VALUES (?)", (len(messages),))
            db.execute("INSERT INTO chunks VALUES (0, 0, 5, ?)",
                       (struct.pack("<3f", 1.0, 0.0, 0.0),))
        vector.chmod(0o600)

    def test_fork_preserves_pending_and_replays_completed_history(self):
        source = self.source()
        before = source.read_bytes()
        with mock.patch.object(maintenance, "_processes", return_value=[]):
            report = maintenance.inspect(str(self.owners), SOURCE)
            self.assertNotIn("pending_user", report)
            self.assertEqual(maintenance.inspect(str(self.owners), SOURCE, True)["pending_user"],
                             "unfinished")
            result = maintenance.fork(str(self.owners), SOURCE)
        self.assertEqual(source.read_bytes(), before)
        fork_id = result["conversation_id"]
        record = Conversation.read(str(self.owners / fork_id / "conversation.json"), fork_id)
        self.assertEqual((record["status"], record["pending"], record["title"]),
                         ("clean", False, "Recovered title"))
        self.assertEqual(record["links"], [])
        self.assertEqual([m["content"] for m in record["messages"]], ["first", "answer"])
        result = subprocess.run([sys.executable, "-m", "moirai.terminal", "--config",
                                 str(self.config), "--model", "fake", "--resume", fork_id],
                                cwd=ROOT, env=self.env, input="next\n/quit\n",
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("echo:", result.stdout)
        updated = Conversation.read(str(self.owners / fork_id / "conversation.json"), fork_id)
        self.assertNotEqual(updated["links"][0]["id"], ENGINE)
        log = (self.engines / updated["links"][0]["id"] / "log").read_text()
        self.assertIn("first", log)
        self.assertIn("answer", log)
        self.assertNotIn("unfinished", log)
        self.assertEqual(source.read_bytes(), before)

    def assert_state_fork(self, kind):
        source = self.state_source(kind)
        conversation_before = source.read_bytes()
        state_name = "rwkv.state" if kind == "rwkv" else "attention.kv"
        state_path = self.engines / ENGINE / state_name
        state_before = state_path.read_bytes()
        from moirai import compaction
        compaction.save_state(str(self.owners / SOURCE), {
            "covers": 2,
            "digest": compaction.digest([("user", "first"), ("assistant", "answer")]),
            "summary": "The user said first.",
            "engine": ENGINE,
        })
        self.write_history_indexes()
        with mock.patch.object(maintenance, "_processes", return_value=[]):
            result = maintenance.fork(
                str(self.owners), SOURCE, {"fake": self.model})
        self.assertEqual((result["mode"], result["state_kind"]), ("state", kind))
        fork_id = result["conversation_id"]
        self.assertEqual(result["engine_id"], fork_id)
        self.assertEqual(result["history_indexes"],
                         [history.INDEX_NAME, history_vectors.INDEX_NAME])
        target = self.engines / fork_id
        record = Conversation.read(
            str(self.owners / fork_id / "conversation.json"), fork_id)
        self.assertEqual(record["links"][0]["id"], fork_id)
        self.assertEqual(record["links"][0]["revision"], 2)
        owner = json.loads((self.owners / fork_id / "session.json").read_text())
        self.assertEqual(
            (owner["session_id"], owner["conversation_id"], owner["status"], owner["turns"]),
            (fork_id, fork_id, "clean", 1))
        meta = (target / "context.meta").read_bytes()
        self.assertEqual(int.from_bytes(meta[16:24], "little"), int(fork_id, 16))
        self.assertEqual(meta[52:68], bytes(16))
        self.assertEqual(meta[64:68], bytes(4))
        self.assertEqual((target / maintenance.BACKEND_LOCK).read_bytes(), b"")
        self.assertFalse((target / "backend.sock").exists())
        self.assertFalse((target / "output.sock").exists())
        self.assertEqual((target / "history.tokens").read_bytes(),
                         (self.engines / ENGINE / "history.tokens").read_bytes())
        cloned = target / state_name
        self.assertEqual(cloned.read_bytes(), state_before)
        cloned.write_bytes(b"forked-state")
        self.assertEqual(state_path.read_bytes(), state_before)
        self.assertEqual((compaction.load_state(str(self.owners / fork_id)))["engine"], fork_id)
        _, digest = history._snapshot(str(self.owners / fork_id), fork_id)
        for name in (history.INDEX_NAME, history_vectors.INDEX_NAME):
            with sqlite3.connect(self.owners / SOURCE / name) as db:
                self.assertEqual(
                    db.execute("SELECT conversation_id, digest FROM metadata").fetchone(),
                    (SOURCE, digest))
            with sqlite3.connect(self.owners / fork_id / name) as db:
                columns = 3 if name == history.INDEX_NAME else 4
                row = db.execute(
                    "SELECT * FROM metadata").fetchone()
                self.assertEqual(row[0], 1)
                self.assertEqual(row[1], fork_id)
                self.assertEqual(row[2], digest)
                self.assertEqual(len(row), columns)
        self.assertEqual(
            history.search(str(self.owners), fork_id, "first")["results"][0]["message_index"], 0)
        if kind in ("qwen", "muse"):
            self.assertEqual((target / "images" / "3.patches").read_bytes(), b"image-patches")
        self.assertEqual(source.read_bytes(), conversation_before)
        self.assertEqual(list(self.owners.glob(".fork-*")), [])
        self.assertEqual(list(self.engines.glob(".fork-*")), [])

    def test_fork_clones_qwen_checkpoint_without_changing_source(self):
        self.assert_state_fork("qwen")

    def test_state_fork_allows_model_specific_control_records(self):
        source = self.state_source("qwen")
        conversation = Conversation(
            str(self.owners), SOURCE, allow_unclean=True)
        try:
            conversation.data["messages"][1]["controls"] = [
                "think", "/think"]
            conversation.data["messages"][1]["tool_events"] = [{
                "name": "clock/now", "arguments": {}, "result": {"time": "now"}
            }]
            link = conversation.data["links"][0]
            link["digest"] = conversation._digest()
            conversation.save()
        finally:
            conversation.close()
        with mock.patch.object(maintenance, "_processes", return_value=[]):
            result = maintenance.fork(
                str(self.owners), SOURCE, {"fake": self.model})
        self.assertEqual(result["mode"], "state")
        child = result["conversation_id"]
        cloned = Conversation.read(
            str(self.owners / child / "conversation.json"), child)
        self.assertEqual(cloned["messages"][1]["controls"],
                         ["think", "/think"])
        self.assertEqual(
            cloned["messages"][1]["tool_events"][0]["name"], "clock/now")

    def test_fork_clones_muse_checkpoint_without_changing_source(self):
        self.assert_state_fork("muse")

    def test_fork_clones_rwkv_state_without_changing_source(self):
        self.assert_state_fork("rwkv")

    def test_fork_clones_granite_completed_turn_without_changing_source(self):
        self.assert_state_fork("granite")

    def test_state_fork_resumes_without_creating_a_new_engine_session(self):
        self.state_source("qwen")
        with mock.patch.object(maintenance, "_processes", return_value=[]):
            fork_id = maintenance.fork(
                str(self.owners), SOURCE, {"fake": self.model})["conversation_id"]
        env = dict(self.env, FAKE_MOIRAE_TRACK_CREATES="1")
        result = subprocess.run(
            [sys.executable, "-m", "moirai.terminal", "--config", str(self.config),
             "--model", "fake", "--resume", fork_id],
            cwd=ROOT, env=env, input="next\n/quit\n",
            capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("echo:", result.stdout)
        self.assertFalse((self.root / "engines.creates").exists())
        conversation = Conversation.read(
            str(self.owners / fork_id / "conversation.json"), fork_id)
        self.assertEqual(conversation["links"][0]["id"], fork_id)
        self.assertEqual(conversation["links"][0]["revision"], len(conversation["messages"]))

    def test_fork_cli_enables_state_cloning_from_the_configured_model(self):
        self.state_source("qwen")
        result = subprocess.run(
            [sys.executable, "-m", "moirai.maintenance", "--config", str(self.config),
             "fork", SOURCE, "--confirm", "FORK " + SOURCE],
            cwd=ROOT, env=self.env, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["mode"], "state")
        self.assertTrue((self.engines / report["engine_id"] / "attention.kv").is_file())

    def test_fork_replays_when_clonefile_is_unavailable(self):
        self.state_source("qwen")
        with mock.patch.object(maintenance, "_processes", return_value=[]), \
                mock.patch.object(maintenance, "_clone_file",
                                  side_effect=maintenance._StateUnavailable("clonefile unavailable")):
            result = maintenance.fork(str(self.owners), SOURCE, {"fake": self.model})
        self.assertEqual(result["mode"], "replay")
        self.assertIn("clonefile unavailable", result["state_fallback"])
        record = Conversation.read(
            str(self.owners / result["conversation_id"] / "conversation.json"),
            result["conversation_id"])
        self.assertEqual(record["links"], [])
        self.assertFalse((self.engines / result["conversation_id"]).exists())
        self.assertEqual(list(self.owners.glob(".fork-*")), [])
        self.assertEqual(list(self.engines.glob(".fork-*")), [])

    def test_fork_replays_when_clean_checkpoint_is_missing(self):
        self.state_source("qwen")
        (self.engines / ENGINE / "mamba.state").unlink()
        with mock.patch.object(maintenance, "_processes", return_value=[]):
            result = maintenance.fork(
                str(self.owners), SOURCE, {"fake": self.model})
        self.assertEqual(result["mode"], "replay")
        self.assertIn("mamba.state", result["state_fallback"])
        self.assertFalse((self.engines / result["conversation_id"]).exists())

    def test_fork_replays_when_granite_has_only_a_prefill_checkpoint(self):
        self.state_source("granite")
        (self.engines / ENGINE / "attention.kv").write_bytes(
            b"GRNPFL01" + bytes(56))
        with mock.patch.object(maintenance, "_processes", return_value=[]):
            result = maintenance.fork(
                str(self.owners), SOURCE, {"fake": self.model})
        self.assertEqual(result["mode"], "replay")
        self.assertIn("completed Granite turn", result["state_fallback"])
        self.assertFalse((self.engines / result["conversation_id"]).exists())

    def test_fork_replays_a_stale_granite_completed_turn(self):
        self.state_source("granite")
        path = self.engines / ENGINE / "attention.kv"
        header = list(struct.unpack("<8sIIQQQIIQQ", path.read_bytes()[:64]))
        header[4] = 11
        path.write_bytes(
            struct.pack("<8sIIQQQIIQQ", *header)
            + path.read_bytes()[64:])
        with mock.patch.object(maintenance, "_processes", return_value=[]):
            result = maintenance.fork(
                str(self.owners), SOURCE, {"fake": self.model})
        self.assertEqual(result["mode"], "replay")
        self.assertIn("current history", result["state_fallback"])
        self.assertFalse((self.engines / result["conversation_id"]).exists())

    def test_fork_removes_reserved_state_directories_after_clone_io_error(self):
        self.state_source("qwen")
        with mock.patch.object(maintenance, "_processes", return_value=[]), \
                mock.patch.object(
                    maintenance, "_clone_file",
                    side_effect=OSError(errno.EIO, "I/O failed")):
            with self.assertRaises(OSError):
                maintenance.fork(str(self.owners), SOURCE, {"fake": self.model})
        self.assertEqual(
            {entry.name for entry in self.owners.iterdir() if entry.name != ".maintenance.lock"},
            {SOURCE, ENGINE})
        self.assertEqual(
            {entry.name for entry in self.engines.iterdir()}, {ENGINE})

    def test_fork_carries_the_summary_of_the_messages_it_copies(self):
        from moirai import compaction
        self.source()
        state = {"covers": 2, "digest": compaction.digest([("user", "first"), ("assistant", "answer")]),
                 "summary": "The user said first.", "engine": ENGINE}
        compaction.save_state(str(self.owners / SOURCE), state)
        with mock.patch.object(maintenance, "_processes", return_value=[]):
            fork_id = maintenance.fork(str(self.owners), SOURCE)["conversation_id"]
        self.assertEqual(compaction.load_state(str(self.owners / fork_id)), state)

    def test_fork_omits_a_stale_sqlite_index_without_failing(self):
        self.state_source("qwen")
        self.write_history_indexes()
        with sqlite3.connect(self.owners / SOURCE / history.INDEX_NAME) as db:
            db.execute("UPDATE metadata SET digest = ?", ("0" * 64,))
        with mock.patch.object(maintenance, "_processes", return_value=[]):
            result = maintenance.fork(
                str(self.owners), SOURCE, {"fake": self.model})
        child = self.owners / result["conversation_id"]
        self.assertEqual(result["mode"], "state")
        self.assertFalse((child / history.INDEX_NAME).exists())
        self.assertTrue((child / history_vectors.INDEX_NAME).is_file())
        self.assertEqual(result["history_indexes"], [history_vectors.INDEX_NAME])
        self.assertIn(history.INDEX_NAME, result["history_index_fallback"])
        self.assertIn("stale", result["history_index_fallback"])

    def test_fork_omits_a_sqlite_index_with_a_live_sidecar(self):
        self.state_source("qwen")
        self.write_history_indexes()
        (self.owners / SOURCE / (history.INDEX_NAME + "-wal")).touch(mode=0o600)
        with mock.patch.object(maintenance, "_processes", return_value=[]):
            result = maintenance.fork(
                str(self.owners), SOURCE, {"fake": self.model})
        child = self.owners / result["conversation_id"]
        self.assertEqual(result["mode"], "state")
        self.assertFalse((child / history.INDEX_NAME).exists())
        self.assertTrue((child / history_vectors.INDEX_NAME).is_file())
        self.assertIn("sidecar", result["history_index_fallback"])

    def test_fork_refuses_active_or_uncertain_engines(self):
        self.source()
        lock_path = self.engines / ENGINE / "backend.lock"
        with lock_path.open("r+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with mock.patch.object(maintenance, "_processes", return_value=[]):
                with self.assertRaises(OwnershipError):
                    maintenance.fork(str(self.owners), SOURCE)
        lock_path.unlink()
        with mock.patch.object(maintenance, "_processes", return_value=[]):
            with self.assertRaises(FileNotFoundError):
                maintenance.fork(str(self.owners), SOURCE)

    def test_fork_refuses_incomplete_or_control_token_history(self):
        source = self.source()
        for field, value in (("complete", False), ("replayable", False)):
            data = json.loads(source.read_text())
            data[field] = value
            source.write_text(json.dumps(data))
            with self.assertRaises(OwnershipError):
                maintenance.fork(str(self.owners), SOURCE)
            data[field] = True
            source.write_text(json.dumps(data))
        data["messages"][1]["controls"] = ["think"]
        source.write_text(json.dumps(data))
        with self.assertRaises(OwnershipError):
            maintenance.fork(str(self.owners), SOURCE)
        data["messages"][1]["controls"] = []
        data["messages"][1]["tool_events"] = [{
            "name": "clock/now", "arguments": {}, "result": {"time": "now"}
        }]
        source.write_text(json.dumps(data))
        with self.assertRaises(OwnershipError):
            maintenance.fork(str(self.owners), SOURCE)

    def test_inspect_reports_missing_engine_and_owner(self):
        self.source()
        os.rename(self.engines / ENGINE, self.engines / "saved")
        os.rename(self.owners / ENGINE, self.owners / "saved")
        with mock.patch.object(maintenance, "_processes", return_value=[]):
            engine = maintenance.inspect(str(self.owners), SOURCE)["engines"][0]
        self.assertEqual((engine["directory"], engine["owner_lock"], engine["owner"]),
                         ("missing", "missing", None))

    def test_gc_blocks_references_corruption_and_root_locks(self):
        self.source()
        self.engine(ORPHAN)
        with mock.patch.object(maintenance, "_processes", return_value=[]):
            result = maintenance.gc_list(str(self.engines), [str(self.owners)])
            self.assertEqual(result["unreferenced_session_ids"], [ORPHAN])
            with self.assertRaisesRegex(OwnershipError, "referenced"):
                maintenance.gc_delete(str(self.engines), [str(self.owners)], ENGINE)
            fd = maintenance_lock(str(self.owners))
            try:
                with self.assertRaises(OwnershipError):
                    maintenance.gc_delete(str(self.engines), [str(self.owners)], ORPHAN)
            finally:
                os.close(fd)
            corrupt = self.other / "AAAAAAAAAAAAAAAA"
            corrupt.mkdir(mode=0o700)
            (corrupt / "conversation.json").write_text("{")
            os.chmod(corrupt / "conversation.json", 0o600)
            with self.assertRaises(OwnershipError):
                maintenance.gc_delete(str(self.engines),
                                      [str(self.owners), str(self.other)], ORPHAN)
        self.assertTrue((self.engines / ORPHAN).is_dir())

    def test_exclusive_maintenance_lock_blocks_engine_creation(self):
        fd = maintenance_lock(str(self.owners), exclusive=True)
        try:
            with mock.patch("moirai.coordinator.subprocess.run") as create:
                with self.assertRaises(OwnershipError):
                    Session("fake", self.model, str(self.engines), 5,
                            ownership_root=str(self.owners))
                create.assert_not_called()
        finally:
            os.close(fd)

    def test_gc_checks_other_roots_and_deletes_only_unreferenced(self):
        self.source()
        self.engine(ORPHAN)
        with mock.patch.object(maintenance, "_processes", return_value=[]):
            self.assertIn(ENGINE, maintenance.gc_list(
                str(self.engines), [str(self.other)])["unreferenced_session_ids"])
            self.assertNotIn(ENGINE, maintenance.gc_list(
                str(self.engines), [str(self.other), str(self.owners)])["unreferenced_session_ids"])
            result = maintenance.gc_delete(str(self.engines),
                                           [str(self.owners), str(self.other)], ORPHAN)
        self.assertEqual(result["status"], "deleted")
        self.assertFalse((self.engines / ORPHAN).exists())
        self.assertTrue((self.engines / ENGINE).is_dir())

    def test_gc_refuses_locks_sockets_and_symlinks(self):
        directory = self.engine(ORPHAN)
        with mock.patch.object(maintenance, "_processes", return_value=[]):
            with (directory / "backend.lock").open("r+") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaises(OwnershipError):
                    maintenance.gc_delete(str(self.engines), [str(self.owners)], ORPHAN)
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
                sock.bind(str(directory / "backend.sock"))
            with self.assertRaises(OwnershipError):
                maintenance.gc_delete(str(self.engines), [str(self.owners)], ORPHAN)
            (directory / "backend.sock").unlink()
            (directory / "context.meta").unlink()
            (directory / "context.meta").symlink_to(self.config)
            with self.assertRaises(OSError):
                maintenance.gc_delete(str(self.engines), [str(self.owners)], ORPHAN)
        self.assertTrue(directory.is_dir())

    def test_gc_refuses_detected_processes(self):
        directory = self.engine(ORPHAN)
        with mock.patch.object(maintenance, "_processes", return_value=[{"pid": 42}]):
            with self.assertRaises(OwnershipError):
                maintenance.gc_delete(str(self.engines), [str(self.owners)], ORPHAN)
        self.assertTrue(directory.exists())

    def test_gc_reports_quarantine_when_removal_fails(self):
        self.engine(ORPHAN)
        with mock.patch.object(maintenance, "_processes", return_value=[]), \
                mock.patch.object(maintenance.shutil, "rmtree", side_effect=PermissionError("blocked")):
            with self.assertRaisesRegex(OwnershipError, "inspect quarantine"):
                maintenance.gc_delete(str(self.engines), [str(self.owners)], ORPHAN)
        quarantines = list(self.engines.glob(".moirai-gc-*"))
        self.assertEqual(len(quarantines), 1)
        self.assertTrue((quarantines[0] / ORPHAN).is_dir())
        self.assertFalse((self.engines / ORPHAN).exists())

    def test_discard_removes_an_idle_engine_session_and_keeps_a_busy_one(self):
        idle, busy = self.engine(ORPHAN), self.engine(SOURCE)
        with mock.patch.object(maintenance, "_processes", return_value=[]):
            with (busy / "backend.lock").open("r+") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertFalse(maintenance.discard_engine_session(str(self.engines), SOURCE))
            with mock.patch.dict(os.environ, {"MOIRAI_KEEP_ENGINE_SESSIONS": "1"}):
                self.assertFalse(maintenance.discard_engine_session(str(self.engines), ORPHAN))
            self.assertTrue(idle.is_dir())
            self.assertTrue(maintenance.discard_engine_session(str(self.engines), ORPHAN))
        self.assertFalse(idle.exists())
        self.assertTrue(busy.is_dir())
        self.assertEqual(list(self.engines.glob(".moirai-gc-*")), [])

    def test_a_session_that_fails_to_start_leaves_no_engine_directory(self):
        with mock.patch.dict(os.environ, self.env | {"FAKE_MOIRAE_START_DELAY": "5"}):
            with self.assertRaisesRegex(Exception, "start-up timed out"):
                Session("fake", self.model, str(self.engines), 1, ownership_root=str(self.owners))
        self.assertEqual([path.name for path in self.engines.iterdir()], [])

    def test_cli_requires_explicit_deletion_acknowledgements(self):
        self.engine(ORPHAN)
        base = [sys.executable, "-m", "moirai.maintenance", "--config", str(self.config),
                "gc", "delete", ORPHAN]
        for args in (["--confirm", "DELETE " + ORPHAN],
                     ["--quiescent", "--confirm", "wrong"]):
            result = subprocess.run(base + args, cwd=ROOT, env=self.env,
                                    capture_output=True, text=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertTrue((self.engines / ORPHAN).is_dir())
        result = subprocess.run(base + ["--quiescent", "--confirm", "DELETE " + ORPHAN],
                                cwd=ROOT, env=self.env, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse((self.engines / ORPHAN).exists())

    def test_stop_runs_only_configured_shutdown_and_preserves_record(self):
        source = self.source()
        before = source.read_bytes()
        proc = subprocess.Popen([sys.executable, FAKE, "backend", "--session-id", ENGINE],
                                env=self.env)
        def cleanup_process():
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)
        self.addCleanup(cleanup_process)
        for _ in range(100):
            if (self.engines / ENGINE / "backend.sock").exists():
                break
            proc.poll()
            time.sleep(0.02)
        rejected = subprocess.run(
            [sys.executable, "-m", "moirai.maintenance", "--config", str(self.config),
             "stop", SOURCE, ENGINE, "--confirm", "wrong"],
            cwd=ROOT, env=self.env, capture_output=True, text=True, timeout=10)
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIsNone(proc.poll())
        self.assertFalse((self.engines / ENGINE / "stop").exists())
        with mock.patch.dict(os.environ, {"FAKE_MOIRAE_ROOT": str(self.engines)}):
            result = maintenance.stop(str(self.owners), str(self.engines),
                                      {"fake": self.model}, SOURCE, ENGINE)
        proc.wait(timeout=5)
        self.assertEqual(result["status"], "stopped")
        self.assertEqual(source.read_bytes(), before)
        self.assertTrue(result["pending"])

    def test_failed_shutdown_preserves_pending_record(self):
        source = self.source()
        before = source.read_bytes()
        active = {"id": ENGINE, "backend_lock": "held", "processes": [],
                  "sockets": {"backend.sock": "missing", "output.sock": "missing"}}
        failure = SimpleNamespace(returncode=1, stderr="shutdown failed")
        with mock.patch.object(maintenance, "_engine_state", return_value=active), \
                mock.patch.object(maintenance.subprocess, "run", return_value=failure):
            with self.assertRaisesRegex(OwnershipError, "shutdown failed"):
                maintenance.stop(str(self.owners), str(self.engines),
                                 {"fake": self.model}, SOURCE, ENGINE)
        self.assertEqual(source.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
