"""Private, locked canonical conversations and their Moirae session links."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import stat
import tempfile

from .ownership import OwnershipError, _identity, _private_directory, maintenance_lock


class Conversation:
    def __init__(self, root, session_id, create=False, complete=True, allow_unclean=False):
        if not re.fullmatch(r"[0-9A-Fa-f]{16}", session_id):
            raise OwnershipError("session ID must contain 16 hexadecimal digits")
        self.id = session_id.upper()
        root = os.path.abspath(os.path.expanduser(root))
        _private_directory(root, True)
        self.maintenance_fd = maintenance_lock(root)
        try:
            self.directory = os.path.join(root, self.id)
            if not os.path.isdir(self.directory):
                raise OwnershipError("session has no ownership record; legacy sessions cannot be resumed")
            _private_directory(self.directory, False)
            self.path = os.path.join(self.directory, "conversation.json")
            self.fd = os.open(os.path.join(self.directory, "conversation.lock"),
                              os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        except BaseException:
            os.close(self.maintenance_fd)
            raise
        try:
            info = os.fstat(self.fd)
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                    or stat.S_IMODE(info.st_mode) & 0o077):
                raise OwnershipError("conversation lock must be a private user-owned file")
            try:
                fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise OwnershipError("session is owned by another process") from exc
            if create and os.path.lexists(self.path):
                raise OwnershipError("conversation already exists for new session")
            if create:
                self.data = {"version": 1, "id": self.id, "title": None,
                             "complete": complete, "pending": False,
                             "pending_user": None, "replayable": True, "status": "active",
                             "messages": [], "links": []}
                self.save()
            else:
                self.data = self._load()
                if not allow_unclean:
                    self._require_clean()
        except BaseException:
            os.close(self.fd)
            os.close(self.maintenance_fd)
            raise

    def _load(self):
        return self.read(self.path, self.id)

    def _require_clean(self):
        if self.data["pending"]:
            raise OwnershipError("conversation has an incomplete turn; inspect it before resuming")
        if self.data["status"] != "clean":
            raise OwnershipError("conversation is unclean; inspect it before resuming")

    @staticmethod
    def read(path, session_id):
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(fd, "r", encoding="utf-8") as f:
                info = os.fstat(f.fileno())
                if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                        or stat.S_IMODE(info.st_mode) & 0o077):
                    raise OwnershipError("conversation must be a private user-owned file")
                data = json.load(f)
        except FileNotFoundError as exc:
            raise OwnershipError("session has no canonical conversation; legacy sessions cannot be migrated") from exc
        except ValueError as exc:
            raise OwnershipError("invalid canonical conversation") from exc
        required = {"version", "id", "title", "complete", "pending", "pending_user",
                    "replayable", "status", "messages", "links"}
        valid = (isinstance(data, dict) and required.issubset(data)
                 and data.get("version") == 1
                 and data.get("id") == session_id
                 and (data.get("title") is None or isinstance(data.get("title"), str))
                 and type(data.get("complete")) is bool and type(data.get("pending")) is bool
                 and type(data.get("replayable")) is bool
                 and data.get("status") in ("active", "clean")
                 and (data.get("pending_user") is None or isinstance(data.get("pending_user"), str))
                 and data.get("pending") == (data.get("pending_user") is not None)
                 and isinstance(data.get("messages"), list) and isinstance(data.get("links"), list))
        if valid:
            valid = all(isinstance(m, dict) and m.get("role") in
                        ("system", "developer", "user", "assistant", "tool_calls", "tool")
                        and isinstance(m.get("content"), str)
                        and isinstance(m.get("controls", []), list)
                        and all(isinstance(c, str) for c in m.get("controls", []))
                        and isinstance(m.get("segments", []), list)
                        and all(isinstance(s, dict) and s.get("type") in ("text", "control")
                                and isinstance(s.get("value"), str)
                                for s in m.get("segments", []))
                        and isinstance(m.get("tool_events", []), list)
                        and all(isinstance(event, dict)
                                and isinstance(event.get("name"), str)
                                and isinstance(event.get("arguments"), dict)
                                and isinstance(event.get("result"), dict)
                                for event in m.get("tool_events", []))
                        for m in data["messages"])
        if valid:
            valid = Conversation._valid_links(data["links"], len(data["messages"]))
        if not valid:
            raise OwnershipError("invalid canonical conversation")
        return data

    @staticmethod
    def _valid_links(links, message_count):
        valid = all(isinstance(link, dict)
                    and isinstance(link.get("id"), str)
                    and re.fullmatch(r"[0-9A-F]{16}", link["id"])
                    and isinstance(link.get("identity"), dict)
                    and (link.get("revision") is None
                         or type(link.get("revision")) is int
                         and 0 <= link["revision"] <= message_count)
                    and ((link.get("revision") is None and link.get("digest") is None)
                         or (isinstance(link.get("digest"), str)
                             and re.fullmatch(r"[0-9a-f]{64}", link["digest"])))
                    and (link.get("tools_key") is None
                         or (isinstance(link.get("tools_key"), str)
                             and re.fullmatch(r"[0-9a-f]{64}", link["tools_key"])))
                    for link in links)
        if not valid:
            return False
        ids = [link["id"] for link in links]
        return len(ids) == len(set(ids))

    def save(self):
        fd, path = tempfile.mkstemp(prefix=".conversation-", dir=self.directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self.data, f, ensure_ascii=True, sort_keys=True)
                f.flush()
                os.fsync(f.fileno())
            os.replace(path, self.path)
            directory_fd = os.open(self.directory, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            if os.path.exists(path):
                os.unlink(path)

    def matching_link(self, model, cfg, session_root, tools_key=None):
        identity = _identity(model, cfg, session_root)
        revision = len(self.data["messages"])
        digest = self._digest()
        return next((link for link in reversed(self.data["links"])
                     if link["identity"] == identity and link["revision"] == revision
                     and link["digest"] == digest
                     and link.get("tools_key") == tools_key), None)

    def made_for_other_model(self, session_id, model, cfg, session_root):
        """Whether the summary of engine session `session_id` was not made by `model` with this configuration.

        An engine session that is not linked here (a forked conversation, a link that was replaced) is
        of unknown origin, which counts as another model: the conversation is replayed whole if it fits.
        """
        identity = _identity(model, cfg, session_root)
        return not any(link["id"] == session_id and link["identity"] == identity
                       for link in self.data["links"])

    def _digest(self):
        payload = json.dumps(self.data["messages"], sort_keys=True, ensure_ascii=True,
                             separators=(",", ":")).encode()
        return hashlib.sha256(payload).hexdigest()

    def add_link(self, session, session_root, revision):
        self.data["links"].append({"id": session.id,
                                   "identity": _identity(session.model, session.cfg, session_root),
                                   "revision": revision,
                                   "digest": self._digest() if revision is not None else None,
                                   "tools_key": getattr(session, "tools_key", None)})
        self.save()

    def forget_revisions(self):
        """Makes every link unresumable (its revision and digest are cleared), so the conversation is replayed whole into
        a new engine session at its next turn."""
        for link in self.data["links"]:
            link["revision"] = link["digest"] = None
        self.save()

    def replace_link(self, old_id, session, session_root, revision):
        """Links `session` in place of the engine session `old_id`, which can no longer be resumed."""
        self.data["links"] = [link for link in self.data["links"] if link["id"] != old_id]
        self.add_link(session, session_root, revision)

    def begin(self, user, replayable):
        self._before_turn = self.data["replayable"]
        self.data["pending"] = True
        self.data["pending_user"] = user
        self.data["replayable"] = self.data["replayable"] and replayable
        self.save()

    def abandon(self):
        """Takes back a turn the engine refused before it read any of the prompt."""
        self.data["pending"] = False
        self.data["pending_user"] = None
        self.data["replayable"] = self._before_turn
        self.save()

    def reject_reply(self):
        """Forgets a reply the engine generated but the gateway could not accept."""
        self.data["pending"] = False
        self.data["pending_user"] = None
        self.data["replayable"] = self._before_turn
        self.data["status"] = "clean"
        self.data["links"] = []
        self.save()

    def set_status(self, status):
        self.data["status"] = status
        self.save()

    def finish(self, messages, assistant, controls, segments, reason, session_id,
               tool_events=None, calls=None, tools_key=None, resumable=True):
        """Records the turn: `messages`, then the reply. `calls` (the JSON of the calls a Qwen3.8 reply made to the
        client's tools) is recorded after the reply as a "tool_calls" message, as a request's history has it."""
        previous = self.data["messages"]
        prefix = [(m["role"], m["content"]) for m in previous]
        if messages[:len(prefix)] == prefix:
            records = previous + [{"role": role, "content": content}
                                  for role, content in messages[len(prefix):]]
        else:
            records = [{"role": role, "content": content} for role, content in messages]
        response = {"role": "assistant", "content": assistant, "controls": controls,
                    "segments": segments, "finish_reason": reason}
        if tool_events:
            response["tool_events"] = tool_events
        self.data["messages"] = records + [response]
        if calls:
            self.data["messages"].append({"role": "tool_calls", "content": calls})
        for link in self.data["links"]:
            if link["id"] == session_id:
                link["revision"] = len(self.data["messages"]) if resumable else None
                link["digest"] = self._digest() if resumable else None
                link["tools_key"] = tools_key
                break
        else:
            raise OwnershipError("active engine session is not linked to the conversation")
        self.data["pending"] = False
        self.data["pending_user"] = None
        self.save()

    def messages(self):
        return [(m["role"], m["content"]) for m in self.data["messages"]]

    def close(self):
        try:
            os.close(self.fd)
        finally:
            os.close(self.maintenance_fd)
