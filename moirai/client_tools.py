"""The tools a coding assistant needs, run on the machine of the client and not of the gateway.

    read_file     a file of the workspace, whole or by lines
    search        a regular expression in the workspace's text files, or the files that match a glob
    edit_file     replace one exact piece of text in a file (or create a file)
    run_command   a shell command in the workspace (the model may ask for itself to be suspended while it runs)
    memory_status the free memory of the machine the model runs on (what the model decides to suspend by)

Files are confined to the workspace (symbolic links are resolved first). A command is not confined: it is a shell
command, run with the client user's rights, so it, like an edit, is for the user to approve. Everything here uses only
the Python standard library.
"""
from __future__ import annotations

import codecs
import difflib
import fnmatch
import json
import os
import re
import signal
import subprocess
import threading
from pathlib import Path

MAX_READ_BYTES = 48 * 1024
MAX_LINE_CHARS = 400
MAX_MATCHES = 100
MAX_SEARCH_FILE_BYTES = 2 * 1024 * 1024
MAX_OUTPUT_BYTES = 32 * 1024
MAX_EDIT_BYTES = 2 * 1024 * 1024
DEFAULT_TIMEOUT = 60
MAX_TIMEOUT = 1800
SKIPPED_DIRECTORIES = {".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache",
                       ".pytest_cache", "build", "dist"}

MIN_SUSPEND_SECONDS = 30    # a command that cannot run this long is not worth restarting the model for

READ_ONLY = ("read_file", "search", "memory_status")

SCHEMAS = {
    "read_file": {
        "description": "Read a text file of the workspace. Long files are read in parts: give start_line and end_line "
                       "(1-based, inclusive) to read one.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "the file, relative to the workspace"},
            "start_line": {"type": "integer", "description": "the first line to read"},
            "end_line": {"type": "integer", "description": "the last line to read"}},
            "required": ["path"]}},
    "search": {
        "description": "Search the workspace's text files for a regular expression; each match is shown as "
                       "path:line: text. To find files by name, give an empty pattern and a glob; for Markdown, "
                       "use pattern='' with glob='*.md', not pattern='*.md'. Virtual environments and build "
                       "directories are skipped.",
        "parameters": {"type": "object", "properties": {
            "pattern": {"type": "string", "description": "a regular expression (empty to list files)"},
            "glob": {"type": "string", "description": "only files whose path matches, e.g. *.py or src/*.c"},
            "path": {"type": "string", "description": "the directory to search (default: the workspace)"}},
            "required": ["pattern"]}},
    "edit_file": {
        "description": "LIMIT: tool-call bodies in one reply total at most 16 KiB UTF-8. For a large change, emit "
                       "one edit_file call with a new_text chunk well below the limit, wait for its result, and continue "
                       "in later tool rounds; never retry an unchanged oversized payload. Replace text in a file. "
                       "old_text must occur exactly once in the file, whitespace included: "
                       "read the file first and include enough lines around the change. To create a large new file, "
                       "give an empty old_text and a small first chunk ending in a unique continuation marker. In "
                       "later rounds replace only that marker with the next chunk plus the same marker, then replace "
                       "the marker with the final chunk. Give an empty old_text to create a small file in one call.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "the file, relative to the workspace"},
            "old_text": {"type": "string", "description": "the exact text to replace (empty to create the file)"},
            "new_text": {"type": "string", "description": "the next chunk: keep it small enough for the per-reply "
                                                                "16 KiB tool-call limit"}},
            "required": ["path", "old_text", "new_text"]}},
    "run_command": {
        "description": "Run a shell command in the workspace (for example the tests or a build) and return its "
                       "exit code and output. It has no terminal input.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string", "description": "the shell command"},
            "timeout": {"type": "integer", "description": "seconds to wait (default %d, at most %d)"
                                                          % (DEFAULT_TIMEOUT, MAX_TIMEOUT)},
            "suspend": {"type": "boolean", "description": "true: the gateway stops the model while the command runs "
                        "and starts it again afterwards, which frees the model's memory for the command. Only for a "
                        "command that runs for minutes (a full build, a big test suite, a benchmark) and only when "
                        "memory_status shows that memory is low: restarting the model takes a while, so never for a "
                        "short command. Use JSON true or false, or omit this parameter. The client may decline; "
                        "the result says so."}},
            "required": ["command"]}},
    "memory_status": {
        "description": "The free memory of the machine the model itself runs on (not the one the commands run on), "
                       "as a percentage and a level: normal, warning or critical. Call it before you decide whether "
                       "a long command should be run with suspend.",
        "parameters": {"type": "object", "properties": {}}},
}


class ToolError(Exception):
    """A call that cannot be done; its message goes back to the model."""


def definitions(read_only=False):
    """The `tools` of a request."""
    return [{"type": "function", "function": dict(name=name, **SCHEMAS[name])}
            for name in SCHEMAS if not read_only or name in READ_ONLY]


class Workspace:
    def __init__(self, root, read_only=False):
        self.root = Path(root).expanduser().resolve()
        if not self.root.is_dir():
            raise ToolError("%s is not a directory" % root)
        self.read_only = read_only
        self.memory = None    # a function that gives the gateway's memory as text (the chat client sets it)
        self.on_output = None    # a function(chunk) the chat client sets to stream run_command output as it arrives

    def tools(self):
        return definitions(self.read_only)

    def needs_approval(self, name):
        return name not in READ_ONLY

    # ---- paths ----

    def resolve(self, path, must_exist=True):
        if not isinstance(path, str) or not path or "\0" in path:
            raise ToolError("path must be a non-empty string")
        full = (self.root / path).resolve()    # an absolute path stays itself; links are followed
        if full != self.root and self.root not in full.parents:
            raise ToolError("%s is outside the workspace" % path)
        if must_exist and not full.exists():
            raise ToolError("%s does not exist" % path)
        return full

    def name(self, full):
        return str(full.relative_to(self.root)) if full != self.root else "."

    # ---- the tools ----

    def read_file(self, path, start_line=None, end_line=None):
        full = self.resolve(path)
        if not full.is_file():
            raise ToolError("%s is not a file" % path)
        data = full.read_bytes()
        if b"\0" in data[:8192]:
            raise ToolError("%s is a binary file" % path)
        lines = data.decode("utf-8", "replace").splitlines()
        first = _bound(start_line, 1, "start_line")
        last = _bound(end_line, len(lines), "end_line")
        if first > max(len(lines), 1):
            raise ToolError("start_line %d is past the end (%d lines)" % (first, len(lines)))
        shown, size = [], 0
        for line in lines[first - 1:last]:
            size += len(line.encode("utf-8")) + 1
            if size > MAX_READ_BYTES:
                break
            shown.append(line)
        end = first + len(shown) - 1
        header = "[%s: lines %d-%d of %d]" % (self.name(full), first, max(end, first - 1), len(lines))
        if end < min(last, len(lines)):
            header += " [stopped at %d KiB: read on with start_line=%d]" % (MAX_READ_BYTES // 1024, end + 1)
        return header + "\n" + "\n".join(shown)

    def search(self, pattern, glob="", path="."):
        base = self.resolve(path or ".")
        try:
            expression = re.compile(pattern) if pattern else None
        except re.error as error:
            raise ToolError("the pattern is not a regular expression: %s" % error)
        found, files = [], 0
        for directory, names, filenames in os.walk(base):
            names[:] = sorted(
                name for name in names
                if name not in SKIPPED_DIRECTORIES and not name.startswith(".venv"))
            for filename in sorted(filenames):
                full = Path(directory) / filename
                relative = self.name(full)
                if glob and not (fnmatch.fnmatch(relative, glob) or fnmatch.fnmatch(filename, glob)):
                    continue
                if full.is_symlink() and not (full.resolve() == self.root or self.root in full.resolve().parents):
                    continue
                files += 1
                if expression is None:
                    found.append(relative)
                else:
                    self._match(full, relative, expression, found)
                if len(found) >= MAX_MATCHES:
                    found.append("[stopped at %d results: narrow the pattern, glob or path]" % MAX_MATCHES)
                    return "\n".join(found)
        if not found:
            return "no %s (%d files looked at)" % ("file" if expression is None else "match", files)
        return "\n".join(found)

    @staticmethod
    def _match(full, relative, expression, found):
        try:
            if full.stat().st_size > MAX_SEARCH_FILE_BYTES:
                return
            data = full.read_bytes()
        except OSError:
            return
        if b"\0" in data[:8192]:
            return
        for number, line in enumerate(data.decode("utf-8", "replace").splitlines(), 1):
            if expression.search(line):
                found.append("%s:%d: %s" % (relative, number, line.strip()[:MAX_LINE_CHARS]))
                if len(found) >= MAX_MATCHES:
                    break

    def edit_file(self, path, old_text, new_text):
        """Does the edit; returns what to tell the model."""
        full, text, created = self._planned(path, old_text, new_text)
        if created:
            full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(text, encoding="utf-8")
        return "%s %s" % ("created" if created else "edited", self.name(full))

    def _planned(self, path, old_text, new_text):
        if not isinstance(old_text, str) or not isinstance(new_text, str):
            raise ToolError("old_text and new_text must be strings")
        full = self.resolve(path, must_exist=False)
        if len(new_text.encode("utf-8")) > MAX_EDIT_BYTES:
            raise ToolError("new_text is too large")
        if not old_text:
            if full.exists():
                raise ToolError("%s exists: give the old_text to replace" % path)
            return full, new_text, True
        if not full.is_file():
            raise ToolError("%s does not exist" % path)
        text = full.read_text(encoding="utf-8", errors="strict") if full.stat().st_size <= MAX_EDIT_BYTES else None
        if text is None:
            raise ToolError("%s is too large to edit" % path)
        count = text.count(old_text)
        if count == 0:
            raise ToolError("old_text is not in %s: read the file again and copy the text exactly" % path)
        if count > 1:
            raise ToolError("old_text occurs %d times in %s: include more lines around it" % (count, path))
        return full, text.replace(old_text, new_text, 1), False

    def memory_status(self):
        if self.memory is None:
            raise ToolError("the gateway's memory is not available here")
        return self.memory()

    def run_command(self, command, timeout=None, suspend=None):
        if not isinstance(command, str) or not command.strip():
            raise ToolError("command must be a non-empty string")
        if suspend is not None and not isinstance(suspend, bool):
            raise ToolError("suspend must be true or false")    # what it asks for is the client's to do, before this
        seconds = command_timeout(timeout)
        process = subprocess.Popen(command, shell=True, cwd=self.root, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
        forward, decoder = self.on_output, codecs.getincrementaldecoder("utf-8")("replace")
        pieces, taken, limit = [], 0, MAX_OUTPUT_BYTES * 4

        def take(text):
            nonlocal taken
            if not text:
                return
            if forward:
                try:
                    forward(text)
                except Exception:
                    pass    # a broken stream must not kill the command
            if taken < limit:
                pieces.append(text)
                taken += len(text)

        def read_all():
            try:
                while True:
                    raw = os.read(process.stdout.fileno(), 4096)
                    if not raw:
                        break
                    take(decoder.decode(raw))
                take(decoder.decode(b"", final=True))
            finally:
                process.wait()
                if process.stdout is not None:
                    process.stdout.close()
        thread = threading.Thread(target=read_all, daemon=True)
        thread.start()
        try:
            thread.join(max(seconds, 1))
            if thread.is_alive():
                _kill(process)
                thread.join()
                status = "timed out after %d s" % seconds
            else:
                status = "exit code %d" % process.returncode
        except KeyboardInterrupt:
            _kill(process)
            thread.join()
            status = "interrupted by the user"
        return status + "\n" + _clipped("".join(pieces))

    # ---- calls ----

    def describe(self, name, arguments):
        """What the user is asked to approve: one line, then (for an edit) the change."""
        if name == "run_command":
            return "run: %s%s" % (arguments.get("command", ""),
                                  "   [asks to suspend the model meanwhile]" if arguments.get("suspend") is True else ""), ""
        if name == "edit_file":
            try:
                full, text, created = self._planned(arguments.get("path"), arguments.get("old_text"),
                                                    arguments.get("new_text"))
            except (ToolError, ValueError) as error:
                return "edit %s (will fail: %s)" % (arguments.get("path"), error), ""
            before = "" if created else full.read_text(encoding="utf-8")
            diff = "".join(difflib.unified_diff(before.splitlines(True), text.splitlines(True),
                                                "a/" + self.name(full), "b/" + self.name(full), n=2))
            return "%s %s" % ("create" if created else "edit", self.name(full)), _clipped(diff, 4000)
        return "%s %s" % (name, json.dumps(arguments)), ""

    def call(self, name, arguments):
        """Runs a call; the text for the model. Never raises: an error is a result the model can act on."""
        try:
            if name not in SCHEMAS or (self.read_only and name not in READ_ONLY):
                raise ToolError("there is no tool %s" % name)
            if not isinstance(arguments, dict):
                raise ToolError("the arguments must be a JSON object")
            allowed = set(SCHEMAS[name]["parameters"]["properties"])
            unknown = set(arguments) - allowed
            if unknown:
                raise ToolError("unknown argument(s): %s" % ", ".join(sorted(unknown)))
            return getattr(self, name)(**arguments)
        except ToolError as error:
            return "error: %s" % error
        except TypeError as error:
            return "error: wrong arguments: %s" % error
        except (OSError, UnicodeError) as error:
            return "error: %s" % error


def parse_arguments(text):
    try:
        arguments = json.loads(text) if text and text.strip() else {}
    except ValueError:
        return None
    return arguments if isinstance(arguments, dict) else None


def _bound(value, default, name):
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ToolError("%s must be a positive integer" % name)
    return value


def command_timeout(value):
    seconds = _bound(value, DEFAULT_TIMEOUT, "timeout")
    if seconds > MAX_TIMEOUT:
        raise ToolError("timeout must be an integer from 1 to %d" % MAX_TIMEOUT)
    return seconds


def _clipped(text, limit=MAX_OUTPUT_BYTES):
    data = text.encode("utf-8")
    if len(data) <= limit:
        return text
    half = limit // 2
    head = data[:half].decode("utf-8", "ignore")
    tail = data[-half:].decode("utf-8", "ignore")
    return "%s\n[... %d bytes left out ...]\n%s" % (head, len(data) - 2 * half, tail)


def _kill(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        process.kill()
