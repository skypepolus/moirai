"""Where Moirae and Moirai keep their files.

Both trees can be moved, for debugging, a sandbox or a test that must not touch the real one:

* ``MOIRAE_PATH`` (default ``~/.moirae``) holds Moirae's ``bin/``, ``models/``, ``weights/`` and the engine
  ``session/`` directories.
* ``MOIRAI_PATH`` (default ``~/.moirai``) holds Moirai's own ``session/`` directories (conversation records,
  summaries, history indexes).
* ``MYTH_OF_ER_HOME`` stands in for ``$HOME`` for the suite's trees: without ``MOIRAE_PATH`` or ``MOIRAI_PATH`` the
  trees are ``$MYTH_OF_ER_HOME/.moirae`` and ``$MYTH_OF_ER_HOME/.moirai``, and ``~/.moirae``, ``~/.moirai`` and ``~/.ananke``
  in a configuration file mean the same places there (see ``expand``). A whole installation can live in one directory,
  for a rehearsal or a test, with no second account. The dashboard and the engines read it too.

A value (also of MYTH_OF_ER_HOME) must be an absolute path. An empty one is the same as none; one that is not absolute is an error,
never a quiet fall back to the real tree. ``session_root`` and ``ownership_root`` in a configuration file
still take precedence over both. Moirae's engines and the C gateway read the same variables, and every
process the gateway starts inherits them.
"""
import os


SUITE_TREES = (".moirae", ".moirai", ".ananke")


def _absolute(variable):
    """The normalized value of an environment variable that must be an absolute path, or None when it is unset or empty."""
    value = os.environ.get(variable)
    if not value:
        return None
    if not os.path.isabs(value):
        raise ValueError("%s must be an absolute path, not %r" % (variable, value))
    return os.path.normpath(value)


def suite_home():
    """$MYTH_OF_ER_HOME, or None. A relative one is an error, never a quiet fall back to the real home."""
    return _absolute("MYTH_OF_ER_HOME")


def _root(variable, tree):
    value = _absolute(variable)
    if value:
        return value
    suite = suite_home()
    return os.path.join(suite, tree) if suite else os.path.expanduser("~/" + tree)


def moirae_path():
    return _root("MOIRAE_PATH", ".moirae")


def moirai_path():
    return _root("MOIRAI_PATH", ".moirai")


def expand(path):
    """`os.path.expanduser` where ~/.moirae, ~/.moirai and ~/.ananke (alone or with a path below) are under
    $MYTH_OF_ER_HOME when that is set; any other `~` is the real home."""
    suite = suite_home()
    if suite and isinstance(path, str) and path.startswith("~/"):
        head = path[2:].split("/", 1)[0]
        if head in SUITE_TREES:
            return os.path.join(suite, path[2:])
    return os.path.expanduser(path)


def expand_config(value):
    """A configuration read from JSON with every string that starts with one of the suite's trees expanded under
    $MYTH_OF_ER_HOME. Unchanged when that is not set."""
    if suite_home() is None:
        return value
    if isinstance(value, str):
        return expand(value) if value.startswith("~/.") or value == "~" else value
    if isinstance(value, list):
        return [expand_config(item) for item in value]
    if isinstance(value, dict):
        return {key: expand_config(item) for key, item in value.items()}
    return value


def engine_session_root():
    """Where the engines keep their sessions."""
    return os.path.join(moirae_path(), "session")


def ownership_session_root():
    """Where Moirai keeps its conversation records."""
    return os.path.join(moirai_path(), "session")
