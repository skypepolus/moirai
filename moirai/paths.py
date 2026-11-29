"""Where Moirae and Moirai keep their files.

Both trees can be moved, for debugging, a sandbox or a test that must not touch the real one:

* ``MOIRAE_PATH`` (default ``~/.moirae``) holds Moirae's ``bin/``, ``models/``, ``weights/`` and the engine
  ``session/`` directories.
* ``MOIRAI_PATH`` (default ``~/.moirai``) holds Moirai's own ``session/`` directories (conversation records,
  summaries, history indexes).

A value must be an absolute path. An empty one is the same as none; one that is not absolute is an error,
never a quiet fall back to the real tree. ``session_root`` and ``ownership_root`` in a configuration file
still take precedence over both. Moirae's engines and the C gateway read the same variables, and every
process the gateway starts inherits them.
"""
import os


def _root(variable, default):
    value = os.environ.get(variable)
    if not value:
        return os.path.expanduser(default)
    if not os.path.isabs(value):
        raise ValueError("%s must be an absolute path, not %r" % (variable, value))
    return os.path.normpath(value)


def moirae_path():
    return _root("MOIRAE_PATH", "~/.moirae")


def moirai_path():
    return _root("MOIRAI_PATH", "~/.moirai")


def engine_session_root():
    """Where the engines keep their sessions."""
    return os.path.join(moirae_path(), "session")


def ownership_session_root():
    """Where Moirai keeps its conversation records."""
    return os.path.join(moirai_path(), "session")
