#!/bin/sh
# The Moirai chat client (moirai/chat.py), started from where `make install` put it: ../lib/moirai-chat beside this
# script's directory, found through any symbolic links to the script. It needs only python3 (3.9 or later).
self=$0
while [ -L "$self" ]; do
    target=$(readlink "$self")
    case $target in
        /*) self=$target ;;
        *) self=$(dirname "$self")/$target ;;
    esac
done
lib=$(cd "$(dirname "$self")/../lib/moirai-chat" 2>/dev/null && pwd) || {
    echo "moirai-chat: its files are missing next to $self (run make install)" >&2
    exit 1
}
command -v "${MOIRAI_CHAT_PYTHON:-python3}" >/dev/null 2>&1 || {
    echo "moirai-chat: python3 (3.9 or later) was not found; xcode-select --install provides one" >&2
    exit 1
}
# `-c` puts the current directory first on the path; the installed copy goes there instead, so a directory of the
# user's that happens to be called moirai_chat cannot take its place.
exec "${MOIRAI_CHAT_PYTHON:-python3}" -c '
import sys
sys.path[0] = sys.argv.pop(1)
from moirai_chat.chat import main
sys.exit(main())' "$lib" "$@"
