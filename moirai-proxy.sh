#!/bin/sh
# The Moirai OpenAI proxy (moirai/proxy.py), started from where `make install` put it: ../lib/moirai-proxy beside this
# script's directory, found through any symbolic links to the script. It needs only python3 (3.9 or later).
self=$0
while [ -L "$self" ]; do
    target=$(readlink "$self")
    case $target in
        /*) self=$target ;;
        *) self=$(dirname "$self")/$target ;;
    esac
done
lib=$(cd "$(dirname "$self")/../lib/moirai-proxy" 2>/dev/null && pwd) || {
    echo "moirai-proxy: its files are missing next to $self (run make install)" >&2
    exit 1
}
command -v "${MOIRAI_PROXY_PYTHON:-python3}" >/dev/null 2>&1 || {
    echo "moirai-proxy: python3 (3.9 or later) was not found; xcode-select --install provides one" >&2
    exit 1
}
# `-c` puts the current directory first on the path; the installed copy goes there instead, so a directory of the
# user's that happens to be called moirai_proxy cannot take its place.
exec "${MOIRAI_PROXY_PYTHON:-python3}" -c '
import sys
sys.path[0] = sys.argv.pop(1)
from moirai_proxy.proxy import main
sys.exit(main())' "$lib" "$@"
