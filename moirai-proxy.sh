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
# A script, not -c or -m: the path then starts with the script's directory and not the current one, so a directory of the
# user's that happens to be called moirai_proxy cannot take the installed copy's place; and the command line says what
# the process is, which the dashboard reads.
exec "${MOIRAI_PROXY_PYTHON:-python3}" "$lib/moirai_proxy_main.py" "$@"
