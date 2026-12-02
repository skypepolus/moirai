"""The entry of the installed proxy (lib/moirai-proxy/moirai_proxy_main.py, started by the `moirai-proxy` launcher).

Run as a script, Python puts this file's directory first on the path and the current directory nowhere, so a directory of
the user's that happens to be called moirai_proxy cannot take the installed package's place; and the process's command
line, `python3 .../moirai_proxy_main.py --port N`, tells the dashboard what it is."""
import sys

from moirai_proxy.proxy import main

sys.exit(main())
