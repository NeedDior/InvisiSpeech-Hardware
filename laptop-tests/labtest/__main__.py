"""python -m labtest: opens the guided tests in the browser."""

from __future__ import annotations

import argparse
import threading
import webbrowser

from . import paths


def main() -> int:
    p = argparse.ArgumentParser(prog="labtest")
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--port", type=int, default=0)
    a = p.parse_args()
    from .engine import Lab
    from .server import serve

    lab = Lab(paths.data_dir(), paths.models_dir())
    srv, url = serve(lab, a.port)
    print(f"\nThe test page is open in your browser. If it is not, open this address:\n\n  {url}\n\n"
          "Keep this window open while you test. Close it when you are done.", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        srv.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
