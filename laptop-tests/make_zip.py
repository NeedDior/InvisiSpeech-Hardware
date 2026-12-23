"""python laptop-tests/make_zip.py OUT.zip: one folder to unzip and start, with only what the tests need."""

import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TOP = "InvisiSpeech-Tests"
NEEDED = ("laptop-tests", "receiver", "responder", "protocol")
START = ("START-WINDOWS.bat", "START-MAC.command")


def main(out: str) -> None:
    # Tracked files only, so models and recordings can never end up in the zip.
    files = subprocess.run(["git", "ls-files", *NEEDED], cwd=REPO, capture_output=True, text=True,
                           check=True).stdout.splitlines()
    pairs = [(f"laptop-tests/{s}", s) for s in START] + \
            [(f, f) for f in files if "/tests/" not in f and Path(f).name not in START]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for src, dst in pairs:
            info = zipfile.ZipInfo(f"{TOP}/{dst}", (2026, 12, 23, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (0o755 if dst.endswith((".command", ".sh")) else 0o644) << 16
            z.writestr(info, (REPO / src).read_bytes())


if __name__ == "__main__":
    main(sys.argv[1])
