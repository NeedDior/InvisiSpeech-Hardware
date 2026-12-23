"""Where models, recordings and results are kept: a per-user folder that cloud sync tools do not touch.

The kit is often unzipped into Desktop or Documents, which OneDrive or iCloud may upload.
Voice recordings must stay on the computer, so nothing is written next to the code.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def data_dir() -> Path:
    if os.environ.get("INVISI_LAB_DATA"):
        return Path(os.environ["INVISI_LAB_DATA"])
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local")) / "InvisiSpeechTests"
    if sys.platform == "darwin":
        return Path.home() / "Library/Application Support/InvisiSpeechTests"
    return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "InvisiSpeechTests"


def models_dir() -> Path:
    if os.environ.get("INVISI_LAB_MODELS"):
        return Path(os.environ["INVISI_LAB_MODELS"])
    d = data_dir() / "models"
    if sys.platform == "win32" and not str(d).isascii():
        # The speech engine opens some files through narrow paths, which can fail on Windows when
        # the user name has non-ASCII letters. Models are public files, so a shared folder is fine.
        return Path(os.environ.get("PROGRAMDATA", "C:/ProgramData")) / "InvisiSpeechTests" / "models"
    return d
