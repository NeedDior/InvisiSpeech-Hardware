"""Adapts the frozen Whisper model to one speaker's silent speech (see training/README.md)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "receiver") not in sys.path:
    sys.path.insert(0, str(ROOT / "receiver"))
