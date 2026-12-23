"""Guided tests that run on a normal laptop, before any sensor hardware exists."""

import sys
from pathlib import Path

__version__ = "0.1.0"
REPO = Path(__file__).resolve().parents[2]
# The tests use the real receiver and responder code, not copies of it.
for _p in ("receiver", "responder"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))
