"""Loads the shared reference decoder, protocol/packet_v2.py, from this repository.

The receiver does not keep its own copy of the packet format: the firmware's
end-to-end tests and the receiver use the same file, so they cannot drift apart.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

_DEFAULT = Path(__file__).resolve().parents[2] / "protocol" / "packet_v2.py"
PACKET_V2_PATH = Path(os.environ.get("INVISIRX_PACKET_V2", _DEFAULT))


def _load():
    if "packet_v2" in sys.modules:
        return sys.modules["packet_v2"]
    if not PACKET_V2_PATH.exists():
        raise ImportError(f"protocol/packet_v2.py not found at {PACKET_V2_PATH}")
    spec = importlib.util.spec_from_file_location("packet_v2", PACKET_V2_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["packet_v2"] = mod  # dataclasses need the module registered
    spec.loader.exec_module(mod)
    return mod


pv = _load()

SERVICE_UUID = pv.SERVICE_UUID
AUDIO_CHAR_UUID = pv.AUDIO_CHAR_UUID
INFO_CHAR_UUID = pv.INFO_CHAR_UUID
SAMPLE_RATE_HZ = pv.SAMPLE_RATE_HZ
INFO_BYTES = 28
DEVICE_NAME = "InvisiSpeech-v02"

SECURITY_NAMES = {0: "open", 1: "just-works", 2: "lesc-passkey"}


def parse_info(data: bytes):
    """parse_info that tolerates trailing bytes, as PACKET_FORMAT_v2.md requires.

    (packet_v2.parse_info rejects anything but exactly 28 bytes; see the PR 2 review.)
    """
    if len(data) < INFO_BYTES:
        raise pv.PacketError(f"info length {len(data)}, expected at least {INFO_BYTES}")
    return pv.parse_info(bytes(data[:INFO_BYTES]))
