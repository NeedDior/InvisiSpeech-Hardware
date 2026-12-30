"""IMA ADPCM, written to match the XIAO sketch bit for bit.

This is an independent Python re-implementation of the algorithm in
firmware/xiaosense_streaming_ble_adpcm_imu_detect.ino (no code copied), so the
host decoder and the simulator agree with what the device sends.

Firmware quirks reproduced on purpose:
  * `predictor` is an int16_t, so `predictor += delta` wraps around *before* the
    clamp runs. A loud signal can flip the predictor from +32767 to about -32768.
    `wrap_predictor=True` (default) reproduces that; False gives textbook IMA.
  * Nibble order: first sample in the low nibble, second in the high nibble.
  * Encoder state is never reset between BLE connections (only on BLE off).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STEP_TABLE = np.array([
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31,
    34, 37, 41, 45, 50, 55, 60, 66, 73, 80, 88, 97, 107, 118,
    130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337,
    371, 408, 449, 494, 544, 598, 658, 724, 796, 876, 963,
    1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272,
    2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358,
    5894, 6484, 7132, 7845, 8630, 9493, 10442, 11487,
    12635, 13899, 15289, 16818, 18500, 20350, 22385,
    24623, 27086, 29794, 32767,
], dtype=np.int32)

INDEX_TABLE = (-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8)


def _to_int16(v: int) -> int:
    """C-style truncation of an int into int16_t (two's complement wrap)."""
    return ((v + 32768) & 0xFFFF) - 32768


@dataclass
class AdpcmState:
    predictor: int = 0
    step_index: int = 0


def _delta(step: int, code: int) -> int:
    delta = step >> 3
    if code & 4:
        delta += step
    if code & 2:
        delta += step >> 1
    if code & 1:
        delta += step >> 2
    return delta


def _update(state: AdpcmState, code: int, step: int, wrap_predictor: bool) -> None:
    delta = _delta(step, code)
    p = state.predictor - delta if code & 8 else state.predictor + delta
    if wrap_predictor:
        p = _to_int16(p)  # int16_t assignment happens before the clamp in the sketch
    state.predictor = max(-32768, min(32767, p))
    state.step_index = max(0, min(88, state.step_index + INDEX_TABLE[code]))


def encode(pcm: np.ndarray, state: AdpcmState | None = None, wrap_predictor: bool = True) -> np.ndarray:
    """Encode int16 samples to 4-bit codes (one uint8 per sample, values 0..15)."""
    state = state or AdpcmState()
    out = np.empty(len(pcm), dtype=np.uint8)
    for i, s in enumerate(np.asarray(pcm, dtype=np.int64)):
        step = int(STEP_TABLE[state.step_index])
        diff = int(s) - state.predictor
        code = 0
        if diff < 0:
            code = 8
            diff = -diff
        t = step
        if diff >= t:
            code |= 4
            diff -= t
        t >>= 1
        if diff >= t:
            code |= 2
            diff -= t
        t >>= 1
        if diff >= t:
            code |= 1
        _update(state, code, step, wrap_predictor)
        out[i] = code
    return out


def decode(codes: np.ndarray, state: AdpcmState | None = None, wrap_predictor: bool = True) -> np.ndarray:
    """Decode 4-bit codes to int16 samples. Mirrors the encoder's state update."""
    state = state or AdpcmState()
    out = np.empty(len(codes), dtype=np.int16)
    for i, c in enumerate(codes):
        c = int(c) & 0x0F
        step = int(STEP_TABLE[state.step_index])
        _update(state, c, step, wrap_predictor)
        out[i] = state.predictor
    return out


def pack(codes: np.ndarray) -> bytes:
    """Two codes per byte, first in the low nibble (as the sketch does)."""
    c = np.asarray(codes, dtype=np.uint8)
    if len(c) % 2:
        c = c[:-1]  # the sketch holds an odd trailing nibble until the next block
    return bytes((c[1::2] << 4) | c[0::2])


def unpack(data: bytes) -> np.ndarray:
    b = np.frombuffer(data, dtype=np.uint8)
    out = np.empty(len(b) * 2, dtype=np.uint8)
    out[0::2] = b & 0x0F
    out[1::2] = b >> 4
    return out
