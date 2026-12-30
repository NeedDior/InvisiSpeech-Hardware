"""Receiver against packets made by the firmware's own C++ streaming core.

Builds firmware/invisispeech_v02_tests' stream_harness (needs g++/clang++ and
make); skipped if that is not possible.
"""

import asyncio
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from invisirx.record import RecordOptions, record
from invisirx.simdevice import SimLink, SimulatedDevice, packets_from_firmware_core

TESTS = Path(__file__).resolve().parents[2] / "firmware" / "invisispeech_v02_tests"
HARNESS = TESTS / "build" / "stream_harness"


@pytest.fixture(scope="module")
def harness():
    if not HARNESS.exists():
        if not (TESTS.exists() and shutil.which("make") and (shutil.which("g++") or shutil.which("clang++"))):
            pytest.skip("firmware tests folder or a C++ compiler is missing")
        r = subprocess.run(["make", "build/stream_harness"], cwd=TESTS, capture_output=True, text=True)
        if r.returncode != 0:
            pytest.skip(f"could not build stream_harness: {r.stderr[-300:]}")
    return HARNESS


def speech16k(seconds=3.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * 16000)) / 16000
    ph = 2 * np.pi * np.cumsum(120 + 30 * np.sin(2 * np.pi * 0.7 * t)) / 16000
    x = sum((1.0 / k) * np.sin(k * ph) for k in range(1, 25)) * (0.5 + 0.5 * np.sin(2 * np.pi * 2.3 * t) ** 2)
    x = x + 0.05 * rng.standard_normal(len(t))
    return np.round(x / np.max(np.abs(x)) * 600).astype(np.int16)


async def _until(link):
    while True:
        await asyncio.sleep(0.02)
        if link._task is not None and link._task.done():
            return


@pytest.mark.parametrize("host_loss", [0.0, 0.1])
def test_receiver_decodes_firmware_core_bit_exact(harness, tmp_path, host_loss):
    from invisirx.simdevice import Faults

    pk, c_decoded = packets_from_firmware_core(speech16k(), harness, gain=10.0)
    dev = SimulatedDevice(packets=pk, speed=100, faults=Faults(host_drop_prob=host_loss, seed=1))
    link = SimLink(dev)
    res = asyncio.run(record(link, RecordOptions(out_dir=tmp_path, stem="fw", status_interval_s=999),
                             until=_until(link), say=lambda m: None))
    seg = res.recorder.segments()[0]
    y = seg.audio
    assert seg.info.reason == "stream_start"
    lost = np.zeros(len(y), bool)
    for s, n in seg.gaps:
        lost[s:s + n] = True
    np.testing.assert_array_equal(y[~lost], c_decoded[:len(y)][~lost])
    if host_loss == 0:
        np.testing.assert_array_equal(y, c_decoded)
    else:
        assert seg.stream.asm.stats.seq_gaps > 0 and seg.lost_samples == lost.sum()
