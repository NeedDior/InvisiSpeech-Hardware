"""The whole software chain in one process, with no hardware.

    question text
      -> offline voice (stand-in for the person)            sim/invisisim/models.py
      -> vibration + sensor noise model (a guess, see sim/)  sim/invisisim/channel.py
      -> firmware v0.2 C++ streaming core, compiled here     firmware/invisispeech_v02
      -> simulated BLE link (pairing, loss, disconnects)     receiver/invisirx/simdevice.py
      -> receiver: reassembly, WAV + JSON files              receiver/invisirx/record.py
      -> Whisper                                             receiver/invisirx/transcribe.py
      -> cleanup, exact math, LLM, calculator                responder/invisitalk/pipeline.py
      -> offline voice for the reply, written to a WAV       responder/invisitalk/speech.py

Every box after the sensor model is the project's real code. The person, the sensor
and the radio are simulated, so accuracy here is not a prediction for silent speech.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RX_MODELS = ROOT / "receiver" / "models"
TALK_MODELS = ROOT / "responder" / "models"
os.environ.setdefault("INVISISIM_MODELS", str(TALK_MODELS))
for sub in ("sim", "receiver", "responder"):
    sys.path.insert(0, str(ROOT / sub))

from invisitalk.numwords import spell_out_numbers  # noqa: E402
from invisirx.protocol import pv  # noqa: E402
from invisirx.record import RecordOptions, record  # noqa: E402
from invisirx.simdevice import Faults, SimLink, SimulatedDevice, packets_from_firmware_core  # noqa: E402
from invisisim import channel, models as sim_models  # noqa: E402

HARNESS_DIR = ROOT / "firmware" / "invisispeech_v02_tests"
HARNESS = HARNESS_DIR / "build" / "stream_harness"
FIRMWARE_GAIN = 10.0  # config.h default
FS = channel.FS_IN

_BASE = channel.ChannelConfig()
CONDITIONS = {
    "clear": replace(_BASE, bc_lowpass_hz=None, snr_db=None),     # sim/ condition B: voiced, full bandwidth
    "vibration": _BASE,                                           # sim/ condition C: voiced, 1.5 kHz, 20 dB SNR
    "unvoiced": replace(_BASE, excitation="whisper"),             # sim/ condition E: closest proxy to mouthing
}


def build_harness() -> Path:
    subprocess.run(["make", "-s", "build/stream_harness"], cwd=HARNESS_DIR, check=True)
    return HARNESS


def sensor(speech16k: np.ndarray, condition: str, seed: int = 0) -> np.ndarray:
    """16 kHz speech -> the int16 samples the microphone driver would hand to the firmware."""
    pad = np.zeros(FS // 2)
    return channel.vibration_model(np.concatenate([pad, speech16k, pad]), CONDITIONS[condition],
                                   np.random.default_rng(seed))


def firmware_packets(pdm16k: np.ndarray) -> list[bytes]:
    return packets_from_firmware_core(pdm16k, HARNESS, gain=FIRMWARE_GAIN)[0]


def receive(out_dir: Path, stem: str, packets: list[bytes] | None = None, audio8k: np.ndarray | None = None,
            faults: Faults | None = None, speed: float = 40.0, say=lambda _s: None, **opts):
    """Stream through the simulated link into the real recorder. Returns (RecordResult, link)."""
    dev = SimulatedDevice(audio8k=audio8k, packets=packets, speed=speed, faults=faults or Faults())
    link = SimLink(dev)

    async def run():
        async def until():
            while True:
                await asyncio.sleep(0.02)
                if link._task is not None and link._task.done() and link.is_connected:
                    return
        res = await record(link, RecordOptions(out_dir=out_dir, stem=stem, **opts), until=until(), say=say)
        await link.disconnect()
        return res
    return asyncio.run(run()), link


def load_questions(*paths: Path) -> list[dict]:
    rows = []
    for p in paths:
        rows += [json.loads(ln) for ln in Path(p).read_text(encoding="utf-8").splitlines() if ln.strip()]
    return rows


def synthesize(tts, text: str, speaker: int) -> np.ndarray:
    """The stand-in person. Numbers go in as words, because this voice pauses inside "250"."""
    return sim_models.synthesize(tts, spell_out_numbers(text), speaker)


def speakers(n: int = 6) -> list[int]:
    """The same six voices sim/ uses."""
    return sorted(np.random.default_rng(2026).permutation(904)[:n].tolist())


__all__ = ["CONDITIONS", "Faults", "build_harness", "firmware_packets", "load_questions", "receive", "sensor",
           "sim_models", "speakers"]
