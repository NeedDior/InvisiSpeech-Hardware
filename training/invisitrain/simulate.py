"""A made-up dataset in the collector's format, to try training before any sensor exists.

One synthetic voice stands in for the speaker. Every prompt is recorded once "voiced" and N times "silent",
each through the simulated sensor (sim/) and the firmware's real C++ core. "Silent" here means that the voice
is replaced by noise shaped like the vocal tract. That is whispering, NOT silent mouthing, so scores on this
data test the code and compare methods. They do not predict scores on real recordings.
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from invisirx import dataset as dsm
from invisirx.prompts import builtin_sets, load_sets
from invisirx.session import write_wav
from invisirx.transcribe import DEFAULT_MODELS

from . import ROOT

HARNESS_DIR = ROOT / "firmware" / "invisispeech_v02_tests"
_S: dict = {}


def _sim():
    os.environ.setdefault("INVISISIM_MODELS", str(DEFAULT_MODELS))
    if str(ROOT / "sim") not in sys.path:
        sys.path.insert(0, str(ROOT / "sim"))
    from invisisim import channel, models
    return channel, models


def _one(job) -> dict:
    root, voice, p, mode, n = job
    from invisirx.simdevice import packets_from_firmware_core
    channel, models = _sim()
    if "tts" not in _S:
        _S["tts"] = models.make_tts(num_threads=1)
    key = dsm.hashlib.sha256(f"{voice}|{p['prompt_id']}|{mode}|{n}".encode()).digest()
    rng = np.random.default_rng(list(key[:8]))
    a = _S["tts"].generate(p["text"], sid=voice, speed=float(rng.uniform(0.85, 1.15)))
    from scipy import signal
    g = np.gcd(a.sample_rate, 16000)
    x = signal.resample_poly(np.asarray(a.samples, np.float64), 16000 // g, a.sample_rate // g)
    pad = np.zeros(8000)
    cfg = replace(channel.ChannelConfig(), excitation="voiced" if mode == "voiced" else "whisper",
                  pdm_rms_dbfs=-36 + float(rng.uniform(-4, 2)))
    pdm = channel.vibration_model(np.concatenate([pad, x, pad]), cfg, rng)
    pcm = packets_from_firmware_core(pdm, HARNESS_DIR / "build" / "stream_harness", gain=10.0)[1]
    take = f"sim{voice}_{p['prompt_id'].replace(':', '_')}_{mode}{n}"
    rel = f"takes/sim{voice}/{take}.wav"
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    write_wav(root / rel, pcm)
    return {"event": "take", "take_id": take, "session": f"sim{voice}", **p, "mode": mode, "speaker": f"sim{voice}",
            "wav": rel, "duration_s": round(len(pcm) / 8000, 3), "loss_ratio": 0.0, "status": "accepted",
            "reasons": [], "simulated": True}


def prompts(sets: list[str] | None = None) -> list[dict]:
    return [{"prompt_id": p.id, "set": p.set, "kind": p.kind, "group": p.group, "position": p.position,
             "text": p.text} for p in load_sets(sets or sorted(builtin_sets()))]


def extra_questions() -> list[dict]:
    """Text that is in no prompt set, so all of it is unseen: the assistant's own math and English test
    questions ("similar", worded much like the prompt sets) and sim/'s everyday requests ("everyday")."""
    rows = [json.loads(x) for x in (ROOT / "responder" / "eval" / "math_english_v1.jsonl").read_text(
        encoding="utf-8").splitlines() if x.strip()]
    _sim()
    from invisisim.corpus import SENTENCES
    texts = [("similar", r["id"], r["prompt"]) for r in rows]
    texts += [("everyday", f"{i:02d}", t) for i, t in enumerate(SENTENCES)]
    known = {dsm.normalize(p["text"]) for p in prompts()}
    return [{"prompt_id": f"{s}:{i}", "set": s, "kind": "question", "group": None, "position": 0, "text": t}
            for s, i, t in texts if dsm.normalize(t) not in known]


def make(root: Path, voice: int, items: list[dict], silent_takes: int, voiced: bool = True, jobs: int = 4) -> int:
    import subprocess
    subprocess.run(["make", "-s", "build/stream_harness"], cwd=HARNESS_DIR, check=True)
    root = Path(root)
    if (root / dsm.MANIFEST).exists():
        raise FileExistsError(f"{root} already holds a dataset")
    dsm.append(root, {"event": "session", "session": f"sim{voice}", "speaker": f"sim{voice}", "simulated": True})
    todo = [(root, voice, p, m, n) for p in items for m, k in (("voiced", int(voiced)), ("silent", silent_takes))
            for n in range(k)]
    with ProcessPoolExecutor(jobs) as pool:
        for rec in pool.map(_one, todo, chunksize=8):
            dsm.append(root, rec)
    return len(todo)
