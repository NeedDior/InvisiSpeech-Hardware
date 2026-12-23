#!/usr/bin/env python3
"""Packet loss and silence through the whole receive path, transcribed by Whisper.

    python run_faults.py            # about 3 minutes on 4 cores

Loss: 16 short questions (clear speech), five loss patterns. Reports the measured loss, the word
error rate and how many transcripts were marked low confidence, plus any that went badly wrong
without being marked. Silence: 12 recordings of sensor noise only, 1 to 8 s, three levels; none
of them should reach the assistant.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import chain
from invisirx.session import read_wav
from invisirx.transcribe import WhisperTranscriber
from invisitalk.metrics import wer
from invisitalk.textclean import clean_asr_text

HERE = Path(__file__).resolve().parent
# where it is lost, long-run loss, packets per burst
LOSS = [("device", 0.0, 1), ("device", 0.02, 1), ("device", 0.05, 5), ("device", 0.10, 1), ("laptop", 0.10, 1),
        ("device", 0.20, 5)]
_S: dict = {}


def _init(asr: str) -> None:
    _S["tts"] = chain.sim_models.make_tts(num_threads=1)
    _S["asr"] = WhisperTranscriber(asr, chain.RX_MODELS, num_threads=1)


def _loss_one(job):
    q, i, (where, p, burst), out = job
    speech = chain.sim_models.synthesize(_S["tts"], q["prompt"], chain.speakers()[i % 6])
    f = (chain.Faults(device_drop_prob=p / burst, device_burst_len=burst, seed=i) if where == "device"
         else chain.Faults(host_drop_prob=p, seed=i))
    res, _ = chain.receive(Path(out), f"loss_{q['id']}_{where}_{p}_{burst}",
                           packets=chain.firmware_packets(chain.sensor(speech, "clear")), faults=f)
    loss = json.loads(res.wavs[0].with_suffix(".json").read_text())["loss_ratio"]
    heard = _S["asr"].transcribe(*read_wav(res.wavs[0]))
    c = clean_asr_text(heard, loss_ratio=loss)
    return {"where": where, "loss": p, "burst": burst, "measured_loss": loss, "said": q["prompt"], "heard": heard,
            "wer": wer(q["prompt"], heard), "low_confidence": c.low_confidence}


def _noise_one(job):
    seed, out = job
    seconds, level = (1, 2, 4, 8)[seed % 4], (3, 30, 100)[seed % 3]
    x = np.round(np.random.default_rng(seed).standard_normal(seconds * chain.FS) * level).astype(np.int16)
    res, _ = chain.receive(Path(out), f"noise_{seed}", packets=chain.firmware_packets(x))
    heard = _S["asr"].transcribe(*read_wav(res.wavs[0]))
    return {"seconds": seconds, "noise_rms": level, "heard": heard, "action": clean_asr_text(heard).action}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--asr", default="small.en")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--out", type=Path, default=HERE / "runs" / "faults")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    chain.build_harness()
    qs = chain.load_questions(chain.ROOT / "responder" / "eval" / "math_english_v1.jsonl")[:32:2]
    with ProcessPoolExecutor(a.jobs, initializer=_init, initargs=(a.asr,)) as ex:
        loss = list(ex.map(_loss_one, [(q, i, k, str(a.out)) for i, q in enumerate(qs) for k in LOSS]))
        noise = list(ex.map(_noise_one, [(s, str(a.out)) for s in range(12)]))
    (a.out / "faults.json").write_text(json.dumps({"asr": a.asr, "loss": loss, "noise": noise}, indent=1))
    print("| Lost at | Loss | Burst | Measured | Word errors | Marked low confidence | Badly wrong, not marked |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for where, pl, burst in LOSS:
        r = [x for x in loss if (x["where"], x["loss"], x["burst"]) == (where, pl, burst)]
        bad = sum(x["wer"] > 0.25 and not x["low_confidence"] for x in r)
        print(f"| {where} | {pl:.0%} | {burst} | {np.mean([x['measured_loss'] for x in r]):.1%} | "
              f"{np.mean([x['wer'] for x in r]):.1%} | {sum(x['low_confidence'] for x in r)}/{len(r)} | {bad} |")
    print(f"\nNoise only: {sum(x['action'] == 'drop' for x in noise)}/{len(noise)} ignored")


if __name__ == "__main__":
    main()
