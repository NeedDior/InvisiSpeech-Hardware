#!/usr/bin/env python3
"""Free-form WER vs closed-set 50-command accuracy, through a simulated InvisiSpeech chain.

Usage:
    python run_experiment.py --models tiny.en base.en --speakers 6 --jobs 4 --out results/run1
    python run_experiment.py --quick          # 2 speakers, tiny.en, few conditions (smoke test)

Everything runs offline on CPU. Synthetic voices only; no human recordings.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import soundfile as sf

from invisisim import channel, corpus, metrics, models, preprocess

HERE = Path(__file__).resolve().parent

# name -> (ChannelConfig or None for the untouched 16 kHz TTS, preprocessing mode)
BASE = channel.ChannelConfig()
CONDITIONS: dict[str, tuple[channel.ChannelConfig | None, str]] = {
    "A_air_clean16k":        (None, "none"),
    "B_air_firmware":        (replace(BASE, bc_lowpass_hz=None, snr_db=None), "full"),
    "C_bc1500_snr20":        (BASE, "full"),
    "C_bc1500_snr20_minpre": (BASE, "minimal"),
    "D_bc800_snr10":         (replace(BASE, bc_lowpass_hz=800, snr_db=10), "full"),
    "D_bc800_snr10_minpre":  (replace(BASE, bc_lowpass_hz=800, snr_db=10), "minimal"),
    "E_unvoiced_bc1500":     (replace(BASE, excitation="whisper"), "full"),
    "F_unvoiced_bc800_snr10": (replace(BASE, excitation="whisper", bc_lowpass_hz=800, snr_db=10), "full"),
    "G_bc1500_loss5_unframed": (replace(BASE, packet_loss=0.05), "full"),
    "G_bc1500_loss5_framed":   (replace(BASE, packet_loss=0.05, framed=True), "full"),
    "H_bc1500_hot_wrapbug":  (replace(BASE, pdm_rms_dbfs=-26), "full"),
    "H_bc1500_hot_nowrap":   (replace(BASE, pdm_rms_dbfs=-26, wrap_predictor=False), "full"),
}
QUICK = ["A_air_clean16k", "C_bc1500_snr20", "E_unvoiced_bc1500", "G_bc1500_loss5_unframed"]


def pick_speakers(n: int, seed: int = 2026, total: int = 904) -> list[int]:
    return sorted(np.random.default_rng(seed).choice(total, size=n, replace=False).tolist())


def build_items(speakers: list[int]) -> list[dict]:
    items = []
    for kind, texts in (("command", corpus.COMMANDS), ("sentence", corpus.SENTENCES)):
        for ti, text in enumerate(texts):
            for spk in speakers:
                items.append({"id": f"{kind[0]}{ti:02d}_s{spk:03d}", "kind": kind, "text": text, "speaker": spk})
    return items


def synth_all(items: list[dict], cache: Path) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    todo = [it for it in items if not (cache / f"{it['id']}.wav").exists()]
    if not todo:
        return
    tts = models.make_tts(num_threads=4)
    for i, it in enumerate(todo):
        x = models.synthesize(tts, it["text"], it["speaker"])
        sf.write(cache / f"{it['id']}.wav", x, 16000, subtype="FLOAT")
        if i % 100 == 0:
            print(f"  tts {i}/{len(todo)}", flush=True)


_W: dict = {}


def _init_worker(model: str, cache: str) -> None:
    _W["rec"] = models.make_whisper(model, num_threads=1)
    _W["cache"] = Path(cache)


def _run_one(job: tuple[dict, str]) -> dict:
    it, cond = job
    cfg, pre = CONDITIONS[cond]
    x, _ = sf.read(_W["cache"] / f"{it['id']}.wav", dtype="float32")
    stats = {}
    if cfg is None:
        audio = x
    else:
        seed = zlib.crc32(f"{it['id']}|{cond}".encode())  # deterministic per item+condition
        y, stats = channel.simulate(x, replace(cfg, seed=seed))
        audio = preprocess.to_whisper_input(y, pre)
    t0 = time.perf_counter()
    hyp = models.transcribe(_W["rec"], audio)
    row = {**it, "condition": cond, "hyp": hyp, "asr_s": round(time.perf_counter() - t0, 3), **stats}
    if it["kind"] == "command":
        snapped, score = metrics.snap_to_command(hyp, corpus.COMMANDS)
        row.update(snapped=snapped, snap_score=round(score, 1), correct=int(snapped == it["text"]))
    return row


def bootstrap_ci(values: np.ndarray, stat, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n, len(values)))
    s = np.array([stat(values[i]) for i in idx])
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def summarise(rows: list[dict]) -> list[dict]:
    out = []
    keys = sorted({(r["model"], r["condition"]) for r in rows})
    for model, cond in keys:
        rs = [r for r in rows if r["model"] == model and r["condition"] == cond]
        cmd = [r for r in rs if r["kind"] == "command"]
        sen = [r for r in rs if r["kind"] == "sentence"]
        acc = np.array([r["correct"] for r in cmd], dtype=float)
        # per-utterance word errors and lengths, so WER can be bootstrapped
        def errs(group):
            e = []
            for r in group:
                ref, hyp = metrics.normalize(r["text"]), metrics.collapse_repeats(r["hyp"])
                import jiwer
                o = jiwer.process_words(ref, hyp or "<empty>")
                e.append((o.substitutions + o.deletions + o.insertions, len(ref.split())))
            return np.array(e, dtype=float)
        es, ec = errs(sen), errs(cmd)
        ratio = lambda a: a[:, 0].sum() / a[:, 1].sum()
        swer = es[:, 0] / es[:, 1]
        out.append({
            "model": model, "condition": cond, "n_cmd": len(cmd), "n_sent": len(sen),
            "cmd_acc": acc.mean(), "cmd_acc_ci": bootstrap_ci(acc, np.mean),
            "cmd_wer": ratio(ec),
            "sent_wer": ratio(es), "sent_wer_ci": bootstrap_ci(es, ratio),
            "sent_exact": float(np.mean(es[:, 0] == 0)),
            "sent_wer_le20": float(np.mean(swer <= 0.2)),
            "clip_frac": float(np.mean([r.get("clip_frac", 0.0) for r in rs])),
        })
    return out


def write_markdown(summary: list[dict], meta: dict, path: Path) -> None:
    lines = [
        "# Simulation results", "",
        f"Run: {meta['started']}  ·  git {meta['git']}  ·  speakers {meta['speakers']}  ·  "
        f"{meta['n_items']} utterances per condition", "",
        "| Model | Condition | Command acc. (closed set, 50) | Command WER (before snapping) | "
        "Free-form sentence WER | Sentences fully correct | Sentences with WER ≤ 20% |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in summary:
        lo, hi = s["cmd_acc_ci"]
        wlo, whi = s["sent_wer_ci"]
        lines.append(
            f"| {s['model']} | {s['condition']} | {100*s['cmd_acc']:.1f}% ({100*lo:.0f}–{100*hi:.0f}) | "
            f"{100*s['cmd_wer']:.1f}% | {100*s['sent_wer']:.1f}% ({100*wlo:.0f}–{100*whi:.0f}) | "
            f"{100*s['sent_exact']:.0f}% | {100*s['sent_wer_le20']:.0f}% |")
    lines += ["", "Brackets: 95% bootstrap interval over utterances."]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["tiny.en", "base.en"])
    ap.add_argument("--speakers", type=int, default=6)
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", type=Path, default=HERE / "results" / "latest")
    ap.add_argument("--cache", type=Path, default=HERE / "data" / "tts")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.models, a.speakers, a.conditions = ["tiny.en"], 2, QUICK

    speakers = pick_speakers(a.speakers)
    items = build_items(speakers)
    print(f"{len(items)} utterances, speakers {speakers}", flush=True)
    synth_all(items, a.cache)

    a.out.mkdir(parents=True, exist_ok=True)
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()
    meta = {
        "started": time.strftime("%Y-%m-%d %H:%M:%S"), "git": git or "unknown",
        "python": sys.version.split()[0], "platform": platform.platform(),
        "models": a.models, "speakers": speakers, "n_items": len(items),
        "conditions": {c: {"channel": asdict(CONDITIONS[c][0]) if CONDITIONS[c][0] else None,
                           "preprocess": CONDITIONS[c][1]} for c in a.conditions},
    }
    rows = []
    for model in a.models:
        jobs = [(it, c) for c in a.conditions for it in items]
        t0 = time.time()
        with ProcessPoolExecutor(a.jobs, initializer=_init_worker, initargs=(model, str(a.cache))) as ex:
            for i, r in enumerate(ex.map(_run_one, jobs, chunksize=8)):
                r["model"] = model
                rows.append(r)
                if i % 500 == 0:
                    print(f"  {model} {i}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)

    fields = ["model", "condition", "id", "kind", "speaker", "text", "hyp", "snapped", "snap_score",
              "correct", "asr_s", "clip_frac", "packets", "lost"]
    with open(a.out / "utterances.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    summary = summarise(rows)
    (a.out / "summary.json").write_text(json.dumps({"meta": meta, "summary": summary}, indent=2))
    write_markdown(summary, meta, a.out / "summary.md")
    print((a.out / "summary.md").read_text())


if __name__ == "__main__":
    main()
