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
import hashlib
import importlib.metadata as im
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
    "B_air_firmware_minpre": (replace(BASE, bc_lowpass_hz=None, snr_db=None), "minimal"),
    "C_bc1500_snr20":        (BASE, "full"),
    "C_bc1500_snr20_minpre": (BASE, "minimal"),
    "D_bc800_snr10":         (replace(BASE, bc_lowpass_hz=800, snr_db=10), "full"),
    "D_bc800_snr10_minpre":  (replace(BASE, bc_lowpass_hz=800, snr_db=10), "minimal"),
    "E_unvoiced_bc1500":     (replace(BASE, excitation="whisper"), "full"),
    "F_unvoiced_bc800_snr10": (replace(BASE, excitation="whisper", bc_lowpass_hz=800, snr_db=10), "full"),
    "G_bc1500_loss5_unframed": (replace(BASE, packet_loss=0.05), "full"),
    "G_bc1500_loss5_framed":   (replace(BASE, packet_loss=0.05, framed=True), "full"),
    # Same 5% long-run loss in bursts of 5 packets (250 ms) on average, closer to how BLE loses data.
    "G_bc1500_loss5burst_unframed": (replace(BASE, packet_loss=0.05, loss_burst_packets=5), "full"),
    "G_bc1500_loss5burst_framed":   (replace(BASE, packet_loss=0.05, loss_burst_packets=5, framed=True), "full"),
    "H_bc1500_hot_wrapbug":  (replace(BASE, pdm_rms_dbfs=-26), "full"),
    "H_bc1500_hot_nowrap":   (replace(BASE, pdm_rms_dbfs=-26, wrap_predictor=False), "full"),
}
QUICK = ["A_air_clean16k", "C_bc1500_snr20", "E_unvoiced_bc1500", "G_bc1500_loss5_unframed"]


def pick_speakers(n: int, seed: int = 2026, total: int = 904) -> list[int]:
    """First n voices of one fixed shuffle, so a smaller run's voices are a subset of a larger run's."""
    return sorted(np.random.default_rng(seed).permutation(total)[:n].tolist())


def build_items(speakers: list[int]) -> list[dict]:
    items = []
    for kind, texts in (("command", corpus.COMMANDS), ("sentence", corpus.SENTENCES)):
        for ti, text in enumerate(texts):
            for spk in speakers:
                items.append({"id": f"{kind[0]}{ti:02d}_s{spk:03d}", "kind": kind, "text": text, "speaker": spk})
    return items


def wav_sha256(path: Path) -> str:
    x, _ = sf.read(path, dtype="float32")
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def write_manifest(items: list[dict], cache: Path, out: Path) -> dict[str, str]:
    """SHA-256 of every synthesised clip's samples. Compare with --check-manifest to prove a re-run used
    the same audio."""
    hashes = {it["id"]: wav_sha256(cache / f"{it['id']}.wav") for it in items}
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "sha256_float32_samples"])
        w.writerows(sorted(hashes.items()))
    return hashes


def check_manifest(hashes: dict[str, str], ref: Path) -> int:
    with open(ref) as f:
        want = {r["id"]: r["sha256_float32_samples"] for r in csv.DictReader(f)}
    common = set(hashes) & set(want)
    bad = sorted(k for k in common if hashes[k] != want[k])
    print(f"TTS manifest check: {len(common) - len(bad)}/{len(common)} clips identical to {ref}")
    for k in bad[:10]:
        print(f"  differs: {k}")
    return len(bad)


def git_state() -> dict:
    def git(*a):
        r = subprocess.run(["git", *a], capture_output=True, text=True, cwd=HERE)
        return r.stdout.strip() if r.returncode == 0 else None
    # results/ holds outputs, not code, so it does not make a run dirty.
    status = git("status", "--porcelain", "--", ".", ":(exclude)results")
    return {"commit": git("rev-parse", "HEAD") or "unknown",
            "dirty": bool(status) if status is not None else None}


def versions() -> dict:
    out = {}
    for pkg in ("numpy", "scipy", "sherpa-onnx", "jiwer", "RapidFuzz", "soundfile"):
        try:
            out[pkg] = im.version(pkg)
        except im.PackageNotFoundError:
            out[pkg] = None
    return out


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


def cluster_bootstrap_ci(rows: list[dict], num, den=None, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% interval for sum(num)/sum(den), resampling voices and texts (two-way cluster bootstrap).

    Utterances that share a voice or a text are not independent: with 6 voices, resampling
    utterances alone gives intervals about half as wide as they should be.
    """
    voices = sorted({r["speaker"] for r in rows})
    texts = sorted({r["text"] for r in rows})
    vi = {v: i for i, v in enumerate(voices)}
    ti = {t: i for i, t in enumerate(texts)}
    N = np.zeros((len(texts), len(voices)))
    D = np.zeros_like(N)
    for r in rows:
        N[ti[r["text"]], vi[r["speaker"]]] += num(r)
        D[ti[r["text"]], vi[r["speaker"]]] += den(r) if den else 1.0
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n):
        a = rng.integers(0, len(texts), len(texts))
        b = rng.integers(0, len(voices), len(voices))
        d = D[np.ix_(a, b)].sum()
        stats.append(N[np.ix_(a, b)].sum() / d if d else np.nan)
    return float(np.nanpercentile(stats, 2.5)), float(np.nanpercentile(stats, 97.5))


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
        for r, e in zip(sen, es):
            r["_err"], r["_nw"] = e
        ratio = lambda a: a[:, 0].sum() / a[:, 1].sum()
        swer = es[:, 0] / es[:, 1]
        out.append({
            "model": model, "condition": cond, "n_cmd": len(cmd), "n_sent": len(sen),
            "n_voices": len({r["speaker"] for r in rs}),
            "cmd_acc": acc.mean(), "cmd_acc_ci": cluster_bootstrap_ci(cmd, lambda r: float(r["correct"])),
            "cmd_wer": ratio(ec),
            "sent_wer": ratio(es), "sent_wer_ci": cluster_bootstrap_ci(sen, lambda r: r["_err"], lambda r: r["_nw"]),
            "sent_exact": float(np.mean(es[:, 0] == 0)),
            "sent_wer_le20": float(np.mean(swer <= 0.2)),
            "clip_frac": float(np.mean([r.get("clip_frac", 0.0) for r in rs])),
        })
        for r in sen:
            r.pop("_err", None)
            r.pop("_nw", None)
    return out


def write_markdown(summary: list[dict], meta: dict, path: Path) -> None:
    lines = [
        "# Simulation results", "",
        f"Run: {meta['started']}  ·  git {meta['git']['commit'][:10]}{' (dirty)' if meta['git']['dirty'] else ''}  ·  speakers {meta['speakers']}  ·  "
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
    lines += ["", "Brackets: 95% interval from a two-way cluster bootstrap over voices and texts.",
              "Sentence WER is computed after collapsing Whisper's looping repeats (metrics.collapse_repeats)."]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["tiny.en", "base.en"])
    ap.add_argument("--speakers", type=int, default=6)
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", type=Path, default=HERE / "results" / "latest")
    ap.add_argument("--cache", type=Path, default=HERE / "data" / "tts_deterministic")
    ap.add_argument("--check-manifest", type=Path, help="compare synthesised audio with a saved tts_manifest.csv")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="run even if sim/ has uncommitted changes (the result is marked dirty)")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.models, a.speakers, a.conditions = ["tiny.en"], 2, QUICK

    gs = git_state()
    if gs["dirty"] and not a.allow_dirty:
        sys.exit("sim/ has uncommitted changes, so the results could not be tied to a commit. "
                 "Commit first, or pass --allow-dirty.")
    speakers = pick_speakers(a.speakers)
    items = build_items(speakers)
    print(f"{len(items)} utterances, speakers {speakers}", flush=True)
    synth_all(items, a.cache)

    a.out.mkdir(parents=True, exist_ok=True)
    hashes = write_manifest(items, a.cache, a.out / "tts_manifest.csv")
    if a.check_manifest:
        check_manifest(hashes, a.check_manifest)
    meta = {
        "started": time.strftime("%Y-%m-%d %H:%M:%S"), "git": gs,
        "python": sys.version.split()[0], "platform": platform.platform(), "versions": versions(),
        "tts": {"noise_scale": models.TTS_NOISE_SCALE, "noise_scale_w": models.TTS_NOISE_SCALE_W,
                "manifest": "tts_manifest.csv",
                "corpus_sha256": hashlib.sha256("".join(v for _, v in sorted(hashes.items())).encode()).hexdigest()},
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
