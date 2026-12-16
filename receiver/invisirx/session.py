"""Turns raw audio notifications into recordings: reassembly, loss accounting, files.

Reassembly itself is protocol/packet_v2.py's StreamAssembler. This module adds
what a long-running receiver needs around it:

* One StreamAssembler per segment. A new segment starts on STREAM_START, on a
  stream restart whose STREAM_START packet never arrived, and after a forward
  jump too large to fill with silence. (Plain StreamAssembler would drop a
  restarted stream as "out of order", or allocate gigabytes for a corrupt
  sample_index; see the PR 2 review.)
* Arrival times, so latency and jitter can be measured on the bench.
* An optional raw packet log, so a recording can be decoded again later with a
  newer decoder (replay_raw_log).
* WAV (8 kHz, mono, int16) plus a JSON sidecar per segment with the device
  info, loss statistics and the list of lost spans.
"""

from __future__ import annotations

import json
import platform
import struct
import time
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import __version__
from .protocol import SAMPLE_RATE_HZ, pv

RAW_MAGIC = b"IVSPKT01"
_RAW_REC = struct.Struct("<dH")  # seconds since first packet, length; then the bytes


@dataclass
class Segment:
    index: int
    reason: str                      # why it started: first, stream_start, restart_without_start_flag, gap_too_large
    asm: "pv.StreamAssembler"
    wall_start: float                # time.time() at the first packet
    t_first: float                   # monotonic time of the first packet
    t_last: float = 0.0
    first_sample_index: int = 0
    expected_end: int = 0            # sample_index just past the newest placed packet
    last_seq: int | None = None
    arrivals: list[tuple[float, int]] = field(default_factory=list)  # (monotonic t, sample_index) per placed packet

    @property
    def stats(self):
        return self.asm.stats

    def audio(self) -> np.ndarray:
        return self.asm.audio()

    def gaps(self) -> list[tuple[int, int]]:
        return self.asm.gaps()

    def duration_s(self) -> float:
        return len(self.audio()) / SAMPLE_RATE_HZ


class Recorder:
    """Feed it every notification from the audio characteristic, in arrival order."""

    def __init__(self, max_fill_s: float = 30.0, restart_back_s: float = 1.0, keep_raw: bool = True,
                 clock: Callable[[], float] = time.monotonic, wall: Callable[[], float] = time.time):
        self.max_fill = int(max_fill_s * SAMPLE_RATE_HZ)
        self.restart_back = int(restart_back_s * SAMPLE_RATE_HZ)
        self.keep_raw = keep_raw
        self._clock, self._wall = clock, wall
        self.segments: list[Segment] = []
        self.bad_packets = 0
        self.raw: list[tuple[float, bytes]] = []
        self._t0: float | None = None

    # ------------------------------------------------------------- feeding --
    def feed(self, data: bytes | bytearray) -> None:
        t = self._clock()
        data = bytes(data)
        if self._t0 is None:
            self._t0 = t
        if self.keep_raw:
            self.raw.append((t - self._t0, data))
        try:
            pkt = pv.parse_packet(data)
        except pv.PacketError:
            self.bad_packets += 1
            if self.segments:
                self.segments[-1].asm.feed(data)  # counted in that segment's bad_packets
            return

        cur = self.segments[-1] if self.segments else None
        reason = self._new_segment_reason(cur, pkt)
        if reason:
            cur = self._start_segment(reason, pkt, t)

        dropped_before = cur.asm.stats.out_of_order
        cur.asm.feed(data)
        if cur.asm.stats.out_of_order == dropped_before:  # placed on the timeline
            cur.expected_end = pkt.sample_index + pkt.n_samples
            cur.last_seq = pkt.seq
            cur.arrivals.append((t, pkt.sample_index))
        cur.t_last = t

    def _new_segment_reason(self, cur: Segment | None, pkt) -> str | None:
        if cur is None:
            return "stream_start" if pkt.stream_start else "first"
        if pkt.stream_start:
            return "stream_start"
        if pkt.sample_index - cur.expected_end > self.max_fill:
            return "gap_too_large"
        back = cur.expected_end - pkt.sample_index
        seq_back = ((cur.last_seq - pkt.seq) & 0xFFFF) if cur.last_seq is not None else 0
        if back > 0 and (back > self.restart_back or 16 <= seq_back < 0x8000):
            return "restart_without_start_flag"
        return None

    def _start_segment(self, reason: str, pkt, t: float) -> Segment:
        seg = Segment(index=len(self.segments), reason=reason, asm=pv.StreamAssembler(), wall_start=self._wall(),
                      t_first=t, first_sample_index=pkt.sample_index, expected_end=pkt.sample_index)
        self.segments.append(seg)
        return seg

    # ------------------------------------------------------------- summary --
    def totals(self) -> dict:
        tot = {"segments": len(self.segments), "bad_packets": self.bad_packets, "packets": 0, "seq_gaps": 0,
               "lost_samples": 0, "received_samples": 0, "device_gap_flags": 0, "clipped_packets": 0,
               "out_of_order": 0}
        for s in self.segments:
            st = s.stats
            for k in ("packets", "seq_gaps", "lost_samples", "received_samples", "device_gap_flags",
                      "clipped_packets", "out_of_order"):
                tot[k] += getattr(st, k)
        n = tot["lost_samples"] + tot["received_samples"]
        tot["loss_ratio"] = tot["lost_samples"] / n if n else 0.0
        tot["audio_s"] = n / SAMPLE_RATE_HZ
        return tot

    def status_line(self) -> str:
        t = self.totals()
        return (f"{t['audio_s']:6.1f} s audio, {t['packets']} pkts, lost {100 * t['loss_ratio']:.2f}% "
                f"({t['seq_gaps']} seq gaps, {t['device_gap_flags']} device gaps), "
                f"clipped pkts {t['clipped_packets']}, segments {t['segments']}")

    # -------------------------------------------------------------- saving --
    def save(self, out_dir: Path, stem: str, device_info=None, extra: dict | None = None) -> list[Path]:
        """Write one WAV + JSON per non-empty segment, plus the raw packet log. Returns the WAV paths."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        wavs = []
        nonempty = [s for s in self.segments if len(s.audio())]
        for s in nonempty:
            name = stem if len(nonempty) == 1 else f"{stem}_seg{s.index}"
            wav_path = out_dir / f"{name}.wav"
            write_wav(wav_path, s.audio())
            meta = self.segment_metadata(s, device_info, extra)
            meta["wav"] = wav_path.name
            if self.keep_raw:
                meta["raw_packet_log"] = f"{stem}.packets.bin"
            wav_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
            wavs.append(wav_path)
        if self.keep_raw and self.raw:
            write_raw_log(out_dir / f"{stem}.packets.bin", self.raw)
        return wavs

    def segment_metadata(self, s: Segment, device_info=None, extra: dict | None = None) -> dict:
        lat = None
        if len(s.arrivals) > 2:
            # Arrival time minus audio time: its spread is the jitter the BLE link adds.
            t = np.array([a[0] for a in s.arrivals]) - s.arrivals[0][0]
            a = (np.array([a[1] for a in s.arrivals]) - s.arrivals[0][1]) / SAMPLE_RATE_HZ
            d = t - a
            lat = {"arrival_minus_audio_time_s": {"min": float(d.min()), "median": float(np.median(d)),
                                                   "p95": float(np.percentile(d, 95)), "max": float(d.max())},
                   "clock_drift_ppm": float(np.polyfit(a, t, 1)[0] - 1) * 1e6 if a[-1] > 1 else None}
        st = s.stats
        return {
            "receiver_version": __version__,
            "packet_format_version": pv.FORMAT_VERSION,
            "sample_rate_hz": SAMPLE_RATE_HZ,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(s.wall_start)),
            "segment_index": s.index,
            "segment_reason": s.reason,
            "first_sample_index": s.first_sample_index,
            # A segment that did not begin with STREAM_START lost its first packet(s); for a whole
            # stream that is first_sample_index samples (finding 6 in the PR 2 review).
            "began_with_stream_start": s.reason == "stream_start",
            "samples_missing_before_first_packet": 0 if s.reason in ("stream_start", "gap_too_large")
            else s.first_sample_index,
            "duration_s": s.duration_s(),
            "stats": {**asdict(st), "loss_ratio": st.loss_ratio},
            "lost_spans": [{"start_sample": a, "length": b} for a, b in s.gaps()],
            "lost_span_fill": "zeros",
            "timing": lat,
            "device_info": asdict(device_info) if device_info is not None else None,
            "host": {"platform": platform.platform(), "python": platform.python_version()},
            **(extra or {}),
        }


# ----------------------------------------------------------------- files ----
def write_wav(path: Path, pcm: np.ndarray, rate: int = SAMPLE_RATE_HZ) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.asarray(pcm, dtype="<i2").tobytes())


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError("expected 16-bit PCM WAV")
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        if w.getnchannels() > 1:
            x = x.reshape(-1, w.getnchannels())[:, 0]
        return x.copy(), w.getframerate()


def write_raw_log(path: Path, raw: list[tuple[float, bytes]]) -> None:
    """Binary log: magic 'IVSPKT01', then per notification f64 seconds, u16 length, bytes."""
    with open(path, "wb") as f:
        f.write(RAW_MAGIC)
        for t, data in raw:
            f.write(_RAW_REC.pack(t, len(data)))
            f.write(data)


def read_raw_log(path: Path) -> list[tuple[float, bytes]]:
    blob = Path(path).read_bytes()
    if not blob.startswith(RAW_MAGIC):
        raise ValueError(f"{path} is not an InvisiSpeech packet log")
    out, i = [], len(RAW_MAGIC)
    while i < len(blob):
        t, n = _RAW_REC.unpack_from(blob, i)
        i += _RAW_REC.size
        out.append((t, blob[i:i + n]))
        i += n
    return out


def replay_raw_log(path: Path, **recorder_kwargs) -> Recorder:
    """Decode a saved packet log again, with the original arrival times."""
    log = read_raw_log(path)
    it = iter(t for t, _ in log)
    rec = Recorder(clock=lambda: next(it), **recorder_kwargs)
    for _, data in log:
        rec.feed(data)
    return rec
