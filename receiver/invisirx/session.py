"""Turns raw audio notifications into recordings: reassembly, loss accounting, files.

Reassembly is protocol/packet_v2.py's StreamAssembler. This module adds what a
long-running receiver needs around it:

* One StreamAssembler per subscription (begin_stream). The laptop knows when it
  subscribes, and the firmware starts a new stream on every subscribe, so two
  streams are never spliced together, even when a short stream is followed by one
  whose first packet was lost.
* A raw packet log written to disk as packets arrive (with subscribe markers), so
  a crash or a killed process loses at most the last fraction of a second, and a
  recording can be decoded again later with a newer decoder (replay_raw_log).
* Arrival times, for measuring BLE jitter on the bench.
* WAV (8 kHz, mono, int16) plus a JSON sidecar per segment with the device info,
  loss statistics and the list of lost spans.
"""

from __future__ import annotations

import json
import platform
import struct
import time
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import BinaryIO, Callable

import numpy as np

from . import __version__
from .protocol import SAMPLE_RATE_HZ, pv

RAW_MAGIC = b"IVSPKT01"
_RAW_REC = struct.Struct("<dH")  # seconds since the first record, length; then the bytes. Length 0 = subscribe.
RAW_FLUSH_S = 0.5


@dataclass
class Stream:
    """Everything received between one subscribe and the next."""
    index: int
    asm: "pv.StreamAssembler"
    wall_start: float
    t_start: float
    arrivals: list[tuple[float, int, int]] = field(default_factory=list)  # (t, segment, sample_index) per placed packet


@dataclass
class Segment:
    """One output recording: a continuous timeline inside one stream."""
    stream: Stream
    seg: int                        # index into stream.asm.segments()
    info: "pv.SegmentInfo"
    audio: np.ndarray
    gaps: list[tuple[int, int]]     # (start, length) relative to the start of `audio`

    @property
    def lost_samples(self) -> int:
        return sum(n for _, n in self.gaps)

    @property
    def loss_ratio(self) -> float:
        return self.lost_samples / len(self.audio) if len(self.audio) else 0.0

    def duration_s(self) -> float:
        return len(self.audio) / SAMPLE_RATE_HZ


class Recorder:
    """Call begin_stream() on every subscribe, then feed() every notification in arrival order."""

    def __init__(self, raw_log: Path | None = None, max_fill_s: float = 30.0,
                 clock: Callable[[], float] = time.monotonic, wall: Callable[[], float] = time.time):
        self.max_fill = int(max_fill_s * SAMPLE_RATE_HZ)
        self._clock, self._wall = clock, wall
        self.streams: list[Stream] = []
        self.raw_log_path = Path(raw_log) if raw_log else None
        self._raw: BinaryIO | None = None
        self._t0: float | None = None
        self._last_flush = 0.0
        self.packets_seen = 0
        if self.raw_log_path:
            self.raw_log_path.parent.mkdir(parents=True, exist_ok=True)
            self._raw = open(self.raw_log_path, "wb")
            self._raw.write(RAW_MAGIC)

    # ------------------------------------------------------------- feeding --
    def _log(self, t: float, data: bytes) -> None:
        if self._raw is None:
            return
        self._raw.write(_RAW_REC.pack(t - self._t0, len(data)))
        self._raw.write(data)
        if t - self._last_flush >= RAW_FLUSH_S:
            self._raw.flush()
            self._last_flush = t

    def begin_stream(self) -> Stream:
        t = self._clock()
        if self._t0 is None:
            self._t0 = t
        self._log(t, b"")
        s = Stream(len(self.streams), pv.StreamAssembler(max_gap_samples=self.max_fill), self._wall(), t)
        self.streams.append(s)
        return s

    def feed(self, data: bytes | bytearray) -> None:
        if not self.streams:
            self.begin_stream()
        t = self._clock()
        data = bytes(data)
        self._log(t, data)
        self.packets_seen += 1
        st = self.streams[-1]
        before = (st.asm.stats.bad_packets, st.asm.stats.duplicates)
        pkt = st.asm.feed(data)
        if pkt is not None and (st.asm.stats.bad_packets, st.asm.stats.duplicates) == before:
            st.arrivals.append((t, len(st.asm.segment_info()) - 1, pkt.sample_index))

    def close(self) -> None:
        if self._raw is not None:
            self._raw.flush()
            self._raw.close()
            self._raw = None

    # ------------------------------------------------------------ segments --
    def segments(self) -> list[Segment]:
        out = []
        for st in self.streams:
            infos = st.asm.segment_info()
            for k, audio in enumerate(st.asm.segments()):
                info = infos[k]
                gaps = [(a - info.origin, n) for a, n in st.asm.gaps(k)]
                out.append(Segment(st, k, info, audio, gaps))
        return out

    def totals(self) -> dict:
        tot = {"streams": len(self.streams), "packets": 0, "bad_packets": 0, "seq_gaps": 0, "lost_samples": 0,
               "received_samples": 0, "device_gap_flags": 0, "clipped_packets": 0, "duplicates": 0,
               "restarts_without_start": 0, "resyncs": 0}
        for st in self.streams:
            for k in tot:
                if k != "streams":
                    tot[k] += getattr(st.asm.stats, k)
        n = tot["lost_samples"] + tot["received_samples"]
        tot["loss_ratio"] = tot["lost_samples"] / n if n else 0.0
        tot["audio_s"] = n / SAMPLE_RATE_HZ
        return tot

    def status_line(self) -> str:
        t = self.totals()
        return (f"{t['audio_s']:6.1f} s audio, {t['packets']} pkts, lost {100 * t['loss_ratio']:.2f}% "
                f"({t['seq_gaps']} seq gaps, {t['device_gap_flags']} device gaps), "
                f"clipped pkts {t['clipped_packets']}, streams {t['streams']}")

    # -------------------------------------------------------------- saving --
    def save(self, out_dir: Path, stem: str, device_info=None, extra: dict | None = None,
             per_stream_extra: Callable[[Stream], dict] | None = None) -> list[Path]:
        """Write one WAV + JSON per non-empty segment. Returns the WAV paths. Safe to call again
        (files are rewritten), e.g. to add metadata learned after the first save."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if self._raw is not None:
            self._raw.flush()
        segs = [s for s in self.segments() if len(s.audio)]
        wavs = []
        for i, s in enumerate(segs):
            name = stem if len(segs) == 1 else f"{stem}_seg{i}"
            wav_path = out_dir / f"{name}.wav"
            write_wav(wav_path, s.audio)
            meta = self.segment_metadata(s, device_info, extra)
            if per_stream_extra:
                meta.update(per_stream_extra(s.stream))
            meta["wav"] = wav_path.name
            # A link drop splits one question into several files; the response stage joins them again.
            meta["recording"] = {"name": stem, "segment": i, "segments": len(segs)}
            if self.raw_log_path:
                meta["raw_packet_log"] = self.raw_log_path.name
            wav_path.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str))
            wavs.append(wav_path)
        return wavs

    def segment_metadata(self, s: Segment, device_info=None, extra: dict | None = None) -> dict:
        timing = None
        arr = [(t, idx) for t, k, idx in s.stream.arrivals if k == s.seg]
        if len(arr) > 2:
            # Arrival time minus audio time, both counted from the segment's first packet. Its spread is
            # the jitter the BLE link adds; it cannot show end-to-end latency (no device timestamp).
            t = np.array([a[0] for a in arr]) - arr[0][0]
            a = (np.array([a[1] for a in arr]) - arr[0][1]) / SAMPLE_RATE_HZ
            d = t - a
            timing = {"arrival_jitter_s": {"min": float(d.min()), "median": float(np.median(d)),
                                           "p95": float(np.percentile(d, 95)), "max": float(d.max())},
                      "arrival_rate_error_ppm": float(np.polyfit(a, t, 1)[0] - 1) * 1e6 if a[-1] > 1 else None}
        st = s.stream.asm.stats
        return {
            "receiver_version": __version__,
            "packet_format_version": pv.FORMAT_VERSION,
            "sample_rate_hz": SAMPLE_RATE_HZ,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(s.stream.wall_start)),
            "stream_index": s.stream.index,
            "segment_in_stream": s.seg,
            "segment_reason": s.info.reason,
            "timeline_origin_sample": s.info.origin,
            "duration_s": s.duration_s(),
            "lost_samples": s.lost_samples,
            "loss_ratio": s.loss_ratio,
            "lost_spans": [{"start_sample": a, "length": b} for a, b in s.gaps],
            "lost_span_fill": "zeros",
            "stream_stats": {**asdict(st), "loss_ratio": st.loss_ratio},
            "timing": timing,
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


def read_raw_log(path: Path) -> list[tuple[float, bytes]]:
    """Records of a packet log. A record of length 0 marks a subscribe. A truncated last
    record (the process was killed mid-write) is ignored."""
    blob = Path(path).read_bytes()
    if not blob.startswith(RAW_MAGIC):
        raise ValueError(f"{path} is not an InvisiSpeech packet log")
    out, i = [], len(RAW_MAGIC)
    while i + _RAW_REC.size <= len(blob):
        t, n = _RAW_REC.unpack_from(blob, i)
        if i + _RAW_REC.size + n > len(blob):
            break
        i += _RAW_REC.size
        out.append((t, blob[i:i + n]))
        i += n
    return out


def replay_raw_log(path: Path, **recorder_kwargs) -> Recorder:
    """Decode a saved packet log again, with the original arrival times and subscribe boundaries."""
    log = read_raw_log(path)
    times = iter([t for t, _ in log] + [log[-1][0] if log else 0.0])
    rec = Recorder(clock=lambda: next(times), **recorder_kwargs)
    for _, data in log:
        if data:
            rec.feed(data)
        else:
            rec.begin_stream()
    return rec
