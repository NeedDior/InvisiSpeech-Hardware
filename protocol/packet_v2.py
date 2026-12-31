"""Reference parser and decoder for InvisiSpeech BLE audio packets, format v2.

Spec: protocol/PACKET_FORMAT_v2.md. Matches firmware/invisispeech_v02.
Pure Python + numpy, no BLE code, so the laptop receiver can import it and the
tests can run without hardware.

    from packet_v2 import parse_packet, decode_packet, StreamAssembler

    asm = StreamAssembler()
    for payload in notifications:        # raw bytes from the audio characteristic
        asm.feed(payload)
    pcm = asm.audio()                     # int16 at 8 kHz, lost spans filled with zeros
    print(asm.stats)
"""

from __future__ import annotations

import struct
from collections import deque
from dataclasses import dataclass, field

import numpy as np

FORMAT_VERSION = 2
HEADER_BYTES = 14
SAMPLE_RATE_HZ = 8000

FLAG_STREAM_START = 0x01
FLAG_GAP = 0x02
FLAG_CLIPPED = 0x04

SERVICE_UUID = "50720001-9621-4292-bf96-a47586f4649f"
AUDIO_CHAR_UUID = "50720002-9621-4292-bf96-a47586f4649f"
INFO_CHAR_UUID = "50720003-9621-4292-bf96-a47586f4649f"

_HEADER = struct.Struct("<BBHIhBBH")  # version, flags, seq, sample_index, predictor, step_index, reserved, n_samples
assert _HEADER.size == HEADER_BYTES

STEP_TABLE = (
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66, 73, 80, 88,
    97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449, 494, 544, 598, 658,
    724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272, 2499, 2749, 3024, 3327, 3660,
    4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899, 15289, 16818,
    18500, 20350, 22385, 24623, 27086, 29794, 32767,
)
INDEX_ADJUST = (-1, -1, -1, -1, 2, 4, 6, 8)


class PacketError(ValueError):
    pass


@dataclass(frozen=True)
class Packet:
    flags: int
    seq: int
    sample_index: int
    predictor: int
    step_index: int
    n_samples: int
    payload: bytes

    @property
    def stream_start(self) -> bool:
        return bool(self.flags & FLAG_STREAM_START)

    @property
    def gap(self) -> bool:
        return bool(self.flags & FLAG_GAP)

    @property
    def clipped(self) -> bool:
        return bool(self.flags & FLAG_CLIPPED)


def parse_packet(data: bytes) -> Packet:
    """Parse one notification. Raises PacketError if it is not a valid v2 packet."""
    if len(data) < HEADER_BYTES:
        raise PacketError(f"too short: {len(data)} bytes")
    version, flags, seq, sample_index, predictor, step_index, _reserved, n = _HEADER.unpack_from(data)
    if version != FORMAT_VERSION:
        raise PacketError(f"format version {version}, expected {FORMAT_VERSION}")
    if step_index > 88:
        raise PacketError(f"step index {step_index} out of range")
    expected = HEADER_BYTES + (n + 1) // 2
    if len(data) != expected:
        raise PacketError(f"length {len(data)} does not match n_samples={n} (expected {expected})")
    return Packet(flags, seq, sample_index, predictor, step_index, n, bytes(data[HEADER_BYTES:]))


def decode_packet(pkt: Packet) -> np.ndarray:
    """Decode one packet to int16 samples using only its own header state."""
    pred = pkt.predictor
    idx = pkt.step_index
    out = np.empty(pkt.n_samples, dtype=np.int16)
    for i in range(pkt.n_samples):
        b = pkt.payload[i >> 1]
        code = (b >> 4) if (i & 1) else (b & 0x0F)
        step = STEP_TABLE[idx]
        delta = step >> 3
        if code & 4:
            delta += step
        if code & 2:
            delta += step >> 1
        if code & 1:
            delta += step >> 2
        pred = pred - delta if code & 8 else pred + delta
        pred = 32767 if pred > 32767 else (-32768 if pred < -32768 else pred)
        idx += INDEX_ADJUST[code & 7]
        idx = 0 if idx < 0 else (88 if idx > 88 else idx)
        out[i] = pred
    return out


@dataclass
class StreamStats:
    packets: int = 0
    bad_packets: int = 0            # failed to parse
    seq_gaps: int = 0               # packets missing according to seq (device TX failure or laptop-side drop)
    lost_samples: int = 0           # 8 kHz samples covered by no packet (zeros in the output)
    device_gap_flags: int = 0       # packets with FLAG_GAP (loss happened on the device)
    clipped_packets: int = 0
    stream_starts: int = 0          # packets with FLAG_STREAM_START
    restarts_without_start: int = 0  # new stream detected by sample_index going backwards
    resyncs: int = 0                # forward jumps larger than max_gap_samples (new segment, not filled)
    duplicates: int = 0             # exact repeats of a recent packet (dropped)
    received_samples: int = 0

    @property
    def loss_ratio(self) -> float:
        total = self.lost_samples + self.received_samples
        return self.lost_samples / total if total else 0.0


@dataclass
class SegmentInfo:
    reason: str             # "first", "stream_start", "restart_without_start" or "gap_too_large"
    origin: int             # sample_index of the segment's first output sample
    first_packet_index: int  # sample_index of the first packet that arrived
    first_seq: int


@dataclass
class StreamAssembler:
    """Places packets on the 8 kHz timeline using sample_index.

    Lost spans become zeros and are listed by gaps(). Each stream becomes its own
    segment (segments(), segment_info()). A new segment starts:

    * on FLAG_STREAM_START;
    * when sample_index goes backwards and the packet is not a byte-for-byte repeat
      of one of the last 32 packets. BLE delivers notifications in order, so this can only be a new
      stream whose STREAM_START packet was lost;
    * when sample_index jumps forward by more than max_gap_samples (a corrupt
      header or a very long stall). The jump is counted in stats.resyncs, not
      filled with zeros, so one bad packet cannot allocate gigabytes.

    A stream's timeline starts at 0. If its first packets were lost, the samples
    before the first packet that arrived are counted as lost (and seq gaps).
    """

    max_gap_samples: int = 30 * SAMPLE_RATE_HZ
    stats: StreamStats = field(default_factory=StreamStats)
    _segments: list[list[np.ndarray]] = field(default_factory=list)
    _gaps: list[list[tuple[int, int]]] = field(default_factory=list)
    _info: list[SegmentInfo] = field(default_factory=list)
    _next_index: int | None = None
    _last_seq: int | None = None
    _recent: deque = field(default_factory=lambda: deque(maxlen=32))

    def feed(self, data: bytes) -> Packet | None:
        try:
            pkt = parse_packet(data)
        except PacketError:
            self.stats.bad_packets += 1
            return None
        self.stats.packets += 1
        key = bytes(data)  # only a byte-for-byte repeat is a duplicate
        if self._next_index is not None and key in self._recent:
            self.stats.duplicates += 1
            return pkt
        self._recent.append(key)

        reason = None
        if self._next_index is None:
            reason = "first"
        elif pkt.stream_start:
            reason = "stream_start"
        elif pkt.sample_index < self._next_index:
            reason = "restart_without_start"
        elif pkt.sample_index - self._next_index > self.max_gap_samples:
            reason = "gap_too_large"
        if reason is not None:
            if pkt.stream_start:
                self.stats.stream_starts += 1
                if reason == "first":
                    reason = "stream_start"
            elif reason == "restart_without_start":
                self.stats.restarts_without_start += 1
            if reason != "gap_too_large" and pkt.sample_index <= self.max_gap_samples:
                origin = 0  # timeline of a new stream starts at 0
                self._last_seq = 0xFFFF  # so packets before this one count as seq gaps
            else:
                if reason == "gap_too_large" or reason == "first":
                    self.stats.resyncs += 1
                origin = pkt.sample_index
                self._last_seq = None
            self._segments.append([])
            self._gaps.append([])
            self._info.append(SegmentInfo(reason, origin, pkt.sample_index, pkt.seq))
            self._next_index = origin
        if self._last_seq is not None:
            missing = (pkt.seq - self._last_seq - 1) & 0xFFFF
            if missing and missing < 0x8000:
                self.stats.seq_gaps += missing
        self._last_seq = pkt.seq
        if pkt.gap:
            self.stats.device_gap_flags += 1
        if pkt.clipped:
            self.stats.clipped_packets += 1
        hole = pkt.sample_index - self._next_index
        if hole:
            self._gaps[-1].append((self._next_index, hole))
            self._segments[-1].append(np.zeros(hole, dtype=np.int16))
            self.stats.lost_samples += hole
        samples = decode_packet(pkt)
        self._segments[-1].append(samples)
        self.stats.received_samples += len(samples)
        self._next_index = pkt.sample_index + pkt.n_samples
        return pkt

    def segments(self) -> list[np.ndarray]:
        return [np.concatenate(s) if s else np.zeros(0, np.int16) for s in self._segments]

    def drain(self) -> tuple[int, int, np.ndarray]:
        """Hand over the audio added since the last drain and forget it, for streams that run for hours.

        Returns (segment number, start sample on the stream's timeline, samples). Call it after every
        feed(): only the newest segment is returned. segments() and audio() no longer hold drained audio."""
        if not self._segments:
            return -1, 0, np.zeros(0, np.int16)
        parts, self._segments[-1] = self._segments[-1], []
        x = np.concatenate(parts) if parts else np.zeros(0, np.int16)
        return len(self._segments) - 1, self._next_index - len(x), x

    def segment_info(self) -> list[SegmentInfo]:
        return list(self._info)

    def audio(self) -> np.ndarray:
        """Most recent segment as int16 at 8 kHz."""
        segs = self.segments()
        return segs[-1] if segs else np.zeros(0, np.int16)

    def gaps(self, segment: int = -1) -> list[tuple[int, int]]:
        """(start sample, length) of each lost span in a segment (default: the most recent).

        Start samples are on the stream's timeline; subtract segment_info()[i].origin to index
        into segments()[i]."""
        return list(self._gaps[segment]) if self._gaps else []


@dataclass(frozen=True)
class DeviceInfo:
    format_version: int
    fw_version: str
    security_mode: int  # 0 open, 1 just works, 2 LESC passkey
    sample_rate_hz: int
    samples_per_packet: int
    att_mtu: int
    gain: float
    packets_sent: int
    packets_failed: int
    samples_missing: int
    samples_clipped: int


_INFO = struct.Struct("<BBBBHHHHIIII")


def parse_info(data: bytes) -> DeviceInfo:
    """Parse the info characteristic: the first 28 bytes. Later firmware may append fields;
    receivers ignore bytes they do not know (see Versioning in PACKET_FORMAT_v2.md)."""
    if len(data) < _INFO.size:
        raise PacketError(f"info length {len(data)}, expected at least {_INFO.size}")
    f = _INFO.unpack_from(data)
    return DeviceInfo(f[0], f"{f[1]}.{f[2]}", f[3], f[4], f[5], f[6], f[7] / 100.0, f[8], f[9], f[10], f[11])
