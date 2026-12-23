"""End-to-end tests: firmware streaming core (C++, via stream_harness) ->
packets -> Python reference decoder (protocol/packet_v2.py).

Run with `make test` from this folder (builds the harness first).
"""

from __future__ import annotations

import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "protocol"))

import packet_v2 as pv  # noqa: E402

HARNESS = HERE / "build" / "stream_harness"
FS_IN = 16000


def run_firmware(x16: np.ndarray, tmp: Path, gain: float = 1.0, payload: int = 200):
    """Run the firmware core on 16 kHz int16 audio. Returns (packets, C-decoded int16)."""
    if not HARNESS.exists():
        pytest.skip("build the harness first: make build/stream_harness")
    raw = tmp / "in.raw"
    np.asarray(x16, dtype="<i2").tofile(raw)
    out, dec = tmp / "out.bin", tmp / "dec.raw"
    subprocess.run([str(HARNESS), str(raw), str(out), str(gain), str(payload), str(dec)], check=True,
                   capture_output=True)
    blob = out.read_bytes()
    packets, i = [], 0
    while i < len(blob):
        (n,) = struct.unpack_from("<H", blob, i)
        packets.append(blob[i + 2:i + 2 + n])
        i += 2 + n
    return packets, np.fromfile(dec, dtype="<i2")


def speechlike(seconds: float = 3.0, seed: int = 0) -> np.ndarray:
    """Harmonic source with a moving formant-ish envelope plus noise, 16 kHz."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * FS_IN)) / FS_IN
    f0 = 120 + 30 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / FS_IN
    x = sum((1.0 / k) * np.sin(k * phase) for k in range(1, 25))
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 2.3 * t) ** 2
    x = x * env + 0.05 * rng.standard_normal(len(t))
    x = x / np.max(np.abs(x)) * 6000
    return np.round(x).astype(np.int16)


def tone_level_db(y: np.ndarray, freq: float, fs: int = 8000) -> float:
    """Level of one frequency component (dB re int16 full scale), Hann-windowed."""
    y = y[400:].astype(float)
    w = np.hanning(len(y))
    spec = np.abs(np.fft.rfft(y * w)) / (w.sum() / 2)
    f = np.fft.rfftfreq(len(y), 1 / fs)
    k = np.argmin(np.abs(f - freq))
    return 20 * np.log10(spec[k - 2:k + 3].max() / 32768 + 1e-12)


def test_python_decoder_matches_firmware_decoder(tmp_path):
    packets, c_decoded = run_firmware(speechlike(), tmp_path)
    asm = pv.StreamAssembler()
    for p in packets:
        asm.feed(p)
    y = asm.audio()
    assert asm.stats.bad_packets == 0
    assert asm.stats.seq_gaps == 0 and asm.stats.lost_samples == 0
    assert asm.stats.stream_starts == 1
    np.testing.assert_array_equal(y, c_decoded)
    # 3 s at 8 kHz, minus the part of the last 256-sample block that does not fill a block
    assert len(y) == (len(speechlike()) // 256) * 128


def test_every_packet_matches_the_spec(tmp_path):
    packets, _ = run_firmware(speechlike(), tmp_path)
    index = 0
    for k, p in enumerate(packets):
        pkt = pv.parse_packet(p)
        assert pkt.seq == k
        assert pkt.sample_index == index
        assert pkt.stream_start == (k == 0)
        if k < len(packets) - 1:  # the last one is a flush
            assert len(p) == 214 and pkt.n_samples == 400
        index += pkt.n_samples


@pytest.mark.parametrize("loss", [0.05, 0.2])
def test_packet_loss_is_detected_and_resynced(tmp_path, loss):
    """A lost packet costs only its own 50 ms; v0.1 lost sync until reconnect."""
    packets, full = run_firmware(speechlike(), tmp_path)
    rng = np.random.default_rng(1)
    keep = rng.random(len(packets)) >= loss
    keep[0] = True  # first packet carries STREAM_START
    keep[-1] = True  # keep the stream length unambiguous for the comparison
    asm = pv.StreamAssembler()
    for p, k in zip(packets, keep):
        if k:
            asm.feed(p)
    y = asm.audio()
    assert len(y) == len(full)
    dropped = int((~keep).sum())
    assert asm.stats.seq_gaps == dropped
    assert asm.stats.lost_samples == 400 * dropped
    mask = np.ones(len(full), bool)
    for start, n in asm.gaps():
        assert np.all(y[start:start + n] == 0)
        mask[start:start + n] = False
    # Every received sample is bit-identical to the lossless decode.
    np.testing.assert_array_equal(y[mask], full[mask])
    assert mask.sum() == len(full) - 400 * dropped


def test_reordered_or_duplicate_packet_is_ignored(tmp_path):
    packets, full = run_firmware(speechlike(1.0), tmp_path)
    asm = pv.StreamAssembler()
    for p in packets[:5] + [packets[2]] + packets[5:]:
        asm.feed(p)
    assert asm.stats.duplicates == 1
    assert len(asm.segments()) == 1
    np.testing.assert_array_equal(asm.audio(), full)


def _rehdr(p: bytes, **kw) -> bytes:
    """Rewrite header fields of a v2 packet."""
    v, flags, seq, idx, pred, step, rsv, n = struct.unpack_from("<BBHIhBBH", p)
    vals = dict(flags=flags, seq=seq, sample_index=idx)
    vals.update(kw)
    return struct.pack("<BBHIhBBH", v, vals["flags"], vals["seq"], vals["sample_index"], pred, step, rsv, n) + p[14:]


def test_restart_without_visible_stream_start_is_a_new_segment(tmp_path):
    """Review finding 1: a resubscribed stream whose STREAM_START packet was lost."""
    s1, _ = run_firmware(speechlike(0.5, seed=1), tmp_path)   # a short first stream (M1 in the PR 3 review)
    s2, full2 = run_firmware(speechlike(2.0, seed=2), tmp_path)
    asm = pv.StreamAssembler()
    for p in s1 + s2[1:]:
        asm.feed(p)
    assert len(asm.segments()) == 2
    assert asm.stats.restarts_without_start == 1
    info = asm.segment_info()[1]
    assert info.reason == "restart_without_start" and info.origin == 0
    y = asm.segments()[1]
    assert len(y) == len(full2)
    assert asm.gaps(1) == [(0, 400)]  # the lost first packet is counted
    np.testing.assert_array_equal(y[400:], full2[400:])


def test_firmware_keeps_stream_start_after_failed_first_send(tmp_path):
    """With the firmware fix the first delivered packet carries STREAM_START | GAP."""
    s1, _ = run_firmware(speechlike(0.5, seed=1), tmp_path)
    s2, full2 = run_firmware(speechlike(2.0, seed=2), tmp_path)
    first = _rehdr(s2[1], flags=pv.FLAG_STREAM_START | pv.FLAG_GAP)
    asm = pv.StreamAssembler()
    for p in s1 + [first] + s2[2:]:
        asm.feed(p)
    assert asm.stats.stream_starts == 2 and asm.stats.restarts_without_start == 0
    assert asm.segment_info()[1].reason == "stream_start"
    assert asm.stats.seq_gaps == 1 and asm.gaps(1) == [(0, 400)]
    assert len(asm.segments()[1]) == len(full2)


def test_lost_first_packet_is_counted(tmp_path):
    packets, full = run_firmware(speechlike(1.0), tmp_path)
    asm = pv.StreamAssembler()
    for p in packets[1:]:
        asm.feed(p)
    assert asm.stats.lost_samples == 400 and asm.stats.seq_gaps == 1
    assert len(asm.audio()) == len(full)


def test_huge_forward_jump_is_not_filled(tmp_path):
    packets, _ = run_firmware(speechlike(1.0), tmp_path)
    asm = pv.StreamAssembler()
    for p in packets[:5]:
        asm.feed(p)
    asm.feed(_rehdr(packets[5], sample_index=4_000_000_000))
    assert asm.stats.resyncs == 1 and asm.stats.lost_samples == 0
    assert sum(len(s) for s in asm.segments()) == 6 * 400
    # A moderate device-side stall (10 s) is still filled and counted.
    asm = pv.StreamAssembler()
    asm.feed(packets[0])
    asm.feed(_rehdr(packets[1], sample_index=80_000, flags=pv.FLAG_GAP))
    assert len(asm.segments()) == 1 and asm.stats.lost_samples == 80_000 - 400


def _decode_all(packets) -> np.ndarray:
    asm = pv.StreamAssembler()
    for p in packets:
        asm.feed(p)
    return asm.audio()


def test_anti_alias_filter(tmp_path):
    """A 5 kHz component must not fold to 3 kHz after 16 -> 8 kHz decimation."""
    t = np.arange(FS_IN * 2) / FS_IN
    amp = 5000
    level_in = 20 * np.log10(amp / 32768)
    # Passband: a 1 kHz tone comes through at the same level.
    y = _decode_all(run_firmware(np.round(amp * np.sin(2 * np.pi * 1000 * t)).astype(np.int16), tmp_path)[0])
    assert abs(tone_level_db(y, 1000) - level_in) < 1.0
    # Alias band: a 5 kHz tone would appear at 8 - 5 = 3 kHz.
    x5 = amp * np.sin(2 * np.pi * 5000 * t)
    y = _decode_all(run_firmware(np.round(x5).astype(np.int16), tmp_path)[0])
    alias = tone_level_db(y, 3000) - level_in
    pair = (x5[0::2] + x5[1::2]) / 2  # v0.1 decimation for comparison
    alias_v01 = tone_level_db(pair, 3000) - level_in
    print(f"5 kHz alias at 3 kHz: v0.2 {alias:.1f} dB, v0.1 {alias_v01:.1f} dB")
    assert alias_v01 > -10
    assert alias < -50, f"alias only {alias:.1f} dB down"


def test_hot_input_clips_but_does_not_wrap(tmp_path):
    """x10 gain on a loud input: v0.1's int16 predictor wrapped and the output exploded."""
    x = speechlike() * 2  # peaks ~12000 -> 120000 after gain, heavy clipping
    packets, _ = run_firmware(x, tmp_path, gain=10.0)
    asm = pv.StreamAssembler()
    for p in packets:
        asm.feed(p)
    y = asm.audio().astype(float)
    assert asm.stats.clipped_packets > 0
    # Reference: the same input at gain 1 (no clipping), scaled by 10 and clipped.
    clean = _decode_all(run_firmware(x, tmp_path, gain=1.0)[0]).astype(float)
    ref = np.clip(10.0 * clean, -32768, 32767)
    c = np.corrcoef(y[400:], ref[400:])[0, 1]
    assert c > 0.9, f"correlation {c:.3f}"  # ADPCM slew on clipped edges limits this
    # A wrapped predictor would put samples on the opposite rail in the middle of
    # a clipped stretch. ADPCM slew lag right after a rail-to-rail edge is
    # expected, so ignore samples within 4 samples of a sign change.
    opposite = np.where(((ref > 20000) & (y < -20000)) | ((ref < -20000) & (y > 20000)))[0]
    edges = np.where(np.diff(np.sign(ref)) != 0)[0]
    far = [i for i in opposite if np.min(np.abs(edges - i)) > 4]
    assert not far, f"{len(far)} samples on the wrong rail away from edges"


@pytest.mark.parametrize("payload,length", [(82, 96), (6, 20), (230, 244)])
def test_small_and_large_mtu(tmp_path, payload, length):
    packets, full = run_firmware(speechlike(1.0), tmp_path, payload=payload)
    assert all(len(p) == length for p in packets[:-1])
    asm = pv.StreamAssembler()
    for p in packets:
        asm.feed(p)
    np.testing.assert_array_equal(asm.audio(), full)


def test_malformed_packets_rejected(tmp_path):
    packets, _ = run_firmware(speechlike(0.5), tmp_path)
    good = packets[0]
    with pytest.raises(pv.PacketError):
        pv.parse_packet(good[:-1])
    with pytest.raises(pv.PacketError):
        pv.parse_packet(bytes([1]) + good[1:])
    with pytest.raises(pv.PacketError):
        pv.parse_packet(good[:10])
    asm = pv.StreamAssembler()
    asm.feed(good[:-3])
    assert asm.stats.bad_packets == 1


def test_info_characteristic_layout():
    data = struct.pack("<BBBBHHHHIIII", 2, 0, 2, 2, 8000, 400, 247, 1000, 10, 1, 128, 5)
    assert pv.parse_info(data).sensor is None and pv.parse_info(data).pdm_gain_db is None  # older 28-byte builds
    new = pv.parse_info(data + b"\x01\x50")
    assert new.sensor == 1 and new.pdm_gain_db == 20.0
    assert pv.parse_info(data + b"\x00\x14").pdm_gain_db == -10.0
    assert pv.parse_info(data + b"\x01\x50\x64\x00") == new  # unknown trailing fields are ignored
    with pytest.raises(pv.PacketError):
        pv.parse_info(data[:27])
    info = pv.parse_info(data)
    assert info.fw_version == "0.2" and info.security_mode == 2
    assert info.sample_rate_hz == 8000 and info.samples_per_packet == 400 and info.att_mtu == 247
    assert info.gain == 10.0 and info.samples_missing == 128
