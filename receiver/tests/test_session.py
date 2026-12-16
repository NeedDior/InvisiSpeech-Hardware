"""Reassembly, loss accounting, segmenting and files (no BLE)."""

import json
import struct

import numpy as np
import pytest

from invisirx.protocol import parse_info, pv
from invisirx.session import Recorder, read_wav, replay_raw_log
from invisirx.simdevice import decode_reference, encode_stream

SPP = 400


def fake_clock():
    t = [0.0]

    def clock():
        t[0] += 0.05
        return t[0]
    return clock


def test_lossless_matches_reference_decode(packets):
    rec = Recorder(clock=fake_clock())
    for p in packets:
        rec.feed(p)
    assert len(rec.segments) == 1
    seg = rec.segments[0]
    np.testing.assert_array_equal(seg.audio(), decode_reference(packets))
    t = rec.totals()
    assert t["lost_samples"] == t["seq_gaps"] == t["bad_packets"] == 0
    assert seg.reason == "stream_start"


def test_codec_quality(audio, packets):
    y = decode_reference(packets).astype(float)
    x = audio.astype(float)
    snr = 10 * np.log10(np.sum(x ** 2) / np.sum((x - y) ** 2))
    assert snr > 12  # 4-bit IMA ADPCM on broadband speech-like input (~14 dB)


def test_host_drops_are_counted_and_rest_is_bit_exact(packets):
    drop = {3, 4, 10, 17}
    rec = Recorder(clock=fake_clock())
    for i, p in enumerate(packets):
        if i not in drop:
            rec.feed(p)
    seg = rec.segments[0]
    st = seg.stats
    assert st.seq_gaps == len(drop)
    assert st.lost_samples == SPP * len(drop)
    assert st.device_gap_flags == 0
    ref = decode_reference(packets)
    y = seg.audio()
    assert len(y) == len(ref)
    lost = np.zeros(len(ref), bool)
    for start, n in seg.gaps():
        lost[start:start + n] = True
        assert not y[start:start + n].any()
    np.testing.assert_array_equal(y[~lost], ref[~lost])
    assert seg.gaps() == [(3 * SPP, 2 * SPP), (10 * SPP, SPP), (17 * SPP, SPP)]


def test_device_gap_flag_is_counted(packets):
    rec = Recorder(clock=fake_clock())
    for i, p in enumerate(packets):
        if i == 5:
            continue
        if i == 6:
            p = bytearray(p)
            p[1] |= pv.FLAG_GAP
        rec.feed(bytes(p))
    st = rec.segments[0].stats
    assert st.device_gap_flags == 1 and st.lost_samples == SPP


def test_restart_without_stream_start_flag_starts_new_segment(audio):
    """Review finding 1: the first packet of a new stream failed, so STREAM_START never arrives."""
    s1, s2 = encode_stream(audio), encode_stream(audio[::-1].copy())
    rec = Recorder(clock=fake_clock())
    for p in s1:
        rec.feed(p)
    for p in s2[1:]:  # first packet (with STREAM_START) lost
        rec.feed(p)
    assert [s.reason for s in rec.segments] == ["stream_start", "restart_without_start_flag"]
    second = rec.segments[1]
    assert second.stats.out_of_order == 0
    np.testing.assert_array_equal(second.audio(), decode_reference(s2[1:]))
    meta = rec.segment_metadata(second)
    assert meta["samples_missing_before_first_packet"] == SPP


def test_plain_stream_assembler_would_drop_the_restart(audio):
    """Documents the PR 2 decoder behaviour the Recorder works around."""
    s1, s2 = encode_stream(audio), encode_stream(audio)
    asm = pv.StreamAssembler()
    for p in s1 + s2[1:]:
        asm.feed(p)
    assert asm.stats.out_of_order == len(s2) - 1


def test_one_late_packet_is_dropped_not_a_restart(packets):
    order = list(range(len(packets)))
    order[7], order[8] = order[8], order[7]
    rec = Recorder(clock=fake_clock())
    for i in order:
        rec.feed(packets[i])
    assert len(rec.segments) == 1
    assert rec.segments[0].stats.out_of_order == 1


def test_huge_jump_does_not_allocate_and_starts_new_segment(packets):
    rec = Recorder(clock=fake_clock(), max_fill_s=30)
    for p in packets[:5]:
        rec.feed(p)
    bad = bytearray(packets[5])
    struct.pack_into("<I", bad, 4, 4_000_000_000)
    rec.feed(bytes(bad))
    assert [s.reason for s in rec.segments] == ["stream_start", "gap_too_large"]
    assert sum(len(s.audio()) for s in rec.segments) == 6 * SPP


def test_moderate_gap_is_filled(packets):
    rec = Recorder(clock=fake_clock(), max_fill_s=30)
    rec.feed(packets[0])
    p = bytearray(packets[1])
    struct.pack_into("<I", p, 4, 8000 * 10)  # 10 s device-side gap
    p[1] |= pv.FLAG_GAP
    rec.feed(bytes(p))
    assert len(rec.segments) == 1
    assert rec.segments[0].stats.lost_samples == 8000 * 10 - SPP


def test_garbage_is_counted_not_fatal(packets):
    rng = np.random.default_rng(1)
    rec = Recorder(clock=fake_clock())
    rec.feed(packets[0])
    for _ in range(500):
        rec.feed(rng.integers(0, 256, rng.integers(0, 260), dtype=np.uint8).tobytes())
    rec.feed(packets[1])
    assert rec.bad_packets >= 490  # a random blob can very rarely parse as a valid packet
    assert len(rec.segments[0].audio()) >= 2 * SPP


@pytest.mark.parametrize("mtu", [23, 50, 100, 185, 247, 517])
def test_any_mtu(audio, mtu):
    pk = encode_stream(audio, att_mtu=mtu)
    assert all(len(p) <= mtu - 3 for p in pk)
    rec = Recorder(clock=fake_clock())
    for p in pk:
        rec.feed(p)
    np.testing.assert_array_equal(rec.segments[0].audio(), decode_reference(pk))
    assert len(rec.segments[0].audio()) == len(audio)


def test_info_with_trailing_bytes():
    raw = struct.pack("<BBBBHHHHIIII", 2, 0, 2, 2, 8000, 400, 247, 1000, 5, 0, 0, 0) + b"\x55\x66"
    info = parse_info(raw)
    assert info.security_mode == 2 and info.gain == 10.0
    with pytest.raises(pv.PacketError):
        parse_info(raw[:20])


def test_save_and_replay(tmp_path, packets):
    rec = Recorder(clock=fake_clock())
    for i, p in enumerate(packets):
        if i != 4:
            rec.feed(p)
    wavs = rec.save(tmp_path, "take", extra={"note": "unit test"})
    assert [w.name for w in wavs] == ["take.wav"]
    pcm, rate = read_wav(wavs[0])
    assert rate == 8000
    np.testing.assert_array_equal(pcm, rec.segments[0].audio())
    meta = json.loads((tmp_path / "take.json").read_text())
    assert meta["stats"]["lost_samples"] == SPP
    assert meta["lost_spans"] == [{"start_sample": 4 * SPP, "length": SPP}]
    assert meta["note"] == "unit test" and meta["packet_format_version"] == 2
    again = replay_raw_log(tmp_path / "take.packets.bin")
    np.testing.assert_array_equal(again.segments[0].audio(), rec.segments[0].audio())
