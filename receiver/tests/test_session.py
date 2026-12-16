"""Reassembly, loss accounting, stream boundaries and files (no BLE)."""

import json
import struct

import numpy as np
import pytest

from invisirx.protocol import parse_info, pv
from invisirx.session import Recorder, read_raw_log, read_wav, replay_raw_log
from invisirx.simdevice import decode_reference, encode_stream

SPP = 400


def fake_clock():
    t = [0.0]

    def clock():
        t[0] += 0.05
        return t[0]
    return clock


def rec_with(packets, **kw):
    rec = Recorder(clock=fake_clock(), **kw)
    rec.begin_stream()
    for p in packets:
        rec.feed(p)
    return rec


def test_lossless_matches_reference_decode(packets):
    rec = rec_with(packets)
    segs = rec.segments()
    assert len(segs) == 1 and segs[0].info.reason == "stream_start"
    np.testing.assert_array_equal(segs[0].audio, decode_reference(packets))
    t = rec.totals()
    assert t["lost_samples"] == t["seq_gaps"] == t["bad_packets"] == 0


def test_codec_quality(audio, packets):
    y = decode_reference(packets).astype(float)
    x = audio.astype(float)
    snr = 10 * np.log10(np.sum(x ** 2) / np.sum((x - y) ** 2))
    assert snr > 12  # 4-bit IMA ADPCM on broadband speech-like input (~14 dB)


def test_host_drops_are_counted_and_rest_is_bit_exact(packets):
    drop = {3, 4, 10, 17}
    rec = rec_with([p for i, p in enumerate(packets) if i not in drop])
    seg = rec.segments()[0]
    st = seg.stream.asm.stats
    assert st.seq_gaps == len(drop) and st.device_gap_flags == 0
    assert seg.lost_samples == SPP * len(drop)
    ref = decode_reference(packets)
    y = seg.audio
    assert len(y) == len(ref)
    lost = np.zeros(len(ref), bool)
    for start, n in seg.gaps:
        lost[start:start + n] = True
        assert not y[start:start + n].any()
    np.testing.assert_array_equal(y[~lost], ref[~lost])
    assert seg.gaps == [(3 * SPP, 2 * SPP), (10 * SPP, SPP), (17 * SPP, SPP)]


def test_lost_first_packet_is_counted(packets):
    seg = rec_with(packets[1:]).segments()[0]
    assert seg.gaps == [(0, SPP)] and seg.loss_ratio > 0
    assert len(seg.audio) == len(decode_reference(packets))


def test_device_gap_flag_is_counted(packets):
    pk = list(packets)
    del pk[5]
    p = bytearray(pk[5])
    p[1] |= pv.FLAG_GAP
    pk[5] = bytes(p)
    rec = rec_with(pk)
    assert rec.totals()["device_gap_flags"] == 1 and rec.totals()["lost_samples"] == SPP


def test_each_subscribe_is_its_own_stream_even_if_short(audio):
    """PR 3 review M1: a 0.5 s stream, then a stream whose first packet (and STREAM_START) was lost."""
    s1 = encode_stream(audio[:4000])            # 0.5 s, 10 packets
    s2 = encode_stream(audio[::-1].copy())       # 2 s
    rec = Recorder(clock=fake_clock())
    rec.begin_stream()
    for p in s1:
        rec.feed(p)
    rec.begin_stream()                           # the receiver subscribed again
    for p in s2[1:]:
        rec.feed(p)
    segs = rec.segments()
    assert len(segs) == 2
    assert segs[1].stream.index == 1 and segs[1].gaps == [(0, SPP)]
    ref2 = decode_reference(s2)
    assert len(segs[1].audio) == len(ref2)
    np.testing.assert_array_equal(segs[1].audio[SPP:], ref2[SPP:])
    assert rec.totals()["duplicates"] == 0


def test_restart_without_resubscribe_is_still_split(audio):
    """Even without begin_stream (e.g. replaying an old log), a backwards sample_index splits."""
    s1, s2 = encode_stream(audio[:4000]), encode_stream(audio[::-1].copy())
    rec = rec_with(s1 + s2[1:])
    segs = rec.segments()
    assert [s.info.reason for s in segs] == ["stream_start", "restart_without_start"]
    assert len(segs[1].audio) == len(audio)


def test_duplicate_is_dropped(packets):
    rec = rec_with(packets[:5] + [packets[2]] + packets[5:])
    assert rec.totals()["duplicates"] == 1 and len(rec.segments()) == 1
    np.testing.assert_array_equal(rec.segments()[0].audio, decode_reference(packets))


def test_huge_jump_does_not_allocate(packets):
    bad = bytearray(packets[5])
    struct.pack_into("<I", bad, 4, 4_000_000_000)
    rec = rec_with(packets[:5] + [bytes(bad)])
    assert rec.totals()["resyncs"] == 1
    assert sum(len(s.audio) for s in rec.segments()) == 6 * SPP


def test_moderate_gap_is_filled(packets):
    p = bytearray(packets[1])
    struct.pack_into("<I", p, 4, 8000 * 10)  # 10 s device-side stall
    p[1] |= pv.FLAG_GAP
    rec = rec_with([packets[0], bytes(p)])
    assert len(rec.segments()) == 1 and rec.totals()["lost_samples"] == 8000 * 10 - SPP


def test_garbage_is_counted_not_fatal(packets):
    rng = np.random.default_rng(1)
    rec = rec_with(packets[:1])
    for _ in range(500):
        rec.feed(rng.integers(0, 256, rng.integers(0, 260), dtype=np.uint8).tobytes())
    rec.feed(packets[1])
    assert rec.totals()["bad_packets"] >= 490  # a random blob can very rarely parse as a valid packet
    assert len(rec.segments()[0].audio) >= 2 * SPP


@pytest.mark.parametrize("mtu", [23, 50, 100, 185, 247, 517])
def test_any_mtu(audio, mtu):
    pk = encode_stream(audio, att_mtu=mtu)
    assert all(len(p) <= mtu - 3 for p in pk)
    seg = rec_with(pk).segments()[0]
    np.testing.assert_array_equal(seg.audio, decode_reference(pk))
    assert len(seg.audio) == len(audio)


def test_info_with_trailing_bytes():
    raw = struct.pack("<BBBBHHHHIIII", 2, 0, 2, 2, 8000, 400, 247, 1000, 5, 0, 0, 0) + b"\x55\x66"
    info = parse_info(raw)
    assert info.security_mode == 2 and info.gain == 10.0
    with pytest.raises(pv.PacketError):
        parse_info(raw[:20])


def test_raw_log_is_on_disk_while_recording_and_replays(tmp_path, packets):
    log = tmp_path / "take.packets.bin"
    rec = Recorder(raw_log=log, clock=fake_clock())
    rec.begin_stream()
    for i, p in enumerate(packets):
        if i != 4:
            rec.feed(p)
    # Before save or close, the data is already in the file (flushed every 0.5 s of clock time).
    assert len(read_raw_log(log)) >= len(packets) - 11  # at most 0.5 s (10 packets) not yet flushed
    wavs = rec.save(tmp_path, "take", extra={"note": "unit test"})
    rec.close()
    assert [w.name for w in wavs] == ["take.wav"]
    pcm, rate = read_wav(wavs[0])
    assert rate == 8000
    np.testing.assert_array_equal(pcm, rec.segments()[0].audio)
    meta = json.loads((tmp_path / "take.json").read_text())
    assert meta["lost_samples"] == SPP and meta["lost_spans"] == [{"start_sample": 4 * SPP, "length": SPP}]
    assert meta["note"] == "unit test" and meta["raw_packet_log"] == "take.packets.bin"
    again = replay_raw_log(log)
    np.testing.assert_array_equal(again.segments()[0].audio, rec.segments()[0].audio)


def test_truncated_raw_log_is_readable(tmp_path, packets):
    log = tmp_path / "t.packets.bin"
    rec = Recorder(raw_log=log, clock=fake_clock())
    rec.begin_stream()
    for p in packets[:10]:
        rec.feed(p)
    rec.close()
    blob = log.read_bytes()
    log.write_bytes(blob[:-50])  # process killed in the middle of a write
    recs = read_raw_log(log)
    assert len(recs) == 10  # subscribe marker + 9 complete packets
    assert len(replay_raw_log(log).segments()[0].audio) == 9 * SPP


def test_replay_keeps_subscribe_boundaries(tmp_path, audio):
    log = tmp_path / "s.packets.bin"
    rec = Recorder(raw_log=log, clock=fake_clock())
    for part in (audio[:4000], audio[4000:]):
        rec.begin_stream()
        for p in encode_stream(part)[1:]:
            rec.feed(p)
    rec.close()
    again = replay_raw_log(log)
    assert len(again.streams) == 2
    assert [len(s.audio) for s in again.segments()] == [4000, len(audio) - 4000]
