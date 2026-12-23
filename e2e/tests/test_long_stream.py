"""An hour of audio in one stream: the 16-bit packet counter wraps after 54.6 minutes."""

import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chain  # noqa: E402,F401
from invisirx.session import Recorder, replay_raw_log  # noqa: E402
from invisirx.simdevice import encode_stream  # noqa: E402

HDR = struct.Struct("<BBHIhBBH")


def test_one_hour_stream_survives_the_counter_wrap(tmp_path):
    rng = np.random.default_rng(0)
    base = encode_stream((3000 * np.sin(np.arange(400 * 200) * 0.3)).astype(np.int16))
    rec = Recorder(raw_log=tmp_path / "h.packets.bin")
    rec.begin_stream()
    n = 60 * 60 * 20  # packets in an hour, 50 ms each
    lost = 0
    for i in range(n):
        if 0 < i < n - 1 and rng.random() < 0.005:
            lost += 1
            continue
        h = list(HDR.unpack_from(base[i % len(base)]))
        h[1], h[2], h[3] = int(i == 0), i & 0xFFFF, i * 400
        rec.feed(HDR.pack(*h) + base[i % len(base)][14:])
    t = rec.totals()
    assert (t["streams"], t["seq_gaps"], t["lost_samples"], t["audio_s"]) == (1, lost, lost * 400, 3600.0)
    segs = rec.segments()
    assert len(segs) == 1
    rec.close()
    assert np.array_equal(replay_raw_log(tmp_path / "h.packets.bin").segments()[0].audio, segs[0].audio)
