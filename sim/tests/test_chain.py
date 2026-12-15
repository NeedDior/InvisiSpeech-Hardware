import numpy as np

from invisisim import adpcm, channel, metrics


def _tone(n=8000, amp=8000.0):
    t = np.arange(n) / 8000
    return (amp * np.sin(2 * np.pi * 440 * t)).astype(np.int16)


def test_adpcm_roundtrip_snr():
    x = _tone()
    y = adpcm.decode(adpcm.encode(x))
    err = x[400:].astype(float) - y[400:]
    snr = 10 * np.log10(np.mean(x[400:].astype(float) ** 2) / np.mean(err ** 2))
    assert snr > 15, snr


def test_decoder_tracks_encoder_state():
    x = _tone()
    enc_state = adpcm.AdpcmState()
    codes = adpcm.encode(x, enc_state)
    dec_state = adpcm.AdpcmState()
    adpcm.decode(codes, dec_state)
    assert (enc_state.predictor, enc_state.step_index) == (dec_state.predictor, dec_state.step_index)


def test_pack_unpack_nibble_order():
    codes = np.array([1, 2, 3, 4], dtype=np.uint8)
    b = adpcm.pack(codes)
    assert b == bytes([0x21, 0x43])  # first sample in low nibble
    assert adpcm.unpack(b).tolist() == codes.tolist()


def test_int16_wrap_bug_is_reproduced():
    # Full-scale square wave pushes the predictor past +32767; the sketch's int16_t wraps.
    x = np.tile(np.r_[np.full(40, 32767), np.full(40, -32768)], 20).astype(np.int16)
    wrapped = adpcm.decode(adpcm.encode(x, wrap_predictor=True), wrap_predictor=True)
    fixed = adpcm.decode(adpcm.encode(x, wrap_predictor=False), wrap_predictor=False)
    assert np.mean(np.abs(fixed.astype(float) - x)) < np.mean(np.abs(wrapped.astype(float) - x))


def test_framed_packets_recover_from_loss():
    rng = np.random.default_rng(0)
    x = (3000 * rng.standard_normal(8000 * 3)).astype(np.int16)
    pk = channel.packetize(x)
    kept = [p for i, p in enumerate(pk) if i % 7 != 2]  # last packet kept: trailing loss is invisible
    framed = channel.host_receive(kept, framed=True)
    assert len(framed) == len(pk) * channel.SAMPLES_PER_PACKET
    # every received packet decodes exactly as if nothing was lost
    full = channel.host_receive(pk, framed=True)
    for p in kept:
        s = slice(p.seq * 400, (p.seq + 1) * 400)
        assert np.array_equal(framed[s], full[s])
    unframed = channel.host_receive(kept, framed=False)
    assert len(unframed) < len(framed)  # host cannot see the gap


def test_normalize_numbers_and_punctuation():
    assert metrics.normalize("Set a timer for 5 minutes.") == "set a timer for five minutes"
    assert metrics.normalize("Turn off Wi-Fi") == "turn off wi fi"
    assert metrics.normalize("What's 2 + 2?") == "what is two plus two"


def test_snap():
    cmds = ["turn on the lights", "turn off the lights", "play some music"]
    assert metrics.snap_to_command("turn of the light", cmds)[0] == "turn off the lights"


def test_collapse_repeats():
    assert metrics.collapse_repeats("Open the camera. Open the camera. Open the") == "open the camera"
    assert metrics.collapse_repeats("turn on the lights") == "turn on the lights"
