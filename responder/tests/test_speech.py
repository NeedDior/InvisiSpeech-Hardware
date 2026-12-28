import sys
import types
import wave

import numpy as np

from invisitalk.speech import WavPlayer, speak, split_sentences, text_for_speech


def test_text_for_speech_strips_markup():
    md = "## Answer\n**Tomorrow** will be *sunny* 😀.\n- High of 20 C\n- See https://x.example/w\n`code`"
    t = text_for_speech(md)
    assert "*" not in t and "#" not in t and "http" not in t and "😀" not in t and "`" not in t
    assert "Tomorrow will be sunny" in t and "High of twenty C." in t


def test_text_for_speech_caps_length_at_a_sentence():
    t = text_for_speech("This is a sentence. " * 100, max_chars=100)
    assert len(t) <= 100 and t.endswith(".")


def test_split_sentences():
    assert split_sentences("Hi there. It is 3 p.m. now! Ok?") == ["Hi there.", "It is 3 p.m. now!", "Ok?"]


def test_tts_deterministic_and_wav(tts, tmp_path):
    a, b = tts.synth("The kettle is on."), tts.synth("The kettle is on.")
    assert len(a) > 0.5 * tts.sample_rate and np.array_equal(a, b)
    p = WavPlayer(tmp_path / "r.wav")
    st = speak(tts, "First sentence. Second sentence.", p)
    assert st.sentences == 2 and st.first_chunk_ready_s <= st.synth_total_s
    with wave.open(str(tmp_path / "r.wav")) as w:
        assert w.getframerate() == tts.sample_rate and w.getnframes() / tts.sample_rate == st.audio_s


def test_sounddevice_player_order_and_wake_silence(monkeypatch):
    """Real-time player against a stand-in for python-sounddevice (no audio device in CI)."""

    written, opened = [], {}

    class Stream:
        def __init__(self, **kw):
            opened.update(kw)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def write(self, x):
            assert x.ndim == 2 and x.shape[1] == 1 and x.dtype == np.float32
            written.append(x[:, 0].copy())

    monkeypatch.setitem(sys.modules, "sounddevice", types.SimpleNamespace(
        OutputStream=Stream, _terminate=lambda: None, _initialize=lambda: None))
    from invisitalk.speech import SoundDevicePlayer

    p = SoundDevicePlayer(device="Headphones", wake_silence_s=0.25)
    p.start(16000)
    p.play(np.ones(100, np.float32) * 0.1)
    p.play(np.ones(50, np.float32) * 0.2)
    p.wait()
    assert opened == {"samplerate": 16000, "channels": 1, "dtype": "float32", "device": "Headphones"}
    assert len(written[0]) == 4000 and not written[0].any()      # wake-up silence first
    assert np.allclose(written[1], 0.1) and np.allclose(written[2], 0.2)
    assert p.first_audio_at is not None


def test_loudspeaker_guard_names():
    from invisitalk.speech import looks_like_loudspeaker as ls
    assert ls("MacBook Pro Speakers") and ls("Speakers (Realtek(R) Audio)") and ls("HDMI 1 (LG TV)")
    assert not ls("AirPods Pro") and not ls("Headphones (WH-1000XM5)") and not ls("Galaxy Buds2")
    assert not ls("Speakers (Bose QC Headphones)")  # headphone words win


def test_volume_and_tones(tts, tmp_path):
    from invisitalk.speech import tone
    full, quiet = WavPlayer(tmp_path / "a.wav"), WavPlayer(tmp_path / "b.wav")
    speak(tts, "Hello there.", full, 1.0)
    speak(tts, "Hello there.", quiet, 0.5)

    def peak(p):
        with wave.open(str(p)) as w:
            return np.abs(np.frombuffer(w.readframes(w.getnframes()), "<i2")).max()
    assert abs(peak(tmp_path / "b.wav") / peak(tmp_path / "a.wav") - 0.5) < 0.01
    t = tone("missed", 16000)
    assert 0 < np.abs(t).max() <= 0.15 and len(t) < 0.2 * 16000 and abs(t[0]) < 1e-3


def _fake_sounddevice(monkeypatch, name, fail=None):
    played = []

    class Stream:
        def __init__(self, **kw):
            if fail:
                raise fail

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def write(self, x):
            played.append(len(x))
    monkeypatch.setitem(sys.modules, "sounddevice", types.SimpleNamespace(
        OutputStream=Stream, _terminate=lambda: None, _initialize=lambda: None,
        query_devices=lambda device, kind: {"name": name()}))
    return played


def test_reply_is_refused_when_headphones_drop_and_a_loudspeaker_takes_over(tts, monkeypatch):
    from invisitalk.llm import EchoBackend
    from invisitalk.pipeline import Responder
    from invisitalk.speech import SoundDevicePlayer

    output = ["AirPods Pro"]
    played = _fake_sounddevice(monkeypatch, lambda: output[0])
    r = Responder(EchoBackend(), tts, SoundDevicePlayer(allow_speakers=False))
    assert r.handle("what is 2 plus 3").played is True and played
    played.clear()
    output[0] = "MacBook Pro Speakers"
    t = r.handle("what is 2 plus 4")
    assert t.played is False and not played and "loudspeaker" in t.error
    assert t.reply_raw == "2 plus 4 is 6."  # the answer itself is kept in the record


def test_missing_output_device_is_reported(tts, monkeypatch):
    from invisitalk.llm import EchoBackend
    from invisitalk.pipeline import Responder
    from invisitalk.speech import SoundDevicePlayer

    _fake_sounddevice(monkeypatch, lambda: "x", fail=OSError("no output device"))
    t = Responder(EchoBackend(), tts, SoundDevicePlayer()).handle("what is 2 plus 3")
    assert t.played is False and "no output device" in t.error
