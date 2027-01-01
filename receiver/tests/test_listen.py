"""Hands-free listening on the simulated device, with an energy detector and a stand-in for Whisper."""

import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import speechlike
from invisirx.link import LinkError
from invisirx.listen import Ears, ListenOptions, has_words, listen
from invisirx.record import SecurityPolicyError
from invisirx.simdevice import Faults, SimLink, SimulatedDevice, encode_stream
from invisirx.transcribe import DEFAULT_MODELS
from invisirx.vad import FRAME, Endpointer, EndpointSettings, SileroVad

FS = 8000
quiet = lambda s: np.zeros(int(s * FS), np.int16)  # noqa: E731


class LoudIsSpeech:
    def reset(self):
        pass

    def __call__(self, frame):
        return 1.0 if np.abs(frame.astype(int)).max() > 500 else 0.0


class FakeWhisper:
    model, model_sha256, engine = "fake", "0", "fake"

    def __init__(self, *texts):
        self.texts, self.heard = list(texts), []

    def transcribe_scored(self, pcm):
        self.heard.append(pcm)
        text = self.texts.pop(0) if self.texts else "what is two plus two"
        if isinstance(text, Exception):
            raise text
        return SimpleNamespace(text=text, confidence=0.9, tokens=5, others=())


def endpoint(pcm, chunk=400, **kw):
    ep = Endpointer(LoudIsSpeech(), EndpointSettings(**kw))
    out = [q for i in range(0, len(pcm), chunk) for q in ep.feed(pcm[i:i + chunk])]
    return ep, out


# ---------------------------------------------------------- endpointer --
@pytest.mark.parametrize("chunk", [1, 37, 400, 100_000])
def test_two_questions_with_margins_whatever_the_chunk_size(chunk):
    a, b = speechlike(1.0), speechlike(1.5, seed=1)
    pcm = np.concatenate([quiet(1), a, quiet(2), b, quiet(2)])
    if chunk == 1:
        pcm = pcm[:int(4.2 * FS)]
    _, qs = endpoint(pcm, chunk)
    assert len(qs) == (1 if chunk == 1 else 2)
    for q, at, n in zip(qs, (FS, 4 * FS), (len(a), len(b))):
        assert at - 0.6 * FS <= q.start <= at - 0.4 * FS
        assert at + n + 0.4 * FS <= q.start + len(q.audio) <= at + n + 0.6 * FS
        assert np.array_equal(q.audio, pcm[q.start:q.start + len(q.audio)]) and q.ended_by == "pause"


def test_a_thinking_pause_does_not_split_the_question():
    pcm = np.concatenate([quiet(1), speechlike(1), quiet(1.2), speechlike(1), quiet(2)])
    assert len(endpoint(pcm)[1]) == 1
    assert len(endpoint(pcm, end_silence_s=0.8)[1]) == 2


def test_a_click_is_ignored():
    ep, qs = endpoint(np.concatenate([quiet(1), speechlike(0.1), quiet(3)]))
    assert qs == [] and ep.ignored == 1 and not ep.active


def test_endless_speech_is_cut_without_losing_or_repeating_audio():
    pcm = np.full(FRAME * 200, 1000, np.int16)
    ep, qs = endpoint(pcm, max_question_s=2.0)
    qs += ep.finish()
    assert {q.ended_by for q in qs} == {"max_length", "stopped"}
    assert sum(len(q.audio) for q in qs) == len(pcm)


def test_a_day_of_silence_keeps_nothing():
    ep, _ = endpoint(quiet(600), chunk=FS)
    assert len(ep._frames) == 0 and len(ep._before) * FRAME < FS


@pytest.mark.parametrize("bad", [{"threshold": 0}, {"threshold": 1}, {"end_silence_s": 0.1}, {"min_speech_s": -1}])
def test_bad_settings_are_refused(bad):
    with pytest.raises(ValueError):
        EndpointSettings(**bad)


def test_what_counts_as_words():
    assert not any(map(has_words, ["", "[knocking]", "(phone vibrating)", "*sighs*", "♪ ♪", "[ [ [ [", "...", "(cut off"]))
    assert all(map(has_words, ["What is 5?", "[noise] stop", "7 + 5"]))


# ------------------------------------------------------------ the link --
def run(tmp_path, pcm, whisper=None, faults=None, speed=20.0, **opts):
    link = SimLink(SimulatedDevice(audio8k=pcm, speed=speed, faults=faults or Faults()))
    whisper = whisper or FakeWhisper()

    async def used_up():
        while True:
            await asyncio.sleep(0.02)
            if link._task is not None and link._task.done() and link.is_connected:
                return
    said = []
    opts = {"retry_delays_s": (0.01,), **opts}
    wavs = asyncio.run(listen(link, LoudIsSpeech(), whisper, ListenOptions(out_dir=tmp_path, **opts),
                              until=used_up(), say=said.append))
    return wavs, whisper, said, link


TWO = np.concatenate([quiet(1), speechlike(1), quiet(2), speechlike(1.5, seed=1), quiet(2)])


def test_questions_are_saved_ready_to_answer(tmp_path):
    wavs, whisper, _, _ = run(tmp_path, TWO, FakeWhisper("first one", "second one"))
    assert [json.loads(w.with_suffix(".json").read_text())["transcript"]["text"] for w in wavs] == ["first one", "second one"]
    m = json.loads(wavs[0].with_suffix(".json").read_text())
    assert m["hands_free"]["ended_by"] == "pause" and m["loss_ratio"] == 0 and m["transcript"]["reliable"]
    assert m["device_info"]["security_mode"] == 2
    assert not list(tmp_path.glob("*.part")) and not list(tmp_path.glob("*.packets.bin"))


def test_sounds_leave_no_files(tmp_path):
    wavs, _, _, _ = run(tmp_path, TWO, FakeWhisper("[knocking]", "a real one"))
    assert len(wavs) == 1 and len(list(tmp_path.iterdir())) == 2


def test_a_question_being_asked_when_listening_stops_is_kept(tmp_path):
    wavs, _, _, _ = run(tmp_path, TWO[:-2 * FS])
    assert len(wavs) == 2
    assert json.loads(wavs[1].with_suffix(".json").read_text())["hands_free"]["ended_by"] == "stopped"


def test_failed_transcription_does_not_end_listening(tmp_path):
    wavs, _, said, _ = run(tmp_path, TWO, FakeWhisper(RuntimeError("boom"), "fine"))
    assert len(wavs) == 2 and any("boom" in s for s in said)
    assert "transcript" not in json.loads(wavs[0].with_suffix(".json").read_text())


def test_loss_inside_a_question_is_counted_for_that_question_only(tmp_path):
    got = []
    ears = Ears(LoudIsSpeech(), EndpointSettings(), got.append)
    ears.begin_stream()
    for i, p in enumerate(encode_stream(TWO)):
        if i not in (25, 26, 27, 28, 65):      # 4 packets inside the first question, 1 in the silence
            ears.feed(p)
    assert [h.lost for h in got] == [1600, 0]


def test_short_link_drop_keeps_one_unreliable_question(tmp_path):
    clock = SimpleNamespace(t=0.0)
    got = []
    ears = Ears(LoudIsSpeech(), EndpointSettings(), got.append, clock=lambda: clock.t)
    ears.begin_stream()
    for p in encode_stream(np.concatenate([quiet(1), speechlike(1)])):
        ears.feed(p)
    clock.t = 0.8                              # away for 0.8 s, then a new stream from sample 0
    ears.begin_stream()
    for p in encode_stream(np.concatenate([speechlike(1), quiet(2)])):
        ears.feed(p)
    assert len(got) == 1 and got[0].lost == 6400 and got[0].question.ended_by == "pause"


def test_long_link_drop_closes_the_question():
    clock = SimpleNamespace(t=0.0)
    got = []
    ears = Ears(LoudIsSpeech(), EndpointSettings(), got.append, clock=lambda: clock.t)
    ears.begin_stream()
    for p in encode_stream(np.concatenate([quiet(1), speechlike(1)])):
        ears.feed(p)
    clock.t = 1.0
    ears.check_stall()
    assert got == []
    clock.t = 2.1
    ears.check_stall()
    assert [h.question.ended_by for h in got] == ["link_lost"]


def test_listening_goes_on_after_a_drop_and_failed_reconnects(tmp_path):
    wavs, _, said, link = run(tmp_path, TWO, faults=Faults(disconnect_after_packets=70, connect_failure_exc=OSError))
    assert len(wavs) == 2 and any("reconnecting" in s for s in said)
    faults = Faults(disconnect_after_packets=5)
    link = SimLink(SimulatedDevice(audio8k=TWO, speed=20, faults=faults))

    async def go():
        stop = asyncio.Event()

        async def fail_then_stop():
            while link.is_connected or link._task is None:
                await asyncio.sleep(0.01)
            faults.connect_failures = 10 ** 6
            await asyncio.sleep(0.3)
            stop.set()
        t = asyncio.create_task(fail_then_stop())
        await asyncio.wait_for(listen(link, LoudIsSpeech(), FakeWhisper(), ListenOptions(
            out_dir=tmp_path / "b", retry_delays_s=(0.01, 5)), stop=stop, say=said.append), 3)
        await t
    asyncio.run(go())      # stops at once although it is waiting to retry


def test_weak_security_is_refused(tmp_path):
    link = SimLink(SimulatedDevice(audio8k=TWO, security_mode=0))
    with pytest.raises((SecurityPolicyError, LinkError)):
        asyncio.run(listen(link, LoudIsSpeech(), FakeWhisper(), ListenOptions(out_dir=tmp_path), say=lambda _s: None))


# ----------------------------------------------------- the real detector --
@pytest.mark.skipif(not (DEFAULT_MODELS / "silero-vad" / "silero_vad.onnx").exists(), reason="fetch_models.sh vad")
def test_real_detector_ignores_noise_and_starts_fresh_after_reset():
    vad = SileroVad()
    noise = np.random.default_rng(0).normal(0, 300, FS * 10).astype(np.int16)
    first = [vad(noise[i:i + FRAME]) for i in range(0, len(noise) - FRAME, FRAME)]
    assert max(first) < 0.5
    vad.reset()
    assert vad(noise[:FRAME]) == first[0]


# --------------------------------------------------------- start phrase --
class PhraseWhisper(FakeWhisper):
    """Texts beginning with "HC" were said with the start phrase."""

    def transcribe_after(self, pcm, phrase, cutoff):
        text = self.texts[0]
        if not text.startswith("HC"):
            return -9.0, None
        self.texts.pop(0)
        return -1.0, SimpleNamespace(text=text[2:].strip(" ,"), confidence=0.9, tokens=5, others=())

    def transcribe_scored(self, pcm):
        return SimpleNamespace(text=self.texts.pop(0), confidence=0.9, tokens=5, others=())


def three(gap=2.0):
    return np.concatenate([x for i in range(3) for x in (quiet(gap), speechlike(1, seed=i))] + [quiet(2)])


def texts(wavs):
    return [json.loads(w.with_suffix(".json").read_text())["transcript"]["text"] for w in wavs]


def gate_run(pcm, script):
    """script: what each utterance says, in order."""
    from invisirx.listen import PhraseGate

    w, out = PhraseWhisper(), []
    gate = PhraseGate(w, "Hello computer", -5.0)
    for h, text in zip(_heard(pcm), script, strict=True):
        w.texts = [text]
        out.append(gate.hear(h)[1])
    return out


def _heard(pcm):
    got = []
    ears = Ears(LoudIsSpeech(), EndpointSettings(), got.append)
    ears.begin_stream()
    for p in encode_stream(pcm):
        ears.feed(p)
    return got


def test_only_questions_with_the_phrase_are_kept(tmp_path):
    wavs, _, said, _ = run(tmp_path, TWO, PhraseWhisper("HC, what is five plus five", "HC, and six plus six"), start_phrase="Hello computer")
    assert texts(wavs) == ["what is five plus five", "and six plus six"] and 'Begin each question with "Hello computer"' in "\n".join(said)
    assert gate_run(three(), ["see you later", "HC what is two plus two", "how was school"]) == [
        "no phrase", "question", "no phrase"]


def test_ignored_talk_leaves_no_file_and_no_words(tmp_path):
    w = PhraseWhisper("my secret", "my secret")
    wavs, _, said, _ = run(tmp_path, TWO, w, start_phrase="Hello computer")
    assert wavs == [] and not list(tmp_path.iterdir()) and not any("secret" in s for s in said)


def test_phrase_alone_then_the_question(tmp_path):
    assert gate_run(three(), ["HC", "what is two plus two", "how was school"]) == [
        "phrase only", "question", "no phrase"]
    assert gate_run(three(), ["HC", "[knocking]", "what is two plus two"]) == [
        "phrase only", "no phrase", "question"]
    assert gate_run(three(10.0), ["HC", "too late", "HC now"]) == ["phrase only", "no phrase", "question"]


def test_a_requested_repeat_needs_no_phrase(tmp_path):
    from invisirx.listen import PhraseGate

    a, b, c = _heard(three())
    w = PhraseWhisper()
    gate = PhraseGate(w, "Hello computer", -5.0)
    for outcome, expected in (("unsure", "question"), ("answered", "no phrase")):
        w.texts = ["HC what is two plus two"]
        assert gate.hear(a)[1] == "question"
        side = tmp_path / "a.json"
        gate.saved(side.with_suffix(".wav"), a)
        side.write_text(json.dumps({"response": {"outcome": outcome}}))
        w.texts = ["what is two plus two"]
        assert gate.hear(b)[1] == expected
        w.texts = ["how was school"]
        assert gate.hear(c)[1] == "no phrase"      # only one repeat is waited for


def test_empty_start_phrase_is_refused():
    with pytest.raises(ValueError):
        ListenOptions(start_phrase=" ... ")
