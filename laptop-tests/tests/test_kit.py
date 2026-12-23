"""Fast checks of the kit's own logic. No models, microphone or network needed."""

import hashlib
import io
import json
import tarfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from labtest import engine, models, report
from labtest.engine import PROMPTS, Lab, bluetooth_verdict, levels, score_text, take_problem
from labtest.server import serve
from invisitalk.llm import EchoBackend, LLMReply
from invisitalk.mathsolve import solve_spoken

RATE = 48000


def voice(seconds=2.0, level=0.05, noise=1e-4, rate=RATE):
    rng = np.random.default_rng(0)
    n = int(seconds * rate)
    x = rng.standard_normal(n) * noise
    x[n // 4:3 * n // 4] += rng.standard_normal(n // 2) * level
    return np.clip(x * 32767, -32768, 32767).astype(np.int16)


class FakeWhisper:
    def __init__(self, text):
        self.text, self.calls = text, []

    def transcribe(self, pcm, rate):
        self.calls.append((len(pcm), rate))
        return self.text


def wait(lab, job_id):
    for _ in range(200):
        if lab.jobs[job_id].state != "running":
            return lab.jobs[job_id]
        time.sleep(0.02)
    raise AssertionError("job never finished")


def settle(lab):
    for j in list(lab.jobs):
        wait(lab, j)


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(engine, "ollama_models", lambda: None)
    return Lab(tmp_path / "data", tmp_path / "models")


# ---------------------------------------------------------------- scoring
@pytest.mark.parametrize("ref,hyp", [
    ("What is seventeen times twenty three?", "What is 17 x 23?"),
    ("What is seventeen times twenty three?", "What is 17 × 23?"),
    ("What is fifteen percent of eighty?", "What is 15% of 80?"),
    ("What is two to the power of ten?", "what is 2 to the power of 10"),
    ("at eighty kilometers per hour", "at 80 km/h"),
    ("forty eight square meters", "48 square metres"),
    ("A shirt costs forty dollars", "A shirt costs $40"),
])
def test_same_meaning_written_differently_is_not_an_error(ref, hyp):
    assert score_text(ref, hyp)[0] == 0


def test_real_errors_are_counted():
    assert score_text("What is seventeen times twenty three?", "What is seventy times twenty three?") == (1, 6)
    e, n = score_text("How do you spell necessary?", "")
    assert e == n == 5


def test_prompts_are_complete_and_math_answers_are_right():
    for style in ("voiced", "whisper", "silent"):
        assert all(p in PROMPTS["prompts"] for p in PROMPTS[style])
    assert set(PROMPTS["voiced"]) <= set(PROMPTS["whisper"])  # paired comparison
    for p in PROMPTS["prompts"].values():
        if "math" in p:
            assert float(solve_spoken(p["text"]).value) == p["math"]
        if p["kind"] == "long":
            assert len(p["text"].split()) >= 20


# ------------------------------------------------------------------ audio
def test_levels_and_retry_messages():
    good = levels(voice(), RATE)
    assert good["above_room_db"] > 40 and take_problem(good, "whisper") is None
    assert "nothing" in take_problem(levels(np.zeros(RATE * 2, np.int16), RATE), "whisper")
    assert "short" in take_problem(levels(voice(0.3), RATE), "whisper")
    assert "louder" in take_problem(levels(voice(level=1e-4), RATE), "whisper")
    assert "Too loud" in take_problem(levels(voice(level=2.0), RATE), "voiced")
    assert take_problem(levels(np.zeros(RATE * 2, np.int16), RATE), "silent") is None


def test_device_format_is_8khz_and_keeps_the_signal():
    t = np.arange(RATE) / RATE
    pcm = (8000 * np.sin(2 * np.pi * 440 * t)).astype(np.int16)
    y = engine.through_device_format(pcm, RATE)
    assert abs(len(y) - 8000) <= 1
    ref = engine.resample(pcm, RATE, 8000)[:len(y)].astype(float)
    assert np.sum((ref - y[:len(ref)]) ** 2) < 0.01 * np.sum(ref ** 2)


# ------------------------------------------------------------------ takes
def test_take_is_saved_read_on_both_paths_and_summarized(lab):
    fake = FakeWhisper("What is 17 times 23?")
    lab._loaded = {("base.en", 2): fake, ("small.en", 2): fake}
    t = lab.add_take("m1", "whisper", voice(), RATE, {"rate": RATE})
    settle(lab)
    assert t["reads"]["small.en/device"] == {"text": "What is 17 times 23?", "ignored": False, "errors": 0, "math_ok": True}
    assert {r for _, r in fake.calls} == {RATE, 8000}
    assert len(list((lab.data / "recordings").glob("*.wav"))) == 1
    row = next(r for r in engine.summarize_takes(lab.results["takes"]) if r["model"] == "small.en" and r["path"] == "mic")
    assert (row["wer"], row["perfect"], row["takes"]) == (0.0, 1, 1)
    assert json.loads(lab.file.read_text())["takes"][0]["id"] == t["id"]
    assert lab.delete_recordings() == 1


def test_repeated_sentence_counts_once_and_the_last_one_wins(lab):
    lab._loaded = {(m, 2): FakeWhisper("wrong") for m in engine.WHISPERS}
    lab.add_take("m1", "whisper", voice(), RATE, {})
    settle(lab)
    for m in engine.WHISPERS:
        lab._loaded[(m, 2)].text = "What is seventeen times twenty three?"
    lab.add_take("m1", "whisper", voice(), RATE, {})
    settle(lab)
    assert all(r["takes"] == 1 and r["wer"] == 0 for r in engine.summarize_takes(lab.results["takes"]))


def test_a_failed_or_interrupted_reading_asks_for_a_retry(lab):
    class Broken:
        def transcribe(self, *_):
            raise RuntimeError("boom")
    lab._loaded = {(m, 2): Broken() for m in engine.WHISPERS}
    t = lab.add_take("m1", "whisper", voice(), RATE, {})
    settle(lab)
    assert t["problem"] == engine.NOT_READ
    t["problem"] = None
    lab.save()
    assert Lab(lab.data, lab.models_root).results["takes"][0]["problem"] == engine.NOT_READ


def test_damaged_results_file_is_set_aside(tmp_path):
    (tmp_path / "results.json").write_text("{oops")
    assert Lab(tmp_path, tmp_path).results["takes"] == []
    assert (tmp_path / "results.damaged.json").exists()


# -------------------------------------------------------------------- ask
class Rec(engine.speech.Player):
    def __init__(self):
        self.audio = []

    def play(self, chunk):
        self.audio.append(chunk)


class FakeTts:
    sample_rate = 22050

    def synth(self, text):
        return np.full(2205, 0.5, np.float32)


def ask(lab, monkeypatch, heard, backend=None):
    p = Rec()
    monkeypatch.setattr(lab, "player", lambda *a: p)
    lab._loaded = {("small.en", 2): FakeWhisper(heard), "tts": FakeTts()}
    if backend:
        monkeypatch.setattr(lab, "backend", lambda: backend)
    j = wait(lab, lab.start("ask", lab.job_ask, voice(), RATE, None, 0.6, False).id)
    assert j.state == "done", j.error
    return j.result, p


def test_math_is_answered_with_no_ai(lab, monkeypatch):
    r, p = ask(lab, monkeypatch, "What is 17 times 23?")
    assert "391" in r["reply"] and p.audio and r["wait_s"] is not None


def test_free_question_text_stays_out_of_results_and_report(lab, monkeypatch):
    ask(lab, monkeypatch, "please tell me about zebra stripes now", EchoBackend())
    assert "zebra" not in lab.file.read_text() and "zebra" not in report.markdown(lab.results)
    assert lab.results["asks"][0]["outcome"] == "answered"


def test_without_ai_a_question_reports_what_to_do(lab, monkeypatch):
    r, _ = ask(lab, monkeypatch, "please tell me about zebra stripes now")
    assert "step 3" in r["error"]


def test_loudspeaker_is_refused_unless_allowed(lab, monkeypatch):
    monkeypatch.setattr(engine.speech, "output_device_name", lambda d: "Speakers (Realtek(R) Audio)")
    monkeypatch.setattr(engine.speech, "SoundDevicePlayer", lambda d: "player")
    with pytest.raises(RuntimeError, match="loudspeaker"):
        lab.player(None, False)
    assert lab.player(None, True) == "player"


# ------------------------------------------------------------------ score
def test_cloud_scoring_needs_consent(lab):
    j = wait(lab, lab.start("score", lab.job_score, "gpt-6.2-sol").id)
    assert j.state == "failed" and "OpenAI" in j.error


def test_scoring_stops_early_when_the_model_keeps_failing(lab, monkeypatch):
    class Dies(EchoBackend):
        n = 0

        def chat(self, system, messages):
            self.n += 1
            if self.n > 1:
                raise engine.LLMError("out of credit")
            return LLMReply(text="ready", model="m", backend="b")
    b = Dies()
    monkeypatch.setattr(engine, "make_backend", lambda *a, **k: b)
    j = wait(lab, lab.start("score", lab.job_score, "local").id)
    assert j.state == "failed" and "out of credit" in j.error and b.n < 10


def test_scoring_saves_a_summary(lab, monkeypatch):
    monkeypatch.setattr(engine, "make_backend", lambda *a, **k: EchoBackend())
    j = wait(lab, lab.start("score", lab.job_score, "local").id)
    assert j.state == "done" and j.result["summary"]["all"]["n"] == 58
    assert "Math and English score" in report.markdown(lab.results)


# -------------------------------------------------------------- bluetooth
@pytest.mark.parametrize("r,v", [
    ({"adapter": False, "scan": False}, "no"),
    ({"adapter": True, "low_energy": True, "secure_connections": False, "scan": True, "devices_seen": 4}, "no"),
    ({"adapter": True, "low_energy": True, "secure_connections": None, "scan": True, "devices_seen": 4}, "yes"),
    ({"scan": True, "devices_seen": 0}, "unclear"),
    ({"scan": False, "scan_error": "off"}, "blocked"),
])
def test_bluetooth_verdict(r, v):
    assert bluetooth_verdict(r) == v


# ----------------------------------------------------------------- server
@pytest.fixture
def web(lab):
    srv, url = serve(lab)
    base, token = url.split("/#")

    def call(path, body=None, tok=token, host=None):
        h = {"X-Token": tok} | ({"Host": host} if host else {})
        try:
            with urllib.request.urlopen(urllib.request.Request(base + path, body, h), timeout=5) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()
    yield call
    srv.shutdown()


def test_server_refuses_other_sites(web):
    assert web("/api/state")[0] == 200
    assert web("/api/state", tok="wrong")[0] == 403
    assert web("/api/key", b'{"key":"x"}', tok="")[0] == 403
    assert web("/", host="evil.example")[0] == 403
    assert web("/../engine.py")[0] == 404


def test_key_is_never_written_or_returned(web, lab, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    code, body = web("/api/key", json.dumps({"key": "sk-secret-123", "allow": True}).encode())
    assert code == 200 and lab.cloud_ok
    lab.save()
    everything = body + web("/api/state")[1] + web("/api/report")[1] + lab.file.read_bytes()
    assert b"sk-secret" not in everything


def test_bad_uploads_are_refused(web):
    assert web("/api/take?prompt=m1&style=whisper&rate=48000", b"abc")[0] == 400
    assert web("/api/take?prompt=nope&style=whisper&rate=48000", b"ab" * 100)[0] == 400
    assert web("/api/take?prompt=m1&style=whisper&rate=8000", b"\0\0" * 8000 * 40)[0] == 400


# ----------------------------------------------------------------- models
def test_download_checks_the_hash_and_cleans_up(tmp_path, monkeypatch):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:bz2") as t:
        for name in ("m/m-encoder.int8.onnx", "m/m-tokens.txt"):
            ti = tarfile.TarInfo(name)
            ti.size = 2
            t.addfile(ti, io.BytesIO(b"ok"))
    blob = buf.getvalue()

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)

        def log_message(self, *a):
            pass
    s = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    monkeypatch.setattr(models, "BASE", f"http://127.0.0.1:{s.server_address[1]}")
    root = tmp_path / "models"
    (root / "part-old").mkdir(parents=True)
    monkeypatch.setitem(models.MODELS, "x", ("a/m.tar.bz2", "0" * 64))
    with pytest.raises(RuntimeError, match="damaged"):
        models.fetch("x", root, tries=1)
    assert not models.installed("x", root)
    monkeypatch.setitem(models.MODELS, "x", ("a/m.tar.bz2", hashlib.sha256(blob).hexdigest()))
    assert (models.fetch("x", root) / "m-tokens.txt").read_text() == "ok"
    assert [p.name for p in root.iterdir()] == ["m"]
    s.shutdown()


def test_same_hashes_as_the_shell_scripts():
    sh = "".join((engine.REPO / d / "fetch_models.sh").read_text() for d in ("receiver", "responder"))
    assert all(sha in sh for _, sha in models.MODELS.values())
