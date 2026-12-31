import json
import os
import threading
import time

from invisitalk.cli import main


def _sidecar(path, text, loss=0.0, reliable=True):
    path.write_text(json.dumps({"loss_ratio": loss, "transcript": {"text": text, "reliable": reliable}}))


def test_respond_writes_response_into_sidecar(tmp_path, capsys):
    s = tmp_path / "take1.json"
    _sidecar(s, "turn of the lights", loss=0.09, reliable=False)
    (tmp_path / "cmds.txt").write_text("turn off the lights\n")
    log = tmp_path / "turns.jsonl"
    assert main(["respond", str(s), "--backend", "echo", "--no-audio", "--commands",
                 str(tmp_path / "cmds.txt"), "--log", str(log)]) == 0
    resp = json.loads(s.read_text())["response"]
    assert resp["clean"]["snapped_from"] == "turn of the lights"
    assert "audio_loss" in resp["clean"]["flags"] and resp["sent_to_llm"].startswith("[low-confidence")
    assert log.exists() and "heard:" in capsys.readouterr().out


def test_sidecar_without_transcript_is_skipped(tmp_path, capsys):
    s = tmp_path / "take2.json"
    s.write_text(json.dumps({"loss_ratio": 0.0}))
    assert main(["respond", str(s), "--backend", "echo", "--no-audio"]) == 0
    assert "response" not in json.loads(s.read_text()) and "no transcript" in capsys.readouterr().err


def test_follow_answers_new_transcripts_only(tmp_path):
    old = tmp_path / "old.json"
    _sidecar(old, "an old request from before")
    new = tmp_path / "new.json"

    def later():
        time.sleep(0.3)
        new.write_text(json.dumps({"loss_ratio": 0.0}))   # WAV saved, transcript not yet
        time.sleep(0.3)
        _sidecar(new, "what time is it")
        os.utime(new, (time.time() - 2, time.time() - 2))
    threading.Thread(target=later, daemon=True).start()
    assert main(["follow", str(tmp_path), "--backend", "echo", "--no-audio", "--poll", "0.1",
                 "--exit-after", "1"]) == 0
    assert json.loads(new.read_text())["response"]["reply_raw"] == "You said: what time is it"
    assert "response" not in json.loads(old.read_text())


def test_claude_backend_refused_without_allow_cloud(capsys):
    assert main(["ask", "hello there friend", "--backend", "claude", "--no-audio"]) == 3
    assert "allow-cloud" in capsys.readouterr().err


def test_unreachable_local_llm_is_reported(tmp_path, capsys):
    assert main(["ask", "what time is it", "--backend", "ollama", "--llm-url", "http://127.0.0.1:9",
                 "--no-audio"]) == 1
    assert "cannot reach" in capsys.readouterr().err


def _segment(folder, i, n, text, loss=0.0):
    d = {"loss_ratio": loss, "duration_s": 4.0, "recording": {"name": "q", "segment": i, "segments": n}}
    if text is not None:
        d["transcript"] = {"text": text, "reliable": loss <= 0.05}
    p = folder / f"q_seg{i}.json"
    p.write_text(json.dumps(d))
    os.utime(p, (time.time() - 2, time.time() - 2))
    return p


def test_question_split_by_a_link_drop_is_answered_once(tmp_path):
    a = _segment(tmp_path, 0, 2, "Maria buys four notebooks that cost three dollars")
    b = _segment(tmp_path, 1, 2, "each how much does she pay")
    assert main(["respond", str(a), str(b), "--backend", "echo", "--no-audio"]) == 0
    resp = json.loads(a.read_text())["response"]
    assert resp["input_text"] == "Maria buys four notebooks that cost three dollars each how much does she pay"
    assert resp["clean"]["low_confidence"] and "part of the audio was lost" in resp["sent_to_llm"]
    assert json.loads(b.read_text())["response"] == {"answered_in": "q_seg0.json"}


def test_follow_waits_for_every_part_of_a_split_question(tmp_path):
    def later():
        time.sleep(0.2)
        _segment(tmp_path, 0, 2, "what is the capital")
        _segment(tmp_path, 1, 2, None)
        time.sleep(0.5)
        assert "response" not in json.loads((tmp_path / "q_seg0.json").read_text())
        _segment(tmp_path, 1, 2, "of France")
    threading.Thread(target=later, daemon=True).start()
    assert main(["follow", str(tmp_path), "--backend", "echo", "--no-audio", "--poll", "0.05", "--pause", "0.3",
                 "--exit-after", "1"]) == 0
    assert json.loads((tmp_path / "q_seg0.json").read_text())["response"]["input_text"] == "what is the capital of France"


def _piece(folder, name, text, start, end):
    """A finished recording as the receiver leaves it, made `start` to `end` seconds from now."""
    now = time.time()
    log, side = folder / f"{name}.packets.bin", folder / f"{name}.json"
    log.write_bytes(b"x")
    os.utime(log, (now + end, now + end))
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now + start))
    d = {"loss_ratio": 0.0, "duration_s": end - start, "raw_packet_log": log.name, "started_utc": started}
    if text is not None:
        d["transcript"] = {"text": text, "reliable": True}
    side.write_text(json.dumps(d))
    os.utime(side, (now + end, now + end))
    return side


def _heard(side):
    return json.loads(side.read_text())["response"].get("input_text")


def _follow(folder, *extra):
    return main(["follow", str(folder), "--backend", "echo", "--no-audio", "--poll", "0.05", "--include-existing",
                 *extra])


def test_pieces_within_the_pause_are_one_question(tmp_path):
    a = _piece(tmp_path, "z_first", "Tom is three years older than Anna.", -30, -25)
    b = _piece(tmp_path, "b_second", "Together they are twenty seven.", -23, -18)
    c = _piece(tmp_path, "a_third", "How old is Tom?", -16, -14)
    other = _piece(tmp_path, "later", "what is the capital of France", -8, -6)   # 6 s after: a new question
    assert _follow(tmp_path, "--exit-after", "2") == 0
    assert _heard(a) == "Tom is three years older than Anna. Together they are twenty seven. How old is Tom?"
    assert json.loads(a.read_text())["response"]["clean"]["low_confidence"] is False
    assert json.loads(b.read_text())["response"] == json.loads(c.read_text())["response"] == {"answered_in": a.name}
    assert _heard(other) == "what is the capital of France"


def test_pause_is_adjustable(tmp_path):
    a = _piece(tmp_path, "a", "the first question here", -20, -18)
    b = _piece(tmp_path, "b", "the second question here", -16, -14)
    assert _follow(tmp_path, "--pause", "0", "--exit-after", "2") == 0
    assert (_heard(a), _heard(b)) == ("the first question here", "the second question here")
    assert main(["follow", str(tmp_path), "--backend", "echo", "--no-audio", "--pause", "-1"]) == 2


def test_silent_piece_is_left_out_of_the_question(tmp_path):
    a = _piece(tmp_path, "a", "how old is Tom if Anna is nine", -20, -16)
    _piece(tmp_path, "b", "[BLANK_AUDIO]", -15, -13)
    assert _follow(tmp_path, "--exit-after", "1") == 0
    assert _heard(a) == "how old is Tom if Anna is nine"


def test_waits_while_the_next_piece_is_recorded_or_transcribed(tmp_path):
    from invisitalk.cli import _next_request, _scan

    _piece(tmp_path, "a", "Tom is three years older than Anna.", -20, -10)

    def request():
        ready, busy = _scan(tmp_path, set(), time.time() - 100)
        return [x.sides[0].stem for x in _next_request(ready, busy, 3.0, time.time())]
    assert request() == ["a"]
    live = tmp_path / "b.packets.bin"          # b is being recorded: a raw log, no sidecar yet
    live.write_bytes(b"x")
    assert request() == []
    _piece(tmp_path, "b", None, -8, -1)        # recorded, Whisper still working
    assert request() == []
    _piece(tmp_path, "b", "How old is Tom?", -8, -1)
    assert request() == []                     # only 1 s since it ended
    _piece(tmp_path, "b", "How old is Tom?", -8, -4)
    assert request() == ["a", "b"]
    (tmp_path / "c.packets.bin").write_bytes(b"x")
    os.utime(tmp_path / "c.packets.bin", (time.time() - 90,) * 2)   # a crashed recording does not block for ever
    assert request() == ["a", "b"]


def test_respond_uses_the_recorded_confidence(tmp_path):
    from invisitalk.cli import main

    def side(name, confidence):
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps({"transcript": {"text": "how far is the moon", "confidence": confidence,
                                                "confidence_tokens": 6}}))
        return p

    def outcome(p, *extra):
        assert main(["respond", str(p), "--backend", "echo", "--no-audio", *extra]) == 0
        return json.loads(p.read_text())["response"]["outcome"]
    assert outcome(side("a", 0.4)) == "unsure"
    assert outcome(side("b", 0.95)) == "answered"
    assert outcome(side("c", 0.4), "--ask-again-below", "0") == "answered"
    assert main(["respond", str(side("d", 0.4)), "--backend", "echo", "--no-audio", "--ask-again-below", "7"]) == 2


def test_joined_confidence():
    from invisitalk.cli import _joined_confidence

    def m(c, n):
        return {"transcript": {"text": "x", "confidence": c, "confidence_tokens": n}}
    assert abs(_joined_confidence([m(0.9, 10), m(0.9, 3)]) - 0.9) < 1e-9
    assert abs(_joined_confidence([m(0.81, 1), m(1.0, 1)]) - 0.9) < 1e-9
    assert _joined_confidence([m(0.9, 10), {"transcript": {"text": "old recording"}}]) is None
    assert _joined_confidence([]) is None


def _hands_free(folder, name, text, start, end):
    side = _piece(folder, name, text, start, end)
    side.write_text(json.dumps({**json.loads(side.read_text()), "hands_free": {"ended_by": "pause"}}))
    os.utime(side, (time.time() + end, time.time() + end))
    return side


def test_hands_free_questions_are_whole_and_answered_at_once(tmp_path):
    from invisitalk.cli import _next_request, _scan

    _hands_free(tmp_path, "a", "how old is Tom", -4, -2)
    _hands_free(tmp_path, "b", "what is the capital of France", -1.5, -0.6)
    ready, _ = _scan(tmp_path, set(), time.time() - 100)
    assert [x.sides[0].stem for x in _next_request(ready, True, 60.0, time.time())] == ["a"]


def test_hands_free_noise_gets_no_tone(tmp_path):
    a = _hands_free(tmp_path, "a", "Thank you.", -20, -18)
    b = _piece(tmp_path, "b", "Thank you.", -10, -8)
    assert _follow(tmp_path, "--exit-after", "2") == 0
    ra, rb = (json.loads(x.read_text())["response"] for x in (a, b))
    assert ra["outcome"] == rb["outcome"] == "dropped"
    assert ra["reply_spoken"] is None and rb["reply_spoken"]
