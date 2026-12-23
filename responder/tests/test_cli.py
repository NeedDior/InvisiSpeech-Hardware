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
    assert main(["follow", str(tmp_path), "--backend", "echo", "--no-audio", "--poll", "0.05",
                 "--exit-after", "1"]) == 0
    assert json.loads((tmp_path / "q_seg0.json").read_text())["response"]["input_text"] == "what is the capital of France"
