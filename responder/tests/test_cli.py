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
