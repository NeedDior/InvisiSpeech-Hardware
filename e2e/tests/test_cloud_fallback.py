"""The real OpenAI SDK and GPT backend over HTTP, against a local stand-in for OpenAI's server."""

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chain  # noqa: E402,F401
from invisitalk.llm import FallbackBackend, GPTBackend, LLMReply, make_backend  # noqa: E402
from invisitalk.pipeline import Responder  # noqa: E402


class LocalStub:
    name, model, leaves_laptop = "local", "stub", False

    def chat(self, system, messages):
        return LLMReply("Local answer.", "stub", "local")


@pytest.fixture
def cloud(monkeypatch):
    state = {"mode": "ok", "requests": []}
    release = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            state["requests"].append(body)
            if state["mode"] == "hang":
                release.wait(20)
                return
            if state["mode"] != "ok":
                code, out = int(state["mode"]), {"error": {"message": "x", "type": "x"}}
            else:
                last = body["input"][-1]["content"]
                text = "It is 1005." if last.startswith("RESULT") else "CALC: 335*3"
                code, out = 200, {
                    "id": "r", "object": "response", "created_at": 0, "model": body["model"], "status": "completed",
                    "output": [{"type": "message", "id": "m", "role": "assistant", "status": "completed",
                                "content": [{"type": "output_text", "text": text, "annotations": []}]}],
                    "parallel_tool_calls": True, "tool_choice": "auto", "tools": []}
            data = json.dumps(out).encode()
            self.send_response(code)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{srv.server_port}/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    yield state
    release.set()
    srv.shutdown()
    srv.server_close()


QUESTION = "three books cost 335 each what do I pay"


def test_gpt_answers_with_the_calculator(cloud):
    t = Responder(make_backend("gpt", allow_cloud=True)).handle(QUESTION)
    assert t.reply_raw == "It is 1005." and t.calcs == [["335*3", "1005"]] and t.llm["answered_by"] == "gpt"
    assert all(b["store"] is False for b in cloud["requests"])


@pytest.mark.parametrize("mode", ["401", "429", "500"])
def test_local_model_takes_over_when_gpt_refuses(cloud, mode):
    cloud["mode"] = mode
    r = Responder(FallbackBackend([GPTBackend(allow_cloud=True), LocalStub()]))
    t = r.handle(QUESTION)
    assert t.outcome == "answered" and t.llm["answered_by"] == "local"


def test_local_model_takes_over_when_gpt_hangs(cloud):
    cloud["mode"] = "hang"
    r = Responder(FallbackBackend([GPTBackend(allow_cloud=True, timeout=0.5), LocalStub()]))
    t0 = time.monotonic()
    t = r.handle(QUESTION)
    assert t.llm["answered_by"] == "local" and time.monotonic() - t0 < 5
