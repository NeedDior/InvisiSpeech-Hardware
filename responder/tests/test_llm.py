import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx2 as httpx
import pytest

from invisitalk.llm import (REFUSAL_REPLY, ClaudeBackend, CloudNotAllowed, LLMError, OllamaBackend,
                            OpenAICompatBackend, is_local_url, make_backend)

MSGS = [{"role": "user", "content": "what time is it"}]


class FakeServer:
    """A local HTTP server that records requests and answers like Ollama or llama-server."""

    def __init__(self, reply: dict, status: int = 200):
        outer = self
        self.requests = []

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append((self.path, dict(self.headers), body))
                data = json.dumps(reply).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


def test_is_local_url():
    assert is_local_url("http://127.0.0.1:11434")
    assert is_local_url("http://localhost:8080/v1")
    assert is_local_url("http://[::1]:8080")
    assert not is_local_url("http://192.168.1.20:11434")
    assert not is_local_url("https://api.example.com/v1")


def test_remote_servers_and_claude_need_allow_cloud():
    with pytest.raises(CloudNotAllowed):
        OllamaBackend(url="http://192.168.1.20:11434")
    with pytest.raises(CloudNotAllowed):
        OpenAICompatBackend(url="https://api.example.com/v1")
    with pytest.raises(CloudNotAllowed):
        ClaudeBackend()
    b = OllamaBackend(url="http://192.168.1.20:11434", allow_cloud=True)
    assert b.leaves_laptop
    assert not OllamaBackend().leaves_laptop


def test_ollama_request_and_reply():
    s = FakeServer({"model": "llama3.2:3b", "message": {"role": "assistant", "content": " It is noon. "},
                    "done_reason": "stop", "prompt_eval_count": 40, "eval_count": 5})
    try:
        r = make_backend("ollama", url=s.url).chat("SYS", MSGS)
    finally:
        s.close()
    path, _, body = s.requests[0]
    assert path == "/api/chat" and body["stream"] is False
    assert body["messages"][0] == {"role": "system", "content": "SYS"} and body["messages"][1:] == MSGS
    assert body["options"]["temperature"] == 0.0 and body["options"]["seed"] == 0
    assert r.text == "It is noon." and r.usage == {"input_tokens": 40, "output_tokens": 5}


def test_openai_compat_request_and_reply(monkeypatch):
    monkeypatch.setenv("INVISITALK_LLM_API_KEY", "k123")
    s = FakeServer({"model": "qwen", "choices": [{"message": {"role": "assistant", "content": "Noon."},
                                                   "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 9, "completion_tokens": 2}})
    try:
        r = make_backend("openai", url=s.url + "/v1", model="qwen").chat("SYS", MSGS)
    finally:
        s.close()
    path, headers, body = s.requests[0]
    assert path == "/v1/chat/completions" and headers["Authorization"] == "Bearer k123"
    assert body["model"] == "qwen" and body["messages"][0]["role"] == "system"
    assert r.text == "Noon." and r.stop_reason == "stop"


def test_http_errors_become_llm_errors():
    s = FakeServer({"error": "model not found"}, status=404)
    try:
        with pytest.raises(LLMError, match="404"):
            make_backend("ollama", url=s.url).chat("SYS", MSGS)
    finally:
        s.close()
    with pytest.raises(LLMError, match="cannot reach"):
        make_backend("ollama", url="http://127.0.0.1:9").chat("SYS", MSGS)


def _claude_client(response: dict, seen: list):
    import anthropic

    def handler(req: httpx.Request):
        seen.append(req)
        return httpx.Response(200, json=response)
    return anthropic.Anthropic(api_key="test-key", base_url="http://claude.test", max_retries=0,
                               http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def _msg(content, stop="end_turn"):
    return {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "content": content, "stop_reason": stop, "stop_sequence": None,
            "usage": {"input_tokens": 120, "output_tokens": 14}}


def test_claude_backend_request_shape():
    seen = []
    client = _claude_client(_msg([{"type": "thinking", "thinking": "", "signature": "s"},
                                  {"type": "text", "text": "It's about noon."}]), seen)
    b = ClaudeBackend(allow_cloud=True, client=client)
    r = b.chat("SYS", MSGS)
    body = json.loads(seen[0].content)
    assert body["model"] == "claude-opus-5-5" and body["system"] == "SYS" and body["messages"] == MSGS
    assert body["output_config"] == {"effort": "low"} and body["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in seen[0].headers["anthropic-beta"]
    assert "thinking" not in body and "temperature" not in body
    assert r.text == "It's about noon." and r.usage["output_tokens"] == 14


def test_claude_refusal_is_spoken_politely():
    client = _claude_client(_msg([], stop="refusal"), [])
    r = ClaudeBackend(allow_cloud=True, client=client).chat("SYS", MSGS)
    assert r.text == REFUSAL_REPLY and r.stop_reason == "refusal"
