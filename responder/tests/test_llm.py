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


# ---------------------------------------------------------------- GPT (OpenAI) and fallback

def _gpt_client(response: dict, seen: list, status: int = 200):
    import openai

    def handler(req):
        seen.append(req)
        return httpx.Response(status, json=response)
    return openai.OpenAI(api_key="test-key", base_url="http://gpt.test/v1", max_retries=0,
                         http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def _resp(content, status="completed"):
    return {"id": "resp_1", "object": "response", "created_at": 1, "model": "gpt-6.2-sol", "status": status,
            "output": [{"type": "reasoning", "id": "rs_1", "summary": []},
                       {"type": "message", "id": "msg_1", "status": "completed", "role": "assistant",
                        "content": content}],
            "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
            "usage": {"input_tokens": 300, "output_tokens": 12, "total_tokens": 312,
                      "input_tokens_details": {"cached_tokens": 0},
                      "output_tokens_details": {"reasoning_tokens": 4}}}


def test_gpt_backend_request_shape():
    from invisitalk.llm import GPTBackend
    seen = []
    client = _gpt_client(_resp([{"type": "output_text", "text": "391.", "annotations": []}]), seen)
    r = GPTBackend(allow_cloud=True, client=client).chat("SYS", MSGS)
    assert seen[0].url.path == "/v1/responses"
    body = json.loads(seen[0].content)
    assert body["model"] == "gpt-6.2-sol" and body["instructions"] == "SYS" and body["input"] == MSGS
    assert body["reasoning"] == {"effort": "low"} and body["store"] is False and body["max_output_tokens"] == 2000
    assert "temperature" not in body
    assert r.text == "391." and r.backend == "gpt" and r.usage == {"input_tokens": 300, "output_tokens": 12}


def test_gpt_refusal_and_errors():
    from invisitalk.llm import GPTBackend
    client = _gpt_client(_resp([{"type": "refusal", "refusal": "no"}]), [])
    assert GPTBackend(allow_cloud=True, client=client).chat("S", MSGS).text == REFUSAL_REPLY
    client = _gpt_client({"error": {"message": "bad key", "type": "invalid_request_error"}}, [], status=401)
    with pytest.raises(LLMError, match="key was rejected"):
        GPTBackend(allow_cloud=True, client=client).chat("S", MSGS)
    with pytest.raises(CloudNotAllowed):
        GPTBackend(client=client)


def test_fallback_uses_local_when_cloud_fails():
    from invisitalk.llm import Backend, FallbackBackend, LLMReply

    class Down(Backend):
        name, model, leaves_laptop = "gpt", "gpt-6.2-sol", True

        def chat(self, s, m):
            raise LLMError("network error")

    s = FakeServer({"model": "qwen3.5:4b", "message": {"content": "It is noon."}, "done_reason": "stop"})
    try:
        fb = FallbackBackend([Down(), make_backend("ollama", url=s.url)])
        r = fb.chat("SYS", MSGS)
    finally:
        s.close()
    assert r.backend == "ollama" and r.text == "It is noon." and r.usage["fallback_after"] == ["gpt: network error"]
    assert fb.leaves_laptop and fb.model == "gpt:gpt-6.2-sol > ollama:qwen3.5:4b"
    with pytest.raises(LLMError, match="network error"):
        FallbackBackend([Down()]).chat("SYS", MSGS)


def test_auto_backend_respects_cloud_consent(monkeypatch):
    from invisitalk.llm import FallbackBackend, cloud_allowed
    monkeypatch.delenv("INVISITALK_ALLOW_CLOUD", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert make_backend("auto").name == "ollama"                       # no consent: local only
    b = make_backend("auto", allow_cloud=True)
    assert isinstance(b, FallbackBackend) and [x.name for x in b.backends] == ["gpt", "ollama"]
    assert not cloud_allowed(False)
    monkeypatch.setenv("INVISITALK_ALLOW_CLOUD", "1")
    assert cloud_allowed(False)
    monkeypatch.delenv("OPENAI_API_KEY")
    assert make_backend("auto", allow_cloud=True).name == "ollama"     # no key: local only
