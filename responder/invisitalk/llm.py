"""Pluggable LLM backends.

Every backend takes the same input, a system prompt plus a list of
``{"role": "user"|"assistant", "content": str}`` messages, and returns plain text.

| Backend  | Where it runs                                   | Leaves the laptop? |
| -------- | ----------------------------------------------- | ------------------ |
| echo     | Here; repeats the request (tests, TTS checks)   | No                 |
| ollama   | Ollama server, default http://127.0.0.1:11434   | No (local host)    |
| openai   | Any local OpenAI-style server: llama.cpp         | No (local host)    |
|          | ``llama-server``, LM Studio, vLLM                |                    |
| claude   | Anthropic Claude API                            | Yes: needs --allow-cloud |

Privacy rule: a backend whose URL is not a loopback address, and the Claude backend,
refuse to run unless the caller passes ``allow_cloud=True``. Transcripts of silent
speech are personal data, so sending them off the laptop must be a choice.
"""

from __future__ import annotations

import ipaddress
import json
import os
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from urllib.parse import urlparse

SYSTEM_PROMPT = """\
You are a discreet personal assistant in a silent-speech research prototype. The user \
mouths words without sound; a vibration sensor and a speech recognizer turn them into \
text, and your reply is spoken quietly into their headphones. Nobody nearby should \
notice, so every word you say costs the user attention.

The text often has recognition errors: misheard or swapped words, homophones, missing \
words, words cut off at the start or the end. Work out the most likely meaning from \
the words and the conversation so far, and do not comment on errors that do not \
change the meaning. If the request is marked low confidence, or two meanings are both \
plausible and lead to different answers, ask one short question to confirm instead \
of guessing.

Math: never do arithmetic in your head. When an answer needs any calculation, reply \
with only lines of the form
CALC: <expression>
using numbers, + - * / ** % ( ) and sqrt, cbrt, log, ln, log10, exp, sin, cos, tan \
(radians), factorial, round, abs, pi, e. Write percentages as division by 100. You \
will get back RESULT lines; then give the final answer using those exact values. For \
word problems, set up each step as its own CALC line.

English: be precise. For spelling, say the letters separated by hyphens, like \
N-E-C-E-S-S-A-R-Y. For definitions, give the most common meaning in plain words. For \
grammar, give the corrected sentence. For synonyms or antonyms, give the best one or two.

Style: answer first, with no preamble and no repeating the question. One short \
sentence when that is enough, at most two. Plain spoken English only: no markdown, \
lists, emoji, URLs or code. You cannot see a screen, browse the web or control devices; \
do not pretend you did.
"""


class LLMError(RuntimeError):
    pass


class CloudNotAllowed(LLMError):
    pass


@dataclass
class LLMReply:
    text: str
    model: str
    backend: str
    stop_reason: str | None = None
    usage: dict = field(default_factory=dict)


class Backend:
    name = "base"
    model = ""
    leaves_laptop = False

    def chat(self, system: str, messages: list[dict]) -> LLMReply:  # pragma: no cover
        raise NotImplementedError


def is_local_url(url: str) -> bool:
    """True if every address the URL's host resolves to is a loopback address."""
    host = urlparse(url).hostname
    if not host:
        return False
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        pass
    try:
        addrs = {ai[4][0] for ai in socket.getaddrinfo(host, None)}
    except OSError:
        return False
    return bool(addrs) and all(ipaddress.ip_address(a.split("%")[0]).is_loopback for a in addrs)


def _post_json(url: str, body: dict, headers: dict | None = None, timeout: float = 120.0) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **(headers or {})})
    # Local servers only by default, so never send these through a system proxy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:300]
        raise LLMError(f"{url}: HTTP {e.code}: {detail}") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise LLMError(f"cannot reach {url}: {e}") from e


class EchoBackend(Backend):
    """Deterministic, offline. Repeats the last request; for tests and TTS checks."""
    name = "echo"
    model = "echo"

    def chat(self, system, messages):
        last = messages[-1]["content"] if messages else ""
        text = last.split("\n")[-1].strip() if "\n" in last else last
        return LLMReply(text=f"You said: {text}", model=self.model, backend=self.name,
                        stop_reason="end_turn")


class _HttpBackend(Backend):
    def __init__(self, url: str, model: str, allow_cloud: bool, temperature: float, seed: int | None,
                 max_tokens: int, timeout: float):
        self.url, self.model = url.rstrip("/"), model
        self.leaves_laptop = not is_local_url(self.url)
        if self.leaves_laptop and not allow_cloud:
            raise CloudNotAllowed(f"{self.url} is not on this laptop; pass --allow-cloud to send "
                                  "transcripts there")
        self.temperature, self.seed, self.max_tokens, self.timeout = temperature, seed, max_tokens, timeout


class OllamaBackend(_HttpBackend):
    """Ollama's native /api/chat. Install Ollama, then e.g. ``ollama pull qwen3.5:4b``."""
    name = "ollama"

    def __init__(self, url: str = "http://127.0.0.1:11434", model: str = "qwen3.5:4b",
                 allow_cloud: bool = False, temperature: float = 0.0, seed: int | None = 0,
                 max_tokens: int = 200, timeout: float = 120.0, think: bool | None = False):
        super().__init__(url, model, allow_cloud, temperature, seed, max_tokens, timeout)
        # Thinking models (Qwen3.5) are much slower with thinking on; the calculator step
        # covers arithmetic, so it is off by default. None leaves the model's own default.
        self.think = think

    def chat(self, system, messages):
        opts = {"temperature": self.temperature, "num_predict": self.max_tokens}
        if self.seed is not None:
            opts["seed"] = self.seed
        body = {"model": self.model, "stream": False, "options": opts, "keep_alive": "30m",
                "messages": [{"role": "system", "content": system}, *messages]}
        if self.think is not None:
            body["think"] = self.think
        try:
            r = _post_json(f"{self.url}/api/chat", body, timeout=self.timeout)
        except LLMError as e:
            if "think" not in body or "think" not in str(e).lower():
                raise
            body.pop("think")  # a model without a thinking switch: ask again without it
            self.think = None
            r = _post_json(f"{self.url}/api/chat", body, timeout=self.timeout)
        try:
            text = r["message"]["content"]
        except (KeyError, TypeError) as e:
            raise LLMError(f"unexpected Ollama reply: {str(r)[:200]}") from e
        return LLMReply(text=text.strip(), model=r.get("model", self.model), backend=self.name,
                        stop_reason=r.get("done_reason"),
                        usage={"input_tokens": r.get("prompt_eval_count"),
                               "output_tokens": r.get("eval_count")})


class OpenAICompatBackend(_HttpBackend):
    """POST {url}/chat/completions, as served by llama.cpp's llama-server, LM Studio or vLLM.

    The URL includes the /v1 part, e.g. http://127.0.0.1:8080/v1. A key, if the server
    wants one, comes from $INVISITALK_LLM_API_KEY.
    """
    name = "openai"

    def __init__(self, url: str = "http://127.0.0.1:8080/v1", model: str = "local",
                 allow_cloud: bool = False, temperature: float = 0.0, seed: int | None = 0,
                 max_tokens: int = 200, timeout: float = 120.0):
        super().__init__(url, model, allow_cloud, temperature, seed, max_tokens, timeout)

    def chat(self, system, messages):
        body = {"model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens,
                "messages": [{"role": "system", "content": system}, *messages]}
        if self.seed is not None:
            body["seed"] = self.seed
        key = os.environ.get("INVISITALK_LLM_API_KEY")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        r = _post_json(f"{self.url}/chat/completions", body, headers, timeout=self.timeout)
        try:
            ch = r["choices"][0]
            text = ch["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError(f"unexpected reply: {str(r)[:200]}") from e
        u = r.get("usage") or {}
        return LLMReply(text=text.strip(), model=r.get("model", self.model), backend=self.name,
                        stop_reason=ch.get("finish_reason"),
                        usage={"input_tokens": u.get("prompt_tokens"),
                               "output_tokens": u.get("completion_tokens")})


CLAUDE_DEFAULT_MODEL = "claude-opus-5-5"
REFUSAL_REPLY = "Sorry, I can't help with that one."


class ClaudeBackend(Backend):
    """Anthropic Claude API (official SDK). Sends the transcript to Anthropic.

    Credentials: ``ant auth login`` or ``ANTHROPIC_API_KEY``. Effort defaults to low:
    replies are one to three spoken sentences, and latency matters more than depth.
    Server-side refusal fallbacks are on (``fallbacks="default"``).
    """
    name = "claude"
    leaves_laptop = True

    def __init__(self, model: str = CLAUDE_DEFAULT_MODEL, allow_cloud: bool = False,
                 effort: str = "low", max_tokens: int = 4000, client=None):
        if not allow_cloud:
            raise CloudNotAllowed("the claude backend sends transcripts to Anthropic; "
                                  "pass --allow-cloud to allow that")
        if client is None:
            try:
                import anthropic
            except ImportError as e:
                raise LLMError("the claude backend needs the SDK: pip install anthropic") from e
            client = anthropic.Anthropic()
        self.client, self.model, self.effort, self.max_tokens = client, model, effort, max_tokens

    def chat(self, system, messages):
        import anthropic

        try:
            r = self.client.beta.messages.create(
                model=self.model, max_tokens=self.max_tokens, system=system, messages=messages,
                output_config={"effort": self.effort},
                betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        except anthropic.AuthenticationError as e:
            raise LLMError("Claude API: not signed in. Run `ant auth login` or set ANTHROPIC_API_KEY") from e
        except anthropic.RateLimitError as e:
            raise LLMError("Claude API: rate limited after retries; try again shortly") from e
        except anthropic.APIStatusError as e:
            raise LLMError(f"Claude API error {e.status_code}: {e.message} "
                           f"(request {getattr(e, 'request_id', None)})") from e
        except anthropic.APIConnectionError as e:
            raise LLMError(f"Claude API: network error: {e}") from e
        if r.stop_reason == "refusal":
            text = REFUSAL_REPLY
        else:
            text = "".join(b.text for b in r.content if getattr(b, "type", None) == "text").strip()
        u = r.usage
        return LLMReply(text=text, model=r.model, backend=self.name, stop_reason=r.stop_reason,
                        usage={"input_tokens": getattr(u, "input_tokens", None),
                               "output_tokens": getattr(u, "output_tokens", None)})


BACKENDS = {"echo": EchoBackend, "ollama": OllamaBackend, "openai": OpenAICompatBackend,
            "claude": ClaudeBackend}


def make_backend(name: str, model: str | None = None, url: str | None = None,
                 allow_cloud: bool = False, **kw) -> Backend:
    if name == "echo":
        return EchoBackend()
    if name == "claude":
        return ClaudeBackend(model=model or CLAUDE_DEFAULT_MODEL, allow_cloud=allow_cloud, **kw)
    cls = BACKENDS.get(name)
    if cls is None:
        raise ValueError(f"unknown backend {name!r}; choose from {', '.join(BACKENDS)}")
    args = {"allow_cloud": allow_cloud, **kw}
    if model:
        args["model"] = model
    if url:
        args["url"] = url
    return cls(**args)
