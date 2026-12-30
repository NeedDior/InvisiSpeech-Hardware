"""Pluggable LLM backends.

Every backend takes the same input, a system prompt plus a list of
``{"role": "user"|"assistant", "content": str}`` messages, and returns plain text.

| Backend  | Where it runs                                   | Leaves the laptop? |
| -------- | ----------------------------------------------- | ------------------ |
| echo     | Here; repeats the request (tests, TTS checks)   | No                 |
| ollama   | Ollama server, default http://127.0.0.1:11434   | No (local host)    |
| openai   | Any local OpenAI-style server: llama.cpp         | No (local host)    |
|          | ``llama-server``, LM Studio, vLLM                |                    |
| gpt      | OpenAI API (GPT), Responses endpoint            | Yes: needs --allow-cloud |
| claude   | Anthropic Claude API                            | Yes: needs --allow-cloud |
| auto     | gpt first, local ollama when the cloud fails    | Only with --allow-cloud  |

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
will get back RESULT lines; then give the final answer with those exact values, in \
digits. For word problems, set up each step as its own CALC line.

English: be precise. Only when asked how to spell a word, say its letters separated by \
hyphens, like C-A-T; in every other answer, say words as whole words. For definitions, \
give the most common meaning in plain words. For grammar, give the corrected sentence \
or the word form asked for, remembering that many common verbs and nouns are irregular. \
For synonyms or antonyms, give the best one or two.

If the text does not make sense as a request, do not make something up: say only \
"Please say that again."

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


GPT_DEFAULT_MODEL = "gpt-6.2-sol"


class GPTBackend(Backend):
    """OpenAI GPT through the official SDK's Responses API. Sends the transcript to OpenAI.

    Credentials: ``OPENAI_API_KEY``. Default model gpt-6.2-sol (OpenAI's everyday model,
    $2 / $10 per million tokens, Dec 2026) at reasoning effort low: replies are one or two
    spoken sentences and the calculator step does the arithmetic. ``store=False`` so
    OpenAI does not keep the response for later retrieval.
    """
    name = "gpt"
    leaves_laptop = True

    def __init__(self, model: str = GPT_DEFAULT_MODEL, allow_cloud: bool = False, effort: str = "low",
                 max_tokens: int = 2000, timeout: float = 8.0, client=None):
        if not allow_cloud:
            raise CloudNotAllowed("the gpt backend sends transcripts to OpenAI; pass --allow-cloud "
                                  "(or set INVISITALK_ALLOW_CLOUD=1) to allow that")
        if client is None:
            try:
                import openai
            except ImportError as e:
                raise LLMError("the gpt backend needs the SDK: pip install openai") from e
            if not os.environ.get("OPENAI_API_KEY"):
                raise LLMError("the gpt backend needs OPENAI_API_KEY")
            # One retry, so a stalled connection costs 2 x timeout before the local model takes over.
            client = openai.OpenAI(timeout=timeout, max_retries=1)
        self.client, self.model, self.effort, self.max_tokens = client, model, effort, max_tokens

    def chat(self, system, messages):
        import openai

        try:
            r = self.client.responses.create(
                model=self.model, instructions=system, input=messages, reasoning={"effort": self.effort},
                max_output_tokens=self.max_tokens, store=False)
        except openai.AuthenticationError as e:
            raise LLMError("OpenAI: the API key was rejected; check OPENAI_API_KEY") from e
        except openai.RateLimitError as e:
            raise LLMError("OpenAI: rate limited or out of credit") from e
        except openai.APIStatusError as e:
            raise LLMError(f"OpenAI error {e.status_code}: {e.message}") from e
        except (openai.APIConnectionError, openai.APITimeoutError) as e:
            raise LLMError(f"OpenAI: network error or timeout: {e}") from e
        text = (r.output_text or "").strip()
        refused = any(getattr(c, "type", None) == "refusal"
                      for item in (r.output or []) for c in (getattr(item, "content", None) or []))
        if not text and refused:
            text = REFUSAL_REPLY
        if not text and r.status == "incomplete":
            raise LLMError("OpenAI: reply cut off before any text (raise --max-tokens)")
        u = r.usage
        return LLMReply(text=text, model=r.model, backend=self.name, stop_reason=r.status,
                        usage={"input_tokens": getattr(u, "input_tokens", None),
                               "output_tokens": getattr(u, "output_tokens", None)})


class FallbackBackend(Backend):
    """Tries each backend in order; the next one answers when one raises LLMError.

    The default chain is GPT, then the local Ollama model, so the assistant keeps
    working offline. ``last_used`` and the reply's ``backend`` say which one answered.
    """
    name = "auto"

    def __init__(self, backends: list[Backend]):
        if not backends:
            raise ValueError("no backends")
        self.backends = backends
        self.model = " > ".join(f"{b.name}:{b.model}" for b in backends)
        self.leaves_laptop = any(b.leaves_laptop for b in backends)
        self.last_errors: list[str] = []

    def chat(self, system, messages):
        self.last_errors = []
        for b in self.backends:
            try:
                r = b.chat(system, messages)
            except LLMError as e:
                self.last_errors.append(f"{b.name}: {e}")
                continue
            if self.last_errors:
                r.usage = {**r.usage, "fallback_after": list(self.last_errors)}
            return r
        raise LLMError("; ".join(self.last_errors))


BACKENDS = {"auto": FallbackBackend, "gpt": GPTBackend, "ollama": OllamaBackend, "openai": OpenAICompatBackend,
            "claude": ClaudeBackend, "echo": EchoBackend}


def cloud_allowed(flag: bool) -> bool:
    """--allow-cloud, or a standing choice in the environment: INVISITALK_ALLOW_CLOUD=1."""
    return flag or os.environ.get("INVISITALK_ALLOW_CLOUD", "").strip().lower() in ("1", "yes", "true")


def make_backend(name: str, model: str | None = None, url: str | None = None,
                 allow_cloud: bool = False, local_model: str | None = None, **kw) -> Backend:
    """auto: GPT then local Ollama when cloud is allowed, local Ollama alone when it is not."""
    if name == "echo":
        return EchoBackend()
    if name == "auto":
        local_kw = {k: v for k, v in kw.items() if k in ("temperature", "max_tokens", "think")}
        local = OllamaBackend(model=local_model or "qwen3.5:4b", **({"url": url} if url else {}), **local_kw)
        if not allow_cloud:
            return local
        cloud_kw = {k: v for k, v in kw.items() if k == "effort"}
        try:
            cloud = GPTBackend(model=model or GPT_DEFAULT_MODEL, allow_cloud=True, **cloud_kw)
        except LLMError:
            return local  # no key or no SDK: local only (the CLI says so)
        return FallbackBackend([cloud, local])
    if name == "gpt":
        kw = {k: v for k, v in kw.items() if k in ("effort", "max_tokens", "timeout")}
        return GPTBackend(model=model or GPT_DEFAULT_MODEL, allow_cloud=allow_cloud, **kw)
    if name == "claude":
        kw = {k: v for k, v in kw.items() if k in ("effort",)}
        return ClaudeBackend(model=model or CLAUDE_DEFAULT_MODEL, allow_cloud=allow_cloud, **kw)
    cls = BACKENDS.get(name)
    if cls is None:
        raise ValueError(f"unknown backend {name!r}; choose from {', '.join(BACKENDS)}")
    if name != "ollama":
        kw.pop("think", None)
    kw.pop("effort", None)
    args = {"allow_cloud": allow_cloud, **kw}
    if model:
        args["model"] = model
    if url:
        args["url"] = url
    return cls(**args)
