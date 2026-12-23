"""Serves the test page to this computer only.

Listens on 127.0.0.1. Every call needs a random token that only the page opened by this
program knows, and the Host header must be the loopback address, so other websites open in
the same browser cannot reach the recordings or the API key.
"""

from __future__ import annotations

import json
import os
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from . import engine, report

HERE = Path(__file__).parent
MAX_BODY = 20_000_000


class Handler(BaseHTTPRequestHandler):
    lab: engine.Lab
    token: str
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code: int, body: bytes, kind: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
                         "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj).encode(), "application/json")

    def _host_ok(self) -> bool:
        return self.headers.get("Host", "") == f"127.0.0.1:{self.server.server_address[1]}"

    def _token_ok(self) -> bool:
        return secrets.compare_digest(self.headers.get("X-Token", ""), self.token)

    def do_GET(self):
        u = urlparse(self.path)
        if not self._host_ok():
            return self._json({"error": "forbidden"}, 403)
        static = {"/": ("page.html", "text/html; charset=utf-8"), "/page.js": ("page.js", "text/javascript"),
                  "/worklet.js": ("worklet.js", "text/javascript"), "/page.css": ("page.css", "text/css")}
        if u.path in static:
            f, kind = static[u.path]
            return self._send(200, (HERE / f).read_bytes(), kind)
        if not self._token_ok():
            return self._json({"error": "forbidden"}, 403)
        lab = self.lab
        if u.path == "/api/state":
            return self._json({"results": lab.results, "prompts": engine.PROMPTS, "ready": lab.models_ready(),
                               "earbud_lines": engine.EARBUD_LINES, "gpt_models": engine.GPT_MODELS,
                               "key": bool(os.environ.get("OPENAI_API_KEY")), "cloud_ok": lab.cloud_ok,
                               "ollama": engine.ollama_models(), "local_model": engine.LOCAL_MODEL,
                               "folder": str(lab.data),
                               "jobs": [j.view() for j in lab.jobs.values() if j.state == "running"]})
        if u.path == "/api/job":
            job = lab.jobs.get(parse_qs(u.query).get("id", [""])[0])
            return self._json(job.view() if job else {"error": "unknown job"}, 200 if job else 404)
        if u.path == "/api/report":
            return self._json({"text": report.markdown(lab.results)})
        if u.path == "/api/outputs":
            if lab._heavy.acquire(blocking=False):  # never restart the sound library while something plays
                try:
                    return self._json({"outputs": engine.rescan_outputs()})
                finally:
                    lab._heavy.release()
            return self._json({"outputs": engine.outputs()})
        self._json({"error": "not found"}, 404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        if not self._host_ok() or not self._token_ok() or not 0 <= n <= MAX_BODY:
            self.close_connection = True
            return self._json({"error": "forbidden"}, 403)
        body = self.rfile.read(n)
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            self._json(self._post(u.path, q, body))
        except (ValueError, KeyError, IndexError, RuntimeError, TypeError) as e:
            self._json({"error": f"{e}"}, 400)

    def _post(self, path: str, q: dict, body: bytes) -> dict:
        lab = self.lab
        if path in ("/api/take", "/api/ask"):
            rate = int(q["rate"])
            if not 8000 <= rate <= 192000 or len(body) % 2:
                raise ValueError("bad audio")
            pcm = np.frombuffer(body, dtype="<i2")
            if path == "/api/take":
                mic = {k: q[k][:120] for k in ("name", "noise", "gain", "echo") if k in q} | {"rate": rate}
                return lab.add_take(q["prompt"], q["style"], pcm, rate, mic)
            if len(pcm) > engine.MAX_TAKE_S * rate + rate:
                raise ValueError("recording too long")
            return lab.start("ask", lab.job_ask, pcm.copy(), rate, *self._sound(q)).view()
        d = json.loads(body or b"{}")
        if path == "/api/prepare":
            return lab.start("prepare", lab.job_prepare).view()
        if path == "/api/say":
            return lab.start("say", lab.job_say, int(d["line"]), *self._sound(d)).view()
        if path == "/api/rate":
            if d["what"] == "ask":
                lab.results["asks"][int(d["index"])]["rating"] = str(d["rating"])[:40]
            else:
                lab.results["earbuds"].append({"line": int(d["line"]), "volume": float(d["volume"]),
                                               "rating": str(d["rating"])[:40]})
            lab.save()
            return {"ok": True}
        if path == "/api/key":
            # Kept in this program's memory only; gone when the window closes.
            key = str(d.get("key", "")).strip()
            if key:
                os.environ["OPENAI_API_KEY"] = key
            lab.cloud_ok = bool(d.get("allow"))
            return {"key": bool(os.environ.get("OPENAI_API_KEY")), "cloud_ok": lab.cloud_ok}
        if path == "/api/score":
            return lab.start("score", lab.job_score, str(d["model"])).view()
        if path == "/api/pull":
            return lab.start("pull", lab.job_pull, heavy=False).view()
        if path == "/api/delete-recordings":
            return {"deleted": lab.delete_recordings()}
        raise ValueError("not found")

    @staticmethod
    def _sound(d: dict) -> tuple:
        dev = d.get("device")
        return (int(dev) if dev not in (None, "", "default") else None, min(1.0, max(0.05, float(d.get("volume", 0.6)))),
                str(d.get("speakers", "")).lower() in ("1", "true"))


def serve(lab: engine.Lab, port: int = 0) -> tuple[ThreadingHTTPServer, str]:
    token = secrets.token_urlsafe(24)
    h = type("LabHandler", (Handler,), {"lab": lab, "token": token})
    srv = ThreadingHTTPServer(("127.0.0.1", port), h)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    # After '#', so the token is not sent in requests or kept in server logs.
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/#{token}"
