"""The tests themselves. No web code here, so each one can be called from a unit test."""

from __future__ import annotations

import json
import os
import platform
import random
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import REPO, __version__, models
from invisirx.simdevice import decode_reference, encode_stream
from invisirx.transcribe import WhisperTranscriber
from invisitalk import qa_eval, speech
from invisitalk.llm import Backend, LLMError, make_backend
from invisitalk.mathsolve import solve_spoken
from invisitalk.metrics import normalize_for_wer, word_edit_distance
from invisitalk.pipeline import Responder
from invisitalk.textclean import clean_asr_text

PROMPTS = json.loads((Path(__file__).parent / "prompts.json").read_text(encoding="utf-8"))
WHISPERS = ("base.en", "small.en")
# "mic": the recording as the microphone gave it. "device": the same recording squeezed through the
# sensor board's real audio format (8 kHz, 4-bit ADPCM), to show what that format costs.
PATHS = ("mic", "device")
NOT_READ = "This one could not be read. Please record it again."
MAX_TAKE_S = 28.0  # Whisper reads at most 30 s at a time
GPT_MODELS = ("gpt-6.2-sol", "gpt-6-luna", "gpt-6.3-astra")
LOCAL_MODEL = "qwen3.5:4b"
OLLAMA = "http://127.0.0.1:11434"
EARBUD_LINES = ("Seventeen times twenty three is three hundred ninety one.",
                "You spell necessary: N-E-C-E-S-S-A-R-Y.",
                "Reluctant means not wanting to do something.")


# ------------------------------------------------------------------ audio ----
def resample(pcm: np.ndarray, rate: int, to: int) -> np.ndarray:
    from scipy import signal

    if rate == to:
        return np.asarray(pcm, dtype=np.int16)
    g = np.gcd(rate, to)
    y = signal.resample_poly(np.asarray(pcm, dtype=np.float64), to // g, rate // g)
    return np.clip(np.round(y), -32768, 32767).astype(np.int16)


def through_device_format(pcm: np.ndarray, rate: int) -> np.ndarray:
    """8 kHz int16 after the board's ADPCM encoder and the receiver's decoder."""
    return decode_reference(encode_stream(resample(pcm, rate, 8000)))


def levels(pcm: np.ndarray, rate: int) -> dict:
    """Loudness of the voice and of the room, from 30 ms frames (dB relative to full scale)."""
    x = np.asarray(pcm, dtype=np.float64) / 32768
    n = max(1, int(0.03 * rate))
    if len(x) < n:
        return {"seconds": round(len(x) / rate, 2), "voice_dbfs": -120.0, "room_dbfs": -120.0,
                "above_room_db": 0.0, "clipped": False}
    f = x[:len(x) // n * n].reshape(-1, n)
    db = 10 * np.log10(np.mean((f - f.mean(axis=1, keepdims=True)) ** 2, axis=1) + 1e-12)
    voice, room = float(np.percentile(db, 90)), float(np.percentile(db, 10))
    return {"seconds": round(len(x) / rate, 2), "voice_dbfs": round(voice, 1), "room_dbfs": round(room, 1),
            "above_room_db": round(voice - room, 1), "clipped": bool(np.mean(np.abs(x) > 0.999) > 0.001)}


def take_problem(lv: dict, style: str) -> str | None:
    if lv["seconds"] < 0.8:
        return "That was very short. Press the button, say the whole sentence, then press again."
    if style == "silent":
        return None
    if lv["voice_dbfs"] < -80:
        return "The microphone recorded nothing. Check that the right microphone is chosen above."
    if lv["clipped"]:
        return "Too loud for the microphone. Move back a little."
    if lv["above_room_db"] < 6:
        return "Your voice is hardly louder than the room. Move closer to the microphone."
    return None


# ---------------------------------------------------------------- scoring ----
def score_text(ref: str, hyp: str) -> tuple[int, int]:
    """(word errors, words in the reference). "15%" and "17 × 23" count as spoken words."""
    hyp = re.sub(r"(?<=\d)\s*[x×*]\s*(?=\d)", " times ", hyp.replace("%", " percent "))
    hyp = re.sub(r"\bkm ?(?:/|p) ?h\b|\bkmh\b", "kilometers per hour", hyp, flags=re.I)
    hyp = re.sub(r"\bkm\b", "kilometers", hyp, flags=re.I)
    hyp = re.sub(r"metres?\b", lambda m: "meters" if m.group().endswith("s") else "meter", hyp)
    hyp = re.sub(r"\$\s?(\d+)", r"\1 dollars", hyp)
    r, h = normalize_for_wer(ref), normalize_for_wer(hyp)
    return word_edit_distance(r, h), len(r)


def summarize_takes(takes: list[dict], seed: int = 0) -> list[dict]:
    """One row per voice style, model and audio path, with a 95% bootstrap interval over takes.

    Uses the last good take of each sentence, so a repeated sentence is not counted twice.
    """
    last = {}
    for t in takes:
        if t.get("reads") and not t.get("problem"):
            last[(t["style"], t["prompt"])] = t
    rows = []
    for style in ("voiced", "whisper"):
        for group in ("all", "short", "long"):
            sel = [t for (s, p), t in last.items() if s == style and
                   (group == "all" or (PROMPTS["prompts"][p]["kind"] == "long") == (group == "long"))]
            if not sel or (style == "voiced" and group != "all"):
                continue
            for model in WHISPERS:
                for path in PATHS:
                    e = np.array([[t["reads"][f"{model}/{path}"]["errors"], t["words"]] for t in sel])
                    rng = random.Random(seed)
                    boots = sorted(_ratio(e[[rng.randrange(len(e)) for _ in e]]) for _ in range(1000))
                    rows.append({"style": style, "group": group, "model": model, "path": path, "takes": len(sel),
                                 "words": int(e[:, 1].sum()), "wer": round(_ratio(e), 4),
                                 "low": round(boots[25], 4), "high": round(boots[974], 4),
                                 "perfect": int(np.sum(e[:, 0] == 0))})
    return rows


def _ratio(e: np.ndarray) -> float:
    return float(e[:, 0].sum() / max(e[:, 1].sum(), 1))


# --------------------------------------------------------------------- LLM ----
class NoLLM(Backend):
    """Used until a key or a local model is set up: plain arithmetic still works without any AI."""
    name, model, leaves_laptop = "none", "none", False

    def chat(self, system, messages):
        raise LLMError("No AI model is set up yet (step 3). Plain arithmetic works without one.")


def ollama_models() -> list[str] | None:
    """Installed local models, or None when Ollama is not running."""
    try:
        with urllib.request.urlopen(f"{OLLAMA}/api/tags", timeout=2) as r:
            return [m["name"] for m in json.load(r).get("models", [])]
    except (OSError, ValueError):
        return None


# -------------------------------------------------------------------- jobs ----
class Job:
    def __init__(self, kind: str):
        self.id, self.kind = uuid.uuid4().hex[:12], kind
        self.state, self.note, self.fraction, self.result, self.error = "running", "", None, None, None

    def view(self) -> dict:
        return {k: getattr(self, k) for k in ("id", "kind", "state", "note", "fraction", "result", "error")}


class Lab:
    def __init__(self, data: Path, models_root: Path):
        self.data, self.models_root = Path(data), Path(models_root)
        self.data.mkdir(parents=True, exist_ok=True)
        self.file = self.data / "results.json"
        self.lock = threading.RLock()
        self.jobs: dict[str, Job] = {}
        self._loaded: dict = {}
        self._heavy = threading.Lock()   # one CPU-hungry job at a time, so timings are fair
        self.cloud_ok = False
        self.results = {"version": __version__, "checks": {}, "takes": [], "asks": [], "earbuds": [], "scores": {}}
        if self.file.exists():
            try:
                self.results |= json.loads(self.file.read_text(encoding="utf-8"))
            except ValueError:
                self.file.replace(self.file.with_suffix(".damaged.json"))
        self.results["version"] = __version__
        for t in self.results["takes"]:
            if not t["reads"] and not t["problem"]:   # the program was closed before this one was read
                t["problem"] = NOT_READ

    def save(self) -> None:
        with self.lock:
            tmp = self.file.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.results, indent=1), encoding="utf-8")
            tmp.replace(self.file)

    def start(self, kind: str, fn, *args, heavy: bool = True) -> Job:
        job = Job(kind)
        self.jobs[job.id] = job

        def run():
            try:
                if heavy:
                    with self._heavy:
                        job.result = fn(job, *args)
                else:
                    job.result = fn(job, *args)
                job.state = "done"
            except Exception as e:
                job.error, job.state = f"{e}" or type(e).__name__, "failed"
            self.save()
        threading.Thread(target=run, daemon=True).start()
        return job

    # -------------------------------------------------------------- models
    def whisper(self, name: str, threads: int = 2) -> WhisperTranscriber:
        key = (name, threads)
        if key not in self._loaded:
            self._loaded[key] = WhisperTranscriber(name, models_dir=self.models_root, num_threads=threads)
        return self._loaded[key]

    def tts(self) -> speech.Tts:
        if "tts" not in self._loaded:
            self._loaded["tts"] = speech.Tts(models_dir=self.models_root)
        return self._loaded["tts"]

    def models_ready(self) -> bool:
        return all(models.installed(m, self.models_root) for m in models.MODELS)

    # ---------------------------------------------------- step 1: computer
    def job_prepare(self, job: Job) -> dict:
        names = {"voice": "the voice", "base.en": "the small speech reader", "small.en": "the better speech reader"}
        for m in models.MODELS:
            def progress(done, total, m=m):
                job.note = (f"Downloading {names[m]}: {done >> 20} of {total >> 20} MB" if total else
                            f"Unpacking {names[m]}, this can take a few minutes")
                job.fraction = done / total if total else None
            models.fetch(m, self.models_root, progress)
        job.fraction = None
        c = self.results["checks"]
        job.note = "Checking Bluetooth (8 seconds)"
        c["computer"] = {"system": f"{platform.system()} {platform.release()}", "machine": platform.machine(),
                         "processor": cpu_name(), "cores": os.cpu_count(), "python": platform.python_version()}
        c["bluetooth"] = bluetooth_check()
        job.note = "Looking for sound outputs"
        c["outputs"] = outputs()
        job.note = "Measuring speed"
        c["speed"] = self.speed()
        c["at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        return c

    def speed(self, repeats: int = 3) -> list[dict]:
        tts = self.tts()
        rows = []
        clips = {}
        for label, pid in (("short", "m1"), ("long", "l3")):
            text = PROMPTS["prompts"][pid]["text"]
            t0 = time.perf_counter()
            x = tts.synth(text)
            clips[label] = (np.clip(x * 32767, -32768, 32767).astype(np.int16), tts.sample_rate)
            rows.append({"what": "voice", "clip": label, "threads": 2, "audio_s": round(len(x) / tts.sample_rate, 2),
                         "seconds": round(time.perf_counter() - t0, 3)})
        for name in WHISPERS:
            for threads in (2, 4):
                if threads > (os.cpu_count() or 2):
                    continue
                w = self.whisper(name, threads)
                for label, (pcm, rate) in clips.items():
                    ts = []
                    for _ in range(repeats + 1):
                        t0 = time.perf_counter()
                        w.transcribe(pcm, rate)
                        ts.append(time.perf_counter() - t0)
                    rows.append({"what": name, "clip": label, "threads": threads,
                                 "audio_s": round(len(pcm) / rate, 2),
                                 "seconds": round(statistics.median(ts[1:]), 3)})  # first run warms up
                if threads != 2:
                    self._loaded.pop((name, threads), None)
        return rows

    # -------------------------------------------- step 2: reading my voice
    def add_take(self, prompt: str, style: str, pcm: np.ndarray, rate: int, mic: dict) -> dict:
        p = PROMPTS["prompts"][prompt]
        if prompt not in PROMPTS.get(style, ()):
            raise ValueError("unknown sentence")
        lv = levels(pcm, rate)
        if lv["seconds"] > MAX_TAKE_S + 1:
            raise ValueError("recording too long")
        take = {"id": uuid.uuid4().hex[:12], "prompt": prompt, "style": style, "words": score_text(p["text"], "")[1],
                **lv, "problem": take_problem(lv, style), "mic": mic, "reads": None}
        speech.write_wav(self.data / "recordings" / f"{style}-{prompt}-{take['id']}.wav",
                         np.asarray(pcm, dtype=np.float64) / 32768, rate)
        with self.lock:
            self.results["takes"].append(take)
        self.save()
        if take["problem"] is None:
            self.start("read", self._read, take, np.array(pcm), rate)
        return take

    def _read(self, job: Job, take: dict, pcm: np.ndarray, rate: int) -> dict:
        try:
            return self._read_all(take, pcm, rate)
        except Exception:
            take["problem"] = NOT_READ
            raise

    def _read_all(self, take: dict, pcm: np.ndarray, rate: int) -> dict:
        p = PROMPTS["prompts"][take["prompt"]]
        dev = through_device_format(pcm, rate)
        reads = {}
        for name in WHISPERS:
            for path in PATHS:
                text = self.whisper(name).transcribe(*((pcm, rate) if path == "mic" else (dev, 8000)))
                c = clean_asr_text(text)
                r = {"text": text, "ignored": c.action == "drop"}
                if take["style"] != "silent":
                    r["errors"] = score_text(p["text"], c.text)[0]  # after the responder's cleanup, as in real use
                if "math" in p and take["style"] != "silent":
                    s = solve_spoken(c.text)
                    r["math_ok"] = s is not None and abs(float(s.value) - p["math"]) < 1e-6
                reads[f"{name}/{path}"] = r
        with self.lock:
            take["reads"] = reads
        return {"take": take["id"]}

    def delete_recordings(self) -> int:
        files = list((self.data / "recordings").glob("*.wav"))
        for f in files:
            f.unlink()
        return len(files)

    # ------------------------------------------------ step 4: ask and hear
    def backend(self) -> Backend:
        have = ollama_models()
        local = bool(have) and any(m.split(":")[0] == LOCAL_MODEL.split(":")[0] for m in have)
        if self.cloud_ok and os.environ.get("OPENAI_API_KEY"):
            return make_backend("auto" if local else "gpt", allow_cloud=True)
        return make_backend("ollama", model=LOCAL_MODEL) if local else NoLLM()

    def player(self, device: int | None, allow_speakers: bool) -> speech.Player:
        name = speech.output_device_name(device)
        if speech.looks_like_loudspeaker(name) and not allow_speakers:
            raise RuntimeError(f"The sound would come out of \"{name}\", which looks like a loudspeaker. "
                               "Connect your earbuds and choose them, or tick the loudspeaker box.")
        return speech.SoundDevicePlayer(device)

    def job_ask(self, job: Job, pcm: np.ndarray, rate: int, device, volume: float, allow_speakers: bool) -> dict:
        player = self.player(device, allow_speakers)
        job.note = "Reading your question"
        w = self.whisper("small.en")
        self.tts()
        t0 = time.perf_counter()
        heard = w.transcribe(pcm, rate)
        asr = time.perf_counter() - t0
        job.note = f"I read: {heard or '(nothing)'}"
        r = Responder(self.backend(), self.tts(), player, volume=volume)
        turn = r.handle(heard, source="laptop-test")
        wait = asr + turn.timing_s["to_first_audio"] if "to_first_audio" in turn.timing_s else None
        # The question and answer are shown on the page only. The saved result has timings, not words.
        self.results["asks"].append({
            "seconds": levels(pcm, rate)["seconds"], "outcome": turn.outcome,
            "model": turn.llm.get("model") if turn.outcome == "answered" else None,
            "asr_s": round(asr, 2), "llm_s": round(turn.timing_s.get("llm", 0.0), 2),
            "wait_s": round(wait, 2) if wait else None, "rating": None})
        return {"index": len(self.results["asks"]) - 1, "heard": heard, "reply": turn.reply_spoken,
                "error": turn.error, "wait_s": round(wait, 2) if wait else None}

    def job_say(self, job: Job, line: int, device, volume: float, allow_speakers: bool) -> dict:
        player = self.player(device, allow_speakers)
        speech.speak(self.tts(), speech.text_for_speech(EARBUD_LINES[line]), player, volume)
        return {"line": line}

    # ------------------------------------------------ step 3: AI scores
    def job_score(self, job: Job, which: str) -> dict:
        if which in GPT_MODELS:
            if not self.cloud_ok:
                raise RuntimeError("Tick the box that allows sending the test questions to OpenAI first.")
            b = make_backend("gpt", model=which, allow_cloud=True)
        elif which == "local":
            b = make_backend("ollama", model=LOCAL_MODEL)
        else:
            raise ValueError("unknown model")
        job.note = "Waking the model up"
        b.chat("Reply with the word ready.", [{"role": "user", "content": "ready?"}])  # fails early; loads local model
        items = qa_eval.load()
        done = []

        def progress(row):
            done.append(row)
            if sum(r["outcome"] == "llm_error" for r in done) >= 5:
                raise RuntimeError(f"Stopped after 5 failed answers. Last problem: {row['error']}")
            job.fraction = len(done) / len(items)
            job.note = f"{len(done)} of {len(items)} questions, {sum(r['correct'] for r in done)} right"
        res = qa_eval.run(Responder(b), items, progress)
        self.results["scores"][b.model] = {
            "summary": res["summary"], "wrong": [{"id": r["id"], "reply": r["reply"][:160], "outcome": r["outcome"]}
                                                 for r in res["rows"] if not r["correct"]]}
        return {"model": b.model, "summary": res["summary"]}

    def job_pull(self, job: Job) -> dict:
        req = urllib.request.Request(f"{OLLAMA}/api/pull", json.dumps({"model": LOCAL_MODEL}).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            for ln in r:
                d = json.loads(ln)
                if d.get("error"):
                    raise RuntimeError(d["error"])
                job.note = f"Local model: {d.get('status', '')}"
                job.fraction = d["completed"] / d["total"] if d.get("total") and d.get("completed") else None
        return {"model": LOCAL_MODEL}


# ------------------------------------------------------------------ checks ----
def cpu_name() -> str:
    try:
        if sys.platform == "win32":
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                  timeout=5).stdout.strip()
        return next(ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name"))
    except Exception:
        return platform.processor() or "unknown"


def bluetooth_check() -> dict:
    env = {**os.environ, "PYTHONPATH": str(REPO / "laptop-tests")}
    try:
        p = subprocess.run([sys.executable, "-m", "labtest.btcheck"], capture_output=True, text=True, timeout=45,
                           env=env, cwd=REPO / "laptop-tests")
        r = json.loads(p.stdout.strip().splitlines()[-1])
    except (subprocess.TimeoutExpired, IndexError, ValueError):
        r = {"scan": False, "scan_error": "the check was stopped by the system; the terminal may need Bluetooth "
                                          "permission (macOS: System Settings, Privacy and Security, Bluetooth)"}
    r["verdict"] = bluetooth_verdict(r)
    return r


def bluetooth_verdict(r: dict) -> str:
    if r.get("adapter") is False:
        return "no"
    if not r.get("scan"):
        return "blocked"
    if r.get("low_energy") is False or r.get("central_role") is False or r.get("secure_connections") is False:
        return "no"
    # Seeing real devices proves the radio works. Nothing nearby may simply be a quiet room.
    return "yes" if r.get("devices_seen") else "unclear"


def outputs() -> list[dict]:
    try:
        return [{"index": i, "name": n, "default": d, "loudspeaker": speech.looks_like_loudspeaker(n)}
                for i, n, d in speech.list_output_devices()]
    except RuntimeError:
        return []


def rescan_outputs() -> list[dict]:
    """PortAudio lists devices once at start, so earbuds connected later need a restart of the library."""
    try:
        import sounddevice as sd

        sd._terminate()
        sd._initialize()
    except Exception:
        pass
    return outputs()
