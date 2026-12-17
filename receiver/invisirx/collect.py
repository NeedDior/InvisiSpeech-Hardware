"""Prompted data collection: show a prompt, record one take from the sensor, label it, check it.

One BLE connection is kept for the whole session. Each take is its own stream:
the receiver subscribes when you press Enter and unsubscribes when you press it
again, and the firmware starts a fresh stream (seq 0, STREAM_START) on every
subscribe. So a take can never contain audio from the previous one, and a lost
packet can only damage the take it belongs to.

After each take the tool checks it and says what it found:

* packet loss above 5% (the level where simulated WER starts to suffer),
* a stream restart or a link drop in the middle of the take,
* shorter than 0.4 s, or hitting the maximum length,
* clipping (lower the gain),
* no more signal than at rest, measured against the rest recording made at
  the start of the session (sensor not touching, or nothing was mouthed).

A take with a problem is offered for a redo. Every take is still written to the
manifest with its status and reasons, so the decisions can be audited later
and nothing is deleted.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import random
import secrets
import sys
import threading
import time
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from . import dataset as dsm
from .link import LinkError
from .prompts import Prompt
from .protocol import SAMPLE_RATE_HZ, SECURITY_NAMES
from .record import RecordOptions, open_secure, software_metadata
from .session import Recorder

log = logging.getLogger(__name__)

REST_PROMPT = Prompt("rest", "rest", "rest", "")


@dataclass
class CollectOptions:
    root: Path = Path("recordings/dataset")
    mode: str = "silent"                 # silent (mouthed), whisper, voiced
    speaker: str = "me"
    placement: str | None = None         # free text: where the sensor sits, e.g. "chin left, tape"
    notes: str | None = None
    repeats: int = 1                     # accepted takes wanted per prompt and mode
    order: str = "mixed"                 # mixed (shuffled, passages kept in order) or file
    seed: int | None = None              # shuffle seed (default: new each session)
    limit: int | None = None             # at most this many prompts this session
    auto_s_per_word: float | None = None  # auto-stop after 1 s + this per word (Enter still stops early)
    lead_in_s: float = 0.3               # streaming starts this long before the "now" cue
    tail_s: float = 0.4                  # keep streaming this long after Enter, so the end is not cut
    min_take_s: float = 0.4
    max_take_s: float = 30.0
    max_loss: float = 0.05
    max_clip_ratio: float = 0.001
    min_snr_db: float = 3.0              # loudest part of the take over the rest level
    rest_s: float = 3.0                  # rest recording at the start; 0 = skip
    min_security: int = 2
    keep_raw: bool = True
    simulated: bool = False
    max_reconnects: int = 5


# ------------------------------------------------------------------- UI ----
class TerminalUI:
    """Line-based terminal UI: works the same on Windows, macOS and Linux, no extra packages.

    A daemon thread reads stdin lines into a queue. If a take ends for another reason
    (auto-stop, link drop) while nothing was typed, nothing is left waiting, and the
    thread never keeps the program from exiting.
    """

    def __init__(self, out=sys.stdout, stdin=None):
        self.out = out
        self.stdin = stdin or sys.stdin
        self._queue: asyncio.Queue | None = None
        self._bold = getattr(out, "isatty", lambda: False)()

    def show(self, text: str = "") -> None:
        print(text, file=self.out, flush=True)

    def big(self, text: str) -> None:
        line = "=" * min(78, max(20, len(text) + 4))
        b, e = ("\033[1m", "\033[0m") if self._bold else ("", "")
        self.show(f"\n{line}\n  {b}{text}{e}\n{line}")

    def _start_reader(self) -> None:
        loop = asyncio.get_running_loop()
        self._queue = asyncio.Queue()

        def reader():
            while True:
                line = self.stdin.readline()
                loop.call_soon_threadsafe(self._queue.put_nowait, line)
                if line == "":
                    return
        threading.Thread(target=reader, name="invisirx-stdin", daemon=True).start()

    async def ask(self, prompt: str) -> str:
        if prompt:
            self.show(prompt)
        if self._queue is None:
            self._start_reader()
        line = await self._queue.get()
        if line == "":  # end of input
            self._queue.put_nowait("")
            return "q"
        return line.strip().lower()


class ScriptedUI(TerminalUI):
    """For tests and demos: answers come from a list. An item (seconds, answer) waits first."""

    def __init__(self, answers: list, out=None):
        import io

        super().__init__(out or io.StringIO())
        self.answers = list(answers)

    async def ask(self, prompt: str) -> str:
        self.show(prompt)
        if not self.answers:
            return "q"
        a = self.answers.pop(0)
        if isinstance(a, tuple):
            await asyncio.sleep(a[0])
            a = a[1]
        return a


# --------------------------------------------------------------- checks ----
FRAME = int(0.02 * SAMPLE_RATE_HZ)


def level_db(pcm: np.ndarray, gaps: list[tuple[int, int]] | None = None) -> tuple[float, float]:
    """(median frame level, 95th percentile frame level) in dBFS over 20 ms frames, lost spans excluded."""
    x = np.asarray(pcm, dtype=np.float64) / 32768.0
    keep = np.ones(len(x), bool)
    for a, n in gaps or []:
        keep[a:a + n] = False
    n = len(x) // FRAME
    if n == 0:
        return -120.0, -120.0
    fr = x[:n * FRAME].reshape(n, FRAME)
    ok = keep[:n * FRAME].reshape(n, FRAME).all(axis=1)
    if not ok.any():
        return -120.0, -120.0
    rms = np.sqrt(np.mean(fr[ok] ** 2, axis=1)) + 1e-9
    db = 20 * np.log10(rms)
    return float(np.median(db)), float(np.percentile(db, 95))


@dataclass
class TakeResult:
    wav: Path | None
    duration_s: float = 0.0
    loss_ratio: float = 0.0
    clip_ratio: float = 0.0
    level_db: float = -120.0             # 95th percentile frame level
    floor_db: float = -120.0             # median frame level
    segments: int = 0
    link_dropped: bool = False
    hit_max: bool = False
    reasons: list[str] = field(default_factory=list)


def check_take(r: TakeResult, opts: CollectOptions, rest_db: float | None) -> list[str]:
    reasons = []
    if r.segments == 0 or r.wav is None:
        return ["no_audio: no packets arrived"]
    if r.link_dropped:
        reasons.append("link_dropped: the BLE link dropped during the take")
    if r.segments > 1:
        reasons.append(f"restart: the stream restarted inside the take ({r.segments} pieces)")
    if r.loss_ratio > opts.max_loss:
        reasons.append(f"loss: {100 * r.loss_ratio:.1f}% of samples lost (limit {100 * opts.max_loss:g}%)")
    if r.duration_s < opts.min_take_s:
        reasons.append(f"too_short: {r.duration_s:.2f} s")
    if r.hit_max:
        reasons.append(f"too_long: reached the {opts.max_take_s:g} s limit")
    if r.clip_ratio > opts.max_clip_ratio:
        reasons.append(f"clipping: {100 * r.clip_ratio:.2f}% of samples at full scale; lower the gain")
    if rest_db is not None and r.level_db - rest_db < opts.min_snr_db:
        reasons.append(f"no_signal: only {r.level_db - rest_db:.1f} dB above rest; check sensor contact")
    return reasons


# -------------------------------------------------------------- queueing ----
def plan(prompts: list[Prompt], ds: dsm.Dataset, opts: CollectOptions) -> list[Prompt]:
    """Prompts still needing takes in this mode. Passages stay whole and in reading order;
    everything else is shuffled (order=mixed). Prompts with fewer takes come first."""
    need = {p.id: opts.repeats - ds.accepted_count(p.id, opts.mode) for p in prompts}
    units: list[list[Prompt]] = []
    by_group: dict[str, list[Prompt]] = {}
    for p in prompts:
        if need[p.id] <= 0:
            continue
        if p.group:
            if p.group not in by_group:
                by_group[p.group] = []
                units.append(by_group[p.group])
            by_group[p.group].append(p)
        else:
            units.append([p])
    if opts.order == "mixed":
        random.Random(opts.seed).shuffle(units)
        units.sort(key=lambda u: -max(need[p.id] for p in u))  # stable: most-needed first, shuffled within
    out = [p for u in units for p in sorted(u, key=lambda p: p.position)]
    return out[:opts.limit] if opts.limit else out


# --------------------------------------------------------------- session ----
class CollectSession:
    def __init__(self, link, prompts: list[Prompt], opts: CollectOptions, ui: TerminalUI | None = None,
                 before_take: Callable[[Prompt], None] | None = None, prompt_files: list[Path] | None = None):
        self.link = link
        self.prompts = prompts
        self.opts = opts
        self.ui = ui or TerminalUI()
        self.before_take = before_take          # the simulator loads the matching audio here
        self.prompt_files = prompt_files or []
        # time plus a random suffix: two sessions started in the same second never share files
        self.session = time.strftime("%Y%m%d-%H%M%SZ", time.gmtime()) + "-" + secrets.token_hex(2)
        self.take_dir = Path(opts.root) / "takes" / self.session
        self.n = 0
        self.rest_db: float | None = None
        self.info = None
        self.disconnected = asyncio.Event()
        self.counts = {"accepted": 0, "rejected": 0, "skipped": 0}
        self.last_accepted: str | None = None

    # ---- link -------------------------------------------------------------
    async def connect(self) -> None:
        self.link.on_disconnect = self.disconnected.set
        ro = RecordOptions(min_security=self.opts.min_security)
        self.info = await open_secure(self.link, ro, self.ui.show)

    async def reconnect(self) -> bool:
        ro = RecordOptions(min_security=self.opts.min_security)
        for k, delay in enumerate((0.5, 1, 2, 4, 8)[:self.opts.max_reconnects]):
            try:
                self.ui.show(f"Reconnecting (attempt {k + 1})...")
                self.disconnected.clear()
                self.info = await open_secure(self.link, ro, self.ui.show)
                return True
            except Exception as e:  # noqa: BLE001 - retried, then the session ends cleanly
                log.warning("reconnect failed: %s", e)
                await asyncio.sleep(delay)
        return False

    # ---- one take ----------------------------------------------------------
    async def record_take(self, prompt: Prompt, stem: str) -> TakeResult:
        o = self.opts
        if self.before_take:
            self.before_take(prompt)
        rec = Recorder(raw_log=self.take_dir / f"{stem}.packets.bin" if o.keep_raw else None)
        dropped = hit_max = False
        try:
            rec.begin_stream()
            await self.link.start_audio(rec.feed)
            await asyncio.sleep(o.lead_in_s)
            if prompt is REST_PROMPT:
                limit = o.rest_s
                self.ui.show(f"  ● REC  rest: stay still for {o.rest_s:g} s")
            else:
                limit = 1.0 + o.auto_s_per_word * prompt.words if o.auto_s_per_word else o.max_take_s
                self.ui.show("  ● REC  mouth it now" + (f"  (stops in {limit:.1f} s, Enter = stop sooner)"
                                                         if o.auto_s_per_word else "  (Enter = stop)"))
            waits = {asyncio.ensure_future(self.disconnected.wait())}
            if prompt is not REST_PROMPT:
                waits.add(asyncio.ensure_future(self.ui.ask("")))
            done, pending = await asyncio.wait(waits, timeout=limit, return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()
            dropped = self.disconnected.is_set()
            hit_max = not done and not o.auto_s_per_word and prompt is not REST_PROMPT
            if not dropped:
                await asyncio.sleep(o.tail_s)
                await self.link.stop_audio()
        except LinkError as e:
            log.warning("take ended by link error: %s", e)
            dropped = True
        finally:
            rec.close()
        segs = [s for s in rec.segments() if len(s.audio)]
        meta = {"software": software_metadata(), "prompt": asdict(prompt), "mode": o.mode, "session": self.session}
        wavs = rec.save(self.take_dir, stem, device_info=self.info, extra=meta)
        r = TakeResult(wav=wavs[0] if len(wavs) == 1 else (wavs[0] if wavs else None), segments=len(segs),
                       link_dropped=dropped, hit_max=hit_max)
        if segs:
            audio = np.concatenate([s.audio for s in segs])
            gaps = segs[0].gaps if len(segs) == 1 else []
            r.duration_s = len(audio) / SAMPLE_RATE_HZ
            r.loss_ratio = sum(s.lost_samples for s in segs) / max(1, len(audio))
            r.clip_ratio = float(np.mean((audio == 32767) | (audio == -32768)))
            r.floor_db, r.level_db = level_db(audio, gaps)
        return r

    def _record(self, prompt: Prompt, stem: str, r: TakeResult, status: str, reasons: list[str]) -> str:
        take_id = f"{self.session}_{stem}"
        rel = r.wav.relative_to(self.opts.root).as_posix() if r.wav else None
        dsm.append(self.opts.root, {
            "event": "take", "take_id": take_id, "session": self.session, "prompt_id": prompt.id,
            "set": prompt.set, "kind": prompt.kind, "group": prompt.group, "position": prompt.position,
            "text": prompt.text, "mode": self.opts.mode, "speaker": self.opts.speaker, "wav": rel,
            "duration_s": round(r.duration_s, 3), "loss_ratio": r.loss_ratio, "clip_ratio": r.clip_ratio,
            "level_dbfs": round(r.level_db, 1),
            "snr_db": round(r.level_db - self.rest_db, 1) if self.rest_db is not None else None,
            "status": status, "reasons": reasons, "simulated": self.opts.simulated})
        if prompt is not REST_PROMPT:
            self.counts[status] += 1
        return take_id

    # ---- main loop ---------------------------------------------------------
    def _session_record(self, queue: list[Prompt]) -> dict:
        files = {}
        for p in self.prompt_files:
            files[str(p)] = hashlib.sha256(Path(p).read_bytes()).hexdigest()
        return {"event": "session", "session": self.session, "mode": self.opts.mode, "speaker": self.opts.speaker,
                "placement": self.opts.placement, "notes": self.opts.notes, "simulated": self.opts.simulated,
                "device_info": asdict(self.info) if is_dataclass(self.info) else None,
                "security": SECURITY_NAMES.get(getattr(self.info, "security_mode", -1)),
                "prompt_files_sha256": files, "planned_prompts": len(queue), "repeats": self.opts.repeats,
                "checks": {k: getattr(self.opts, k) for k in ("max_loss", "min_snr_db", "min_take_s", "max_take_s",
                                                              "max_clip_ratio", "lead_in_s", "tail_s")},
                "software": software_metadata()}

    def _progress(self, i: int, total: int, p: Prompt) -> str:
        where = f"  passage chunk {p.position}/{p.of}" if p.group else ""
        return (f"[{i}/{total}] {p.set} ({p.kind}){where}   mode: {self.opts.mode}   "
                f"this session: {self.counts['accepted']} kept, {self.counts['rejected']} redone/discarded")

    async def run(self) -> dict:
        ds = dsm.load(self.opts.root)
        queue = plan(self.prompts, ds, self.opts)
        if not queue:
            self.ui.show(f"Nothing left to record: every prompt already has {self.opts.repeats} accepted "
                         f"{self.opts.mode} take(s). Use --repeats to collect more.")
            return self.summary()
        await self.connect()
        self.take_dir.mkdir(parents=True, exist_ok=True)
        dsm.append(self.opts.root, self._session_record(queue))
        self.ui.show(f"Session {self.session}: {len(queue)} prompts to record, mode '{self.opts.mode}'.")
        self.ui.show("Mouth each prompt the way you will use it later. Answers: Enter = yes/next, "
                     "r = redo, x = discard, s = skip, b = reject the previous take, q = quit.")
        try:
            if self.opts.rest_s > 0 and not await self._rest():
                return self.summary()
            prev_chunk: Prompt | None = None
            i = 0
            while i < len(queue):
                p = queue[i]
                self.ui.show("\n" + self._progress(i + 1, len(queue), p))
                if p.group and prev_chunk and prev_chunk.group == p.group:
                    self.ui.show(f"  ...{prev_chunk.text}")
                self.ui.big(p.text)
                a = await self.ui.ask("Enter = start, s = skip, b = reject previous take, q = quit")
                if a == "q":
                    break
                if a == "s":
                    self.counts["skipped"] += 1
                    i += 1
                    continue
                if a == "b":
                    self._reject_previous(queue, i)
                    continue
                outcome = await self._take(p)
                if outcome == "quit":
                    break
                if outcome == "next":
                    prev_chunk = p
                    i += 1
        finally:
            try:
                await asyncio.wait_for(self.link.stop_audio(), 3)
            except BaseException:  # noqa: BLE001
                pass
        return self.summary()

    def _reject_previous(self, queue: list[Prompt], i: int) -> None:
        if not self.last_accepted:
            self.ui.show("No previous take to reject in this session.")
            return
        dsm.set_status(self.opts.root, self.last_accepted, "rejected", ["rejected_later: marked bad by speaker"])
        self.counts["accepted"] -= 1
        self.counts["rejected"] += 1
        tid = self.last_accepted
        prev = dsm.load(self.opts.root).takes[tid]
        p = next((q for q in self.prompts if q.id == prev["prompt_id"]), None)
        if p is not None:
            queue.insert(i, p)
        self.ui.show(f"Rejected {tid}; its prompt is next again.")
        self.last_accepted = None

    async def _rest(self) -> bool:
        self.ui.big("REST: keep still, mouth nothing")
        a = await self.ui.ask(f"Records {self.opts.rest_s:g} s of rest, to know the sensor's quiet level. "
                              "Enter = start, s = skip, q = quit")
        if a == "q":
            return False
        if a == "s":
            return True
        self.n += 1
        stem = f"{self.n:04d}_rest"
        r = await self.record_take(REST_PROMPT, stem)
        reasons = [x for x in check_take(r, self.opts, None) if not x.startswith("too_long")]
        if r.segments:
            self.rest_db = r.floor_db
            self.ui.show(f"  rest level {r.floor_db:.1f} dBFS (median), {r.level_db:.1f} dBFS (95th pct), "
                         f"loss {100 * r.loss_ratio:.1f}%")
        self._record(REST_PROMPT, stem, r, "accepted" if not reasons else "rejected", reasons)
        if r.link_dropped and not await self.reconnect():
            self.ui.show("Could not reconnect; ending the session.")
            return False
        return True

    async def _take(self, p: Prompt) -> str:
        """Record until the speaker keeps or skips it. Returns next, redo or quit."""
        self.n += 1
        stem = f"{self.n:04d}_{p.id.replace(':', '_')}"
        r = await self.record_take(p, stem)
        reasons = check_take(r, self.opts, self.rest_db)
        snr = f", {r.level_db - self.rest_db:+.1f} dB over rest" if self.rest_db is not None else ""
        self.ui.show(f"  {r.duration_s:.1f} s, loss {100 * r.loss_ratio:.1f}%, level {r.level_db:.1f} dBFS{snr}")
        if r.link_dropped:
            self._record(p, stem, r, "rejected", reasons)
            self.ui.show("  The link dropped; this take is discarded.")
            if not await self.reconnect():
                self.ui.show("Could not reconnect; ending the session.")
                return "quit"
            return "redo"
        if reasons:
            self.ui.show("  Problem: " + "; ".join(reasons))
            a = await self.ui.ask("Enter = redo, k = keep anyway, s = skip, q = quit")
            if a == "k":
                self.last_accepted = self._record(p, stem, r, "accepted", ["kept_despite: " + "; ".join(reasons)])
                return "next"
            self._record(p, stem, r, "rejected", reasons + ([] if a in ("s", "q") else ["redo"]))
            return {"s": "next", "q": "quit"}.get(a, "redo")
        a = await self.ui.ask("Enter = keep and next, r = redo, x = discard and next, q = keep and quit")
        if a == "r":
            self._record(p, stem, r, "rejected", ["redo: speaker asked for a redo"])
            return "redo"
        if a == "x":
            self._record(p, stem, r, "rejected", ["discarded: by speaker"])
            return "next"
        self.last_accepted = self._record(p, stem, r, "accepted", [])
        return "quit" if a == "q" else "next"

    def summary(self) -> dict:
        ds = dsm.load(self.opts.root)
        s = dsm.stats(ds)
        self.ui.show(f"\nSession {self.session}: {self.counts['accepted']} kept, {self.counts['rejected']} "
                     f"redone or discarded, {self.counts['skipped']} skipped.")
        self.ui.show(dsm.format_stats(s))
        return {"session": self.session, **self.counts, "dataset": s}
