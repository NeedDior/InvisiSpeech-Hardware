"""Connect, check security, stream, survive disconnects, save. Works with any link (BLE or simulated).

Files are safe by construction: the raw packet log is written to disk as packets
arrive, and the WAV/JSON files are written in a `finally` block, so Ctrl-C
(including on Windows, where it cancels the task), a BLE error or any other
exception still leaves a complete recording of what arrived.
"""

from __future__ import annotations

import asyncio
import importlib.metadata as im
import logging
import subprocess
import time
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Awaitable, Callable

from . import __version__
from .link import AuthenticationRequired, LinkError, pairing_help
from .protocol import SECURITY_NAMES, parse_info, pv
from .session import Recorder, Stream

log = logging.getLogger(__name__)


class SecurityPolicyError(LinkError):
    pass


@dataclass
class RecordOptions:
    out_dir: Path = Path("recordings")
    stem: str | None = None              # file name stem; default rec_<UTC time>
    seconds: float | None = None         # stop after this much wall time (None = until stopped)
    min_security: int = 2                # 2 = LESC passkey only; 1 also accepts Just Works; 0 accepts open
    pair_if_needed: bool = True
    reconnect: bool = True
    max_reconnects: int = 5
    idle_timeout_s: float = 5.0          # warn when no packet arrives for this long
    status_interval_s: float = 2.0
    keep_raw: bool = True
    max_fill_s: float = 30.0


@dataclass
class RecordResult:
    wavs: list[Path]
    recorder: Recorder
    device_info_start: object | None
    device_info_end: object | None
    reconnects: int = 0
    notes: list[str] = field(default_factory=list)
    error: BaseException | None = None   # what ended the recording early, if anything


def software_metadata() -> dict:
    """What produced a recording: receiver version and commit, package versions."""
    here = Path(__file__).resolve().parent
    commit = dirty = None
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            commit = r.stdout.strip()
            st = subprocess.run(["git", "status", "--porcelain", "--", str(here.parent)], cwd=here,
                                capture_output=True, text=True, timeout=5)
            dirty = bool(st.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    pkgs = {}
    for name in ("bleak", "numpy", "scipy", "sherpa-onnx"):
        try:
            pkgs[name] = im.version(name)
        except im.PackageNotFoundError:
            pkgs[name] = None
    return {"receiver_version": __version__, "git_commit": commit, "git_dirty": dirty, "packages": pkgs}


async def open_secure(link, opts: RecordOptions, say: Callable[[str], None] = print):
    """Connect, pair if needed, read and check the info characteristic. Returns DeviceInfo."""
    await link.connect()
    try:
        raw = await link.read_info()
    except AuthenticationRequired:
        if not opts.pair_if_needed:
            raise AuthenticationRequired("device is not paired with this laptop.\n" + pairing_help())
        say("Device needs pairing. Type the 6-digit passkey shown on the device's USB serial monitor "
            "when your OS asks for it.")
        await link.pair()
        raw = await link.read_info()
    info = parse_info(raw)
    if info.format_version != pv.FORMAT_VERSION:
        raise LinkError(f"device speaks packet format {info.format_version}, this receiver needs "
                        f"{pv.FORMAT_VERSION}")
    mode = SECURITY_NAMES.get(info.security_mode, f"unknown({info.security_mode})")
    if info.security_mode < opts.min_security:
        raise SecurityPolicyError(
            f"device firmware is built with security mode '{mode}', weaker than required "
            f"'{SECURITY_NAMES[opts.min_security]}'. Rebuild with SECURITY_LESC_PASSKEY, or pass "
            f"--allow-security {mode} for a bench debug session (never record real speech that way).")
    say(f"Connected to {getattr(link, 'peer', 'device')}: firmware {info.fw_version}, security {mode}, "
        f"gain x{info.gain:g}, MTU {info.att_mtu}")
    return info


async def _subscribe(link, rec: Recorder) -> None:
    rec.begin_stream()  # the firmware starts a new stream (seq 0, STREAM_START) on every subscribe
    await link.start_audio(rec.feed)


async def record(link, opts: RecordOptions, stop: asyncio.Event | None = None,
                 until: Awaitable | None = None, say: Callable[[str], None] = print,
                 extra_meta: dict | None = None) -> RecordResult:
    """Record from `link` until `seconds` pass, `stop` is set, or `until` completes.

    Always saves what arrived, then re-raises a cancellation (Ctrl-C) or an error from the
    first connection (pairing, security policy). Errors after streaming started end the
    recording normally, with the error in the result and the JSON.
    """
    stop = stop or asyncio.Event()
    disconnected = asyncio.Event()
    link.on_disconnect = disconnected.set
    stem = opts.stem or time.strftime("rec_%Y%m%d-%H%M%SZ", time.gmtime())
    out_dir = Path(opts.out_dir)
    until_task = asyncio.ensure_future(until) if until is not None else None
    try:
        info0 = await open_secure(link, opts, say)
    except BaseException:
        if until_task is not None:
            until_task.cancel()
        raise
    rec = Recorder(raw_log=out_dir / f"{stem}.packets.bin" if opts.keep_raw else None, max_fill_s=opts.max_fill_s)
    meta = {"software": software_metadata(), **(extra_meta or {})}
    reconnects = 0
    notes: list[str] = []
    error: BaseException | None = None
    info1 = None
    wavs: list[Path] = []
    t_start = time.monotonic()

    def save(info_end=None) -> list[Path]:
        last = rec.streams[-1] if rec.streams else None

        def per_stream(st: Stream) -> dict:
            # The firmware clears its counters on every subscribe (streamer_start), so its final
            # counters describe the last stream only.
            if info_end is None or st is not last:
                return {}
            return {"device_vs_host": {"device_packets_sent": info_end.packets_sent,
                                       "device_packets_failed": info_end.packets_failed,
                                       "host_packets_received": st.asm.stats.packets,
                                       "note": "last stream only; the device resets its counters per stream"}}
        m = {**meta, "device_info_end": _asdict(info_end), "reconnects": reconnects, "notes": notes,
             "ended_by_error": repr(error) if error else None}
        return rec.save(out_dir, stem, device_info=info0, extra=m, per_stream_extra=per_stream)

    try:
        await _subscribe(link, rec)
        say("Streaming. Press Ctrl-C to stop." if opts.seconds is None else f"Streaming for {opts.seconds:g} s.")
        deadline = t_start + opts.seconds if opts.seconds else None
        last_status = t_start
        last_count, last_progress = 0, t_start
        idle_warned = False
        while not stop.is_set():
            if deadline and time.monotonic() >= deadline:
                break
            if until_task is not None and until_task.done():
                break
            if disconnected.is_set():
                disconnected.clear()
                if not opts.reconnect or reconnects >= opts.max_reconnects:
                    notes.append("stopped after disconnect")
                    say("Device disconnected; stopping.")
                    break
                reconnects += 1
                say(f"Device disconnected; reconnecting (attempt {reconnects}/{opts.max_reconnects}).")
                ok = False
                for delay in (0.5, 1, 2, 4):
                    try:
                        await open_secure(link, opts, say)
                        await _subscribe(link, rec)
                        ok = True
                        break
                    except Exception as e:  # noqa: BLE001 - any failure here is retried, then ends the take
                        log.warning("reconnect failed: %s", e)
                        notes.append(f"reconnect attempt failed: {type(e).__name__}: {e}")
                        await asyncio.sleep(delay)
                if not ok:
                    notes.append("reconnect failed")
                    say("Could not reconnect; stopping.")
                    break
                notes.append(f"reconnected at {time.monotonic() - t_start:.1f} s")
            now = time.monotonic()
            if rec.packets_seen != last_count:
                last_count, last_progress, idle_warned = rec.packets_seen, now, False
            elif now - last_progress > opts.idle_timeout_s and not idle_warned:
                say(f"No audio packets for {opts.idle_timeout_s:g} s.")
                idle_warned = True
            if now - last_status >= opts.status_interval_s:
                say(rec.status_line())
                last_status = now
            await asyncio.sleep(0.05)
    except Exception as e:  # noqa: BLE001 - keep the data, report the error
        error = e
        notes.append(f"stopped by error: {type(e).__name__}: {e}")
        say(f"Recording stopped by an error: {e}")
    finally:
        if until_task is not None and not until_task.done():
            until_task.cancel()
        # 1. Save first, synchronously: nothing below can lose the data.
        try:
            wavs = save()
        finally:
            rec.close()
        # 2. Best effort: stop the stream and read the device's counters, then add them to the JSON.
        try:
            if link.is_connected:
                await asyncio.wait_for(link.stop_audio(), 3)
                info1 = parse_info(await asyncio.wait_for(link.read_info(), 3))
                wavs = save(info1)
        except BaseException as e:  # noqa: BLE001 - includes a second cancellation
            log.debug("final info read skipped: %s", e)
        say(rec.status_line())
        for w in wavs:
            say(f"Saved {w}")
    return RecordResult(wavs, rec, info0, info1, reconnects, notes, error)


def _asdict(x):
    return asdict(x) if x is not None and is_dataclass(x) else None
