"""Connect, check security, stream, survive disconnects, save. Works with any link (BLE or simulated)."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable

from .link import AuthenticationRequired, LinkError, pairing_help
from .protocol import SECURITY_NAMES, parse_info, pv
from .session import Recorder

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


async def record(link, opts: RecordOptions, stop: asyncio.Event | None = None,
                 until: Awaitable | None = None, say: Callable[[str], None] = print,
                 extra_meta: dict | None = None) -> RecordResult:
    """Record from `link` until `seconds` pass, `stop` is set, or `until` completes."""
    stop = stop or asyncio.Event()
    disconnected = asyncio.Event()
    link.on_disconnect = disconnected.set
    rec = Recorder(keep_raw=opts.keep_raw, max_fill_s=opts.max_fill_s)
    until_task = asyncio.ensure_future(until) if until is not None else None
    try:
        info0 = await open_secure(link, opts, say)
        await link.start_audio(rec.feed)
    except BaseException:
        if until_task is not None:
            until_task.cancel()
        raise
    say("Streaming. Press Ctrl-C to stop." if opts.seconds is None else f"Streaming for {opts.seconds:g} s.")

    t_start = time.monotonic()
    deadline = t_start + opts.seconds if opts.seconds else None
    reconnects = 0
    notes: list[str] = []
    last_status = t_start
    last_count, last_progress = 0, t_start
    idle_warned = False

    try:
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
                        await link.start_audio(rec.feed)  # firmware starts a new stream (STREAM_START)
                        ok = True
                        break
                    except (LinkError, OSError, asyncio.TimeoutError) as e:
                        log.warning("reconnect failed: %s", e)
                        await asyncio.sleep(delay)
                if not ok:
                    notes.append("reconnect failed")
                    say("Could not reconnect; stopping.")
                    break
                notes.append(f"reconnected at {time.monotonic() - t_start:.1f} s")
            now = time.monotonic()
            count = len(rec.raw) if opts.keep_raw else rec.totals()["packets"]
            if count != last_count:
                last_count, last_progress, idle_warned = count, now, False
            elif now - last_progress > opts.idle_timeout_s and not idle_warned:
                say(f"No audio packets for {opts.idle_timeout_s:g} s.")
                idle_warned = True
            if now - last_status >= opts.status_interval_s:
                say(rec.status_line())
                last_status = now
            await asyncio.sleep(0.05)
    finally:
        info1 = None
        if link.is_connected:
            try:
                await link.stop_audio()
                info1 = parse_info(await link.read_info())
            except Exception as e:  # noqa: BLE001 - best effort at shutdown
                log.debug("final info read failed: %s", e)
        if until_task is not None and not until_task.done():
            until_task.cancel()

    stem = opts.stem or time.strftime("rec_%Y%m%d-%H%M%SZ", time.gmtime())
    meta = {"device_info_end": _asdict(info1), "reconnects": reconnects, "notes": notes, **(extra_meta or {})}
    if info1 is not None:
        # Device counters cover the whole stream on the device; compare with what arrived here.
        meta["device_vs_host"] = {"device_packets_sent": info1.packets_sent,
                                  "device_packets_failed": info1.packets_failed,
                                  "host_packets_received": rec.totals()["packets"]}
    wavs = rec.save(opts.out_dir, stem, device_info=info0, extra=meta)
    say(rec.status_line())
    for w in wavs:
        say(f"Saved {w}")
    return RecordResult(wavs, rec, info0, info1, reconnects, notes)


def _asdict(x):
    from dataclasses import asdict, is_dataclass
    return asdict(x) if x is not None and is_dataclass(x) else None
