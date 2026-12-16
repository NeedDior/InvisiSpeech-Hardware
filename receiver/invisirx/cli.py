"""Command line: python -m invisirx <command> --help"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import signal
import sys
from pathlib import Path

from . import __version__
from .link import (AuthenticationRequired, BleakLink, LinkError, load_paired_device, pairing_help,
                   save_paired_device)
from .protocol import SAMPLE_RATE_HZ, SECURITY_NAMES, parse_info
from .record import RecordOptions, SecurityPolicyError, open_secure, record
from .session import read_wav, replay_raw_log

SEC_BY_NAME = {v: k for k, v in SECURITY_NAMES.items()}
# A transcript is flagged unreliable above this loss. In simulation (sim/ condition G), 5% loss on a
# framed stream raised sentence WER by several points; above that, errors grow quickly.
UNRELIABLE_LOSS = 0.05


def _opts(a) -> RecordOptions:
    return RecordOptions(out_dir=Path(a.out), stem=a.name, seconds=a.seconds,
                         min_security=SEC_BY_NAME[a.allow_security], reconnect=not a.no_reconnect,
                         keep_raw=not a.no_raw)


def _transcribe_into(wavs: list[Path], model: str, models_dir: str | None) -> None:
    from .transcribe import WhisperTranscriber

    tr = WhisperTranscriber(model, Path(models_dir) if models_dir else None)
    for w in wavs:
        pcm, rate = read_wav(w)
        text = tr.transcribe(pcm, rate)
        side = w.with_suffix(".json")
        meta = json.loads(side.read_text()) if side.exists() else {}
        loss = meta.get("loss_ratio", 0.0)  # includes samples lost before the first packet that arrived
        meta["transcript"] = {"model": model, "model_sha256": tr.model_sha256, "text": text,
                              "engine": "sherpa-onnx whisper", "loss_ratio": loss,
                              "reliable": loss <= UNRELIABLE_LOSS, "unreliable_above_loss": UNRELIABLE_LOSS}
        side.write_text(json.dumps(meta, indent=2))
        warn = f"  (WARNING: {100 * loss:.1f}% of samples lost)" if loss > UNRELIABLE_LOSS else ""
        print(f"{w.name}: {text}{warn}")


async def _run_record(link, a, until=None, extra_meta=None) -> int:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    main = asyncio.current_task()
    presses = 0

    def on_sigint():
        # First Ctrl-C: stop cleanly. Second: cancel whatever is hanging (files are still saved).
        nonlocal presses
        presses += 1
        if presses == 1:
            print("\nStopping (press Ctrl-C again to force).")
            stop.set()
        else:
            main.cancel()
    try:
        loop.add_signal_handler(signal.SIGINT, on_sigint)
    except (NotImplementedError, RuntimeError):
        pass  # Windows: Ctrl-C cancels the task; record() still saves in its finally block
    try:
        res = await record(link, _opts(a), stop=stop, until=until, extra_meta=extra_meta)
    except SecurityPolicyError as e:
        print(f"Refusing to record: {e}", file=sys.stderr)
        return 3
    except AuthenticationRequired as e:
        print(f"Not paired: {e}\n{pairing_help()}", file=sys.stderr)
        return 4
    except LinkError as e:
        print(f"BLE error: {e}", file=sys.stderr)
        return 2
    finally:
        try:
            await asyncio.wait_for(link.disconnect(), 5)
        except BaseException:  # noqa: BLE001
            pass
    if res.error is not None:
        print(f"Recording ended early: {res.error}", file=sys.stderr)
    if a.transcribe and res.wavs:
        _transcribe_into(res.wavs, a.model, a.models)
    return 0 if res.error is None else 2


def _record_address(a) -> str | None:
    """M4: connect only to the device this laptop paired with, unless --address says otherwise."""
    if a.address:
        return a.address
    saved = load_paired_device()
    if saved and saved.get("address"):
        print(f"Using paired device {saved.get('name') or ''} {saved['address']} (override with --address).")
        return saved["address"]
    return None


def cmd_scan(a) -> int:
    from .link import scan

    rows = asyncio.run(scan(a.timeout))
    if not rows:
        print("No InvisiSpeech device found.")
        return 1
    for addr, name, rssi in rows:
        print(f"{addr}  {name}  RSSI {rssi} dBm")
    return 0


def cmd_pair(a) -> int:
    async def run():
        link = BleakLink(a.address)
        try:
            await link.connect()
            try:
                raw = await link.read_info()  # already paired? (on macOS this read triggers pairing)
            except AuthenticationRequired:
                print("Connected. Type the 6-digit passkey from the device's USB serial monitor when asked.")
                await link.pair()
                raw = await link.read_info()
            info = parse_info(raw)
            path = save_paired_device(link.device_address, getattr(link._device, "name", None))
            print(f"Paired. Firmware {info.fw_version}, security {SECURITY_NAMES.get(info.security_mode)}.")
            print(f"Saved {link.device_address} as this laptop's device ({path}); `record` connects only to it.")
            return 0
        except AuthenticationRequired as e:
            print(f"{e}\n{pairing_help()}", file=sys.stderr)
            return 4
        except LinkError as e:
            print(f"BLE error: {e}", file=sys.stderr)
            return 2
        finally:
            await link.disconnect()
    return asyncio.run(run())


def cmd_info(a) -> int:
    async def run():
        link = BleakLink(a.address)
        try:
            info = await open_secure(link, RecordOptions(min_security=0, pair_if_needed=False), print)
            print(json.dumps(info.__dict__, indent=2))
            return 0
        except AuthenticationRequired as e:
            print(f"{e}", file=sys.stderr)
            return 4
        finally:
            await link.disconnect()
    return asyncio.run(run())


def cmd_record(a) -> int:
    address = _record_address(a)
    if address is None:
        print("No paired device saved. Run `python -m invisirx pair` first (it remembers the device), "
              "or pass --address.", file=sys.stderr)
        return 4
    try:
        return asyncio.run(_run_record(BleakLink(address), a))
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("Interrupted. Whatever arrived was saved (see above).", file=sys.stderr)
        return 130


def cmd_simulate(a) -> int:
    """Run the full receive path against a simulated device fed from a WAV file."""
    import numpy as np
    from scipy import signal as sps

    from .simdevice import Faults, SimLink, SimulatedDevice

    pcm, rate = read_wav(Path(a.wav))
    if rate != SAMPLE_RATE_HZ:
        g = np.gcd(rate, SAMPLE_RATE_HZ)
        pcm = np.clip(np.round(sps.resample_poly(pcm.astype(float), SAMPLE_RATE_HZ // g, rate // g)),
                      -32768, 32767).astype(np.int16)
    faults = Faults(device_drop_prob=a.device_loss, device_burst_len=a.burst, host_drop_prob=a.host_loss,
                    fail_first_packet=a.fail_first, legacy_start_flag=a.legacy_start_flag,
                    disconnect_after_packets=a.disconnect_after, seed=a.seed)
    dev = SimulatedDevice(audio8k=pcm, security_mode=SEC_BY_NAME[a.device_security], att_mtu=a.mtu,
                          speed=a.speed, faults=faults)
    link = SimLink(dev)

    async def run():
        async def until():
            # stream ends when the WAV is used up (after a reconnect the audio continues where it stopped)
            while True:
                await asyncio.sleep(0.1)
                t = link._task
                if t is not None and t.done() and link.is_connected:
                    return
        meta = {"simulated": {"source_wav": str(a.wav), "faults": faults.__dict__, "mtu": a.mtu,
                              "device_security": a.device_security}}
        return await _run_record(link, a, until=until(), extra_meta=meta)
    try:
        rc = asyncio.run(run())
    except (KeyboardInterrupt, asyncio.CancelledError):
        rc = 130
    if dev.serial_log:
        print("Simulated device serial:", *dev.serial_log, sep="\n  ")
    return rc


def cmd_transcribe(a) -> int:
    _transcribe_into([Path(w) for w in a.wavs], a.model, a.models)
    return 0


def cmd_replay(a) -> int:
    rec = replay_raw_log(Path(a.log))
    print(rec.status_line())
    for w in rec.save(Path(a.out), Path(a.log).name.replace(".packets.bin", "") + "_replay",
                      extra={"replayed_from": a.log}):
        print(f"Saved {w}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="invisirx", description=f"InvisiSpeech laptop receiver v{__version__}")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scan", help="list InvisiSpeech devices advertising nearby")
    s.add_argument("--timeout", type=float, default=8.0)
    s.set_defaults(fn=cmd_scan)

    for name, fn, hlp in (("pair", cmd_pair, "pair this laptop with the device (passkey entry)"),
                          ("info", cmd_info, "read the device's info characteristic")):
        s = sub.add_parser(name, help=hlp)
        s.add_argument("--address", help="device address (macOS: CoreBluetooth UUID); default: first found")
        s.set_defaults(fn=fn)

    def rec_args(s):
        s.add_argument("--out", default="recordings", help="output folder (default: recordings)")
        s.add_argument("--name", help="file name stem (default: rec_<UTC time>)")
        s.add_argument("--seconds", type=float, help="stop after this many seconds (default: Ctrl-C)")
        s.add_argument("--allow-security", choices=list(SEC_BY_NAME), default="lesc-passkey",
                       help="weakest device security mode to accept (default: lesc-passkey)")
        s.add_argument("--no-reconnect", action="store_true", help="stop instead of reconnecting")
        s.add_argument("--no-raw", action="store_true", help="do not save the raw packet log")
        s.add_argument("--transcribe", action="store_true", help="run Whisper on each saved WAV")
        s.add_argument("--model", default="base.en", help="Whisper model (tiny.en, base.en, small.en)")
        s.add_argument("--models", help="models folder (default: $INVISIRX_MODELS or receiver/models)")

    s = sub.add_parser("record", help="record from the device to WAV (+ JSON sidecar)")
    s.add_argument("--address")
    rec_args(s)
    s.set_defaults(fn=cmd_record)

    s = sub.add_parser("simulate", help="record from a simulated device fed by a WAV file (no hardware)")
    s.add_argument("wav")
    rec_args(s)
    s.add_argument("--device-security", choices=list(SEC_BY_NAME), default="lesc-passkey")
    s.add_argument("--mtu", type=int, default=247)
    s.add_argument("--speed", type=float, default=1.0, help="1 = real time")
    s.add_argument("--device-loss", type=float, default=0.0, help="device-side packet failure probability")
    s.add_argument("--burst", type=int, default=1, help="packets lost per device-side failure")
    s.add_argument("--host-loss", type=float, default=0.0, help="laptop-side drop probability")
    s.add_argument("--fail-first", action="store_true", help="first packet of each stream fails to send")
    s.add_argument("--legacy-start-flag", action="store_true",
                   help="behave like firmware before the fix: a failed first send loses STREAM_START")
    s.add_argument("--disconnect-after", type=int, help="drop the link once after this many packets")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_simulate)

    s = sub.add_parser("transcribe", help="run Whisper on saved WAV files")
    s.add_argument("wavs", nargs="+")
    s.add_argument("--model", default="base.en")
    s.add_argument("--models")
    s.set_defaults(fn=cmd_transcribe)

    s = sub.add_parser("replay", help="decode a saved .packets.bin log again")
    s.add_argument("log")
    s.add_argument("--out", default="recordings")
    s.set_defaults(fn=cmd_replay)

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    return a.fn(a)
