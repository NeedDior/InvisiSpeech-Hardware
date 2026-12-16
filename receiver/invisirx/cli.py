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
from .link import AuthenticationRequired, BleakLink, LinkError, pairing_help
from .protocol import SAMPLE_RATE_HZ, SECURITY_NAMES, parse_info
from .record import RecordOptions, SecurityPolicyError, open_secure, record
from .session import read_wav, replay_raw_log

SEC_BY_NAME = {v: k for k, v in SECURITY_NAMES.items()}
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
        loss = (meta.get("stats") or {}).get("loss_ratio", 0.0)
        meta["transcript"] = {"model": model, "text": text, "engine": "sherpa-onnx whisper",
                              "reliable": loss <= UNRELIABLE_LOSS}
        side.write_text(json.dumps(meta, indent=2))
        warn = f"  (WARNING: {100 * loss:.1f}% of samples lost)" if loss > UNRELIABLE_LOSS else ""
        print(f"{w.name}: {text}{warn}")


async def _run_record(link, a, until=None, extra_meta=None) -> int:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    try:
        loop.add_signal_handler(signal.SIGINT, stop.set)
    except (NotImplementedError, RuntimeError):  # Windows: KeyboardInterrupt is handled below
        pass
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
        await link.disconnect()
    if a.transcribe and res.wavs:
        _transcribe_into(res.wavs, a.model, a.models)
    return 0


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
            print("Connected. Type the 6-digit passkey from the device's USB serial monitor when asked.")
            await link.pair()
            info = parse_info(await link.read_info())
            print(f"Paired. Firmware {info.fw_version}, security {SECURITY_NAMES.get(info.security_mode)}.")
            return 0
        except AuthenticationRequired as e:
            print(f"{e}\n{pairing_help()}", file=sys.stderr)
            return 4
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
    try:
        return asyncio.run(_run_record(BleakLink(a.address), a))
    except KeyboardInterrupt:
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
                    fail_first_packet=a.fail_first, disconnect_after_packets=a.disconnect_after, seed=a.seed)
    dev = SimulatedDevice(audio8k=pcm, security_mode=SEC_BY_NAME[a.device_security], att_mtu=a.mtu,
                          speed=a.speed, faults=faults)
    link = SimLink(dev)

    async def run():
        async def until():
            # stream ends when the WAV is used up (reconnects restart it; wait for the last one)
            while True:
                await asyncio.sleep(0.1)
                t = link._task
                if t is not None and t.done() and link.is_connected:
                    return
        meta = {"simulated": {"source_wav": str(a.wav), "faults": faults.__dict__, "mtu": a.mtu,
                              "device_security": a.device_security}}
        return await _run_record(link, a, until=until(), extra_meta=meta)
    rc = asyncio.run(run())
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
