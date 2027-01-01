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


def _transcribe_into(wavs: list[Path], model: str, models_dir: str | None, confidence: bool = True,
                     beams: int = 1) -> None:
    folder = Path(models_dir) if models_dir else None
    # One engine per run, imported only when used: both bring their own copy of the ONNX runtime library.
    if confidence:
        from .whisper_scored import ScoredWhisper

        tr = ScoredWhisper(model, folder, beams=beams)
    else:
        from .transcribe import WhisperTranscriber

        tr = WhisperTranscriber(model, folder)
    for w in wavs:
        pcm, rate = read_wav(w)
        scored = tr.transcribe_scored(pcm, rate) if confidence else None
        text = scored.text if scored else tr.transcribe(pcm, rate)
        side = w.with_suffix(".json")
        meta = json.loads(side.read_text()) if side.exists() else {}
        loss = meta.get("loss_ratio", 0.0)  # includes samples lost before the first packet that arrived
        meta["transcript"] = {"model": model, "model_sha256": tr.model_sha256, "text": text,
                              "engine": tr.engine, "loss_ratio": loss,
                              "reliable": loss <= UNRELIABLE_LOSS, "unreliable_above_loss": UNRELIABLE_LOSS}
        if scored and scored.confidence is not None:
            meta["transcript"].update(confidence=round(scored.confidence, 4), confidence_tokens=scored.tokens)
            if scored.others:
                meta["transcript"]["others"] = list(scored.others)
        side.write_text(json.dumps(meta, indent=2))
        warn = f"  (WARNING: {100 * loss:.1f}% of samples lost)" if loss > UNRELIABLE_LOSS else ""
        sure = f"  [confidence {scored.confidence:.2f}]" if scored and scored.confidence is not None else ""
        print(f"{w.name}: {text}{sure}{warn}")


def _stop_on_ctrl_c(stop: asyncio.Event) -> None:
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


async def _run_record(link, a, until=None, extra_meta=None) -> int:
    stop = asyncio.Event()
    _stop_on_ctrl_c(stop)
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
        _transcribe_into(res.wavs, a.model, a.models, not a.no_confidence, a.beams)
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


async def _wav_used_up(link) -> None:
    """The simulated stream ends with its WAV (after a reconnect the audio continues where it stopped)."""
    while True:
        await asyncio.sleep(0.1)
        t = link._task
        if t is not None and t.done() and link.is_connected:
            return


def _wav_at_8k(path: Path):
    import numpy as np
    from scipy import signal as sps

    pcm, rate = read_wav(path)
    if rate == SAMPLE_RATE_HZ:
        return pcm
    g = np.gcd(rate, SAMPLE_RATE_HZ)
    return np.clip(np.round(sps.resample_poly(pcm.astype(float), SAMPLE_RATE_HZ // g, rate // g)),
                   -32768, 32767).astype(np.int16)


def cmd_listen(a) -> int:
    """Hands-free: every question is found, transcribed and saved for `invisitalk follow`."""
    from .listen import ListenOptions, listen
    from .vad import EndpointSettings, SileroVad
    from .whisper_scored import ScoredWhisper

    if a.simulate:
        from .simdevice import SimLink, SimulatedDevice

        link = SimLink(SimulatedDevice(audio8k=_wav_at_8k(Path(a.simulate)), speed=a.speed))
    else:
        address = _record_address(a)
        if address is None:
            print("No paired device saved. Run `python -m invisirx pair` first, or pass --address "
                  "(or try it with --simulate some_speech.wav).", file=sys.stderr)
            return 4
        link = BleakLink(address)
    try:
        opts = ListenOptions(out_dir=Path(a.out), min_security=SEC_BY_NAME[a.allow_security],
                             reconnect=not a.no_reconnect,
                             endpoint=EndpointSettings(threshold=a.threshold, end_silence_s=a.end_pause),
                             start_phrase=a.start_phrase)
        models = Path(a.models) if a.models else None
        vad, whisper = SileroVad(models), ScoredWhisper(a.model, models, beams=a.beams)
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2

    async def run():
        stop = asyncio.Event()
        _stop_on_ctrl_c(stop)
        try:
            await listen(link, vad, whisper, opts, stop=stop, until=_wav_used_up(link) if a.simulate else None,
                         extra_meta={"simulated": {"source_wav": a.simulate}} if a.simulate else None)
            return 0
        except SecurityPolicyError as e:
            print(f"Refusing to listen: {e}", file=sys.stderr)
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
    try:
        return asyncio.run(run())
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("Interrupted. Questions already transcribed are saved.", file=sys.stderr)
        return 130


def cmd_simulate(a) -> int:
    """Run the full receive path against a simulated device fed from a WAV file."""
    from .simdevice import Faults, SimLink, SimulatedDevice

    pcm = _wav_at_8k(Path(a.wav))
    faults = Faults(device_drop_prob=a.device_loss, device_burst_len=a.burst, host_drop_prob=a.host_loss,
                    fail_first_packet=a.fail_first, legacy_start_flag=a.legacy_start_flag,
                    disconnect_after_packets=a.disconnect_after, seed=a.seed)
    dev = SimulatedDevice(audio8k=pcm, security_mode=SEC_BY_NAME[a.device_security], att_mtu=a.mtu,
                          speed=a.speed, faults=faults)
    link = SimLink(dev)

    async def run():
        meta = {"simulated": {"source_wav": str(a.wav), "faults": faults.__dict__, "mtu": a.mtu,
                              "device_security": a.device_security}}
        return await _run_record(link, a, until=_wav_used_up(link), extra_meta=meta)
    try:
        rc = asyncio.run(run())
    except (KeyboardInterrupt, asyncio.CancelledError):
        rc = 130
    if dev.serial_log:
        print("Simulated device serial:", *dev.serial_log, sep="\n  ")
    return rc


def cmd_transcribe(a) -> int:
    _transcribe_into([Path(w) for w in a.wavs], a.model, a.models, not a.no_confidence, a.beams)
    return 0


def cmd_replay(a) -> int:
    rec = replay_raw_log(Path(a.log))
    print(rec.status_line())
    for w in rec.save(Path(a.out), Path(a.log).name.replace(".packets.bin", "") + "_replay",
                      extra={"replayed_from": a.log}):
        print(f"Saved {w}")
    return 0


def _collect_link(a):
    """The real paired device, or a simulated one with matching speech per prompt."""
    if not a.simulate:
        address = _record_address(a)
        if address is None:
            return None, None
        return BleakLink(address), None
    import numpy as np

    from .simdevice import SimLink, SimulatedDevice

    dev = SimulatedDevice(audio8k=np.zeros(8000, np.int16), speed=a.sim_speed)
    if a.simulate == "tts":
        from .simspeech import tts_source
        from .transcribe import DEFAULT_MODELS

        speak = tts_source(Path(a.models) if a.models else DEFAULT_MODELS)

        def before(p):
            dev.audio8k, dev.cursor = speak(p.text), 0
    else:
        pcm, _ = read_wav(Path(a.simulate))
        dev.audio8k, dev.loop = pcm, True
        before = None
    return SimLink(dev), before


def cmd_collect(a) -> int:
    from .collect import CollectOptions, CollectSession
    from .prompts import builtin_sets, load_sets

    names = a.sets or ([] if a.passage else ["commands", "math", "english", "sentences", "passages"])
    prompts = load_sets(names, a.passage, a.chunk_words)
    if not prompts:
        print("No prompts.", file=sys.stderr)
        return 1
    files = [builtin_sets().get(n, Path(n)) for n in names] + [Path(p) for p in a.passage or []]
    opts = CollectOptions(root=Path(a.data), mode=a.mode, speaker=a.speaker, placement=a.placement, notes=a.notes,
                          repeats=a.repeats, order=a.order, seed=a.seed, limit=a.limit,
                          auto_s_per_word=a.auto, rest_s=0 if a.no_rest else a.rest,
                          min_security=SEC_BY_NAME[a.allow_security], keep_raw=not a.no_raw,
                          simulated=bool(a.simulate))
    link, before = _collect_link(a)
    if link is None:
        print("No paired device saved. Run `python -m invisirx pair` first, or pass --address "
              "(or try it with --simulate tts).", file=sys.stderr)
        return 4

    async def run():
        try:
            await CollectSession(link, prompts, opts, before_take=before, prompt_files=files).run()
            return 0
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
    try:
        return asyncio.run(run())
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("\nInterrupted. Every finished take is already saved in the manifest.", file=sys.stderr)
        return 130


def cmd_dataset(a) -> int:
    from . import dataset as dsm

    ds = dsm.load(Path(a.data))
    if a.action == "stats":
        print(dsm.format_stats(dsm.stats(ds)))
        return 0
    if a.action == "reject":
        for tid in a.take_ids:
            if tid not in ds.takes:
                print(f"unknown take {tid}", file=sys.stderr)
                return 1
            dsm.set_status(ds.root, tid, "rejected", [f"rejected_later: {a.reason}"])
            print(f"Rejected {tid}")
        return 0
    modes = tuple(a.modes.split(",")) if a.modes else None
    if a.action == "export":
        info = dsm.export(ds, Path(a.out), rate=a.rate, modes=modes, include_simulated=a.include_simulated)
        print(json.dumps(info, indent=2))
        return 0
    if a.action == "eval":
        from .transcribe import WhisperTranscriber

        tr = WhisperTranscriber(a.model, Path(a.models) if a.models else None)
        res = dsm.evaluate(ds, tr.transcribe, split=None if a.split == "all" else a.split, modes=modes,
                           include_simulated=a.include_simulated, limit=a.limit)
        res["model"], res["model_sha256"] = a.model, tr.model_sha256
        print(f"Whisper {a.model} on {res['takes']} accepted takes, split {res['split']}:")
        print(f"{'mode':8} {'set':14} {'takes':>6} {'WER':>7} {'exact':>7}")
        for r in res["summary"]:
            print(f"{r['mode']:8} {r['set']:14} {r['takes']:6d} {100 * r['wer']:6.1f}% {100 * r['exact']:6.1f}%")
        if a.report:
            Path(a.report).write_text(json.dumps(res, indent=2))
            print(f"Per-take results: {a.report}")
        return 0
    return 1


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

    def no_confidence(s):
        s.add_argument("--no-confidence", action="store_true",
                       help="use the earlier Whisper engine, which does not say how sure it was")

    def beams(s):
        s.add_argument("--beams", type=int, default=5, metavar="N",
                       help="compare the N likeliest sentences instead of picking word by word (default: 5). "
                            "More accurate and slower; 1 turns it off")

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
        no_confidence(s)
        beams(s)

    s = sub.add_parser("record", help="record from the device to WAV (+ JSON sidecar)")
    s.add_argument("--address")
    rec_args(s)
    s.set_defaults(fn=cmd_record)

    s = sub.add_parser("listen", help="hands-free: find each question by itself, transcribe it and save it")
    s.add_argument("--address")
    s.add_argument("--out", default="recordings", help="output folder (default: recordings)")
    s.add_argument("--end-pause", type=float, default=1.5, metavar="S",
                   help="this much silence ends a question (default 1.5; longer allows longer thinking pauses)")
    s.add_argument("--threshold", type=float, default=0.5, metavar="P",
                   help="how sure the detector must be that it is speech, 0 to 1 (default 0.5; lower it if "
                        "questions are missed, raise it if noises set it off)")
    s.add_argument("--start-phrase", nargs="?", const="Hello computer", metavar="PHRASE",
                   help="only listen to questions that begin with this phrase (off unless given; without a "
                        "value: \"Hello computer\", the only one tested)")
    s.add_argument("--allow-security", choices=list(SEC_BY_NAME), default="lesc-passkey",
                   help="weakest device security mode to accept (default: lesc-passkey)")
    s.add_argument("--no-reconnect", action="store_true", help="stop when the link drops")
    s.add_argument("--model", default="base.en", help="Whisper model (tiny.en, base.en, small.en)")
    beams(s)
    s.add_argument("--models", help="models folder (default: $INVISIRX_MODELS or receiver/models)")
    s.add_argument("--simulate", metavar="WAV", help="no hardware: a simulated device plays this file")
    s.add_argument("--speed", type=float, default=1.0, help="with --simulate: 1 = real time")
    s.set_defaults(fn=cmd_listen)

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

    s = sub.add_parser("collect", help="prompted, labelled recording sessions for training data")
    s.add_argument("--data", default="recordings/dataset", help="dataset folder (default: recordings/dataset)")
    s.add_argument("--sets", nargs="+", help="built-in set names (commands, math, english, sentences, passages) "
                   "or prompt files; default: all built-in sets")
    s.add_argument("--passage", nargs="+", help="your own text files, split into short chunks in reading order")
    s.add_argument("--chunk-words", type=int, help="target words per passage chunk (default 10)")
    s.add_argument("--mode", choices=["silent", "whisper", "voiced"], default="silent",
                   help="how you speak in this session (default: silent mouthing)")
    s.add_argument("--speaker", default="me", help="speaker label stored with each take")
    s.add_argument("--placement", help="where the sensor sits this session, e.g. 'chin left, medical tape'")
    s.add_argument("--notes", help="free-text session notes")
    s.add_argument("--repeats", type=int, default=1, help="accepted takes wanted per prompt and mode (default 1)")
    s.add_argument("--order", choices=["mixed", "file"], default="mixed")
    s.add_argument("--seed", type=int, help="shuffle seed (default: different each session)")
    s.add_argument("--limit", type=int, help="record at most this many prompts now (e.g. 50 for a short session)")
    s.add_argument("--auto", type=float, metavar="S_PER_WORD",
                   help="stop each take automatically after 1 s + S_PER_WORD per word (Enter still stops sooner)")
    s.add_argument("--rest", type=float, default=3.0, help="seconds of rest recorded at the start (default 3)")
    s.add_argument("--no-rest", action="store_true", help="skip the rest recording (disables the signal check)")
    s.add_argument("--address")
    s.add_argument("--allow-security", choices=list(SEC_BY_NAME), default="lesc-passkey")
    s.add_argument("--no-raw", action="store_true", help="do not keep raw packet logs")
    s.add_argument("--simulate", metavar="tts|WAV",
                   help="no hardware: 'tts' speaks each prompt with the offline voice, or a WAV is looped")
    s.add_argument("--sim-speed", type=float, default=1.0, help=argparse.SUPPRESS)
    s.add_argument("--models", help="models folder (default: $INVISIRX_MODELS or receiver/models)")
    s.set_defaults(fn=cmd_collect)

    s = sub.add_parser("dataset", help="progress, export for Whisper fine-tuning, baseline WER")
    dsub = s.add_subparsers(dest="action", required=True)
    for name, hlp in (("stats", "takes, minutes and prompts per mode and set"),
                      ("export", "write a Hugging Face audiofolder dataset (train/dev/test)"),
                      ("eval", "Whisper WER on accepted takes (default: test split)"),
                      ("reject", "mark takes as bad after the fact")):
        d = dsub.add_parser(name, help=hlp)
        d.add_argument("--data", default="recordings/dataset")
        if name in ("export", "eval"):
            d.add_argument("--modes", help="comma list, e.g. silent,whisper (default: all)")
            d.add_argument("--include-simulated", action="store_true")
        if name == "export":
            d.add_argument("--out", required=True, help="new, empty folder")
            d.add_argument("--rate", type=int, default=16000, help="sample rate of exported WAVs (default 16000)")
        if name == "eval":
            d.add_argument("--split", choices=["train", "dev", "test", "all"], default="test")
            d.add_argument("--model", default="base.en")
            d.add_argument("--models")
            d.add_argument("--limit", type=int)
            d.add_argument("--report", help="write per-take results as JSON here")
        if name == "reject":
            d.add_argument("take_ids", nargs="+")
            d.add_argument("--reason", default="marked bad by speaker")
    s.set_defaults(fn=cmd_dataset)

    s = sub.add_parser("transcribe", help="run Whisper on saved WAV files")
    s.add_argument("wavs", nargs="+")
    s.add_argument("--model", default="base.en")
    s.add_argument("--models")
    no_confidence(s)
    beams(s)
    s.set_defaults(fn=cmd_transcribe)

    s = sub.add_parser("replay", help="decode a saved .packets.bin log again")
    s.add_argument("log")
    s.add_argument("--out", default="recordings")
    s.set_defaults(fn=cmd_replay)

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    return a.fn(a)
