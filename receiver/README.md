# InvisiSpeech laptop receiver (v0.1)

Receives the audio stream from firmware v0.2 over encrypted BLE, rebuilds it with the shared reference decoder [`protocol/packet_v2.py`](../protocol/packet_v2.py), accounts for every lost sample, saves WAV files with a JSON sidecar, and transcribes them offline with Whisper.

This is new code. No file from the original repository is copied or modified (the repository licence is CC BY-NC-ND 4.0). Licence for this folder: MIT (see `receiver/LICENSE`); the original repository files keep CC BY-NC-ND 4.0.

**Not yet tested on hardware.** Everything below the BLE calls is tested against a simulated device, including packets produced by the firmware's own C++ streaming core. Pairing and throughput on real laptops still need a bench run.

```
device (firmware v0.2) --BLE notify, LESC passkey--> link.py --> session.py (packet_v2.StreamAssembler) --> WAV + JSON + packet log
                                                                                                          \--> transcribe.py (Whisper, offline)
```

## Install

Python 3.12 or newer (tested on 3.13).

```bash
cd receiver
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt -c requirements-lock.txt   # the exact tested versions
./fetch_models.sh base.en                         # Whisper model, about 200 MB, SHA-256 checked
```

`fetch_models.sh` needs bash and curl. On Windows, run it from Git Bash, or download the same file from the [sherpa-onnx releases](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models) into `receiver/models/` and unpack it.

## Pair once

The default firmware only streams over a link that was paired with a passkey (LE Secure Connections with MITM protection). The device has no screen, so it prints a 6-digit passkey on its USB serial monitor (115200 baud), and you type that passkey on the laptop. The bond is stored on both sides, so later sessions need no cable and no prompt.

| OS | How |
| --- | --- |
| Windows | Settings > Bluetooth & devices > Add device > Bluetooth > InvisiSpeech-v02, then type the passkey. bleak cannot do passkey entry on Windows, so use Settings. |
| macOS | Just run `python -m invisirx record`. macOS asks for the code on first use. |
| Linux | `python -m invisirx pair` with a desktop Bluetooth agent running (GNOME and KDE show a passkey dialog). Or use `bluetoothctl`: `agent KeyboardOnly`, `default-agent`, `scan on`, `pair <address>`, type the passkey, then `trust <address>`. |

`pair` also remembers the device's address (in `~/.config/invisirx/paired_device.json`, or `%APPDATA%\invisirx` on Windows). `record` then connects only to that device, never to the first board that advertises the right name. Use `--address` to record from a different one. On macOS and Windows, run `python -m invisirx pair` once after pairing so the address is saved.

To pair another laptop, send `c` on the device's serial monitor to clear its bonds, and remove the device in the laptop's Bluetooth settings.

## Use

```bash
python -m invisirx scan                            # list devices advertising nearby
python -m invisirx info                            # firmware version, security mode, gain, counters
python -m invisirx record --seconds 30 --transcribe
python -m invisirx record --name p01_take03        # until Ctrl-C
python -m invisirx transcribe recordings/*.wav --model small.en
python -m invisirx replay recordings/p01_take03.packets.bin   # decode the raw packets again
```

Stopping is always safe. The raw packet log is written to disk as packets arrive (flushed every 0.5 s), and the WAV and JSON files are written however the recording ends: `--seconds`, Ctrl-C (on Windows too), a BLE error or a crash in the middle. Press Ctrl-C a second time to force a stop if the link hangs.

`record` refuses to stream from firmware built with a weaker security mode than LESC passkey. The firmware itself also refuses any link below LE Secure Connections with MITM. `--allow-security just-works` or `--allow-security open` overrides this for bench debugging only. Never record real speech that way.

If the link drops, `record` reconnects up to 5 times, retrying each one with backoff whatever the error. The firmware starts a new stream on each subscribe, and the receiver starts a new stream on its side at the same moment, so each one becomes its own WAV (`<name>_seg0.wav`, `<name>_seg1.wav` and so on). Two streams are never spliced together.

## Without hardware

```bash
python -m invisirx simulate some_speech.wav --transcribe --model tiny.en
python -m invisirx simulate some_speech.wav --speed 20 --device-loss 0.03 --burst 3 --host-loss 0.02 \
    --fail-first --disconnect-after 40
```

`simulate` runs the same code as `record` against `simdevice.SimulatedDevice`. That device enforces passkey pairing (it "prints" the passkey to a simulated serial log), checks bonds, paces packets in real time or faster, and injects faults:

- device-side drops, in bursts, which make the next packet carry `GAP`;
- laptop-side drops, which show up only as a `seq` jump;
- a failed first packet (fixed firmware keeps `STREAM_START` on the next packet; `--legacy-start-flag` reproduces the old firmware that lost it);
- disconnects, failing reconnects and small MTUs.

Like the firmware, the simulator restarts its info counters on every subscribe, and after a reconnect the audio continues where the last stream stopped.

## What gets saved

Per segment, `<name>.wav` holds mono 16-bit audio at 8 kHz, with lost spans filled with zeros. `<name>.json` holds:

| Field | Meaning |
| --- | --- |
| `device_info`, `device_info_end` | The info characteristic at the start and the end: firmware version, security mode, gain, MTU, device counters |
| `lost_samples`, `loss_ratio`, `lost_spans` | Samples filled with zeros in this WAV, including any before the first packet that arrived |
| `stream_stats` | The whole stream: packets, `seq_gaps`, `device_gap_flags` (loss on the device), clipped packets, duplicates, restarts, resyncs |
| `stream_index`, `segment_reason` | Which subscribe this came from, and why the segment started |
| `timing` | `arrival_jitter_s`: packet arrival time minus audio time, both counted from the first packet. This is BLE jitter, not end-to-end latency (there is no device timestamp). `arrival_rate_error_ppm`: arrival rate against 8 kHz |
| `device_vs_host` | Last stream only (the device resets its counters per stream): packets the device sent against packets that arrived, which shows losses in the laptop's Bluetooth stack |
| `software` | Receiver version and git commit (and whether it had uncommitted changes), bleak, numpy, scipy and sherpa-onnx versions |
| `transcript` | Whisper text, model, SHA-256 of the model files, and `reliable: false` when more than 5% of samples were lost |

`<name>.packets.bin` is the raw notification log with arrival times (magic `IVSPKT01`, then per record an f64 time, a u16 length and the bytes; a record of length 0 marks a subscribe). It is written while recording, a truncated last record is ignored on reading, and `replay` decodes it again with the current decoder. Turn it off with `--no-raw`.

## How loss is handled

Each packet carries its own ADPCM state, so a lost packet costs only its own 50 ms. Everything after it decodes exactly. Reassembly is `packet_v2.StreamAssembler` from PR 2, which now handles every case found in review: a restart whose `STREAM_START` was lost becomes a new segment, a corrupt huge `sample_index` is not filled, a lost first packet is counted, and info values with extra bytes are accepted. On top of that, `session.Recorder` starts a new assembler on every subscribe, so streams cannot be spliced even in corner cases. The 5% threshold for an unreliable transcript comes from the simulation, where 5% framed loss already cost several points of WER.

## Privacy

Recordings are speech, which is personal data. Everything runs locally: BLE to the laptop, files on the local disk, and Whisper on the CPU. Nothing is uploaded. WAV files are not encrypted on disk, so keep `recordings/` on an encrypted drive, out of synced folders, and out of git. `.gitignore` already excludes it. Record other people only with their informed consent.

## Tests

```bash
python -m pytest -q tests
```

| Test file | Covers |
| --- | --- |
| `test_session.py` | Bit-exact reassembly, lost spans, a lost first packet, device `GAP`, a short stream followed by one with a lost first packet (each subscribe is its own stream), a restart without resubscribe, duplicates, a huge jump, 500 garbage packets, MTU 23 to 517, info with trailing bytes, the on-disk packet log while recording, a truncated log, replay with subscribe boundaries |
| `test_sim_e2e.py` | Refusal before pairing, wrong passkey, bond reuse, the security policy for each mode, a clean bit-exact recording, faults plus a reconnect with exact loss accounting, device counters compared on the last stream only, the old firmware's lost start flag, a cancelled recording still saved (Ctrl-C on Windows), errors of any type during reconnect retried, an error mid-take still saved, pairing-error detection with real bleak exception types for BlueZ, WinRT and CoreBluetooth, BleakLink wiring on a fake bleak client, and `record` requiring the paired device |
| `test_firmware_core.py` | Builds PR 2's `stream_harness` and checks that the receiver decodes the firmware's real C++ output bit-exact, with and without 10% laptop-side loss. Skipped without a C++ compiler. |
| `test_transcribe.py` | Resampling. With `INVISIRX_TEST_SPEECH`, `INVISIRX_TEST_TEXT` and a model downloaded, it also checks speech through the simulated link into Whisper. |

## Next steps

- Bench run on a real XIAO: pairing on each OS, loss and jitter, and checking the `timing` fields.
- Prompted data collection: show a sentence, record a take, and save the prompt with it. This gives the paired data the paper's residual mapper needs.
- Live mode: voice-activity segmentation and transcription while streaming, then the LLM and TTS stages.
