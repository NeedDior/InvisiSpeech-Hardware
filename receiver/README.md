# InvisiSpeech laptop receiver (v0.1)

Receives the audio stream from firmware v0.2 over encrypted BLE, rebuilds it with the shared reference decoder [`protocol/packet_v2.py`](../protocol/packet_v2.py), accounts for every lost sample, saves WAV files with a JSON sidecar, and transcribes them offline with Whisper.

This is new code. No file from the original repository is copied or modified (the repository licence is CC BY-NC-ND 4.0). Licence for this folder: to be decided by the project director.

**Not yet tested on hardware.** Everything below the BLE calls is tested against a simulated device, including packets produced by the firmware's own C++ streaming core. Pairing and throughput on real laptops still need a bench run.

```
device (firmware v0.2) --BLE notify, LESC passkey--> link.py --> session.py (packet_v2.StreamAssembler) --> WAV + JSON + packet log
                                                                                                          \--> transcribe.py (Whisper, offline)
```

## Install

Python 3.10 or newer.

```bash
cd receiver
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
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

`record` refuses to stream from firmware built with a weaker security mode than LESC passkey. `--allow-security just-works` or `--allow-security open` overrides this for bench debugging only. Never record real speech that way.

If the link drops, `record` reconnects up to 5 times. The firmware starts a new stream on each reconnect, so each one becomes its own segment and its own WAV (`<name>_seg0.wav`, `<name>_seg1.wav` and so on).

## Without hardware

```bash
python -m invisirx simulate some_speech.wav --transcribe --model tiny.en
python -m invisirx simulate some_speech.wav --speed 20 --device-loss 0.03 --burst 3 --host-loss 0.02 \
    --fail-first --disconnect-after 40
```

`simulate` runs the same code as `record` against `simdevice.SimulatedDevice`. That device enforces passkey pairing (it "prints" the passkey to a simulated serial log), checks bonds, paces packets in real time or faster, and injects faults:

- device-side drops, in bursts, which make the next packet carry `GAP`;
- laptop-side drops, which show up only as a `seq` jump;
- a failed first packet, which loses `STREAM_START` (review finding 1 on PR 2);
- disconnects and small MTUs.

## What gets saved

Per segment, `<name>.wav` holds mono 16-bit audio at 8 kHz, with lost spans filled with zeros. `<name>.json` holds:

| Field | Meaning |
| --- | --- |
| `device_info`, `device_info_end` | The info characteristic at the start and the end: firmware version, security mode, gain, MTU, device counters |
| `stats` | Packets, `seq_gaps` (missing packets), `lost_samples`, `device_gap_flags` (loss on the device), clipped packets, `loss_ratio` |
| `lost_spans` | Start sample and length of every span filled with zeros |
| `segment_reason`, `samples_missing_before_first_packet` | Why the segment started, and whether its first packet was lost |
| `timing` | Packet arrival time minus audio time (BLE latency jitter), and the arrival rate against 8 kHz in ppm |
| `device_vs_host` | Packets the device says it sent against packets that arrived, which shows losses in the laptop's Bluetooth stack |
| `transcript` | Whisper text, model, and `reliable: false` when more than 5% of samples were lost |

`<name>.packets.bin` is the raw notification log with arrival times (magic `IVSPKT01`, then per packet an f64 time, a u16 length and the bytes). A recording can always be decoded again with a newer decoder. Turn it off with `--no-raw`.

## How loss is handled

Each packet carries its own ADPCM state, so a lost packet costs only its own 50 ms. Everything after it decodes exactly. Reassembly is `packet_v2.StreamAssembler`. `session.Recorder` adds one assembler per segment and three guards for decoder bugs found in the PR 2 review:

1. A stream that restarts without a visible `STREAM_START` becomes a new segment. A plain `StreamAssembler` would drop all of it as out of order.
2. A forward jump of more than 30 s starts a new segment instead of allocating silence. A corrupt `sample_index` could otherwise ask for gigabytes.
3. The info characteristic is parsed if it is 28 bytes or longer, as the spec's versioning rule requires.

Remove the guards once PR 2's decoder is fixed. The tests will show whether they are still needed.

## Privacy

Recordings are speech, which is personal data. Everything runs locally: BLE to the laptop, files on the local disk, and Whisper on the CPU. Nothing is uploaded. WAV files are not encrypted on disk, so keep `recordings/` on an encrypted drive, out of synced folders, and out of git. `.gitignore` already excludes it. Record other people only with their informed consent.

## Tests

```bash
python -m pytest -q tests
```

| Test file | Covers |
| --- | --- |
| `test_session.py` | Bit-exact reassembly, lost spans, device `GAP`, restart without `STREAM_START`, a late packet, a huge jump, 500 garbage packets, MTU 23 to 517, info with trailing bytes, WAV and JSON output, packet log replay |
| `test_sim_e2e.py` | Refusal before pairing, wrong passkey, bond reuse, the security policy for each mode, a clean bit-exact recording, faults plus a reconnect with exact loss accounting, and the BleakLink wiring (UUIDs, mapping of authentication errors) on a fake bleak client |
| `test_firmware_core.py` | Builds PR 2's `stream_harness` and checks that the receiver decodes the firmware's real C++ output bit-exact, with and without 10% laptop-side loss. Skipped without a C++ compiler. |
| `test_transcribe.py` | Resampling. With `INVISIRX_TEST_SPEECH`, `INVISIRX_TEST_TEXT` and a model downloaded, it also checks speech through the simulated link into Whisper. |

## Next steps

- Bench run on a real XIAO: pairing on each OS, loss and latency, and checking the `timing` fields.
- Prompted data collection: show a sentence, record a take, and save the prompt with it. This gives the paired data the paper's residual mapper needs.
- Live mode: voice-activity segmentation and transcription while streaming, then the LLM and TTS stages.
