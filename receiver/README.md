# InvisiSpeech laptop receiver (v0.2)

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

Transcription uses `whisper_scored.py`, which runs the same Whisper files with onnxruntime because sherpa-onnx 1.13.8 returns no confidence for Whisper. `--no-confidence` goes back to the sherpa-onnx engine.

By default it compares the 5 likeliest sentences (beam search) instead of picking word by word, and saves the other readings as `others`, which the response stage can use (`--repair`). `--beams 1` turns this off: on 4 cores that saves about 2 s per question with `small.en`. What it gains: [`e2e/ACCURACY.md`](../e2e/ACCURACY.md).

Stopping is always safe. The raw packet log is written to disk as packets arrive (flushed every 0.5 s), and the WAV and JSON files are written however the recording ends: `--seconds`, Ctrl-C (on Windows too), a BLE error or a crash in the middle. Press Ctrl-C a second time to force a stop if the link hangs.

`record` refuses to stream from firmware built with a weaker security mode than LESC passkey. The firmware itself also refuses any link below LE Secure Connections with MITM. `--allow-security just-works` or `--allow-security open` overrides this for bench debugging only. Never record real speech that way.

If the link drops, `record` reconnects up to 5 times, retrying each one with backoff whatever the error. The firmware starts a new stream on each subscribe, and the receiver starts a new stream on its side at the same moment, so each one becomes its own WAV (`<name>_seg0.wav`, `<name>_seg1.wav` and so on). Two streams are never spliced together.

## Hands-free listening

```bash
./fetch_models.sh vad                              # the speech detector, under 1 MB
python -m invisirx listen                          # terminal 1: finds each question by itself
python -m invisitalk follow recordings             # terminal 2, in ../responder: answers it
python -m invisirx listen --start-phrase           # only questions that begin with "Hello computer"
python -m invisirx listen --simulate speech.wav    # no hardware
```

`listen` streams all the time and cuts out each question: speech starts one, 1.5 s without speech ends it (`--end-pause`). It then transcribes the question and saves a WAV and a JSON file that `follow` answers at once. Whisper runs in the background, so a question asked while the last one is being transcribed is not lost.

- **Nothing else is saved.** There is no packet log, and a sound that Whisper labels as a noise ("[knocking]") leaves no file.
- **Without `--start-phrase`, any words count as a question**, including talking to someone. With it, speech that does not begin with "Hello computer" is forgotten: no file, and its words are not shown. You can say the phrase alone and ask within 8 s. When you are asked to repeat, the repeat needs no phrase.
- **A dropped link does not stop it.** It keeps trying to reconnect. A question that survives a short drop is marked unreliable.
- **One-word replies** such as "yes" or "stop" are often too short to be noticed. Use a few words.
- If questions are missed, lower `--threshold` (default 0.5). If noises set it off, raise it.

How well it works in simulation, and what is not known yet: `e2e/HANDS_FREE.md`.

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

## Collect training data

`collect` turns a bench session into labelled training data. It shows a prompt, you press Enter and mouth it (or whisper it), press Enter again, and the take is saved with the prompt as its label. It checks every take and offers a redo when something is wrong.

```bash
python -m invisirx collect                                   # all built-in sets, silent mouthing
python -m invisirx collect --sets math english --limit 50    # a short 50-prompt session
python -m invisirx collect --mode whisper --sets passages    # whispered paragraph chunks
python -m invisirx collect --passage my_notes.txt            # your own text, cut into short chunks
python -m invisirx collect --auto 0.6                        # stop each take after 1 s + 0.6 s per word
python -m invisirx collect --simulate tts --limit 10         # try it with no hardware (./fetch_models.sh tts)
```

A session starts with 3 s of rest (keep still) to measure the sensor's quiet level. Then for each prompt:

| Key, then Enter | When | What it does |
| --- | --- | --- |
| (just Enter) | prompt shown | start the take; Enter again stops it |
| (just Enter) | after a good take | keep it and go to the next prompt |
| `r` | after a take | redo the same prompt |
| `x` | after a take | discard it and go on |
| `k` | after a take with a problem | keep it anyway (the problem stays in the manifest) |
| `s` | prompt shown | skip this prompt for now |
| `b` | prompt shown | reject the previous take after all; its prompt comes back next |
| `q` | anywhere | quit; every finished take is already saved |

Each take is its own BLE stream (subscribe on start, unsubscribe on stop), so takes can never bleed into each other and a lost packet only damages its own take. Streaming starts 0.3 s before the "mouth it now" cue and continues 0.4 s after you stop, so onsets and endings are not cut.

A take is flagged, and a redo offered, when more than 5% of samples were lost, the stream restarted or the link dropped, it is shorter than 0.4 s or hit the 30 s limit, more than 0.1% of samples clip, or its loudest part is less than 3 dB above the rest level (sensor not touching, or nothing mouthed). If the link drops, the take is discarded, the receiver reconnects, and the same prompt comes back.

**Resuming.** The tool remembers what is done. The next session records only prompts that do not yet have `--repeats` accepted takes (default 1) in that `--mode`, the least-recorded first, in a new random order. Passage chunks always stay in reading order, and the previous chunk is shown above the current one for context.

**Prompt sets** (`receiver/prompts/`, all written for this project): `commands` (30 control phrases such as "Repeat that."), `math` (190 short spoken math questions), `english` (80 vocabulary, spelling and grammar questions), `sentences` (40 everyday sentences for general coverage) and `passages` (8 short study paragraphs, 39 chunks). Labels are written the way Whisper writes: digits, normal punctuation, fractions as "3 over 4". A prompt file is one prompt per line; `# kind: passage` makes it a set of paragraphs to chunk. Prompt ids are a hash of the text, so editing a file never mixes up labels.

### The dataset folder

Everything goes to `recordings/dataset/` (git ignores it): `takes/<session>/` holds the WAV, JSON sidecar and raw packet log of every take, and `manifest.jsonl` is an append-only log of sessions, takes and later status changes. Nothing is deleted: a redone or discarded take stays on disk, marked rejected with its reasons. Session lines store the speaking mode, the sensor placement (`--placement "chin left, tape"`), notes, the device info and the hashes of the prompt files used.

```bash
python -m invisirx dataset stats                              # takes, minutes and prompts per mode and set
python -m invisirx dataset reject <take_id> --reason "coughed" # mark a take bad later
python -m invisirx dataset export --out export_v1             # Hugging Face audiofolder for Whisper fine-tuning
python -m invisirx dataset eval --model base.en               # baseline WER on the test split
```

**Splits.** A prompt's split comes from a hash of its id (a passage's: of the whole passage), about 80% train, 10% dev and 10% test. A prompt never moves between splits as more data is added, all takes of a prompt land in the same split, and test sentences are never seen in training. So the test WER measures how well the model handles new sentences, which is what matters for real questions.

**Export.** `export` writes `train/`, `dev/` and `test/` folders, each with 16 kHz WAVs and a `metadata.jsonl` (`file_name`, `text`, `mode`, `set`, `kind`, `prompt_id`, `speaker`, `session`, `duration_s`, `loss_ratio`), plus `export_info.json` with counts, hours and the manifest's SHA-256. This is the `audiofolder` layout: `datasets.load_dataset("audiofolder", data_dir="export_v1")` loads it for Whisper fine-tuning. Use `--modes silent,whisper` to choose. Simulated takes are left out unless `--include-simulated`.

**Baseline.** `dataset eval` runs offline Whisper on accepted takes and reports WER and exact-match rate per mode and set. Run it before fine-tuning to have the number to beat. WER is computed on normalised text (lower case, no punctuation, digits as words, so "12" and "twelve" match).

**Without hardware.** `--simulate tts` speaks each prompt with the offline voice from `sim/` and sends it through the simulated device, so the labels match the audio. On 120 prompts this way, Whisper base.en got 9.3% WER, which shows that the labels, files, splits and scoring line up. It is clean air speech, so it says nothing about silent speech.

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
| `transcript` | Whisper text, model, SHA-256 of the model files, and `reliable: false` when more than 5% of samples were lost. `confidence` (0 to 1) is how sure Whisper was: the geometric mean of its token probabilities over `confidence_tokens` tokens. The response stage asks for a repeat when it is low. `others` holds the next best readings of the same audio, likeliest first |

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
| `test_collect.py` | Collection sessions on the simulated device: keep, redo, discard, skip, rejecting the previous take, resuming where the last session stopped, passages in reading order, loss and no-signal checks, a link drop mid-take with reconnect, and refusing weak security |
| `test_dataset.py` | Manifest folding (including a line cut short by a crash), stable splits with passages kept together, audiofolder export, WER normalisation, evaluation |
| `test_prompts.py` | Chunking (covers the text, in order, sensible lengths), stable ids, duplicates, own text files, built-in sets |
| `test_listen.py` | Hands-free listening: question ends at any packet size, thinking pauses, clicks, endless speech, sounds that leave no file, loss counted per question, link drops, stopping while it waits to reconnect, weak security refused, the start phrase |
| `test_transcribe.py` | Resampling. With `INVISIRX_TEST_SPEECH`, `INVISIRX_TEST_TEXT` and a model downloaded, it also checks speech through the simulated link into Whisper. |

## Next steps

- Bench run on a real XIAO: pairing on each OS, loss and jitter, and checking the `timing` fields.
- Fine-tuning Whisper on exported takes, once there are a few hours of real silent and whispered data.
- Check hands-free listening on real recordings, first with eating, drinking and walking without speaking.
