# InvisiSpeech simulation pipeline (v0.1)

Runs the receive side of the InvisiSpeech prototype before any hardware exists, and
measures how far **free-form transcription** (what an LLM would need) falls behind
**closed-set matching to 50 commands** (what the paper's 91.5% measures).

New code written for this project. It does not copy or modify any file of the
original repository (CC BY-NC-ND 4.0). This folder is MIT licensed (see LICENSE); the
original repository files keep their CC BY-NC-ND 4.0 licence.

## Chain

```
TTS speech, 16 kHz (904-voice multi-speaker model, 6 voices picked with a fixed seed)
  -> vibration model      GUESS: 80 Hz high-pass + 4th-order low-pass (1.5 kHz or 800 Hz)
  -> optional "unvoiced"  LPC resynthesis with noise excitation (proxy for whispered /
                          low-airflow articulation, NOT truly silent speech)
  -> sensor noise         GUESS: white noise at 20 dB or 10 dB SNR
  -> PDM level            GUESS: -36 dBFS RMS before the firmware's x10 gain
  -> firmware front end   exact port of the sketch: pair-average 16k->8k, one-pole DC
                          removal, x10 gain, clip, int16 cast
  -> IMA ADPCM            bit-exact port of the sketch, including its int16 predictor wrap
  -> 200-byte BLE packets, optional random loss, unframed (today) or framed (v0.2 idea:
                          sequence number + ADPCM state per packet)
  -> host decode -> preprocessing (band-pass, tilt boost, resample to 16 kHz, normalise)
  -> Whisper (tiny.en / base.en / small.en, ONNX, CPU, greedy)
  -> metrics: free-form WER, and nearest-of-50 command accuracy (string similarity)
```

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt          # sherpa-onnx is pinned to 1.13.8: 2.x dropped
                                         # the espeak front end the TTS model needs
./fetch_models.sh                        # ~1 GB from GitHub releases, SHA-256 checked
python -m pytest -q tests                # ADPCM, packet framing, text normalisation
python run_experiment.py --quick         # 2 voices, tiny.en, ~2 min on 4 cores
python run_experiment.py --models tiny.en base.en --speakers 6 --out results/main
```

Outputs per run: `utterances.csv` (every reference, hypothesis and snapped command),
`summary.json` (all settings, package versions, git commit and dirty flag, voice ids),
`summary.md`, and `tts_manifest.csv` (SHA-256 of every synthesised clip).

Reproducibility: the TTS runs with its noise turned off, so the same text and voice
always give the same audio, and `run_experiment.py` refuses to run on uncommitted code
unless `--allow-dirty` (then the result says "dirty"). To check that your synthetic
corpus matches the published one:

```bash
python run_experiment.py --quick --check-manifest results/main/tts_manifest.csv --out /tmp/check
```

Confidence intervals resample voices and texts together (two-way cluster bootstrap),
because utterances that share a voice or a text are not independent.

Privacy: everything runs offline after the model download. There are no human
recordings; all speech is synthetic.

## Files

| File | What it does |
|---|---|
| `invisisim/adpcm.py` | IMA ADPCM encoder/decoder matching the sketch (nibble order, int16 wrap) |
| `invisisim/channel.py` | Vibration model, firmware front end, BLE packets, loss, host receive |
| `invisisim/preprocess.py` | Decoded 8 kHz -> 16 kHz Whisper input |
| `invisisim/corpus.py` | 50 stand-in commands and 50 free-form sentences |
| `invisisim/metrics.py` | Text normalisation, WER, repeat collapsing, nearest-command snapping |
| `invisisim/models.py` | sherpa-onnx TTS and Whisper wrappers |
| `run_experiment.py` | Runs the condition matrix and writes results |
