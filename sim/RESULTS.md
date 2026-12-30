# Simulation v0.1 results: free-form WER vs 50-command accuracy

Date 2026-12-16 (re-run after review fixes). Synthetic speech only: the same 6 TTS voices for
every model, 50 commands plus 50 free-form sentences per voice (600 clips per row). Full
tables: `results/main/summary.md` (tiny.en, base.en, all 15 conditions) and
`results/small/summary.md` (small.en, conditions A to F). Every hypothesis is in the
`utterances.csv` files.

What changed since the first version:

- **Reproducible audio.** TTS now runs with `noise_scale=0`, so the same text and voice give
  the same samples. `results/main/tts_manifest.csv` holds a hash per clip; a fresh synthesis
  with `--check-manifest` matched 200 of 200 clips bit for bit.
- **Same voices for every model.** small.en now uses the same 6 voices as tiny and base
  (it used 3 before), so the model comparison is like for like.
- **Honest intervals.** Brackets are 95% intervals from a two-way cluster bootstrap over
  voices and texts. They are about twice as wide as the old per-clip intervals, because 6
  voices is a small sample.
- **Level and SNR are set on active speech**, not on the whole clip with its silences.
- **Burst packet loss** (Gilbert model, mean burst 5 packets) was added next to independent loss.
- Each `summary.json` records the commit (clean tree enforced), package versions and TTS settings.
- Sentence WER is computed after collapsing Whisper's looping repeats (`metrics.collapse_repeats`).

## Headline (Whisper base.en; small.en in brackets where run)

| Condition | 50-command accuracy | Free-form sentence WER | Sentences with WER ≤ 20% |
|---|---|---|---|
| A. Air mic, clean 16 kHz (ceiling) | 99.0% (small 100%) | 1.8% (small 0.8%) | 97% |
| B. Air mic through firmware 8 kHz + ADPCM | 95.0% (99.3%) | 2.5% (1.5%) | 96% |
| C. Vibration model, 1.5 kHz low-pass, 20 dB SNR | 88.0% [79–96] (94.3%) | 18.8% [12–27] (9.9%) | 64% |
| D. Harsh vibration model, 800 Hz, 10 dB SNR | 52.0% (70.3%) | 62.8% (43.3%) | 11% |
| E. Unvoiced proxy + 1.5 kHz model | 68.3% (74.3%) | 51.3% [40–63] (33.2% [25–42]) | 20% |
| F. Unvoiced proxy + harsh model | 22.3% (24.3%) | 102% (93%) | 0% |
| G. C + 5% independent loss, today's unframed stream | 76.0% | 40.6% [32–50] | 34% |
| G. C + 5% independent loss, framed (seq + ADPCM state) | 84.0% | 24.3% [16–33] | 53% |
| G. C + 5% burst loss, unframed | 81.3% | 28.4% | 47% |
| G. C + 5% burst loss, framed | 85.7% | 25.1% | 53% |
| H. C with input 10 dB hotter, today's int16 wrap | 28.7% | 85.4% | 2% |
| H. Same, wrap fixed (clamp before cast) | 81.3% | 30.6% | 45% |

## What it says

1. **Closed set hides most of the damage.** At C, base.en gets 88% of commands right while
   only 64% of free-form sentences come out with WER ≤ 20%, and 41% fully correct. A command
   can be picked out of a garbled transcript; an LLM prompt cannot. The paper's 91.5% does
   not predict free-form usability.
2. **A bigger Whisper helps everywhere, including the unvoiced proxy.** Sentence WER at C
   is 28% / 19% / 10% for tiny / base / small; at E it is 66% / 51% / 33%. The first version
   said small did not help on E; that came from comparing different voices and is wrong.
   Even small.en leaves a third of the words wrong on E, so a mapper trained on paired data
   (the paper's method) is still the likely next step, but model size is a cheap first lever.
3. **Firmware bugs matter more than the codec.** The 8 kHz + ADPCM path costs under one point
   of WER (A to B). With 5% independent loss, framing cuts WER from 41% to 24%. Burst loss,
   which is closer to how BLE drops packets, hurts the unframed stream less (28%) because
   fewer bursts mean fewer decoder desyncs; framing still wins. The int16 predictor wrap
   turns a 10 dB hotter input into 29% command accuracy, where the clamp fix keeps 81%.
   Framing and the clamp are both in firmware v0.2 (PR 2).
4. **Preprocessing does not matter.** "Full" (band-pass + tilt boost) vs minimal (resample
   only) are within the noise at B, C and D (for example C: 18.8% vs 18.4% WER). Keep it
   minimal until real sensor data says otherwise.

## Guesses that need real data (in order of how much they could change the answer)

- **Silent speech is not simulated.** The "unvoiced" proxy keeps the vocal tract envelope
  and replaces the voice with noise (like whispering). Truly silent articulation has no
  airflow and a much weaker, different signal. Real results will most likely be worse than E.
- The vibration transfer function (1.5 kHz / 800 Hz Butterworth low-pass) and sensor noise
  (20 / 10 dB SNR) are made up. First bench task: measure the VPU14DB01A response and noise
  floor.
- Input level (-36 dBFS active speech before x10) is a guess; condition H shows it matters.
- The burst loss model (mean burst 5 packets) is a guess; real BLE loss depends on distance,
  connection interval and interference.
- TTS voices are cleaner and more uniform than people, and 6 voices is few. Absolute numbers
  are optimistic; the gaps between conditions are the useful part.
- The 50 commands are stand-ins in Siri style; the paper's list was not available. Snapping
  uses Levenshtein ratio (rapidfuzz); the paper's exact similarity metric is unknown.

## Suggested next steps

1. Bench: measure the sensor's frequency response, noise floor and real input level, then
   refit the channel model.
2. Default the receiver to small.en (or larger) once laptop latency is measured.
3. Residual-mapper training (paper's method) on simulated pairs as a dry run, then on real
   paired recordings.
4. For LLM use: keep a closed-set or constrained mode as the reliable path, and treat
   free-form as experimental until real silent-speech WER is measured.
