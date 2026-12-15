# Simulation v0.1 results: free-form WER vs 50-command accuracy

Date 2026-12-15. Synthetic speech only (6 TTS voices for tiny/base, 3 for small), 50 commands
plus 50 free-form sentences per voice. Full tables: `results/main/summary.md`,
`results/small/summary.md`; every hypothesis is in the `utterances.csv` files.

## Headline (Whisper base.en, 600 clips per row; small.en with 300 clips in brackets)

| Condition | 50-command accuracy | Free-form sentence WER | Sentences with WER ≤ 20% |
|---|---|---|---|
| A. Air mic, clean 16 kHz (ceiling) | 99.7% (small 100%) | 3.8% (small 2.0%) | 94% |
| B. Air mic through firmware 8 kHz + ADPCM | 94.0% (99.3%) | 6.2% (2.7%) | 89% |
| C. Vibration model, 1.5 kHz low-pass, 20 dB SNR | 83.7% (91.3%) | 23.1% (16.2%) | 56% |
| D. Harsh vibration model, 800 Hz, 10 dB SNR | 41.7% (60.0%) | 69.0% (50.8%) | 8% |
| E. Unvoiced proxy + 1.5 kHz model | 59.7% (51.3%) | 54.7% (48.6%) | 16% |
| F. Unvoiced proxy + harsh model | 16.7% (12.7%) | 103% (98%) | 0% |
| G. C + 5% packet loss, today's unframed stream | 53.7% | 58.9% | 18% |
| G. C + 5% packet loss, framed (seq + ADPCM state) | 82.0% | 29.3% | 46% |
| H. C with input 10 dB hotter, today's int16 wrap | 9.3% | 95.7% | 0% |
| H. Same, wrap fixed (clamp before cast) | 74.0% | 42.0% | 30% |

95% bootstrap intervals are in the full tables; most are about ±3 to ±5 points.

## What it says

1. **Closed set hides most of the damage.** In every degraded condition, snapping to 50
   commands recovers a lot: at C, base.en gets 84% of commands right while only 56% of
   free-form sentences come out with WER ≤ 20%. A command can be identified from a
   badly garbled transcript; an LLM prompt cannot. The paper's 91.5% does not predict
   free-form usability.
2. **Bigger Whisper helps a lot on vocalised vibration audio** (C: WER 32% tiny, 23% base,
   16% small) but **not on the unvoiced proxy** (E: about 49–55% for base and small).
   Without voicing, a frozen Whisper is not enough; this matches why the paper trains a
   mapper on paired silent/vocalised data.
3. **Firmware bugs matter more than the codec.** The 8 kHz + ADPCM path costs only a few
   points (A to B). But 5% packet loss on today's unframed stream doubles sentence WER
   (23% to 59%), while framed packets keep it near 29%. And the int16 predictor wrap in the
   sketch turns a 10 dB hotter input into near-total failure (9% commands), where a
   one-line clamp fix keeps 74%. Both should go into firmware v0.2.
4. **My "full" preprocessing (band-pass + high-frequency tilt boost) did not beat simple
   resampling** (C: 83.7% vs 84.3% commands, same WER). EQ cannot put back what the
   low-pass removed; keep preprocessing minimal until real sensor data says otherwise.

## Guesses that need real data (in order of how much they could change the answer)

- **Silent speech is not simulated.** The "unvoiced" proxy keeps the vocal tract envelope
  and replaces the voice with noise (like whispering). Truly silent articulation has no
  airflow and a much weaker, different signal. Real results will most likely be worse than E.
- Vibration transfer function (1.5 kHz / 800 Hz Butterworth low-pass) and sensor noise
  (20 / 10 dB SNR) are made up. First bench task: measure the VPU14DB01A response and
  noise floor on the XIAO path.
- Input level (-36 dBFS before x10) is a guess; condition H shows it matters a lot.
- TTS voices are cleaner and more uniform than people. Absolute numbers are optimistic;
  the gaps between conditions are the useful part.
- The 50 commands are stand-ins in Siri style; the paper's list was not available.
  Snapping uses Levenshtein ratio (rapidfuzz); the paper's exact similarity metric is unknown.

## Suggested next steps

1. Firmware v0.2: framing (sequence + ADPCM state), predictor clamp fix, level calibration.
2. Bench measurement of the sensor's frequency response and noise, then refit the channel model.
3. Residual-mapper training (paper's method) on simulated pairs as a dry run, then on real
   paired recordings.
4. For LLM use: keep a closed-set or constrained mode as the reliable path, and treat
   free-form as experimental until real silent-speech WER is measured.
