# Simulation results

Run: 2026-12-16 13:51:31  ·  git d5fecdae29  ·  speakers [312, 462, 549, 570, 718, 762]  ·  600 utterances per condition

| Model | Condition | Command acc. (closed set, 50) | Command WER (before snapping) | Free-form sentence WER | Sentences fully correct | Sentences with WER ≤ 20% |
|---|---|---|---|---|---|---|
| small.en | A_air_clean16k | 100.0% (100–100) | 2.5% | 0.8% (0–2) | 95% | 99% |
| small.en | B_air_firmware | 99.3% (97–100) | 2.5% | 1.5% (0–3) | 92% | 96% |
| small.en | C_bc1500_snr20 | 94.3% (88–98) | 12.6% | 9.9% (6–14) | 63% | 79% |
| small.en | D_bc800_snr10 | 70.3% (60–80) | 56.1% | 43.3% (35–52) | 13% | 31% |
| small.en | E_unvoiced_bc1500 | 74.3% (62–86) | 45.4% | 33.2% (25–42) | 23% | 40% |
| small.en | F_unvoiced_bc800_snr10 | 24.3% (13–36) | 96.5% | 93.0% (87–98) | 0% | 1% |

Brackets: 95% interval from a two-way cluster bootstrap over voices and texts.
Sentence WER is computed after collapsing Whisper's looping repeats (metrics.collapse_repeats).
