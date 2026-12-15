# Simulation results

Run: 2026-12-15 20:26:50  ·  git 3f578a8  ·  speakers [23, 161, 768]  ·  300 utterances per condition

| Model | Condition | Command acc. (closed set, 50) | Command WER (before snapping) | Free-form sentence WER | Sentences fully correct | Sentences with WER ≤ 20% |
|---|---|---|---|---|---|---|
| small.en | A_air_clean16k | 100.0% (100–100) | 3.1% | 2.0% (1–3) | 87% | 97% |
| small.en | B_air_firmware | 99.3% (98–100) | 7.2% | 2.7% (2–4) | 82% | 96% |
| small.en | C_bc1500_snr20 | 91.3% (87–95) | 22.7% | 16.2% (13–19) | 51% | 68% |
| small.en | D_bc800_snr10 | 60.0% (53–68) | 61.7% | 50.8% (46–56) | 11% | 22% |
| small.en | E_unvoiced_bc1500 | 51.3% (44–59) | 67.0% | 48.6% (43–55) | 11% | 30% |
| small.en | F_unvoiced_bc800_snr10 | 12.7% (8–19) | 100.7% | 97.5% (94–101) | 0% | 0% |

Brackets: 95% bootstrap interval over utterances.
