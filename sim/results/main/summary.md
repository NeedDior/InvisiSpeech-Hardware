# Simulation results

Run: 2026-12-15 19:54:05  ·  git 3f578a8  ·  speakers [23, 161, 330, 422, 577, 765]  ·  600 utterances per condition

| Model | Condition | Command acc. (closed set, 50) | Command WER (before snapping) | Free-form sentence WER | Sentences fully correct | Sentences with WER ≤ 20% |
|---|---|---|---|---|---|---|
| base.en | A_air_clean16k | 99.7% (99–100) | 5.8% | 3.8% (3–5) | 77% | 94% |
| base.en | B_air_firmware | 94.0% (91–97) | 16.6% | 6.2% (5–8) | 70% | 89% |
| base.en | C_bc1500_snr20 | 83.7% (80–88) | 38.2% | 23.1% (20–26) | 33% | 56% |
| base.en | C_bc1500_snr20_minpre | 84.3% (80–89) | 38.3% | 23.1% (20–26) | 32% | 58% |
| base.en | D_bc800_snr10 | 41.7% (36–47) | 83.8% | 69.0% (65–73) | 4% | 8% |
| base.en | D_bc800_snr10_minpre | 44.3% (39–50) | 82.0% | 68.0% (64–72) | 4% | 12% |
| base.en | E_unvoiced_bc1500 | 59.7% (54–65) | 70.4% | 54.7% (51–59) | 6% | 16% |
| base.en | F_unvoiced_bc800_snr10 | 16.7% (13–21) | 106.4% | 102.6% (100–106) | 0% | 0% |
| base.en | G_bc1500_loss5_framed | 82.0% (78–86) | 43.8% | 29.3% (26–33) | 24% | 46% |
| base.en | G_bc1500_loss5_unframed | 53.7% (48–60) | 70.9% | 58.9% (55–63) | 8% | 18% |
| base.en | H_bc1500_hot_nowrap | 74.0% (69–79) | 53.3% | 42.0% (38–46) | 15% | 30% |
| base.en | H_bc1500_hot_wrapbug | 9.3% (6–13) | 100.7% | 95.7% (93–98) | 0% | 0% |
| tiny.en | A_air_clean16k | 98.0% (96–99) | 7.9% | 5.7% (5–7) | 71% | 89% |
| tiny.en | B_air_firmware | 95.0% (92–97) | 18.3% | 10.1% (9–12) | 56% | 82% |
| tiny.en | C_bc1500_snr20 | 75.0% (70–80) | 49.8% | 31.9% (29–35) | 22% | 43% |
| tiny.en | C_bc1500_snr20_minpre | 79.7% (75–84) | 48.2% | 34.6% (31–39) | 22% | 41% |
| tiny.en | D_bc800_snr10 | 35.3% (30–41) | 90.9% | 81.3% (77–85) | 1% | 3% |
| tiny.en | D_bc800_snr10_minpre | 41.3% (36–47) | 89.8% | 79.3% (76–83) | 1% | 4% |
| tiny.en | E_unvoiced_bc1500 | 46.3% (40–52) | 82.7% | 70.5% (67–74) | 2% | 8% |
| tiny.en | F_unvoiced_bc800_snr10 | 8.0% (5–11) | 106.9% | 104.4% (102–107) | 0% | 0% |
| tiny.en | G_bc1500_loss5_framed | 72.0% (67–77) | 55.1% | 36.8% (34–40) | 14% | 33% |
| tiny.en | G_bc1500_loss5_unframed | 46.3% (41–52) | 76.9% | 65.2% (61–70) | 5% | 13% |
| tiny.en | H_bc1500_hot_nowrap | 62.0% (57–68) | 69.2% | 58.9% (55–63) | 7% | 13% |
| tiny.en | H_bc1500_hot_wrapbug | 8.7% (5–12) | 103.4% | 102.9% (100–106) | 0% | 0% |

Brackets: 95% bootstrap interval over utterances.
