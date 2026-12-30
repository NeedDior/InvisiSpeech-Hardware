# Simulation results

Run: 2026-12-16 13:05:17  ·  git 50d32e70c8  ·  speakers [312, 462, 549, 570, 718, 762]  ·  600 utterances per condition

| Model | Condition | Command acc. (closed set, 50) | Command WER (before snapping) | Free-form sentence WER | Sentences fully correct | Sentences with WER ≤ 20% |
|---|---|---|---|---|---|---|
| base.en | A_air_clean16k | 99.0% (96–100) | 3.3% | 1.8% (1–3) | 88% | 97% |
| base.en | B_air_firmware | 95.0% (90–98) | 11.6% | 2.5% (1–5) | 84% | 96% |
| base.en | B_air_firmware_minpre | 95.7% (91–99) | 10.3% | 3.0% (1–5) | 84% | 94% |
| base.en | C_bc1500_snr20 | 88.0% (79–96) | 29.2% | 18.8% (12–27) | 41% | 64% |
| base.en | C_bc1500_snr20_minpre | 87.3% (79–94) | 28.7% | 18.4% (11–27) | 41% | 65% |
| base.en | D_bc800_snr10 | 52.0% (39–65) | 80.8% | 62.8% (53–73) | 4% | 11% |
| base.en | D_bc800_snr10_minpre | 48.0% (34–62) | 80.4% | 60.3% (51–69) | 8% | 15% |
| base.en | E_unvoiced_bc1500 | 68.3% (56–79) | 61.4% | 51.3% (40–63) | 9% | 20% |
| base.en | F_unvoiced_bc800_snr10 | 22.3% (14–32) | 105.5% | 102.0% (94–111) | 0% | 0% |
| base.en | G_bc1500_loss5_framed | 84.0% (74–92) | 35.2% | 24.3% (16–33) | 31% | 53% |
| base.en | G_bc1500_loss5_unframed | 76.0% (67–84) | 45.7% | 40.6% (32–50) | 22% | 34% |
| base.en | G_bc1500_loss5burst_framed | 85.7% (77–93) | 34.6% | 25.1% (18–34) | 28% | 53% |
| base.en | G_bc1500_loss5burst_unframed | 81.3% (73–89) | 38.4% | 28.4% (23–34) | 25% | 47% |
| base.en | H_bc1500_hot_nowrap | 81.3% (72–90) | 41.4% | 30.6% (22–41) | 23% | 45% |
| base.en | H_bc1500_hot_wrapbug | 28.7% (17–42) | 93.1% | 85.4% (77–93) | 0% | 2% |
| tiny.en | A_air_clean16k | 98.7% (95–100) | 4.9% | 2.2% (1–4) | 84% | 98% |
| tiny.en | B_air_firmware | 98.0% (94–100) | 7.9% | 4.9% (3–7) | 72% | 92% |
| tiny.en | B_air_firmware_minpre | 98.0% (94–100) | 7.8% | 4.9% (3–7) | 73% | 91% |
| tiny.en | C_bc1500_snr20 | 85.0% (76–93) | 38.1% | 28.1% (20–37) | 27% | 46% |
| tiny.en | C_bc1500_snr20_minpre | 83.3% (75–91) | 38.1% | 27.5% (20–37) | 26% | 47% |
| tiny.en | D_bc800_snr10 | 42.3% (28–56) | 87.4% | 79.6% (69–90) | 1% | 3% |
| tiny.en | D_bc800_snr10_minpre | 44.0% (31–57) | 82.7% | 79.0% (69–89) | 1% | 3% |
| tiny.en | E_unvoiced_bc1500 | 62.3% (49–75) | 70.5% | 65.7% (54–80) | 4% | 8% |
| tiny.en | F_unvoiced_bc800_snr10 | 15.0% (7–24) | 105.6% | 106.9% (102–111) | 0% | 0% |
| tiny.en | G_bc1500_loss5_framed | 82.7% (75–90) | 42.6% | 36.0% (27–47) | 17% | 32% |
| tiny.en | G_bc1500_loss5_unframed | 71.7% (61–81) | 53.5% | 52.2% (43–62) | 12% | 22% |
| tiny.en | G_bc1500_loss5burst_framed | 80.0% (70–88) | 43.8% | 35.4% (28–44) | 17% | 36% |
| tiny.en | G_bc1500_loss5burst_unframed | 76.0% (67–84) | 47.5% | 37.9% (31–46) | 17% | 32% |
| tiny.en | H_bc1500_hot_nowrap | 75.7% (66–84) | 58.4% | 48.4% (39–58) | 10% | 21% |
| tiny.en | H_bc1500_hot_wrapbug | 27.3% (18–37) | 98.9% | 99.4% (92–106) | 0% | 0% |

Brackets: 95% interval from a two-way cluster bootstrap over voices and texts.
Sentence WER is computed after collapsing Whisper's looping repeats (metrics.collapse_repeats).
