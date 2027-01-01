| Recognizer | Condition | Word errors | Math | English | Every word right | s per clip |
| --- | --- | --- | --- | --- | --- | --- |
| base.en | unvoiced | 44.4% | 33.3% | 57.2% | 9% | 0.6 |
| medium.en | unvoiced | 34.9% | 23.4% | 48.0% | 23% | 6.0 |
| medium.en | vibration | 12.9% | 6.3% | 20.4% | 55% | 5.9 |
| parakeet | clear | 3.8% | 4.2% | 3.4% | 75% | 0.7 |
| parakeet | g_1000_10 | 72.5% | 61.1% | 85.5% | 1% | 0.7 |
| parakeet | g_1000_20 | 55.8% | 40.9% | 72.9% | 5% | 0.7 |
| parakeet | g_1000_30 | 42.9% | 26.8% | 61.2% | 13% | 0.7 |
| parakeet | g_1500_10 | 58.1% | 46.2% | 71.6% | 9% | 0.7 |
| parakeet | g_1500_20 | 38.4% | 24.4% | 54.4% | 18% | 0.7 |
| parakeet | g_1500_30 | 23.1% | 13.5% | 34.2% | 37% | 0.7 |
| parakeet | g_2500_10 | 42.4% | 27.9% | 59.0% | 13% | 0.7 |
| parakeet | g_2500_20 | 18.8% | 10.6% | 28.2% | 46% | 0.7 |
| parakeet | g_2500_30 | 10.6% | 6.6% | 15.2% | 63% | 0.7 |
| parakeet | g_4000_10 | 34.1% | 21.6% | 48.4% | 22% | 0.7 |
| parakeet | g_4000_20 | 13.0% | 7.1% | 19.6% | 59% | 0.8 |
| parakeet | g_4000_30 | 7.6% | 5.0% | 10.5% | 69% | 0.7 |
| parakeet | nv_ideal | 6.8% | 7.4% | 6.2% | 67% | 0.8 |
| parakeet | nv_l10b1 | 49.0% | 32.6% | 67.7% | 11% | 0.7 |
| parakeet | nv_l10b5 | 48.8% | 35.5% | 63.9% | 9% | 0.7 |
| parakeet | nv_l30b1 | 70.8% | 61.3% | 81.5% | 1% | 0.7 |
| parakeet | nv_l30b5 | 71.1% | 63.0% | 80.4% | 2% | 0.7 |
| parakeet | nv_lowpass | 14.6% | 10.1% | 19.7% | 51% | 0.8 |
| parakeet | nv_noise | 13.0% | 7.1% | 19.6% | 59% | 0.7 |
| parakeet | slow | 37.5% | 20.5% | 56.9% | 22% | 0.8 |
| parakeet | unvoiced | 38.4% | 24.4% | 54.4% | 18% | 0.7 |
| parakeet | vib_l10b1 | 25.4% | 14.2% | 38.2% | 28% | 0.7 |
| parakeet | vib_l10b5 | 25.3% | 16.4% | 35.6% | 30% | 0.7 |
| parakeet | vib_l30b1 | 47.7% | 36.8% | 60.0% | 9% | 0.7 |
| parakeet | vib_l30b5 | 49.8% | 43.7% | 56.7% | 7% | 0.7 |
| parakeet | vibration | 13.0% | 6.2% | 20.9% | 52% | 0.8 |
| small.en | clear | 3.9% | 4.2% | 3.6% | 75% | 1.8 |
| small.en | nv_ideal | 9.1% | 9.0% | 9.2% | 60% | 1.8 |
| small.en | nv_lowpass | 17.7% | 12.9% | 23.2% | 44% | 1.8 |
| small.en | nv_noise | 13.2% | 9.7% | 17.3% | 52% | 1.9 |
| small.en | unvoiced | 35.9% | 24.4% | 49.1% | 22% | 1.9 |
| small.en | vibration | 14.9% | 7.8% | 23.0% | 49% | 2.0 |
| turbo | slow | 26.9% | 17.3% | 37.9% | 37% | 3.5 |
| turbo | unvoiced | 33.3% | 21.5% | 46.7% | 23% | 3.6 |
| turbo | vibration | 9.5% | 5.3% | 14.3% | 61% | 3.3 |

| Recognizer | How it was asked | Key word heard, of 64 |
| --- | --- | --- |
| base.en | unvoiced | 19 |
| small.en | unvoiced | 27 |
| medium.en | unvoiced | 33 |
| turbo | unvoiced | 27 |
| turbo | slow | 34 |
| turbo | twice | 33 |
| turbo | longer | 36 |
| turbo | context | 52 |
| parakeet | unvoiced | 21 |
| parakeet | slow | 23 |
| parakeet | twice | 19 |
| parakeet | longer | 30 |
| parakeet | context | 47 |

| Input | Math /80 | English /70 | All /150 | Asked again | Wrong answer |
| --- | --- | --- | --- | --- | --- |
| typed | 79 | 68 | 147 | 0 | 3 |
| vibration:small.en | 67 | 32 | 99 | 11 | 40 |
| unvoiced:small.en | 53 | 17 | 70 | 16 | 64 |
| unvoiced:turbo | 62 | 21 | 83 | 14 | 53 |
| fuse:unvoiced:turbo:parakeet | 46 | 18 | 64 | 58 | 28 |
| g_2500_30:parakeet | 69 | 47 | 116 | 6 | 28 |

Only the 64 questions that hang on one word:

| Input | Correct | Asked again | Wrong answer |
| --- | --- | --- | --- |
| typed | 62 | 0 | 2 |
| vibration:small.en | 29 | 8 | 27 |
| unvoiced:small.en | 15 | 7 | 42 |
| unvoiced:turbo | 19 | 8 | 37 |
| context:turbo | 33 | 10 | 21 |
| fuse:unvoiced:turbo:parakeet | 16 | 37 | 11 |
| g_2500_30:parakeet | 46 | 4 | 14 |
