# Asking again when a question was misheard

2026-12-28. The response stage now asks for a repeat when Whisper was not sure of what it heard, instead of
answering a wrong question. Raw data: `results/confidence_*.jsonl`. Reproduce with `run_confidence.py`.

## Result

The cutoff was chosen on the 68 questions of the system test, then scored once on 120 other questions (from the
recording tool's math and English prompts) in six other voices. Each question went through the vibration model and
the no-voice proxy. "Badly misheard" means more than 20% of the words were wrong.

On the 120 other questions, 240 recordings, cutoff 0.74:

| Whisper | Badly misheard, caught | Caught by the earlier checks | Good, asked again anyway | Word errors, everything | Word errors, only what gets answered |
| --- | --- | --- | --- | --- | --- |
| base.en (the receiver's default) | 138/150 | 6/150 | 35/90 | 38.6% | 9.4% |
| small.en | 84/99 | 5/99 | 28/141 | 30.1% | 9.7% |

The price is repeats. With small.en, 112 of 240 questions are asked for again, 28 of them needlessly; with base.en it
is 173 of 240, 35 needlessly.

## Choosing the cutoff

Of 0.70, 0.74, 0.78, 0.82 and 0.86, 0.74 had the largest gap between the share of bad transcripts caught and the
share of good ones questioned, for both models, on the 68 questions:

| Cutoff | base.en caught | base.en needless | small.en caught | small.en needless |
| --- | --- | --- | --- | --- |
| 0.70 | 72/93 | 12/43 | 39/68 | 7/68 |
| **0.74** | 83/93 | 16/43 | 52/68 | 13/68 |
| 0.78 | 86/93 | 26/43 | 60/68 | 22/68 |
| 0.82 | 90/93 | 33/43 | 63/68 | 28/68 |
| 0.86 | 92/93 | 39/43 | 67/68 | 43/68 |

## Changing the Whisper engine

sherpa-onnx returns no confidence for Whisper, so the receiver runs the same model files with onnxruntime. On the
same 136 recordings, word errors were 39.9% against 44.2% with sherpa-onnx for base.en, and 28.3% against 28.8% for
small.en. The two engines pad the audio differently, so the text is often not identical. On 8 questions the speed
was the same (base.en 0.28 s against 0.30 s, small.en 0.74 s against 0.84 s per question, 2 threads).

Twelve recordings of sensor noise alone were all still ignored.

## Limits

- Synthetic voices and a guessed sensor model. The cutoff must be set again on real recordings.
- Whether a repeat is heard better than the first try was not tested. The simulation cannot show it.
- Whisper can be confidently wrong: 12 of 150 (base.en) and 15 of 99 (small.en) bad transcripts still got through.
- No answers were generated for this test, so it counts misheard questions, not wrong answers.
