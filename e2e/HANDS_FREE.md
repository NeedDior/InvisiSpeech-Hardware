# Hands-free listening

2026-12-31. `python -m invisirx listen` finds the start and end of each question by itself, so nobody has to start
and stop recordings at the keyboard. Reproduce with `run_handsfree.py`; raw data of the final score in
`results/handsfree_check.jsonl`.

Everything here is simulated: synthetic voices, a guessed sensor model, and invented non-speech sounds (`disturb.py`).
It shows that the code works. It does not predict how it behaves on a real jaw.

## Result

Scored once, after the settings were fixed, on 130 questions not used for choosing them, in other voices. They were
said in long streams with a disturbance between every two questions. Ten were long questions said in two or more
pieces with pauses of 0.4 to 1.2 s.

| Input | Questions found whole | Long ones, of these | Whisper | Word errors, cut by hand | Word errors, hands-free |
| --- | --- | --- | --- | --- | --- |
| vibration | 129/130 | 9/10 | base.en | 31.3% | 30.1% |
| vibration | 129/130 | 9/10 | small.en | 15.9% | 16.1% |
| no-voice proxy | 130/130 | 10/10 | base.en | 49.5% | 56.3% |
| no-voice proxy | 130/130 | 10/10 | small.en | 41.2% | 41.3% |

- With small.en, cutting automatically costs almost nothing. With base.en in the no-voice case it adds 7 points, about
  half of it from a few recordings where Whisper falls apart.
- The one failure was a long question split into three at its pauses. Each part would be answered separately.

## What sets it off

| Disturbance | Times | Taken for speech | Answered or asked about |
| --- | --- | --- | --- |
| swallowing | 38 | 6 | 0 |
| chewing | 38 | 2 | 0 |
| tooth clicks | 38 | 0 | 0 |
| sensor or wire rubbing | 38 | 27 | 0 |
| footsteps | 36 | 0 | 0 |
| coughing | 36 | 2 | 0 |
| humming | 36 | 20 | 0 |
| all | 260 | 57 | 0 |

The detector alone is not enough: about one disturbance in five got through it. All 57 were then stopped because
Whisper labelled them as sounds, such as "[knocking]" or "(buzzing)", with both models. Sensor noise alone never set
it off. The disturbances' loudest moments were 6 dB below, equal to, or 6 dB above the speech level.

## Settings

Chosen on the 68 questions of the system test (136 recordings), with 136 disturbances. In this table the audio kept
before and after the speech was 0.3 s.

| Speech threshold | End pause | Least speech | Found whole | Disturbances taken for speech |
| --- | --- | --- | --- | --- |
| 0.2 | 1.5 s | 0.25 s | 136/136 | 53 |
| 0.3 | 1.5 s | 0.25 s | 136/136 | 43 |
| 0.5 | 0.8 s | 0.25 s | 136/136 | 45 |
| **0.5** | **1.5 s** | **0.25 s** | 136/136 | 28 |
| 0.5 | 1.5 s | 0.4 s | 136/136 | 20 |
| 0.7 | 1.5 s | 0.25 s | 136/136 | 21 |
| 0.85 | 1.5 s | 0.25 s | 124/136 | 15 |

- 0.5 leaves room below the point where questions get lost (0.85). 0.4 s of least speech would lose short replies.
- The end pause adds 1.5 s to every answer. A shorter one splits questions at thinking pauses.
- Keeping 0.5 s before and after the speech instead of 0.3 s cut small.en's word errors in the no-voice case from 44.8%
  to 38.2% (36.5% when cut by hand). 0.8 s was no better.
- Signal level: 48/48 found from 10 dB below to 10 dB above the simulated level, 45/48 at 20 and 30 dB below.
- The detector needs about 0.6% of one CPU core.

## Limits

- **Talking to someone is answered too.** Any speech counts as a question. There is no wake word.
- **One-word replies are often missed.** With these settings, "yes" was found in 1 of 6 voices and "stop" in 1 or 2 of 6.
- Real swallowing, chewing and movement may look different and may fool Whisper into writing words. This is the first
  thing to record when there is a sensor: ten minutes of eating, drinking and walking without speaking.
- The detector was trained on ordinary speech. Whether it reacts to real silent mouthing is unknown.
- Replies in the earbud were not simulated. If the sensor picks them up, the system could answer itself.
