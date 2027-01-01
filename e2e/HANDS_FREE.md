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

## Start phrase

Optional: `listen --start-phrase` keeps only questions that begin with "Hello computer". It is off unless given.
The receiver does not search the transcript for the phrase, because a badly heard phrase is often written down as
something else. It asks Whisper how well the audio fits starting with those words (0 is certain, -10 is no resemblance).

Five phrases were compared on 17 questions, with 31 questions and sentences without a phrase, base.en, no-voice proxy:

| Phrase | Written correctly in the transcript | Worst fit when said | Best fit when not said |
| --- | --- | --- | --- |
| **Hello computer** | 17/17 | -2.4 | -9.3 |
| Hey computer | 4/17 | -4.3 | -8.4 |
| Okay computer | 6/17 | -4.7 | -8.8 |
| Hey assistant | 1/17 | -6.0 | -7.4 |
| Listen computer | 3/17 | -6.3 | -9.2 |

"Hello computer" with a cutoff of -5 was then scored once on 120 other questions in other voices, in streams with
talk without the phrase, the phrase alone, and disturbances. "Close" talk was written to resemble the phrase, such as
"Hello Peter, come in." Raw data: `results/handsfree_phrase.jsonl`.

| Input | Whisper | Phrase missed | Missed when said alone | Ordinary talk let through | Close talk let through | Noises let through | Word errors with phrase | Word errors, same questions without |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vibration | base.en | 0/120 | 0/12 | 0/40 | 0/8 | 0/42 | 23.5% | 30.6% |
| vibration | small.en | 0/120 | 0/12 | 0/40 | 0/8 | 0/42 | 12.3% | 16.5% |
| no-voice proxy | base.en | 0/120 | 0/12 | 0/40 | 1/8 | 0/35 | 37.6% | 56.7% |
| no-voice proxy | small.en | 0/120 | 0/12 | 0/40 | 0/8 | 0/35 | 21.9% | 41.7% |

- 0 missed of 120 means the real rate in this simulation is probably below 3%.
- The questions themselves were also heard better. A likely reason is that a known beginning helps Whisper; the
  streams and disturbances also differed between the two runs, so treat the size of the gain with care.
- After the phrase alone, a question may start within 8 s. After the system asks for a repeat, the repeat needs no phrase
  for 60 s, so talk in that minute can be taken for it.
- Another phrase can be given, but only this one was measured with the cutoff.
- The phrase must come first. Talk that runs into it without a 1.5 s pause hides it.

## Limits

- **Without the start phrase, talking to someone is answered too.** Any speech counts as a question.
- How well the phrase is recognised when really mouthed is unknown. If it is missed, the question is lost silently.
- **One-word replies are often missed.** With these settings, "yes" was found in 1 of 6 voices and "stop" in 1 or 2 of 6.
- Real swallowing, chewing and movement may look different and may fool Whisper into writing words. This is the first
  thing to record when there is a sensor: ten minutes of eating, drinking and walking without speaking.
- The detector was trained on ordinary speech. Whether it reacts to real silent mouthing is unknown.
- Replies in the earbud were not simulated. If the sensor picks them up, the system could answer itself.
