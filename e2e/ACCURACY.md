# How many questions are understood after training

2027-01-01. Trained on one speaker's silent recordings, the software now answers 83% of new math and English
questions correctly, against 67% before. Reproduce with `run_accuracy.py`; raw data in `results/accuracy_*.jsonl`.

**Everything here is simulated.** Three computer voices, turned into shaped noise, stand in for silent mouthing, sent
through a guessed sensor and the firmware's real code. A computer voice repeats itself more exactly than a person.
The scores compare versions of the software. They do not predict how well real mouthing will work.

"Before" is base.en trained as in the first training version. "After" is small.en with the new training settings and
the wider search. Each speaker was trained separately on the same 306 prompts, two takes each.

## Result

Scored once on 254 questions per speaker that were not used for training or for choosing settings: 141 math and
English questions, and 113 in varied wordings and subjects (`questions/varied_v1.txt`).

| Every word right | Math and English | Varied |
| --- | --- | --- |
| Plain base.en, no training | 12/423 | 17/339 |
| Before | 228/423 | 99/339 |
| Before, plus search | 237/423 | 112/339 |
| small.en, without search | 294/423 | 162/339 |
| **After** | **301/423** | **174/339** |
| After, plus repair (optional) | 301/423 | 202/339 |

| Word errors | Math and English | Varied |
| --- | --- | --- |
| Before | 14.5% | 31.2% |
| After | 8.0% | 15.2% |

The 141 math and English questions have answers that can be checked. Answered by the local backup model (Qwen3.5 4B):

| | Ask again below | Right | Asked again | Wrong answer |
| --- | --- | --- | --- | --- |
| Before | off | 284/423 | 21 | 118 |
| Before | 0.74 (default) | 271/423 | 63 | 89 |
| **After** | off | **351/423** | 6 | 66 |
| **After** | 0.74 (default) | **347/423** | 22 | 54 |
| After | 0.82 | 325/423 | 57 | 41 |
| After, plus repair | off | 344/423 | 6 | 73 |

Without asking again, that is 15.8 points more right answers (95% range 10.9 to 21.0, resampling questions).

## What changed

- **small.en is trained instead of base.en.** This is most of the gain. Training takes about 15 minutes per speaker
  on 4 cores of a recent server processor, and transcribing one question with the search about 2.5 s.
- **Gentler training.** The learning rate starts at 5e-4 and falls to zero over 4 epochs. On one voice and the
  tuning questions, word errors on everyday questions were 8.6%, against 15.7% when starting at 1e-3. That is one run each.
- **Wider search.** The receiver compares the 5 likeliest sentences instead of going word by word (`--beams`). The
  gain is small with a trained small.en and larger with weaker models.

## The ask-again cutoff

0.74 was chosen on untrained models. On the trained one it catches 49 of 167 badly misheard questions (more than 20%
of the words wrong) and repeats 16 of 595 good ones. It costs 4 right answers and removes 12 wrong ones, so it stays.
0.82 removes 25 wrong answers but costs 26 right ones, and asks again more than twice as often.

## Hands-free listening with a trained model

20 of the test questions per speaker, in one stream with 2.5 s between them, went through `listen` with that speaker's
trained small.en. All 60 were found, and 39 had every word right, the same number as when cut by hand.

## Tried without success

- **Letting the AI model repair an unsure question** from the recognizer's other readings. It got more of the varied
  questions word for word right, but on math and English 344 right answers against 351 without it (range of the change -3.8 to
  +0.7 points), and it needs one more model call. It was planned as a default and turned off after this score, so 351
  is the score of the better of two versions. `--repair` turns it on. A stronger model such as GPT may do better; it
  could not be tested here.
- **Giving the AI model all readings in the same prompt.** 95 right of 127 against 97, because the small model talked
  about the readings instead of answering.
- **A more varied recording list** with the same number of prompts (87 math prompts swapped for everyday questions).
  Everyday questions: 31/50 against 28/50 exactly right; math and English: 24/45 against 29/45. One voice, one run.
- **Hiding parts of each take while training** (`--augment`): no gain on the tuning questions.
- **Giving Whisper's decoder less of the trailing silence** to save time: word errors rose from 10% to 12%.

## Limits

- One simulated sensor setting (1.5 kHz bandwidth, 20 dB signal to noise) and three voices.
- Settings were chosen mostly on voice 100, which is also one of the three test voices, but on other questions.
- The varied questions were written by Claude for this test and have no checked answers.
- The cloud model (GPT) was not used, so the answer counts are for the offline backup.
- One-word replies such as "yes" are still often missed by hands-free listening. That was not worked on here.
