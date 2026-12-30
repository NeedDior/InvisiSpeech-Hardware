# Whole-system test results

Round 2 (2026-12-28) comes first; round 1 (2026-12-23) follows.

# Round 2: what limits the no-voice result

**All of this is simulated.** The person is a synthetic voice, and the sensor is a filter and noise model nobody has
measured. "No-voice proxy" means that voice made breathy, cut off above 1.5 kHz, with noise 20 dB below the speech.
It is not silent mouthing. Use these numbers to compare settings, not to predict how well the device will work.

150 new questions (80 math, 70 English) and ten voices, none used before. Reports and raw data:
`results/report_limits.md`, `results/limits_*.jsonl`. Commands: `run_limits.py`.

## Correct answers, local model

| Input | Math /80 | English /70 | All /150 | Asked to repeat | Wrong answer |
| --- | --- | --- | --- | --- | --- |
| Typed | 79 | 68 | 147 | 0 | 3 |
| Vibration model, Whisper small.en | 67 | 32 | 99 | 11 | 40 |
| No-voice proxy, small.en | 53 | 17 | 70 | 16 | 64 |
| No-voice proxy, Whisper turbo | 62 | 21 | 83 | 14 | 53 |
| No-voice proxy, turbo and Parakeet both shown to the model | 46 | 18 | 64 | 58 | 28 |
| No-voice proxy with a better sensor (2.5 kHz, 30 dB), Parakeet | 69 | 47 | 116 | 6 | 28 |

Showing the model two transcripts did not make it more accurate, but it halved the wrong answers: when the two
disagreed, it usually asked again.

## The sensor matters more than the recognizer

Losing the voice alone costs little (9% word errors, small.en). So does the 1.5 kHz limit alone (18%) or the noise alone
(13%). Together they give 36%. Larger recognizers barely help: small.en 36%, medium.en 35%, turbo 33%, and
Parakeet 0.6B 38% at under half the time of small.en.

Word errors for the no-voice proxy, Parakeet, by what the sensor delivers:

| Bandwidth | 10 dB | 20 dB | 30 dB |
| --- | --- | --- | --- |
| 1.0 kHz | 73% | 56% | 43% |
| 1.5 kHz | 58% | 38% | 23% |
| 2.5 kHz | 42% | 19% | 11% |
| 4.0 kHz (the link's limit) | 34% | 13% | 8% |

On the real sensor, measure these two things first: how high in frequency speech is still above the noise, and by how
many dB. Going from 1.5 kHz and 20 dB to 2.5 kHz and 30 dB took correct answers from about half to 116 of 150.

## How the question is asked

English questions that hang on one word are the weak spot. For 64 of them, no-voice proxy, turbo:

| Wording | Key word heard | Answered correctly |
| --- | --- | --- |
| "what does candid mean" | 27 | 19 |
| Same, slower (0.7 speed) | 34 | not scored |
| Same, said twice | 33 | not scored |
| "can you please tell me what the word candid means" | 36 | not scored |
| "what does candid mean as in a candid photo" | 52 | 33 |

Adding an everyday phrase is the best improvement found, and it costs nothing. The phrase also repeats the word, but
repetition alone gave only 33. Shorter questions do worse: 54% word errors up to 5 words, 16% above 12 (turbo; the
short ones are also mostly English vocabulary).

## Packet loss (Parakeet)

| | No loss | 10% lost | 30% lost |
| --- | --- | --- | --- |
| Vibration model | 13% | 25% | 48 to 50% |
| No-voice proxy | 38% | 49% | 71% |

Single losses and bursts of five were about equally harmful.

## Bugs found and fixed

1. **The assistant's voice paused inside numbers.** "250" could sound like "2, 150". Numbers now reach the voice as
   words. The same voice plays the person in these tests, so round 1's math scores were slightly too low (11 of its 32
   short math questions have a number of three or more digits). Round 1 was not re-run.
2. **Irregular words came out wrong, letter by letter** ("T-E-A-C-H-E-D"). The spelling rule in the prompt caused it.
   On 30 English questions written after the fix: 30 right, against 23 with the old prompt.
3. **"67 + 88" was ignored** because it contained no letters.
4. **Garbled questions got invented answers.** The prompt now says to ask again. It helps only partly: see the "wrong
   answer" column.

Before the fixes: typed 138, vibration 83 of 150. Fixes 2 to 4 were prompted by answers to these same 150 questions,
so the "after" scores are not strictly held out; the 30 fresh questions are. The grader is strict: at least two of the
three typed "wrong" answers are right ("30 cents" for 0.30 dollars).

## Only the real sensor can show

- Whether silent mouthing on the outside of the skin gives any usable signal.
- Its real bandwidth and noise, so which cell of the table above applies.
- Accuracy for a real person, real Bluetooth, real headphones. GPT itself is also still untested.

# Round 1, 2026-12-23

PRs 1 to 5 combined (no merge conflicts), run end to end without hardware. Raw data: `results/`.

## What was real and what was a stand-in

| Stage | In this test |
| --- | --- |
| Person speaking | Stand-in: six synthetic voices |
| Vibration sensor | Stand-in: the filter and noise model from `sim/` (a guess until measured) |
| Firmware v0.2 | Real C++ streaming code, compiled for the PC. Not run on the board |
| Bluetooth link | Stand-in: simulated pairing, loss and disconnects |
| Receiver, Whisper | Real |
| Cleanup, exact math, calculator | Real |
| Local AI model | Real: Ollama 0.40.25, Qwen3.5 4B Q4_K_M from Docker's model catalogue (not Ollama's own copy) |
| GPT | Not tested. Only our code and OpenAI's SDK, against a fake server |
| Speech output | Real voice; played through a virtual audio device, not Bluetooth headphones |

## Questions, start to finish

58 short questions and 10 long ones (19 to 109 words), Whisper small.en, local model.

| Input | Word errors | Short math | Short English | Long questions |
| --- | --- | --- | --- | --- |
| Typed, no speech (ceiling for this model) | 0% | 31/32 | 22/26 | 6/10 |
| Clear speech | 6.0% | 28/32 | 17/26 | 10/10 |
| Vibration model | 16.3% | 26/32 | 10/26 | 9/10 |
| No-voice proxy (closest to mouthing) | 41.3% | 11/32 | 7/26 | 4/10 |

- Single English words suffer most: one misheard word is the whole question ("synonym" became "cinnamon").
- With garbled input the model usually answers something made up instead of asking again.
- Whisper small.en made about half the word errors of base.en on short questions through the vibration model
  (17.8% against 34.5%). base.en is still the receiver's default.
- Time to first sound, 4 cloud CPU cores, no GPU: 0.2 s for exact math; for the local model 7 s median, up to
  38 s for long questions. This excludes Whisper and will differ on a laptop.
- The grader is strict: "G. O. N. E." for the past participle of "go" counts as wrong. The calculator fixes below
  were made after seeing answers to these same questions, so the math scores are not held out. The 12 answers
  that involved a failed or contradicted calculation were re-run after the last fix; the others were unaffected.

## Long questions in chunks

Each long question recorded as 3 or 4 separate pieces, 10 questions as clear speech and 10 through the vibration
model.

| | Correct |
| --- | --- |
| Before: every piece answered by itself | 9/19 (one case cut off by a time limit) |
| Now: `follow` joins the pieces and answers once, after a 3 s pause | 17/20 |

Before, the assistant guessed from half a question and then stuck to its guess. `--pause S` changes the wait and
`--pause 0` turns joining off. The pause counts from the transcript of the last piece.

In a live run at normal speed, with a link drop inside the second piece, pauses of 3 s and 8 s both gave one joined
question. The 3 s run was close: restarting the `record` command took 2 to 3 s with the simulated link. A real
Bluetooth connection takes longer, so until recording is continuous, use `--pause 8` or record the whole question
in one go. One recording can now be any length.

## Faults

| Fault | Result |
| --- | --- |
| Packet loss 0 to 10% | Word errors stay near 10%; most transcripts at 9% measured loss are marked uncertain |
| Bursts, 15% lost | Word errors 21%; none badly wrong without a mark |
| Sensor noise only, 12 recordings | 12 of 12 ignored |
| 60 and 70 minute streams with 0.5% loss | Every sample accounted for, one recording, replay identical |
| Link drop mid-question | Was answered as two questions. Fixed |
| Recording over 30 s | The end, often the question itself, was silently lost. Fixed |
| GPT rejects, rate-limits or errors | Local model answers |
| GPT hangs | Took 32 s to switch to the local model. The wait is now capped at about 16 s (calculated, not timed) |
| Headphones gone | Reported as answered, with no sound. Now reported as not played |

## Bugs fixed here

1. "One hundred and twenty five times four" was answered 200. "Five times five times five" was cut to "five times
   five". "100 plus 10 percent" was answered 100.1. The first two are now exact; the third goes to the model.
2. Whisper stops at 30 s without an error. Longer recordings are now cut at pauses.
3. A link drop splits a recording into files; the response stage now joins them and marks the text uncertain.
4. The loudspeaker check ran only at start-up. It now runs before every reply, because computers switch to their
   speakers when headphones disconnect. Two gaps remain: a drop in the middle of a reply, and Linux, where the
   output is often just called "default".
5. The model sometimes said a different number from the calculator's result (17.2 became 8.64). Such replies are now
   retried, then replaced by the calculator's number.
6. The calculator now understands the ways the local model refers to earlier results ("20 - RESULT").
7. Long questions recorded in pieces are joined, as described above.
8. `--history 0` kept the whole conversation instead of none of it.
9. The grader did not understand "seventeen dollars and twenty cents".

## Still open

- Real silent mouthing, the real sensor, the board, a real radio, real headphones, and GPT itself.
- There is no hands-free listening yet: every question is a recording started and stopped at the keyboard.
