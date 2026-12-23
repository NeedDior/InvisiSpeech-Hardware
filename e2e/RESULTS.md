# Whole-system test results, 2026-12-23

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
