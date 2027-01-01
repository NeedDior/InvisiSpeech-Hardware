# Results on simulated recordings (2026-12-31)

**These numbers do not predict how well real silent mouthing will work.** The "speaker" is a computer voice whose sound is replaced by shaped noise, sent through a guessed sensor and the firmware's real code. That is close to whispering. A computer voice also repeats itself far more exactly than a person does, so it is easier to learn. The tests show that the training code works from recordings to a usable model, and which choices are worth trying first on real data.

Setup: Whisper base.en, three synthetic voices trained separately, 306 training prompts with two silent takes each. Scores come from the finished model files in the receiver's own engine. Per-voice numbers are in [`results/base_en.jsonl`](results/base_en.jsonl); `./run_simulation.sh` repeats the runs.

## Wrong words, average of three voices

| | Plain Whisper | Paper's mapper | LoRA, 40 prompts | LoRA, 120 prompts | LoRA, all 306 |
| --- | --- | --- | --- | --- | --- |
| Held-out prompts from the recording lists (33) | 57% | 20% | 21% | 15% | **9%** |
| New math and English questions (45) | 53% | 31% | 26% | 22% | **18%** |
| New everyday questions (50) | 62% | 54% | 36% | 32% | **28%** |

Every trained model beat plain Whisper for every voice, on the held-out prompts and on the 95 new questions, and each 95% range excludes zero.

## What this says

- **LoRA is the default.** It beat the paper's mapper for all three voices. The gap is widest on everyday questions, which are worded least like the training prompts. The paper only tested its mapper on 50 fixed commands.
- **The first recordings help most.** 40 prompts gave most of the gain. More prompts kept helping.
- **Open questions are still often misheard.** On the 95 new questions, 29% of transcripts were exactly right after training, against 2% before.
- **It must be the same person.** A model trained on voice 100 did not help voice 42 (54.1% to 53.8% wrong words).
- **Speaking the prompts aloud as well did not help** (two voices). On the held-out prompts, 7.8% and 7.2% without those takes, 7.8% and 6.8% with them. On the new questions, 15.9% and 24.6% without, 19.6% and 25.2% with. They can be skipped at first. The paper found that its two matching losses help, on real data, so this is worth checking again.
- **Hiding random parts of each take (`--augment`) made no clear difference** (two voices, better on some sets and worse on others), so it is off.
- **Very short commands stay hard.** "Quieter" and "Slower, please" were still wrong after training. There are only four commands in the test part, too few for a score.

**Update 2027-01-01:** these runs used a learning rate of 1e-3 without decay, up to 10 epochs. The default is now 5e-4, falling to zero over 4 epochs, which did better with small.en. small.en has been trained since; see [`e2e/ACCURACY.md`](../e2e/ACCURACY.md).

## Limits

- One simulated sensor setting (1.5 kHz bandwidth, 20 dB signal to noise), no swallowing, chewing or movement.
- One training run per setting, so small differences between settings mean little.
- small.en was not trained in these runs.
- Training took 14 to 23 minutes per voice on 4 CPU cores for all prompts, and 3 minutes for 40 prompts (one voice timed).
- The epoch is picked on dev prompts from the same lists, not on everyday questions.
