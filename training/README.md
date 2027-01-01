# Training on your own silent speech

This adapts Whisper to one person. It takes the recordings made by the receiver's `collect` command and writes a new Whisper model that every receiver command can use through `--model`. Everything runs on your computer and no recording leaves it.

New code, MIT licence (`training/LICENSE`). The original repository files keep CC BY-NC-ND 4.0.

**It has only been tried on simulated recordings.** No sensor exists yet. See [RESULTS.md](RESULTS.md) for what those tests do and do not show.

## Install

After the receiver is installed (see [`receiver/README.md`](../receiver/README.md)), in the same Python environment:

```bash
cd training
pip install -r requirements.txt
```

PyTorch is only needed for training, not for using the trained model.

## Use, once the sensor works

```bash
cd receiver
python -m invisirx collect                     # mouth the prompts silently
python -m invisirx collect --mode voiced       # optional: the same prompts spoken aloud

cd ../training
python -m invisitrain train --name mine-base.en
python -m invisitrain compare --name mine-base.en
```

`compare` scores the new model and the plain one on prompts that were kept out of training, and says "better", "worse" or "no clear difference" with a 95% range. Use the new model only if it says better:

```bash
cd ../receiver
python -m invisirx record --seconds 30 --transcribe --model mine-base.en
```

In the responder, pass it as `--whisper-model mine-base.en`.

The confidence cutoff that makes the assistant ask again (`--ask-again-below`, 0.74) was set for plain Whisper. In simulation it was still reasonable after training, see [`e2e/ACCURACY.md`](../e2e/ACCURACY.md). Check it on real recordings.

**Use `--base small.en` if the computer can spare the time.** In simulation it understood far more questions than `base.en` ([`e2e/ACCURACY.md`](../e2e/ACCURACY.md)). Training took about 15 minutes instead of 5 on 4 cores of a recent server processor; expect longer on a laptop.

Useful options: `--method mapper` uses the paper's method, `--max-prompts 100` trains on fewer prompts to see whether more recording would help, `--modes silent,whisper` also trains on whispered takes.

## Try it without a sensor

```bash
cd receiver && ./fetch_models.sh base.en tts && cd ../training
python -m invisitrain simulate --out runs/voice100 --voice 100
python -m invisitrain train --name sim-base.en --data runs/voice100 --include-simulated
python -m invisitrain compare --name sim-base.en --data runs/voice100 --include-simulated
```

`simulate` needs `make` and a C++ compiler, because it runs the firmware's real code. Never use a model trained on simulated takes for real recordings.

## How it works

| | `lora` (default) | `mapper` |
| --- | --- | --- |
| Idea | small changes inside Whisper's encoder | the paper's residual mapper (Section 4.3) after the encoder |
| Trained numbers (base.en) | 442,368 | 526,337 |
| Can change | how the sound is read | one 20 ms frame of the encoder's output at a time |

Whisper's own weights stay frozen during training in both cases. Both use the paper's three losses: predict the right text, and, for prompts that were also spoken aloud, pull the average silent features towards the spoken ones. Two details the paper leaves open are set here: averages skip the silence that is added for Whisper, and the feature loss is a mean over dimensions so that it does not drown the text loss.

- **No leaks.** The collector's split is by prompt, so a test prompt is never trained on, not even in another mode. Simulated takes are ignored unless `--include-simulated` is given.
- **No harm by default.** Plain Whisper is the starting candidate. If training never beats it on the dev prompts, no model is written.
- **Same model files.** Weights are read from the ONNX files the receiver already uses, and the result is written back in that format, so nothing else is downloaded.
- **Traceable.** `training.json` in the model folder records the settings, the takes used, and hashes of the base model and the dataset manifest. Existing models are never overwritten.

Tests: `python -m pytest` in this folder (needs `base.en`; about 1 minute).
