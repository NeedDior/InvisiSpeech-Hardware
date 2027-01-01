# Whole-system test without hardware

Runs the full software path, from a spoken question to a spoken answer, on one computer:

```
offline voice -> vibration + noise model -> firmware v0.2 C++ core -> simulated BLE -> receiver -> Whisper
   (stand-in)        (a guess)                 (real code)            (stand-in)       (real)     (real)
-> cleanup, exact math, LLM + calculator -> offline voice -> WAV or output device
        (real)                                  (real)
```

The person, the sensor and the radio are simulated, so the accuracy figures show whether the software
works. They do not predict accuracy for silent speech. Results so far: `RESULTS.md`.

## Setup

Python 3.12+ and g++. From the repository root:

```bash
pip install -r receiver/requirements.txt -r responder/requirements.txt -r sim/requirements.txt
receiver/fetch_models.sh base.en small.en
responder/fetch_models.sh
ollama pull qwen3.5:4b      # only for `answer` and `chunks`
```

## Run

```bash
cd e2e
python -m pytest            # about 1 minute, no LLM needed
python run_faults.py        # packet loss and silence, about 4 minutes
python run_questions.py hear                      # about 8 minutes on 4 cores
python run_questions.py answer --asr small.en     # needs Ollama
python run_questions.py chunks --asr small.en --conditions clear vibration
python run_questions.py pause  --asr small.en --conditions clear vibration
python run_questions.py report
```

`run_confidence.py` measures how well Whisper's confidence spots misheard questions; see `CONFIDENCE.md`.

`run_handsfree.py` measures hands-free listening on long streams with chewing, coughing and other noises between
the questions; see `HANDS_FREE.md`. It needs `receiver/fetch_models.sh vad`.

`run_limits.py` compares sensor quality, recognizers, packet loss and ways of asking on 150 held-out questions
(`make`, `hear`, `answer`, `report`; several hours in all). Whisper medium.en, turbo and
`sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8` come from the k2-fsa/sherpa-onnx `asr-models` release; unpack them in
one folder and pass it with `--models`.

`run_accuracy.py` trains on three simulated speakers and counts how many unseen questions are understood and answered
(`data`, `train`, `hear`, `answer`, `report`; about 5 hours in all); see `ACCURACY.md`. It needs the training requirements.
Start Ollama with `OLLAMA_NUM_PARALLEL=2`, so that the repair step and the answer each keep their prompt in memory.

Do not run anything heavy next to `answer`: the local model slows down a lot when it shares the CPU.
Output goes to `runs/` (not committed). New code, MIT licence (`LICENSE`).
