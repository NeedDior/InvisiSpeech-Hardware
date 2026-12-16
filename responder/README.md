# InvisiSpeech response stage (v0.1)

Takes what the receiver's Whisper step recognized, sends it to an LLM, and speaks the reply through the laptop's audio output, which is your Bluetooth headphones when they are connected. It needs no sensor, so it can be built and measured before the hardware arrives.

```
receiver (invisirx) ──transcript + loss──> textclean ──> [commands] ──> LLM backend ──> text_for_speech ──> TTS ──> headphones
  WAV + JSON sidecar                        noise, loops,   optional       local by        no markdown,      sherpa-onnx, sentence
                                            hallucinations  closed set     default         short replies     by sentence
```

This is new code under the MIT licence (see `LICENSE`). No file from the original repository is copied or modified (that repository is CC BY-NC-ND 4.0).

## Install

Python 3.12 or newer (tested on 3.13).

```bash
cd responder
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt -c requirements-lock.txt
./fetch_models.sh                                   # TTS voice, about 75 MB, SHA-256 checked
```

On Linux, playback also needs PortAudio: `sudo apt install libportaudio2`. macOS and Windows wheels of `sounddevice` include it.

Then pick an LLM. The default backend is a local [Ollama](https://ollama.com) server, so nothing leaves the laptop:

```bash
ollama pull llama3.2:3b          # or any chat model you prefer; pass it with --llm-model
```

## Use

```bash
python -m invisitalk say "Hello, this is a test."            # check the voice and the headphones
python -m invisitalk devices                                  # list outputs; pick one with --device
python -m invisitalk ask "what is the whether tomorrow"        # one turn
python -m invisitalk chat                                     # type transcripts, hear replies
python -m invisitalk respond ../receiver/recordings/*.json     # answer saved transcripts
python -m invisitalk follow ../receiver/recordings             # answer each new one as it appears
```

With the receiver, the live loop today is two terminals: `python -m invisirx record --transcribe` in one, and `python -m invisitalk follow recordings` in the other. Each recording gets its reply when the receiver writes its transcript. Real-time segmentation inside one recording (voice activity detection while streaming) is the next step.

`respond` and `follow` write a `response` block into each sidecar: what was heard, what the cleanup changed, what was sent to the LLM, the reply and the timings.

## LLM backends

| `--backend` | Runs | Leaves the laptop | Notes |
| --- | --- | --- | --- |
| `ollama` (default) | Ollama at `http://127.0.0.1:11434` | No | `--llm-model`, default `llama3.2:3b`. Temperature 0, seed 0 for repeatable replies. |
| `openai` | Any local OpenAI-style server: llama.cpp `llama-server`, LM Studio, vLLM | No | `--llm-url http://127.0.0.1:8080/v1`. Key, if needed, from `$INVISITALK_LLM_API_KEY`. |
| `claude` | Anthropic Claude API | **Yes** | Needs `--allow-cloud`. Sign in with `ant auth login` or set `ANTHROPIC_API_KEY`. Default model `claude-opus-5-5` at effort `low`; `--llm-model claude-haiku-5-5` is faster and cheaper. Refusal fallbacks are on. |
| `echo` | Here | No | Repeats the request. For tests and voice checks. |

A server URL that is not a loopback address is refused unless you pass `--allow-cloud`, the same as the `claude` backend. Transcripts of what someone mouthed are personal data, so sending them anywhere must be a deliberate choice.

The system prompt (`invisitalk/llm.py`) tells the model that its input is error-prone recognition of silent speech, to answer the most likely meaning, to ask one short confirming question instead of guessing when the text is marked low confidence or ambiguous, and to answer in one to three plain spoken sentences. The last 6 turns are kept as context (`--history`), which helps resolve misheard words from the conversation.

## How noisy ASR text is handled

| Problem | What happens |
| --- | --- |
| Tags such as `[BLANK_AUDIO]`, `(music)`, `*sighs*`, `♪` | Removed |
| Whisper's stock phrases on silence or noise ("Thank you.", "Thanks for watching!", "you") when that is the whole text | Not sent to the LLM. The user hears "Sorry, I didn't catch that." (`--on-drop silent` turns this off.) Completely empty text stays silent. |
| Decoder loops ("set a timer set a timer set a timer") | Collapsed to one copy, marked low confidence. A normal "very very" is kept. |
| Very short text (1 to 2 words) | Marked low confidence |
| More than 5% of the audio lost on the BLE link (the receiver's `loss_ratio` and `reliable` fields) | Marked low confidence, with the loss percentage |
| Close to a known command (`--commands file`) | Replaced by that command ("turn of the lights" becomes "turn off the lights"). `--commands-only` answers only commands, which matches the paper's closed-set setup. See `commands.example.txt`. |

Low-confidence text reaches the LLM as `[low-confidence transcript: very short, 12% of the audio was lost]` followed by the text, so it can ask to confirm.

## Speech output

- Engine: sherpa-onnx 1.13.8 with a Piper VITS voice, the same engine and version as `sim/` and `receiver/`. Runs on the CPU, offline.
- Default voice: `vits-piper-en_US-libritts_r-medium`, speaker 0 (CC BY 4.0 training data, the file `sim/` already uses). `fetch_models.sh lessac` or `amy` adds single-speaker voices (lessac's data is for research use only). Choose with `--voice` and `--speaker`.
- The reply is synthesized one sentence at a time and the first sentence starts playing while the rest is synthesized.
- 0.25 s of silence goes first, because many Bluetooth headphones mute the start of a stream while they wake up.
- `--deterministic` sets the VITS noise to 0, so the same text gives the same samples every time. That suits experiments; the default sounds more natural.
- `--out-wav file.wav` (or a folder) saves replies instead of playing them.

On Bluetooth: this stage only plays audio and never opens the laptop's microphone, so the headphones stay in their high-quality A2DP profile. If another app opens the headset microphone, most headphones drop to the low-quality call profile until it is closed. Bluetooth adds roughly 100 to 300 ms of output latency that the laptop cannot measure.

## Measured without hardware (2026-12-16, cloud CPU, 4 cores)

| What | Result |
| --- | --- |
| Whisper base.en transcribing the default voice's replies (8 natural sentences, 16 kHz) | 1.4% WER for speaker 0; 10 other speakers 0 to 9% |
| First sentence synthesized (time before audio can start), echo backend | median 0.09 s, max 0.13 s |
| Spoken question (another TTS voice) through the simulated device and BLE link with 2% device-side loss, Whisper base.en, `respond`, spoken reply, Whisper again | Passes (`tests/test_e2e.py`) |
| `bench` with the echo backend: 12 scripted noisy transcripts | 10 answered, 2 dropped as noise (both correctly) |

Not measured yet: a real local LLM (Ollama model downloads are blocked in the cloud sessions, so the `ollama` and `openai` backends are tested against a local fake server that speaks their protocol), a live Claude call (tested through the real SDK with a mocked HTTP transport), and playback on real headphones.

To measure on your laptop:

```bash
python -m invisitalk bench --backend ollama --whisper-check --independent   # needs receiver/models for --whisper-check
```

It writes `bench_out/bench.json` and `bench_out/bench.md`: LLM latency, time to the first sentence, outcomes, and how well Whisper understands the spoken replies.

## Privacy

- Default path is fully local: Whisper, the LLM (Ollama) and TTS all run on the laptop.
- The `claude` backend and non-local servers need `--allow-cloud`, and a note is printed on every run that uses them.
- Nothing is logged unless you pass `--log turns.jsonl`. The log and the sidecar `response` blocks contain transcripts: keep them out of git and synced folders, as with the recordings.

## Tests

```bash
python -m pytest -q tests
```

| File | Covers |
| --- | --- |
| `test_textclean.py` | Tag removal, hallucination drops, loop collapse, low-confidence rules, command snapping, number-aware WER |
| `test_llm.py` | Loopback check, `--allow-cloud` refusals, Ollama and OpenAI-style request and reply against a local HTTP server, HTTP and connection errors, Claude request shape (effort, fallbacks, beta header) and refusal through the real SDK with a mocked transport |
| `test_pipeline.py` | Cleanup before the LLM, low-confidence marking, history trimming, noise not sent to the LLM, command modes, LLM outage spoken and logged, a full turn with speech and timings |
| `test_speech.py` | Markdown and emoji stripping, sentence splitting, deterministic TTS, WAV output, real-time player order and wake-up silence (with a stand-in audio device) |
| `test_cli.py` | `respond` writing sidecars, missing transcripts, `follow` answering only new and complete transcripts, refusal without `--allow-cloud`, unreachable server |
| `test_e2e.py` | TTS intelligibility through Whisper, and the whole chain from a spoken question through the simulated link to a spoken reply. Needs the voice and `receiver/models` (or `$INVISIRX_MODELS`); skipped otherwise. |

## Next steps

- Run `bench` on the laptop with a local model and with Claude, and pick the default from latency and answer quality.
- Live mode in the receiver: voice-activity segmentation while streaming, calling `Responder.handle` directly.
- An evaluation set of real silent-speech transcripts with what was meant, once recordings exist, to measure how often the LLM gets the intent right or asks to confirm.
