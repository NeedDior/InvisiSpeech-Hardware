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

Then set up the two LLMs. GPT answers first; the local model answers when the laptop is offline or the cloud call fails:

```bash
export OPENAI_API_KEY=...         # from platform.openai.com (Windows: setx OPENAI_API_KEY ...)
export INVISITALK_ALLOW_CLOUD=1   # your standing choice to send transcripts to OpenAI; or pass --allow-cloud
ollama pull qwen3.5:4b            # local backup, about 3 GB (https://ollama.com)
```

Without `INVISITALK_ALLOW_CLOUD=1` or `--allow-cloud`, nothing leaves the laptop and the local model answers everything.

## Use

```bash
python -m invisitalk say "Hello, this is a test."            # check the voice and the headphones
python -m invisitalk devices                                  # list outputs; pick one with --device
python -m invisitalk ask "what is the whether tomorrow"        # one turn
python -m invisitalk chat                                     # type transcripts, hear replies
python -m invisitalk respond ../receiver/recordings/*.json     # answer saved transcripts
python -m invisitalk follow ../receiver/recordings             # answer each new one as it appears
```

With the receiver, the live loop today is two terminals: `python -m invisirx record --transcribe` in one, and `python -m invisitalk follow recordings` in the other. A long question can be recorded in pieces: `follow` joins recordings that are less than 3 seconds apart, counted from the transcript, and answers after that pause (`--pause S` changes it, `--pause 0` answers each recording by itself). For hands-free use, run `python -m invisirx listen` instead of `record`: it finds each question by itself, and `follow` answers it at once, without the pause. A hands-free recording with nothing to answer in it stays silent instead of playing the "missed" tone.

`respond` and `follow` write a `response` block into each sidecar: what was heard, what the cleanup changed, what was sent to the LLM, the reply and the timings.

## LLM backends

| `--backend` | Runs | Leaves the laptop | Notes |
| --- | --- | --- | --- |
| `auto` (default) | GPT first, then the local Ollama model if GPT fails (offline, timeout, no credit) | Only with cloud allowed | Without cloud consent or without `OPENAI_API_KEY`, local only. Each turn records which model answered (`answered_by`). `--local-model` picks the backup. |
| `gpt` | OpenAI API, Responses endpoint, official `openai` SDK | **Yes** | Default `gpt-6.2-sol` at reasoning effort `low`, 15 s timeout, `store=False` so OpenAI does not keep the response for later retrieval. |
| `ollama` | Ollama at `http://127.0.0.1:11434` | No | Default `qwen3.5:4b`, thinking off (`--think on` for hard word problems, slower). Temperature 0, seed 0. |
| `openai` | Any local OpenAI-style server: llama.cpp `llama-server`, LM Studio, vLLM | No | `--llm-url http://127.0.0.1:8080/v1`. Key, if needed, from `$INVISITALK_LLM_API_KEY`. |
| `claude` | Anthropic Claude API | **Yes** | Optional, not used unless chosen. Needs `--allow-cloud`. |
| `echo` | Here | No | Repeats the request. For tests and voice checks. |

A cloud backend, or a server URL that is not a loopback address, is refused unless cloud use is allowed (`--allow-cloud` or `INVISITALK_ALLOW_CLOUD=1`). Transcripts of what someone mouthed are personal data, so sending them anywhere must be a deliberate choice.

The system prompt (`invisitalk/llm.py`) tells the model that its input is error-prone recognition of silent speech, to answer the most likely meaning, to ask one short confirming question instead of guessing when the text is marked low confidence or ambiguous, to use the calculator for any arithmetic, to be precise on English (spell letter by letter, give the corrected sentence), and to answer first in at most two short sentences. The last 6 turns are kept as context (`--history`), which helps resolve misheard words from the conversation.

### Why these default models (checked 2026-12-17)

| Model | Role | Price per million tokens (input / output) | Why |
| --- | --- | --- | --- |
| `gpt-6.2-sol` | Cloud, default | $2 / $10 | OpenAI's "go-to model for everyday work" ([model page](https://developers.openai.com/api/docs/models/gpt-6.2-sol)); reasoning cannot be turned off, so effort `low` keeps it quick. A typical turn is about 400 input and 50 output tokens, so roughly $0.001 per question. |
| `gpt-6.3-astra` | Cloud, strongest | $8 / $40 | `--llm-model gpt-6.3-astra` for harder questions, about 4 times the cost and slower. |
| `gpt-6-luna` | Cloud, cheapest | $0.10 / $0.50 | `--llm-model gpt-6-luna` if cost matters more than quality. |
| `qwen3.5:4b` | Local backup | free | Apache 2.0, runs on a laptop CPU in about 3 GB; its 2B sibling outscores Gemma 4 E2B on the one benchmark both publish ([comparison](https://tech-insider.org/gemma-4-vs-phi-4-mini-vs-qwen3-5-2026/)). |

Prices are from [BenchLM's OpenAI table](https://benchlm.ai/openai/api-pricing) and OpenAI's model page. Which model is best at *your* math and English questions is what `evalqa` measures.

## Math: exact, not guessed

Small models often get multi-digit arithmetic wrong, so the model never does the arithmetic itself:

1. **Plain spoken arithmetic is answered without any LLM.** "what's seventeen times twenty three", "15% of 80", "square root of 144", "a quarter of 360", "2 to the power of 10". The reply repeats the numbers it heard ("17 times 23 is 391.") so a misrecognized number is obvious. Exact fractions are used, so 0.1 plus 0.2 is 0.3, and inexact results say "about". Anything with words left over goes to the LLM instead, never to a guess. Low-confidence transcripts also go to the LLM, which can ask to confirm.
2. **Word problems use a calculator step.** The LLM writes `CALC: 3*4.25` lines; the stage evaluates them with a safe calculator (Python's `ast`, numbers, operators and math functions only, never `eval`, bounded exponents and factorials) and sends back `RESULT:` lines; then the LLM answers. Up to 3 rounds. A `CALC:` line is never spoken. This works with every backend.

`--no-direct-math` and `--no-calculator` turn these off, to measure what they add.

## Discreet by default

InvisiSpeech is meant to be unnoticeable, so the defaults are:

- Replies are one short sentence where possible, at most two, answer first. Long replies are cut at a sentence after 300 characters.
- Volume 0.6 of the system level (`--volume`). In-ear headphones leak less at lower levels.
- When nothing was understood, or the LLM is down, a soft 0.1 s tone plays instead of a spoken apology (`--spoken-cues` to hear words).
- Playback is refused on a device that looks like a loudspeaker (laptop speakers, HDMI, TV) so a reply is never heard by the room. Pass `--allow-speakers` to override. The check uses the device name, so a Bluetooth speaker with an unusual name may not be caught.
- Spelled words are read one letter at a time with short pauses; at normal speed the voice ran letters together and Whisper recovered only some of them.

The other half of being unnoticeable, a sensor and housing nobody can see, is the hardware track's job.

## Math and English benchmark

`eval/math_english_v1.jsonl` has 58 requests written the way the recognizer delivers them: 14 plain arithmetic, 18 word problems, 8 spelling, 6 definitions, 8 grammar and 4 vocabulary, 8 of them with typical recognition errors ("seventeen time twenty three", "you biquitous"). Each is graded automatically from the spoken reply.

```bash
python -m invisitalk evalqa --backend gpt --allow-cloud                              # gpt-6.2-sol (default cloud)
python -m invisitalk evalqa --backend gpt --allow-cloud --llm-model gpt-6.3-astra    # strongest GPT
python -m invisitalk evalqa --backend gpt --allow-cloud --llm-model gpt-6-luna       # cheapest GPT
python -m invisitalk evalqa --backend ollama                                         # local backup
python -m invisitalk evalqa --backend gpt --allow-cloud --no-calculator --no-direct-math   # what the math help adds
```

A full GPT run is 58 questions, under 10 cents with `gpt-6.2-sol`.

It writes `eval_out/qa_<backend>_<model>.md` and `.json`: accuracy per category, median words per reply (shorter is more discreet) and LLM latency.

Measured here (2026-12-17): the direct path answers **14 of 14** plain arithmetic items exactly with no LLM, in under 1 ms. It hands all 18 word problems and all English items to the LLM. Caveat: the arithmetic phrasing rules were written alongside this set, so 14/14 is not a held-out score; the word problems and English items are a fair test for any model. Model scores still need a run on the laptop: there is no OpenAI key in this environment, and local model downloads are blocked here.

## How noisy ASR text is handled

| Problem | What happens |
| --- | --- |
| Tags such as `[BLANK_AUDIO]`, `(music)`, `*sighs*`, `♪` | Removed |
| Whisper's stock phrases on silence or noise ("Thank you.", "Thanks for watching!", "you") when that is the whole text | Not sent to the LLM. The user hears "Sorry, I didn't catch that." (`--on-drop silent` turns this off.) Completely empty text stays silent. |
| Decoder loops ("set a timer set a timer set a timer") | Collapsed to one copy, marked low confidence. A normal "very very" is kept. |
| Very short text (1 to 2 words) | Marked low confidence |
| More than 5% of the audio lost on the BLE link (the receiver's `loss_ratio` and `reliable` fields) | Marked low confidence, with the loss percentage |
| Whisper was not sure (the receiver's `confidence` is below 0.74) | Not answered. The user hears the soft "missed" tone, or "Please say that again." with `--spoken-cues`. If the repeat within 60 s is unclear too, the LLM gets both versions, marked low confidence. A clear match with a command list skips this. `--ask-again-below C` changes the cutoff and 0 turns it off. How it was chosen: [`e2e/CONFIDENCE.md`](../e2e/CONFIDENCE.md) |
| Whisper was fairly sure, but had other readings of the same audio (`confidence` below 0.97, `others` in the sidecar) | Nothing by default. With `--repair`, the AI model first writes the request most likely meant, going by all readings, and that is answered. A repair that changes more than 40% of the words, or brings in a new number, is ignored. With the local model this got more words right but not more answers, so it is off; worth trying with GPT. See [`e2e/ACCURACY.md`](../e2e/ACCURACY.md) |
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

Not measured yet: GPT's and the local model's accuracy and latency (Ollama model downloads are blocked in the cloud sessions, so the `ollama` and `openai` backends are tested against a local fake server that speaks their protocol), a live GPT call (tested through the real `openai` SDK with a mocked HTTP transport), and playback on real headphones.

To measure on your laptop:

```bash
python -m invisitalk bench --backend ollama --whisper-check --independent   # needs receiver/models for --whisper-check
```

It writes `bench_out/bench.json` and `bench_out/bench.md`: LLM latency, time to the first sentence, outcomes, and how well Whisper understands the spoken replies.

## Privacy

- Whisper and TTS always run on the laptop. Only the recognized text of each question (and the last few turns of the conversation) goes to OpenAI, and only once you allow cloud use. Requests are sent with `store=False`. OpenAI's API data policy still applies to what it receives.
- Without cloud consent, everything including the LLM stays local. A note is printed on every run that sends text off the laptop.
- Nothing is logged unless you pass `--log turns.jsonl`. The log and the sidecar `response` blocks contain transcripts: keep them out of git and synced folders, as with the recordings.

## Tests

```bash
python -m pytest -q tests
```

| File | Covers |
| --- | --- |
| `test_math.py` | Spoken arithmetic, safe and exact calculator (injection attempts refused), number formatting, the `CALC` round trip, `CALC` never spoken, direct math skipping the LLM, the eval grader and an `evalqa` run |
| `test_textclean.py` | Tag removal, hallucination drops, loop collapse, low-confidence rules, command snapping, number-aware WER |
| `test_llm.py` | Loopback check, `--allow-cloud` refusals, GPT request shape (Responses API, effort, `store=False`), refusal and key errors through the real `openai` SDK with a mocked transport, fallback to the local model when GPT fails, `auto` respecting cloud consent and a missing key, Ollama and OpenAI-style request and reply against a local HTTP server, HTTP and connection errors, Claude request shape (effort, fallbacks, beta header) and refusal through the real SDK with a mocked transport |
| `test_pipeline.py` | Cleanup before the LLM, low-confidence marking, history trimming, noise not sent to the LLM, command modes, LLM outage spoken and logged, a full turn with speech and timings |
| `test_speech.py` | Markdown and emoji stripping, sentence splitting, deterministic TTS, WAV output, real-time player order and wake-up silence (with a stand-in audio device), the loudspeaker check, volume and tones |
| `test_cli.py` | `respond` writing sidecars, missing transcripts, `follow` answering only new and complete transcripts, refusal without `--allow-cloud`, unreachable server |
| `test_e2e.py` | TTS intelligibility through Whisper (sentences and spelled words), and the whole chain from a spoken question through the simulated link to a spoken reply. Needs the voice and `receiver/models` (or `$INVISIRX_MODELS`); skipped otherwise. |

## Next steps

- Run `evalqa` on the laptop with gpt-6.2-sol, gpt-6.3-astra and qwen3.5:4b, and confirm the default from accuracy, reply length and latency.
- An evaluation set of real silent-speech transcripts with what was meant, once recordings exist, to measure how often the LLM gets the intent right or asks to confirm.
