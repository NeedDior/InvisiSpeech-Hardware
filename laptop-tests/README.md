# Laptop tests: what can be measured before the hardware exists

A guided test page that runs on your own computer. It uses the real `receiver/` and `responder/` code, so what it measures is what the finished system will use.

## Start

1. Unzip the whole folder.
2. Windows: double-click `START-WINDOWS.bat`. If Windows shows a blue warning, choose **More info**, then **Run anyway**. Mac: double-click `START-MAC.command`. If macOS blocks it, open System Settings, Privacy & Security, and choose **Open Anyway**.
3. The test page opens in the browser. Follow steps 1 to 5.

The first start downloads Python and packages, and step 1 downloads about 900 MB of speech models. No administrator rights are needed. Everything is kept in one folder: `%LOCALAPPDATA%\InvisiSpeechTests` on Windows, `~/Library/Application Support/InvisiSpeechTests` on a Mac. Delete that folder to remove it all.

## What each step measures

| Step | Measures | Decides |
| --- | --- | --- |
| 1. Computer | Bluetooth Low Energy, secure pairing support, a live scan, sound outputs, Whisper base and small speed with 2 and 4 threads | Whether this computer can be the receiver, and which Whisper size is fast enough |
| 2. Whisper | 4 sentences in a normal voice, 14 whispered (5 of them long questions), 2 mouthed silently. Word errors for both Whisper sizes, on the microphone audio and on the same audio in the sensor board's format (8 kHz, 4-bit ADPCM) | How well whispers are read, and what the board's audio format costs |
| 3. AI score | The 58 math and English questions from `responder/eval` for GPT and the local model | Which model to use |
| 4. Hear answers | Clarity in your earbuds, and the whole chain with a free question: whisper, text, answer, voice, with the total wait | Whether the answers are clear and quick enough |
| 5. Results | A text report to copy | |

## What it cannot tell you

A microphone hears air. The planned sensor feels vibration through the body, so a good whisper score here says nothing about silent mouthing with the sensor. The silent sentences only check that Whisper does not invent words when there is nothing to hear.

## Privacy

- Recordings stay in the folder above, outside Desktop and Documents, which OneDrive or iCloud may upload. Step 5 has a delete button.
- The page is served on 127.0.0.1 only. Each call needs a random token, so other websites cannot reach it.
- The OpenAI key is kept in memory and is gone when the program closes. Nothing goes to OpenAI until you tick the box, and then only text.
- The report has the numbers and the kit's own sentences. It has no audio, no key and none of the questions you made up.

## How the numbers are made

- Word errors are counted after the responder's cleanup. Numbers, percent signs and units count as the words they stand for. Only the last good recording of each sentence counts. The interval is a 95% bootstrap over sentences, and with this few sentences it is wide.
- A recording that is silent, clipped or hardly louder than the room is sent back for a retry, and the report says how many were.
- The browser's noise suppression, echo cancellation and gain control are switched off, because they remove whispers.
- "Wait until sound" is Whisper time plus AI time plus the time to the first spoken sentence. Bluetooth adds roughly 0.1 to 0.3 s that a computer cannot see.

## Tests

```bash
pip install -r requirements.in pytest && python -m pytest -q
```

Tested on Linux with synthetic whispers through a real browser. The Windows and Mac start files have not yet been run on those systems. `python make_zip.py OUT.zip` builds the download.
