#!/usr/bin/env bash
# Downloads the offline models from the sherpa-onnx GitHub releases and checks SHA-256.
# Usage: ./fetch_models.sh [dest]   (default: sim/models)
set -euo pipefail
DEST="${1:-$(dirname "$0")/models}"
BASE=https://github.com/k2-fsa/sherpa-onnx/releases/download
mkdir -p "$DEST" && cd "$DEST"
while read -r sha path; do
  f=$(basename "$path")
  [ -f "$f" ] || curl -fL --retry 4 -o "$f" "$BASE/$path"
  echo "$sha  $f" | sha256sum -c -
  tar xjf "$f"
done <<'LIST'
2bd6cf965c8bb3e068ef9fa2191387ee63a9dfa2a4e37582a8109641c20005dd asr-models/sherpa-onnx-whisper-tiny.en.tar.bz2
475bc7052ce299c007f6d5d5407ba8601f819a2867f6eecee510ed17df581542 asr-models/sherpa-onnx-whisper-base.en.tar.bz2
0cdba2b8aaab69e04847f3427cc9709574112e67913a1a84b7fec3a8729faa9a asr-models/sherpa-onnx-whisper-small.en.tar.bz2
10dc268f3e371696d721486123e2705a9fc1faa113491979fde4d88dba1f1b1c tts-models/vits-piper-en_US-libritts_r-medium.tar.bz2
LIST
