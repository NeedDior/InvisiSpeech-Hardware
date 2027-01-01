#!/usr/bin/env bash
# Downloads Whisper ONNX models from the sherpa-onnx GitHub releases and checks SHA-256.
# Usage: ./fetch_models.sh [tiny.en|base.en|small.en|vad|tts ...]   (default: base.en)
# vad = the speech detector for `listen` (Silero VAD, under 1 MB).
# tts = the offline piper voice used only by `collect --simulate tts` (about 80 MB).
# Destination: $INVISIRX_MODELS or receiver/models. Same files and hashes as sim/fetch_models.sh.
# Works with the bash 3.2 that ships with macOS.
set -euo pipefail
DEST="${INVISIRX_MODELS:-$(cd "$(dirname "$0")" && pwd)/models}"
BASE=https://github.com/k2-fsa/sherpa-onnx/releases/download
sha_for() {
  case "$1" in
    tiny.en) echo 2bd6cf965c8bb3e068ef9fa2191387ee63a9dfa2a4e37582a8109641c20005dd ;;
    base.en) echo 475bc7052ce299c007f6d5d5407ba8601f819a2867f6eecee510ed17df581542 ;;
    small.en) echo 0cdba2b8aaab69e04847f3427cc9709574112e67913a1a84b7fec3a8729faa9a ;;
    tts) echo 10dc268f3e371696d721486123e2705a9fc1faa113491979fde4d88dba1f1b1c ;;
    vad) echo 9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6 ;;
    *) echo "unknown model $1 (tiny.en, base.en, small.en, vad, tts)" >&2; exit 1 ;;
  esac
}
check() { if command -v sha256sum >/dev/null; then sha256sum -c -; else shasum -a 256 -c -; fi; }
[ $# -eq 0 ] && set -- base.en
mkdir -p "$DEST" && cd "$DEST"
for m in "$@"; do
  sha=$(sha_for "$m")
  if [ "$m" = vad ]; then
    mkdir -p silero-vad
    [ -f silero-vad/silero_vad.onnx ] || curl -fL --retry 4 -o silero-vad/silero_vad.onnx "$BASE/asr-models/silero_vad.onnx"
    echo "$sha  silero-vad/silero_vad.onnx" | check
    continue
  fi
  if [ "$m" = tts ]; then f=vits-piper-en_US-libritts_r-medium.tar.bz2; url="$BASE/tts-models/$f"
  else f="sherpa-onnx-whisper-$m.tar.bz2"; url="$BASE/asr-models/$f"; fi
  [ -f "$f" ] || curl -fL --retry 4 -o "$f" "$url"
  echo "$sha  $f" | check
  tar xjf "$f"
done
