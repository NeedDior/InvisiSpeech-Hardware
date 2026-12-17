#!/usr/bin/env bash
# Downloads offline TTS voices from the sherpa-onnx GitHub releases and checks SHA-256.
# Usage: ./fetch_models.sh [libritts_r|lessac|amy ...]   (default: libritts_r)
# Destination: $INVISITALK_MODELS or responder/models. Works with macOS's bash 3.2.
#
#   libritts_r  vits-piper-en_US-libritts_r-medium  904 speakers, 22 kHz, CC BY 4.0 data. Same file as sim/.
#   lessac      vits-piper-en_US-lessac-medium      1 speaker, 22 kHz. Blizzard 2013 data: research use only.
#   amy         vits-piper-en_US-amy-low            1 speaker, 16 kHz, smaller and faster. Mimic 3 data.
set -euo pipefail
DEST="${INVISITALK_MODELS:-$(cd "$(dirname "$0")" && pwd)/models}"
BASE=https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models
entry() {
  case "$1" in
    libritts_r) echo "vits-piper-en_US-libritts_r-medium 10dc268f3e371696d721486123e2705a9fc1faa113491979fde4d88dba1f1b1c" ;;
    lessac) echo "vits-piper-en_US-lessac-medium 9e3febfacf0abf4270172d2958bcec246032b7e88efc2720840cc80c93de334e" ;;
    amy) echo "vits-piper-en_US-amy-low c70f5284a09a7fd4ed203b39b2ff51cac1432b422b852eb647b481dade3cf639" ;;
    *) echo "unknown voice $1 (libritts_r, lessac, amy)" >&2; exit 1 ;;
  esac
}
check() { if command -v sha256sum >/dev/null; then sha256sum -c -; else shasum -a 256 -c -; fi; }
[ $# -eq 0 ] && set -- libritts_r
mkdir -p "$DEST" && cd "$DEST"
for v in "$@"; do
  set -- $(entry "$v")
  f="$1.tar.bz2"
  [ -f "$f" ] || curl -fL --retry 4 -o "$f" "$BASE/$f"
  echo "$2  $f" | check
  tar xjf "$f"
done
