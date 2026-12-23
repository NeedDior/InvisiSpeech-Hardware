#!/bin/bash
# Sets up a private Python for the tests and starts them. Works with macOS's bash 3.2.
# Everything goes to ~/Library/Application Support/InvisiSpeechTests; delete that folder to remove it all.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
[ -d "$here/laptop-tests" ] && here="$here/laptop-tests"
uv_version=0.14.0
fail() { echo; echo "Something went wrong: $1"; echo "Check the internet connection and start again."; exit 1; }

case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) target=aarch64-apple-darwin; sha=9f29a3f22aff771cb5695eb5e3f77e359177e6d09ea0278b0aa3928ec6b63fb1 ;;
  Darwin-x86_64) target=x86_64-apple-darwin; sha=07fdb9ee2c47f75a690aa112499a47795d16f4d4c6003e1fb039d129a7f75f45 ;;
  Linux-x86_64) target=x86_64-unknown-linux-gnu; sha=5ef099434875a9c9178db4c6d058b829f9b0619aaf9258ee38dec848acc216b9 ;;
  *) fail "this computer type is not supported" ;;
esac
if [ "$(uname -s)" = Darwin ]; then data="$HOME/Library/Application Support/InvisiSpeechTests"
else data="${XDG_DATA_HOME:-$HOME/.local/share}/InvisiSpeechTests"; fi
tools="$data/tools/uv-$uv_version"; venv="$data/venv"
export UV_PYTHON_INSTALL_DIR="$data/python" UV_CACHE_DIR="$data/cache"
mkdir -p "$tools"

if [ ! -x "$tools/uv" ]; then
  echo "Getting the installer..."
  tgz="$data/uv.tar.gz"
  curl -fsSL --retry 4 -o "$tgz" "https://github.com/astral-sh/uv/releases/download/$uv_version/uv-$target.tar.gz" || fail "download failed"
  got="$( (shasum -a 256 "$tgz" 2>/dev/null || sha256sum "$tgz") | cut -d' ' -f1)"
  [ "$got" = "$sha" ] || { rm -f "$tgz"; fail "the installer download is damaged"; }
  tar xzf "$tgz" -C "$tools" --strip-components 1
  rm -f "$tgz"
fi

echo "Preparing Python (a few minutes the first time)..."
[ -x "$venv/bin/python" ] || "$tools/uv" venv --quiet --managed-python --python 3.13 "$venv" || fail "Python could not be set up"
"$tools/uv" pip install --quiet --python "$venv/bin/python" --only-binary :all: --require-hashes -r "$here/requirements.lock" || fail "the needed packages could not be installed"

cd "$here"
export PYTHONPATH="$here"
exec "$venv/bin/python" -m labtest "$@"
