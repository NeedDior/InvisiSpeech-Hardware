"""Downloads the speech models (same files and SHA-256 values as the two fetch_models.sh scripts).

Done in Python because Windows has no bash. Nothing is unpacked before its hash matches.
"""

from __future__ import annotations

import hashlib
import shutil
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
MODELS = {
    "voice": ("tts-models/vits-piper-en_US-libritts_r-medium.tar.bz2",
              "10dc268f3e371696d721486123e2705a9fc1faa113491979fde4d88dba1f1b1c"),
    "base.en": ("asr-models/sherpa-onnx-whisper-base.en.tar.bz2",
                "475bc7052ce299c007f6d5d5407ba8601f819a2867f6eecee510ed17df581542"),
    "small.en": ("asr-models/sherpa-onnx-whisper-small.en.tar.bz2",
                 "0cdba2b8aaab69e04847f3427cc9709574112e67913a1a84b7fec3a8729faa9a"),
}


def folder(name: str, root: Path) -> Path:
    return root / Path(MODELS[name][0]).name.removesuffix(".tar.bz2")


def installed(name: str, root: Path) -> bool:
    return folder(name, root).is_dir()  # moved into place only after a complete unpack


def _download(url: str, dest: Path, sha: str, progress) -> None:
    h = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60) as r, open(dest, "wb") as f:
        total, done = int(r.headers.get("Content-Length") or 0), 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            h.update(chunk)
            done += len(chunk)
            progress(done, total)
    if h.hexdigest() != sha:
        raise RuntimeError(f"download of {dest.name} is damaged (SHA-256 does not match)")


def _keep(member: tarfile.TarInfo, dest: str):
    # The Whisper archives also hold full-precision weights and test clips the kit never opens.
    if member.name.endswith("er.onnx") and "whisper" in member.name or "/test_wavs" in member.name:
        return None
    return tarfile.data_filter(member, dest)


def fetch(name: str, root: Path, progress=lambda done, total: None, tries: int = 4) -> Path:
    if installed(name, root):
        return folder(name, root)
    root.mkdir(parents=True, exist_ok=True)
    for old in root.glob("part-*"):  # left behind when the program was closed during a download
        shutil.rmtree(old, ignore_errors=True)
    path, sha = MODELS[name]
    with tempfile.TemporaryDirectory(dir=root, prefix="part-", ignore_cleanup_errors=True) as td:
        arc = Path(td) / Path(path).name
        for i in range(tries):
            try:
                _download(f"{BASE}/{path}", arc, sha, progress)
                break
            except (OSError, RuntimeError):
                if i == tries - 1:
                    raise
                time.sleep(2 ** i)
        progress(0, 0)  # unpacking, which has no measurable progress
        with tarfile.open(arc) as t:
            t.extractall(Path(td) / "x", filter=_keep)
        shutil.move(str(Path(td) / "x" / folder(name, root).name), folder(name, root))
    return folder(name, root)
