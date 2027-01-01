"""Whisper with a confidence value, on the same ONNX files transcribe.py uses.

sherpa-onnx 1.13.8 does not return Whisper's token probabilities, so this runs the exported encoder and
decoder directly with onnxruntime: log-mel features, encoder, then greedy decoding. The confidence of a
transcript is the geometric mean of its token probabilities (end-of-text included), between 0 and 1.

It measures how sure Whisper was, not whether the text is right: Whisper can be confidently wrong,
especially in heavy noise.
"""

from __future__ import annotations

import base64
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .protocol import SAMPLE_RATE_HZ
from .transcribe import DEFAULT_MODELS, WHISPER_RATE, model_files, sha256_files, split_at_pauses, to_whisper_input

N_FFT, HOP, N_MELS = 400, 160, 80
MAX_SAMPLES = 30 * WHISPER_RATE
# Whisper was trained on 30 s windows and drops the end of the text when the audio stops right after it.
# 8 s of silence is enough and much faster than padding to 30 s.
TAIL_SAMPLES = 8 * WHISPER_RATE
MAX_TOKENS = 200
CACHE_STEP = 64    # the decoder's memory grows by this many tokens at a time


@dataclass(frozen=True)
class Scored:
    text: str
    confidence: float | None   # None when nothing was decoded
    tokens: int                # how many tokens the confidence covers, for joining several transcripts
    others: tuple[str, ...] = ()   # the next best readings of the same audio, likeliest first (beam search only)


def mel_filters(rate: int = WHISPER_RATE, n_fft: int = N_FFT, n_mels: int = N_MELS) -> np.ndarray:
    """Triangular filters on the Slaney mel scale, area-normalised (what Whisper was trained with)."""
    def to_mel(f):
        return np.where(f < 1000, f * 3 / 200, 15 + np.log(np.maximum(f, 1e-9) / 1000) * 27 / np.log(6.4))

    def to_hz(m):
        return np.where(m < 15, m * 200 / 3, 1000 * np.exp((m - 15) * np.log(6.4) / 27))
    edges = to_hz(np.linspace(0.0, float(to_mel(np.array(rate / 2))), n_mels + 2))
    freqs = np.arange(n_fft // 2 + 1) * rate / n_fft
    rise = (freqs - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    fall = (edges[2:, None] - freqs) / (edges[2:] - edges[1:-1])[:, None]
    return np.maximum(0, np.minimum(rise, fall)) * (2 / (edges[2:] - edges[:-2]))[:, None]


def log_mel(x: np.ndarray, filters: np.ndarray) -> np.ndarray:
    """(80, frames) features, normalised as Whisper expects."""
    x = np.pad(np.asarray(x, np.float64), N_FFT // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP][:-1]
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)
    power = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2
    m = np.log10(np.maximum(filters @ power.T, 1e-10))
    return ((np.maximum(m, m.max() - 8) + 4) / 4).astype(np.float32)


def short_cache_decoder(path: Path) -> bytes:
    """The decoder file, accepting a memory shorter than Whisper's full 448 tokens.

    The exported model copies its whole memory several times for every token. Questions need about 30 tokens,
    so a short memory gives the same numbers in a fraction of the time. Only the declared sizes change.
    """
    import onnx
    m = onnx.load(str(path))
    for t in (*m.graph.input, *m.graph.output):
        if "self_" in t.name and t.name.endswith("_cache"):
            t.type.tensor_type.shape.dim[2].dim_param = "n_memory"
    return m.SerializeToString()


def log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max()
    return z - np.log(np.exp(z).sum())


class ScoredWhisper:
    """Drop-in for WhisperTranscriber: same `transcribe`, plus `transcribe_scored`."""

    engine = "onnxruntime whisper"

    def __init__(self, model: str = "base.en", models_dir: Path | None = None, int8: bool = True,
                 num_threads: int = 2, beams: int = 1):
        """beams: 1 = take the likeliest word each time; 5 = compare whole sentences, slower and more accurate."""
        try:
            import onnx  # noqa: F401
            import onnxruntime as ort
        except ImportError as e:
            raise RuntimeError("transcript confidence needs onnx and onnxruntime: pip install -r receiver/requirements.txt, "
                               "or use --no-confidence") from e
        if not model.endswith(".en"):
            raise ValueError(f"confidence supports the English models only (tiny.en, base.en, small.en), not {model}")
        enc, dec, tok = model_files(model, Path(models_dir or DEFAULT_MODELS), int8)
        self.beams = max(1, beams)
        self.model, self.model_sha256 = model, sha256_files([enc, dec, tok])
        o = ort.SessionOptions()
        o.intra_op_num_threads, o.inter_op_num_threads = num_threads, 1
        self._enc = ort.InferenceSession(str(enc), o, providers=["CPUExecutionProvider"])
        o.log_severity_level = 3       # no warning at every token that the memory is shorter than declared
        self._dec = ort.InferenceSession(short_cache_decoder(dec), o, providers=["CPUExecutionProvider"])
        meta = self._enc.get_modelmeta().custom_metadata_map
        self._layers, self._state = int(meta["n_text_layer"]), int(meta["n_text_state"])
        self._eot, self._no_ts = int(meta["eot"]), int(meta["no_timestamps"])
        self._prompt = [int(t) for t in meta["sot_sequence"].split(",")] + [self._no_ts]
        self._tokens = {}
        for line in tok.read_text(encoding="utf-8").splitlines():
            piece, _, number = line.rpartition(" ")
            self._tokens[int(number)] = base64.b64decode(piece)
        self._space = next(i for i, b in self._tokens.items() if b == b" ")
        self._filters = mel_filters()

    def _encode(self, x: np.ndarray):
        x = x[:MAX_SAMPLES]
        x = np.pad(x, (0, min(TAIL_SAMPLES, MAX_SAMPLES - len(x))))
        return self._enc.run(None, {self._enc.get_inputs()[0].name: log_mel(x, self._filters)[None]})

    def _empty(self) -> np.ndarray:
        return np.zeros((self._layers, 1, 0, self._state), np.float32)

    def _step(self, tokens: np.ndarray, k, v, cross, offset: int):
        """Feed `tokens` at position `offset`: (scores of the next token for each row, new k, new v)."""
        if offset + tokens.shape[1] > k.shape[2]:
            more = ((0, 0), (0, 0), (0, max(CACHE_STEP, tokens.shape[1])), (0, 0))
            k, v = np.pad(k, more), np.pad(v, more)
        names = [i.name for i in self._dec.get_inputs()]
        logits, k, v = self._dec.run(None, dict(zip(names, [tokens, k, v, *cross, np.array([offset], np.int64)])))
        return logits[:, -1].astype(np.float64), k, v

    def _decode(self, cross, forced: tuple[int, ...] = (),
                cutoff: float = -math.inf) -> tuple[bytes, list[float], list[float]]:
        """Greedy text after the `forced` tokens, its log-probabilities, and those of the forced tokens.
        Stops after the forced tokens when their mean is below `cutoff`."""
        k = v = self._empty()
        step, offset, out, logprobs, given = np.array([self._prompt], np.int64), 0, b"", [], []
        while len(logprobs) < MAX_TOKENS:
            scores, k, v = self._step(step, k, v, cross, offset)
            z = scores[0]
            z[self._eot + 1:] = -np.inf               # control tokens and timestamps are never text
            if not logprobs and not given:
                z[[self._space, self._eot]] = -np.inf  # Whisper's own rule: do not start with nothing
            lp = log_softmax(z)
            if len(given) == len(forced) > 0 and not logprobs and sum(given) / len(given) < cutoff:
                break
            if len(given) < len(forced):
                token = forced[len(given)]
                given.append(float(lp[token]))
            else:
                token = int(lp.argmax())
                logprobs.append(float(lp[token]))
                if token == self._eot:
                    break
                out += self._tokens.get(token, b"")
            offset += step.shape[1]
            step = np.array([[token]], np.int64)
        return out, logprobs, given

    def _search(self, cross, width: int, forced: tuple[int, ...] = ()) -> list[tuple[bytes, list[float]]]:
        """Beam search after the `forced` tokens: up to `width` finished texts with their log-probabilities,
        best total first."""
        k = v = self._empty()
        step, offset = np.array([[*self._prompt, *forced]], np.int64), 0
        live, done, wide = [(b"", [])], [], {}   # wide: the audio features, repeated for each number of live texts
        while live and offset < MAX_TOKENS:
            n = len(live)
            if n not in wide:
                wide[n] = [np.repeat(c, n, axis=1) for c in cross]
            scores, k, v = self._step(step, k, v, wide[n], offset)
            offset += step.shape[1]
            options = []
            for row, (text, lps) in enumerate(live):
                z = scores[row]
                z[self._eot + 1:] = -np.inf
                if not lps and not forced:
                    z[[self._space, self._eot]] = -np.inf
                lp = log_softmax(z)
                for token in np.argpartition(lp, -width)[-width:]:
                    options.append((sum(lps) + lp[token], row, int(token), float(lp[token])))
            options.sort(reverse=True)
            keep = []
            for _, row, token, lp in options[:width]:
                text, lps = live[row]
                if token == self._eot:
                    done.append((text, [*lps, lp]))
                else:
                    keep.append((row, token, text + self._tokens.get(token, b""), [*lps, lp]))
            # Totals only fall as a text grows, so nothing live below the worst kept text can still get in.
            done = sorted(done, key=lambda d: -sum(d[1]))[:width]
            if len(done) == width:
                keep = [h for h in keep if sum(h[3]) > sum(done[-1][1])]
            live = [(text, lps) for _, _, text, lps in keep]
            if live:
                rows = [h[0] for h in keep]
                k, v, step = k[:, rows], v[:, rows], np.array([[h[1]] for h in keep], np.int64)
        return done or live[:1]

    def _read(self, cross) -> list[tuple[str, list[float]]]:
        """Readings of one piece of audio with their token log-probabilities, best first. At least one."""
        found = self._search(cross, self.beams) if self.beams > 1 else [self._decode(cross)[:2]]
        return [(raw.decode("utf-8", "ignore").strip(), lps) for raw, lps in found]

    def encode_text(self, text: str) -> tuple[int, ...]:
        """Tokens for a short phrase, longest match first (the same as Whisper's own for common words)."""
        ids = {b: i for i, b in self._tokens.items() if i < self._eot}
        raw, out = text.encode(), []
        while raw:
            n = next(n for n in range(len(raw), 0, -1) if raw[:n] in ids)
            out.append(ids[raw[:n]])
            raw = raw[n:]
        return tuple(out)

    def transcribe_scored(self, pcm: np.ndarray, rate: int = SAMPLE_RATE_HZ) -> Scored:
        if len(pcm) == 0:
            return Scored("", None, 0)
        texts, logprobs, others = [], [], []
        pieces = split_at_pauses(pcm, rate)
        for piece in pieces:
            found = self._read(self._encode(to_whisper_input(piece, rate)))
            texts.append(found[0][0])
            logprobs += found[0][1]
            if len(pieces) == 1:
                others = [t for t, _ in found[1:] if t]
        return Scored(" ".join(t for t in texts if t), math.exp(sum(logprobs) / len(logprobs)), len(logprobs),
                      tuple(others))

    def transcribe_after(self, pcm: np.ndarray, phrase: str, cutoff: float,
                         rate: int = SAMPLE_RATE_HZ) -> tuple[float, Scored | None]:
        """How well the audio fits starting with `phrase`, and what follows it if that is at least `cutoff`.

        The fit is the mean log-probability Whisper gives the phrase's tokens: 0 is certain, -10 is no
        resemblance. This finds a badly heard phrase far more often than looking for it in the transcript.
        """
        if len(pcm) == 0:
            return -math.inf, None
        first, *others = split_at_pauses(pcm, rate)
        cross, tokens = self._encode(to_whisper_input(first, rate)), self.encode_text(" " + phrase)
        raw, logprobs, given = self._decode(cross, tokens, cutoff)
        fit = sum(given) / len(given)
        if fit < cutoff:
            return fit, None
        found = []
        if self.beams > 1:
            found = self._search(cross, self.beams, tokens)
            raw, logprobs = found[0]
        strip = lambda b: b.decode("utf-8", "ignore").lstrip(" ,.!?;:").rstrip()  # noqa: E731
        texts, alts = [strip(raw)], [] if others else [t for t in (strip(b) for b, _ in found[1:]) if t]
        for piece in others:
            text, lps = self._read(self._encode(to_whisper_input(piece, rate)))[0]
            texts.append(text)
            logprobs = logprobs + lps
        return fit, Scored(" ".join(t for t in texts if t), math.exp(sum(logprobs) / len(logprobs)), len(logprobs),
                           tuple(alts))

    def transcribe(self, pcm: np.ndarray, rate: int = SAMPLE_RATE_HZ) -> str:
        return self.transcribe_scored(pcm, rate).text
