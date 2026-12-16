"""Simulated signal chain from the mouth to the laptop.

    speech (16 kHz float) -> [vibration model] -> [sensor noise] -> PDM level
      -> firmware front end (pair-average 16k->8k, DC removal, x10 gain, clip)
      -> IMA ADPCM -> 200-byte BLE packets -> [packet loss] -> host decode (8 kHz int16)

Everything marked GUESS is an assumption to be replaced by bench measurements
once the VPU14DB01A and XIAO hardware are on the bench.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import signal

from . import adpcm

FS_IN = 16000
FS_BLE = 8000
PACKET_BYTES = 200            # one notification = 400 samples = 50 ms at 8 kHz
SAMPLES_PER_PACKET = PACKET_BYTES * 2


@dataclass
class ChannelConfig:
    # --- vibration / bone-conduction model (GUESS) ---
    # Bone/tissue conduction is commonly reported to attenuate speech above ~1-2 kHz.
    # Modelled as a Butterworth low-pass. None = no low-pass (air-mic reference).
    bc_lowpass_hz: float | None = 1500.0
    bc_lowpass_order: int = 4
    bc_highpass_hz: float = 80.0
    # "whisper" = replace the voice source with noise via LPC (proxy for unvoiced
    # articulation). It does NOT model truly silent speech with no airflow.
    excitation: str = "voiced"          # "voiced" | "whisper"
    # --- sensor noise (GUESS) ---
    snr_db: float | None = 20.0         # white noise relative to speech RMS; None = none
    # --- level into the firmware (GUESS: raw PDM RMS before the x10 gain) ---
    pdm_rms_dbfs: float = -36.0
    # --- firmware front end (from the sketch) ---
    firmware_gain: float = 10.0
    wrap_predictor: bool = True         # reproduce int16 wrap bug in the sketch
    # --- radio ---
    packet_loss: float = 0.0            # long-run fraction of 200-byte notifications lost
    # Mean loss-burst length in packets. 1 = independent losses. BLE retransmits at the
    # link layer, so real losses come in bursts (device queue overflow, a stalled stack,
    # a disconnect); >1 uses a two-state (Gilbert) model with the same long-run loss.
    loss_burst_packets: float = 1.0
    framed: bool = False                # True = v0.2-style header (seq + ADPCM state)
    seed: int = 0
    extra: dict = field(default_factory=dict)


def whisperize(x: np.ndarray, fs: int, order: int = 18, rng: np.random.Generator | None = None) -> np.ndarray:
    """Replace the voiced excitation with white noise, keeping the LPC envelope.

    Frame-wise LPC (25 ms, 50% overlap, Hann OLA). Output level matches input frame RMS.
    """
    rng = rng or np.random.default_rng(0)
    n = int(0.025 * fs)
    hop = n // 2
    win = np.hanning(n)
    out = np.zeros(len(x) + n)
    xp = np.concatenate([x, np.zeros(n)])
    for start in range(0, len(x), hop):
        fr = xp[start:start + n] * win
        e = np.sqrt(np.mean(fr ** 2))
        if e < 1e-6:
            continue
        r = np.correlate(fr, fr, "full")[n - 1:n + order]
        r[0] *= 1.0 + 1e-6
        try:
            a = _levinson(r, order)
        except np.linalg.LinAlgError:
            continue
        noise = rng.standard_normal(n)
        y = signal.lfilter([1.0], a, noise) * win
        ey = np.sqrt(np.mean(y ** 2)) + 1e-12
        out[start:start + n] += y * (e / ey)
    return out[:len(x)]


def _levinson(r: np.ndarray, order: int) -> np.ndarray:
    a = np.zeros(order + 1)
    a[0] = 1.0
    err = r[0]
    for i in range(1, order + 1):
        acc = r[i] + np.dot(a[1:i], r[i - 1:0:-1])
        k = -acc / err
        a[1:i] = a[1:i] + k * a[i - 1:0:-1]
        a[i] = k
        err *= 1.0 - k * k
        if err <= 0:
            raise np.linalg.LinAlgError("unstable LPC")
    return a


def active_rms(x: np.ndarray, fs: int, frame_s: float = 0.02, floor_db: float = 35.0) -> float:
    """RMS over 20 ms frames within floor_db of the loudest frame (a simple speech-activity gate)."""
    n = int(frame_s * fs)
    m = len(x) // n
    if m == 0:
        return float(np.sqrt(np.mean(x ** 2)))
    e = np.mean(x[:m * n].reshape(m, n) ** 2, axis=1)
    keep = e >= e.max() * 10 ** (-floor_db / 10)
    return float(np.sqrt(np.mean(e[keep])))


def loss_mask(n: int, loss: float, burst: float, rng: np.random.Generator) -> np.ndarray:
    """True = packet lost. Independent if burst <= 1, else a two-state Markov chain whose
    bursts have mean length `burst` and whose long-run loss rate is `loss`."""
    if loss <= 0:
        return np.zeros(n, bool)
    if burst <= 1:
        return rng.random(n) < loss
    p_exit = 1.0 / burst                        # P(lost -> received)
    p_enter = loss * p_exit / (1.0 - loss)      # P(received -> lost), keeps the stationary loss rate
    out = np.zeros(n, bool)
    state = rng.random() < loss
    for i in range(n):
        out[i] = state
        state = (rng.random() >= p_exit) if state else (rng.random() < p_enter)
    return out


def vibration_model(x: np.ndarray, cfg: ChannelConfig, rng: np.random.Generator) -> np.ndarray:
    """Speech (16 kHz float, any level) -> simulated sensor signal at the PDM level."""
    y = x.astype(np.float64)
    if cfg.excitation == "whisper":
        y = whisperize(y, FS_IN, rng=rng)
    sos = [signal.butter(2, cfg.bc_highpass_hz, "highpass", fs=FS_IN, output="sos")]
    if cfg.bc_lowpass_hz:
        sos.append(signal.butter(cfg.bc_lowpass_order, cfg.bc_lowpass_hz, "lowpass", fs=FS_IN, output="sos"))
    for s in sos:
        y = signal.sosfilt(s, y)
    # Level and SNR are set from the active-speech RMS, not the whole clip, so the
    # silence padding does not make short commands hotter and cleaner than long sentences.
    rms = active_rms(y, FS_IN) + 1e-12
    y = y / rms * (10 ** (cfg.pdm_rms_dbfs / 20) * 32768)
    if cfg.snr_db is not None:
        sig_rms = active_rms(y, FS_IN)
        y = y + rng.standard_normal(len(y)) * sig_rms / 10 ** (cfg.snr_db / 20)
    return np.clip(np.round(y), -32768, 32767).astype(np.int16)  # PDM driver gives int16


def firmware_frontend(pdm16k: np.ndarray, gain: float = 10.0) -> np.ndarray:
    """Pair-average decimation, one-pole DC removal, gain, clip, int16 cast (as the sketch)."""
    p = pdm16k.astype(np.int32)
    n = len(p) // 2 * 2
    # C integer division of (a+b)/2 truncates toward zero
    s = np.fix((p[0:n:2] + p[1:n:2]) / 2).astype(np.int32)
    out = np.empty(len(s), dtype=np.int16)
    dc = np.float32(0.0)
    for i, v in enumerate(s):
        dc = np.float32(dc * np.float32(0.995) + np.float32(v) * np.float32(0.005))
        x = (np.float32(v) - dc) * np.float32(gain)
        x = min(32767.0, max(-32768.0, float(x)))
        out[i] = int(x)  # (int16_t) cast truncates toward zero
    return out


@dataclass
class Packet:
    seq: int
    payload: bytes
    predictor: int   # ADPCM state *before* this packet (only sent if framed)
    step_index: int


def packetize(pcm8k: np.ndarray, wrap_predictor: bool = True) -> list[Packet]:
    state = adpcm.AdpcmState()
    packets = []
    n = len(pcm8k) // SAMPLES_PER_PACKET * SAMPLES_PER_PACKET  # partial last packet never sent
    for seq, start in enumerate(range(0, n, SAMPLES_PER_PACKET)):
        pred, idx = state.predictor, state.step_index
        codes = adpcm.encode(pcm8k[start:start + SAMPLES_PER_PACKET], state, wrap_predictor)
        packets.append(Packet(seq, adpcm.pack(codes), pred, idx))
    return packets


def host_receive(packets: list[Packet], framed: bool, wrap_predictor: bool = True) -> np.ndarray:
    """Decode received packets.

    Unframed (today's firmware): the host cannot see gaps, so it decodes the byte
    stream as if nothing was lost. The output is shorter and the decoder state is wrong.
    Framed: the host sees the sequence gap, inserts silence, and reloads ADPCM state.
    """
    if not packets:
        return np.zeros(0, dtype=np.int16)
    if not framed:
        codes = adpcm.unpack(b"".join(p.payload for p in packets))
        return adpcm.decode(codes, adpcm.AdpcmState(), wrap_predictor)
    out = []
    expected = 0
    for p in packets:
        if p.seq > expected:
            out.append(np.zeros((p.seq - expected) * SAMPLES_PER_PACKET, dtype=np.int16))
        st = adpcm.AdpcmState(p.predictor, p.step_index)
        out.append(adpcm.decode(adpcm.unpack(p.payload), st, wrap_predictor))
        expected = p.seq + 1
    return np.concatenate(out)


def simulate(speech16k: np.ndarray, cfg: ChannelConfig) -> tuple[np.ndarray, dict]:
    """Full chain. Returns the host's decoded 8 kHz int16 signal and some stats."""
    rng = np.random.default_rng(cfg.seed)
    # pad 0.5 s so the last packet carries speech, not the end of the utterance
    pad = np.zeros(FS_IN // 2)
    pdm = vibration_model(np.concatenate([pad, speech16k, pad]), cfg, rng)
    pcm8k = firmware_frontend(pdm, cfg.firmware_gain)
    clipped = float(np.mean(np.abs(pcm8k.astype(np.int32)) >= 32767))
    packets = packetize(pcm8k, cfg.wrap_predictor)
    keep = ~loss_mask(len(packets), cfg.packet_loss, cfg.loss_burst_packets, rng)
    received = [p for p, k in zip(packets, keep) if k]
    out = host_receive(received, cfg.framed, cfg.wrap_predictor)
    stats = {"clip_frac": clipped, "packets": len(packets), "lost": int((~keep).sum())}
    return out, stats
