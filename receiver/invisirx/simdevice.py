"""A simulated InvisiSpeech v0.2 device, for testing the receiver with no hardware.

`SimulatedDevice` behaves like firmware v0.2 as seen from the laptop:

* Packets follow protocol/PACKET_FORMAT_v2.md. They come from a Python encoder
  (`encode_stream`, IMA ADPCM with the v0.2 clamp) or, for bit-exact tests, from
  the firmware's own C++ streaming core via firmware/invisispeech_v02_tests'
  stream_harness (`packets_from_firmware_core`).
* Security as in the default build: reading info or subscribing to audio on an
  unpaired link fails with AuthenticationRequired. Pairing needs the 6-digit
  passkey the device "prints on serial" (`device.serial_passkey`). Bonds persist.
* Streaming starts on subscribe (new stream, STREAM_START, seq 0) and stops on
  unsubscribe or disconnect, paced in real time or faster. Like the firmware, the
  info counters restart with every stream. After a reconnect the audio continues
  from where the last stream stopped (it does not replay from the start).
* Like the firmware fix in PR 2, STREAM_START stays on the first packet that is
  actually delivered (with GAP). `Faults.legacy_start_flag=True` reproduces the
  old firmware, which lost the flag when the first send failed.
* Fault injection: device-side drops (next packet gets GAP), laptop-stack drops
  (no flag, only a seq jump), a failed first packet (the STREAM_START bug found
  in review), random disconnects, and small MTUs.

`SimLink` is the laptop side of the simulated radio; it has the same interface
as link.BleakLink.
"""

from __future__ import annotations

import asyncio
import secrets
import struct
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .link import AuthenticationRequired, LinkError
from .protocol import INFO_BYTES, SAMPLE_RATE_HZ, pv

_HDR = struct.Struct("<BBHIhBBH")
_INFO = struct.Struct("<BBBBHHHHIIII")


# ----------------------------------------------------------- encoder ----
def _adpcm_encode(pcm: np.ndarray, pred: int, idx: int) -> tuple[list[int], int, int]:
    codes = []
    for s in np.asarray(pcm, dtype=np.int64):
        step = pv.STEP_TABLE[idx]
        diff = int(s) - pred
        code = 0
        if diff < 0:
            code, diff = 8, -diff
        t = step
        if diff >= t:
            code |= 4
            diff -= t
        t >>= 1
        if diff >= t:
            code |= 2
            diff -= t
        t >>= 1
        if diff >= t:
            code |= 1
        delta = step >> 3
        if code & 4:
            delta += step
        if code & 2:
            delta += step >> 1
        if code & 1:
            delta += step >> 2
        pred = pred - delta if code & 8 else pred + delta
        pred = max(-32768, min(32767, pred))  # v0.2: clamp in a wide type, no int16 wrap
        idx = max(0, min(88, idx + pv.INDEX_ADJUST[code & 7]))
        codes.append(code)
    return codes, pred, idx


def payload_for_mtu(att_mtu: int, preferred: int = 200) -> int:
    """Same rule as the firmware's streamer_payload_for_mtu."""
    room = max(2, min(att_mtu - 3 - pv.HEADER_BYTES, 230, preferred))
    return room & ~1


def encode_stream(pcm8k: np.ndarray, att_mtu: int = 247, clip_flags: bool = True) -> list[bytes]:
    """8 kHz int16 -> list of v2 packets for one stream (seq and sample_index from 0)."""
    spp = payload_for_mtu(att_mtu) * 2
    pcm8k = np.asarray(pcm8k, dtype=np.int16)
    pred, idx = 0, 0
    out = []
    for seq, start in enumerate(range(0, len(pcm8k), spp)):
        chunk = pcm8k[start:start + spp]
        flags = pv.FLAG_STREAM_START if seq == 0 else 0
        if clip_flags and np.any((chunk == 32767) | (chunk == -32768)):
            flags |= pv.FLAG_CLIPPED
        codes, pred2, idx2 = _adpcm_encode(chunk, pred, idx)
        if len(codes) % 2:
            codes.append(0)
        payload = bytes((codes[i] | (codes[i + 1] << 4)) for i in range(0, len(codes), 2))
        out.append(_HDR.pack(2, flags, seq & 0xFFFF, start, pred, idx, 0, len(chunk)) + payload)
        pred, idx = pred2, idx2
    return out


def packets_from_firmware_core(pcm16k: np.ndarray, harness: Path, gain: float = 1.0,
                               payload: int = 200) -> tuple[list[bytes], np.ndarray]:
    """Run the firmware's C++ streaming core (stream_harness from PR 2's tests) on 16 kHz input.

    Returns (packets, the firmware's own decode of them as int16 at 8 kHz).
    """
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        np.asarray(pcm16k, dtype="<i2").tofile(td / "in.raw")
        subprocess.run([str(harness), str(td / "in.raw"), str(td / "out.bin"), str(gain), str(payload),
                        str(td / "dec.raw")], check=True, capture_output=True)
        blob = (td / "out.bin").read_bytes()
        dec = np.fromfile(td / "dec.raw", dtype="<i2")
    packets, i = [], 0
    while i < len(blob):
        (n,) = struct.unpack_from("<H", blob, i)
        packets.append(blob[i + 2:i + 2 + n])
        i += 2 + n
    return packets, dec


def decode_reference(packets: list[bytes]) -> np.ndarray:
    """Lossless decode of a packet list (ground truth for tests)."""
    return np.concatenate([pv.decode_packet(pv.parse_packet(p)) for p in packets])


# ------------------------------------------------------------ device ----
@dataclass
class Faults:
    device_drop_prob: float = 0.0     # device fails to queue a packet -> next one carries GAP
    device_burst_len: int = 1         # packets lost per device-side event (queue overflow is bursty)
    host_drop_prob: float = 0.0       # laptop stack drops a delivered notification (seq jump, no GAP)
    fail_first_packet: bool = False   # first packet of a stream fails to send
    legacy_start_flag: bool = False   # old firmware: STREAM_START lost with that packet (PR 2 finding 1)
    disconnect_after_packets: int | None = None
    connect_failures: int = 0         # next N connect() calls raise (BLE flakiness during reconnect)
    connect_failure_exc: type = LinkError
    seed: int = 0


@dataclass
class SimulatedDevice:
    audio8k: np.ndarray | None = None          # source audio; looped while streaming if loop=True
    packets: list[bytes] | None = None         # or pre-built packets (e.g. from the firmware core)
    security_mode: int = 2                     # 0 open, 1 just works, 2 LESC passkey
    att_mtu: int = 247
    gain: float = 10.0
    speed: float = 1.0                         # 1 = real time; larger = faster
    loop: bool = False
    faults: Faults = field(default_factory=Faults)
    bonded: set = field(default_factory=set)
    serial_passkey: str | None = None          # what the firmware would print on USB serial
    serial_log: list[str] = field(default_factory=list)
    # counters reported in the info characteristic
    packets_sent: int = 0
    packets_failed: int = 0
    samples_missing: int = 0
    samples_clipped: int = 0
    cursor: int = 0                            # 8 kHz samples of audio8k already streamed (before reconnects)
    address: str = "SIM:00:00:00:00:01"

    def __post_init__(self):
        self._rng = np.random.default_rng(self.faults.seed)
        self.sent_log: list[bytes] = []        # every packet the device generated, before host drops

    def info_bytes(self, connected: bool, streaming: bool) -> bytes:
        spp = payload_for_mtu(self.att_mtu) * 2 if streaming else 0
        return _INFO.pack(2, 0, 2, self.security_mode, SAMPLE_RATE_HZ, spp, self.att_mtu if connected else 0,
                          int(round(self.gain * 100)), self.packets_sent, self.packets_failed,
                          self.samples_missing, self.samples_clipped)

    def start_pairing(self) -> str:
        self.serial_passkey = f"{secrets.randbelow(1_000_000):06d}"
        self.serial_log.append(f"PAIRING PASSKEY: {self.serial_passkey}  <- type this on the laptop")
        return self.serial_passkey

    def reset_counters(self) -> None:
        """firmware streamer_start() clears its stats on every subscribe."""
        self.packets_sent = self.packets_failed = self.samples_missing = self.samples_clipped = 0

    def stream_packets(self) -> list[bytes]:
        if self.packets is not None:
            return list(self.packets)
        if self.audio8k is None:
            raise ValueError("SimulatedDevice needs audio8k or packets")
        return encode_stream(self.audio8k[self.cursor:], self.att_mtu)


class SimLink:
    """Laptop side of the simulated radio. Same interface as link.BleakLink."""

    def __init__(self, device: SimulatedDevice, host_id: str = "laptop-1",
                 passkey_entry: Callable[[], str] | None = None):
        self.device = device
        self.host_id = host_id
        # How the "user" types the passkey. Default: read it off the simulated serial monitor.
        self.passkey_entry = passkey_entry or (lambda: device.serial_passkey or "")
        self.on_disconnect: Callable[[], None] | None = None
        self._connected = False
        self._encrypted = False
        self._task: asyncio.Task | None = None
        self.peer = "SimulatedDevice InvisiSpeech-v02"

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def device_address(self) -> str:
        return self.device.address

    async def connect(self) -> None:
        f = self.device.faults
        if f.connect_failures > 0:
            f.connect_failures -= 1
            raise f.connect_failure_exc("simulated connect failure")
        self._connected = True
        # A bonded host re-encrypts automatically on reconnect; Just Works / open need nothing.
        self._encrypted = self.host_id in self.device.bonded or self.device.security_mode == 0

    def _require_security(self) -> None:
        if not self._connected:
            raise LinkError("not connected")
        if self.device.security_mode != 0 and not self._encrypted:
            raise AuthenticationRequired("ATT error 0x05: insufficient authentication")

    async def pair(self) -> None:
        if not self._connected:
            raise LinkError("not connected")
        if self.device.security_mode == 0:
            return
        if self.device.security_mode == 1:
            self._encrypted = True
            self.device.bonded.add(self.host_id)
            return
        expected = self.device.start_pairing()
        typed = self.passkey_entry()
        self.device.serial_passkey = None
        if typed != expected:
            self.device.serial_log.append("Pairing failed, status 0x84")
            raise AuthenticationRequired("pairing failed: passkey mismatch")
        self._encrypted = True
        self.device.bonded.add(self.host_id)
        self.device.serial_log.append("Pairing succeeded, bond stored")

    async def read_info(self) -> bytes:
        self._require_security()
        return self.device.info_bytes(True, self._task is not None and not self._task.done())

    async def start_audio(self, callback: Callable[[bytes], None]) -> None:
        self._require_security()
        if self._task and not self._task.done():
            return
        self._task = asyncio.create_task(self._stream(callback))

    async def _stream(self, callback: Callable[[bytes], None]) -> None:
        dev, f = self.device, self.device.faults
        dev.reset_counters()
        period = (payload_for_mtu(dev.att_mtu) * 2 / SAMPLE_RATE_HZ) / dev.speed
        pending_gap = False
        pending_start = False
        sent_this_conn = 0
        loop = asyncio.get_running_loop()
        t_next = loop.time()
        while True:
            pkts = dev.stream_packets()
            burst_left = 0
            for k, p in enumerate(pkts):
                if not self._connected:
                    return
                t_next += period  # absolute schedule, like the device's 8 kHz clock
                await asyncio.sleep(max(0.0, t_next - loop.time()))
                p = bytearray(p)
                n = struct.unpack_from("<H", p, 12)[0]
                dev.sent_log.append(bytes(p))
                device_fail = (k == 0 and f.fail_first_packet) or burst_left > 0 or (
                    f.device_drop_prob and self._rng_random() < f.device_drop_prob)
                if dev.audio8k is not None and dev.packets is None and n:
                    dev.cursor += n  # this audio is gone whether or not the packet gets out
                if device_fail:
                    burst_left = (burst_left - 1) if burst_left > 0 else f.device_burst_len - 1
                    dev.packets_failed += 1
                    pending_gap = True
                    if p[1] & pv.FLAG_STREAM_START and not f.legacy_start_flag:
                        pending_start = True  # firmware keeps STREAM_START for the next delivered packet
                    continue
                if pending_gap:
                    p[1] |= pv.FLAG_GAP  # the firmware marks the next packet that does go out
                    pending_gap = False
                if pending_start:
                    p[1] |= pv.FLAG_STREAM_START
                    pending_start = False
                dev.packets_sent += 1
                if p[1] & pv.FLAG_CLIPPED:
                    dev.samples_clipped += n
                sent_this_conn += 1
                if not (f.host_drop_prob and self._rng_random() < f.host_drop_prob):
                    callback(bytes(p))
                if f.disconnect_after_packets and sent_this_conn >= f.disconnect_after_packets:
                    f.disconnect_after_packets = None  # once
                    await self._drop_connection()
                    return
            if not dev.loop:
                return
            dev.cursor = 0

    def _rng_random(self) -> float:
        return float(self.device._rng.random())

    async def _drop_connection(self) -> None:
        self._connected = False
        self._encrypted = False
        if self.on_disconnect:
            self.on_disconnect()

    async def stop_audio(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None

    async def disconnect(self) -> None:
        await self.stop_audio()
        self._connected = False
        self._encrypted = False

    async def wait_stream_done(self) -> None:
        if self._task:
            try:
                await self._task
            except asyncio.CancelledError:
                pass


def info_len_ok(data: bytes) -> bool:
    return len(data) >= INFO_BYTES
