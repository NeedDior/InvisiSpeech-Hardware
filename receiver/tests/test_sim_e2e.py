"""Whole receive path (pairing, security policy, streaming, faults, reconnect, files)
against the simulated v0.2 device."""

import asyncio
import json

import numpy as np
import pytest

from invisirx.link import AuthenticationRequired, BleakLink
from invisirx.protocol import AUDIO_CHAR_UUID, INFO_CHAR_UUID, SERVICE_UUID
from invisirx.record import RecordOptions, SecurityPolicyError, open_secure, record
from invisirx.simdevice import Faults, SimLink, SimulatedDevice, decode_reference, encode_stream


def quiet(_msg):
    pass


async def _wait_done(link):
    while True:
        await asyncio.sleep(0.02)
        if link._task is not None and link._task.done() and link.is_connected:
            return


def run_record(link, tmp_path, **kw):
    opts = RecordOptions(out_dir=tmp_path, stem="t", status_interval_s=999, **kw)
    return asyncio.run(record(link, opts, until=_wait_done(link), say=quiet))


def test_unpaired_device_refuses_info_and_audio(audio):
    dev = SimulatedDevice(audio8k=audio)
    link = SimLink(dev)

    async def go():
        await link.connect()
        with pytest.raises(AuthenticationRequired):
            await link.read_info()
        with pytest.raises(AuthenticationRequired):
            await link.start_audio(lambda b: None)
    asyncio.run(go())


def test_no_auto_pairing_when_disabled(audio):
    link = SimLink(SimulatedDevice(audio8k=audio))
    with pytest.raises(AuthenticationRequired):
        asyncio.run(open_secure(link, RecordOptions(pair_if_needed=False), quiet))


def test_wrong_passkey_fails_and_does_not_bond(audio):
    dev = SimulatedDevice(audio8k=audio)
    link = SimLink(dev, passkey_entry=lambda: "000000" if dev.serial_passkey != "000000" else "111111")
    with pytest.raises(AuthenticationRequired):
        asyncio.run(open_secure(link, RecordOptions(), quiet))
    assert not dev.bonded
    assert "Pairing failed" in dev.serial_log[-1]


def test_bond_is_reused_without_new_passkey(audio):
    dev = SimulatedDevice(audio8k=audio)
    asyncio.run(open_secure(SimLink(dev), RecordOptions(), quiet))
    assert dev.bonded == {"laptop-1"}
    n_prompts = sum("PASSKEY" in s for s in dev.serial_log)
    asyncio.run(open_secure(SimLink(dev, passkey_entry=lambda: pytest.fail("prompted again")),
                            RecordOptions(), quiet))
    assert sum("PASSKEY" in s for s in dev.serial_log) == n_prompts


@pytest.mark.parametrize("mode,min_sec,ok", [(0, 2, False), (1, 2, False), (2, 2, True), (1, 1, True),
                                             (0, 0, True)])
def test_security_policy(audio, mode, min_sec, ok):
    link = SimLink(SimulatedDevice(audio8k=audio, security_mode=mode))
    coro = open_secure(link, RecordOptions(min_security=min_sec), quiet)
    if ok:
        asyncio.run(coro)
    else:
        with pytest.raises(SecurityPolicyError):
            asyncio.run(coro)


def test_clean_recording_is_bit_exact(audio, tmp_path):
    dev = SimulatedDevice(audio8k=audio, speed=50)
    res = run_record(SimLink(dev), tmp_path)
    assert [w.name for w in res.wavs] == ["t.wav"]
    np.testing.assert_array_equal(res.recorder.segments[0].audio(), decode_reference(encode_stream(audio)))
    meta = json.loads((tmp_path / "t.json").read_text())
    assert meta["device_info"]["security_mode"] == 2
    assert meta["device_vs_host"]["device_packets_sent"] == meta["stats"]["packets"]


def test_faults_reconnect_and_exact_accounting(audio, tmp_path):
    long = np.tile(audio, 3)
    f = Faults(device_drop_prob=0.05, device_burst_len=2, host_drop_prob=0.04, fail_first_packet=True,
               disconnect_after_packets=25, seed=3)
    dev = SimulatedDevice(audio8k=long, speed=50, faults=f)
    link = SimLink(dev)
    res = run_record(link, tmp_path)
    rec = res.recorder
    assert res.reconnects == 1
    # Both streams lost their STREAM_START packet (fail_first), yet both were kept.
    assert [s.reason for s in rec.segments] == ["first", "restart_without_start_flag"]
    assert all(s.stats.out_of_order == 0 for s in rec.segments)
    # Every received sample is bit-exact; every lost one is a counted zero span.
    ref = decode_reference(encode_stream(long))
    for s in rec.segments:
        y = s.audio()
        off = s.first_sample_index
        lost = np.zeros(len(y), bool)
        for start, n in s.gaps():
            lost[start - off:start - off + n] = True
        np.testing.assert_array_equal(y[~lost], ref[off:off + len(y)][~lost])
        assert s.stats.lost_samples == lost.sum()
    # Host-side total = what the device sent minus what the "laptop stack" dropped.
    received = rec.totals()["packets"]
    assert received < dev.packets_sent
    assert rec.totals()["device_gap_flags"] > 0 and rec.totals()["seq_gaps"] > 0
    assert len(res.wavs) == 2 and (tmp_path / "t.packets.bin").exists()


def test_small_mtu_stream(audio, tmp_path):
    dev = SimulatedDevice(audio8k=audio, att_mtu=23, speed=200)
    res = run_record(SimLink(dev), tmp_path)
    assert res.recorder.segments[0].stats.packets == int(np.ceil(len(audio) / 12))
    assert len(res.recorder.segments[0].audio()) == len(audio)


# ---------------------------------------------------- BleakLink wiring ----
class FakeBleakClient:
    """Stands in for bleak.BleakClient to check how BleakLink drives it."""

    def __init__(self, device, disconnected_callback=None, services=None, timeout=None):
        self.services_filter = services
        self.calls = []
        self.is_connected = False
        self.paired = False

    async def connect(self):
        self.is_connected = True

    async def pair(self):
        self.paired = True

    async def read_gatt_char(self, uuid):
        self.calls.append(("read", uuid))
        if not self.paired:
            raise Exception("[org.bluez.Error.NotPermitted] Insufficient Authentication")
        return bytearray(28)

    async def start_notify(self, uuid, cb):
        self.calls.append(("notify", uuid))
        cb(None, bytearray(b"\x02"))

    async def stop_notify(self, uuid):
        self.calls.append(("stop", uuid))

    async def disconnect(self):
        self.is_connected = False


class FakeDev:
    name, address = "InvisiSpeech-v02", "AA:BB"


def test_bleak_link_uses_v2_uuids_and_maps_auth_errors():
    made = []

    def factory(*a, **k):
        made.append(FakeBleakClient(*a, **k))
        return made[-1]

    link = BleakLink(client_factory=factory)
    link._device = FakeDev()
    got = []

    async def go():
        await link.connect()
        with pytest.raises(AuthenticationRequired):
            await link.read_info()
        await link.pair()
        assert len(await link.read_info()) == 28
        await link.start_audio(got.append)
        await link.stop_audio()
        await link.disconnect()
    asyncio.run(go())
    c = made[0]
    assert c.services_filter == [SERVICE_UUID]
    assert ("read", INFO_CHAR_UUID) in c.calls and ("notify", AUDIO_CHAR_UUID) in c.calls
    assert got == [b"\x02"]
