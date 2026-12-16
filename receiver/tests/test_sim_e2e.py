"""Whole receive path (pairing, security policy, streaming, faults, reconnect, files)
against the simulated v0.2 device."""

import asyncio
import json

import numpy as np
import pytest

from invisirx.link import AuthenticationRequired, BleakLink, LinkError, is_auth_error
from invisirx.protocol import AUDIO_CHAR_UUID, INFO_CHAR_UUID, SERVICE_UUID
from invisirx.record import RecordOptions, SecurityPolicyError, open_secure, record
from invisirx.session import read_raw_log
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


# ------------------------------------------------------------- security --
def test_unpaired_device_refuses_info_and_audio(audio):
    link = SimLink(SimulatedDevice(audio8k=audio))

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


# ------------------------------------------------------------ recording --
def test_clean_recording_is_bit_exact(audio, tmp_path):
    dev = SimulatedDevice(audio8k=audio, speed=50)
    res = run_record(SimLink(dev), tmp_path)
    assert [w.name for w in res.wavs] == ["t.wav"]
    np.testing.assert_array_equal(res.recorder.segments()[0].audio, decode_reference(encode_stream(audio)))
    meta = json.loads((tmp_path / "t.json").read_text())
    assert meta["device_info"]["security_mode"] == 2
    assert meta["device_vs_host"]["device_packets_sent"] == meta["stream_stats"]["packets"]
    assert meta["software"]["packages"]["numpy"]


def test_faults_reconnect_and_exact_accounting(audio, tmp_path):
    long = np.tile(audio, 3)
    f = Faults(device_drop_prob=0.05, device_burst_len=2, host_drop_prob=0.04, fail_first_packet=True,
               disconnect_after_packets=25, seed=3)
    dev = SimulatedDevice(audio8k=long, speed=50, faults=f)
    res = run_record(SimLink(dev), tmp_path)
    rec = res.recorder
    assert res.reconnects == 1
    segs = rec.segments()
    assert len(segs) == 2 and [s.stream.index for s in segs] == [0, 1]
    # The fixed firmware keeps STREAM_START on the first delivered packet.
    assert all(s.info.reason == "stream_start" for s in segs)
    assert rec.totals()["duplicates"] == 0
    # Audio continues after the reconnect: stream 2 starts where stream 1's last packet ended.
    n1 = len(segs[0].audio)
    starts = [0, n1]
    # Every received sample is bit-exact; every lost one is a counted zero span.
    for s, off in zip(segs, starts):
        ref = decode_reference(encode_stream(long[off:]))
        y = s.audio
        lost = np.zeros(len(y), bool)
        for start, n in s.gaps:
            lost[start:start + n] = True
        np.testing.assert_array_equal(y[~lost], ref[:len(y)][~lost])
        assert s.lost_samples == lost.sum() > 0
    assert rec.totals()["device_gap_flags"] > 0 and rec.totals()["seq_gaps"] > 0
    assert len(res.wavs) == 2 and (tmp_path / "t.packets.bin").exists()


def test_device_vs_host_uses_last_stream_only(audio, tmp_path):
    """PR 3 review M2: the firmware's counters restart on every subscribe."""
    f = Faults(host_drop_prob=0.1, disconnect_after_packets=10, seed=5)
    dev = SimulatedDevice(audio8k=np.tile(audio, 2), speed=50, faults=f)
    res = run_record(SimLink(dev), tmp_path)
    m0 = json.loads((tmp_path / "t_seg0.json").read_text())
    m1 = json.loads((tmp_path / "t_seg1.json").read_text())
    assert "device_vs_host" not in m0
    dvh = m1["device_vs_host"]
    last = res.recorder.streams[-1].asm.stats
    assert dvh["host_packets_received"] == last.packets
    # device sent = received + laptop-side drops (seq gaps) in that stream
    assert dvh["device_packets_sent"] == last.packets + last.seq_gaps


def test_legacy_firmware_start_flag_loss_is_still_handled(audio, tmp_path):
    f = Faults(fail_first_packet=True, legacy_start_flag=True, disconnect_after_packets=8, seed=1)
    dev = SimulatedDevice(audio8k=np.tile(audio, 2), speed=50, faults=f)
    res = run_record(SimLink(dev), tmp_path)
    segs = res.recorder.segments()
    assert len(segs) == 2 and all(s.gaps[0] == (0, 400) for s in segs)


def test_small_mtu_stream(audio, tmp_path):
    dev = SimulatedDevice(audio8k=audio, att_mtu=23, speed=200)
    res = run_record(SimLink(dev), tmp_path)
    seg = res.recorder.segments()[0]
    assert seg.stream.asm.stats.packets == int(np.ceil(len(audio) / 12))
    assert len(seg.audio) == len(audio)


# ------------------------------------------- H1 / H2: never lose data --
def test_cancelled_recording_is_saved(audio, tmp_path):
    """PR 3 review H1: Ctrl-C on Windows cancels the task; the files must still be written."""
    dev = SimulatedDevice(audio8k=np.tile(audio, 5), speed=1)
    link = SimLink(dev)

    async def go():
        task = asyncio.create_task(record(link, RecordOptions(out_dir=tmp_path, stem="c", status_interval_s=999),
                                          say=quiet))
        await asyncio.sleep(1.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(go())
    assert (tmp_path / "c.wav").exists() and (tmp_path / "c.json").exists()
    assert json.loads((tmp_path / "c.json").read_text())["duration_s"] > 0.5
    assert len(read_raw_log(tmp_path / "c.packets.bin")) > 10


@pytest.mark.parametrize("exc", [LinkError, RuntimeError, OSError])
def test_errors_during_reconnect_are_retried(audio, tmp_path, exc):
    """PR 3 review H2: any exception from a reconnect attempt is retried, and data is kept."""
    f = Faults(disconnect_after_packets=10, connect_failures=0, connect_failure_exc=exc, seed=2)
    dev = SimulatedDevice(audio8k=np.tile(audio, 2), speed=50, faults=f)
    link = SimLink(dev)
    orig = link._drop_connection

    async def drop_then_fail():
        f.connect_failures = 2  # the next two connects fail
        await orig()
    link._drop_connection = drop_then_fail
    res = run_record(link, tmp_path)
    assert res.reconnects == 1 and res.error is None
    assert sum("reconnect attempt failed" in n for n in res.notes) == 2
    assert len(res.recorder.segments()) == 2


def test_unexpected_error_mid_stream_keeps_data(audio, tmp_path):
    dev = SimulatedDevice(audio8k=np.tile(audio, 3), speed=50)
    link = SimLink(dev)

    async def go():
        async def boom():
            await asyncio.sleep(0.3)
            raise RuntimeError("something broke")
        return await record(link, RecordOptions(out_dir=tmp_path, stem="e", status_interval_s=999),
                            until=boom(), say=quiet)
    # `until` finishing with an error just ends the take; the data is saved either way.
    res = asyncio.run(go())
    assert (tmp_path / "e.wav").exists() and res.recorder.totals()["packets"] > 0


# ------------------------------------------------- M3: auth detection --
def _bleak_errors():
    from bleak.exc import BleakDBusError, BleakError, BleakGATTProtocolError
    return BleakDBusError, BleakError, BleakGATTProtocolError


@pytest.mark.parametrize("make,expect", [
    (lambda E: E[2](0x05), True),                     # insufficient authentication (all backends)
    (lambda E: E[2](0x0F), True),                     # insufficient encryption
    (lambda E: E[2](0x0C), True),                     # insufficient key size
    (lambda E: E[2](0x02), False),                    # read not permitted: not a pairing problem
    (lambda E: E[0]("org.bluez.Error.NotPermitted", ["Not paired"]), True),
    (lambda E: E[0]("org.bluez.Error.NotPermitted", ["Read not permitted"]), False),
    (lambda E: E[0]("org.bluez.Error.AuthenticationFailed", []), True),
    (lambda E: E[1]("Could not read characteristic handle 15: Access Denied"), True),   # WinRT
    (lambda E: E[1]("Could not read characteristic handle 0x0f: Unreachable"), False),
    (lambda E: RuntimeError("Insufficient Authentication"), False),
])
def test_auth_error_detection_with_real_bleak_types(make, expect):
    assert is_auth_error(make(_bleak_errors())) is expect


# --------------------------------------------- BleakLink wiring (fake) --
class FakeBleakClient:
    """Stands in for bleak.BleakClient to check how BleakLink drives it."""

    fail_connect_with = None

    def __init__(self, device, disconnected_callback=None, services=None, timeout=None):
        self.services_filter = services
        self.calls = []
        self.is_connected = False
        self.paired = False

    async def connect(self):
        if FakeBleakClient.fail_connect_with:
            raise FakeBleakClient.fail_connect_with
        self.is_connected = True

    async def pair(self):
        self.paired = True

    async def read_gatt_char(self, uuid):
        from bleak.exc import BleakDBusError
        self.calls.append(("read", uuid))
        if not self.paired:
            raise BleakDBusError("org.bluez.Error.NotPermitted", ["Not paired"])
        return bytearray(28)

    async def start_notify(self, uuid, cb):
        self.calls.append(("notify", uuid))
        cb(None, bytearray(b"\x02"))

    async def stop_notify(self, uuid):
        self.calls.append(("stop", uuid))

    async def disconnect(self):
        self.is_connected = False


class FakeDev:
    name, address = "InvisiSpeech-v02", "AA:BB:CC:DD:EE:FF"


class FakeScanner:
    calls = 0

    @classmethod
    async def find_device_by_filter(cls, match, timeout):
        cls.calls += 1
        return FakeDev()


def test_bleak_link_uses_v2_uuids_and_maps_errors():
    made = []

    def factory(*a, **k):
        made.append(FakeBleakClient(*a, **k))
        return made[-1]

    link = BleakLink(address="AA:BB:CC:DD:EE:FF", client_factory=factory, scanner=FakeScanner)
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
        # H2: a bleak error on (re)connect comes out as LinkError, and connect re-scans each time.
        from bleak.exc import BleakDeviceNotFoundError
        FakeBleakClient.fail_connect_with = BleakDeviceNotFoundError("AA:BB")
        try:
            with pytest.raises(LinkError):
                await link.connect()
        finally:
            FakeBleakClient.fail_connect_with = None
    FakeScanner.calls = 0
    asyncio.run(go())
    c = made[0]
    assert c.services_filter == [SERVICE_UUID]
    assert ("read", INFO_CHAR_UUID) in c.calls and ("notify", AUDIO_CHAR_UUID) in c.calls
    assert got == [b"\x02"] and FakeScanner.calls == 2
    assert link.device_address == "AA:BB:CC:DD:EE:FF"


# ------------------------------------------------ M4: paired device --
def test_record_requires_the_paired_device(tmp_path, monkeypatch, capsys):
    from invisirx import cli
    from invisirx.link import load_paired_device, save_paired_device

    monkeypatch.setenv("INVISIRX_CONFIG", str(tmp_path / "cfg"))
    assert cli.main(["record", "--seconds", "1", "--out", str(tmp_path)]) == 4
    assert "pair" in capsys.readouterr().err
    save_paired_device("AA:BB:CC:DD:EE:FF", "InvisiSpeech-v02")
    assert load_paired_device()["address"] == "AA:BB:CC:DD:EE:FF"

    class Args:
        address = None
    assert cli._record_address(Args()) == "AA:BB:CC:DD:EE:FF"
    Args.address = "11:22:33:44:55:66"
    assert cli._record_address(Args()) == "11:22:33:44:55:66"
