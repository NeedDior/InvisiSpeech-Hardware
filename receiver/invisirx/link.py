"""BLE transport. `BleakLink` talks to the real device; tests use `simdevice.SimLink`.

Both implement the same small interface, so the recording logic in record.py
never knows which one it has:

    await link.connect()
    info_bytes = await link.read_info()          # raises AuthenticationRequired if not paired
    await link.pair()                            # OS-level pairing (passkey typed on the laptop)
    await link.start_audio(callback)             # callback(bytes) per notification
    await link.stop_audio()
    await link.disconnect()
    link.is_connected
    link.on_disconnect = callable

Security: firmware v0.2 (default build) only lets an encrypted, MITM-protected
(passkey) link read the info characteristic or enable audio notifications. The
receiver also reads the device's security mode and refuses a weaker mode unless
told otherwise (record.py), so a misconfigured debug build cannot silently
stream speech in the clear.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from typing import Callable

from .protocol import AUDIO_CHAR_UUID, DEVICE_NAME, INFO_CHAR_UUID, SERVICE_UUID

log = logging.getLogger(__name__)


class LinkError(RuntimeError):
    pass


class DeviceNotFound(LinkError):
    pass


class AuthenticationRequired(LinkError):
    """The device refused an operation because the link is not paired/encrypted."""


# ATT errors that mean "pair first": insufficient authentication (0x05),
# insufficient encryption (0x0F), insufficient encryption key size (0x0C).
_AUTH_HINTS = ("insufficient authentication", "insufficient encryption", "authentication",
               "not paired", "0x05", "0x0f", "0x0c", "accessdenied", "notpermitted", "not permitted")


def _looks_like_auth_error(exc: BaseException) -> bool:
    s = f"{type(exc).__name__} {exc}".lower()
    return any(h in s for h in _AUTH_HINTS)


PAIRING_HELP = {
    "linux": ("Pair once with BlueZ: run `bluetoothctl`, then `agent KeyboardOnly`, `default-agent`, "
              "`scan on`, `pair <address>`, type the 6-digit passkey printed on the device's USB serial "
              "monitor, then `trust <address>`. Or run `python -m invisirx pair` with a desktop Bluetooth "
              "agent running (GNOME/KDE show a passkey dialog)."),
    "win32": ("Pair once in Windows Settings > Bluetooth & devices > Add device > Bluetooth, pick "
              "InvisiSpeech-v02 and type the 6-digit passkey printed on the device's USB serial monitor. "
              "(bleak cannot do passkey entry on Windows.)"),
    "darwin": ("macOS pairs on first use: run `python -m invisirx record`, and when macOS asks for a code, "
               "type the 6-digit passkey printed on the device's USB serial monitor."),
}


def pairing_help() -> str:
    key = "linux" if sys.platform.startswith("linux") else sys.platform
    return PAIRING_HELP.get(key, PAIRING_HELP["linux"])


class BleakLink:
    """Real device over bleak (Windows, macOS, Linux/BlueZ)."""

    def __init__(self, address: str | None = None, name: str = DEVICE_NAME, scan_timeout: float = 15.0,
                 connect_timeout: float = 30.0, client_factory=None, scanner=None):
        self.address = address
        self.name = name
        self.scan_timeout = scan_timeout
        self.connect_timeout = connect_timeout
        self.on_disconnect: Callable[[], None] | None = None
        self._client = None
        self._device = None
        self._client_factory = client_factory
        self._scanner = scanner

    # --------------------------------------------------------- discovery --
    async def find(self):
        if self._scanner is None:
            from bleak import BleakScanner
            self._scanner = BleakScanner

        def match(dev, adv) -> bool:
            if self.address:
                return dev.address.lower() == self.address.lower()
            uuids = [u.lower() for u in (adv.service_uuids or [])]
            return SERVICE_UUID in uuids or (adv.local_name or dev.name) == self.name

        dev = await self._scanner.find_device_by_filter(match, timeout=self.scan_timeout)
        if dev is None:
            raise DeviceNotFound(f"no {self.name} found in {self.scan_timeout:.0f} s "
                                 "(is it powered, advertising (blue LED blinking) and not connected elsewhere?)")
        self._device = dev
        return dev

    async def connect(self) -> None:
        if self._device is None:
            await self.find()
        if self._client_factory is None:
            from bleak import BleakClient
            self._client_factory = BleakClient
        self._client = self._client_factory(self._device, disconnected_callback=self._disconnected,
                                            services=[SERVICE_UUID], timeout=self.connect_timeout)
        await self._client.connect()
        log.info("connected to %s (%s)", getattr(self._device, "name", "?"), getattr(self._device, "address", "?"))

    def _disconnected(self, _client) -> None:
        log.warning("device disconnected")
        if self.on_disconnect:
            self.on_disconnect()

    @property
    def is_connected(self) -> bool:
        return bool(self._client and self._client.is_connected)

    @property
    def peer(self) -> str:
        return f"{getattr(self._device, 'name', '?')} {getattr(self._device, 'address', '?')}"

    # ---------------------------------------------------------- security --
    async def pair(self) -> None:
        if sys.platform == "darwin":
            return  # CoreBluetooth pairs automatically on the first protected access
        try:
            await self._client.pair()
        except Exception as e:  # noqa: BLE001 - backend errors vary by OS
            raise AuthenticationRequired(f"pairing failed: {e}\n{pairing_help()}") from e

    async def read_info(self) -> bytes:
        try:
            return bytes(await self._client.read_gatt_char(INFO_CHAR_UUID))
        except Exception as e:  # noqa: BLE001
            if _looks_like_auth_error(e):
                raise AuthenticationRequired(str(e)) from e
            raise

    # ------------------------------------------------------------- audio --
    async def start_audio(self, callback: Callable[[bytes], None]) -> None:
        def handler(_char, data: bytearray) -> None:
            callback(bytes(data))

        try:
            await self._client.start_notify(AUDIO_CHAR_UUID, handler)
        except Exception as e:  # noqa: BLE001
            if _looks_like_auth_error(e):
                raise AuthenticationRequired(str(e)) from e
            raise

    async def stop_audio(self) -> None:
        if self.is_connected:
            try:
                await self._client.stop_notify(AUDIO_CHAR_UUID)
            except Exception as e:  # noqa: BLE001
                log.debug("stop_notify: %s", e)

    async def disconnect(self) -> None:
        if self._client is not None:
            try:
                await asyncio.wait_for(self._client.disconnect(), 10)
            except Exception as e:  # noqa: BLE001
                log.debug("disconnect: %s", e)


async def scan(timeout: float = 8.0) -> list[tuple[str, str, int]]:
    """(address, name, rssi) of every InvisiSpeech device advertising nearby."""
    from bleak import BleakScanner

    found = await BleakScanner.discover(timeout=timeout, return_adv=True)
    out = []
    for dev, adv in found.values():
        uuids = [u.lower() for u in (adv.service_uuids or [])]
        if SERVICE_UUID in uuids or (adv.local_name or dev.name or "").startswith("InvisiSpeech"):
            out.append((dev.address, adv.local_name or dev.name or "?", adv.rssi))
    return sorted(out, key=lambda r: -r[2])
