"""Bluetooth check, run as its own process: python -m labtest.btcheck

A separate process because macOS kills a program outright when its terminal has no
Bluetooth permission, and that must not take the whole test page down. Prints one JSON
line. Names and addresses of nearby devices are never printed, only how many were seen.
"""

from __future__ import annotations

import asyncio
import json
import sys


async def windows_adapter() -> dict:
    from winrt.windows.devices.bluetooth import BluetoothAdapter

    a = await BluetoothAdapter.get_default_async()
    if a is None:
        return {"adapter": False}
    out = {"adapter": True}
    for key, attr in (("low_energy", "is_low_energy_supported"),
                      ("central_role", "is_central_role_supported"),
                      ("secure_connections", "are_low_energy_secure_connections_supported"),
                      ("fast_2m", "is_low_energy_uncoded_2m_phy_supported")):
        try:
            out[key] = bool(getattr(a, attr))
        except Exception:  # older Windows builds lack some of these
            out[key] = None
    return out


async def main(seconds: float = 8.0) -> dict:
    out: dict = {"platform": sys.platform}
    if sys.platform == "win32":
        try:
            out |= await windows_adapter()
        except Exception as e:
            out["adapter_error"] = f"{type(e).__name__}: {e}"[:200]
    try:
        from bleak import BleakScanner

        found = await BleakScanner.discover(timeout=seconds, return_adv=True)
        rssi = sorted((adv.rssi for _, adv in found.values()), reverse=True)
        out |= {"scan": True, "devices_seen": len(rssi), "strongest_dbm": rssi[0] if rssi else None}
    except Exception as e:
        out |= {"scan": False, "scan_error": f"{type(e).__name__}: {e}"[:200]}
    return out


if __name__ == "__main__":
    print(json.dumps(asyncio.run(main())))
