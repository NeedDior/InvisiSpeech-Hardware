# Firmware v0.2 (Seeed XIAO nRF52840 Sense, bench-top)

Streams the PDM sensor to a laptop over encrypted BLE as framed 4-bit IMA ADPCM at 8 kHz. The packet format is in [`protocol/PACKET_FORMAT_v2.md`](../../protocol/PACKET_FORMAT_v2.md).

This is new code. The original sketch `firmware/xiaosense_streaming_ble_adpcm_imu_detect.ino` is unchanged and nothing was copied from it, because the repository licence (CC BY-NC-ND 4.0) does not allow sharing modified copies of the original files. The IMA ADPCM tables are the public IMA standard.

Licence: MIT (see `LICENSE` in this folder, in `firmware/invisispeech_v02_tests/` and in `protocol/`). It covers only these new folders; the original repository files keep CC BY-NC-ND 4.0.

**Not yet tested on hardware.** It compiles without warnings for the XIAO nRF52840 Sense, and the signal and framing code passes host-side tests (below). BLE behaviour, pairing on each laptop OS and real throughput still need a bench run.

## What changed from v0.1

| v0.1 problem | v0.2 fix | Where |
| --- | --- | --- |
| No packet framing. One lost notification desynced the decoder until reconnect, and loss could not be detected. | 14-byte header on every packet: `seq`, `sample_index` and the ADPCM state. Each packet decodes on its own, and the laptop knows exactly how many samples are missing. | `packet.h`, `streamer.cpp` |
| The ADPCM predictor was an `int16_t` that wrapped before the clamp, so loud input flipped the output to the opposite rail. In simulation, accuracy fell to 9% at hot input (74% with a clamp). | Predictor computed in 32 bits, then clamped. The encoder and decoder share one state-update function. | `adpcm.cpp` |
| The PDM interrupt copied into one shared buffer that `loop()` could still be reading, and `loop()` also did I2C IMU reads and serial prints every 20 ms. Blocks were torn or silently replaced. | The interrupt copies each 16 ms block into its own slot in a 16-slot queue (256 ms of slack). If the queue is full, the block is dropped but counted, and the next packet carries the `GAP` flag with the exact jump in `sample_index`. The IMU is no longer polled. | `block_queue.h` |
| 16 to 8 kHz by averaging pairs, only 3 dB down at 4 kHz and 5 dB at 5 kHz, so 4 to 8 kHz content aliased into the speech band. | 63-tap equiripple low-pass FIR: 0.26 dB ripple to 3.4 kHz, at least 56 dB down from 4 kHz. Measured end to end, a 5 kHz tone comes out 60 dB down (v0.1: 5 dB). | `decimator.cpp`, `fir_coeffs.h` |
| Open GATT permissions, so anyone nearby could subscribe and receive the speech stream in the clear. | LE Secure Connections pairing with passkey (MITM protection), required at the GATT level (security mode 1 level 4), so a laptop that offers only legacy pairing, whose passkey can be cracked from a sniffed exchange, is refused. The bond is stored in flash. Streaming is refused below the required security level, and the level is printed on serial. Just Works and open modes exist as build options. | `config.h`, `.ino` |

Also new:

- **Payload sized to the negotiated ATT MTU.** v0.1 assumed 200 bytes fit. The device requests MTU 247 on connect.
- **`notify()` result checked.** A failed send counts as a device-side gap.
- **Clipping reported.** There is a `CLIPPED` flag per packet and a counter in the info characteristic.
- **Custom 128-bit UUIDs** instead of the shared 0xFFF0/0xFFF1.
- **Info characteristic** with the firmware version, gain, MTU, and sent, failed, missing and clipped counters. Read it to measure loss.
- **DC tracker and FIR are seeded with the first sample**, so there is no start-up thump.
- **PDM runs only while streaming.**
- **Serial menu:** `s` prints stats, `w` runs the wiring test, `c` clears bonds, `h` shows help.
- **`STREAM_START` survives failed sends.** If a stream's first packets fail to send, the flag moves to the first packet that does go out (with `GAP`), so the laptop always sees where a new stream begins.
- **Subscribe handling cannot lose a restart.** The laptop's subscription is tracked as a level plus a subscribe counter, so a quick unsubscribe and resubscribe between two `loop()` passes still restarts the stream.
- **IMU shake gestures removed.** The device advertises from power-on, and streaming follows the laptop's subscription. The custom NINA-B306 PCB has no IMU, and the I2C reads were part of the timing problem.

LEDs: blue blinks while advertising and is solid when connected. Green means streaming. Red means a pairing passkey is waiting to be typed.

## External vibration sensor (V2S200D)

The default build reads the XIAO's onboard air microphone, which is enough to check the board, BLE and the laptop software. To read a Knowles/Syntiant V2S200D (flex KAS-700-0177 on adapter KC20074-A01), set `SENSOR` to `SENSOR_V2S200D` in `config.h` and wire it like this. Bench-top use on the outside of the body only.

| Adapter pad | Signal | XIAO pin |
| --- | --- | --- |
| P (front) | sensor supply | D3 (driven high only while recording) |
| SEL (back) | channel select | P on the adapter itself, so it is always high |
| K (back) | PDM clock | D4 |
| O (front) | PDM data | D5 |
| G (front) | ground | GND |
| WS (back) | not used; the sensor flex connects it to ground | leave open |

- The adapter has bare solder pads, not pin holes, so the wires must be soldered. Keep them under about 15 cm.
- Insert the flex with its gold contacts facing down (towards the adapter board).
- CLK and DATA must stay on D4 and D5. Nordic limits every other XIAO edge pin to signals up to 10 kHz.
- SEL must be high. The nRF52840 samples on the falling clock edge, where this sensor's data is valid only with SELECT at its supply voltage.
- The PDM clock is 1.280 MHz, inside the sensor's 1.2 to 3.3 MHz normal mode. Other Arduino cores use 1.032 MHz for 16 kHz, which falls in the gap between its two modes (950 kHz to 1.2 MHz).

After wiring, open the serial monitor and send `w`. `FLAT` means the sensor is not talking: check power, clock, data and the flex. `ALIVE` means it is; tap the sensor and `rms` should rise.

## Build and flash


1. Arduino IDE 2: add the Seeed board index `https://files.seeedstudio.com/arduino/package_seeeduino_boards_index.json`, then install **Seeed nRF52 Boards** (not "mbed-enabled").
2. Select the board **Seeed XIAO nRF52840 Sense**, open `invisispeech_v02/invisispeech_v02.ino`, and upload.
3. Settings are in `config.h`: `SENSOR`, gain, packet size and `SECURITY_MODE`.

No extra libraries are needed. Bluefruit and PDM ship with the core.

Command-line build, as used for the compile check:

```
arduino-cli compile --fqbn Seeeduino:nrf52:xiaonRF52840Sense --warnings all firmware/invisispeech_v02
```

Compile check (2026-12-16): Seeed nRF52 core at commit `667f05f` (core version 1.1.13) with arm-none-eabi-gcc 13.2. The board package normally bundles gcc 9.2, so rebuild with that before trusting timing. The result was 0 warnings from sketch code, 120 kB flash (14%) and 24 kB RAM (10%). All three `SECURITY_MODE` values build. Repeated 2026-12-23 with both `SENSOR` values: six builds, 0 warnings from sketch code.

## Host-side tests (no hardware)

```
cd firmware/invisispeech_v02_tests
make test        # needs g++, python3, numpy, pytest
```

- `test_core.cpp` (476 checks, built with AddressSanitizer and UBSan) covers the following. ADPCM round trip and clamping. The predictor-wrap regression; if the v0.1 wrap is put back, 4 checks fail. FIR passband and alias rejection, printed next to v0.1's pair-averaging. Block-queue overflow accounting. Header encoding. Continuity of `seq` and `sample_index`. Bit-exact independent decoding of every packet. `GAP` on PDM overrun and on failed notify. `STREAM_START` kept after failed first sends. `CLIPPED` on hot input.
- `test_end_to_end.py` (16 tests) runs the firmware's C++ core on test audio through `stream_harness` and decodes it with the Python reference decoder in `protocol/packet_v2.py`. It checks a bit-exact match with the C decoder and every packet against the spec. With 5% and 20% random packet loss, every received sample still matches the lossless decode and the losses are counted exactly. It also checks dropping of duplicates, a restarted stream whose first packet was lost (a new segment, with the loss counted), a lost first packet, a corrupt huge `sample_index` (not filled), info values with extra trailing bytes, anti-aliasing (a 5 kHz tone 60 dB down), clipping without wrap, MTU sizes from 23 to 247, and rejection of malformed packets.
- `design_fir.py` regenerates `fir_coeffs.h` (needs scipy).

## Still to do

- Bench test on a real XIAO: pairing on Windows, macOS and Linux, measured packet loss and latency, and actual PDM levels. Re-tune `AUDIO_GAIN` once the sensor is wired.
- Port to the custom NINA-B306 board. That needs a board variant with PDM CLK on GPIO42 and DATA on GPIO7, `MIC_PWR` (GPIO51) driven high before `PDM.begin`, and the PDM edge set for SEL tied high (right channel). It also needs BQ25180 charger setup over I2C, and the green LED on GPIO33 in place of the XIAO's RGB LED. The streaming core files need no changes.
- Optional: battery level in the info characteristic, and a pairing window that only accepts new bonds for a short time after power-on.
