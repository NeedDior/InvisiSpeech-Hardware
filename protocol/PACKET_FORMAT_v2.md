# InvisiSpeech BLE audio protocol, format v2

Used by `firmware/invisispeech_v02`. Reference decoder: [`packet_v2.py`](packet_v2.py) (Python + numpy, no BLE code). This document is the contract between the firmware and the laptop receiver.

## GATT layout

| Item | UUID | Properties | Security |
| --- | --- | --- | --- |
| Service | `50720001-9621-4292-bf96-a47586f4649f` | | |
| Audio | `50720002-9621-4292-bf96-a47586f4649f` | Notify | LE Secure Connections + MITM (default build) |
| Info | `50720003-9621-4292-bf96-a47586f4649f` | Read, 28 bytes | Same as audio |

The device advertises as `InvisiSpeech-v02` with the service UUID in the advertising packet.

Streaming starts when the laptop enables notifications on the audio characteristic and stops when it disables them or disconnects. In the default build (`SECURITY_LESC_PASSKEY`) the subscription is refused until the link is paired and encrypted, so the laptop's first subscribe triggers pairing (see "Pairing" below).

## Audio packets

One notification is one packet. It holds a 14-byte header and then the ADPCM payload. All multi-byte fields are little-endian.

| Offset | Size | Type | Field | Meaning |
| --- | --- | --- | --- | --- |
| 0 | 1 | u8 | `version` | Always 2. Reject anything else. |
| 1 | 1 | u8 | `flags` | Bit field, see below. |
| 2 | 2 | u16 | `seq` | Packet counter. Goes up by 1 for every packet the device generates, including ones it then failed to send. Wraps at 65536. |
| 4 | 4 | u32 | `sample_index` | Position of the first sample of this packet on the 8 kHz timeline of this stream. Starts at 0. |
| 8 | 2 | i16 | `predictor` | ADPCM predictor before the first sample. |
| 10 | 1 | u8 | `step_index` | ADPCM step index (0 to 88) before the first sample. |
| 11 | 1 | u8 | reserved | 0. Ignore. |
| 12 | 2 | u16 | `n_samples` | Number of samples in the payload. |
| 14 | ceil(n/2) | u8[] | payload | 4-bit IMA ADPCM codes, two per byte. The first sample is in the **low** nibble. If `n_samples` is odd, the last high nibble is padding. |

A valid packet is exactly `14 + ceil(n_samples / 2)` bytes long.

**Flags**

| Bit | Name | Meaning |
| --- | --- | --- |
| 0 (0x01) | `STREAM_START` | First delivered packet of a new stream. Start a new recording segment whose timeline begins at sample 0. Normally `seq` and `sample_index` are 0. If the stream's first packets failed to send, the device keeps this flag for the next packet that does go out, which then also carries `GAP` and has `seq` and `sample_index` above 0; the samples before it are lost. |
| 1 (0x02) | `GAP` | Samples were lost on the device just before this packet, because the audio queue overflowed or a notification could not be queued. The size of the loss is the jump in `sample_index`. |
| 2 (0x04) | `CLIPPED` | At least one sample in this packet hit the int16 limit after the gain stage. |
| 3 to 7 | | Reserved, 0. |

**Sizes.** With the default ATT MTU of 247 a packet holds 400 samples (200 payload bytes, 214 bytes in total), which is 50 ms of audio. About 20 packets per second, 4.3 kB/s. If the negotiated MTU is smaller, the device sends smaller packets: payload bytes = min(200, MTU - 3 - 14), rounded down to an even number. If the MTU grows during a stream, packets grow too. Never assume a fixed size; use `n_samples`.

**Audio.** Mono, 8000 samples/s, int16 after decoding. The signal chain on the device is PDM at 16 kHz, then a 63-tap low-pass FIR (flat to 3.4 kHz, at least 56 dB down from 4 kHz) and decimation by 2, then DC removal (one pole, about 6 Hz), then a fixed gain (default x10, reported in the info characteristic), then clipping to int16, then IMA ADPCM. The FIR adds 31 samples of delay at 16 kHz (1.9 ms).

## Decoding

Every packet can be decoded on its own. Set the decoder state from the header (`predictor`, `step_index`) and run standard IMA ADPCM decoding over `n_samples` codes. Clamp the predictor to [-32768, 32767] in a wider integer type before storing it. Clamp the step index to [0, 88]. `decode_packet()` in `packet_v2.py` is the reference.

To rebuild the stream, place each packet at `sample_index`:

- A packet with `STREAM_START` starts a new segment at sample 0. Samples before its `sample_index` are lost.
- If `sample_index` is greater than the end of the previous packet, that many samples were lost. Fill the span with silence or interpolate, and log it. The `GAP` flag tells you whether the loss happened on the device. A jump in `seq` without the flag means the laptop's BLE stack dropped it. (The BLE link layer retransmits, so single notifications are not lost over the air.)
- If the jump is implausibly large (the reference decoder's limit is 30 s), do not fill it: start a new segment. A corrupt header must not make the receiver allocate gigabytes.
- If `sample_index` is less than the end of the previous packet, the packet is either a byte-for-byte repeat of a recent packet (drop it) or the start of a new stream whose `STREAM_START` packet was lost: start a new segment. BLE delivers notifications in order, so a genuinely late packet does not happen. A transport that can reorder packets needs its own reordering before this step.

`StreamAssembler` in `packet_v2.py` does all of this and counts the losses (`stats`, `gaps(segment)`, `segment_info()`).

What changed from v0.1: the v0.1 sketch sent bare 200-byte ADPCM payloads with no header. One lost notification left the laptop's decoder in the wrong state until reconnect, and the laptop could not tell that anything was missing. In simulation, 5% packet loss doubled the word error rate for that reason.

## Info characteristic (30 bytes, read)

The device refreshes it once per second. The counters are for the current stream.

| Offset | Type | Field |
| --- | --- | --- |
| 0 | u8 | packet format version (2) |
| 1 | u8 | firmware major (0) |
| 2 | u8 | firmware minor (2) |
| 3 | u8 | security mode: 0 open, 1 Just Works, 2 LESC passkey |
| 4 | u16 | sample rate in Hz (8000) |
| 6 | u16 | samples per full packet right now (0 if not streaming) |
| 8 | u16 | negotiated ATT MTU (0 if not connected) |
| 10 | u16 | gain x 100 (1000 means x10) |
| 12 | u32 | packets sent |
| 16 | u32 | packets the device failed to send |
| 20 | u32 | 8 kHz samples lost to audio queue overflow |
| 24 | u32 | samples clipped |
| 28 | u8 | sensor: 0 onboard microphone, 1 external V2S200D |
| 29 | u8 | PDM hardware gain in 0.5 dB steps, 40 = 0 dB. Applied before the gain at offset 10 |

Use `parse_info()` to read it. Bytes 28 and 29 were added later, so builds without them send 28 bytes and `parse_info()` returns `None` for both fields. It ignores any bytes after the ones it knows. Record the gain and firmware version with every recording so that data stays comparable.

## Pairing

The default build uses LE Secure Connections with passkey entry, and requires it: the audio and info characteristics need security mode 1 level 4 (LESC with MITM). A laptop that offers only legacy pairing is refused, because a legacy passkey can be recovered from a sniffed pairing exchange. The device prints the link's security level on serial when the link is encrypted. The device has no screen, so it prints a random 6-digit passkey on its USB serial port (115200 baud). The red LED stays on while a passkey is waiting.

1. Plug the XIAO into USB and open a serial monitor.
2. Pair from the laptop. The easiest way is the operating system's Bluetooth settings: Windows "Add device", macOS System Settings > Bluetooth, or `bluetoothctl` on Linux with `agent KeyboardOnly`, `pair <address>`. On macOS, subscribing from the app also brings up the pairing dialog.
3. Type the passkey from the serial monitor.

The bond is stored in the device's flash and on the laptop. After that, connections are encrypted with no serial cable and no prompt. To pair a different laptop, or after removing the device on the laptop side, send `c` on the serial monitor to clear the device's bonds.

If the laptop's Bluetooth stack cannot do passkey entry, build with `SECURITY_MODE` set to `SECURITY_JUST_WORKS`. That is still encrypted, but anyone in range can pair while the device is advertising.

## Versioning

Any change to the header layout or the meaning of a field bumps `version`. New flag bits or new trailing info bytes do not, and receivers must ignore bits and bytes they do not know.

## Licence

The files in `protocol/` are MIT licensed (see `protocol/LICENSE`). The original repository files keep CC BY-NC-ND 4.0.
