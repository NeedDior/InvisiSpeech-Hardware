// Build-time settings for firmware v0.2. Change here, not in the sketch.
#pragma once

#define FW_VERSION_MAJOR 0
#define FW_VERSION_MINOR 2

#define DEVICE_NAME "InvisiSpeech-v02"

// --------------------------------------------------------------- sensor ----
// SENSOR_ONBOARD_MIC (default)
//   The XIAO Sense's own air microphone. Use it to check the board, BLE and the
//   laptop software before any sensor is wired.
// SENSOR_V2S200D
//   External Knowles/Syntiant V2S200D vibration sensor (flex KAS-700-0177 on
//   adapter KC20074-A01), bench-top use on the outside of the body only.
//   Wiring, adapter pad -> XIAO pin (see README.md):
//     P -> D3, SEL -> P (on the adapter), K -> D4, O -> D5, G -> GND, WS -> nothing
#define SENSOR_ONBOARD_MIC 0
#define SENSOR_V2S200D 1

#ifndef SENSOR
#define SENSOR SENSOR_ONBOARD_MIC
#endif

#if SENSOR == SENSOR_V2S200D
// CLK and DATA must stay on D4 and D5 (P0.04, P0.05). Nordic limits every other
// XIAO edge pin to signals up to 10 kHz, because they sit next to the radio.
// The sensor draws under 1 mA, so a GPIO can power it.
#define SENSOR_PIN_PWR D3
#define SENSOR_PIN_CLK D4
#define SENSOR_PIN_DATA D5
// PDM hardware gain, 0.5 dB steps: 0x28 = 0 dB, 0x50 = +20 dB. The PDM library's
// default (20 = -10 dB) would push this sensor's noise floor down to the 16-bit
// rounding error. At 0x50, 1 g peak gives about -2 dBFS (sensor -25 dBFS, plus 20,
// plus the PDM block's fixed 3.2 dB).
#define SENSOR_PDM_GAIN 0x50
// Blocks (16 ms each) thrown away after power-on. The datasheet allows 20 ms.
#define SENSOR_WARMUP_BLOCKS 3
#elif SENSOR == SENSOR_ONBOARD_MIC
#define SENSOR_PDM_GAIN 20  // the PDM library's default, as in v0.1
#define SENSOR_WARMUP_BLOCKS 0
#else
#error "Unknown SENSOR"
#endif

// ---------------------------------------------------------------- audio ----
// Digital gain after DC removal, before ADPCM. v0.1 used x10. Every packet
// reports clipping (PKT_FLAG_CLIPPED), and the info characteristic reports the
// gain, so recordings can be calibrated afterwards. Re-tune on the bench once
// the real sensor level is known.
#ifndef AUDIO_GAIN
#if SENSOR == SENSOR_V2S200D
#define AUDIO_GAIN 1.0f  // SENSOR_PDM_GAIN already adds the ~20 dB Knowles suggests
#else
#define AUDIO_GAIN 10.0f
#endif
#endif

// Preferred ADPCM payload per packet. 200 bytes = 400 samples = 50 ms at 8 kHz,
// the same packet duration as v0.1. The firmware shrinks it automatically if
// the negotiated ATT MTU is too small (packet = 14-byte header + payload).
#define PREFERRED_PAYLOAD_BYTES 200

// ------------------------------------------------------------- security ----
// SECURITY_LESC_PASSKEY (default, recommended)
//   LE Secure Connections with passkey entry. On first pairing the device
//   prints a random 6-digit passkey on the USB serial monitor and the laptop
//   asks for it. The bond is stored in flash, so later connections are
//   encrypted without the serial cable. Protects against passive sniffing and
//   man-in-the-middle during pairing.
// SECURITY_JUST_WORKS
//   LE Secure Connections without passkey. Link is encrypted, but anyone in
//   range can pair while the device advertises. Use only if the laptop cannot
//   do passkey entry.
// SECURITY_OPEN
//   No pairing, no encryption (v0.1 behaviour). Debug only; never record real
//   speech with this.
#define SECURITY_OPEN 0
#define SECURITY_JUST_WORKS 1
#define SECURITY_LESC_PASSKEY 2

#ifndef SECURITY_MODE
#define SECURITY_MODE SECURITY_LESC_PASSKEY
#endif

// ----------------------------------------------------------- diagnostics ----
// Print stream counters on USB serial every N ms while streaming (0 = off).
#define SERIAL_STATS_INTERVAL_MS 5000

// ------------------------------------------------------------------ UUIDs ----
// Custom 128-bit UUIDs (v0.1 used the shared vendor-range 0xFFF0/0xFFF1).
#define UUID_SERVICE "50720001-9621-4292-bf96-a47586f4649f"
#define UUID_AUDIO "50720002-9621-4292-bf96-a47586f4649f"
#define UUID_INFO "50720003-9621-4292-bf96-a47586f4649f"
