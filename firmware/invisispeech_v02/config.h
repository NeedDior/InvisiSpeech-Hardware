// Build-time settings for firmware v0.2. Change here, not in the sketch.
#pragma once

#define FW_VERSION_MAJOR 0
#define FW_VERSION_MINOR 2

#define DEVICE_NAME "InvisiSpeech-v02"

// ---------------------------------------------------------------- audio ----
// Digital gain after DC removal, before ADPCM. v0.1 used x10. Every packet
// reports clipping (PKT_FLAG_CLIPPED), and the info characteristic reports the
// gain, so recordings can be calibrated afterwards. Re-tune on the bench once
// the real sensor level is known.
#define AUDIO_GAIN 10.0f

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
