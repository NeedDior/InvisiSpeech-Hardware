// Turns 16 kHz PDM blocks into framed ADPCM packets (format v2, see packet.h).
//
// Signal chain per block:
//   16 kHz int16 -> anti-alias FIR + keep every 2nd sample (decimator.h)
//   -> DC removal (one-pole tracker, ~6 Hz) -> fixed gain -> clip to int16
//   -> IMA ADPCM with clamped predictor (adpcm.h) -> packet with header
//
// No Arduino dependency: the firmware and the host tests run the same code.
#pragma once

#include <stdint.h>

#include "adpcm.h"
#include "decimator.h"
#include "packet.h"

#ifndef PDM_MAX_BLOCK
#define PDM_MAX_BLOCK 256  // samples processed per decimator call (stack buffer size)
#endif

// Called for each finished packet. Return false if it could not be sent; the
// next packet then carries PKT_FLAG_GAP and the host sees the jump in
// sample_index.
typedef bool (*packet_sink_t)(void* ctx, const uint8_t* data, uint16_t len);

struct StreamStats {
  uint32_t packets_sent;
  uint32_t packets_failed;   // sink returned false
  uint32_t samples_missing;  // 8 kHz samples lost to PDM overruns (block gaps)
  uint32_t samples_clipped;
};

struct Streamer {
  // configuration
  float gain;
  uint16_t samples_per_packet;  // even, <= 2 * PKT_MAX_PAYLOAD_BYTES

  // signal state
  Decimator dec;
  float dc;
  bool primed;  // false until the filter and DC tracker are seeded with a real sample
  AdpcmState adpcm;

  // framing state
  uint32_t expected_start16;  // next 16 kHz index we expect from the block queue
  uint32_t next_index8;       // 8 kHz index of the next sample produced
  uint16_t seq;
  uint8_t pending_flags;  // flags for the next packet header
  PacketHeader hdr;       // header of the packet being filled
  uint8_t buf[PKT_HEADER_BYTES + PKT_MAX_PAYLOAD_BYTES];

  StreamStats stats;
};

// Payload bytes that fit in one notification for a given ATT MTU, capped at
// preferred_payload_bytes. Always even so packets hold whole sample pairs.
uint16_t streamer_payload_for_mtu(uint16_t att_mtu, uint16_t preferred_payload_bytes);

// Start a new stream. first_start16 is the 16 kHz index of the first block that
// will be pushed. The first packet carries PKT_FLAG_STREAM_START and
// sample_index 0.
void streamer_start(Streamer* s, float gain, uint16_t payload_bytes, uint32_t first_start16);

// Process one block. Calls sink for each full packet.
void streamer_push_block(Streamer* s, uint32_t start16, const int16_t* samples, int n, packet_sink_t sink,
                         void* ctx);

// Send whatever is in the current packet now (used before a gap and on stop).
void streamer_flush(Streamer* s, packet_sink_t sink, void* ctx);
