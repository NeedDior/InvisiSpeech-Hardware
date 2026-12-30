// InvisiSpeech audio packet format, version 2. Full spec: protocol/PACKET_FORMAT_v2.md
//
// Every BLE notification is one self-contained packet:
//
//   offset size type   field
//   0      1    u8     format version (= 2)
//   1      1    u8     flags (PKT_FLAG_*)
//   2      2    u16    seq: packet counter, +1 per packet generated, wraps at 65536
//   4      4    u32    sample_index: 8 kHz index of the first sample in this packet
//   8      2    i16    ADPCM predictor before the first sample
//   10     1    u8     ADPCM step index (0..88) before the first sample
//   11     1    u8     reserved, 0
//   12     2    u16    n_samples in the payload
//   14     ...  u8[]   payload: ceil(n_samples/2) bytes of 4-bit IMA ADPCM codes,
//                      first sample in the low nibble
//
// All multi-byte fields are little-endian. Because each packet carries its own
// decoder state, a lost packet costs only its own samples; the next packet
// decodes correctly (v0.1 lost sync until reconnect).
#pragma once

#include <stdint.h>

#define PKT_FORMAT_VERSION 2
#define PKT_HEADER_BYTES 14
#define PKT_MAX_PAYLOAD_BYTES 230  // 14 + 230 = 244 = largest notification with ATT MTU 247

#define PKT_FLAG_STREAM_START 0x01  // first packet of a new stream; sample_index restarts at 0
#define PKT_FLAG_GAP 0x02           // samples were lost on the device just before this packet
#define PKT_FLAG_CLIPPED 0x04       // at least one sample in this packet hit the int16 limit

struct PacketHeader {
  uint8_t version;
  uint8_t flags;
  uint16_t seq;
  uint32_t sample_index;
  int16_t predictor;
  uint8_t step_index;
  uint16_t n_samples;
};

inline void pkt_write_header(uint8_t* out, const PacketHeader& h) {
  out[0] = h.version;
  out[1] = h.flags;
  out[2] = (uint8_t)(h.seq & 0xFF);
  out[3] = (uint8_t)(h.seq >> 8);
  out[4] = (uint8_t)(h.sample_index & 0xFF);
  out[5] = (uint8_t)((h.sample_index >> 8) & 0xFF);
  out[6] = (uint8_t)((h.sample_index >> 16) & 0xFF);
  out[7] = (uint8_t)(h.sample_index >> 24);
  const uint16_t p = (uint16_t)h.predictor;
  out[8] = (uint8_t)(p & 0xFF);
  out[9] = (uint8_t)(p >> 8);
  out[10] = h.step_index;
  out[11] = 0;
  out[12] = (uint8_t)(h.n_samples & 0xFF);
  out[13] = (uint8_t)(h.n_samples >> 8);
}

inline bool pkt_read_header(const uint8_t* in, uint16_t len, PacketHeader* h) {
  if (len < PKT_HEADER_BYTES || in[0] != PKT_FORMAT_VERSION) return false;
  h->version = in[0];
  h->flags = in[1];
  h->seq = (uint16_t)(in[2] | (in[3] << 8));
  h->sample_index = (uint32_t)in[4] | ((uint32_t)in[5] << 8) | ((uint32_t)in[6] << 16) | ((uint32_t)in[7] << 24);
  h->predictor = (int16_t)(uint16_t)(in[8] | (in[9] << 8));
  h->step_index = in[10];
  h->n_samples = (uint16_t)(in[12] | (in[13] << 8));
  if (h->step_index > 88) return false;
  return len == PKT_HEADER_BYTES + (h->n_samples + 1) / 2;
}
