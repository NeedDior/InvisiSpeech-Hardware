// Runs the firmware's streaming core on a raw audio file, for end-to-end tests
// with the Python reference decoder (protocol/packet_v2.py).
//
//   stream_harness IN.raw OUT.bin [gain] [payload_bytes] [DECODED.raw]
//
// IN.raw:  16 kHz mono int16 little-endian samples (the PDM stream).
// OUT.bin: every packet the firmware would notify, each prefixed by its length
//          as u16 little-endian.
// DECODED.raw (optional): the packets decoded by the firmware's own C decoder,
//          8 kHz int16 little-endian, to cross-check the Python decoder.

#include <stdio.h>
#include <stdlib.h>

#include <vector>

#include "adpcm.h"
#include "block_queue.h"
#include "packet.h"
#include "streamer.h"

struct Outputs {
  FILE* packets;
  FILE* decoded;  // may be null
};

static bool write_packet(void* ctx, const uint8_t* data, uint16_t len) {
  Outputs* o = (Outputs*)ctx;
  uint8_t l[2] = {(uint8_t)(len & 0xFF), (uint8_t)(len >> 8)};
  fwrite(l, 1, 2, o->packets);
  fwrite(data, 1, len, o->packets);
  if (o->decoded) {
    PacketHeader h;
    if (!pkt_read_header(data, len, &h)) {
      fprintf(stderr, "firmware produced an invalid packet\n");
      exit(1);
    }
    AdpcmState st = {h.predictor, h.step_index};
    for (int i = 0; i < h.n_samples; i++) {
      const uint8_t b = data[PKT_HEADER_BYTES + i / 2];
      const int16_t v = adpcm_decode(&st, (i & 1) ? (b >> 4) : (b & 0x0F));
      fwrite(&v, 2, 1, o->decoded);  // host is little-endian
    }
  }
  return true;
}

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: %s IN.raw OUT.bin [gain] [payload_bytes]\n", argv[0]);
    return 2;
  }
  const float gain = argc > 3 ? (float)atof(argv[3]) : 10.0f;
  const int payload = argc > 4 ? atoi(argv[4]) : 200;

  FILE* in = fopen(argv[1], "rb");
  if (!in) return 1;
  std::vector<int16_t> x;
  int16_t buf[4096];
  size_t n;
  while ((n = fread(buf, 2, 4096, in)) > 0) x.insert(x.end(), buf, buf + n);
  fclose(in);

  Outputs out = {fopen(argv[2], "wb"), argc > 5 ? fopen(argv[5], "wb") : nullptr};
  if (!out.packets || (argc > 5 && !out.decoded)) return 1;
  static Streamer s;
  streamer_start(&s, gain, (uint16_t)payload, 0);
  // Feed PDM-sized blocks exactly like the firmware does.
  for (size_t off = 0; off + PDM_BLOCK_SAMPLES <= x.size(); off += PDM_BLOCK_SAMPLES)
    streamer_push_block(&s, (uint32_t)off, x.data() + off, PDM_BLOCK_SAMPLES, write_packet, &out);
  streamer_flush(&s, write_packet, &out);
  fclose(out.packets);
  if (out.decoded) fclose(out.decoded);
  fprintf(stderr, "packets=%u clipped_samples=%u\n", (unsigned)s.stats.packets_sent,
          (unsigned)s.stats.samples_clipped);
  return 0;
}
