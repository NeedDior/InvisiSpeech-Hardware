#include "streamer.h"

#include <string.h>

static const float kDcAlpha = 0.005f;  // one-pole DC tracker at 8 kHz, about 6 Hz corner

uint16_t streamer_payload_for_mtu(uint16_t att_mtu, uint16_t preferred_payload_bytes) {
  // A notification carries at most ATT_MTU - 3 bytes.
  int32_t room = (int32_t)att_mtu - 3 - PKT_HEADER_BYTES;
  if (room < 2) room = 2;
  if (room > PKT_MAX_PAYLOAD_BYTES) room = PKT_MAX_PAYLOAD_BYTES;
  if (room > preferred_payload_bytes) room = preferred_payload_bytes;
  return (uint16_t)(room & ~1);
}

void streamer_start(Streamer* s, float gain, uint16_t payload_bytes, uint32_t first_start16) {
  memset(s, 0, sizeof(*s));
  if (payload_bytes > PKT_MAX_PAYLOAD_BYTES) payload_bytes = PKT_MAX_PAYLOAD_BYTES;
  if (payload_bytes < 2) payload_bytes = 2;
  s->gain = gain;
  s->samples_per_packet = (uint16_t)((payload_bytes & ~1) * 2);
  decimator_reset(&s->dec);
  adpcm_reset(&s->adpcm);
  s->expected_start16 = first_start16;
  s->next_index8 = 0;
  s->seq = 0;
  s->pending_flags = PKT_FLAG_STREAM_START;
  s->hdr.n_samples = 0;
}

static void emit(Streamer* s, packet_sink_t sink, void* ctx) {
  if (s->hdr.n_samples == 0) return;
  const uint16_t len = (uint16_t)(PKT_HEADER_BYTES + (s->hdr.n_samples + 1) / 2);
  pkt_write_header(s->buf, s->hdr);
  if (sink(ctx, s->buf, len)) {
    s->stats.packets_sent++;
  } else {
    s->stats.packets_failed++;
    s->pending_flags |= PKT_FLAG_GAP;
    // Keep STREAM_START until a packet carrying it is actually delivered. Otherwise a
    // receiver that saw an earlier stream cannot tell that a new one began.
    s->pending_flags |= (uint8_t)(s->hdr.flags & PKT_FLAG_STREAM_START);
  }
  s->seq++;
  s->hdr.n_samples = 0;
}

void streamer_flush(Streamer* s, packet_sink_t sink, void* ctx) { emit(s, sink, ctx); }

static void add_sample(Streamer* s, int16_t pcm, bool clipped, packet_sink_t sink, void* ctx) {
  if (s->hdr.n_samples == 0) {
    // Snapshot the decoder state the host needs to decode this packet alone.
    s->hdr.version = PKT_FORMAT_VERSION;
    s->hdr.flags = s->pending_flags;
    s->pending_flags = 0;
    s->hdr.seq = s->seq;
    s->hdr.sample_index = s->next_index8;
    s->hdr.predictor = s->adpcm.predictor;
    s->hdr.step_index = s->adpcm.step_index;
  }
  const uint8_t code = adpcm_encode(&s->adpcm, pcm);
  uint8_t* payload = s->buf + PKT_HEADER_BYTES;
  const uint16_t i = s->hdr.n_samples;
  if (i & 1)
    payload[i >> 1] |= (uint8_t)(code << 4);
  else
    payload[i >> 1] = code;
  if (clipped) {
    s->hdr.flags |= PKT_FLAG_CLIPPED;
    s->stats.samples_clipped++;
  }
  s->hdr.n_samples++;
  s->next_index8++;
  if (s->hdr.n_samples >= s->samples_per_packet) emit(s, sink, ctx);
}

void streamer_push_block(Streamer* s, uint32_t start16, const int16_t* samples, int n, packet_sink_t sink,
                         void* ctx) {
  if (start16 != s->expected_start16) {
    // Blocks were dropped before reaching us. Close the current packet, move the
    // 8 kHz clock forward by the missing time and restart the filter so stale
    // history does not smear across the hole.
    emit(s, sink, ctx);
    const uint32_t missing16 = start16 - s->expected_start16;
    s->stats.samples_missing += missing16 / 2;
    s->next_index8 += missing16 / 2;
    s->pending_flags |= PKT_FLAG_GAP;
    s->primed = false;
  }
  if (!s->primed && n > 0) {
    // Seed with the first real sample so the PDM DC offset does not cause a
    // start-up transient through the FIR and a slow (~30 ms) DC settle.
    decimator_prime(&s->dec, samples[0]);
    if (s->next_index8 == 0) s->dc = (float)samples[0];
    s->primed = true;
  }
  s->expected_start16 = start16 + (uint32_t)n;

  float dec_out[PDM_MAX_BLOCK / 2 + 1];
  int done = 0;
  while (done < n) {
    int chunk = n - done;
    if (chunk > PDM_MAX_BLOCK) chunk = PDM_MAX_BLOCK;
    const int m = decimator_process(&s->dec, samples + done, chunk, dec_out);
    done += chunk;
    for (int j = 0; j < m; j++) {
      s->dc += kDcAlpha * (dec_out[j] - s->dc);
      float x = (dec_out[j] - s->dc) * s->gain;
      bool clipped = false;
      if (x > 32767.0f) {
        x = 32767.0f;
        clipped = true;
      } else if (x < -32768.0f) {
        x = -32768.0f;
        clipped = true;
      }
      // Round to nearest rather than truncate toward zero.
      const int16_t pcm = (int16_t)(x >= 0.0f ? x + 0.5f : x - 0.5f);
      add_sample(s, pcm, clipped, sink, ctx);
    }
  }
}
