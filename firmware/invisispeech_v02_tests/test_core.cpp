// Host-side unit tests for the v0.2 firmware core (ADPCM, decimator, block
// queue, packet framing). Compiles the firmware's own source files with the
// host compiler; no hardware or Arduino core needed.
//
//   make test        (from this folder)

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#include "level_meter.h"
#include "adpcm.h"
#include "block_queue.h"
#include "decimator.h"
#include "packet.h"
#include "streamer.h"

static int g_failures = 0;
static int g_checks = 0;

#define CHECK(cond, ...)                                       \
  do {                                                         \
    g_checks++;                                                \
    if (!(cond)) {                                             \
      g_failures++;                                            \
      printf("  FAIL %s:%d: %s  ", __FILE__, __LINE__, #cond); \
      printf(__VA_ARGS__);                                     \
      printf("\n");                                            \
    }                                                          \
  } while (0)

static const double kPi = 3.14159265358979323846;

static std::vector<int16_t> sine16(double freq, double amp, int n, int fs = 16000) {
  std::vector<int16_t> x(n);
  for (int i = 0; i < n; i++) x[i] = (int16_t)lrint(amp * sin(2 * kPi * freq * i / fs));
  return x;
}

static double rms(const float* x, int n) {
  double s = 0;
  for (int i = 0; i < n; i++) s += (double)x[i] * x[i];
  return sqrt(s / n);
}

// ------------------------------------------------------------------ ADPCM ----

static void test_adpcm_roundtrip() {
  printf("adpcm: round trip on a 440 Hz tone\n");
  auto x = sine16(440, 8000, 8000, 8000);
  AdpcmState enc, dec;
  adpcm_reset(&enc);
  adpcm_reset(&dec);
  double sig = 0, err = 0;
  for (size_t i = 0; i < x.size(); i++) {
    int16_t y = adpcm_decode(&dec, adpcm_encode(&enc, x[i]));
    if (i > 200) {
      sig += (double)x[i] * x[i];
      err += ((double)x[i] - y) * ((double)x[i] - y);
    }
  }
  CHECK(enc.predictor == dec.predictor && enc.step_index == dec.step_index, "encoder/decoder state diverged");
  double snr = 10 * log10(sig / err);
  CHECK(snr > 20, "SNR %.1f dB", snr);
  printf("  SNR %.1f dB\n", snr);
}

// v0.1 stored the predictor in int16 before clamping, so a full-scale input
// wrapped it to the opposite rail. Drive the encoder with a full-scale square
// wave and make sure the decoded signal never jumps to the wrong rail.
static void test_adpcm_no_wrap() {
  printf("adpcm: full-scale square wave does not wrap\n");
  AdpcmState enc, dec;
  adpcm_reset(&enc);
  adpcm_reset(&dec);
  int wrong_sign = 0;
  for (int i = 0; i < 8000; i++) {
    const int16_t s = ((i / 40) & 1) ? -32768 : 32767;
    const int16_t y = adpcm_decode(&dec, adpcm_encode(&enc, s));
    const int phase = i % 40;
    // After settling inside each half period the output must sit near the rail.
    if (i > 400 && phase > 20) {
      if ((s > 0 && y < 16000) || (s < 0 && y > -16000)) wrong_sign++;
    }
  }
  CHECK(wrong_sign == 0, "%d settled samples on the wrong rail", wrong_sign);

  // Direct check of the clamp: predictor at the rail plus a big positive delta.
  AdpcmState st = {32700, 88};
  int16_t y = adpcm_decode(&st, 0x7);
  CHECK(y == 32767, "positive clamp gave %d", y);
  st = {-32700, 88};
  y = adpcm_decode(&st, 0xF);
  CHECK(y == -32768, "negative clamp gave %d", y);
}

// -------------------------------------------------------------- decimator ----

static double decimated_gain_db(double freq) {
  Decimator d;
  decimator_reset(&d);
  const double amp = 10000;
  auto x = sine16(freq, amp, 16000);
  std::vector<float> y(x.size() / 2 + 1);
  int n = decimator_process(&d, x.data(), (int)x.size(), y.data());
  // Skip the filter's start-up.
  double r = rms(y.data() + 100, n - 100);
  return 20 * log10(r / (amp / sqrt(2.0)));
}

static double pair_average_gain_db(double freq) {
  const double amp = 10000;
  auto x = sine16(freq, amp, 16000);
  std::vector<float> y(x.size() / 2);
  for (size_t i = 0; i + 1 < x.size(); i += 2) y[i / 2] = 0.5f * ((float)x[i] + (float)x[i + 1]);
  return 20 * log10(rms(y.data() + 100, (int)y.size() - 100) / (amp / sqrt(2.0)));
}

static void test_decimator() {
  printf("decimator: passband flat, alias band rejected\n");
  for (double f : {100.0, 500.0, 1000.0, 2000.0, 3000.0, 3400.0}) {
    double g = decimated_gain_db(f);
    CHECK(fabs(g) < 0.4, "%.0f Hz passband gain %.2f dB", f, g);
  }
  printf("  freq   v0.2 FIR   v0.1 pair-average   (level that aliases into 0-4 kHz)\n");
  for (double f : {4200.0, 5000.0, 6000.0, 7000.0, 7900.0}) {
    double g = decimated_gain_db(f);
    double g_old = pair_average_gain_db(f);
    printf("  %4.0f   %6.1f dB   %6.1f dB\n", f, g, g_old);
    CHECK(g < -50, "%.0f Hz alias only %.1f dB down", f, g);
  }

  // DC: priming gives exact unity output with no transient.
  Decimator d;
  decimator_prime(&d, 1234);
  std::vector<int16_t> c(512, 1234);
  std::vector<float> y(300);
  int n = decimator_process(&d, c.data(), (int)c.size(), y.data());
  CHECK(n == 256, "expected 256 outputs, got %d", n);
  float worst = 0;
  for (int i = 0; i < n; i++) worst = fmaxf(worst, fabsf(y[i] - 1234.0f));
  CHECK(worst < 0.5f, "primed DC output off by %.3f", worst);

  // Output count is exactly half for odd-sized chunks split across calls.
  decimator_reset(&d);
  int total = 0;
  std::vector<int16_t> z(77, 0);
  for (int k = 0; k < 10; k++) total += decimator_process(&d, z.data(), 77, y.data());
  CHECK(total == 385, "770 inputs gave %d outputs", total);
}

// ------------------------------------------------------------ block queue ----

static void test_block_queue() {
  printf("block queue: drops are counted and visible as a jump in start16\n");
  static BlockQueue q;
  bq_reset(&q);
  int16_t dummy[PDM_BLOCK_SAMPLES] = {0};
  // Producer fills the queue and then overflows by 3 blocks.
  for (int i = 0; i < BLOCK_QUEUE_LEN + 3; i++) {
    AudioBlock* s = bq_producer_slot(&q);
    if (s) {
      memcpy(s->samples, dummy, sizeof(dummy));
      s->samples[0] = (int16_t)i;
      bq_producer_commit(&q, PDM_BLOCK_SAMPLES);
    } else {
      bq_producer_drop(&q, PDM_BLOCK_SAMPLES);
    }
  }
  CHECK(q.dropped_blocks == 3, "dropped %u", (unsigned)q.dropped_blocks);
  for (int i = 0; i < BLOCK_QUEUE_LEN; i++) {
    const AudioBlock* b = bq_peek(&q);
    CHECK(b != nullptr, "missing block %d", i);
    if (!b) return;
    CHECK(b->start16 == (uint32_t)i * PDM_BLOCK_SAMPLES, "block %d start16 %u", i, (unsigned)b->start16);
    CHECK(b->samples[0] == i, "block %d content %d", i, b->samples[0]);
    bq_pop(&q);
  }
  CHECK(bq_peek(&q) == nullptr, "queue should be empty");
  AudioBlock* s = bq_producer_slot(&q);
  CHECK(s != nullptr, "slot after drain");
  bq_producer_commit(&q, PDM_BLOCK_SAMPLES);
  const AudioBlock* b = bq_peek(&q);
  CHECK(b->start16 == (uint32_t)(BLOCK_QUEUE_LEN + 3) * PDM_BLOCK_SAMPLES, "post-drop start16 %u",
        (unsigned)b->start16);
}

// ---------------------------------------------------------------- streamer ----

struct Captured {
  std::vector<std::vector<uint8_t>> packets;
  int fail_every = 0;  // make every Nth send fail (0 = never)
  int fail_first = 0;  // make the first N sends fail
  int calls = 0;
};

static bool capture_sink(void* ctx, const uint8_t* data, uint16_t len) {
  Captured* c = (Captured*)ctx;
  c->calls++;
  if (c->calls <= c->fail_first) return false;
  if (c->fail_every && c->calls % c->fail_every == 0) return false;
  c->packets.emplace_back(data, data + len);
  return true;
}

static std::vector<int16_t> decode_packet(const std::vector<uint8_t>& p, PacketHeader* h) {
  std::vector<int16_t> out;
  if (!pkt_read_header(p.data(), (uint16_t)p.size(), h)) return out;
  AdpcmState st = {h->predictor, h->step_index};
  for (int i = 0; i < h->n_samples; i++) {
    uint8_t byte = p[PKT_HEADER_BYTES + i / 2];
    out.push_back(adpcm_decode(&st, (i & 1) ? (byte >> 4) : (byte & 0x0F)));
  }
  return out;
}

static void push_signal(Streamer* s, const std::vector<int16_t>& x, Captured* cap, uint32_t start16 = 0,
                        int skip_block = -1) {
  for (size_t off = 0, k = 0; off + PDM_BLOCK_SAMPLES <= x.size(); off += PDM_BLOCK_SAMPLES, k++) {
    if ((int)k == skip_block) continue;  // simulate a PDM overrun
    streamer_push_block(s, start16 + (uint32_t)off, x.data() + off, PDM_BLOCK_SAMPLES, capture_sink, cap);
  }
}

static void test_payload_for_mtu() {
  printf("streamer: payload follows the ATT MTU\n");
  CHECK(streamer_payload_for_mtu(247, 200) == 200, "247 -> %u", streamer_payload_for_mtu(247, 200));
  CHECK(streamer_payload_for_mtu(247, 240) == 230, "cap -> %u", streamer_payload_for_mtu(247, 240));
  CHECK(streamer_payload_for_mtu(100, 200) == 82, "100 -> %u", streamer_payload_for_mtu(100, 200));
  CHECK(streamer_payload_for_mtu(23, 200) == 6, "23 -> %u", streamer_payload_for_mtu(23, 200));
}

static void test_streamer_framing() {
  printf("streamer: headers, continuity, independent decoding\n");
  static Streamer s;
  Captured cap;
  streamer_start(&s, 1.0f, 200, 5000 * PDM_BLOCK_SAMPLES);  // arbitrary non-zero start
  auto x = sine16(300, 3000, 16000 * 2);
  push_signal(&s, x, &cap, 5000 * PDM_BLOCK_SAMPLES);
  // 2 s at 8 kHz = 16000 samples = 40 full packets of 400.
  CHECK(cap.packets.size() == 40, "%zu packets", cap.packets.size());

  // Sequential decode of the whole stream (what a v0.1-style decoder would do).
  AdpcmState seq_state = {0, 0};
  uint32_t expect_index = 0;
  for (size_t k = 0; k < cap.packets.size(); k++) {
    PacketHeader h;
    auto y = decode_packet(cap.packets[k], &h);
    CHECK(cap.packets[k].size() == 214, "packet %zu len %zu", k, cap.packets[k].size());
    CHECK(h.seq == k, "packet %zu seq %u", k, h.seq);
    CHECK(h.sample_index == expect_index, "packet %zu index %u", k, (unsigned)h.sample_index);
    CHECK(h.n_samples == 400, "packet %zu n %u", k, h.n_samples);
    CHECK((h.flags & PKT_FLAG_STREAM_START) == (k == 0 ? PKT_FLAG_STREAM_START : 0), "packet %zu flags %x", k,
          h.flags);
    CHECK((h.flags & (PKT_FLAG_GAP | PKT_FLAG_CLIPPED)) == 0, "packet %zu flags %x", k, h.flags);
    CHECK(h.predictor == seq_state.predictor && h.step_index == seq_state.step_index,
          "packet %zu header state differs from running decoder", k);
    for (int i = 0; i < h.n_samples; i++) {
      uint8_t byte = cap.packets[k][PKT_HEADER_BYTES + i / 2];
      int16_t v = adpcm_decode(&seq_state, (i & 1) ? (byte >> 4) : (byte & 0x0F));
      if (v != y[i]) {
        CHECK(false, "packet %zu sample %d independent decode mismatch", k, i);
        break;
      }
    }
    expect_index += h.n_samples;
  }

  // The decoded audio should be the input tone (gain 1, 8 kHz, FIR delay ~15.5 samples).
  std::vector<int16_t> all;
  for (auto& p : cap.packets) {
    PacketHeader h;
    auto y = decode_packet(p, &h);
    all.insert(all.end(), y.begin(), y.end());
  }
  double sig = 0, err = 0;
  for (size_t i = 400; i < all.size(); i++) {
    double ref = 3000 * sin(2 * kPi * 300 * ((double)i - 15.5) / 8000);
    sig += ref * ref;
    err += (all[i] - ref) * (all[i] - ref);
  }
  double snr = 10 * log10(sig / err);
  CHECK(snr > 20, "end-to-end SNR %.1f dB", snr);
  printf("  end-to-end tone SNR %.1f dB\n", snr);
}

static void test_streamer_gap() {
  printf("streamer: PDM overrun shows up as GAP flag and index jump\n");
  static Streamer s;
  Captured cap;
  streamer_start(&s, 1.0f, 200, 0);
  auto x = sine16(300, 3000, PDM_BLOCK_SAMPLES * 20);
  push_signal(&s, x, &cap, 0, /*skip_block=*/7);
  CHECK(s.stats.samples_missing == PDM_BLOCK_SAMPLES / 2, "missing %u", (unsigned)s.stats.samples_missing);
  bool saw_gap = false;
  uint32_t expect = 0;
  for (size_t k = 0; k < cap.packets.size(); k++) {
    PacketHeader h;
    decode_packet(cap.packets[k], &h);
    CHECK(h.seq == k, "seq %u at %zu", h.seq, k);
    if (h.flags & PKT_FLAG_GAP) {
      saw_gap = true;
      CHECK(h.sample_index == expect + PDM_BLOCK_SAMPLES / 2, "gap index %u expected %u", (unsigned)h.sample_index,
            (unsigned)(expect + PDM_BLOCK_SAMPLES / 2));
      CHECK(h.sample_index == 8 * PDM_BLOCK_SAMPLES / 2, "gap packet should start where block 8 starts");
      expect = h.sample_index;
    }
    CHECK(h.sample_index == expect, "packet %zu index %u expected %u", k, (unsigned)h.sample_index,
          (unsigned)expect);
    expect += h.n_samples;
  }
  CHECK(saw_gap, "no GAP flag seen");
}

static void test_streamer_send_failure() {
  printf("streamer: failed notify marks the next packet\n");
  static Streamer s;
  Captured cap;
  cap.fail_every = 5;
  streamer_start(&s, 1.0f, 200, 0);
  auto x = sine16(300, 3000, 32000);  // 125 blocks -> exactly 40 packets
  push_signal(&s, x, &cap);
  CHECK(s.stats.packets_failed == 8, "failed %u", (unsigned)s.stats.packets_failed);
  CHECK(s.stats.packets_sent == 32, "sent %u", (unsigned)s.stats.packets_sent);
  // Packets 4, 9, 14, ... (0-based) were lost; the ones after them carry GAP.
  for (size_t k = 0; k < cap.packets.size(); k++) {
    PacketHeader h;
    decode_packet(cap.packets[k], &h);
    bool after_loss = (h.seq % 5 == 0) && h.seq > 0;
    CHECK(((h.flags & PKT_FLAG_GAP) != 0) == after_loss, "seq %u flags %x", h.seq, h.flags);
    CHECK(h.sample_index == (uint32_t)h.seq * 400, "seq %u index %u", h.seq, (unsigned)h.sample_index);
  }
}

static void test_streamer_start_flag_survives_failed_sends() {
  printf("streamer: STREAM_START stays pending until a packet carrying it is delivered\n");
  static Streamer s;
  Captured cap;
  cap.fail_first = 2;
  streamer_start(&s, 1.0f, 200, 0);
  auto x = sine16(300, 3000, 16000);  // 1 s -> 20 packets
  push_signal(&s, x, &cap);
  CHECK(!cap.packets.empty(), "no packets");
  PacketHeader h;
  decode_packet(cap.packets[0], &h);
  CHECK(h.flags & PKT_FLAG_STREAM_START, "first delivered packet lost STREAM_START (flags %x)", h.flags);
  CHECK(h.flags & PKT_FLAG_GAP, "first delivered packet should also carry GAP (flags %x)", h.flags);
  CHECK(h.seq == 2 && h.sample_index == 800, "seq %u index %u", h.seq, (unsigned)h.sample_index);
  for (size_t k = 1; k < cap.packets.size(); k++) {
    decode_packet(cap.packets[k], &h);
    CHECK((h.flags & (PKT_FLAG_STREAM_START | PKT_FLAG_GAP)) == 0, "packet %zu flags %x", k, h.flags);
  }
}

static void test_streamer_clipping() {
  printf("streamer: hot input sets CLIPPED and still decodes sanely\n");
  static Streamer s;
  Captured cap;
  streamer_start(&s, 10.0f, 200, 0);
  auto x = sine16(200, 8000, 16000);  // x10 gain -> 80000 peak, heavy clipping
  push_signal(&s, x, &cap);
  CHECK(s.stats.samples_clipped > 1000, "clipped %u", (unsigned)s.stats.samples_clipped);
  int clipped_pkts = 0, wrong_rail = 0;
  for (auto& p : cap.packets) {
    PacketHeader h;
    auto y = decode_packet(p, &h);
    if (h.flags & PKT_FLAG_CLIPPED) clipped_pkts++;
    for (size_t i = 0; i < y.size(); i++) {
      double ref = sin(2 * kPi * 200 * ((double)(h.sample_index + i) - 15.5) / 8000);
      if (ref > 0.5 && y[i] < 0) wrong_rail++;
      if (ref < -0.5 && y[i] > 0) wrong_rail++;
    }
  }
  CHECK(clipped_pkts == (int)cap.packets.size(), "%d of %zu packets flagged", clipped_pkts, cap.packets.size());
  CHECK(wrong_rail == 0, "%d samples on the wrong rail (predictor wrap)", wrong_rail);
}

static void test_header_roundtrip() {
  printf("packet: header write/read round trip and validation\n");
  PacketHeader h = {PKT_FORMAT_VERSION, 0x05, 0xBEEF, 0x12345678u, -12345, 77, 3};
  uint8_t buf[PKT_HEADER_BYTES + 2];
  pkt_write_header(buf, h);
  buf[14] = 0x21;
  buf[15] = 0x03;
  PacketHeader r;
  CHECK(pkt_read_header(buf, sizeof(buf), &r), "valid header rejected");
  CHECK(r.flags == 0x05 && r.seq == 0xBEEF && r.sample_index == 0x12345678u && r.predictor == -12345 &&
            r.step_index == 77 && r.n_samples == 3,
        "fields changed");
  CHECK(!pkt_read_header(buf, sizeof(buf) - 1, &r), "wrong length accepted");
  buf[0] = 1;
  CHECK(!pkt_read_header(buf, sizeof(buf), &r), "wrong version accepted");
}

static void test_level_meter() {
  printf("level meter: tells a dead PDM line from a quiet sensor\n");
  LevelMeter m;
  level_reset(&m);
  CHECK(level_verdict(&m) == LEVEL_NO_DATA, "verdict %d", (int)level_verdict(&m));
  CHECK(level_ac_rms(&m) == 0.0f, "rms %f", level_ac_rms(&m));

  int16_t buf[1600];
  for (int16_t stuck : {(int16_t)0, (int16_t)INT16_MIN, (int16_t)INT16_MAX}) {
    for (int16_t& v : buf) v = stuck;
    level_reset(&m);
    level_push(&m, buf, 1600);
    CHECK(level_verdict(&m) == LEVEL_FLAT, "stuck at %d", stuck);
  }

  // 1000-peak sine on a DC offset: RMS must ignore the offset.
  for (int i = 0; i < 1600; i++) buf[i] = (int16_t)lround(255 + 1000 * sin(2 * M_PI * i / 16.0));
  level_reset(&m);
  level_push(&m, buf, 800);
  level_push(&m, buf + 800, 800);
  CHECK(m.n == 1600, "n %u", (unsigned)m.n);
  CHECK(level_verdict(&m) == LEVEL_ALIVE, "verdict %d", (int)level_verdict(&m));
  CHECK(fabs(level_mean(&m) - 255) < 1, "mean %f", level_mean(&m));
  CHECK(fabs(level_ac_rms(&m) - 707.1) < 2, "rms %f", level_ac_rms(&m));

  buf[5] = INT16_MAX;
  level_push(&m, buf, 1600);
  CHECK(level_verdict(&m) == LEVEL_CLIPPING, "verdict %d", (int)level_verdict(&m));
}

int main() {
  test_level_meter();
  test_adpcm_roundtrip();
  test_adpcm_no_wrap();
  test_decimator();
  test_block_queue();
  test_payload_for_mtu();
  test_header_roundtrip();
  test_streamer_framing();
  test_streamer_gap();
  test_streamer_send_failure();
  test_streamer_start_flag_survives_failed_sends();
  test_streamer_clipping();
  printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
