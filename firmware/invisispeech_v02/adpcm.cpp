#include "adpcm.h"

// Standard IMA ADPCM tables (IMA Digital Audio Focus and Technical Working
// Groups, "Recommended Practices for Enhancing Digital Audio Compatibility in
// Multimedia Systems", rev 3.00, 1992).
static const int16_t kStepTable[89] = {
    7,     8,     9,     10,    11,    12,    13,    14,    16,    17,    19,    21,    23,
    25,    28,    31,    34,    37,    41,    45,    50,    55,    60,    66,    73,    80,
    88,    97,    107,   118,   130,   143,   157,   173,   190,   209,   230,   253,   279,
    307,   337,   371,   408,   449,   494,   544,   598,   658,   724,   796,   876,   963,
    1060,  1166,  1282,  1411,  1552,  1707,  1878,  2066,  2272,  2499,  2749,  3024,  3327,
    3660,  4026,  4428,  4871,  5358,  5894,  6484,  7132,  7845,  8630,  9493,  10442, 11487,
    12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767};

static const int8_t kIndexAdjust[8] = {-1, -1, -1, -1, 2, 4, 6, 8};

void adpcm_reset(AdpcmState* st) {
  st->predictor = 0;
  st->step_index = 0;
}

// Shared by encoder and decoder so both sides track identical state.
static int16_t apply_code(AdpcmState* st, uint8_t code) {
  const int32_t step = kStepTable[st->step_index];
  int32_t delta = step >> 3;
  if (code & 4) delta += step;
  if (code & 2) delta += step >> 1;
  if (code & 1) delta += step >> 2;

  int32_t p = (int32_t)st->predictor + ((code & 8) ? -delta : delta);
  if (p > 32767) p = 32767;
  if (p < -32768) p = -32768;
  st->predictor = (int16_t)p;

  int32_t idx = (int32_t)st->step_index + kIndexAdjust[code & 7];
  if (idx < 0) idx = 0;
  if (idx > 88) idx = 88;
  st->step_index = (uint8_t)idx;
  return st->predictor;
}

uint8_t adpcm_encode(AdpcmState* st, int16_t sample) {
  const int32_t step = kStepTable[st->step_index];
  int32_t diff = (int32_t)sample - (int32_t)st->predictor;
  uint8_t code = 0;
  if (diff < 0) {
    code = 8;
    diff = -diff;
  }
  int32_t s = step;
  if (diff >= s) {
    code |= 4;
    diff -= s;
  }
  s >>= 1;
  if (diff >= s) {
    code |= 2;
    diff -= s;
  }
  s >>= 1;
  if (diff >= s) code |= 1;

  apply_code(st, code);
  return code;
}

int16_t adpcm_decode(AdpcmState* st, uint8_t code) { return apply_code(st, code & 0x0F); }
