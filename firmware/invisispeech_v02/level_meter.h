// Level statistics for the bench wiring test (serial command 'w').
// Header-only, no Arduino dependency, so it is covered by the host tests.
#pragma once

#include <math.h>
#include <stdint.h>

struct LevelMeter {
  int16_t min;
  int16_t max;
  int64_t sum;
  int64_t sum_sq;
  uint32_t n;
};

inline void level_reset(LevelMeter* m) { *m = {INT16_MAX, INT16_MIN, 0, 0, 0}; }

inline void level_push(LevelMeter* m, const int16_t* s, int n) {
  for (int i = 0; i < n; i++) {
    if (s[i] < m->min) m->min = s[i];
    if (s[i] > m->max) m->max = s[i];
    m->sum += s[i];
    m->sum_sq += (int32_t)s[i] * s[i];
  }
  m->n += (uint32_t)n;
}

inline float level_mean(const LevelMeter* m) { return m->n ? (float)m->sum / m->n : 0.0f; }

// RMS around the mean, so the sensor's DC offset does not count as signal.
inline float level_ac_rms(const LevelMeter* m) {
  if (!m->n) return 0.0f;
  const double mean = (double)m->sum / m->n;
  const double var = (double)m->sum_sq / m->n - mean * mean;
  return var > 0 ? (float)sqrt(var) : 0.0f;
}

enum LevelVerdict { LEVEL_NO_DATA, LEVEL_FLAT, LEVEL_CLIPPING, LEVEL_ALIVE };

// A PDM line that is stuck (sensor unpowered, DATA or CLK not connected) decodes to
// a constant. A working sensor always shows at least its own noise.
inline LevelVerdict level_verdict(const LevelMeter* m) {
  if (m->n == 0) return LEVEL_NO_DATA;
  if ((int32_t)m->max - m->min < 4) return LEVEL_FLAT;
  if (m->max == INT16_MAX || m->min == INT16_MIN) return LEVEL_CLIPPING;
  return LEVEL_ALIVE;
}
