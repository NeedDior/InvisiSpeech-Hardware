#include "decimator.h"

#include <string.h>

void decimator_reset(Decimator* d) {
  memset(d->history, 0, sizeof(d->history));
  d->pos = 0;
  d->phase = 0;
}

void decimator_prime(Decimator* d, int16_t value) {
  decimator_reset(d);
  for (int i = 0; i < FIR_NUM_TAPS; i++) d->history[i] = (float)value;
}

int decimator_process(Decimator* d, const int16_t* in, int n_in, float* out) {
  int n_out = 0;
  for (int i = 0; i < n_in; i++) {
    d->history[d->pos] = (float)in[i];
    d->pos = (uint8_t)((d->pos + 1) % FIR_NUM_TAPS);
    d->phase ^= 1;
    if (d->phase == 0) continue;  // keep every second sample, starting with the first

    // history[pos] is now the oldest sample; walk from newest to oldest.
    float acc = 0.0f;
    int idx = d->pos;
    for (int k = 0; k < FIR_NUM_TAPS; k++) {
      idx = (idx == 0) ? FIR_NUM_TAPS - 1 : idx - 1;
      acc += kFirCoeffs[k] * d->history[idx];
    }
    out[n_out++] = acc;
  }
  return n_out;
}
