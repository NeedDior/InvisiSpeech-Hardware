// 16 kHz -> 8 kHz decimator with a proper anti-alias low-pass FIR.
//
// v0.1 averaged sample pairs, which only attenuates 3 dB at 4 kHz, so energy
// between 4 and 8 kHz folded back into the 0-4 kHz band. This uses a 63-tap
// equiripple FIR (pass 0-3.4 kHz, at least 56 dB down from 4 kHz), computed only
// for the samples that are kept. Group delay: 31 input samples (1.94 ms).
//
// No Arduino dependency; the host tests compile this file unchanged.
#pragma once

#include <stdint.h>

#include "fir_coeffs.h"

struct Decimator {
  float history[FIR_NUM_TAPS];  // circular buffer of the last input samples
  uint8_t pos;                  // index where the next input sample goes
  uint8_t phase;                // 0 or 1: emit an output on every second input
};

void decimator_reset(Decimator* d);

// Reset and fill the history with one value, so a stream that starts (or
// restarts after a gap) at a DC offset does not produce a filter transient.
void decimator_prime(Decimator* d, int16_t value);

// Feed n_in samples at 16 kHz. Writes up to n_in/2 + 1 samples at 8 kHz (float,
// int16 scale, not clipped) to out and returns how many were written.
int decimator_process(Decimator* d, const int16_t* in, int n_in, float* out);
