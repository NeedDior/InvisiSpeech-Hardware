// IMA ADPCM (4 bits per sample) encoder and decoder.
//
// Plain C++ with no Arduino dependency, so the same file is compiled into the
// firmware and into the host-side tests.
//
// Fix over v0.1: the predictor is computed in 32 bits and clamped to the int16
// range. In v0.1 it was stored in an int16_t before the clamp, so a loud input
// could wrap from +32767 to -32768 and the decoded audio exploded (simulation:
// 9% command accuracy with the wrap versus 74% with the clamp at hot input).
#pragma once

#include <stdint.h>

struct AdpcmState {
  int16_t predictor;
  uint8_t step_index;  // 0..88
};

void adpcm_reset(AdpcmState* st);

// Encode one sample and update the state. Returns a 4-bit code (0..15).
uint8_t adpcm_encode(AdpcmState* st, int16_t sample);

// Decode one code and update the state. Returns the reconstructed sample.
int16_t adpcm_decode(AdpcmState* st, uint8_t code);
