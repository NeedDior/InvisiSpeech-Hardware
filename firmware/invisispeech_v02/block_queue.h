// Single-producer / single-consumer queue of PDM audio blocks.
//
// Fix over v0.1: the PDM interrupt used to memcpy into one shared buffer that
// loop() could still be reading, so blocks were torn or silently replaced. Now
// the interrupt copies each block into its own slot, stamps it with the index of
// its first 16 kHz sample, and moves on. If loop() falls behind and the queue is
// full, the block is dropped but the sample counter still advances, so the
// consumer sees exactly how many samples are missing and where.
//
// Producer: PDM interrupt. Consumer: loop(). Header-only, no Arduino dependency.
#pragma once

#include <stdint.h>

#ifndef PDM_BLOCK_SAMPLES
#define PDM_BLOCK_SAMPLES 256  // matches the PDM library's 512-byte buffer, 16 ms at 16 kHz
#endif
#ifndef BLOCK_QUEUE_LEN
#define BLOCK_QUEUE_LEN 16  // power of two; 16 blocks = 256 ms of slack
#endif

static_assert((BLOCK_QUEUE_LEN & (BLOCK_QUEUE_LEN - 1)) == 0, "BLOCK_QUEUE_LEN must be a power of two");

struct AudioBlock {
  uint32_t start16;  // index of samples[0] in the 16 kHz stream
  uint16_t n;        // valid samples
  int16_t samples[PDM_BLOCK_SAMPLES];
};

struct BlockQueue {
  AudioBlock blocks[BLOCK_QUEUE_LEN];
  volatile uint32_t head;            // written by producer only
  volatile uint32_t tail;            // written by consumer only
  volatile uint32_t next_start16;    // producer's running 16 kHz sample counter
  volatile uint32_t dropped_blocks;  // producer: blocks lost because the queue was full
};

inline void bq_reset(BlockQueue* q) {
  q->head = 0;
  q->tail = 0;
  q->next_start16 = 0;
  q->dropped_blocks = 0;
}

// ---- producer side (interrupt) ----

// Returns a free slot, or nullptr if the queue is full.
inline AudioBlock* bq_producer_slot(BlockQueue* q) {
  if (q->head - q->tail >= BLOCK_QUEUE_LEN) return nullptr;
  return &q->blocks[q->head & (BLOCK_QUEUE_LEN - 1)];
}

// Publish the slot returned by bq_producer_slot after filling n samples.
inline void bq_producer_commit(BlockQueue* q, uint16_t n) {
  AudioBlock* b = &q->blocks[q->head & (BLOCK_QUEUE_LEN - 1)];
  b->start16 = q->next_start16;
  b->n = n;
  q->next_start16 = q->next_start16 + n;
  __atomic_signal_fence(__ATOMIC_RELEASE);  // block contents before head
  q->head = q->head + 1;
}

// Account for a block that could not be queued.
inline void bq_producer_drop(BlockQueue* q, uint16_t n) {
  q->next_start16 = q->next_start16 + n;
  q->dropped_blocks = q->dropped_blocks + 1;
}

// ---- consumer side (loop) ----

inline const AudioBlock* bq_peek(BlockQueue* q) {
  if (q->head == q->tail) return nullptr;
  __atomic_signal_fence(__ATOMIC_ACQUIRE);
  return &q->blocks[q->tail & (BLOCK_QUEUE_LEN - 1)];
}

inline void bq_pop(BlockQueue* q) {
  __atomic_signal_fence(__ATOMIC_RELEASE);  // finish reading before freeing the slot
  q->tail = q->tail + 1;
}
