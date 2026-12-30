// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef PQ_DIAG_DIGEST_H
#define PQ_DIAG_DIGEST_H
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* Non-cryptographic transfer diagnostic, not a proof of byte equality. */
typedef struct {
  uint64_t x, y;
} pq_digest;

static inline unsigned pq_blocks(size_t n)
{
  size_t const index = n ? (n - 1) / 65536u : 0;
  return index < 32 ? (unsigned)index + 1u : 32u;
}

/* One length token at position zero, then little-endian data words at
 * positions 1..ceil(n/8). SplitMix64 finalizer, XOR and additive reductions.
 * Keep the per-word calculation in sync with pq_device_add in digest.cu. */
static inline void pq_host_add(pq_digest* d, uint64_t pos, uint64_t v)
{
  uint64_t z = v + (pos + 1) * UINT64_C(0x9e3779b97f4a7c15);
  z          = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
  z          = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
  z ^= z >> 31;
  d->x ^= z;
  d->y += ((z << 17) | (z >> 47)) ^ v;
}

static inline pq_digest pq_hash(void const* data, size_t n)
{
  unsigned char const* p = (unsigned char const*)data;
  size_t const whole     = n / 8;
  pq_digest d            = {0, 0};
  pq_host_add(&d, 0, n);
  for (size_t i = 0; i < whole; i++) {
    uint64_t v;
    memcpy(&v, p + i * 8, 8);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    v = __builtin_bswap64(v);
#endif
    pq_host_add(&d, i + 1, v);
  }
  if (n % 8) {
    uint64_t v = 0;
    for (size_t j = 0; j < n % 8; j++)
      v |= (uint64_t)p[whole * 8 + j] << (8 * j);
    pq_host_add(&d, whole + 1, v);
  }
  return d;
}
#endif
