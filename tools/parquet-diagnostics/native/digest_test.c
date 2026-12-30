// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/* CPU-only emulation of the per-thread device calculation and shuffle tree.
 * gcc -std=c11 -O2 -Wall -Wextra -fsanitize=undefined digest_test.c -o digest_test
 */
#define _GNU_SOURCE
#include "digest.h"
#include "digest_ptx.h"

#include <assert.h>
#include <stdio.h>
#include <sys/mman.h>
#include <unistd.h>
#define PQ_EMULATE
#include "digest.cu"

_Static_assert(sizeof(pq_word_pair) == 16 && sizeof(pq_digest) == 16, "pair layout");
static inline int same(pq_digest a, pq_digest b) { return a.x == b.x && a.y == b.y; }
static pq_word_pair warp(pq_word_pair* a)
{
  for (int s = 16; s; s /= 2)
    for (int j = 0; j < s; ++j) {
      a[j].x ^= a[j + s].x;
      a[j].y += a[j + s].y;
    }
  return a[0];
}

static pq_digest emulate(unsigned char const* src, size_t n)
{
  pq_digest total = {0, 0};
  unsigned count  = pq_blocks(n);
  for (unsigned i = 0; i < count; i++) {
    pq_word_pair shared[32] = {{0, 0}};
    for (unsigned w = 0; w < 8; ++w) {
      pq_word_pair lanes[32];
      for (unsigned l = 0; l < 32; ++l) {
        lanes[l] = pq_thread_digest(src, n, i * 256 + w * 32 + l, count * 256);
      }
      shared[w] = warp(lanes);
    }
    pq_word_pair a = warp(shared);
    total.x ^= a.x;
    total.y += a.y;
  }
  return total;
}

int main(void)
{
  assert(pq_blocks(0) == 1 && pq_blocks(65536) == 1 && pq_blocks(65537) == 2);
  assert(pq_blocks(32 * 65536) == 32 && pq_blocks(SIZE_MAX) == 32);
  assert(strlen(pq_ptx) + 1 == sizeof pq_ptx);
  assert(strstr(pq_ptx, ".target sm_75") && strstr(pq_ptx, ".entry pq_digest_kernel("));
  assert(same(pq_hash(NULL, 0), emulate(NULL, 0)));
  size_t const page = (size_t)sysconf(_SC_PAGESIZE), bytes = 4 * 1024 * 1024;
  unsigned char* a =
    mmap(NULL, bytes + page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  unsigned char* b =
    mmap(NULL, bytes + page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  assert(a != MAP_FAILED && b != MAP_FAILED);
  assert(!mprotect(a + bytes, page, PROT_NONE) && !mprotect(b + bytes, page, PROT_NONE));
  for (size_t i = 0; i < bytes; i++)
    a[i] = (unsigned char)((i * 1237u ^ (i >> 8) ^ (i >> 17)) + 77);
  size_t cases = 0, flips = 0;
  size_t const extra[] = {511,    512,    513,     1023,    1024,    2047,   2048,   2049,
                          4095,   4096,   4097,    65535,   65536,   65537,  129212, 131071,
                          131072, 131073, 2097151, 2097152, 2097153, 4000003};
  for (size_t k = 0; k <= 256 + sizeof(extra) / sizeof(*extra); k++) {
    size_t const n   = k <= 256 ? k : extra[k - 257];
    unsigned char* p = a + bytes - n;
    pq_digest ref    = pq_hash(p, n);
    assert(same(ref, emulate(p, n)));
    assert(!n || !same(ref, pq_hash(p, n - 1)));
    for (size_t off = 0; off < 8; off++) {
      unsigned char* q = b + off;
      memcpy(q, p, n);
      assert(same(ref, pq_hash(q, n)) && same(ref, emulate(q, n)));
      cases++;
      if (n) {
        size_t pos = (off % 3 == 0 ? 0 : (off % 3 == 1 ? n / 2 : n - 1));
        q[pos] ^= (unsigned char)(1u << off);
        pq_digest observed = emulate(q, n);
        assert(!same(ref, observed) && same(observed, pq_hash(q, n)));
        flips++;
      }
    }
  }
  unsigned char zero[40] = {0};
  for (size_t n = 1; n < sizeof(zero); ++n)
    assert(!same(pq_hash(zero, n), pq_hash(zero, n - 1)));
  uint64_t swapped[] = {0, 1, 1, 0};
  assert(!same(pq_hash(swapped, 16), pq_hash(swapped + 2, 16)));
  printf("PASS CPU-only emulation slices=%zu flips=%zu guard-pages=on PTX-bytes=%zu\n",
         cases,
         flips,
         sizeof pq_ptx);
  return 0;
}
