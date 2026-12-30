// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Standalone NVRTC source. No toolkit headers. Launch with exactly 256 threads
// per block and an output allocation of at least gridDim.x * 16 bytes.
typedef unsigned long long pq_u64;
typedef struct {
  pq_u64 x, y;
} pq_word_pair;
#ifdef PQ_EMULATE
#define PQ_INLINE static inline
#else
#define PQ_INLINE static __device__ __forceinline__
#endif

PQ_INLINE void pq_device_add(pq_word_pair* d, pq_u64 pos, pq_u64 v)
{
  pq_u64 z = v + (pos + 1) * 0x9e3779b97f4a7c15ULL;
  z        = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z        = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  z ^= z >> 31;
  d->x ^= z;
  d->y += ((z << 17) | (z >> 47)) ^ v;
}

PQ_INLINE pq_u64 pq_device_load(unsigned char const* p)
{
  if (((pq_u64)p & 7) == 0) return *(pq_u64 const*)p;
  if (((pq_u64)p & 3) == 0) {
    unsigned int const* a = (unsigned int const*)p;
    return (pq_u64)a[0] | ((pq_u64)a[1] << 32);
  }
  pq_u64 v = 0;
  for (unsigned j = 0; j < 8; j++)
    v |= (pq_u64)p[j] << (8 * j);
  return v;
}

// Word boundaries depend solely on logical offset, never on virtual alignment.
PQ_INLINE pq_word_pair pq_thread_digest(unsigned char const* data,
                                        pq_u64 n,
                                        pq_u64 tid,
                                        pq_u64 step)
{
  pq_word_pair d     = {0, 0};
  pq_u64 const whole = n / 8;
  for (pq_u64 i = tid; i < whole; i += step)
    pq_device_add(&d, i + 1, pq_device_load(data + i * 8));
  if (!tid) {
    pq_device_add(&d, 0, n);
    if (n % 8) {
      pq_u64 tail = 0;
      for (unsigned j = 0; j < n % 8; j++)
        tail |= (pq_u64)data[whole * 8 + j] << (8 * j);
      pq_device_add(&d, whole + 1, tail);
    }
  }
  return d;
}

#ifndef PQ_EMULATE
PQ_INLINE pq_word_pair pq_warp(pq_word_pair d)
{
#pragma unroll
  for (int delta = 16; delta; delta >>= 1) {
    d.x ^= __shfl_down_sync(0xffffffffu, d.x, delta);
    d.y += __shfl_down_sync(0xffffffffu, d.y, delta);
  }
  return d;
}

extern "C" __global__ void pq_digest_kernel(unsigned char const* data,
                                            unsigned long long n,
                                            pq_word_pair* out)
{
  __shared__ pq_word_pair sums[8];
  unsigned lane = threadIdx.x & 31u;
  unsigned warp = threadIdx.x >> 5;
  pq_word_pair d =
    pq_thread_digest(data, n, (pq_u64)blockIdx.x * 256 + threadIdx.x, (pq_u64)gridDim.x * 256);
  d = pq_warp(d);
  if (lane == 0) sums[warp] = d;
  __syncthreads();
  if (warp == 0) {
    pq_word_pair t = {0, 0};
    if (lane < 8) t = sums[lane];
    t = pq_warp(t);
    if (lane == 0) out[blockIdx.x] = t;
  }
}

// Private to this module/context. No spin waiting and no cross-stream ordering.
// Each slot is exclusive until a completed event. atomicInc wraps to zero.
// Only the first failing transfer can write the single shared snapshot.
__device__ unsigned votes[4096], failed[4096], claimed;

extern "C" __global__ void pq_read_kernel(unsigned char const* data,
                                          pq_u64 n,
                                          pq_word_pair* out,
                                          pq_u64 stride,
                                          unsigned slot,
                                          unsigned char* snapshot)
{
  __shared__ pq_word_pair sums[8];
  __shared__ unsigned capture;
  unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
  pq_u64 start = stride * blockIdx.x;
  pq_u64 count = n - start < stride ? n - start : stride;
  // One independently digested contiguous segment per block. Load the
  // complemented CPU digest before reusing this block's mapped output.
  pq_word_pair want = {0, 0};
  if (threadIdx.x == 0) want = out[blockIdx.x];
  pq_word_pair d = pq_thread_digest(data + start, count, threadIdx.x, 256);
  d              = pq_warp(d);
  if (!lane) sums[warp] = d;
  __syncthreads();
  if (!warp) {
    pq_word_pair t = {0, 0};
    if (lane < 8) t = sums[lane];
    t = pq_warp(t);
    if (!lane) {
      out[blockIdx.x] = t;
      capture         = 0;
      if (t.x != ~want.x || t.y != ~want.y) {
        // The largest reversed index is the earliest damaged segment.
        atomicMax(&failed[slot], gridDim.x - blockIdx.x);
        __threadfence();
      }
      if (atomicInc(&votes[slot], gridDim.x - 1u) == gridDim.x - 1u) {
        __threadfence();  // acquire all preceding failure votes
        unsigned bad = atomicExch(&failed[slot], 0u);
        if (bad && atomicCAS(&claimed, 0u, 1u) == 0u) {
          capture          = gridDim.x + 1u - bad;
          out[gridDim.x].x = capture;
        }
      }
    }
  }
  __syncthreads();
  if (capture) {
    pq_u64 from = (capture - 1u) * stride;
    pq_u64 len  = n - from < stride ? n - from : stride;
    for (pq_u64 i = threadIdx.x; i < len; i += 256)
      snapshot[i] = data[from + i];
  }
}
#endif
#undef PQ_INLINE
