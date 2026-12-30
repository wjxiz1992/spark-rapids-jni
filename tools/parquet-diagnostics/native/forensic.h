// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Only an event-confirmed winner can read the shared snapshot. Never retain
// the application device pointer. The CPU pointer is a non-dereferenceable
// identity until the Java buffer owner revalidates it under its close monitor.
typedef struct {
  long id;
  uint64_t copy;
  uintptr_t addr;
  size_t n, off, chunk, len;
  long long vma;
  pq_digest expected, observed;
  unsigned char* cpu;
} detail;
static _Thread_local detail pending;

static void select_detail(session* p, probe* q, long long vma, pq_digest const volatile* result)
{
  unsigned i   = q->first_bad;
  size_t chunk = q->stride * i;
  pending      = (detail){.id       = p->id,
                          .copy     = q->copy,
                          .addr     = q->addr,
                          .n        = q->n,
                          .off      = q->off,
                          .chunk    = chunk,
                          .len      = q->n - chunk < q->stride ? q->n - chunk : q->stride,
                          .vma      = vma,
                          .expected = q->parts[i],
                          .observed = result[i]};
}

JNIEXPORT jboolean JNICALL JNI(captureSource)(
  JNIEnv* env UNUSED, jclass c UNUSED, jlong id, jlong addr, jlong len, jlong logical)
{
  detail* d = &pending;
  if (!d->len || d->id != id || d->cpu || addr <= 0 || len <= 0 || logical < 0 ||
      addr > INT64_MAX - len || (uintptr_t)addr > d->addr || d->n > (size_t)len ||
      d->addr - addr > (size_t)len - d->n || (size_t)logical > d->off ||
      d->off - logical != d->addr - addr)
    return JNI_FALSE;
  d->cpu = malloc(d->len);
  if (d->cpu) memcpy(d->cpu, (void const*)(d->addr + d->chunk), d->len);
  return JNI_TRUE;
}

// One attempt per context. Use a fresh, CPU-populated pinned source so a
// bad DMA mapping of the original pool isn't silently reused. Use distinct
// readback memory, a new allocation and a private non-blocking stream.
// On uncertain completion do not free buffers still accessible to DMA.
static int retry_copy(unsigned char const* cpu, size_t n, unsigned char* out, char const** at)
{
  void *here = NULL, *stream = NULL, *pinned = NULL;
  uint64_t device = 0;
  int r = 0, busy = 0;
#define STEP(label, fn) \
  do {                  \
    *at = label;        \
    r   = (fn);         \
    if (r) goto finish; \
  } while (0)
  STEP("context", p_current(&here));
  if (here != ctx) return -2;
  STEP("stream", p_newstream(&stream, 1u));
  STEP("pin", p_alloc(&pinned, 2 * n, 0));
  STEP("alloc", p_devalloc(&device, n));
  unsigned char* back = (unsigned char*)pinned + n;
  memcpy(pinned, cpu, n);
  memset(back, 0, n);
  busy = 1;
  STEP("h2d", p_h2d(device, pinned, n, stream));
  STEP("d2h", p_d2h(back, device, n, stream));
  STEP("sync", p_sync(stream));
  busy = 0;
  memcpy(out, back, n);
  *at = "complete";
finish:
  if (!busy) {
    if (device) p_devfree(device);
    if (pinned) p_unpin(pinned);
    if (stream) p_dropstream(stream);
  }
#undef STEP
  return r;
}
static long first_difference(unsigned char const* a, unsigned char const* b, size_t n)
{
  for (size_t i = 0; i < n; i++)
    if (a[i] != b[i]) return (long)i;
  return -1;
}
JNIEXPORT void JNICALL JNI(finishDetail)(JNIEnv* env UNUSED, jclass c UNUSED)
{
  detail d = pending;
  pending  = (detail){0};
  if (!d.len) return;
  unsigned char const* gpu = snapshot;
  int source = -1, snap = !unequal(d.observed, pq_hash(gpu, d.len)), r = -1;
  long pos = -1, rel = -1, input = -1, rec = -1;
  long long vma      = -1;
  char const *status = "unavailable", *step = "source";
  char a[3] = "na", b[3] = "na", cval[3] = "na";
  if (d.cpu) {
    source              = !unequal(d.expected, pq_hash(d.cpu, d.len));
    pos                 = first_difference(d.cpu, gpu, d.len);
    unsigned char* copy = malloc(d.len);
    step                = "host_alloc";
    if (copy) r = retry_copy(d.cpu, d.len, copy, &step);
    if (!r) {
      rec = first_difference(d.cpu, copy, d.len);
      if (rec >= 0) rec += (long)d.chunk;
    }
    if (pos >= 0) {
      rel   = (long)d.chunk + pos;
      input = (long)d.off + rel;
      if (d.vma >= 0 && d.vma <= INT64_MAX - rel) vma = d.vma + rel;
      snprintf(a, sizeof(a), "%02x", d.cpu[pos]);
      snprintf(b, sizeof(b), "%02x", gpu[pos]);
      if (!r) snprintf(cval, sizeof(cval), "%02x", copy[pos]);
    }
    status = !source   ? "source_changed"
             : !snap   ? "snapshot_changed"
             : pos < 0 ? "no_byte_diff"
             : r       ? "recopy_failed"
                       : "ok";
    free(copy);
  }
  fprintf(stderr,
          "PQA FORENSIC dir=H2D id=%ld copy=%lu offset=%zu len=%zu status=%s"
          " chunk_offset=%zu chunk_len=%zu relative=%ld input_offset=%ld vma_offset=%lld"
          " cpu=%s gpu=%s recopy=%s source_stable=%d snapshot_stable=%d recopy_diff=%ld"
          " code=%d step=%s retry=staged\n",
          d.id,
          d.copy,
          d.off,
          d.n,
          status,
          d.chunk,
          d.len,
          rel,
          input,
          vma,
          a,
          b,
          cval,
          source,
          snap,
          rec,
          r,
          step);
  free(d.cpu);
}
