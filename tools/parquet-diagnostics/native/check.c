// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Linux x86-64. Diagnostic for cudf 15243b16 / CUDA 12 PTDS, isolated replay only.
// Observe only the two JNI byte-copy call sites, never write application buffers.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>
extern unsigned long crc32(unsigned long, unsigned char const*, unsigned int);

#define ONE    "_ZN4cudf6detail12memcpy_asyncEPvPKvmN4cuda3__410stream_refE"
#define MANY   "_ZN4cudf6detail18memcpy_batch_asyncEPKPvPKPKvPKmmN4cuda3__410stream_refE"
#define INPUT  "_ZN4cudf3jni24multi_host_buffer_source11device_readEmmPhN4cuda3__410stream_refE"
#define OUTPUT "_ZN4cudf3jni20jni_writer_data_sink12device_writeEPKvmN4cuda3__410stream_refE"
#define OUTPUT_ASYNC \
  "_ZN4cudf3jni20jni_writer_data_sink18device_write_asyncEPKvmN4cuda3__410stream_refE"
enum { READ = 1, WRITE = 2, BLOCK = 1024 * 1024 };
typedef int (*one_fn)(void*, void const*, size_t, void*);
typedef int (*many_fn)(void* const*, void const* const*, size_t const*, size_t, void*);
static one_fn orig;
static many_fn batch;
#include "digest.h"
#include "digest_ptx.h"
#include "digest_sm75.h"
#include "digest_sm89.h"
static int (*p_attr)(int*, int, int);
// Driver API only. _ptsz keeps the binary's PTDS interpretation of stream 0.
static int (*p_current)(void**), (*p_device)(int*), (*p_uuid)(unsigned char*, int);
static int (*p_load)(void**, void const*), (*p_func)(void**, void*, char const*);
static int (*p_alloc)(void**, size_t, unsigned), (*p_map)(uint64_t*, void*, unsigned);
static int (*p_create)(void**, unsigned), (*p_record)(void*, void*), (*p_query)(void*);
static int (*p_capture)(void*, int*);
static int (*p_launch)(void*,
                       unsigned,
                       unsigned,
                       unsigned,
                       unsigned,
                       unsigned,
                       unsigned,
                       unsigned,
                       void*,
                       void**,
                       void**);
static int (*p_newstream)(void**, unsigned), (*p_sync)(void*), (*p_dropstream)(void*);
static int (*p_devalloc)(uint64_t*, size_t), (*p_devfree)(uint64_t), (*p_unpin)(void*);
static int (*p_h2d)(uint64_t, void const*, size_t, void*), (*p_d2h)(void*, uint64_t, size_t, void*);
static int bind_driver(void)
{
  void* cu = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  if (!cu) return 0;
#define GET(name, sym) \
  if (!(p_##name = dlsym(cu, #sym))) return 0
  GET(attr, cuDeviceGetAttribute);
  GET(current, cuCtxGetCurrent);
  GET(device, cuCtxGetDevice);
  GET(uuid, cuDeviceGetUuid);
  GET(load, cuModuleLoadData);
  GET(func, cuModuleGetFunction);
  GET(alloc, cuMemHostAlloc);
  GET(map, cuMemHostGetDevicePointer_v2);
  GET(create, cuEventCreate);
  GET(record, cuEventRecord_ptsz);
  GET(query, cuEventQuery);
  GET(capture, cuStreamIsCapturing_ptsz);
  GET(launch, cuLaunchKernel_ptsz);
  GET(newstream, cuStreamCreate);
  GET(sync, cuStreamSynchronize_ptsz);
  GET(dropstream, cuStreamDestroy_v2);
  GET(devalloc, cuMemAlloc_v2);
  GET(devfree, cuMemFree_v2);
  GET(unpin, cuMemFreeHost);
  GET(h2d, cuMemcpyHtoDAsync_v2_ptsz);
  GET(d2h, cuMemcpyDtoHAsync_v2_ptsz);
#undef GET
  return 1;
}
// One executor, one primary context. Keep the arena and events for its lifetime.
// Slots whose completion is uncertain are never recycled. No exit-time driver calls.
enum { CAPACITY = 4096, WIDTH = 128, SNAP = 16 * BLOCK };
static pthread_mutex_t pool = PTHREAD_MUTEX_INITIALIZER;
static _Atomic int ready;
static int stack[CAPACITY], available_slots;
static void *events[CAPACITY], *ctx, *module, *kernel, *arena;
static uint64_t mapped, mapped_snapshot;
static void *read_kernel, *snapshot;
static pq_digest* results(int slot) { return (pq_digest*)arena + (size_t)slot * (WIDTH + 1); }
static unsigned pieces(size_t n)
{
  if (n > (size_t)SNAP * WIDTH) return 0;  // retain v4 whole-copy coverage above 2 GiB
  unsigned k = (unsigned)(1 + (n - 1) / (4 * BLOCK));
  if (k > WIDTH) k = WIDTH;
  return k > pq_blocks(n) ? k : pq_blocks(n);
}
static char uuid[33] = "unknown";
typedef struct probe {
  uintptr_t addr;
  size_t n;
  long off;
  int slot, done, diff;
  uint64_t copy;
  pq_digest cpu;
  unsigned blocks, first_bad;
  size_t stride;
  struct probe* next;
  pq_digest parts[];
} probe;
static _Atomic uint64_t checked[3], total[3], errors, differences, split;
static pthread_once_t init = PTHREAD_ONCE_INIT;
#include <jni.h>
#define JNI(name) Java_ai_rapids_cudf_PqDiag_##name
#define UNUSED    __attribute__((unused))
// Linux amd64 glibc. Keep the pre-2.34 ABI so older images can use the probe.
__asm__(".symver dladdr,dladdr@GLIBC_2.2.5");
__asm__(".symver dlopen,dlopen@GLIBC_2.2.5");
__asm__(".symver dlsym,dlsym@GLIBC_2.2.5");
__asm__(".symver pthread_once,pthread_once@GLIBC_2.2.5");
static int enabled;
static void* target;
static _Thread_local long current;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
enum { SLAB = 65536 };
typedef struct span {
  uintptr_t addr;
  size_t n, off;
  struct span* next;
  uint32_t hashes[];
} span;
typedef struct session {
  long id;
  int write;
  pthread_mutex_t sample;
  uint64_t copies, bytes, linked, linked_bytes, callbacks, bad, gaps;
  span* ranges;
  probe *first, *tail;
  uint64_t submitted, pre_callback, at_callback;
  struct session* next;
} session;
static session* head;

static session* lookup(long id)
{
  for (session* p = head; p; p = p->next)
    if (p->id == id) return p;
  return NULL;
}
static void bind_symbols(void)
{
  // This .so and its exact libcudf dependency form the same local dlopen group.
  void* lib = dlopen("libcudf.so", RTLD_NOW | RTLD_NOLOAD);
  if (!lib) return;
  orig  = (one_fn)dlsym(lib, ONE);
  batch = (many_fn)dlsym(lib, MANY);
  Dl_info info;
  if (!orig || !batch || !dladdr((void*)orig, &info)) return;
  target  = info.dli_fbase;
  enabled = dlsym(lib, INPUT) && dlsym(lib, OUTPUT) && dlsym(lib, OUTPUT_ASYNC) && bind_driver();
}
JNIEXPORT jboolean JNICALL JNI(bound)(JNIEnv* env UNUSED, jclass c UNUSED)
{
  pthread_once(&init, bind_symbols);
  Dl_info a, b;
  if (!orig || !batch || !target || !dladdr((void*)orig, &a) || !dladdr((void*)JNI(bound), &b))
    return JNI_FALSE;
  char const* base = strrchr(b.dli_fname, '/');
  if (!base) return JNI_FALSE;
  size_t prefix = (size_t)(base - b.dli_fname) + 1;
  return strncmp(a.dli_fname, b.dli_fname, prefix) == 0 &&
         strcmp(a.dli_fname + prefix, "libcudf.so") == 0;
}
JNIEXPORT jboolean JNICALL JNI(available)(JNIEnv* env UNUSED, jclass c UNUSED) { return enabled; }
JNIEXPORT void JNICALL JNI(warmup)(JNIEnv* env UNUSED, jclass c UNUSED)
{
  pthread_mutex_lock(&pool);
  if (ready) {
    pthread_mutex_unlock(&pool);
    return;
  }
  int r = 0, dev = -1;
  unsigned char u[16];
  size_t const bytes = sizeof(pq_digest) * (WIDTH + 1) * CAPACITY;
  char const* op     = "init";
#define TRY(what, call) \
  do {                  \
    op = what;          \
    r  = (call);        \
    if (r) goto out;    \
  } while (0)
  TRY("context", p_current(&ctx));
  if (!ctx) {
    r = -1;
    goto out;
  }
  TRY("device", p_device(&dev));
  TRY("uuid", p_uuid(u, dev));
  for (int i = 0; i < 16; i++)
    snprintf(uuid + 2 * i, 3, "%02x", u[i]);
  int major = 0, minor = 0;
  TRY("cc_major", p_attr(&major, 75, dev));
  TRY("cc_minor", p_attr(&minor, 76, dev));
  int sm           = major * 10 + minor;
  void const* code = sm == 75   ? (void const*)pq_sm75
                     : sm == 89 ? (void const*)pq_sm89
                                : (void const*)pq_ptx;
  TRY("module", p_load(&module, code));
  TRY("function", p_func(&kernel, module, "pq_digest_kernel"));
  TRY("read_function", p_func(&read_kernel, module, "pq_read_kernel"));
  TRY("mapped_alloc", p_alloc(&arena, bytes, 2u));  // CU_MEMHOSTALLOC_DEVICEMAP
  TRY("mapped_address", p_map(&mapped, arena, 0));
  TRY("snapshot_alloc", p_alloc(&snapshot, SNAP, 2u));
  TRY("snapshot_address", p_map(&mapped_snapshot, snapshot, 0));
  for (int i = 0; i < CAPACITY; i++) {
    TRY("event_create", p_create(&events[i], 2u));  // CU_EVENT_DISABLE_TIMING
    stack[i] = i;
  }
  available_slots = CAPACITY;
  ready           = 1;
  fprintf(stderr,
          "PQA GPU_READY gpu=%s slots=%d mapped_bytes=%zu sm=%d image=%s\n",
          uuid,
          CAPACITY,
          bytes + SNAP,
          sm,
          code == pq_ptx ? "ptx" : "cubin");
out:
  if (r) {
    ready = -1;
    ++errors;
    fprintf(stderr, "PQA INCOMPLETE op=warmup_%s code=%d\n", op, r);
  }
#undef TRY
  pthread_mutex_unlock(&pool);
}
static int site(void* caller)
{
  pthread_once(&init, bind_symbols);
  if (!current || !enabled) return 0;
  Dl_info mod;
  if (!dladdr(caller, &mod) || mod.dli_fbase != target || !mod.dli_sname) return 0;
  if (!strcmp(mod.dli_sname, INPUT)) return READ;
  if (!strcmp(mod.dli_sname, OUTPUT) || !strcmp(mod.dli_sname, OUTPUT_ASYNC)) return WRITE;
  return 0;
}
extern int scan_maps(char const*, char const*, ...) __asm__("__isoc99_sscanf");
static uint32_t crc(void const* p, size_t n)
{
  unsigned char const* a = p;
  unsigned long c        = 0;
  while (n) {
    unsigned k = n > BLOCK ? BLOCK : (unsigned)n;
    c          = crc32(c, a, k);
    a += k;
    n -= k;
  }
  return (uint32_t)c;
}
static long long vma_offset(void const* p, size_t* len)
{
  FILE* fp = fopen("/proc/self/maps", "r");
  if (!fp) return -1;
  char line[512];
  uintptr_t start, end, x = (uintptr_t)p;
  long long off = -1;
  while (fgets(line, sizeof(line), fp)) {
    if (scan_maps(line, "%" SCNxPTR "-%" SCNxPTR, &start, &end) == 2 && start <= x && x < end) {
      off  = (long long)(x - start);
      *len = end - start;
      break;
    }
  }
  fclose(fp);
  return off;
}
static void failure(char const* op, int status)
{
  ++errors;
  pthread_mutex_lock(&lock);
  session* p = lookup(current);
  if (p) {
    pthread_mutex_lock(&p->sample);
    p->gaps++;
    pthread_mutex_unlock(&p->sample);
  }
  pthread_mutex_unlock(&lock);
  fprintf(stderr, "PQA INCOMPLETE id=%ld op=%s code=%d\n", current, op, status);
}
JNIEXPORT void JNICALL JNI(begin)(JNIEnv* env UNUSED, jclass c UNUSED, jlong id, jboolean write)
{
  session* p = calloc(1, sizeof(*p));
  if (!p) {
    fprintf(stderr, "PQA INCOMPLETE id=%ld op=begin\n", id);
    ++errors;
    return;
  }
  if (pthread_mutex_init(&p->sample, NULL)) {
    ++errors;
    fprintf(stderr, "PQA INCOMPLETE id=%ld op=mutex_init\n", id);
    free(p);
    return;
  }
  p->id    = id;
  p->write = write;
  pthread_mutex_lock(&lock);
  p->next = head;
  head    = p;
  pthread_mutex_unlock(&lock);
}
JNIEXPORT jlong JNICALL JNI(enter)(JNIEnv* env UNUSED, jclass c UNUSED, jlong id)
{
  long old = current;
  current  = id;
  return old;
}
static span* new_span(uintptr_t addr, size_t n, size_t off, size_t blocks)
{
  if (blocks > (SIZE_MAX - sizeof(span)) / sizeof(uint32_t)) return NULL;
  span* s = calloc(1, sizeof(*s) + blocks * sizeof(uint32_t));
  if (s) {
    s->addr = addr;
    s->n    = n;
    s->off  = off;
  }
  return s;
}
JNIEXPORT void JNICALL
JNI(range)(JNIEnv* env UNUSED, jclass c UNUSED, jlong id, jlong addr, jlong len, jlong offset)
{
  if (!len) return;
  if (addr <= 0 || len < 0 || len > INT64_MAX - addr || offset < 0 || offset > INT64_MAX - len) {
    fprintf(stderr, "PQA INCOMPLETE id=%ld op=invalid_range\n", id);
    ++errors;
    return;
  }
  span* s = new_span(addr, len, offset, 1 + (len - 1) / SLAB);
  if (!s) {
    fprintf(stderr, "PQA INCOMPLETE id=%ld op=range_alloc\n", id);
    ++errors;
    return;
  }
  for (size_t j = 0; j < s->n; j += SLAB)
    s->hashes[j / SLAB] = crc((void const*)(s->addr + j), s->n - j > SLAB ? SLAB : s->n - j);
  pthread_mutex_lock(&lock);
  session* p = lookup(id);
  if (p) {
    s->next   = p->ranges;
    p->ranges = s;
  } else
    free(s);
  pthread_mutex_unlock(&lock);
}
// Reader owns the complete source ranges for the lifetime of the synchronous JNI
// call. Check only blocks overlapping this copy. A boundary block can extend past
// the transfer, but never outside its registered logical HMB range.
static long before_read(void const* src, size_t n)
{
  uintptr_t a = (uintptr_t)src;
  pthread_mutex_lock(&lock);
  session* p = lookup(current);
  span* s    = p && !p->write ? p->ranges : NULL;
  while (s && !(a >= s->addr && n <= s->n && a - s->addr <= s->n - n))
    s = s->next;
  for (span* other = s ? s->next : NULL; other; other = other->next) {
    if (a >= other->addr && n <= other->n && a - other->addr <= other->n - n) {
      pthread_mutex_unlock(&lock);
      failure("ambiguous_input", 0);
      return -1;
    }
  }
  if (s) pthread_mutex_lock(&p->sample);
  pthread_mutex_unlock(&lock);
  if (!s) {
    failure("unmapped_input", 0);
    return -1;
  }
  size_t rel = a - s->addr;
  for (size_t j = rel / SLAB * SLAB; j < rel + n; j += SLAB) {
    size_t m = s->n - j > SLAB ? SLAB : s->n - j;
    if (crc((void const*)(s->addr + j), m) != s->hashes[j / SLAB]) {
      fprintf(
        stderr,
        "PQA MISMATCH dir=PRE_H2D id=%ld offset=%zu len=%zu transfer_offset=%zu transfer_len=%zu\n",
        current,
        s->off + j,
        m,
        s->off + rel,
        n);
      ++differences;
      p->bad++;
      break;
    }
  }
  long logical = (long)(s->off + rel);
  pthread_mutex_unlock(&p->sample);
  return logical;
}
static session* acquire(long id)
{
  pthread_mutex_lock(&lock);
  session* p = lookup(id);
  if (p) pthread_mutex_lock(&p->sample);
  pthread_mutex_unlock(&lock);
  return p;
}
static void gap(session* p, char const* op, int r)
{
  ++errors;
  ++p->gaps;
  fprintf(stderr, "PQA INCOMPLETE id=%ld op=%s code=%d\n", p->id, op, r);
}
static probe* prepare(int mode, void const* host, size_t n, void* stream)
{
  session* p = acquire(current);
  if (!p || p->write != (mode == WRITE)) {
    if (p) pthread_mutex_unlock(&p->sample);
    failure("session", -1);
    return NULL;
  }
  ++p->submitted;
  pthread_mutex_unlock(&p->sample);
  long off = mode == READ ? before_read(host, n) : -1;
  if (mode == READ && off < 0) return NULL;
  if (ready != 1) {
    failure("pool_unavailable", -1);
    return NULL;
  }
  void* here = NULL;
  int r      = p_current(&here);
  if (r || here != ctx) {
    failure("context", r);
    return NULL;
  }
  int capturing = 0;
  r             = p_capture(stream, &capturing);
  if (r || capturing) {
    failure("capture", r);
    return NULL;
  }
  unsigned blocks = mode == READ ? pieces(n) : 0;
  probe* q        = calloc(1, sizeof(*q) + blocks * sizeof(pq_digest));
  if (!q) {
    failure("probe_alloc", -1);
    return NULL;
  }
  pthread_mutex_lock(&pool);
  q->slot = available_slots ? stack[--available_slots] : -1;
  pthread_mutex_unlock(&pool);
  if (q->slot < 0) {
    free(q);
    failure("pool_full", -1);
    return NULL;
  }
  q->n    = n;
  q->addr = (uintptr_t)host;
  q->off  = off;
  if (blocks) {
    q->blocks      = blocks;
    q->stride      = ((n + blocks - 1) / blocks + 7) & ~(size_t)7;
    pq_digest* out = results(q->slot);
    for (unsigned i = 0; i < blocks; i++) {
      size_t pos = i * q->stride, len = n - pos < q->stride ? n - pos : q->stride;
      pq_digest d = pq_hash((unsigned char const*)host + pos, len);
      q->parts[i] = d;
      // The GPU consumes the complement and overwrites it with its result.
      // A missing write cannot accidentally look like a successful check.
      out[i] = (pq_digest){~d.x, ~d.y};
    }
    out[blocks].x = 0;
  } else if (mode == READ)
    q->cpu = pq_hash(host, n);
  return q;
}
static void recycle(probe* q)
{
  pthread_mutex_lock(&pool);
  stack[available_slots++] = q->slot;
  pthread_mutex_unlock(&pool);
  q->slot = -1;
}
static int launch(probe* q, void const* gpu, void* s)
{
  uint64_t input = (uintptr_t)gpu, n = q->n,
           dest = mapped + q->slot * (WIDTH + 1) * sizeof(pq_digest);
  void* args[]  = {&input, &n, &dest, &q->stride, &q->slot, &mapped_snapshot};
  int r         = p_launch(q->blocks ? read_kernel : kernel,
                   q->blocks ? q->blocks : pq_blocks(n),
                   1,
                   1,
                   256,
                   1,
                   1,
                   0,
                   s,
                   args,
                   NULL);
  if (r) failure("kernel", r);
  return r;
}
// The event covers BOTH operations, regardless of their order. No consumer
// reads mapped results without a successful query. No cross-stream dependency.
static void attach(probe* q, void* s)
{
  int r = p_record(events[q->slot], s);
  if (r) {
    failure("event_record", r);
    free(q);
    return;
  }
  session* p = acquire(current);
  if (!p) {
    failure("detached", -1);
    free(q);
    return;
  }
  if (p->tail)
    p->tail->next = q;
  else
    p->first = q;
  p->tail = q;
  pthread_mutex_unlock(&p->sample);
}
static int unequal(pq_digest a, pq_digest b) { return a.x != b.x || a.y != b.y; }
#include "forensic.h"
// Host pointer on WRITE must derive from a currently live Java buffer.
// READ comparison uses pre-copy digests. Recapture requires a live Java owner.
static void consume(session* p, probe* q, void const* host, char const* phase, long offset)
{
  int r = p_query(events[q->slot]);
  if (r) {
    gap(p, r == 600 ? "event_not_ready" : "event_query", r);
    q->done = -1;
    return;
  }
  pq_digest const volatile* result = results(q->slot);
  if (q->blocks) {
    for (unsigned i = 0; i < q->blocks; i++) {
      if (unequal(q->parts[i], result[i])) {
        q->diff      = 1;
        q->first_bad = i;
        break;
      }
    }
  } else {
    pq_digest gpu = {0, 0};
    for (unsigned i = 0; i < pq_blocks(q->n); i++) {
      gpu.x ^= result[i].x;
      gpu.y += result[i].y;
    }
    if (p->write) q->cpu = pq_hash(host, q->n);
    q->diff = unequal(q->cpu, gpu);
  }
  q->done = 1;
  if (q->blocks && result[q->blocks].x && !q->diff) gap(p, "forensic_vote_disagrees", -1);
  if (q->diff) {
    ++differences;
    ++p->bad;
  }
  int dir = p->write ? WRITE : READ;
  q->copy = atomic_fetch_add(&checked[dir], 1) + 1;
  atomic_fetch_add(&total[dir], q->n);
  ++p->copies;
  p->bytes += q->n;
  if (q->diff || ((q->copy == 1 || q->copy % 4096 == 0) && !(q->blocks && result[q->blocks].x))) {
    size_t len     = 0;
    long long base = q->diff ? vma_offset((void const*)q->addr, &len) : -1;
    fprintf(stderr,
            "PQA %s dir=%s id=%ld copy=%lu pid=%d native_tid=%ld gpu=%s"
            " offset=%ld len=%zu phase=%s vma_bytes=%zu vma_offset=%lld\n",
            q->diff ? "MISMATCH" : "OK",
            p->write ? "D2H" : "H2D",
            p->id,
            q->copy,
            getpid(),
            syscall(SYS_gettid),
            uuid,
            offset,
            q->n,
            phase,
            len,
            base);
    if (q->diff && !p->write) {
      if (q->blocks && result[q->blocks].x == q->first_bad + 1u) {
        select_detail(p, q, base, result);
      } else if (!q->blocks || result[q->blocks].x) {
        gap(p, !q->blocks ? "forensic_size" : "forensic_index", -1);
      }
    }
  }
  recycle(q);
}
static void leave_session(jlong previous)
{
  session* p = acquire(current);
  if (p) {
    if (!p->write) {
      while (p->first) {
        probe* q = p->first;
        p->first = q->next;
        consume(p, q, NULL, "jni_return", q->off);
        free(q);
      }
      p->tail = NULL;
    }
    pthread_mutex_unlock(&p->sample);
  }
  current = previous;
}
JNIEXPORT void JNICALL JNI(leave)(JNIEnv* env UNUSED, jclass c UNUSED, jlong previous)
{
  leave_session(previous);
}
JNIEXPORT jboolean JNICALL JNI(leaveRead)(JNIEnv* env UNUSED, jclass c UNUSED, jlong previous)
{
  leave_session(previous);
  return pending.len ? JNI_TRUE : JNI_FALSE;
}
static void observe(long id, long addr, long len, long offset, int callback)
{
  session* p = acquire(id);
  if (!p) {
    ++errors;
    fprintf(stderr, "PQA INCOMPLETE id=%ld op=unmatched_output\n", id);
    return;
  }
  if (!p->write || addr <= 0 || len < 0 || len > INT64_MAX - addr || offset < 0 ||
      offset > INT64_MAX - len) {
    gap(p, "invalid_output", 0);
    pthread_mutex_unlock(&p->sample);
    return;
  }
  if (callback) ++p->callbacks;
  probe* q = p->first;
  while (q) {
    probe* next = q->next;
    if (q->addr >= (uintptr_t)addr && q->n <= (size_t)len &&
        q->addr - (uintptr_t)addr <= (size_t)len - q->n) {
      size_t rel                = q->addr - (uintptr_t)addr;
      unsigned char const* host = (unsigned char const*)addr + rel;
      long file                 = callback ? offset + (long)rel : -1;
      if (!q->done) {
        consume(p, q, host, callback ? "callback" : "after_write", file);
        if (q->done > 0) {
          if (callback)
            ++p->at_callback;
          else
            ++p->pre_callback;
        }
      } else if (callback && q->done > 0 && unequal(q->cpu, pq_hash(host, q->n))) {
        ++differences;
        ++p->bad;
        fprintf(stderr,
                "PQA MISMATCH dir=CALLBACK id=%ld copy=%lu offset=%ld len=%zu\n",
                id,
                q->copy,
                file,
                q->n);
      }
      if (callback && q->done > 0) {
        if (q->diff)
          fprintf(stderr,
                  "PQA LINK dir=D2H id=%ld copy=%lu offset=%ld len=%zu\n",
                  id,
                  q->copy,
                  file,
                  q->n);
        ++p->linked;
        p->linked_bytes += q->n;
      }
    } else if (callback)
      gap(p, "callback_bounds", -1);
    if (callback) free(q);
    q = next;
  }
  if (callback) p->first = p->tail = NULL;
  pthread_mutex_unlock(&p->sample);
}
JNIEXPORT void JNICALL
JNI(afterWrite)(JNIEnv* env UNUSED, jclass c UNUSED, jlong id, jlong addr, jlong len)
{
  observe(id, addr, len, 0, 0);
}
JNIEXPORT void JNICALL
JNI(callback)(JNIEnv* env UNUSED, jclass c UNUSED, jlong id, jlong addr, jlong len, jlong offset)
{
  observe(id, addr, len, offset, 1);
}
JNIEXPORT void JNICALL JNI(end)(JNIEnv* env UNUSED, jclass c UNUSED, jlong id, jboolean ok)
{
  pthread_mutex_lock(&lock);
  session** q = &head;
  while (*q && (*q)->id != id)
    q = &(*q)->next;
  session* p = *q;
  if (p) *q = p->next;
  pthread_mutex_unlock(&lock);
  if (!p) {
    ++errors;
    fprintf(stderr, "PQA INCOMPLETE id=%ld op=end\n", id);
    return;
  }
  // The session is detached. Wait out an in-progress range / callback observation.
  pthread_mutex_lock(&p->sample);
  pthread_mutex_unlock(&p->sample);
  pthread_mutex_destroy(&p->sample);
  if (p->write && p->linked != p->copies) {
    ++p->gaps;
    ++errors;
    fprintf(stderr, "PQA INCOMPLETE id=%ld op=missing_callback\n", id);
  }
  while (p->first) {
    probe* q = p->first;
    p->first = q->next;
    gap(p, "pending_at_end", -1);
    free(q);
  }
  while (p->ranges) {
    span* s   = p->ranges;
    p->ranges = s->next;
    free(s);
  }
  fprintf(stderr,
          "PQA END id=%ld path=%s jni_ok=%d copies=%lu bytes=%lu callbacks=%lu linked=%lu "
          "linked_bytes=%lu native_mismatch=%lu native_incomplete=%lu pre_callback=%lu "
          "at_callback=%lu submitted=%lu\n",
          id,
          p->write ? "WRITE" : "READ",
          ok,
          p->copies,
          p->bytes,
          p->callbacks,
          p->linked,
          p->linked_bytes,
          p->bad,
          p->gaps,
          p->pre_callback,
          p->at_callback,
          p->submitted);
  free(p);
}
int copy_one(void*, void const*, size_t, void*) __asm__(ONE);
int copy_many(void* const*, void const* const*, size_t const*, size_t, void*) __asm__(MANY);
static int wrapped_one(int mode, void* dst, void const* src, size_t n, void* s)
{
  if (!orig || orig == copy_one) {
    failure("symbol_one", 999);
    return 999;
  }
  if (!mode || !n || !dst || !src) return orig(dst, src, n, s);
  probe* q = prepare(mode, mode == READ ? src : dst, n, s);
  // Capture GPU source before D2H. The same stream orders the following copy.
  if (q && mode == WRITE && launch(q, src, s)) {
    free(q);
    q = NULL;
  }
  int r = orig(dst, src, n, s);
  if (r) {
    failure("original_one", r);
    if (q && mode == READ) recycle(q);
    free(q);
  } else if (q) {
    // After H2D, queue the digest while the destination is still in scope.
    if (mode == READ && launch(q, dst, s))
      free(q);
    else
      attach(q, s);
  }
  return r;
}
static int wrapped_many(
  int mode, void* const* dst, void const* const* src, size_t const* n, size_t count, void* s)
{
  if (!batch || batch == copy_many) {
    failure("symbol_many", 999);
    return 999;
  }
  if (mode != READ || !count) return batch(dst, src, n, count, s);
  probe** v = calloc(count, sizeof(*v));
  if (!v) {
    failure("batch_table", -1);
    return batch(dst, src, n, count, s);
  }
  for (size_t i = 0; i < count; i++)
    if (src[i] && dst[i] && n[i]) v[i] = prepare(READ, src[i], n[i], s);
  int r = batch(dst, src, n, count, s);
  if (r)
    failure("original_many", r);
  else
    ++split;
  for (size_t i = 0; i < count; i++)
    if (v[i]) {
      if (r) {
        recycle(v[i]);
        free(v[i]);
      } else if (launch(v[i], dst[i], s))
        free(v[i]);
      else
        attach(v[i], s);
    }
  free(v);
  return r;
}
int copy_one(void* dst, void const* src, size_t n, void* s)
{
  return wrapped_one(site(__builtin_return_address(0)), dst, src, n, s);
}
int copy_many(void* const* dst, void const* const* src, size_t const* n, size_t count, void* s)
{
  return wrapped_many(site(__builtin_return_address(0)), dst, src, n, count, s);
}
__attribute__((destructor)) static void summary(void)
{
  fprintf(stderr,
          "PQA TOTAL H2D=%lu H2D_bytes=%lu D2H=%lu D2H_bytes=%lu batches=%lu"
          " native_mismatch=%lu native_incomplete=%lu\n",
          checked[READ],
          total[READ],
          checked[WRITE],
          total[WRITE],
          split,
          differences,
          errors);
}
