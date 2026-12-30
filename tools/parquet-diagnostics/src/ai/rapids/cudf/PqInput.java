/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
package ai.rapids.cudf;

import java.util.zip.CRC32;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;

/** Observe borrowed reader input. Never close buffers or change their reference counts. */
final class PqInput {
  final long id;
  private final HostMemoryBuffer[] buffers;
  private final long[] ranges;
  private final long[] initial;
  private boolean failed;

  PqInput(HostMemoryBuffer[] buffers, long[] addrsSizes) {
    this.buffers = buffers.clone();
    this.ranges = addrsSizes;
    this.initial = new long[buffers.length];
    java.util.Arrays.fill(initial, -1L);
    id = PqDiag.start("READ");
    scan("entry", true);
  }

  private void incomplete(String phase, int i, String reason) {
    System.err.println("PQA INCOMPLETE dir=INPUT id=" + id + " phase=" + phase
        + " segment=" + i + " reason=" + reason);
  }

  private void scan(String phase, boolean entry) {
    try {
      byte[] copy = new byte[64 * 1024];
      CRC32 crc = new CRC32();
      MessageDigest digest = entry ? MessageDigest.getInstance("SHA-256") : null;
      boolean complete = true;
      long logical = 0;
      PqHost.Verifier fill = entry ? new PqHost.Verifier(id) : null;
      for (int i = 0; i < buffers.length; ++i) {
        HostMemoryBuffer buffer = buffers[i];
        long addr = ranges[2 * i];
        long len = ranges[2 * i + 1];
        if (len < 0 || logical > Long.MAX_VALUE - len) {
          incomplete(phase, i, "invalid_length");
          return;
        }
        long start = logical;
        logical += len;
        if (!entry && initial[i] < 0) {
          continue;  // Never revisit an invalid or unobserved segment.
        }
        if (buffer == null) {
          complete = false;
          incomplete(phase, i, "missing_buffer");
          continue;
        }
        // MemoryBuffer.close() uses this same monitor. Check liveness and copy while
        // holding it, as getBytes() would otherwise rely on optional Java assertions.
        synchronized (buffer) {
          if (buffer.closed || buffer.getRefCount() <= 0 || buffer.cleaner == null
              || (len != 0 && buffer.cleaner.isClean())) {
            complete = false;
            incomplete(phase, i, "released_buffer");
            continue;
          }
          long base = buffer.getAddress();
          long offset = addr - base;
          if (base < 0 || (base == 0 && len != 0) || addr < base
              || addr > Long.MAX_VALUE - len || len > buffer.getLength()
              || offset > buffer.getLength() - len) {
            complete = false;
            incomplete(phase, i, "invalid_range");
            continue;
          }
          crc.reset();
          for (long pos = 0; pos < len; ) {
            int count = (int) Math.min(copy.length, len - pos);
            buffer.getBytes(copy, 0L, offset + pos, count);
            crc.update(copy, 0, count);
            if (entry) {
              digest.update(copy, 0, count);
              if (buffer.pqHistory != null) {
                buffer.pqHistory.verify(fill, addr + pos, start + pos, copy, count);
              }
            }
            pos += count;
          }
          if (entry) {
            initial[i] = crc.getValue();
            PqDiag.range(id, base + offset, len, start);
          } else if (initial[i] != crc.getValue()) {
            System.err.println("PQA MISMATCH dir=INPUT id=" + id + " phase=" + phase
                + " segment=" + i + " offset=" + start + " len=" + len);
          }
        }
      }
      if (entry) {
        if (fill.limited && fill.covered < logical) {
          System.err.println("PQA INCOMPLETE id=" + id + " op=fill_history_limit");
        }
        System.err.println("PQA INPUT id=" + id + " bytes=" + logical + " fill_bytes=" + fill.covered
            + " sha256=" + (complete ? PqConsumer.hex(digest.digest()) : "-")
            + " fill_missing_bytes=" + (logical - fill.covered) + " fill_ranges=" + fill.checked);
      }
    } catch (NoSuchAlgorithmException | RuntimeException | LinkageError | AssertionError | OutOfMemoryError ignored) {
      incomplete(phase, -1, "scan_failed");
    }
  }

  // Native code has a snapshot only for the first H2D discrepancy in this context.
  // Copy CPU bytes only while the original buffer is provably live. Release its
  // monitor before any diagnostic CUDA calls. Do not mask the reader's exception.
  void leave(long previous) {
    if (!PqDiag.leaveRead(previous)) return;
    try {
      long logical = 0;
      for (int i = 0; i < buffers.length; ++i) {
        long addr = ranges[2 * i], len = ranges[2 * i + 1];
        if (len < 0 || logical > Long.MAX_VALUE - len) return;
        HostMemoryBuffer buffer = buffers[i];
        if (buffer != null && initial[i] >= 0 && len > 0) {
          synchronized (buffer) {
            if (!buffer.closed && buffer.getRefCount() > 0 && buffer.cleaner != null
                && !buffer.cleaner.isClean()) {
              long base = buffer.getAddress();
              if (base > 0 && addr >= base && addr <= Long.MAX_VALUE - len
                  && len <= buffer.getLength() && addr - base <= buffer.getLength() - len
                  && PqDiag.captureSource(id, addr, len, logical)) return;
            }
          }
        }
        logical += len;
      }
    } catch (RuntimeException | LinkageError | AssertionError | OutOfMemoryError ignored) {
      incomplete("forensic", -1, "source_exception");
    } finally {
      PqDiag.finishDetail();
    }
  }

  void beforeClose() {
    if (!failed) scan("close", false);
  }

  void nativeFailure(String phase) {
    failed = true;
    System.err.println("PQA NATIVE_FAILURE dir=INPUT id=" + id + " phase=" + phase);
    if (!"close".equals(phase)) {
      scan(phase, false);
    }
  }

  void end() {
    PqDiag.end(id, !failed);
  }
}
