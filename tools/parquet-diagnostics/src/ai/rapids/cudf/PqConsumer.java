/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
package ai.rapids.cudf;

import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.UUID;

/** Borrow the JNI sink's current buffer until handoff. Never close it or change its refcount. */
final class PqConsumer implements HostBufferConsumer {
  private static final String RUN = UUID.randomUUID().toString().replace("-", "");
  private static final char[] HEX = "0123456789abcdef".toCharArray();
  private static final String UNKNOWN = " tid=" + Long.MAX_VALUE + " stage=" + Integer.MAX_VALUE
      + " sat=" + Integer.MAX_VALUE + " part=" + Integer.MAX_VALUE + " attempt=" + Integer.MAX_VALUE;
  private final HostBufferConsumer delegate;
  final long id;
  private final String tag;
  private final String suffix;
  private long seq;
  private long offset;
  private volatile HostMemoryBuffer live;

  PqConsumer(HostBufferConsumer delegate) {
    this.delegate = delegate;
    String task = taskFields(delegate);
    id = PqDiag.start("WRITE");
    tag = " writer=" + RUN + "-" + Long.toUnsignedString(id) + task;
    suffix = UNKNOWN.equals(task) ? " context=absent" : "";
  }

  // Only the sink allocator is wrapped. The separate closeAndGetFooter result belongs to the caller.
  HostMemoryAllocator track(HostMemoryAllocator allocator) {
    if (allocator == null) return null;
    return new HostMemoryAllocator() {
      @Override
      public HostMemoryBuffer allocate(long bytes, boolean preferPinned) {
        HostMemoryBuffer next = allocator.allocate(bytes, preferPinned);
        live = next;
        return next;
      }

      @Override
      public HostMemoryBuffer allocate(long bytes) {
        HostMemoryBuffer next = allocator.allocate(bytes);
        live = next;
        return next;
      }
    };
  }

  void clearLive() {
    live = null;
  }

  // device_write() has synchronized its stream. Only previously observed D2H ranges
  // within this allocation are valid data; its unwritten tail must never be scanned.
  void afterWrite() {
    HostMemoryBuffer buffer = live;
    if (buffer == null) return;
    try {
      synchronized (buffer) {
        if (buffer != live) return;
        long address = buffer.getAddress();
        long length = buffer.getLength();
        if (buffer.closed || buffer.getRefCount() <= 0 || buffer.cleaner == null
            || buffer.cleaner.isClean() || address <= 0 || length <= 0
            || address > Long.MAX_VALUE - length) {
          clearLive();
          System.err.println("PQA INCOMPLETE dir=OUTPUT id=" + id
              + " phase=afterWrite reason=invalid_buffer");
          return;
        }
        PqDiag.afterWrite(id, address, length);
      }
    } catch (RuntimeException | LinkageError | AssertionError | OutOfMemoryError ignored) {
      clearLive();
      System.err.println("PQA INCOMPLETE dir=OUTPUT id=" + id + " phase=afterWrite reason=scan_failed");
    }
  }

  // Avoid any build-time Spark dependency, including when used from vanilla cuDF Java.
  private static String taskFields(HostBufferConsumer consumer) {
    try {
      ClassLoader loader = consumer.getClass().getClassLoader();
      Class<?> tc = Class.forName("org.apache.spark.TaskContext", false, loader);
      Object context = tc.getMethod("get").invoke(null);
      if (context != null) {
        return " tid=" + tc.getMethod("taskAttemptId").invoke(context)
            + " stage=" + tc.getMethod("stageId").invoke(context)
            + " sat=" + tc.getMethod("stageAttemptNumber").invoke(context)
            + " part=" + tc.getMethod("partitionId").invoke(context)
            + " attempt=" + tc.getMethod("attemptNumber").invoke(context);
      }
    } catch (ReflectiveOperationException | RuntimeException | LinkageError ignored) {
      // A standalone caller can still compare the bytes using the unique writer token.
    }
    return UNKNOWN;
  }

  private byte[] copy;
  private String digest(HostMemoryBuffer buffer, long len)
      throws NoSuchAlgorithmException {
    MessageDigest hash = MessageDigest.getInstance("SHA-256");
    if (copy == null) copy = new byte[128 * 1024];
    for (long pos = 0; pos < len; ) {
      int size = (int) Math.min(copy.length, len - pos);
      buffer.getBytes(copy, 0L, pos, size);
      hash.update(copy, 0, size);
      pos += size;
    }
    return hex(hash.digest());
  }

  static String hex(byte[] bytes) {
    StringBuilder hex = new StringBuilder(64);
    for (byte b : bytes) {
      hex.append(HEX[(b & 255) >>> 4]).append(HEX[b & 15]);
    }
    return hex.toString();
  }

  @Override
  public void handleBuffer(HostMemoryBuffer buffer, long len) {
    synchronized (buffer) {
      clearLive();
    }
    try {
      if (len < 0 || len > buffer.getLength()) {
        throw new IllegalArgumentException();
      }
      PqDiag.callback(id, buffer.getAddress(), len, offset);
      String hash = digest(buffer, len);
      if (len > 0) {
        buffer.pqDrain = new PqHost.Drain(id, seq, offset, len, hash);
      }
      System.err.println("WRITER_AUDIT_V1 SEG" + tag + " seq=" + seq + " offset=" + offset
          + " len=" + len + " sha256=" + hash + suffix);
    } catch (NoSuchAlgorithmException | RuntimeException | LinkageError | OutOfMemoryError e) {
      try {
        System.err.println("WRITER_AUDIT_V1 ERROR" + tag + " reason=" + e.getClass().getSimpleName());
      } catch (OutOfMemoryError exhausted) {
        System.err.println("PQA INCOMPLETE op=writer_memory");
      }
    }
    seq++;
    offset += len;
    delegate.handleBuffer(buffer, len);
  }

  @Override
  public void done() {
    delegate.done();
  }

  // Only invoked after native finish and the delegate's done() have both succeeded.
  void logEnd() {
    System.err.println("WRITER_AUDIT_V1 END" + tag + " seq=" + seq + " offset=" + offset
        + " len=0 sha256=-" + suffix);
  }
}
