/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
package ai.rapids.cudf;

import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Map;
import java.util.TreeMap;
import java.util.zip.CRC32;

/** Keep only digests. Slices share the parent's offsets, never a global address cache. */
final class PqHost {
  // One live CRC per run, not per setBytes call. The hard cap applies to
  // fragments (e.g. sparse writes); an adjacent append can always continue.
  private static final int BOUND = 8192;
  private static final int BLOCK = 64 * 1024;

  private static final class Run {
    final long start;
    final CRC32 expected = new CRC32();
    long end;
    boolean bulk;
    Run(long address) { start = end = address; }
  }

  private TreeMap<Long, Run> runs;
  private Run tail;
  private boolean limited;

  // A single-byte output stream write can supply the footer length. A later
  // setByte inside an observed fill must not erase evidence of a change.
  synchronized void putByte(long address, byte value) {
    record(address, null, 0, 1, value);
  }

  synchronized void put(long address, byte[] src, long offset, long len) {
    if (len <= 0 || len > src.length || offset < 0 || offset > src.length - len) return;
    record(address, src, (int)offset, (int)len, (byte)0);
  }

  private void record(long address, byte[] src, int offset, int len, byte value) {
    if (runs == null) runs = new TreeMap<>();
    long end = address + len;
    Run prev = tail;
    if (tail != null && address < tail.end) {
      Map.Entry<Long, Run> e = runs.floorEntry(address);
      prev = e == null ? null : e.getValue();
      if (prev != null && prev.end > address) {
        if (src == null) return;
        // A partial overwrite cannot reconstruct the old prefix/suffix CRC.
        // Do not silently re-baseline untouched bytes from host memory.
        runs.remove(prev.start);
        prev = null;
      }
      runs.subMap(address, true, end, false).clear();
      tail = runs.isEmpty() ? null : runs.lastEntry().getValue();
    }

    // Keep a separately written four-byte file header and the switch from
    // bulk data to tiny Thrift writes independent for trimmed Spark inputs.
    boolean bulk = len > 16;
    boolean split = prev != null && runs.size() < BOUND &&
        ((prev.end - prev.start == 4 && prev == runs.firstEntry().getValue())
            || (prev.bulk && !bulk));
    while (address < end) {
      // Increase block size for very large buffers. Leave room for a final
      // tiny-write run even when the body alone exceeds 4 GiB.
      long target = runs.size() < BOUND / 2 ? BLOCK : 16L * BLOCK;
      if (prev == null || prev.end != address || split ||
          (prev.end - prev.start >= target && runs.size() < BOUND - 1)) {
        if (runs.size() >= BOUND) {
          // Never evict high-coverage body records for a small sparse write.
          limited = true;
          return;
        }
        prev = new Run(address);
        runs.put(address, prev);
        if (tail == null || address > tail.start) tail = prev;
      }
      split = false;
      int n = (int)(runs.size() >= BOUND - 1 ? end - address :
          Math.min(end - address, target - (address - prev.start)));
      if (src == null) prev.expected.update(value & 255);
      else prev.expected.update(src, offset, n);
      prev.bulk = bulk;
      prev.end += n;
      address += n;
      offset += n;
    }
  }

  // One per READ. Only the bytes already copied from a validated live range
  // enter this CRC. Contiguous slices sharing a run can finish it together.
  static final class Verifier {
    private final long id;
    private final CRC32 actual = new CRC32();
    private Run active;
    private long nextAddress, nextLogical, startLogical;
    long covered, checked;
    boolean limited;
    Verifier(long id) { this.id = id; }
  }

  synchronized void verify(Verifier v, long addr, long logical, byte[] bytes, int len) {
    if (runs == null) return;
    v.limited |= limited;
    long end = addr + len;
    Run r = v.active;
    if (r == null || addr != v.nextAddress || logical != v.nextLogical ||
        runs.get(r.start) != r) {
      v.active = null;
      r = null;
    }
    while (addr < end) {
      if (r == null) {
        Map.Entry<Long, Run> entry = runs.ceilingEntry(addr);
        if (entry == null || entry.getKey() >= end) return;
        r = entry.getValue();
        logical += r.start - addr;
        addr = r.start;
        v.startLogical = logical;
        v.actual.reset();
      }
      int n = (int)(Math.min(end, r.end) - addr);
      v.actual.update(bytes, len - (int)(end - addr), n);
      addr += n;
      logical += n;
      if (addr < r.end) {
        v.active = r;
        v.nextAddress = addr;
        v.nextLogical = logical;
        return;
      }
      if (v.actual.getValue() != r.expected.getValue()) {
        System.err.println("PQA CHANGE dir=FILL_TO_INPUT id=" + v.id
            + " offset=" + v.startLogical + " len=" + (r.end - r.start));
      }
      v.covered += r.end - r.start;
      v.checked++;
      v.active = r = null;
    }
  }

  // Verify the exact bytes delivered to getBytes consumers. In ColumnarOutputWriter
  // this is the last Java array immediately before OutputStream.write.
  static final class Drain {
    private final long id, seq, offset, len;
    private final String expected;
    private final MessageDigest digest;
    private long next;
    private boolean done;
    Drain(long id, long seq, long offset, long len, String expected)
        throws NoSuchAlgorithmException {
      this.id=id; this.seq=seq; this.offset=offset; this.len=len; this.expected=expected;
      digest=MessageDigest.getInstance("SHA-256");
    }
    synchronized void accept(byte[] dst, long dest, long pos, long n) {
      if (done || n==0) return;
      if (pos!=next || n<0 || n>len-next || n>dst.length || dest<0 || dest>dst.length-n) {
        done=true;
        System.err.println("PQA INCOMPLETE id="+id+" op=nonsequential_drain seq="+seq);
        return;
      }
      digest.update(dst,(int)dest,(int)n);
      next+=n;
      if (next==len) {
        done=true;
        boolean match=expected.equals(PqConsumer.hex(digest.digest()));
        System.err.println("PQA " + (match?"OK":"MISMATCH") + " dir=DRAIN id=" + id
            + " seq=" + seq + " offset=" + offset + " len=" + len);
      }
    }
  }
}
