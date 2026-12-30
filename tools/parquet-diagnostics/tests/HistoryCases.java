/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
package ai.rapids.cudf;

import java.util.*;
import java.util.concurrent.*;

public final class HistoryCases {
  static final long base = 0x123456789L;
  static final byte[] src = new byte[1<<20];
  static { new Random(47).nextBytes(src); }

  static void check(PqHost.Verifier v, long expected, boolean limit, String label) {
    if (v.covered != expected || v.limited != limit || v.checked > 8192)
      throw new AssertionError(label+" got="+v.covered+" expected="+expected+" limited="+v.limited);
    System.out.printf("PASS %s bytes=%d ranges=%d limited=%s%n",label,v.covered,v.checked,v.limited);
  }
  // Reuse a 1 MiB source to exercise long offsets under a small heap.
  static void trimmed(int mib) {
    PqHost h=new PqHost();
    h.put(base,src,0,4);
    for(int i=0;i<mib;i++) h.put(base+4+((long)i<<20),src,0,src.length);
    long n=((long)mib<<20)+333;
    h.put(base+4+n-333,src,0,333);
    for(int i=0;i<21000;i++) h.putByte(base+4+n+i,(byte)i);
    PqHost.Verifier v=new PqHost.Verifier(1);
    for(int i=0;i<mib;i++) h.verify(v,base+4+((long)i<<20),(long)i<<20,src,src.length);
    h.verify(v,base+4+n-333,n-333,src,333);
    check(v,n,false,"header+footer trimmed "+mib+" MiB");
  }
  static void sparse() {
    PqHost h=new PqHost();
    h.put(base,src,0,65536);
    for(int i=0;i<9000;i++) h.putByte(base+65537+2*i,src[65537+2*i]);
    PqHost.Verifier v=new PqHost.Verifier(2);
    h.verify(v,base,0,src,src.length);
    check(v,65536+8191,true,"sparse limit preserves body");
  }
  static void reverse() throws Exception {
    PqHost h=new PqHost();
    ExecutorService pool=Executors.newFixedThreadPool(4);
    try {
      List<Future<?>> futures=new ArrayList<>();
      for (int i=255;i>=0;i--) {
        final int offset=i*4096;
        futures.add(pool.submit(() -> h.put(base+offset,src,offset,4096)));
      }
      for (Future<?> f:futures) f.get();
    } finally {pool.shutdown();}
    PqHost.Verifier v=new PqHost.Verifier(3);
    h.verify(v,base,0,src,src.length);
    check(v,src.length,false,"parallel disjoint writes");
  }
  static void gaps() {
    PqHost h=new PqHost();
    h.put(base,src,0,60000);
    h.put(base+5555,src,5555,100);
    h.put(base+65000,src,65000,40000);
    PqHost.Verifier v=new PqHost.Verifier(4);
    h.verify(v,base,0,src,src.length);
    check(v,40100,false,"overwritten bytes and holes");
    PqHost.Verifier trim=new PqHost.Verifier(5);
    h.verify(trim,base+5556,0,Arrays.copyOfRange(src,5556,67123),67123-5556);
    check(trim,0,false,"partial ends");
    PqHost.Verifier skip=new PqHost.Verifier(6);
    h.verify(skip,base+65000,0,Arrays.copyOfRange(src,65000,70000),5000);
    h.verify(skip,base+70001,5000,Arrays.copyOfRange(src,70001,105000),34999);
    check(skip,0,false,"discontinuous slice");
    PqHost.Verifier alter=new PqHost.Verifier(7);
    byte[] changed=src.clone();
    changed[88000]^=1;
    h.verify(alter,base,1000,changed,changed.length);
    check(alter,40100,false,"mutated out-of-order logical offset");
  }
  public static void main(String[] args) throws Exception {
    trimmed(300);
    trimmed(5120);
    sparse();
    reverse();
    gaps();
  }
}
