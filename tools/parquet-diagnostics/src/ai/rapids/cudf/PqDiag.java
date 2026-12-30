/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
package ai.rapids.cudf;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.concurrent.atomic.AtomicLong;

/** Default-on Parquet diagnostics for exactly one Linux x86-64 CUDA 12 distribution. */
final class PqDiag {
  static volatile boolean ON = !"false".equalsIgnoreCase(System.getProperty("cudf.pqdiag"));
  private static final AtomicLong NEXT = new AtomicLong();
  private static final String EXPECTED =
      "bf7bd94d280fd5798d3e48593aab13039881d212d5f4ccae4f4d43adb8036bba";
  // Match this exact cuDF build as the existing extraction workers decompress
  // each chunk, avoiding an extra serial scan of the 1.2 GiB library at startup.
  private static final String[] CHUNKS = {
      "7b8f5102131590fbf9c27387c9ed62070787d9d54eb00a62740206f7812274f4",
      "5f0d020fe88c6cbf64638902798120c0cb8ddc08243ca2fc02049953e98c7cf8",
      "94cc6b1bc2f07a6e94e638dc3ac796719420f695ff4d00a3fd940952a3769235",
      "12bd6353dc1734eddab1d89cd114c33e67ddbe4603b1cfe1578f269835cba933",
      "c694fa35417840af8057bbc2d6639adaa7bc61bef202467d98c7f3ced013dfc8",
      "270082daecc5399dd975c942c5b7e288d1165c283439e707bcf3356924bdee93",
      "3a9bc01730cb096f110a8ee5c2d1269f6719de7e100cce2a2bc182fc974ef5d9",
      "98d425ae676223f288c018ca7c2127882c9dfb7d13359fb8ab45e3e86ace23ba",
      "f0909b33e13f25866db7a6976a7ea05eab5d071fa50c8450254311c26d59f23b",
      "a4ad9242cf383cd2568295a9528517a5d15f1621965752f3cb1aa329d9201a7a",
      "bf8f9714d62e767a81621e3ff5fc46576b677afe6aec8f530f2967889a3a354b",
      "19a7173a7cc0a7b92515bf3a6f924c9ae99aa8b7fd97e43265bda1e1c889060e",
      "a396522d537fc4c5c5987b9c3dd3ad2283dc56e6e9f0c1da4c722e48620fb3dc",
      "d39707978c7ef193afb0e7b0868c105400e4f536a94f5291aab34eca03109b6e",
      "52220c9a88df8eda3e9e9d5ad1f2fba7cfe6ca5c81c38470596050b3f733123a",
      "9f887781fa616d9880281b54b0288059e1076ef274d3eb96017c1778478d93eb",
      "b59f8627f4560a9a4acf6d8c99a4d8201f54463abb72bf2ffa9b958bbd28fcd2",
      "c0668d5ec0bdcb7bdbe626f12b586e341dedde640adffca6b5616f41011cb33d",
      "ec9f1fbb090f07100f5c19aa0e71fb20c00534b0fa78bfab143b724e05f74b8a",
      "3ea56951ada5faef4f44e0ec37e8fcf7d18debe618286ab90794cef9551fe6a7",
      "9cf51a66a03c59d647ef02a23ce5763fc556822fec71b9770facbf87808a0d5c",
      "568bc89fc93c2b45723715d298f49f3e469884887ce2debf1b34d538af01ba16",
      "5b8d71ead7c407d3ffc86728bc5d5d2047925e6e71cfdae66f6e4955378747fe",
      "99b5732a37c0863f4191c0f231b8d85b09b4ca5196152029105fae2fa45427d7",
      "17e5b9f3860696519fc54d320a5f154bd393ae77709e933e32603368603d2094",
      "2d74ebbb4108a61f5c1873f82103f10f491132638e18d91f04376a97118a7dfb",
      "853bf3a7a208bf06d5f80d6a9f5732a4d513cc754d5b5c6cc94b625213cd5ef1",
      "1901c2360d69a4e8b71fa281bd84260eb985caf183cf3a4ed52e5f168085a899",
      "1503f96c2dbeafda83fc44ff7604111fd1016d49ef22f1fc5932f38fd0521cd1",
      "d7431ce50e3ad1420ddf126561caccca98c6cde70502bfe067f5c309e91ecf29",
      "8b201ead0fea9ef64366f6a30f96a6d992d163d3379f3c37d8643769d53ecdde",
      "21f5938cdc9e059505e5e2b7d9f8b651ca728d290deb3f44911f9a6cbc49de64",
      "9c97a3711c15eca16386674483b94993ae74c60823935d5fb4d0c4b7f78207ae",
      "344424ade7707cd65ece943e70807185af6671b310f1debd6912ad82afe7595b",
      "bcced753e96adc4ff1bcf70ad56beae392b2af2a76c86ab51e22e3933ae0eba1",
      "410063faf9559fdaf273e01cf5c607318ee97ad152dd08cf0dda975acb3eae7f",
      "f2d72477af4a9789e1d331cf4cc32309034ad8536ecc87e90dc38329648107e8",
      "da6105774e19709371f6032189faf5dc5c8b7330109940d804ee5c2ed04c5015",
  };
  static volatile File checkedFile;

  static MessageDigest chunkDigest() throws IOException {
    try {
      return MessageDigest.getInstance("SHA-256");
    } catch (java.security.NoSuchAlgorithmException e) {
      throw new IOException(e);
    }
  }

  static void checkChunk(int index, MessageDigest digest) throws IOException {
    if (!CHUNKS[index].equals(PqConsumer.hex(digest.digest()))) {
      throw new IOException("Unexpected libcudf chunk " + index);
    }
  }

  private static String digest(Path path) throws Exception {
    MessageDigest digest = MessageDigest.getInstance("SHA-256");
    byte[] buf = new byte[1024 * 1024];
    try (InputStream in = Files.newInputStream(path)) {
      int n;
      while ((n = in.read(buf)) != -1) digest.update(buf, 0, n);
    }
    StringBuilder out = new StringBuilder();
    for (byte v : digest.digest()) out.append(String.format("%02x", v & 255));
    return out.toString();
  }

  // The original libcudf is a direct dependency, scoped to this System.load group.
  // No LD_PRELOAD, RTLD_GLOBAL, binary patch or changes to native-dir files.
  static void load(File source, boolean keep) {
    try {
      Path lib = source.toPath().toRealPath();
      if (source != checkedFile && !EXPECTED.equals(digest(lib))) {
        throw new IOException("Unexpected libcudf, refusing the 15243b16 probe");
      }
      checkedFile = null;
      Path dir = Files.createTempDirectory("pqdiag-");
      Path link = dir.resolve("libcudf.so");
      Path shim = dir.resolve("libpqdiag.so");
      try {
        Files.createSymbolicLink(link, lib);
        try (InputStream in = PqDiag.class.getResourceAsStream("/amd64/Linux/libpqdiag.so")) {
          if (in == null) throw new IOException("Missing the Parquet diagnostic library");
          Files.copy(in, shim);
        }
        System.load(shim.toAbsolutePath().toString());
        if (!bound()) throw new IOException("Unexpected cuDF load group");
        if (!available()) {
          ON = false;
          System.err.println("PQA DISABLED reason=missing_required_symbols");
        } else {
          System.err.println("PQA READY v=5 mode=stream jni=1a3e5eaf cudf=15243b16 cuda=12");
        }
      } finally {
        Files.deleteIfExists(shim);
        Files.deleteIfExists(link);
        Files.deleteIfExists(dir);
      }
      if (!keep) source.delete();
    } catch (Exception | LinkageError e) {
      System.err.println("PQA INCOMPLETE op=load type=" + e.getClass().getSimpleName());
      throw new IllegalStateException("Parquet diagnostic load failed", e);
    }
  }

  static long start(String path) {
    long id = NEXT.incrementAndGet();
    String task = "tid=unknown";
    try {
      Class<?> tc = Class.forName("org.apache.spark.TaskContext", false,
          Thread.currentThread().getContextClassLoader());
      Object ctx = tc.getMethod("get").invoke(null);
      if (ctx != null) {
        task = "tid=" + tc.getMethod("taskAttemptId").invoke(ctx)
            + " stage=" + tc.getMethod("stageId").invoke(ctx)
            + " sat=" + tc.getMethod("stageAttemptNumber").invoke(ctx)
            + " part=" + tc.getMethod("partitionId").invoke(ctx)
            + " attempt=" + tc.getMethod("attemptNumber").invoke(ctx);
      }
    } catch (ReflectiveOperationException | RuntimeException | LinkageError ignored) {
      // Standalone JNI has no Spark task context.
    }
    System.err.println("PQA BEGIN id=" + id + " path=" + path + " " + task);
    begin(id, "WRITE".equals(path));
    return id;
  }
  private static native boolean bound();
  private static native void begin(long id, boolean write);
  static native long enter(long id);
  static native void leave(long previous);
  static native boolean leaveRead(long previous);
  static native boolean captureSource(long id, long address, long length, long logical);
  static native void finishDetail();
  private static native boolean available();
  static native void warmup();
  static native void afterWrite(long id, long address, long length);
  static native void range(long id, long address, long length, long offset);
  static native void callback(long id, long address, long length, long offset);
  static native void end(long id, boolean ok);
}
