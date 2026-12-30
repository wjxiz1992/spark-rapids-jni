/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
package ai.rapids.cudf;

import java.io.ByteArrayOutputStream;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.Arrays;
import java.util.Objects;

/** Run in a fresh JVM for each mode. The CPU oracle is in smoke.py. */
public final class Smoke {
  private static void roundTrip(int rows, String output) throws Exception {
    byte[] file = Files.readAllBytes(Paths.get("input.parquet"));
    try (HostMemoryBuffer input = Objects.requireNonNull(PinnedMemoryPool.tryAllocate(file.length))) {
      // Exceed the old 8192-write history limit with consecutive, unaligned writes.
      for (int i = 0; i < file.length; i += 31) {
        input.setBytes(i, file, i, Math.min(31, file.length - i));
      }
      try (Table table = Table.readParquet(ParquetOptions.DEFAULT, input)) {
        if (table.getRowCount() != rows || table.getNumberOfColumns() != 1) {
          throw new AssertionError("Unexpected GPU table shape");
        }
        try (HostColumnVector column = table.getColumn(0).copyToHost()) {
          if (!DType.INT64.equals(column.getType()) || column.getNullCount() != 0) {
            throw new AssertionError("Expected non-null INT64 values");
          }
          long[] values = new long[rows];
          column.getData().getLongs(values, 0, 0, rows);
          for (int i = 0; i < rows; i++) {
            if (values[i] != i) throw new AssertionError("Wrong value at row " + i);
          }
        }
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        HostBufferConsumer sink = (buffer, length) -> {
          try (HostMemoryBuffer owned = buffer) {
            byte[] chunk = new byte[Math.toIntExact(length)];
            owned.getBytes(chunk, 0, 0, length);
            bytes.write(chunk, 0, chunk.length);
          }
        };
        ParquetWriterOptions options = ParquetWriterOptions.builder().withNullableColumns("v")
            .withCompressionType(CompressionType.SNAPPY).build();
        try (ParquetTableWriter writer = Table.writeParquetChunked(options, sink)) {
          writer.write(table);
        }
        Files.write(Paths.get(output), bytes.toByteArray());
      }
      byte[] after = new byte[file.length];
      input.getBytes(after, 0, 0, file.length);
      if (!Arrays.equals(file, after)) throw new AssertionError("Input changed during read");
    }
  }

  public static void main(String[] args) throws Exception {
    Cuda.setDevice(0);
    Cuda.freeZero();
    if (!PinnedMemoryPool.configureDefaultCudfPinnedPoolSize(0L)) {
      throw new IllegalStateException("Pinned pool already configured");
    }
    Rmm.initialize(RmmAllocationMode.POOL, null, 1L << 30);
    try {
      PinnedMemoryPool.initialize(256L << 20, 0, true, 15);
      try {
        roundTrip(Integer.parseInt(args[0]), args[1]);
      } finally {
        PinnedMemoryPool.shutdown();
      }
    } finally {
      Rmm.shutdown();
    }
  }
}
