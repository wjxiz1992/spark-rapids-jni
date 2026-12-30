# Parquet transfer diagnostics

This standalone tool builds a diagnostic copy of one CUDA 12 JNI JAR for
isolated Linux x86-64 replays. The normal Maven build and the cuDF submodule
stay unchanged. The probe observes transfers and reports differences. It
does not repair data or retry the application read.

## Build

Use this branch's JNI base `1a3e5eaf` and its cuDF submodule `15243b16`.
The stock input must have SHA-256
`6de64346751d1370bc629ba49fd616f697da92245ca0dae7b9834337ff23264f`.
A rebuild from the same revision can have different bytes. The checks on
the JAR, library, chunk layout, and exported symbols guard a build-specific
C++ ABI. Retargeting requires reviewing the copy sites and ABI.

Use JDK 17, Python 3.8+, GCC, git, GNU patch, zip, unzip, zstd and NVRTC
12.4. Set `NVRTC_LIB` to the absolute path of `libnvrtc.so.12` if needed.
The dependency directory must contain the SLF4J API and zstd-jni JARs.
Allow about 3 GiB of free space in the output directory.

```sh
git submodule update --init thirdparty/cudf
cd tools/parquet-diagnostics
bash build.sh "$STOCK_JAR" "$DEPS" /path/to/diagnostic.jar
```

The script applies `cudf-java.patch` to temporary copies of six Java sources,
compiles the additional classes and the probe, and checks the output entries.
The probe uses the original libcudf and per-thread default stream semantics.
It includes native kernels for SM 75 and 89 and PTX for compatible targets.

## Run a replay

Replace the stock JAR on the classpath and restart the JVM. Use a single
GPU context per executor and initialize the pinned pool. Check stderr for
`PQA READY v=5 mode=stream` and `PQA GPU_READY`. The diagnostic JAR enables
the probe by default. Start a new JVM with `-Dcudf.pqdiag=false` to disable
it, or restore the original JAR to remove the instrumentation.

**Treat logs and reports as sensitive.** They can include task and GPU
identifiers, offsets, data digests and one byte from each of three buffers.
Keep them within the replay environment.

Process one JVM at a time, passing uncompressed logs in chronological order.

```sh
python3 report.py executor.stderr > summary.json
python3 compare.py executor.stderr
python3 compare.py executor.stderr --writer "$WRITER" --file "$PARQUET"
```

- **Input**. Host buffer slices share a bounded history of up to 8192 CRC
  ranges. Adjacent writes can keep extending a range. Sparse writes,
  partial overwrites, unobserved writes and truncated ranges can leave gaps.
  Inspect `fill_missing_bytes`, `fill_history_limit_reads`, and
  `fill_unknown_reads` alongside `fill_coverage_pct`.
- **Transfers**. The probe checks input at JNI entry and before H2D, then
  queues a GPU digest on the copy stream. It digests the GPU source before
  D2H and checks the host destination at write return or callback. It also
  compares sequential drains with the bytes delivered to the consumer.
  Successful transfer messages are sampled. Use `PQA END` for counts,
  `submitted` versus `copies`, and `native_incomplete`. Check `jvm_gaps`
  and `jvm_id_gap_counts` before interpreting results.
- **First H2D mismatch**. The first eligible failing transfer to claim the
  GPU snapshot saves its earliest differing segment before the destination
  can be reused. Under concurrency the first logged mismatch may belong to
  another stream. Pair `FORENSIC` and `MISMATCH` by `id` and `copy`.
  After event completion the probe revalidates the live Java input, checks
  both segment digests, and repeats the transfer from a fresh pinned copy
  through a separate device allocation and stream.
- **Byte comparison**. For `status=ok`, `relative` is the first observed
  differing byte within the transfer and `input_offset` indexes the logical
  input. Compare the hex values `cpu`, `gpu`, and `recopy`.
  `recopy_diff=-1` means the entire captured segment matched the CPU on
  retry. A successful capture still indicates an original mismatch.
  A changed source, changed snapshot, missing evidence or failed retry
  limits what can be concluded.

## Costs and limits

The tool adds CPU scans and stream work. Matching reads do not require an
extra stream synchronization or another H2D copy. There are 4096 event slots
and about 24 MiB of mapped pinned storage per initialized probe, including
a single 16 MiB snapshot. Uncertain completion quarantines the slot.
Transfers over 2 GiB retain whole-copy verification without byte localization.
Digest agreement cannot guarantee byte equality or correct SQL results.

## Validation

The build runs a CPU emulation of device digest calculation. The following
tests check the log parser, host history under a small heap, and an actual
GPU Parquet round trip using PyArrow as a CPU reference. The last command
requires a compatible GPU and driver.

```sh
python3 -B -m unittest test_report
classes=$(mktemp -d)
javac --release 8 -cp "$DIAGNOSTIC_JAR" -d "$classes" tests/HistoryCases.java
java -Xmx64m -cp "$DIAGNOSTIC_JAR:$classes" ai.rapids.cudf.HistoryCases
python3 tests/smoke.py "$DIAGNOSTIC_JAR" "$DEPS"
```
