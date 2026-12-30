# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run with python3 tests/smoke.py <diagnostic.jar> <dependency-jar-directory>."""

import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

import pyarrow as pa
import pyarrow.parquet as pq


def check_gpu():
    subprocess.run(["nproc"], check=True)
    subprocess.run(["free", "-h"], check=True)
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    command = ["nvidia-smi", "-i", device, "--query-gpu=memory.free",
               "--format=csv,noheader,nounits"]
    for attempt in range(41):
        mib = int(subprocess.check_output(command, text=True))
        print(f"GPU {device} free memory: {mib} MiB", flush=True)
        if mib * 2**20 >= 15_000_000_000:
            return
        if attempt < 40:
            time.sleep(30)
    raise RuntimeError("GPU has less than 15 GB free")


def check_log(log, source, data_bytes, output_bytes):
    def events(name):
        return [dict(re.findall(r"(\w+)=(\S+)", line))
                for line in log.splitlines() if line.startswith("PQA " + name + " ")]

    assert "PQA READY v=5 mode=stream" in log and len(events("GPU_READY")) == 1
    assert not re.search(r"PQA (MISMATCH|CHANGE|INCOMPLETE|DISABLED|NATIVE_FAILURE)", log)
    assert "WRITER_AUDIT_V1 ERROR" not in log and "WRITER_AUDIT_V1 END" in log
    read, write = events("END")
    assert [read["path"], write["path"]] == ["READ", "WRITE"]
    assert [x["id"] for x in events("BEGIN")] == [read["id"], write["id"]]
    for end, direction in [(read, "H2D"), (write, "D2H")]:
        assert end["jni_ok"] == "1" and end["native_incomplete"] == end["native_mismatch"] == "0"
        assert int(end["submitted"]) == int(end["copies"]) > 0
        assert any(x["id"] == end["id"] and x["dir"] == direction for x in events("OK"))
    entry, = events("INPUT")
    assert entry["id"] == read["id"] and entry["sha256"] == hashlib.sha256(source).hexdigest()
    assert int(entry["fill_bytes"]) == int(entry["bytes"]) == len(source)
    assert entry["fill_missing_bytes"] == "0" and int(read["bytes"]) == data_bytes
    assert write["linked"] == write["copies"] and int(write["linked_bytes"]) == int(write["bytes"]) > 0
    drains = [x for x in events("OK") if x["dir"] == "DRAIN" and x["id"] == write["id"]]
    assert len(drains) == int(write["callbacks"]) and sum(int(x["len"]) for x in drains) == output_bytes
    print(f"PASS fill={len(source)} H2D={data_bytes} D2H={write['bytes']} drain={output_bytes}")


def smoke(root, jar, deps):
    expected = pa.table({"v": pa.array(range(262144), type=pa.int64())})
    path = root / "input.parquet"
    pq.write_table(expected, path, use_dictionary=False, compression=None, write_statistics=False)
    assert pq.read_table(path).equals(expected)
    data_bytes = pq.read_metadata(path).row_group(0).column(0).total_compressed_size
    source = path.read_bytes()
    assert len(source) > 8192 * 31
    print(f"CPU PASS rows={expected.num_rows} bytes={len(source)}", flush=True)

    cp = f"{jar}:{root}:{deps}/*"
    subprocess.run(["javac", "--release", "8", "-cp", cp, "-d", root,
                    Path(__file__).with_name("Smoke.java").resolve()], check=True)
    for enabled in ("false", "true"):
        output = root / f"{enabled}.parquet"
        check_gpu()
        result = subprocess.run([
            "java", "-Xmx1g", "--add-opens=java.base/java.io=ALL-UNNAMED",
            "-Drapids.test.gpu.allocFraction=0.3", "-Drapids.test.gpu.maxAllocFraction=0.3",
            "-Drapids.test.gpu.minAllocFraction=0", f"-Dcudf.pqdiag={enabled}",
            "-cp", cp, "ai.rapids.cudf.Smoke", str(expected.num_rows), output,
        ], cwd=root, env=dict(os.environ, CUDF_PER_THREAD_STREAM="1"),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print(result.stdout, flush=True)
        result.check_returncode()
        assert pq.read_table(output).equals(expected)
        if enabled == "true":
            check_log(result.stdout, source, data_bytes, output.stat().st_size)
            # Confirm that the writer log describes exactly the persisted intervals.
            log = root / "stderr.log"
            log.write_text(result.stdout, encoding="utf8")
            compare = Path(__file__).resolve().parents[1] / "compare.py"
            command = [sys.executable, compare, log, "--file", output]
            subprocess.run(command, check=True)
            changed = bytearray(output.read_bytes())
            changed[len(changed) // 2] ^= 1
            other = root / "changed.parquet"
            other.write_bytes(changed)
            diff = subprocess.run(command[:-1] + [other], capture_output=True, text=True)
            assert diff.returncode == 1 and "DIFF seq=" in diff.stdout
            assert output.read_bytes() == (root / "false.parquet").read_bytes()
        else:
            assert "PQA " not in result.stdout and "WRITER_AUDIT_V1" not in result.stdout
    print("PASS GPU rows match CPU and both modes wrote identical Parquet bytes")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so that validation assertions are enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jar", type=Path)
    parser.add_argument("deps", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        smoke(Path(tmp), args.jar.resolve(strict=True), args.deps.resolve(strict=True))
