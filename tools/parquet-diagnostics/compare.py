#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the exact byte intervals logged by the diagnostic JAR. No third-party dependency."""
import argparse
import hashlib
import re
import sys
from collections import defaultdict
from contextlib import nullcontext

ROW = re.compile(r"(SEG|END) writer=([0-9a-f]{32}-[0-9]+) tid=([0-9]+) stage=([0-9]+) "
                 r"sat=([0-9]+) part=([0-9]+) attempt=([0-9]+) seq=([0-9]+) "
                 r"offset=([0-9]+) len=([0-9]+) sha256=([0-9a-f]{64}|-)(?=\s|$)")


def read_logs(paths):
    writers = defaultdict(list)
    errors = set()
    for path in paths:
        with open(path, encoding="utf8", errors="replace") as stream:
            for line in stream:
                _, marker, body = line.partition("WRITER_AUDIT_V1 ")
                if not marker:
                    continue
                if body.startswith("ERROR writer="):
                    errors.add(body.split()[1].split("=")[1])
                    continue
                if not body.startswith(("SEG ", "END ")):
                    continue
                row = ROW.match(body)
                if not row:
                    raise ValueError("truncated or malformed audit record")
                kind, wid, tid, stage, sat, part, attempt, seq, pos, n, digest = row.groups()
                writers[wid].append(((int(tid), int(stage), int(sat), int(part), int(attempt)),
                                     int(seq), int(pos), int(n), digest, kind))
    return writers, errors


def describe(wid, rows):
    tid, stage, sat, part, attempt = rows[0][0]
    return (f"writer={wid} tid={tid} stage={stage}.{sat} part={part} attempt={attempt} "
            f"segments={sum(r[-1]=='SEG' for r in rows)} bytes={sum(r[3] for r in rows)}")


def validated(rows):
    ordered = sorted(rows, key=lambda r: r[1])
    if len(ordered) < 2 or ordered[-1][-1] != "END":
        raise ValueError("missing segments or END")
    expected = 0
    for i, (task, seq, offset, size, digest, kind) in enumerate(ordered):
        if task != ordered[0][0] or seq != i or offset != expected:
            raise ValueError("metadata conflict, missing log line or duplicate segment")
        if kind == "END":
            if i != len(ordered)-1 or size or digest != "-":
                raise ValueError("invalid END")
        elif digest == "-":
            raise ValueError("missing digest")
        expected += size
    return ordered[:-1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("logs", nargs="+", help="uncompressed executor stderr files")
    p.add_argument("--tid", type=int)
    p.add_argument("--part", type=int)
    p.add_argument("--writer")
    p.add_argument("--file", help="exact committed file, or - for binary stdin")
    args = p.parse_args()
    writers, errors = read_logs(args.logs)
    chosen = [(w, rows) for w, rows in writers.items()
              if (args.tid is None or rows[0][0][0] == args.tid)
              and (args.part is None or rows[0][0][3] == args.part)
              and (args.writer is None or w == args.writer)]
    if not chosen:
        raise ValueError("no matching writer")
    if args.file is None:
        for w, rows in chosen:
            try:
                validated(rows)
                state = "ERROR" if w in errors else "COMPLETE"
            except ValueError:
                state = "INCOMPLETE"
            print(state, describe(w, rows))
        return 0
    if len(chosen) != 1:
        raise ValueError("select exactly one --writer from the list")
    w, rows = chosen[0]
    if w in errors:
        raise ValueError("writer has a probe error")
    segments = validated(rows)
    print(describe(w, rows))
    mismatches = 0
    with (nullcontext(sys.stdin.buffer) if args.file == "-" else open(args.file, "rb")) as f:
        for _, seq, offset, size, expected, _ in segments:
            digest = hashlib.sha256()
            remaining = size
            while remaining:
                data = f.read(min(remaining, 1024*1024))
                if not data:
                    print(f"SHORT_FILE seq={seq} eof={offset+size-remaining}")
                    return 1
                digest.update(data)
                remaining -= len(data)
            if digest.hexdigest() != expected:
                mismatches += 1
                print(f"DIFF seq={seq} offset={offset} end_exclusive={offset+size} "
                      f"host={expected} file={digest.hexdigest()}")
        if f.read(1):
            print("EXTRA_BYTES")
            return 1
    if mismatches:
        print(f"MISMATCH segments={mismatches}")
        return 1
    print("MATCH")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ValueError as exc:
        print("INCONCLUSIVE", exc, file=sys.stderr)
        sys.exit(2)
    except OSError as exc:
        print("INCONCLUSIVE I/O error", exc.errno, file=sys.stderr)
        sys.exit(2)
