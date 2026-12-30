#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Build a separate diagnostic JAR. Leave both the input and submodule untouched.
set -euo pipefail
umask 077
if [[ $# != 3 ]]; then
  echo "Usage: $0 stock.jar dependency-jar-dir output.jar" >&2
  exit 2
fi
root=$(cd "$(dirname "$0")" && pwd)
cudf="$root/../../thirdparty/cudf"
revision=15243b1673741ea98e762e129114a07e66d8f3c9
original=$(realpath -e "$1")
deps=$(realpath -e "$2")
output=$(realpath -e "$(dirname "$3")")/$(basename "$3")
if [[ ! -d "$deps" || -e "$output" || -L "$output" || "$output" != *.jar ]]; then
  echo "Provide a dependency directory and a new .jar output path" >&2
  exit 2
fi
echo "6de64346751d1370bc629ba49fd616f697da92245ca0dae7b9834337ff23264f  $original" | sha256sum -c -
jdk=${JAVA_HOME:-$(dirname "$(dirname "$(realpath "$(command -v javac)")")")}
work=$(mktemp -d "$(dirname "$output")/.pqdiag.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
package=ai/rapids/cudf
mkdir -p "$work/src/$package" "$work/classes/amd64/Linux"
for cls in HostMemoryBuffer NativeDepsLoader ParquetChunkedReader ParquetTableWriter PinnedMemoryPool Table; do
  git -C "$cudf" show "$revision:java/src/main/java/$package/$cls.java" > "$work/src/$package/$cls.java"
done
patch -d "$work/src" -p1 --batch --fuzz=0 < "$root/cudf-java.patch"
"$jdk/bin/javac" --release 8 -proc:none -cp "$original:$deps/*" -d "$work/classes" \
  "$work/src/$package/"*.java "$root/src/$package/"*.java

# Use the matching, unmodified library to resolve the shim dependency.
unzip -p "$original" 'amd64/Linux/libcudf.so.chunks/[0-9]*' | zstd -dc > "$work/libcudf.so"
echo "bf7bd94d280fd5798d3e48593aab13039881d212d5f4ccae4f4d43adb8036bba  $work/libcudf.so" | sha256sum -c -
cp -r "$root/native" "$work/"
python3 "$work/native/gen_ptx.py"
cc -std=c11 -Wall -Wextra -Werror -O2 "$work/native/digest_test.c" -o "$work/digest_test"
"$work/digest_test"
cc -std=c11 -Wall -Wextra -Werror -O2 -shared -fPIC -I"$jdk/include" -I"$jdk/include/linux" \
  -o "$work/classes/amd64/Linux/libpqdiag.so" "$work/native/check.c" \
  -Wl,-z,defs,-z,now,-z,relro,--disable-new-dtags,-rpath,'$ORIGIN' \
  -L"$work" -Wl,--no-as-needed -l:libcudf.so -l:libdl.so.2 -l:libpthread.so.0 -l:libz.so.1 \
  -Wl,--as-needed -pthread

cd "$work/classes"
cp "$original" ../debug.jar
mapfile -t files < <(find ai amd64 -type f | LC_ALL=C sort)
zip -qd ../debug.jar "${files[@]}"
zip -qX ../debug.jar "${files[@]}"
python3 - "$original" <<'PY'
import sys
from pathlib import Path
from zipfile import ZipFile

with ZipFile(sys.argv[1]) as stock, ZipFile("../debug.jar") as debug:
    updates = {str(f) for f in Path(".").rglob("*") if f.is_file()}
    entries = debug.namelist()
    if len(entries) != len(set(entries)) or set(entries) != set(stock.namelist()) | updates:
        raise ValueError("Unexpected or duplicate JAR entries")
    for path in updates:
        if debug.read(path) != Path(path).read_bytes():
            raise ValueError(f"Incorrect overlay for {path}")
    for path in set(entries) - updates:
        a, b = stock.getinfo(path), debug.getinfo(path)
        if (a.CRC, a.file_size) != (b.CRC, b.file_size):
            raise ValueError(f"Unexpected change to {path}")
    print(f"Verified {len(updates)} overlay entries")
PY
# Publish the completed file without replacing an existing JAR.
ln ../debug.jar "$output"
sha256sum "$output"
