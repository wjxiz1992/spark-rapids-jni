# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate a self-contained C PTX string using NVIDIA NVRTC 12.4. No driver context."""
import ctypes as c
import json
import os
from pathlib import Path

root = Path(__file__).resolve().parent
lib = c.CDLL(os.environ.get('NVRTC_LIB', 'libnvrtc.so.12'))
lib.nvrtcGetErrorString.restype = c.c_char_p

def check(rc):
    if rc:
        raise RuntimeError(lib.nvrtcGetErrorString(rc).decode())

major, minor = c.c_int(), c.c_int()
check(lib.nvrtcVersion(c.byref(major), c.byref(minor)))
if (major.value, minor.value) != (12, 4):
    raise RuntimeError(f'NVRTC 12.4 required, got {major.value}.{minor.value}')
p = c.c_void_p()
check(lib.nvrtcCreateProgram(c.byref(p), (root/'digest.cu').read_bytes(),
                             b'digest.cu', 0, None, None))
try:
    opts = (c.c_char_p * 2)(b'--gpu-architecture=compute_75', b'--std=c++14')
    rc = lib.nvrtcCompileProgram(p, len(opts), opts)
    size = c.c_size_t()
    check(lib.nvrtcGetProgramLogSize(p, c.byref(size)))
    if size.value > 1:
        log = c.create_string_buffer(size.value)
        check(lib.nvrtcGetProgramLog(p, log))
        print(log.value.decode())
    check(rc)
    check(lib.nvrtcGetPTXSize(p, c.byref(size)))
    ptx = c.create_string_buffer(size.value)
    check(lib.nvrtcGetPTX(p, ptx))
    data = ptx.value.decode('ascii')
    if ('.target sm_75' not in data or '.entry pq_digest_kernel(' not in data or
            '/home/' in data or '/tmp/' in data or len(data) + 1 != size.value):
        raise ValueError('unexpected PTX contents')
    h = ('/* Generated with NVRTC 12.4 by gen_ptx.py. */\n'
         '#ifndef PQ_DIAG_PTX_H\n#define PQ_DIAG_PTX_H\n'
         'static const char pq_ptx[] =\n' +
         '\n'.join(json.dumps(line) for line in data.splitlines(keepends=True)) +
         ';\n#endif\n')
    (root/'digest_ptx.h').write_text(h, encoding='ascii')
    print('NVRTC 12.4 PTX bytes with terminator',size.value)
finally:
    check(lib.nvrtcDestroyProgram(c.byref(p)))

# Include native images for the target T4 and local Ada validation GPU.
for sm in (75, 89):
    check(lib.nvrtcCreateProgram(c.byref(p), (root/'digest.cu').read_bytes(),
                                 b'digest.cu', 0, None, None))
    try:
        opts = (c.c_char_p * 2)(f'--gpu-architecture=sm_{sm}'.encode(), b'--std=c++14')
        check(lib.nvrtcCompileProgram(p, len(opts), opts))
        size = c.c_size_t()
        check(lib.nvrtcGetCUBINSize(p,c.byref(size)))
        buf = c.create_string_buffer(size.value)
        check(lib.nvrtcGetCUBIN(p,buf))
        data = buf.raw
        if (data[:4] != b'\x7fELF' or b'pq_digest_kernel\0' not in data or
                data[48] != sm or b'/home/' in data or b'/tmp/' in data):
            raise ValueError('unexpected cubin')
        h = ('/* Generated with NVRTC 12.4 by gen_ptx.py. */\n'
             f'_Alignas(16) static const unsigned char pq_sm{sm}[] = {{\n' +
             '\n'.join(','.join(str(b) for b in data[j:j+24])+',' for j in range(0,len(data),24)) +
             '\n};\n')
        (root/f'digest_sm{sm}.h').write_text(h,encoding='ascii')
        print('NVRTC 12.4 sm',sm,'cubin',size.value)
    finally:
        check(lib.nvrtcDestroyProgram(c.byref(p)))
