#!/usr/bin/env python3
"""Audit the production artifacts and their transitive library dependencies."""
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import subprocess
import sys

from direct_image import prefill_entries


def require(ok, message):
    if not ok:
        raise SystemExit(f'direct audit failed: {message}')


def audit_prologue(sass, name):
    # 16-byte sm_121a instructions. Only constant-bank loads (LDC, LDCU)
    # may precede the unconditional grid-dependency wait. Check the packed
    # bytes so a source transformation or compiler change cannot silently
    # ship a PDL consumer that reads its producer's output too early.
    require(len(sass) % 16 == 0, f'unaligned SASS for {name}')
    ops = (op for op, in struct.iter_unpack('<H14x', sass))
    for op in ops:
        if op == 0x782e:  # ACQBULK
            require(0x782d in ops, f'missing PREEXIT for {name}')
            return
        require(op in (0x7b82, 0x77ac), f'unexpected opcode {op:#x} before ACQBULK for {name}')
    require(False, f'missing ACQBULK for {name}')


def main(root):
    generated = root / 'generated'
    data = (generated / 'image.bin').read_bytes()
    manifest = json.loads((generated / 'image.json').read_text())
    require(manifest['arch'] == 'sm_121a' and manifest['abi'] == 8, 'wrong device ABI')
    require(len(data) == manifest['bytes'] and sha256(data).hexdigest() == manifest['sha256'],
            'inconsistent image')
    kernels = manifest['kernels']
    require(any(k['name'] == 's16_copy_bytes' for k in kernels), 'missing copy kernel')
    require(any(k['module'] == 's16_gpu_model_runner' for k in kernels), 'missing model runner')
    try:
        for k in prefill_entries(kernels):
            print(f"{k['name']} regs/thread={k['regs']} shared_bytes={k['smem']}")
    except ValueError as exc:
        require(False, str(exc))
    # Image packing already rejects any nonzero stack frame. Surface the
    # assembled register counts for all wide and compact W2 shapes.
    w2 = [f's16_moe_lpt_wide_kernel<false,{k384}>' for k384 in ('false', 'true')]
    compact = [f's16_moe_lpt144_w2_k192_nosplit_kernel<{rows}u>' for rows in (16, 32, 64)]
    for name in w2 + compact:
        kernel = next((k for k in kernels if k['name'] == name), None)
        require(kernel is not None, f'missing {name}')
        if name in compact:
            require(kernel['smem'] <= 48 * 1024, f'excess shared memory for {name}')
        print(f"{name} regs/thread={kernel['regs']} shared_bytes={kernel['smem']}")
    for k in kernels:
        require(not k['name'].startswith('s16_gpu_doorbell_'), 'reference doorbell kernel in image')
        require(k['offset'] % 256 == 0 and k['offset'] + k['size'] <= len(data)
                and k['arg_size'] <= 1152, f"invalid layout for {k['name']}")
        audit_prologue(data[k['offset']:k['offset'] + k['size']], k['name'])
    forbidden = re.compile(r'lib(?:cuda(?:rt)?\.|cublas|nvrtc|nvidia)', re.I)
    for name in ('libs16_fast.so', 's16-serve', 'test_direct'):
        path = root / name
        imports = subprocess.check_output(['nm', '-Du', path], text=True)
        links = subprocess.check_output(['ldd', path], text=True)
        for line in links.splitlines():
            lib = Path(line.split()[0]).name if line.strip() else ''
            require('not found' not in line and not forbidden.search(line), f'{name} dependency {lib}')
        sections = subprocess.check_output(['readelf', '-SW', path], text=True)
        require(not re.search(r'\.(?:nv_fatbin|nvFatBinSegment)\b', sections),
                f'{name} contains a CUDA fat binary')
        defined = subprocess.check_output(['nm', '--defined-only', path], text=True)
        require(not re.search(r'\s(?:__cudaRegister\w*|cudaLaunchKernel\w*)$', defined, re.M),
                f'{name} contains CUDA runtime definitions')
        require(not re.search(r'\b(?:__cuda|cuda[A-Z]|cu[A-Z]|cublas|nvrtc)', imports),
                f'{path} imports CUDA symbols')
        payload = path.read_bytes()
        require(not re.search(rb'lib(?:cuda(?:rt)?|cublas[\w-]*|nvrtc[\w-]*|nvidia[\w-]*)\.so', payload),
                f'{path} contains a toolkit library name')
        if name != 's16-serve':
            require(data in payload, f'{path} does not embed the audited image')
            require('libibverbs' in links, f'{path} does not link libibverbs')
        print(f'{path} sha256={sha256(payload).hexdigest()}')
    print(f'Direct audit passed for {len(kernels)} sm_121a entries, no forbidden dependencies detected')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
