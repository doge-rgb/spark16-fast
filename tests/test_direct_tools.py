#!/usr/bin/env python3
"""Offline regression tests for the Direct device and host generators."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import re
import struct
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import direct_audit
import direct_host
import direct_image


class DirectTools(unittest.TestCase):
    def render(self, function, path):
        stream = StringIO()
        with redirect_stdout(stream):
            function(path)
        return stream.getvalue()

    def test_all_production_entries(self):
        files = sorted((ROOT / 'kernels').glob('*.cu'))
        files.append(ROOT / 'src/cuda_runtime/s16_gpu_model_runner.cu')
        for path in files:
            with self.subTest(path=path.name):
                source = direct_host.lexical_view(path.read_text())
                entries = len(re.findall(r'\b__global__\b', source))
                host = self.render(direct_host.generate, path)
                device = self.render(direct_host.device, path)
                self.assertGreater(entries, 0)
                excluded = re.findall(r'\bvoid\s+(s16_gpu_doorbell_\w+)\s*\(', source)
                self.assertEqual(host.count('::s16::direct::entry('), entries - len(excluded))
                for name in excluded:
                    self.assertNotIn(f'::s16::direct::entry("{path.stem}::{name}"', host)
                self.assertEqual(device.count('griddepcontrol.wait; griddepcontrol.launch_dependents;'), entries)
                self.assertNotIn('__global__', direct_host.lexical_view(host))

    def test_prefill_thresholds(self):
        # A 128-row prefill must use SP16 while retaining owner attention.
        scheduler = direct_host.lexical_view((ROOT / 'src/engine/scheduler_slots.cpp').read_text())
        runner = direct_host.lexical_view(self.render(
            direct_host.generate, ROOT / 'src/cuda_runtime/s16_gpu_model_runner.cu'))
        self.assertRegex(scheduler, r'\buse_sp16\s*=[^;]*\brows\s*>=\s*96u\b')
        self.assertRegex(runner, r'\bsp\s*=[^;]*\bnum_rows\s*>=\s*96u\b')
        self.assertRegex(runner, r'\bparallel_mla\s*=[^;]*\bnum_rows\s*>=\s*256u\b')

    def test_templates_and_launch_syntax(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'example.cu'
            path.write_text('''// __global__ and <<< >>> in comments
template <typename T, unsigned Block,
          bool Wide = true>
__global__ __launch_bounds__(256)
void example(const T * __restrict__ data, unsigned count) {
    if (!count) return;
}
void enqueue() {
    example<float, 8><<<dim3(1, 2), 32>>>(ptr, 1);
}
''')
            host = self.render(direct_host.generate, path)
            self.assertIn('std::type_identity<T>{}, Block, Wide', host)
            self.assertIn('dim3(1, 2), 32,0,nullptr, false, ptr, 1', host)
            self.assertNotIn('__restrict__', host)
            device = self.render(direct_host.device, path)
            self.assertLess(device.index('griddepcontrol.wait;'), device.index('if (!count)'))
            self.assertEqual(device.count('griddepcontrol.launch_dependents;'), 1)
            path.write_text('__global__ void unresolved(int count);\n')
            with self.assertRaises(ValueError):
                self.render(direct_host.device, path)

    def test_reject_unknown_abi(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'wrong.cubin'
            path.write_bytes(bytes(64))
            with self.assertRaises(ValueError):
                direct_image.elf(path)
        with self.assertRaises(ValueError):
            list(direct_image.attributes({'data': struct.pack('<BBH', 3, 0xff, 1)}))
        with self.assertRaises(ValueError):
            list(direct_image.records(struct.pack('<BBH', 4, 0x17, 12)))

    def test_pdl_prologue(self):
        def instructions(*ops):
            return b''.join(struct.pack('<H14x', op) for op in ops)
        direct_audit.audit_prologue(instructions(0x7b82, 0x77ac, 0x782e, 0x782d), 'good')
        for ops in ((), (0x7b82,), (0x782d, 0x782e), (0x782e,), (0x7981, 0x782e, 0x782d)):
            with self.subTest(instructions=ops), self.assertRaises(SystemExit):
                direct_audit.audit_prologue(instructions(*ops), 'unsafe')


if __name__ == '__main__':
    unittest.main()
