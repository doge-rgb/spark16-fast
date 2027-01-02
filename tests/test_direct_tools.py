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

    def test_prefill_entries(self):
        entries = []
        for module, names in direct_image.PREFILL_ENTRIES.items():
            path = ROOT / 'kernels' / (module + '.cu')
            host = self.render(direct_host.generate, path)
            for name, limit in names.items():
                self.assertLessEqual(limit, 49152)
                self.assertIn(f'::s16::direct::entry("{module}::{name.split("<")[0]}"', host)
                entries.append(dict(module=module, name=name, smem=limit, max_threads=256))
        self.assertEqual(list(direct_image.prefill_entries(entries)), entries)
        for i, k in enumerate(entries):
            for invalid in (dict(k, smem=k['smem'] + 1), dict(k, max_threads=128), dict(k, module='wrong')):
                with self.subTest(kernel=k['name']), self.assertRaises(ValueError):
                    list(direct_image.prefill_entries(entries[:i] + [invalid] + entries[i+1:]))

    def test_prefill_thresholds(self):
        # Rank zero chooses the threshold once and broadcasts the SP16 bit.
        scheduler = (ROOT / 'src/engine/scheduler_slots.cpp').read_text()
        runner = direct_host.lexical_view(self.render(
            direct_host.generate, ROOT / 'src/cuda_runtime/s16_gpu_model_runner.cu'))
        init = scheduler.split('SchedulerConfig::from_env()', 1)[1].split('return cfg;', 1)[0]
        self.assertRegex(init, r'\bcfg\.sp16_min_rows\s*=\s*s16::sp16_min_rows\('
                               r'std::getenv\("S16_SP16_MIN_ROWS"\)\)')
        step = scheduler.split('scheduler_driver_step(', 1)[1].split('scheduler_idle_tick(', 1)[0]
        self.assertNotIn('S16_SP16_MIN_ROWS', step)
        self.assertRegex(step, r'\buse_sp16\s*=[^;]*\brows\s*>=\s*config\.sp16_min_rows\b')
        decision = runner.split('bool sequence_parallel() const {', 1)[1].split('}', 1)[0]
        self.assertIn('sp16_ep16_prefill_mode', decision)
        self.assertNotIn('num_rows', decision)
        self.assertRegex(runner, r'\buse_mla_replica\s*=\s*num_rows\s*<\s*256u\s*&&\s*r->mla_replica_tokens')
        self.assertIn('prefill_split_rows(num_rows, r->prefill_dual, sequence_parallel()', runner)
        # Tap packing and layer execution must make the same SP decision.
        self.assertEqual(len(re.findall(r'\bsp\s*=\s*sequence_parallel\(\);', runner)), 2)
        self.assertRegex(runner, r'\bparallel_mla\s*=[^;]*\bmla_broadcast_requested\(\s*'
                                 r'mode,\s*num_rows\s*>=\s*256u,\s*num_rows\s*>=\s*sm121::kNumSms,'
                                 r'\s*visible_bound\s*<=\s*capacity\s*\)')
        # One-shot prefills must never instantiate or evict a decode graph.
        run = runner.split('bool ForwardPass::run()', 1)[1]
        self.assertRegex(run, r'\bgraph_eligible\s*=\s*r->use_cuda_graphs\s*&&\s*!is_contiguous_prefill\s*&&'
                              r'\s*num_rows\s*<=\s*256u\s*&&\s*!record_layer_probes\s*&&\s*!any_visual\s*;')
        self.assertRegex(run, r'\bwhole\s*=\s*\(graph_eligible\s*&&\s*r->use_whole_graph\s*&&\s*owner_cache\)'
                              r'\s*\?\s*cached_whole_pass_graph\(\)\s*:\s*nullptr')

    def test_segment_cache_boundaries(self):
        queue = (ROOT / 'src/direct/queue.hpp').read_text()
        qmd = direct_host.lexical_view((ROOT / 'src/direct/qmd.hpp').read_text())
        self.assertRegex(queue, r'full_invalidate\s*=\s*enabled\("S16_DIRECT_FULL_INVALIDATE"\)')
        self.assertRegex(queue, r'disable_pdl\s*=\s*enabled\("S16_DISABLE_PDL"\)')
        self.assertRegex(queue, r'retain_data\s*=\s*!full_invalidate\s*&&[^;]*'
                                r'getenv\("S16_DIRECT_RETAIN_L1"\);\s*'
                                r'return !v \|\| strcmp\(v, "0"\) != 0;')
        self.assertEqual(queue.count('retain_segment_data('), 1)
        self.assertRegex(queue, r'if \(!disable_pdl && latch <= 0x83e &&[^;{}]*\) \{\s*'
                                r'arrive_wait\(desc\(i - 1\), q, latch\+\+\);\s*'
                                r'if \(retain_data\) retain_segment_data\(q\);\s*\}')
        for cache in ('SHADER_DATA_CACHE', 'TEXTURE_DATA_CACHE'):
            self.assertIn(f'FIELD(q, INVALIDATE_{cache}, 1)', qmd)
            self.assertIn(f'FIELD(q, INVALIDATE_{cache}, 0)', qmd)
            self.assertIn(f'FIELD(b, LATCH_ACQUIRE_INVALIDATE_{cache}, 1)', qmd)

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
