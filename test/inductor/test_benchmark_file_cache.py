# Owner(s): ["module: inductor"]

import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch._inductor.codegen import triton
from torch._inductor.runtime import benchmark_file_cache as bundle
from torch._inductor.runtime.autotune_cache import AutotuneCache
from torch._inductor.runtime.triton_compat import Config, HAS_TRITON
from torch._inductor.runtime.triton_heuristics import CachingAutotuner
from torch._inductor.virtualized import V
from torch.testing._internal.common_utils import IS_WINDOWS, run_tests, TestCase


PERF = "ab/c" + "b" * 51 + ".kernel_perf"
WINNER = "ab/" + "a" * 64 + ".best_config"
WINNER_DATA = b'{"configs_hash":"candidates","num_stages":1,"num_warps":4}'
SOURCE = b"source and input contract"
COMPATIBILITY = {"compiler": "test", "device": "test"}


class BenchmarkFileCacheTest(TestCase):
    def setUp(self):
        super().setUp()
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(directory)

    def seed(self):
        source = self.root / "source"
        bundle.atomic_write(source / PERF, b"0.01 0.002")
        bundle.atomic_write((source / PERF).with_suffix(".py"), SOURCE)
        bundle.atomic_write(source / WINNER, WINNER_DATA)
        data, rejected = bundle.make_bundle(source, COMPATIBILITY)
        self.assertEqual(rejected, {})
        return data

    def restore(self, data):
        destination = self.root / "restored"
        entries = bundle.validate_bundle(data, COMPATIBILITY)
        self.assertEqual(
            bundle.restore_bundle(data, destination, COMPATIBILITY), len(entries)
        )
        bundle.begin_recording(destination, entries)
        return destination

    def test_restore_validates_contract_paths_and_digests(self):
        data = self.seed()
        destination = self.root / "target"
        for field in COMPATIBILITY:
            with self.subTest(field=field), self.assertRaisesRegex(
                ValueError, "incompatible"
            ):
                bundle.restore_bundle(
                    data, destination, {**COMPATIBILITY, field: "other"}
                )
        for path in ("../escape.best_config", "/absolute.best_config", "ab/module.py"):
            modified = json.loads(data)
            modified["entries"][path] = modified["entries"].pop(WINNER)
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "unsafe"):
                bundle.restore_bundle(
                    bundle.encode(modified), destination, COMPATIBILITY
                )
        modified = json.loads(data)
        modified["entries"][WINNER]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "digest"):
            bundle.restore_bundle(bundle.encode(modified), destination, COMPATIBILITY)
        self.assertFalse(destination.exists())

    @unittest.skipIf(IS_WINDOWS, "creating symlinks may require elevated privileges")
    def test_restore_refuses_symlink_destination(self):
        data = self.seed()
        destination = self.root / "target"
        destination.mkdir()
        (destination / "ab").symlink_to(
            self.root / "source" / "ab", target_is_directory=True
        )
        with self.assertRaisesRegex(ValueError, "occupied"):
            bundle.restore_bundle(data, destination, COMPATIBILITY)

    def test_restore_refuses_occupied_destination(self):
        data = self.seed()
        destination = self.root / "target"
        bundle.atomic_write(destination / PERF, b"1 2")
        with self.assertRaisesRegex(ValueError, "occupied"):
            bundle.restore_bundle(data, destination, COMPATIBILITY)
        self.assertEqual((destination / PERF).read_bytes(), b"1 2")
        self.assertFalse((destination / WINNER).exists())

    def test_validate_rejects_malformed_and_nonfinite_payloads(self):
        for data in (b"inf", b"nan", b"-0.5 0.1", b"0.1 -0.5", b"1 2 3", b"", b"failure"):
            with self.subTest(data=data), self.assertRaises(ValueError):
                bundle.validate_payload(PERF, data)
        for data in (b"[]", b"{}", b"{", WINNER_DATA[:-1] + b',"time_taken_ms":NaN}'):
            with self.subTest(data=data), self.assertRaises(ValueError):
                bundle.validate_payload(WINNER, data)

    def test_observed_performance_reuse_requires_matching_source(self):
        destination = self.restore(self.seed())
        path = destination / PERF
        self.assertFalse(path.with_suffix(".py").exists())
        bundle.atomic_write(path.with_suffix(".py"), SOURCE)
        self.assertEqual(bundle.load_performance(str(path), 2), (0.01, 0.002))
        event = bundle.read_events(destination)[-1]
        self.assertEqual(event["outcome"], "performance_accepted")
        self.assertTrue(event["imported"])
        self.assertIsNone(bundle.load_performance(str(path), 2, bypass=True))
        self.assertEqual(
            bundle.read_events(destination)[-1]["outcome"], "performance_bypass"
        )
        bundle.atomic_write(path.with_suffix(".py"), b"changed candidate catalog")
        self.assertIsNone(bundle.load_performance(str(path), 2))
        self.assertEqual(
            bundle.read_events(destination)[-1]["outcome"], "performance_rejected"
        )

    def test_unrecorded_performance_uses_stock_parsing(self):
        path = self.root / PERF
        self.assertIsNone(bundle.load_performance(str(path), 1))
        bundle.atomic_write(path, b" 0.01 \n")
        self.assertEqual(bundle.load_performance(str(path), 1), (0.01,))
        bundle.atomic_write(path, b"0.01 0.002")
        self.assertEqual(bundle.load_performance(str(path), 2), (0.01, 0.002))
        with self.assertRaises(ValueError):
            bundle.load_performance(str(path), 1)
        self.assertIsNone(bundle.load_performance(str(path), 1, bypass=True))
        bundle.record_write(str(path))
        self.assertEqual(bundle.read_events(self.root), [])

    def test_recording_reuses_marker_and_reads_performance_once_per_lookup(self):
        destination = self.restore(self.seed())
        path = destination / PERF
        bundle.atomic_write(path.with_suffix(".py"), SOURCE)
        with patch.object(
            Path, "read_bytes", autospec=True, side_effect=Path.read_bytes
        ) as read_bytes:
            for _ in range(2):
                self.assertEqual(bundle.load_performance(str(path), 2), (0.01, 0.002))
        reads = [args[0] for args, _ in read_bytes.call_args_list]
        self.assertEqual(reads.count(destination / ".benchmark_file_cache.json"), 1)
        self.assertEqual(reads.count(path), 2)
        self.assertTrue(bundle.read_events(destination)[-1]["imported"])

        bundle.begin_recording(destination, {})
        self.assertEqual(bundle.load_performance(str(path), 2), (0.01, 0.002))
        self.assertFalse(bundle.read_events(destination)[-1]["imported"])

    def test_negative_fused_timing_can_be_reused_locally_and_imported(self):
        path = self.root / PERF
        bundle.begin_recording(self.root, {})
        bundle.atomic_write(path, b"-0.5")
        bundle.atomic_write(path.with_suffix(".py"), SOURCE)
        bundle.record_write(str(path))
        self.assertEqual(bundle.load_performance(str(path), 1), (-0.5,))
        self.assertFalse(bundle.read_events(self.root)[-1]["imported"])

        data, rejected = bundle.make_bundle(self.root, COMPATIBILITY)
        self.assertEqual(rejected, {})
        destination = self.restore(data)
        path = destination / PERF
        bundle.atomic_write(path.with_suffix(".py"), SOURCE)
        self.assertEqual(bundle.load_performance(str(path), 1), (-0.5,))
        self.assertTrue(bundle.read_events(destination)[-1]["imported"])

        bundle.atomic_write(path, b"inf")
        bundle.record_write(str(path))
        self.assertEqual(bundle.load_performance(str(path), 1), (float("inf"),))
        self.assertFalse(bundle.read_events(destination)[-1]["imported"])
        _, rejected = bundle.make_bundle(destination, COMPATIBILITY)
        self.assertIn(PERF, rejected)

    def autotune_cache(self, root):
        cache = AutotuneCache.create(
            {"autotune_local_cache": True, "autotune_remote_cache": False},
            str((root / PERF).with_suffix(".py")),
            "candidates",
        )
        if cache is None or cache.local_cache is None:
            raise AssertionError("expected a stock local autotune cache")
        return cache, Path(cache.local_cache[1])

    @unittest.skipUnless(HAS_TRITON, "requires the Triton Python package")
    def test_winner_uses_stock_admission_with_and_without_restore(self):
        candidate = Config({"XBLOCK": 128}, num_warps=4, num_stages=1, maxnreg=64)
        candidate.extra_options = {"waves_per_eu": 2}
        cache, path = self.autotune_cache(self.root)
        cache.save(candidate, 3_000_000)
        cache_key = cache._prepare_key(str((self.root / PERF).with_suffix(".py")))
        self.assertEqual(
            str(path), cache._make_local_cache_key(str(path.parent), cache_key)
        )
        self.assertEqual(cache.read_best({}, [candidate]), candidate)
        self.assertEqual(
            json.loads(path.read_bytes())["extra_options"], {"waves_per_eu": 2}
        )
        self.assertEqual(bundle.read_events(self.root), [])

        data, rejected = bundle.make_bundle(self.root, COMPATIBILITY)
        self.assertEqual(rejected, {})
        destination = self.restore(data)
        restored, restored_path = self.autotune_cache(destination)
        self.assertEqual(
            restored_path.relative_to(destination), path.relative_to(self.root)
        )
        self.assertEqual(restored.read_best({}, [candidate]), candidate)
        event = bundle.read_events(destination)[-1]
        self.assertEqual(event["outcome"], "winner_accepted")
        self.assertTrue(event["imported"])
        restored.configs_hash = "changed_candidates"
        self.assertIsNone(restored.read_best({}, [candidate]))
        self.assertEqual(
            bundle.read_events(destination)[-1]["outcome"], "winner_rejected"
        )

    @unittest.skipUnless(HAS_TRITON, "requires the Triton Python package")
    def test_assertion_fallback_reaches_precompile_without_pinning_stock_winner(self):
        first = Config({"XBLOCK": 128}, num_warps=4, num_stages=1)
        second = Config({"XBLOCK": 256}, num_warps=4, num_stages=1)
        cache, ordinary_path = self.autotune_cache(self.root)
        cache.save_assertion_fallback(first)
        self.assertFalse(ordinary_path.exists())
        data, rejected = bundle.make_bundle(self.root, COMPATIBILITY)
        self.assertEqual(rejected, {})
        restored, _ = self.autotune_cache(self.restore(data))
        self.assertIsNone(restored.read_best({}, [first, second]))
        self.assertFalse(restored.read_assertion_fallback(second))

        autotuner = object.__new__(CachingAutotuner)
        autotuner.inductor_meta = {"asserts_need_real_inputs": True}
        autotuner.configs = [first, second]
        autotuner.compile_results = []
        autotuner.launchers = []
        autotuner.save_cache_hook = restored.save
        with patch.object(autotuner, "_precompile_config") as compile_config:
            autotuner.enable_assertion_fallback_cache()
            autotuner._precompile_worker()
        compile_config.assert_called_once_with(first)
        self.assertEqual(autotuner._assertion_retry_configs, [first, second])
        restored.configs_hash = "reordered"
        self.assertFalse(restored.read_assertion_fallback(first))


class FusionBenchmarkRejectionTest(TestCase):
    def setUp(self):
        super().setUp()
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / PERF
        bundle.atomic_write(self.path.with_suffix(".py"), SOURCE)
        self.device = torch.device("cuda", 0)
        self.scheduler = triton.TritonScheduling(None)
        self.module = SimpleNamespace(
            __file__=str(self.path.with_suffix(".py")),
            get_args=Mock(return_value=()),
            call=Mock(),
            triton_=SimpleNamespace(
                clone_args=Mock(return_value=((), {})),
                launchers=[SimpleNamespace(n_spills=0)],
                mutated_arg_names=[],
            ),
        )
        graph = Mock(device_type="cuda", get_current_device_or_throw=lambda: self.device)
        self.enterContext(V.set_graph_handler(graph))
        self.enterContext(
            patch.object(
                triton,
                "get_interface_for_device",
                return_value=SimpleNamespace(device=lambda _: nullcontext()),
            )
        )
        self.benchmark = self.enterContext(
            patch.object(triton.benchmarker, "benchmark", return_value=1.25)
        )
        self.enterContext(bundle.scoped_features(frozenset({bundle.SPILL_REJECTIONS})))

    def test_spill_rejection_default_uses_stock_perf_file(self):
        bundle.begin_recording(self.root, {})
        self.module.triton_.launchers[0].n_spills = 17
        with bundle.scoped_features(frozenset()):
            for _ in range(2):
                ms, _ = self.scheduler.benchmark_codegened_module(self.module)
                self.assertEqual(ms, float("inf"))
        self.assertEqual(self.path.read_text(), "inf")
        self.module.call.assert_called_once()
        self.benchmark.assert_not_called()

    def test_spill_rejection_skips_repeat_warmup_but_allows_bypass(self):
        bundle.begin_recording(self.root, {})
        self.module.triton_.launchers[0].n_spills = 17

        for _ in range(2):
            ms, _ = self.scheduler.benchmark_codegened_module(self.module)
            self.assertEqual(ms, float("inf"))
        self.module.get_args.assert_called_once()
        self.module.call.assert_called_once()
        self.assertFalse(self.path.exists())
        self.benchmark.assert_not_called()

        self.scheduler.benchmark_codegened_module(self.module, skip_perf_cache=True)
        self.assertEqual(self.module.call.call_count, 2)
        outcomes = [
            (event["outcome"], event["reason"])
            for event in bundle.read_events(self.root)
            if event["reason"] == "spill_limit"
        ]
        self.assertEqual(
            outcomes,
            [
                ("performance_benchmark_rejected", "spill_limit"),
                ("performance_rejection_reused", "spill_limit"),
                ("performance_benchmark_rejected", "spill_limit"),
            ],
        )

    def test_spill_rejection_is_scoped_to_launcher_device_threshold_and_lowering(self):
        self.module.triton_.launchers[0].n_spills = 17
        self.scheduler.benchmark_codegened_module(self.module)
        self.scheduler.benchmark_codegened_module(self.module, n_spills_threshold=10)
        self.assertEqual(self.module.call.call_count, 2)
        self.device = torch.device("cuda", 1)
        self.scheduler.benchmark_codegened_module(self.module)
        self.assertEqual(self.module.call.call_count, 3)
        triton.TritonScheduling(None).benchmark_codegened_module(self.module)
        self.assertEqual(self.module.call.call_count, 4)

        self.module.triton_.launchers = [SimpleNamespace(n_spills=0)]
        ms, _ = self.scheduler.benchmark_codegened_module(self.module)
        self.assertEqual(ms, 1.25)
        self.assertEqual(self.module.call.call_count, 5)

    def test_warmup_error_retries(self):
        bundle.begin_recording(self.root, {})
        self.module.call.side_effect = [RuntimeError("transient launch failure"), None]
        ms, _ = self.scheduler.benchmark_codegened_module(self.module)
        self.assertEqual(ms, float("inf"))
        self.assertFalse(self.path.exists())
        self.assertEqual(bundle.read_events(self.root)[-1]["reason"], "warmup_failed")
        ms, _ = self.scheduler.benchmark_codegened_module(self.module)
        self.assertEqual(ms, 1.25)
        self.assertEqual(self.module.call.call_count, 2)
        self.benchmark.assert_called_once()

    def test_nonfinite_timings_retry_and_finite_timing_hits(self):
        bundle.atomic_write(self.path, b"inf")
        self.benchmark.side_effect = [float("nan"), float("inf"), 1.25]
        ms, _ = self.scheduler.benchmark_codegened_module(self.module)
        self.assertEqual(ms, float("inf"))
        self.assertEqual(self.path.read_text(), "inf")
        bundle.begin_recording(self.root, {})
        ms, _ = self.scheduler.benchmark_codegened_module(self.module)
        self.assertEqual(ms, float("inf"))
        self.assertEqual(bundle.read_events(self.root)[-1]["reason"], "nonfinite_timing")
        for _ in range(2):
            ms, _ = self.scheduler.benchmark_codegened_module(self.module)
            self.assertEqual(ms, 1.25)
        self.assertEqual(self.module.call.call_count, 3)
        self.assertEqual(self.benchmark.call_count, 3)
        self.assertEqual(self.path.read_text(), "1.25")


if __name__ == "__main__":
    run_tests()
