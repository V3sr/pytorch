# Owner(s): ["oncall: distributed checkpointing"]

import shutil
import sys
import tempfile
import traceback
from contextlib import ExitStack
from typing import Any
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed._shard import sharded_tensor
from torch.distributed._shard.sharding_spec import ChunkShardingSpec
from torch.distributed.checkpoint.api import CheckpointException
from torch.distributed.checkpoint.default_planner import (
    _EmptyStateDictLoadPlanner,
    DefaultLoadPlanner,
)
from torch.distributed.checkpoint.filesystem import FileSystemReader, FileSystemWriter
from torch.distributed.checkpoint.format_utils import BroadcastingTorchSaveReader
from torch.distributed.checkpoint.metadata import Metadata
from torch.distributed.checkpoint.planner import LoadPlan, LoadPlanner
from torch.distributed.checkpoint.state_dict_loader import (
    _load_state_dict,
    _needs_global_load_plan,
)
from torch.distributed.checkpoint.utils import _assert_same_keys, _DistWrapper
from torch.futures import Future
from torch.testing._internal.common_distributed import MultiProcContinuousTest
from torch.testing._internal.common_utils import (
    run_tests,
    TEST_WITH_DEV_DBG_ASAN,
    TestCase,
)


if TEST_WITH_DEV_DBG_ASAN:
    print(
        "Skip dev-asan as torch + multiprocessing spawn have known issues",
        file=sys.stderr,
    )
    sys.exit(0)


_OBJECT_COLLECTIVES = (
    "all_gather_object",
    "gather_object",
    "scatter_object_list",
    "broadcast_object_list",
)


def _forbid_object_collectives() -> ExitStack:
    """Context manager that fails if any c10d *_object collective is called."""
    stack = ExitStack()
    for name in _OBJECT_COLLECTIVES:
        stack.enter_context(
            patch.object(
                dist,
                name,
                side_effect=AssertionError(f"Unexpected call to dist.{name}"),
            )
        )
    return stack


class TestDistWrapperNoDist(TestCase):
    def test_all_execute_no_dist(self) -> None:
        dist_wrapper = _DistWrapper(group=None, use_dist=False, coordinator_rank=0)
        self.assertEqual(dist_wrapper.all_execute("ok", lambda: 42), 42)

        def _fail() -> None:
            raise ValueError("no_dist failure")

        with self.assertRaises(CheckpointException) as cm:
            dist_wrapper.all_execute("fail_step", _fail)
        self.assertEqual(set(cm.exception.failures.keys()), {0})
        exc, tb = cm.exception.failures[0]
        self.assertIsInstance(exc, ValueError)
        self.assertIn("no_dist failure", str(exc))
        self.assertIsInstance(tb, traceback.StackSummary)

    def test_requires_global_plan_subclass_detection(self) -> None:
        class NonOverridingPlanner(DefaultLoadPlanner):
            pass

        class OverridingPlanner(DefaultLoadPlanner):
            def create_global_plan(self, global_plan: list[LoadPlan]) -> list[LoadPlan]:
                return global_plan

        class ChildOfOverridingPlanner(OverridingPlanner):
            pass

        class NonOverridingReader(FileSystemReader):
            pass

        class OverridingReader(FileSystemReader):
            def prepare_global_plan(self, plans: list[LoadPlan]) -> list[LoadPlan]:
                return plans

        class NonOverridingBroadcastReader(BroadcastingTorchSaveReader):
            pass

        class OverridingBroadcastReader(BroadcastingTorchSaveReader):
            def prepare_global_plan(
                self, global_plan: list[LoadPlan]
            ) -> list[LoadPlan]:
                return global_plan

        self.assertFalse(DefaultLoadPlanner._requires_global_plan)
        self.assertFalse(_EmptyStateDictLoadPlanner._requires_global_plan)
        self.assertFalse(NonOverridingPlanner._requires_global_plan)
        self.assertTrue(OverridingPlanner._requires_global_plan)
        self.assertTrue(ChildOfOverridingPlanner._requires_global_plan)
        self.assertFalse(FileSystemReader._requires_global_plan)
        self.assertFalse(NonOverridingReader._requires_global_plan)
        self.assertTrue(OverridingReader._requires_global_plan)
        self.assertFalse(BroadcastingTorchSaveReader._requires_global_plan)
        self.assertFalse(NonOverridingBroadcastReader._requires_global_plan)
        self.assertTrue(OverridingBroadcastReader._requires_global_plan)


class TestDCPScalingCPU(MultiProcContinuousTest):
    world_size = 4

    @classmethod
    def backend_str(cls, device: str | None = None) -> str:
        return "gloo"

    def _broadcast_temp_dir(self) -> str:
        paths: list[str | None] = [tempfile.mkdtemp()] if self.rank == 0 else [None]
        dist.broadcast_object_list(paths, src=0)
        if paths[0] is None:
            raise AssertionError("Broadcasted temp dir path is None")
        return paths[0]

    def _cleanup_temp_dir(self, path: str) -> None:
        dist.barrier()
        if self.rank == 0:
            shutil.rmtree(path, ignore_errors=True)
        dist.barrier()

    def _make_state_dict(self, fill_value: float) -> dict[str, Any]:
        spec = ChunkShardingSpec(
            dim=0,
            placements=[f"rank:{r}/cpu" for r in range(self.world_size)],
        )
        sharded = sharded_tensor.empty(spec, 8, 4, dtype=torch.float32)
        for shard in sharded.local_shards():
            shard.tensor.fill_(fill_value + self.rank)
        replicated = torch.full((4, 4), fill_value, dtype=torch.float32)
        return {
            "sharded": sharded,
            "replicated": replicated,
            "meta": {"step": int(fill_value), "items": [1, 2, 3]},
        }

    def test_all_execute_happy_path_skips_object_collectives(self) -> None:
        dist_wrapper = _DistWrapper(group=None, use_dist=True, coordinator_rank=0)
        with _forbid_object_collectives():
            result = dist_wrapper.all_execute("happy", lambda: self.rank * 10 + 1)
        self.assertEqual(result, self.rank * 10 + 1)

    def test_all_execute_single_and_multi_rank_failures(self) -> None:
        # 1) Single non-coordinator rank failure
        dist_wrapper = _DistWrapper(group=None, use_dist=True, coordinator_rank=0)

        def _fail_rank2() -> int:
            if self.rank == 2:
                raise ValueError("rank 2 failed")
            return self.rank

        with self.assertRaises(CheckpointException) as cm:
            dist_wrapper.all_execute("single_fail", _fail_rank2)
        self.assertEqual(set(cm.exception.failures.keys()), {2})
        self.assertIsInstance(cm.exception.failures[2][0], ValueError)
        self.assertIn("rank 2 failed", str(cm.exception.failures[2][0]))
        self.assertGreater(len(cm.exception.failures[2][1]), 0)

        # 2) Multiple ranks fail simultaneously
        def _fail_ranks_0_3() -> int:
            if self.rank in (0, 3):
                raise RuntimeError(f"boom {self.rank}")
            return self.rank

        with self.assertRaises(CheckpointException) as cm:
            dist_wrapper.all_execute("multi_fail", _fail_ranks_0_3)
        self.assertEqual(set(cm.exception.failures.keys()), {0, 3})
        for r in (0, 3):
            self.assertIsInstance(cm.exception.failures[r][0], RuntimeError)
            self.assertIn(f"boom {r}", str(cm.exception.failures[r][0]))

        # 3) Non-zero coordinator rank
        dist_wrapper_c1 = _DistWrapper(group=None, use_dist=True, coordinator_rank=1)

        def _fail_rank3() -> int:
            if self.rank == 3:
                raise ValueError("rank 3 failed under coord 1")
            return self.rank

        with self.assertRaises(CheckpointException) as cm:
            dist_wrapper_c1.all_execute("nonzero_coord", _fail_rank3)
        self.assertEqual(set(cm.exception.failures.keys()), {3})

        # 4) Subgroups: [0, 1] succeeds (0 *_object calls), [2, 3] fails on local rank 1
        pg_low = dist.new_group(ranks=[0, 1])
        pg_high = dist.new_group(ranks=[2, 3])
        if self.rank in (0, 1):
            sub_wrapper = _DistWrapper(group=pg_low, use_dist=True, coordinator_rank=0)
            with _forbid_object_collectives():
                val = sub_wrapper.all_execute("sub_ok", lambda: self.rank + 100)
            self.assertEqual(val, self.rank + 100)
        else:
            sub_wrapper = _DistWrapper(group=pg_high, use_dist=True, coordinator_rank=1)

            def _fail_local_rank1() -> int:
                if dist.get_rank(pg_high) == 1:
                    raise ValueError("subgroup local rank 1 failed")
                return self.rank

            with self.assertRaises(CheckpointException) as cm:
                sub_wrapper.all_execute("sub_fail", _fail_local_rank1)
            self.assertEqual(set(cm.exception.failures.keys()), {1})

    def test_dcp_load_default_path_zero_object_collectives(self) -> None:
        path = self._broadcast_temp_dir()
        try:
            saved_sd = self._make_state_dict(fill_value=7.0)
            dcp.save(saved_sd, storage_writer=FileSystemWriter(path))

            # (a) DefaultLoadPlanner + FileSystemReader
            loaded_sd = self._make_state_dict(fill_value=0.0)
            with _forbid_object_collectives():
                dcp.load(
                    loaded_sd,
                    storage_reader=FileSystemReader(path),
                    planner=DefaultLoadPlanner(),
                )
            for s_saved, s_loaded in zip(
                saved_sd["sharded"].local_shards(),
                loaded_sd["sharded"].local_shards(),
            ):
                self.assertEqual(s_saved.tensor, s_loaded.tensor)
            self.assertEqual(saved_sd["replicated"], loaded_sd["replicated"])
            self.assertEqual(saved_sd["meta"], loaded_sd["meta"])

            # (b) _EmptyStateDictLoadPlanner + non-overriding FileSystemReader subclass
            class PassthroughFSReader(FileSystemReader):
                pass

            empty_sd: dict[str, Any] = {}
            with _forbid_object_collectives():
                _load_state_dict(
                    empty_sd,
                    storage_reader=PassthroughFSReader(path),
                    planner=_EmptyStateDictLoadPlanner(),
                )
            self.assertEqual(empty_sd["replicated"], saved_sd["replicated"])
            self.assertEqual(empty_sd["meta"], saved_sd["meta"])
            self.assertEqual(empty_sd["sharded"].shape, torch.Size([8, 4]))
        finally:
            self._cleanup_temp_dir(path)

    def test_dcp_load_custom_global_plan_preserves_reduce_scatter(self) -> None:
        path = self._broadcast_temp_dir()
        try:
            saved_sd = self._make_state_dict(fill_value=3.0)
            dcp.save(saved_sd, storage_writer=FileSystemWriter(path))

            # (a) Subclass of DefaultLoadPlanner overriding create_global_plan
            observed_planner_marker: list[Any] = []

            class CustomGlobalPlanner(DefaultLoadPlanner):
                def create_global_plan(
                    self, global_plan: list[LoadPlan]
                ) -> list[LoadPlan]:
                    if len(global_plan) != 4:
                        raise AssertionError(
                            f"Expected 4 plans, got {len(global_plan)}"
                        )
                    for idx, plan in enumerate(global_plan):
                        plan.planner_data = f"from_coord_planner_{idx}"
                    return global_plan

                def finish_plan(self, new_plan: LoadPlan) -> LoadPlan:
                    observed_planner_marker.append(new_plan.planner_data)
                    return super().finish_plan(new_plan)

            planner = CustomGlobalPlanner()
            reader = FileSystemReader(path)
            self.assertTrue(_needs_global_load_plan(planner, reader))
            loaded_sd = self._make_state_dict(fill_value=0.0)
            dcp.load(loaded_sd, storage_reader=reader, planner=planner)
            self.assertEqual(
                observed_planner_marker, [f"from_coord_planner_{self.rank}"]
            )
            self.assertEqual(loaded_sd["replicated"], saved_sd["replicated"])

            # (b) Subclass of FileSystemReader overriding prepare_global_plan
            observed_reader_marker: list[Any] = []

            class CustomGlobalReader(FileSystemReader):
                def prepare_global_plan(self, plans: list[LoadPlan]) -> list[LoadPlan]:
                    if len(plans) != 4:
                        raise AssertionError(f"Expected 4 plans, got {len(plans)}")
                    for idx, plan in enumerate(plans):
                        plan.storage_data = f"from_coord_reader_{idx}"
                    return plans

                def read_data(
                    self, plan: LoadPlan, planner: LoadPlanner
                ) -> Future[None]:
                    observed_reader_marker.append(plan.storage_data)
                    return super().read_data(plan, planner)

            custom_reader = CustomGlobalReader(path)
            default_planner = DefaultLoadPlanner()
            self.assertTrue(_needs_global_load_plan(default_planner, custom_reader))
            loaded_sd2 = self._make_state_dict(fill_value=0.0)
            dcp.load(loaded_sd2, storage_reader=custom_reader, planner=default_planner)
            self.assertEqual(observed_reader_marker, [f"from_coord_reader_{self.rank}"])
            self.assertEqual(loaded_sd2["replicated"], saved_sd["replicated"])

            # (c) Instance-level monkey-patch of create_global_plan
            monkey_planner = DefaultLoadPlanner()
            coord_called_len: list[int] = []

            def _patched_global(all_plans: list[LoadPlan]) -> list[LoadPlan]:
                coord_called_len.append(len(all_plans))
                return all_plans

            monkey_planner.create_global_plan = _patched_global  # type: ignore[method-assign]
            reader3 = FileSystemReader(path)
            self.assertTrue(_needs_global_load_plan(monkey_planner, reader3))
            loaded_sd3 = self._make_state_dict(fill_value=0.0)
            dcp.load(loaded_sd3, storage_reader=reader3, planner=monkey_planner)
            if self.rank == 0:
                self.assertEqual(coord_called_len, [self.world_size])
            else:
                self.assertEqual(coord_called_len, [])
        finally:
            self._cleanup_temp_dir(path)

    def test_dcp_load_error_propagation_default_path(self) -> None:
        path = self._broadcast_temp_dir()
        try:
            saved_sd = self._make_state_dict(fill_value=5.0)
            dcp.save(saved_sd, storage_writer=FileSystemWriter(path))

            # (a) read_data fails on non-coordinator rank 3 without overriding prepare_global_plan
            class FailReadDataReader(FileSystemReader):
                def read_data(
                    self, plan: LoadPlan, planner: LoadPlanner
                ) -> Future[None]:
                    if dist.get_rank() == 3:
                        raise RuntimeError("rank 3 read_data failure")
                    return super().read_data(plan, planner)

            fail_reader = FailReadDataReader(path)
            self.assertFalse(_needs_global_load_plan(DefaultLoadPlanner(), fail_reader))
            with self.assertRaises(CheckpointException) as cm:
                dcp.load(
                    self._make_state_dict(fill_value=0.0),
                    storage_reader=fail_reader,
                )
            self.assertEqual(set(cm.exception.failures.keys()), {3})
            self.assertIsInstance(cm.exception.failures[3][0], RuntimeError)
            self.assertIn("rank 3 read_data failure", str(cm.exception.failures[3][0]))

            # (b) read_metadata fails on rank 2 without overriding prepare_global_plan
            class FailMetadataReader(FileSystemReader):
                def read_metadata(self, *args: Any, **kwargs: Any) -> Metadata:
                    if dist.get_rank() == 2:
                        raise RuntimeError("rank 2 metadata failure")
                    return super().read_metadata(*args, **kwargs)

            fail_md_reader = FailMetadataReader(path)
            self.assertFalse(
                _needs_global_load_plan(DefaultLoadPlanner(), fail_md_reader)
            )
            with self.assertRaises(CheckpointException) as cm:
                dcp.load(
                    self._make_state_dict(fill_value=0.0),
                    storage_reader=fail_md_reader,
                )
            self.assertEqual(set(cm.exception.failures.keys()), {2})
            self.assertIn("rank 2 metadata failure", str(cm.exception.failures[2][0]))
        finally:
            self._cleanup_temp_dir(path)

    def test_assert_same_keys_fast_path_and_mismatch(self) -> None:
        # (a) Matching keys in different insertion orders -> zero all_gather_object calls
        keys = ["alpha", "beta", "gamma", "delta"]
        rotated = keys[self.rank :] + keys[: self.rank]
        sd = {k: torch.zeros(1) for k in rotated}
        with _forbid_object_collectives():
            _assert_same_keys(sd)
            _assert_same_keys({})

        # (b) Extra key on rank 0 -> ranks 1, 2, 3 raise AssertionError with diff; rank 0 returns cleanly
        sd_extra = {"k1": 1, "k2": 2}
        if self.rank == 0:
            sd_extra["extra"] = 3
            _assert_same_keys(sd_extra)
        else:
            with self.assertRaisesRegex(AssertionError, "extra"):
                _assert_same_keys(sd_extra)

        # (c) Missing key on rank 1 -> rank 1 raises AssertionError with diff; other ranks return cleanly
        sd_missing = {"k1": 1, "k2": 2}
        if self.rank == 1:
            del sd_missing["k2"]
            with self.assertRaisesRegex(AssertionError, "k2"):
                _assert_same_keys(sd_missing)
        else:
            _assert_same_keys(sd_missing)

        # (d) Concatenation ambiguity: {"a", "bc"} vs {"ab", "c"}
        if self.rank < 2:
            with self.assertRaisesRegex(AssertionError, "ab"):
                _assert_same_keys({"a": 1, "bc": 2})
        else:
            with self.assertRaisesRegex(AssertionError, "bc"):
                _assert_same_keys({"ab": 1, "c": 2})

        # (e) Mixed str / non-str keys across ranks must not deadlock on all_reduce
        sd_mixed: dict[Any, Any] = {"a": 1}
        if self.rank == 0:
            sd_mixed[2] = 3
            _assert_same_keys(sd_mixed)
        else:
            with self.assertRaisesRegex(AssertionError, "2"):
                _assert_same_keys(sd_mixed)

        # (f) Matching non-str keys across all ranks succeed via fallback
        _assert_same_keys({1: "a", 2: "b"})  # type: ignore[arg-type]


if __name__ == "__main__":
    run_tests()
