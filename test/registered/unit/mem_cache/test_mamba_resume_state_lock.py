"""CPU-only unit tests for the resume-state lock a running request keeps.

A request resumes from a cached Mamba state at its admission node. Once it
publishes a checkpoint its tree lock moves there, and the single-node state
lock would leave the resumed state to the per-path cap. A follow-up turn that
diverges inside the request's own extension needs exactly that state.
"""

import unittest
from array import array
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import acquire_rows
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import build_fixture
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

GRID = 4
P0 = list(range(1, 17))
P1 = P0 + list(range(100, 112))
# Diverges after P1's 22nd token: past P0's state at 16, before P1's at 28.
P2 = P1[:22] + [999, 998, 997, 996]
BACKENDS = ("python", "rust")


class _Session:
    def __init__(self, backend, *, swa=True, level=2):
        components = (
            (ComponentType.FULL, ComponentType.SWA, ComponentType.MAMBA)
            if swa
            else (ComponentType.FULL, ComponentType.MAMBA)
        )
        cfg = CacheConfig(
            page_size=1,
            components=components,
            enable_mamba_extra_buffer=True,
            kv_size=256,
            max_context_len=128,
            mamba_cache_size=16,
            hybrid_cache_checkpoints_level=level,
            **({"sliding_window_size": 4} if swa else {}),
        )
        with patch(
            "sglang.test.kits.unified_radix_cache.fixtures.get_device",
            return_value="cpu",
        ):
            self.cache, self.allocator, self.pool = build_fixture(
                cfg, mamba_cache_chunk_size=GRID, tree_core_backend=backend
            )
        self._rid = 0

    def admit(self, tokens):
        cache, pool = self.cache, self.pool
        self._rid += 1
        req = Req(
            rid=f"r{self._rid}",
            origin_input_text="",
            origin_input_ids=array("q", tokens),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
        )
        acquire_rows(pool, pool.state, [req])
        req.output_ids = array("q")
        req.refresh_fill_ids()
        match = cache.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", tokens)), req=req)
        )
        prefix_len = match.device_prefix_len
        req.prefix_len = prefix_len
        req.last_node = match.last_device_node
        req.lock = cache.lock(req.last_node)
        if prefix_len:
            pool.write(
                (req.kv.req_pool_idx, slice(0, prefix_len)),
                cache.path_device_indices(req.last_node)[:prefix_len],
            )
        pool.write(
            (req.kv.req_pool_idx, slice(prefix_len, len(tokens))),
            self.allocator.alloc(len(tokens) - prefix_len),
        )
        req.kv.cache_protected_len = prefix_len
        req.kv.kv_committed_len = len(tokens)
        req.kv.kv_allocated_len = len(tokens)
        req.extend_end = len(tokens)
        return req

    def prefill(self, req, up_to):
        # The extra-buffer tracker holds the state at the last grid point.
        req.kv.mamba_last_track_seqlen = up_to // GRID * GRID
        self.cache.checkpoint(req, up_to=up_to)

    def finish(self, req, output_len=0):
        end = len(req.origin_input_ids)
        if output_len:
            req.output_ids = array("q", range(500, 500 + output_len))
            req.refresh_fill_ids()
            self.pool.write(
                (req.kv.req_pool_idx, slice(end, end + output_len)),
                self.allocator.alloc(output_len),
            )
            end += output_len
            req.kv.kv_committed_len = end
            req.kv.kv_allocated_len = end
        req.finished_reason = FINISH_LENGTH(length=0)
        req.kv.mamba_last_track_seqlen = end // GRID * GRID
        self.cache.checkpoint(req, up_to=end)
        self.cache.unlock(req.lock)
        req.lock = None
        self.cache.on_release(req, checkpointed=True)

    def matched(self, tokens):
        return self.cache.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", tokens)))
        ).device_prefix_len

    def run_turn0(self):
        req = self.admit(P0)
        self.prefill(req, len(P0))
        self.finish(req)
        assert self.matched(P0) == len(P0)


class TestMambaResumeStateLock(CustomTestCase):
    def test_follow_up_resumes_from_turn_state_after_final_insert(self):
        for backend in BACKENDS:
            for output_len in (0, 8):
                with self.subTest(backend=backend, output_len=output_len):
                    s = _Session(backend)
                    s.run_turn0()
                    req = s.admit(P1)
                    self.assertEqual(req.prefix_len, len(P0))
                    s.prefill(req, len(P1))
                    s.finish(req, output_len=output_len)
                    self.assertIsNone(req.resume_lock)
                    # The final insert's path cap used to take P0's state.
                    self.assertEqual(s.matched(P2), len(P0))
                    self.assertEqual(s.matched(P1), len(P1))
                    s.cache.sanity_check()

    def test_pin_is_taken_on_first_move_and_kept_across_chunks(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                s = _Session(backend)
                s.run_turn0()
                req = s.admit(P1)
                resume_node = req.last_node
                self.assertIsNone(req.resume_lock)
                s.prefill(req, 20)
                self.assertIsNotNone(req.resume_lock)
                self.assertEqual(req.resume_lock.node, resume_node)
                first_pin = req.resume_lock
                s.prefill(req, len(P1))
                self.assertIs(req.resume_lock, first_pin)
                # The second chunk's insert ran the cap with P0's state unlocked
                # by the request lock; the resume lock keeps it.
                self.assertEqual(s.matched(P0), len(P0))
                s.finish(req, output_len=8)
                self.assertEqual(s.matched(P2), len(P0))
                s.cache.sanity_check()

    def test_unfinished_release_drops_the_pin(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                s = _Session(backend)
                s.run_turn0()
                req = s.admit(P1)
                s.prefill(req, len(P1))
                self.assertIsNotNone(req.resume_lock)
                # An abort or retraction releases without a final insert.
                s.cache.unlock(req.lock)
                req.lock = None
                s.cache.on_release(req, checkpointed=False)
                self.assertIsNone(req.resume_lock)
                s.cache.sanity_check()

    def test_slot_shortage_gives_up_the_pins(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                s = _Session(backend)
                s.run_turn0()
                req = s.admit(P1)
                s.prefill(req, len(P1))
                self.assertIsNotNone(req.resume_lock)
                mamba = s.cache.components[ComponentType.MAMBA]
                storage, sub_pool = mamba._state()
                taken = []
                while (slot := storage.take_state_slots(sub_pool, 1)) is not None:
                    taken.append(slot)
                # Only evictable or pinned states are left to supply a slot.
                slot = mamba._try_alloc_mamba_slot()
                self.assertIsNone(req.resume_lock)
                self.assertIsNotNone(slot)
                for held in (*taken, slot):
                    storage.free_state_slots(sub_pool, held)
                s.finish(req, output_len=8)
                s.cache.sanity_check()

    def test_no_pin_without_a_resumed_state(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                s = _Session(backend)
                req = s.admit(P0)
                self.assertEqual(req.prefix_len, 0)
                s.prefill(req, len(P0))
                self.assertIsNone(req.resume_lock)
                s.finish(req)
                s.cache.sanity_check()

    def test_skip_decode_lock_opt_in_leaves_the_state_evictable(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                with envs.SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK.override(True):
                    s = _Session(backend)
                    s.run_turn0()
                    req = s.admit(P1)
                    s.prefill(req, len(P1))
                    self.assertIsNone(req.resume_lock)
                    s.finish(req, output_len=8)
                    s.cache.sanity_check()

    def test_deferring_tree_keeps_its_admission_lock_and_takes_no_pin(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                s = _Session(backend, swa=False)
                s.run_turn0()
                req = s.admit(P1)
                s.prefill(req, len(P1))
                # Level 2 without a window defers the running checkpoint.
                self.assertIsNone(req.resume_lock)
                s.finish(req, output_len=8)
                self.assertEqual(s.matched(P2), len(P0))
                s.cache.sanity_check()


if __name__ == "__main__":
    unittest.main()
