"""When the DFlash-family workers capture a draft CUDA graph:
DSpine requires sampler capture, and DSpark requires free memory, which gfx942
measures against the target's capture."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.speculative import dflash_worker_v2
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.srt.speculative.dspark_components import dspark_worker_v2
from sglang.srt.speculative.dspark_components.dspark_worker_v2 import DSparkWorkerV2
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestDSpineDraftGraphEligibility(unittest.TestCase):
    def test_dspine_graph_requires_captured_sampler(self):
        worker = SimpleNamespace(
            _hosts_draft=True,
            device="cuda",
            gpu_id=0,
            _tp_sync=Mock(available_memory_gb=Mock(return_value=2.0)),
            draft_parallel_layout=None,
            draft_model=SimpleNamespace(requires_draft_sampler_for_graph=True),
            corrector=None,
            _megakernel_dflash_runtime=None,
            _use_aux_graph=False,
            _draft_worker=Mock(),
            draft_model_runner=SimpleNamespace(capture_tail_hooks=[]),
            _maybe_build_draft_sampler=Mock(),
        )
        with (
            patch.object(
                dflash_worker_v2, "draft_pp_context", return_value=nullcontext()
            ),
            patch.object(
                dflash_worker_v2, "draft_tp_context", return_value=nullcontext()
            ),
            patch.object(dflash_worker_v2, "get_parallel") as get_parallel,
            patch.object(dflash_worker_v2, "get_exec") as get_exec,
            patch.object(dflash_worker_v2, "current_platform") as platform,
            patch.object(dflash_worker_v2, "is_cuda", return_value=True),
            dflash_worker_v2.envs.SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH.override(True),
        ):
            get_parallel.return_value.attn_dp_enabled = False
            get_exec.return_value.graph.cuda_graph_config.decode.backend = object()
            platform.is_out_of_tree.return_value = False
            for sampler in (None, Mock()):
                with self.subTest(has_sampler=sampler is not None):
                    worker._install_draft_l2_prefetch = Mock()
                    worker._maybe_build_draft_sampler.return_value = sampler
                    DFlashWorkerV2.init_cuda_graphs(worker)
                    worker._draft_worker.init_cuda_graphs.assert_called_with(
                        capture_decode_cuda_graph=sampler is not None
                    )
                    self.assertEqual(
                        worker._install_draft_l2_prefetch.call_count,
                        int(sampler is not None),
                    )
            self.assertEqual(len(worker.draft_model_runner.capture_tail_hooks), 1)


class TestDSparkDraftGraphMemoryGate(CustomTestCase):
    def _init(
        self,
        *,
        free_gb: float,
        gfx942: bool,
        target_gb: float = 0.41,
        group_max_gb: float | None = None,
        allowed: bool = True,
    ):
        tp_sync = Mock(
            available_memory_gb=Mock(return_value=free_gb),
            group_max=Mock(
                side_effect=lambda site, value, *, group: (
                    value if group_max_gb is None else group_max_gb
                )
            ),
        )
        worker = SimpleNamespace(
            _hosts_draft=True,
            _decode_graph_allowed=allowed,
            device="cuda",
            gpu_id=0,
            _tp_sync=tp_sync,
            _draft_graph_group="draft-group",
            target_worker=SimpleNamespace(
                graph_memory_usage={"target_verify": target_gb, "decode": 0.0}
            ),
            _draft_context=nullcontext,
            _maybe_build_draft_sampler=Mock(return_value=None),
            _draft_sampler=None,
            _proposer=Mock(),
            _draft_worker=Mock(),
            draft_model_runner=SimpleNamespace(capture_tail_hooks=[]),
        )
        worker._fits_below_memory_gate = lambda available_mem: (
            DSparkWorkerV2._fits_below_memory_gate(worker, available_mem)
        )
        with (
            patch.object(
                dspark_worker_v2, "draft_pp_context", return_value=nullcontext()
            ),
            patch.object(dspark_worker_v2, "is_cuda_alike", return_value=True),
            patch.object(dspark_worker_v2, "is_gfx942_supported", return_value=gfx942),
        ):
            DSparkWorkerV2.init_cuda_graphs(worker)
        (call,) = worker._draft_worker.init_cuda_graphs.call_args_list
        return worker, call.kwargs["capture_decode_cuda_graph"]

    def _captures(self, **kwargs) -> bool:
        return self._init(**kwargs)[1]

    def test_gate_is_unchanged_off_gfx942(self):
        worker, captures = self._init(free_gb=0.5, gfx942=False)
        self.assertFalse(captures)
        worker._tp_sync.group_max.assert_not_called()
        self.assertTrue(self._captures(free_gb=2.0, gfx942=False))

    def test_gfx942_captures_below_the_gate_when_the_target_capture_fits(self):
        # the measured cases: decode bs 4 and 2 on MiniMax-M3.1
        self.assertTrue(self._captures(free_gb=0.47, gfx942=True, target_gb=0.41))
        self.assertTrue(self._captures(free_gb=0.66, gfx942=True, target_gb=0.23))

    def test_gfx942_keeps_the_eager_draft_when_memory_is_short(self):
        # A rank short of memory must select the eager draft, not fail the capture.
        for free_gb, target_gb in ((0.0, 0.41), (0.3, 0.41), (0.47, 0.0)):
            with self.subTest(free_gb=free_gb, target_gb=target_gb):
                worker, captures = self._init(
                    free_gb=free_gb, gfx942=True, target_gb=target_gb
                )
                self.assertFalse(captures)
                worker._maybe_build_draft_sampler.assert_not_called()
                worker._proposer.attach_draft_sampler.assert_not_called()
                self.assertEqual(worker.draft_model_runner.capture_tail_hooks, [])

    def test_gfx942_decides_on_the_group_figures(self):
        # another rank's capture took more than this rank's free memory covers
        worker, captures = self._init(
            free_gb=0.47, gfx942=True, target_gb=0.41, group_max_gb=0.60
        )
        self.assertFalse(captures)
        (free_call,) = worker._tp_sync.available_memory_gb.call_args_list
        (max_call,) = worker._tp_sync.group_max.call_args_list
        for call in (free_call, max_call):
            self.assertIs(call.args[0], dspark_worker_v2.SpecTpSyncSite.DSPARK_MEM)
            self.assertEqual(call.kwargs["group"], "draft-group")
        self.assertAlmostEqual(max_call.args[1], 0.41)

    def test_disabled_graphs_stay_disabled(self):
        for free_gb in (0.47, 5.0):
            with self.subTest(free_gb=free_gb):
                worker, captures = self._init(
                    free_gb=free_gb, gfx942=True, allowed=False
                )
                self.assertFalse(captures)
                worker._tp_sync.group_max.assert_not_called()


if __name__ == "__main__":
    unittest.main()
