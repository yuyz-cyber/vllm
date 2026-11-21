# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for DP batch-descriptor synchronization across worker ranks."""

from unittest import mock

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.config import ParallelConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.utils.network_utils import get_open_port
from vllm.v1.worker.gpu import dp_utils
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor


def _run_sync(local_allow_skip: bool, other_allow_skip: bool) -> bool:
    """Run sync_cudagraph_and_dp_padding as dp rank 0 of 2, with rank 1's
    all_reduce contribution simulated."""

    def fake_all_reduce(tensor):
        tensor[0][1] = 8  # rank 1 num_tokens
        tensor[1][1] = CUDAGraphMode.NONE.value
        tensor[2][1] = 0  # uniform_token_count (0 means None)
        tensor[3][1] = -1  # max_query_len (-1 means None)
        tensor[4][1] = 0  # allow_ubatching
        tensor[5][1] = 2  # rank 1 num_reqs
        tensor[6][1] = int(other_allow_skip)

    desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.NONE, num_tokens=4, num_reqs=2
    )
    with mock.patch.object(dp_utils, "get_dp_group") as mock_group:
        mock_group.return_value.cpu_all_reduce_ = fake_all_reduce
        _, sync = dp_utils.sync_cudagraph_and_dp_padding(
            cudagraph_manager=None,
            desired_batch_desc=desc,
            num_tokens=4,
            num_reqs=2,
            uniform_token_count=None,
            dp_size=2,
            dp_rank=0,
            allow_skip_drafts=local_allow_skip,
        )
    assert sync is not None
    return sync.skip_drafts


def test_skip_drafts_requires_all_ranks():
    assert _run_sync(True, True)
    assert not _run_sync(True, False)
    assert not _run_sync(False, True)
    assert not _run_sync(False, False)


def test_dispatch_dp1_returns_no_sync():
    # With a single rank there is no agreement to make; callers fall back to
    # their local allow_skip_drafts value.
    _, sync = dp_utils.dispatch_cg_and_sync_dp(
        cudagraph_manager=None,
        num_reqs=2,
        num_tokens=4,
        uniform_token_count=None,
        dp_size=1,
        dp_rank=0,
        need_eager=True,
        allow_skip_drafts=True,
    )
    assert sync is None


def _dbo_dispatch_worker(rank: int, port: int) -> None:
    world_size = 2
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    dp_group = GroupCoordinator(
        group_ranks=[list(range(world_size))],
        local_rank=0,
        torch_distributed_backend="gloo",
        use_device_communicator=False,
        group_name="dbo_dispatch_agreement_test",
    )
    parallel_config = ParallelConfig(enable_dbo=True)
    matching = [
        BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL, num_tokens=512, num_reqs=8, num_ubatches=2
        )
        for _ in range(world_size)
    ]
    different = [
        BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL, num_tokens=512, num_reqs=8, num_ubatches=2
        ),
        BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE, num_tokens=300, num_reqs=8, num_ubatches=2
        ),
    ]
    different_padding = [
        BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL, num_tokens=512, num_reqs=8, num_ubatches=2
        ),
        BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL, num_tokens=384, num_reqs=8, num_ubatches=2
        ),
    ]

    try:
        for descriptors, expected_mode, expected_tokens in (
            (matching, CUDAGraphMode.FULL, 512),
            (different, CUDAGraphMode.NONE, 300),
            (different_padding, CUDAGraphMode.NONE, 300),
        ):
            desc = dp_utils._sync_dbo_cudagraph_dispatch(
                descriptors[rank],
                fallback_num_tokens=300,
                num_reqs=8,
                num_active_loras=0,
                dp_size=world_size,
                dp_rank=rank,
                parallel_config=parallel_config,
                dp_group=dp_group,
            )
            assert desc.cg_mode == expected_mode
            assert desc.num_tokens == expected_tokens
            assert desc.num_ubatches == 2
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu_test
def test_dbo_cuda_graph_dispatch_agrees_across_real_dp_group():
    mp.spawn(_dbo_dispatch_worker, args=(get_open_port(),), nprocs=2, join=True)
