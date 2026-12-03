"""Exact FP32 squared nearest-neighbor search for contiguous batched XYZ."""

import torch
import triton
import triton.language as tl


@triton.jit
def _take_closer(distance_a, index_a, distance_b, index_b):
    replace = (distance_b < distance_a) | ((distance_b == distance_a) & (index_b < index_a))
    return tl.where(replace, distance_b, distance_a), tl.where(replace, index_b, index_a)


@triton.jit
def _search(
    SOURCE,
    TARGET,
    PART_DISTANCE,
    PART_INDEX,
    N: tl.constexpr,
    M: tl.constexpr,
    GROUPS: tl.constexpr,
    Q: tl.constexpr,
    R: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    q_block, group, cloud = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    query_idx = q_block * Q + tl.arange(0, Q)
    source = SOURCE + (cloud * N + query_idx) * 3
    qx = tl.load(source, mask=query_idx < N, other=0.0)
    qy = tl.load(source + 1, mask=query_idx < N, other=0.0)
    qz = tl.load(source + 2, mask=query_idx < N, other=0.0)

    r_lanes = tl.arange(0, R)
    best_distance = tl.full((Q, R), float("inf"), tl.float32)
    best_index = tl.full((Q, R), M, tl.int32)
    group_start = group * GROUP_SIZE
    for start in range(group_start, tl.minimum(group_start + GROUP_SIZE, M), R):
        index = start + r_lanes
        target = TARGET + (cloud * M + index) * 3
        tx = tl.load(target, mask=index < M, other=0.0)
        ty = tl.load(target + 1, mask=index < M, other=0.0)
        tz = tl.load(target + 2, mask=index < M, other=0.0)
        dx = qx[:, None] - tx[None, :]
        dy = qy[:, None] - ty[None, :]
        dz = qz[:, None] - tz[None, :]
        distance = dx * dx + dy * dy + dz * dz
        distance = tl.where(index[None, :] < M, distance, float("inf"))
        # Candidate indices increase in each lane, so equal distances need no update.
        replace = distance < best_distance
        best_index = tl.where(replace, index[None, :], best_index)
        best_distance = tl.minimum(distance, best_distance)
    distance, index = tl.reduce((best_distance, best_index), axis=1, combine_fn=_take_closer)
    offset = (cloud * GROUPS + group) * N + query_idx
    tl.store(PART_DISTANCE + offset, distance, mask=query_idx < N)
    tl.store(PART_INDEX + offset, index, mask=query_idx < N)


@triton.jit
def _merge(
    PART_DISTANCE,
    PART_INDEX,
    OUT_DISTANCE,
    OUT_INDEX,
    N: tl.constexpr,
    M: tl.constexpr,
    GROUPS: tl.constexpr,
    Q: tl.constexpr,
    G: tl.constexpr,
):
    q_block, cloud = tl.program_id(0), tl.program_id(1)
    query_idx = q_block * Q + tl.arange(0, Q)
    group_idx = tl.arange(0, G)
    offset = (cloud * GROUPS + group_idx[:, None]) * N + query_idx[None, :]
    mask = (query_idx[None, :] < N) & (group_idx[:, None] < GROUPS)
    distance = tl.load(PART_DISTANCE + offset, mask=mask, other=float("inf"))
    index = tl.load(PART_INDEX + offset, mask=mask, other=M)
    distance, index = tl.reduce((distance, index), axis=0, combine_fn=_take_closer)
    tl.store(OUT_DISTANCE + cloud * N + query_idx, distance, mask=query_idx < N)
    tl.store(OUT_INDEX + cloud * N + query_idx, index, mask=query_idx < N)


def _nn(source, target, q, r, group_size, warps):
    batch, n, _ = source.shape
    m = target.shape[1]
    groups = triton.cdiv(m, group_size)
    output_distance = source.new_empty((batch, n))
    output_index = torch.empty((batch, n), device=source.device, dtype=torch.int32)
    if groups == 1:
        part_distance = output_distance
        part_index = output_index
    else:
        part_distance = source.new_empty((batch, groups, n))
        part_index = torch.empty((batch, groups, n), device=source.device, dtype=torch.int32)
    _search[(triton.cdiv(n, q), groups, batch)](
        source, target, part_distance, part_index, n, m, groups, q, r, group_size,
        num_warps=warps, enable_fp_fusion=False,
    )
    if groups > 1:
        _merge[(triton.cdiv(n, 32), batch)](
            part_distance, part_index, output_distance, output_index, n, m, groups, 32,
            triton.next_power_of_2(groups), num_warps=4,
        )
    return output_distance, output_index


@torch.no_grad()
def forward(a, b, *, config=(8, 128, 1024, 4)):
    """Return squared distances and first nearest indices for both directions."""
    if (
        a.ndim != 3
        or b.ndim != 3
        or a.shape[0] != b.shape[0]
        or a.shape[-1] != 3
        or b.shape[-1] != 3
        or not min(a.shape[0], a.shape[1], b.shape[1])
        or a.dtype != torch.float32
        or b.dtype != torch.float32
        or not a.is_cuda
        or a.device != b.device
    ):
        raise ValueError("Expected matching nonempty batched FP32 CUDA XYZ tensors")
    with torch.cuda.device(a.device):
        ac = a.contiguous()
        bc = b.contiguous()
        da, ia = _nn(ac, bc, *config)
        db, ib = _nn(bc, ac, *config)
    return da, db, ia, ib
