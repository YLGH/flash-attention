"""Sparse KV attention: mask softmax scores so each query only attends listed key indices.

Indices are stored as ``(batch, seqlen_q, topk)`` int32 with **sorted ascending** valid key
positions per row, padded with ``-1`` after the last valid index. Membership is tested in
the kernel via binary search (``O(log topk)`` per score), while K/V loads still follow the
standard dense seqlen_k loop (scores outside the set are masked to ``-inf``).

This matches the common "pass mask through softmax" pattern; it does **not** skip loading
unused K/V tiles (that would require a gather-based KV path).
"""

import cutlass
import cutlass.cute as cute
from cutlass import Int32

from flash_attn.cute import utils
from flash_attn.cute.block_sparsity import fast_sampling

# Fixed at compile time for binary-search iteration count; must match last-dim of index tensor.
SPARSE_KV_TOPK_MAX: cutlass.Constexpr[int] = 2048


@fast_sampling
@cute.jit
def cute_sparse_kv_topk_mask(
    batch: cute.TensorSSA,
    head: cute.TensorSSA,
    mask_row: cute.TensorSSA,
    kv_idx: cute.TensorSSA,
    seqlen_info,
    aux_tensors: list,
) -> cute.TensorSSA:
    """Return True if ``kv_idx`` is listed in the sorted top-k row for ``(batch, mask_row)``."""
    _ = head
    _ = seqlen_info
    ind = aux_tensors[0]
    b = batch[0]
    q = mask_row[0]
    key = utils.scalar_to_ssa(kv_idx[0], cutlass.Int32)
    neg1 = utils.scalar_to_ssa(-1, cutlass.Int32)

    lo = Int32(0)
    hi = Int32(SPARSE_KV_TOPK_MAX - 1)
    found = cutlass.Boolean(False)

    for _ in cutlass.range_constexpr(12):
        mid = (lo + hi) // Int32(2)
        val = utils.scalar_to_ssa(ind[b, q, mid], cutlass.Int32)
        is_neg1 = val == neg1
        lt = val < key
        gt = val > key
        eq = val == key
        found = found | eq
        neq_key = val != key
        move_hi = (is_neg1 | gt) & neq_key
        move_lo = (val != neg1) & lt & neq_key
        hi_1 = cute.where(
            move_hi,
            cute.full((1,), mid - Int32(1), cutlass.Int32),
            cute.full((1,), hi, cutlass.Int32),
        )
        lo_1 = cute.where(
            move_lo,
            cute.full((1,), mid + Int32(1), cutlass.Int32),
            cute.full((1,), lo, cutlass.Int32),
        )
        hi = utils.ssa_to_scalar(hi_1)
        lo = utils.ssa_to_scalar(lo_1)

    last = utils.scalar_to_ssa(ind[b, q, lo], cutlass.Int32)
    in_bounds = lo <= hi
    return found | (in_bounds & (last == key))
