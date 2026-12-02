# SPDX-License-Identifier: MIT
"""TMix PostNorm + six-way TokenShift for packed inference and training."""

from __future__ import annotations

import torch

from ..wkv7 import _validate_launch_max_seqlen, prepare_tmix_wkv7_recurrent_metadata


def infer_tmix_postnorm_tokenshift_forward_varlen(
    x: torch.Tensor,
    res: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    x_r: torch.Tensor,
    x_w: torch.Tensor,
    x_k: torch.Tensor,
    x_v: torch.Tensor,
    x_a: torch.Tensor,
    x_g: torch.Tensor,
    *,
    shift_state_pool: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state_indices: torch.Tensor,
    max_seqlen: int | None = None,
    eps: float = 1.0e-5,
    validated_metadata: object | None = None,
    save_normalized: torch.Tensor | None = None,
    spec_state_indices: torch.Tensor | None = None,
    prev_accepted_idx: torch.Tensor | None = None,
    seq_accepted_lens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Packed BF16 res/ln and 6-way TokenShift -> ``(res_out, r, w, k, v, a, g)``; updates ``shift_state_pool``."""
    if x.ndim != 2:
        raise ValueError("x must have packed shape [total_tokens,C]")
    total, mixed = _postnorm_tokenshift_varlen(
        x, res, weight, bias, (x_r, x_w, x_k, x_v, x_a, x_g),
        shift_state_pool, cu_seqlens, state_indices, max_seqlen, eps, validated_metadata,
        save_normalized=save_normalized,
        spec_state_indices=spec_state_indices, prev_accepted_idx=prev_accepted_idx, seq_accepted_lens=seq_accepted_lens,
    )
    return (total, *mixed)


def _postnorm_tokenshift_varlen(
    x, res, weight, bias, mixes, shift_state_pool, cu_seqlens, state_indices,
    max_seqlen, eps, validated_metadata, *, save_normalized=None, save_inputs=(),
    spec_state_indices=None, prev_accepted_idx=None, seq_accepted_lens=None,
):
    from ..._internal.state import gather_state, scatter_state
    from ...post_norm.tilelang import norm
    from .tilelang import _check_save_normalized, fused_post_norm_tokenshift, tokenshift

    if (
        shift_state_pool.ndim != 2
        or shift_state_pool.shape[1] != x.shape[1]
        or shift_state_pool.dtype != torch.bfloat16
        or not shift_state_pool.is_cuda
        or not shift_state_pool.is_contiguous()
        or shift_state_pool.device != x.device
    ):
        raise ValueError("shift_state_pool must be contiguous CUDA bfloat16 [slots,C]")
    _check_save_normalized(save_normalized, x, res, weight, bias, *mixes, shift_state_pool, *save_inputs)
    launch_max = _validate_launch_max_seqlen(max_seqlen)
    ticket = validated_metadata
    if ticket is None:
        ticket = prepare_tmix_wkv7_recurrent_metadata(
            cu_seqlens, state_indices, total_tokens=x.shape[0],
            state_pool_size=shift_state_pool.shape[0], max_seqlen=max_seqlen,
        )
    ticket._check_compatible(cu_seqlens, state_indices, x.shape[0], shift_state_pool.shape[0], launch_max)
    cu = ticket._query_start_loc_snapshot()
    indices, status = ticket._state_indices_snapshot(), ticket._base_status()
    plan = ticket._speculative_plan(spec_state_indices, prev_accepted_idx, seq_accepted_lens)
    if plan is not None:
        from .tilelang import speculative_tokenshift

        normalized, total = norm(x, weight, bias, eps, res, return_res=True)
        mixed = speculative_tokenshift(
            normalized, total, mixes, cu, shift_state_pool, plan, save_normalized=save_normalized,
            fill_inactive=ticket._is_graph(),
        )
        return total, mixed
    if ticket._max_seqlen() == 1 and x.shape[0] == indices.numel():
        return fused_post_norm_tokenshift(
            x, res, weight, bias, mixes, shift_state_pool, indices, status, eps, save_normalized=save_normalized,
        )
    normalized, total = norm(x, weight, bias, eps, res, return_res=True)
    initial = gather_state(shift_state_pool, indices, status)
    mixed, final = tokenshift(normalized, mixes, cu, initial, _status=status, _save_normalized=save_normalized)
    scatter_state(shift_state_pool, final, indices, status)
    return total, mixed


def pretrain_tmix_tokenshift_bf16(
    x: torch.Tensor,
    x_r: torch.Tensor,
    x_w: torch.Tensor,
    x_k: torch.Tensor,
    x_v: torch.Tensor,
    x_a: torch.Tensor,
    x_g: torch.Tensor,
    *,
    initial_shift: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    return_final_state: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Differentiable 6-way TokenShift on dense ``[B,T,C]`` or packed ``[N,C]`` rows."""
    from .tilelang import tokenshift

    packed = cu_seqlens is not None
    rows = x
    if cu_seqlens is None:
        if x.ndim != 3:
            raise ValueError("x must have shape [B,T,C]")
        batch, length, channels = x.shape
        cu_seqlens = torch.arange(batch + 1, device=x.device, dtype=torch.int32) * length
        rows = x.view(batch * length, channels)
    outputs, final = tokenshift(rows, (x_r, x_w, x_k, x_v, x_a, x_g), cu_seqlens, initial_shift, _check_cu=packed)
    mixed = tuple(output.view_as(x) for output in outputs)
    return (*mixed, final) if return_final_state else mixed


__all__ = ["infer_tmix_postnorm_tokenshift_forward_varlen", "pretrain_tmix_tokenshift_bf16"]
