# SPDX-License-Identifier: MIT
"""ChannelMix with one BF16 forward for training and packed inference."""

from __future__ import annotations

import math

import torch


def _check_projection(x, key_weight, value_weight, adapters):
    from .._internal.linear import check_adapter_parameters

    if x.ndim != 2 or x.numel() == 0:
        raise ValueError("CMix projection input must have nonempty shape [rows,C]")
    channels = x.shape[1]
    if (
        key_weight.ndim != 2
        or key_weight.shape[1] != channels
        or key_weight.shape[0] == 0
        or value_weight.shape != (channels, key_weight.shape[0])
    ):
        raise ValueError("CMix projection requires key_weight [F,C] and value_weight [C,F]")
    if any(t.dtype != torch.bfloat16 or t.device != x.device for t in (key_weight, value_weight)):
        raise ValueError("CMix weights must be bfloat16 and share x's device")
    return tuple(
        (a, b, check_adapter_parameters(a, b, scale, weight, x.device), use_nora)
        for weight, (a, b, scale, use_nora) in zip((key_weight, value_weight), adapters, strict=True)
    )


def _project(mixed, key_weight, value_weight, adapters):
    from .._internal.elementwise import activation
    from .._internal.linear import adapter_linear

    key_adapter, value_adapter = adapters
    features = adapter_linear(mixed, key_weight, *key_adapter, _validated=True)
    return adapter_linear(activation(features, "relu2"), value_weight, *value_adapter, _validated=True)


def infer_cmix_forward_varlen(
    x: torch.Tensor,
    res: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    x_k: torch.Tensor,
    key_weight: torch.Tensor,
    value_weight: torch.Tensor,
    *,
    shift_state_pool: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state_indices: torch.Tensor,
    max_seqlen: int | None = None,
    eps: float = 1.0e-5,
    validated_metadata: object | None = None,
    deterministic: bool = False,
    key_lora_a: torch.Tensor | None = None,
    key_lora_b: torch.Tensor | None = None,
    value_lora_a: torch.Tensor | None = None,
    value_lora_b: torch.Tensor | None = None,
    key_lora_scale: float = 1.0,
    value_lora_scale: float = 1.0,
    key_use_nora: bool = False,
    value_use_nora: bool = False,
    save_normalized: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed BF16 res/ln, TokenShift, ReLU², and FFN projections (updates ``shift_state_pool`` in place).

    ``value_weight`` uses runtime ``[F, C]`` layout (zero-copy transpose feeds the training kernel).
    """
    from ..tmix.tokenshift import _postnorm_tokenshift_varlen

    del deterministic
    value_weight = value_weight.t()
    adapters = _check_projection(
        x, key_weight, value_weight,
        adapters=(
            (key_lora_a, key_lora_b, key_lora_scale, key_use_nora),
            (value_lora_a, value_lora_b, value_lora_scale, value_use_nora),
        ),
    )
    residual, (mixed,) = _postnorm_tokenshift_varlen(
        x, res, weight, bias, (x_k,), shift_state_pool, cu_seqlens, state_indices,
        max_seqlen, eps, validated_metadata, save_normalized=save_normalized,
        save_inputs=(key_weight, value_weight, key_lora_a, key_lora_b, value_lora_a, value_lora_b),
    )
    return residual, _project(mixed, key_weight, value_weight, adapters)


def _tokenshift_rows(
    x: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    label: str,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    if cu_seqlens is not None:
        return x, cu_seqlens, True
    if x.ndim != 3:
        raise ValueError(f"{label} without cu_seqlens requires x [B,T,C]")
    if not x.is_contiguous():
        raise ValueError(f"{label} requires contiguous x")
    batch, length, channels = x.shape
    cu = torch.arange(batch + 1, device=x.device, dtype=torch.int32) * length
    return x.view(batch * length, channels), cu, False


def pretrain_cmix_bf16(
    x: torch.Tensor,
    x_k: torch.Tensor,
    key_weight: torch.Tensor,
    value_weight: torch.Tensor,
    *,
    initial_shift: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    return_final_state: bool = False,
    key_lora_a: torch.Tensor | None = None,
    key_lora_b: torch.Tensor | None = None,
    value_lora_a: torch.Tensor | None = None,
    value_lora_b: torch.Tensor | None = None,
    key_lora_scale: float = 1.0,
    value_lora_scale: float = 1.0,
    key_use_nora: bool = False,
    value_use_nora: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Differentiable BF16 ChannelMix on dense ``[B,T,C]`` or packed ``[N,C]`` rows (``value_weight: [C,F]``)."""
    from ..tmix.tokenshift.tilelang import tokenshift

    rows, cu_seqlens, packed = _tokenshift_rows(x, cu_seqlens, "CMix training")
    adapters = _check_projection(
        rows, key_weight, value_weight,
        adapters=(
            (key_lora_a, key_lora_b, key_lora_scale, key_use_nora),
            (value_lora_a, value_lora_b, value_lora_scale, value_use_nora),
        ),
    )
    (mixed,), final = tokenshift(rows, (x_k,), cu_seqlens, initial_shift, _check_cu=packed)
    output = _project(mixed, key_weight, value_weight, adapters).view_as(x)
    return (output, final) if return_final_state else output


def pretrain_cmix_tokenshift_bf16(
    x: torch.Tensor,
    x_k: torch.Tensor,
    *,
    initial_shift: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    return_final_state: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Differentiable one-way TokenShift on dense ``[B,T,C]`` or packed ``[N,C]`` rows."""
    from ..tmix.tokenshift.tilelang import tokenshift

    rows, cu_seqlens, packed = _tokenshift_rows(x, cu_seqlens, "CMix TokenShift")
    (mixed,), final = tokenshift(rows, (x_k,), cu_seqlens, initial_shift, _check_cu=packed)
    mixed = mixed.view_as(x)
    return (mixed, final) if return_final_state else mixed


def pretrain_cmix_deepembed_rosa_bf16(
    routed_out: torch.Tensor,
    shared_out: torch.Tensor | None = None,
    *,
    normed: torch.Tensor | None = None,
    input_ids: torch.Tensor | None = None,
    s_emb: torch.Tensor | None = None,
    s1: torch.Tensor | None = None,
    s2: torch.Tensor | None = None,
    s0: torch.Tensor | None = None,
    rosa_tokens: torch.Tensor | None = None,
    rosa_emb: torch.Tensor | None = None,
    rosa_proj: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply RWKV-7S DeepEmbed + ROSA (+ optional shared/residual) with BF16 rounding at each boundary."""
    shape = routed_out.shape
    if routed_out.ndim not in (2, 3) or shape[-1] == 0:
        raise ValueError("routed_out must have shape [B,T,C] or [N,C] with positive C")
    for tensor in (routed_out, shared_out, normed, residual):
        if tensor is not None and (tensor.shape != shape or not tensor.is_contiguous()):
            raise ValueError("CMix epilogue activations must be contiguous and match routed_out")
    for tensor in (routed_out, shared_out, normed, s_emb, s1, s2, s0, rosa_emb, rosa_proj, residual):
        if tensor is not None and (
            tensor.device != routed_out.device or not tensor.is_cuda or tensor.dtype != torch.bfloat16
        ):
            raise ValueError("CMix epilogue activations and parameters must share a CUDA device and be bfloat16")
    for ids in (input_ids, rosa_tokens):
        if ids is not None and (
            ids.shape != shape[:-1] or ids.device != routed_out.device or ids.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("CMix epilogue token IDs must be int32 or int64 and match the leading shape and device")

    channels = shape[-1]
    deep = (normed, input_ids, s_emb, s1, s2, s0)
    if any(t is not None for t in deep):
        if any(t is None for t in deep):
            raise ValueError("DeepEmbed requires normed, input_ids, s_emb, s1, s2, and s0 together")
        if s1.ndim != 2 or s1.shape[0] != channels or s1.shape[1] == 0:
            raise ValueError("DeepEmbed s1 must have shape [C,R] with positive R")
        rank = s1.shape[1]
        if (
            s2.shape != (rank, channels)
            or s0.shape != (channels,)
            or s_emb.shape[1:] not in ((rank * rank,), (rank, rank))
            or s_emb.shape[0] == 0
        ):
            raise ValueError("DeepEmbed requires s_emb [V,R*R] or [V,R,R], s2 [R,C], and s0 [C]")
    rosa = (rosa_tokens, rosa_emb, rosa_proj)
    if any(t is not None for t in rosa):
        if any(t is None for t in rosa):
            raise ValueError("ROSA requires rosa_tokens, rosa_emb, and rosa_proj together")
        if rosa_emb.ndim != 2 or rosa_emb.numel() == 0 or rosa_proj.shape != (channels, rosa_emb.shape[1]):
            raise ValueError("ROSA requires rosa_emb [V,D] and rosa_proj [C,D] with positive V and D")
    if shared_out is None and normed is None and rosa_tokens is None and residual is None:
        return routed_out.clone()

    from .tilelang import deepembed_rosa

    return deepembed_rosa(routed_out, shared_out, *deep, *rosa, residual)


def _check_moe_tensor(name, tensor, anchor, shape, dtypes=(torch.bfloat16,)):
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.shape != shape
        or tensor.dtype not in dtypes
        or not tensor.is_cuda
        or tensor.device != anchor.device
        or not tensor.is_contiguous()
    ):
        dtype_names = "/".join(str(dtype).removeprefix("torch.") for dtype in dtypes)
        raise ValueError(f"{name} must be contiguous CUDA {dtype_names} with shape {shape} on {anchor.device}")
    if tensor.dtype == torch.bfloat16 and shape[-1] % 2 == 0 and tensor.data_ptr() % 4:
        raise ValueError(f"{name} must be 4-byte aligned")


@torch.no_grad()
def infer_cmix_postnorm_tokenshift_forward_varlen(
    x: torch.Tensor,
    res: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    x_k: torch.Tensor,
    router_weight: torch.Tensor,
    top_k: int,
    *,
    shift_state_pool: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state_indices: torch.Tensor,
    e_score_correction_bias: torch.Tensor | None = None,
    routed_scaling_factor: float = 1.0,
    norm_topk_prob: bool = True,
    max_seqlen: int | None = None,
    eps: float = 1.0e-5,
    validated_metadata: object | None = None,
    save_normalized: torch.Tensor | None = None,
    quantize_fp8: bool = False,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor | None, torch.Tensor | None,
]:
    """Prepare packed RWKV-7S expert inputs, updating ``shift_state_pool`` in place.

    Returns the res sum, normalized rows, TokenShift rows, FP32 routing weights,
    int64 expert indices, and optional E4M3 rows with FP32 scales of shape ``[N,1]``.
    """
    from .._internal.state import gather_state, scatter_state
    from ..post_norm.tilelang import _check_inputs, norm
    from ..tmix.tokenshift.tilelang import _check_save_normalized, tokenshift
    from ..tmix.wkv7 import _validate_launch_max_seqlen, prepare_tmix_wkv7_recurrent_metadata
    from .tilelang import moe_prep_rows, moe_router

    if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.numel() == 0:
        raise ValueError("x must have nonempty packed shape [N,C]")
    if any(not isinstance(tensor, torch.Tensor) for tensor in (res, weight, bias)):
        raise ValueError("res, weight, and bias must be tensors")
    _check_inputs(x, weight, bias, res, eps)
    rows, channels = x.shape
    _check_moe_tensor("x_k", x_k, x, (channels,))
    if not isinstance(router_weight, torch.Tensor) or router_weight.ndim != 2:
        raise ValueError("router_weight must have shape [E,C]")
    experts = router_weight.shape[0]
    _check_moe_tensor("router_weight", router_weight, x, (experts, channels), (torch.float32, torch.bfloat16))
    if e_score_correction_bias is not None:
        _check_moe_tensor("e_score_correction_bias", e_score_correction_bias, x, (experts,), (torch.float32,))
    if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= experts:
        raise ValueError("top_k must be an integer in [1,E]")
    if not math.isfinite(routed_scaling_factor) or abs(routed_scaling_factor) > torch.finfo(torch.float32).max:
        raise ValueError("routed_scaling_factor must be a finite FP32 scalar")
    if not isinstance(norm_topk_prob, bool) or not isinstance(quantize_fp8, bool):
        raise ValueError("norm_topk_prob and quantize_fp8 must be bools")
    if not isinstance(shift_state_pool, torch.Tensor) or shift_state_pool.ndim != 2 or shift_state_pool.shape[0] == 0:
        raise ValueError("shift_state_pool must have nonempty shape [slots,C]")
    _check_moe_tensor("shift_state_pool", shift_state_pool, x, (shift_state_pool.shape[0], channels))
    if not isinstance(state_indices, torch.Tensor) or state_indices.ndim != 1 or state_indices.numel() == 0:
        raise ValueError("state_indices must have nonempty shape [B]")
    batch = state_indices.numel()
    _check_moe_tensor("state_indices", state_indices, x, (batch,), (torch.int32,))
    _check_moe_tensor("cu_seqlens", cu_seqlens, x, (batch + 1,), (torch.int32,))
    inputs = (x, res, weight, bias, x_k, router_weight, e_score_correction_bias, cu_seqlens, state_indices)
    pool_storage = shift_state_pool.untyped_storage().data_ptr()
    if any(t is not None and t.untyped_storage().data_ptr() == pool_storage for t in inputs):
        raise ValueError("shift_state_pool must use storage separate from the inputs")
    _check_save_normalized(save_normalized, *inputs, shift_state_pool)
    launch_max = _validate_launch_max_seqlen(max_seqlen)
    ticket = validated_metadata
    if ticket is None:
        ticket = prepare_tmix_wkv7_recurrent_metadata(
            cu_seqlens, state_indices, total_tokens=rows,
            state_pool_size=shift_state_pool.shape[0], max_seqlen=max_seqlen,
        )
    ticket._check_compatible(cu_seqlens, state_indices, rows, shift_state_pool.shape[0], launch_max)
    indices, status = ticket._state_indices_snapshot(), ticket._status()
    # A live ticket's status and snapshots are produced together on the current stream.
    if ticket._max_seqlen() == 1 and rows == indices.numel():
        res_out, normed, flat, flat_fp8, flat_scale = moe_prep_rows(
            x, res, weight, bias, x_k, shift_state_pool, indices, status, float(eps),
            save_normalized, quantize_fp8, decode=True,
        )
    else:
        live = ticket._is_graph()
        if live:
            res_out, normed, _, _, _ = moe_prep_rows(
                x, res, weight, bias, x_k, shift_state_pool, indices, status, float(eps),
                None, False, decode=False,
            )
        else:
            normed, res_out = norm(x, weight, bias, eps, res, return_res=True)
        initial = gather_state(shift_state_pool, indices, status)
        (flat,), final = tokenshift(
            normed, (x_k,), ticket._query_start_loc_snapshot(), initial,
            _status=status, _save_normalized=save_normalized, _fill_inactive=live,
        )
        flat_fp8 = flat_scale = None
        if quantize_fp8:
            from .._internal.fp8 import quantize_rows

            (flat_fp8, flat_scale), = quantize_rows(flat, status=status if live else None)
        scatter_state(shift_state_pool, final, indices, status)
    topk_weights, topk_indices = moe_router(
        flat, router_weight, e_score_correction_bias, top_k, float(routed_scaling_factor),
        norm_topk_prob, status,
    )
    return res_out, normed, flat, topk_weights, topk_indices, flat_fp8, flat_scale


@torch.no_grad()
def infer_cmix_deepembed_rosa_forward_varlen(
    routed_out: torch.Tensor,
    shared_out: torch.Tensor | None = None,
    *,
    normed: torch.Tensor | None = None,
    input_ids: torch.Tensor | None = None,
    s_emb: torch.Tensor | None = None,
    s1: torch.Tensor | None = None,
    s2: torch.Tensor | None = None,
    s0: torch.Tensor | None = None,
    rosa_tokens: torch.Tensor | None = None,
    rosa_emb: torch.Tensor | None = None,
    rosa_proj: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply the packed RWKV-7S MoE output epilogue at the model's BF16 boundaries."""
    from .tilelang import moe_epilogue

    if not isinstance(routed_out, torch.Tensor) or routed_out.ndim != 2 or routed_out.numel() == 0:
        raise ValueError("routed_out must have nonempty packed shape [N,C]")
    rows, channels = routed_out.shape
    _check_moe_tensor("routed_out", routed_out, routed_out, (rows, channels))
    for name, tensor in (("shared_out", shared_out), ("residual", residual)):
        if tensor is not None:
            _check_moe_tensor(name, tensor, routed_out, (rows, channels))
    deepembed = (normed, input_ids, s_emb, s1, s2, s0)
    rosa = (rosa_tokens, rosa_emb, rosa_proj)
    if any(t is not None for t in deepembed):
        if not all(isinstance(t, torch.Tensor) for t in deepembed):
            raise ValueError("DeepEmbed requires normed, input_ids, s_emb, s1, s2, and s0 together")
        if s1.ndim != 2 or s1.shape[1] == 0:
            raise ValueError("s1 must have shape [C,R] with R > 0")
        rank = s1.shape[1]
        if s_emb.ndim not in (2, 3) or s_emb.shape[0] == 0:
            raise ValueError("s_emb must have shape [V,R*R] or [V,R,R] with V > 0")
        emb_shape = (s_emb.shape[0], rank * rank) if s_emb.ndim == 2 else (s_emb.shape[0], rank, rank)
        _check_moe_tensor("normed", normed, routed_out, (rows, channels))
        _check_moe_tensor("input_ids", input_ids, routed_out, (rows,), (torch.int32, torch.int64))
        _check_moe_tensor("s_emb", s_emb, routed_out, emb_shape)
        _check_moe_tensor("s1", s1, routed_out, (channels, rank))
        _check_moe_tensor("s2", s2, routed_out, (rank, channels))
        _check_moe_tensor("s0", s0, routed_out, (channels,))
        deepembed = (normed, input_ids, s_emb.view(-1, rank, rank), s1, s2, s0)
    if any(t is not None for t in rosa):
        if not all(isinstance(t, torch.Tensor) for t in rosa):
            raise ValueError("ROSA requires rosa_tokens, rosa_emb, and rosa_proj together")
        if rosa_emb.ndim != 2 or rosa_emb.numel() == 0:
            raise ValueError("rosa_emb must have nonempty shape [V_rosa,D_rosa]")
        _check_moe_tensor("rosa_tokens", rosa_tokens, routed_out, (rows,), (torch.int32, torch.int64))
        _check_moe_tensor("rosa_emb", rosa_emb, routed_out, rosa_emb.shape)
        _check_moe_tensor("rosa_proj", rosa_proj, routed_out, (channels, rosa_emb.shape[1]))
    if shared_out is None and normed is None and rosa_tokens is None and residual is None:
        return routed_out.clone()
    return moe_epilogue(routed_out, shared_out, deepembed, rosa, residual)


__all__ = [
    "infer_cmix_deepembed_rosa_forward_varlen",
    "infer_cmix_forward_varlen",
    "infer_cmix_postnorm_tokenshift_forward_varlen",
    "pretrain_cmix_bf16",
    "pretrain_cmix_deepembed_rosa_bf16",
    "pretrain_cmix_tokenshift_bf16",
]
