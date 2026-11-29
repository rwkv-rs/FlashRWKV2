# SPDX-License-Identifier: MIT
"""ChannelMix with one BF16 forward for training and packed inference."""

from __future__ import annotations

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

    packed = cu_seqlens is not None
    rows = x
    if cu_seqlens is None:
        if x.ndim != 3:
            raise ValueError("CMix training input must have shape [B,T,C]")
        batch, tokens, _ = x.shape
        cu_seqlens = torch.arange(batch + 1, device=x.device, dtype=torch.int32) * tokens
        rows = x.flatten(0, -2)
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

    packed = cu_seqlens is not None
    if packed:
        rows = x
    else:
        if x.ndim != 3:
            raise ValueError("CMix TokenShift without cu_seqlens requires x [B,T,C]")
        if not x.is_contiguous():
            raise ValueError("CMix TokenShift requires contiguous x")
        batch, length, channels = x.shape
        cu_seqlens = torch.arange(batch + 1, device=x.device, dtype=torch.int32) * length
        rows = x.view(batch * length, channels)
    (mixed,), final = tokenshift(rows, (x_k,), cu_seqlens, initial_shift, _check_cu=packed)
    mixed = mixed.view_as(x)
    return (mixed, final) if return_final_state else mixed


def pretrain_cmix_deepembed_rosa_epilogue_bf16(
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
    """Apply the RWKV-7S CMix training epilogue with BF16 rounding at each model boundary."""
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

    from .tilelang import deepembed_rosa_epilogue

    return deepembed_rosa_epilogue(routed_out, shared_out, *deep, *rosa, residual)


__all__ = [
    "infer_cmix_forward_varlen",
    "pretrain_cmix_bf16",
    "pretrain_cmix_deepembed_rosa_epilogue_bf16",
    "pretrain_cmix_tokenshift_bf16",
]
