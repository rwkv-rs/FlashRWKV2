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


def _project(mixed, key_weight, value_weight, adapters, *, shared_ffn=False):
    from .._internal.elementwise import activation
    from .._internal.linear import _linear, adapter_linear

    def project(x, weight, adapter):
        if shared_ffn:
            return _linear(x, weight, shared_ffn=True)
        return adapter_linear(x, weight, *adapter, _validated=True)

    key_adapter, value_adapter = adapters
    features = project(mixed, key_weight, key_adapter)
    return project(activation(features, "relu2"), value_weight, value_adapter)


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
    spec_state_indices: torch.Tensor | None = None,
    prev_accepted_idx: torch.Tensor | None = None,
    seq_accepted_lens: torch.Tensor | None = None,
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
        spec_state_indices=spec_state_indices, prev_accepted_idx=prev_accepted_idx, seq_accepted_lens=seq_accepted_lens,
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


def pretrain_cmix_shared_experts_bf16(
    mixed: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
) -> torch.Tensor:
    """Apply the differentiable shared FFN to already shifted BF16 rows ``[N,C]``."""
    if not mixed.is_cuda or mixed.dtype != torch.bfloat16:
        raise ValueError("CMix shared experts require CUDA bfloat16 mixed input")
    adapters = _check_projection(mixed, up_weight, down_weight, adapters=((None, None, 1.0, False),) * 2)
    return _project(mixed, up_weight, down_weight, adapters, shared_ffn=up_weight.shape == (2048, 4096))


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
    """Apply DeepEmbed and ROSA. FP32 routes stay wide through the residual addition."""
    shape = routed_out.shape
    if routed_out.ndim not in (2, 3) or shape[-1] == 0:
        raise ValueError("routed_out must have shape [B,T,C] or [N,C] with positive C")
    for tensor in (routed_out, shared_out, normed, residual):
        if tensor is not None and (tensor.shape != shape or not tensor.is_contiguous()):
            raise ValueError("CMix epilogue activations must be contiguous and match routed_out")
    if not routed_out.is_cuda or routed_out.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("routed_out must be CUDA bfloat16 or float32")
    if residual is not None and (
        residual.device != routed_out.device or residual.dtype not in (torch.bfloat16, routed_out.dtype)
    ):
        raise ValueError("residual must use BF16 or the routed dtype on the same device")
    for tensor in (shared_out, normed, s_emb, s1, s2, s0, rosa_emb, rosa_proj):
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
        return routed_out.to(torch.bfloat16, copy=True)

    from .tilelang import deepembed_rosa

    return deepembed_rosa(routed_out, shared_out, *deep, *rosa, residual)


def _check_moe_tensor(name, tensor, anchor, shape, dtypes=(torch.bfloat16,), *, check_alignment=True):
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
    if check_alignment and tensor.dtype == torch.bfloat16 and shape[-1] % 2 == 0 and tensor.data_ptr() % 4:
        raise ValueError(f"{name} must be 4-byte aligned")


def _check_routed_lora(x, a, b, sorted_slots, block_expert, num_post_pad, block_size, top_k, scaling, relu_squared):
    if not isinstance(block_size, int) or block_size not in (16, 32, 64, 128):
        raise ValueError("block_size must be 16, 32, 64 or 128")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if not isinstance(scaling, (float, int)) or not math.isfinite(scaling) or abs(scaling) > torch.finfo(torch.float32).max:
        raise ValueError("scaling must be a finite FP32 scalar")
    if not isinstance(relu_squared, bool):
        raise ValueError("relu_squared must be a bool")
    if x.ndim != 2 or a.ndim != 3 or a.numel() == 0 or not isinstance(b, torch.Tensor) or b.ndim != 3 or b.shape[1] == 0:
        raise ValueError("routed LoRA requires x [T,K], a [E,R,K] and b [E,N,R] with positive E,R,K,N")
    rows, channels = x.shape
    experts, rank, _ = a.shape
    slots, outputs = rows * top_k, b.shape[1]
    capacity = sorted_slots.numel()
    if capacity < slots:
        raise ValueError("sorted_slots capacity must cover T*top_k slots")
    _check_moe_tensor("x", x, x, (rows, channels), check_alignment=False)
    _check_moe_tensor("a", a, x, (experts, rank, channels), check_alignment=False)
    _check_moe_tensor("b", b, x, (experts, outputs, rank), check_alignment=False)
    _check_moe_tensor("sorted_slots", sorted_slots, x, (capacity,), (torch.int32,))
    _check_moe_tensor("block_expert", block_expert, x, ((capacity + block_size - 1) // block_size,), (torch.int32,))
    _check_moe_tensor("num_post_pad", num_post_pad, x, (1,), (torch.int32,))
    return slots, outputs


@torch.no_grad()
def infer_cmix_routed_lora_bf16(
    x: torch.Tensor,
    base: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    sorted_slots: torch.Tensor,
    block_expert: torch.Tensor,
    num_post_pad: torch.Tensor,
    *,
    block_size: int,
    top_k: int,
    scaling: float,
    relu_squared: bool,
    fp32_output: bool = False,
) -> torch.Tensor:
    """Add routed BF16 LoRA to scaled FP32 expert outputs in original slot order.

    FlashInfer's padded permutation groups slots by expert. Each slot selects
    x[slot // top_k]. With fp32_output, ReLU² consumes the unrounded sum.
    """
    from .tilelang import routed_lora

    slots, outputs = _check_routed_lora(
        x, a, b, sorted_slots, block_expert, num_post_pad, block_size, top_k, scaling, relu_squared,
    )
    _check_moe_tensor("base", base, x, (slots, outputs), (torch.float32,))
    if not slots:
        return x.new_empty((0, outputs), dtype=torch.float32 if fp32_output else x.dtype)
    return routed_lora(
        x, base, a, b, sorted_slots, block_expert, num_post_pad, block_size, top_k, float(scaling), relu_squared,
        fp32_output=fp32_output,
    )


def cmix_grouped_nvfp4_layout(
    ids: torch.Tensor,
    indptr: torch.Tensor | int,
    order: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Use sorted IDs with offsets for training or unsorted IDs and the expert count for inference."""
    from .tilelang import _id_dtype, _nvfp4_decode_layout, _nvfp4_layout

    if isinstance(indptr, int):
        experts = indptr
        if 0 < ids.numel() <= 256 and experts <= 256:
            capacity = min(ids.numel() * 16, (ids.numel() + experts * 15) // 16 * 16)
            slots = ids.new_empty(capacity, dtype=torch.int32)
            groups = slots.new_empty(capacity // 16)
            padded, rows, scales = _nvfp4_decode_layout(_id_dtype(ids), experts)(ids, slots, groups)
            return padded, rows, scales, slots, groups
        ids, order = ids.sort()
        indptr = torch.searchsorted(
            ids,
            torch.arange(experts + 1, device=ids.device, dtype=ids.dtype),
            out_int32=True,
        )

    if not ids.numel():
        return (indptr,) + (indptr[:0],) * 4
    experts = indptr.numel() - 1
    block = 16
    counts = (indptr.diff() + block - 1) & -block
    padded = torch.cat((indptr[:1], counts.cumsum(0, dtype=torch.int32)))
    capacity = min(ids.numel() * block, (ids.numel() + experts * (block - 1)) // block * block)
    slots = indptr.new_full((capacity,), ids.numel())
    groups = indptr.new_empty(capacity // block)
    rows, scales = _nvfp4_layout(_id_dtype(ids), order is not None, block)(
        ids,
        indptr,
        padded,
        order if order is not None else ids.new_empty(0, dtype=torch.int64),
        slots,
        groups,
    )
    return padded, rows, scales, slots, groups


def _nvfp4_quantize(x: torch.Tensor):
    import flashinfer

    q, sf, token_scale = flashinfer.nvfp4_quantize(
        x.bfloat16().contiguous(),
        1.0 / (448 * 6),
        sfLayout=flashinfer.SfLayout.layout_linear,
        per_token_activation=True,
        backend="cuda",
    )
    return q.view(torch.uint8).reshape(x.size(0), -1), sf.view(torch.uint8).reshape(x.size(0), -1), token_scale.view(-1)


def cmix_grouped_nvfp4_mm(
    x: torch.Tensor,
    weight: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    padded: torch.Tensor,
    rows: torch.Tensor,
    sf_rows: torch.Tensor,
    slots: torch.Tensor,
    groups: torch.Tensor,
    *,
    top_k: int = 1,
    out_dtype: torch.dtype = torch.float32,
    adapter: torch.Tensor | None = None,
    up_lora: tuple[torch.Tensor | None, torch.Tensor | None, float] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Use the same packed per-token NVFP4 GEMM for the up projection and dgrad."""
    from flashinfer.gemm import group_gemm_nvfp4_nt_groupwise

    from .tilelang import _nvfp4_up, _pack_nvfp4_rows, _split_lora_change, _unpack_nvfp4_rows

    rank = up_lora[1].size(2) if up_lora is not None and up_lora[1] is not None else 0

    def activate(out, scales=None):
        if up_lora is None:
            return out
        h, b, scaling = up_lora
        return cmix_routed_lora_expand(
            h, b, out, slots, groups, padded[-1:], block_size=16, scaling=scaling,
            relu_squared=True, split_output=True, token_scale=scales, top_k=top_k,
        )

    w, w_sf, w_alpha = weight
    if not x.size(0):
        return activate(x.new_empty((0, w.size(1)), dtype=out_dtype))
    q, sf, token_scale = _nvfp4_quantize(x)
    # Avoid a padded grouped GEMM when most experts have at most one
    # 16-row tile. Stage contiguous weights only for multi-tile batches.
    e, n, k = w.size(0), w.size(1), x.size(1)
    staged = rank > 0 and 16 < rows.numel() <= e * 16 and k % 512 == 0
    if (rows.numel() <= 16 or staged) and out_dtype == torch.float32 and adapter is None:
        if staged:
            h, b, scaling = up_lora
        else:
            h = x.new_empty((rows.numel(), 0), dtype=torch.float32)
            b, scaling = h.new_empty((e, n, 0)), 1.0
        out, frozen, change = _nvfp4_up(k, n, top_k, b.size(2))(
            q,
            sf,
            token_scale,
            w,
            w_sf.view(e, n // 128, k // 64, 32, 16),
            w_alpha,
            slots,
            groups,
            padded[-1:],
            h,
            b,
            float(scaling),
        )
        if staged:
            return out, (frozen, *_split_lora_change(n)(change))
        return activate(out)
    capacity = slots.numel()
    sf_capacity = (capacity + 127 * w.size(0) + 127) & -128
    a = q.new_empty((capacity, q.size(1)))
    a_sf = sf.new_empty((sf_capacity, sf.size(1)))
    _pack_nvfp4_rows(sf.size(1), top_k)(q, sf, rows, sf_rows, a, a_sf.view(-1))
    out = group_gemm_nvfp4_nt_groupwise(
        a,
        w,
        a_sf,
        w_sf,
        padded,
        alpha=w_alpha,
        tile_m=128,
        tile_n=32 if rows.numel() < w.size(0) else 128,
        tile_k=128,
        swap_ab=True,
        out_dtype=torch.bfloat16,
    )
    # Consume padded CUTLASS rows in the LoRA epilogue. This avoids an FP32
    # intermediate and a second scatter over all routed rows.
    if rank:
        return activate(out, token_scale)
    dtype = "bfloat16" if out_dtype == torch.bfloat16 else "float32"
    unpack = _unpack_nvfp4_rows(w.size(1), top_k, dtype, adapter is not None)
    out = unpack(
        out, token_scale, rows, adapter if adapter is not None else x.new_empty((0, w.size(1)), dtype=torch.float32)
    )
    return activate(out)


def cmix_routed_lora_h(x, a, slots, expert, count, *, block_size: int, top_k: int):
    """Project the routed inputs into FP32 rank space in original slot order."""
    from .tilelang import _routed_lora_h

    h = x.new_empty((x.size(0) * top_k, a.size(1)), dtype=torch.float32)
    if h.numel():
        _routed_lora_h(x.size(1), a.size(1), block_size, top_k, x.dtype == torch.float32)(
            x,
            a,
            slots,
            expert,
            count,
            h,
        )
    return h


def cmix_routed_lora_expand(
    h, b, base, slots, expert, count, *, block_size: int, scaling: float, relu_squared: bool,
    split_output: bool = False, token_scale: torch.Tensor | None = None, top_k: int = 1,
):
    """Expand FP32 ranks and optionally emit the frozen activation and its change for the down projection."""
    from .tilelang import _routed_lora_expand, _split_lora_change

    rows = h.size(0) if token_scale is not None else base.size(0)
    width = base.size(1)
    if b is None or not b.size(2) or not rows:
        y = base.relu().square() if relu_squared else base
        if not split_output:
            return y
        return y, (y.detach(), y.new_zeros((2, rows, width), dtype=torch.float16), y.new_ones(rows))

    # For packed prefill the entire intermediate row fits in a CTA. Reduce
    # its scale before scattering to avoid rereading the FP32 activation.
    k = top_k if token_scale is not None else 0
    fuse = bool(k and split_output and width <= 512 and rows >= b.size(0))
    y = h.new_empty((rows, width))
    size = rows if split_output else 0
    frozen = h.new_empty((size, width), dtype=torch.bfloat16 if fuse else torch.float32)
    change = h.new_empty((2 if fuse else 1, size, width), dtype=torch.float16 if fuse else torch.float32)
    rescale = h.new_empty(rows if fuse else 0)
    scales = token_scale if k else h.new_empty(0)
    _routed_lora_expand(width, h.size(1), block_size, relu_squared, split_output, k, fuse)(
        h, b, base, scales, slots, expert, count, float(scaling), y, frozen, change, rescale
    )
    if not split_output:
        return y
    if not fuse:
        change, rescale = _split_lora_change(width)(change[0])
    return y, (frozen, change, rescale)


def cmix_grouped_lora_down(
    parts: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    weight: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor],
    slots: torch.Tensor,
    groups: torch.Tensor,
    count: torch.Tensor,
    block_size: int,
    h: torch.Tensor | None,
    b: torch.Tensor | None,
    scaling: float,
) -> torch.Tensor:
    """Reuse each packed NVFP4 or FP8 tile for the frozen activation and its change."""
    from .tilelang import _fp8_lora_down, _nvfp4_lora_down

    w, sf, alpha = weight
    frozen, split, rescale = parts
    if not frozen.size(0):
        return frozen.new_empty((0, w.size(1)), dtype=torch.float32)
    e, n, k = w.size(0), w.size(1), frozen.size(1)
    if b is None:
        h = frozen.new_empty((frozen.size(0), 0), dtype=torch.float32)
        b = h.new_empty((e, n, 0))
    if sf is None:
        return _fp8_lora_down(k, n, b.size(2), block_size)(
            frozen, split, rescale, w, alpha.view(-1), slots, groups, count, h, b, float(scaling)
        )
    q, scales, token_scale = _nvfp4_quantize(frozen)
    return _nvfp4_lora_down(k, n, b.size(2))(
        q,
        scales,
        token_scale,
        w,
        sf.view(torch.float8_e4m3fn).view(e, n // 128, k // 64, 32, 16),
        alpha,
        slots,
        groups,
        count,
        split[0],
        split[1],
        rescale,
        h,
        b,
        float(scaling),
    )


@torch.no_grad()
def infer_cmix_routed_lora_nvfp4(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_global_scale: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    sorted_slots: torch.Tensor,
    block_expert: torch.Tensor,
    num_post_pad: torch.Tensor,
    *,
    block_size: int,
    top_k: int,
    scaling: float,
    relu_squared: bool,
    fp32_output: bool = False,
    x_low: torch.Tensor | None = None,
    split_output: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Project the high and optional low BF16 parts with one NVFP4 weight load.

    x_low corrects only the frozen base. LoRA uses x for its BF16 A projection.
    fp32_output retains the sum through ReLU² or the subsequent route reduction.
    split_output writes ReLU² directly as a pair of BF16 tensors for the next projection.
    """
    from .tilelang import routed_lora

    slots, outputs = _check_routed_lora(
        x, a, b, sorted_slots, block_expert, num_post_pad, block_size, top_k, scaling, relu_squared,
    )
    if split_output and (not relu_squared or fp32_output):
        raise ValueError("split_output requires relu_squared=True and fp32_output=False")
    if x_low is not None:
        _check_moe_tensor("x_low", x_low, x, x.shape, check_alignment=False)
    experts, _, channels = a.shape
    if block_size not in (16, 32) or outputs % 64 or channels % 64:
        raise ValueError("NVFP4 requires block_size 16 or 32 and N and K divisible by 64")
    _check_moe_tensor("weight", weight, x, (experts, outputs, channels // 2), (torch.uint8,))
    scale_shape = (experts, (outputs + 127) // 128, channels // 64, 32, 16)
    _check_moe_tensor("weight_scale", weight_scale, x, scale_shape, (torch.float8_e4m3fn,))
    _check_moe_tensor("weight_global_scale", weight_global_scale, x, (experts,), (torch.float32,))
    if not slots:
        empty = x.new_empty((0, outputs), dtype=torch.float32 if fp32_output else x.dtype)
        return (empty, torch.empty_like(empty)) if split_output else empty
    return routed_lora(
        x, weight, a, b, sorted_slots, block_expert, num_post_pad, block_size, top_k, float(scaling), relu_squared,
        weight_scale, weight_global_scale, fp32_output=fp32_output, x_low=x_low, split_output=split_output,
    )


def _check_router(x, weight, bias, top_k, routed_scale, normalize, *, training):
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise ValueError("router_weight must have shape [E,C]")
    experts = weight.shape[0]
    dtypes = (torch.float32,) if training else (torch.float32, torch.bfloat16)
    _check_moe_tensor("router_weight", weight, x, (experts, x.shape[1]), dtypes)
    if bias is not None:
        _check_moe_tensor("e_score_correction_bias", bias, x, (experts,), (torch.float32,))
    if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= experts:
        raise ValueError("top_k must be an integer in [1,E]")
    if not math.isfinite(routed_scale) or abs(routed_scale) > torch.finfo(torch.float32).max:
        raise ValueError("routed_scale must be a finite FP32 scalar")
    if not isinstance(normalize, bool):
        raise ValueError("normalize must be a bool")


def pretrain_cmix_router_bf16(
    flat: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    top_k: int,
    routed_scale: float,
    normalize: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Route mixed BF16 rows, returning FP32 logits and gate weights plus int64 expert IDs.

    The FP32 correction bias affects selection only. Both floating outputs
    propagate gradients to the input and the FP32 router weight.
    """
    from .tilelang import router

    if (
        not isinstance(flat, torch.Tensor) or flat.ndim != 2 or flat.numel() == 0
        or flat.dtype != torch.bfloat16 or not flat.is_cuda or not flat.is_contiguous()
    ):
        raise ValueError("flat must be contiguous CUDA BF16 with nonempty shape [N,C]")
    _check_router(flat, weight, bias, top_k, routed_scale, normalize, training=True)
    return router(flat, weight, bias, top_k, float(routed_scale), normalize)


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
    spec_state_indices: torch.Tensor | None = None,
    prev_accepted_idx: torch.Tensor | None = None,
    seq_accepted_lens: torch.Tensor | None = None,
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
    _check_router(x, router_weight, e_score_correction_bias, top_k, routed_scaling_factor, norm_topk_prob, training=False)
    if not isinstance(quantize_fp8, bool):
        raise ValueError("quantize_fp8 must be a bool")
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
    indices, status = ticket._state_indices_snapshot(), ticket._base_status()
    plan = ticket._speculative_plan(spec_state_indices, prev_accepted_idx, seq_accepted_lens)
    if plan is not None:
        status = plan.status
    # A live ticket's status and snapshots are produced together on the current stream.
    if plan is None and ticket._max_seqlen() == 1 and rows == indices.numel():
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
        cu = ticket._query_start_loc_snapshot()
        if plan is None:
            initial = gather_state(shift_state_pool, indices, status)
            (flat,), final = tokenshift(
                normed, (x_k,), cu, initial, _status=status,
                _save_normalized=save_normalized, _fill_inactive=live,
            )
        else:
            from ..tmix.tokenshift.tilelang import speculative_tokenshift

            (flat,) = speculative_tokenshift(
                normed, res_out, (x_k,), cu, shift_state_pool, plan,
                save_normalized=save_normalized, fill_inactive=live,
            )
        flat_fp8 = flat_scale = None
        if quantize_fp8:
            from .._internal.fp8 import quantize_rows

            (flat_fp8, flat_scale), = quantize_rows(flat, status=status if live else None)
        if plan is None:
            scatter_state(shift_state_pool, final, indices, status)
    _, topk_weights, topk_indices, _ = moe_router(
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
    from .tilelang import deepembed_rosa

    if not isinstance(routed_out, torch.Tensor) or routed_out.ndim != 2 or routed_out.numel() == 0:
        raise ValueError("routed_out must have nonempty packed shape [N,C]")
    rows, channels = routed_out.shape
    _check_moe_tensor("routed_out", routed_out, routed_out, (rows, channels), (torch.bfloat16, torch.float32))
    for name, tensor in (("shared_out", shared_out), ("residual", residual)):
        if tensor is not None:
            dtypes = (torch.bfloat16, torch.float32) if name == "residual" and routed_out.dtype == torch.float32 else (torch.bfloat16,)
            _check_moe_tensor(name, tensor, routed_out, (rows, channels), dtypes)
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
    if any(t is not None for t in rosa):
        if not all(isinstance(t, torch.Tensor) for t in rosa):
            raise ValueError("ROSA requires rosa_tokens, rosa_emb, and rosa_proj together")
        if rosa_emb.ndim != 2 or rosa_emb.numel() == 0:
            raise ValueError("rosa_emb must have nonempty shape [V_rosa,D_rosa]")
        _check_moe_tensor("rosa_tokens", rosa_tokens, routed_out, (rows,), (torch.int32, torch.int64))
        _check_moe_tensor("rosa_emb", rosa_emb, routed_out, rosa_emb.shape)
        _check_moe_tensor("rosa_proj", rosa_proj, routed_out, (channels, rosa_emb.shape[1]))
    if shared_out is None and normed is None and rosa_tokens is None and residual is None:
        return routed_out.to(torch.bfloat16, copy=True)
    return deepembed_rosa(routed_out, shared_out, *deepembed, *rosa, residual)


class _CmixRosaState:
    """GPU-resident token history and committed length for each ROSA slot."""

    def __init__(self, max_slots, max_seqlen, device):
        self.tokens = torch.empty((max_slots, max_seqlen), dtype=torch.int32, device=device)
        self.lengths = torch.zeros(max_slots, dtype=torch.int32, device=device)

    @property
    def memory_layout(self) -> dict[str, int]:
        slots = self.lengths.numel()
        size = (self.tokens.nbytes + self.lengths.nbytes) // slots
        return {
            "base_bytes_per_slot": size,
            "private_bytes_per_slot": 0,
            "bytes_per_slot": size,
            "fixed_workspace_nbytes": 0,
            "total_nbytes": size * slots,
        }

    def _check_indices(self, name, indices):
        from .._internal.state import check_state_index_tensor

        if not isinstance(indices, torch.Tensor) or indices.ndim != 1:
            raise ValueError(f"{name} must have shape [K]")
        check_state_index_tensor(name, indices, (indices.numel(),), self.tokens.device)

    def reset_slots_(self, indices: torch.Tensor) -> _CmixRosaState:
        from .._internal.state import check_cuda_condition

        self._check_indices("indices", indices)
        valid = (indices >= 0) & (indices < self.lengths.numel())
        check_cuda_condition(valid.all(), "indices must be within the ROSA state pool")
        self.lengths.index_fill_(0, indices.clamp(0, self.lengths.numel() - 1).long(), 0)
        return self

    def copy_slots_(
        self, source: _CmixRosaState, source_indices: torch.Tensor, destination_indices: torch.Tensor,
        *, validated_metadata: object | None = None,
    ) -> _CmixRosaState:
        """Copy committed prefixes, including overlapping slot permutations."""
        from .._internal.state import checked_status, gather_state
        from .tilelang import _rosa_copy

        if self.tokens.device != source.tokens.device or self.tokens.shape[1] != source.tokens.shape[1]:
            raise ValueError("ROSA state pools must share the device and sequence capacity")
        source._check_indices("source_indices", source_indices)
        self._check_indices("destination_indices", destination_indices)
        batch = source_indices.numel()
        if destination_indices.numel() != batch:
            raise ValueError("source and destination indices must contain the same number of slots")
        if validated_metadata is None:
            active = torch.ones(batch, dtype=torch.bool, device=self.tokens.device)
            status = source_indices.new_zeros(3)
            status[2].fill_(batch)
        else:
            status = validated_metadata._status()
            if status.device != self.tokens.device or validated_metadata._state_indices_snapshot().numel() != batch:
                raise ValueError("slot indices must match the metadata sequence capacity and device")
            rows = torch.arange(batch, device=self.tokens.device)
            active = (status[0] == 0) & (rows < status[2])
        if not batch:
            return self
        dst_slots = self.lengths.numel()
        ordered = torch.where(active, destination_indices, dst_slots).sort().values
        valid = (
            (~active | ((source_indices >= 0) & (source_indices < source.lengths.numel())
                        & (destination_indices >= 0) & (destination_indices < dst_slots))).all()
            & ((ordered[1:] == dst_slots) | (ordered[1:] != ordered[:-1])).all()
        )
        live = validated_metadata is not None and validated_metadata._is_graph()
        status = checked_status(status, valid, "active ROSA slots must be in range with unique destinations", live=live)
        lengths = source.lengths[source_indices.clamp(0, source.lengths.numel() - 1).long()]
        tokens = source.tokens
        if tokens is self.tokens:
            tokens = gather_state(tokens, source_indices, status)
            source_indices = torch.arange(batch, dtype=torch.int32, device=tokens.device)
        _rosa_copy()(tokens, self.tokens, self.lengths, source_indices, destination_indices, lengths, status)
        return self

    def advance_slots_(
        self, indices: torch.Tensor, delta_lengths: torch.Tensor, *,
        num_active_sequences: torch.Tensor | None = None,
    ) -> _CmixRosaState:
        """Commit a staged suffix or rewind lengths without moving token history."""
        from .._internal.state import check_state_index_tensor, checked_status, scatter_state

        self._check_indices("indices", indices)
        batch, device = indices.numel(), self.tokens.device
        check_state_index_tensor("delta_lengths", delta_lengths, (batch,), device)
        if num_active_sequences is not None:
            if not isinstance(num_active_sequences, torch.Tensor) or num_active_sequences.numel() != 1:
                raise ValueError("num_active_sequences must be a one-element CUDA int32 tensor")
            check_state_index_tensor("num_active_sequences", num_active_sequences, num_active_sequences.shape, device)
        if not batch:
            return self
        status = indices.new_zeros(3)
        if num_active_sequences is None:
            status[2].fill_(batch)
            active = torch.ones(batch, dtype=torch.bool, device=device)
            valid_count = True
        else:
            count = num_active_sequences.reshape(())
            status[2] = count
            active = torch.arange(batch, device=device) < count
            valid_count = (count >= 0) & (count <= batch)
        slots, capacity = self.tokens.shape
        new_lengths = self.lengths[indices.clamp(0, slots - 1).long()].long() + delta_lengths
        ordered = torch.where(active, indices, slots).sort().values
        valid = (
            (~active | ((indices >= 0) & (indices < slots) & (new_lengths >= 0) & (new_lengths <= capacity))).all()
            & ((ordered[1:] == slots) | (ordered[1:] != ordered[:-1])).all()
        )
        live = (
            num_active_sequences is not None
            and not torch.compiler.is_compiling()
            and torch.cuda.is_current_stream_capturing()
        )
        status = checked_status(
            status, valid & valid_count, "invalid ROSA active count, slot indices, or updated lengths", live=live,
        )
        scatter_state(self.lengths[:, None], new_lengths.int()[:, None], indices, status)
        return self


def prepare_cmix_rosa_state(
    max_slots: int, max_seqlen: int, *, device: torch.device | str | int = "cuda",
) -> _CmixRosaState:
    """Allocate an empty ROSA history with a fixed token capacity per slot."""
    from ..tmix.wkv7 import _require_positive_int

    _require_positive_int("max_slots", max_slots)
    _require_positive_int("max_seqlen", max_seqlen)
    device = torch.device(device) if not isinstance(device, int) else torch.device("cuda", device)
    if device.type != "cuda":
        raise ValueError("ROSA state device must be CUDA")
    return _CmixRosaState(max_slots, max_seqlen, device)


def _check_rosa_ids(input_ids):
    if (
        not isinstance(input_ids, torch.Tensor)
        or not input_ids.is_cuda
        or input_ids.dtype not in (torch.int32, torch.int64)
        or not input_ids.is_contiguous()
    ):
        raise ValueError("input_ids must be contiguous CUDA int32 or int64")


def _rosa_static_metadata(cu, ids, *, indices=None, pool_size=None, max_seqlen=None):
    from .._internal.state import check_cuda_condition, check_state_index_tensor

    if not isinstance(cu, torch.Tensor) or cu.ndim != 1 or cu.numel() < 1:
        raise ValueError("cu_seqlens must have shape [B+1]")
    check_state_index_tensor("cu_seqlens", cu, (cu.numel(),), ids.device)
    batch = cu.numel() - 1
    lengths = cu[1:] - cu[:-1]
    valid = (cu[0] == 0) & (cu[-1] == ids.numel()) & (cu[1:] >= cu[:-1]).all()
    if indices is not None:
        check_state_index_tensor("state_indices", indices, (batch,), ids.device)
        ordered = indices.sort().values
        valid = valid & ((indices >= 0) & (indices < pool_size)).all() & (ordered[1:] != ordered[:-1]).all()
    if max_seqlen is not None and batch:
        valid = valid & (lengths.max() == max_seqlen)
    check_cuda_condition(valid, "invalid packed ROSA offsets, state indices, or max_seqlen")
    status = cu.new_zeros(3)
    status[1].fill_(ids.numel())
    status[2].fill_(batch)
    return status, lengths


@torch.no_grad()
def infer_cmix_rosa_forward_varlen(
    input_ids: torch.Tensor, *,
    state: _CmixRosaState, cu_seqlens: torch.Tensor, state_indices: torch.Tensor,
    max_seqlen: int | None = None, validated_metadata: object | None = None,
    spec_state_indices: torch.Tensor | None = None, prev_accepted_idx: torch.Tensor | None = None,
    seq_accepted_lens: torch.Tensor | None = None, commit: bool = True,
) -> torch.Tensor:
    """Find the most recent longest-suffix successor and update packed ROSA histories."""
    from .._internal.state import checked_status, speculative_state_plan
    from ..tmix.wkv7 import _validate_launch_max_seqlen
    from .tilelang import _id_dtype, _rosa_write, rosa_matches

    ticket = validated_metadata
    speculative_args = (spec_state_indices, prev_accepted_idx, seq_accepted_lens)
    if not commit and (
        any(arg is not None for arg in speculative_args)
        or (ticket is not None and ticket._has_prepared_speculation())
    ):
        raise ValueError("commit=False cannot be combined with speculative state modes")

    _check_rosa_ids(input_ids)
    if not isinstance(state, _CmixRosaState):
        raise TypeError("state must be a prepared CMix ROSA state")
    if input_ids.ndim != 1 or input_ids.device != state.tokens.device:
        raise ValueError("input_ids must have shape [N] on the ROSA state device")
    if not isinstance(state_indices, torch.Tensor):
        raise ValueError("state_indices must be a CUDA int32 tensor")
    launch_max = _validate_launch_max_seqlen(max_seqlen)
    slots, capacity = state.tokens.shape
    live = ticket is not None and ticket._is_graph()
    if ticket is None:
        status, lengths = _rosa_static_metadata(
            cu_seqlens, input_ids, indices=state_indices, pool_size=slots, max_seqlen=max_seqlen,
        )
        plan = speculative_state_plan(cu_seqlens, state_indices, status, slots, *speculative_args)
    else:
        ticket._check_compatible(cu_seqlens, state_indices, input_ids.numel(), slots, launch_max)
        cu_seqlens, state_indices, status = (
            ticket._query_start_loc_snapshot(), ticket._state_indices_snapshot(), ticket._base_status(),
        )
        plan = ticket._speculative_plan(*speculative_args)
        if plan is None:
            lengths = cu_seqlens[1:] - cu_seqlens[:-1]
        max_seqlen = ticket._max_seqlen()
    sources, destinations = state_indices, state_indices[:, None]
    if plan is not None:
        sources, destinations, lengths, status = plan.sources, plan.destinations, plan.lengths, plan.status
    if not input_ids.numel():
        return torch.empty_like(input_ids, dtype=torch.int64)
    bases = state.lengths[sources.clamp(0, slots - 1).long()]
    active = torch.arange(sources.numel(), device=sources.device) < status[2]
    valid = (~active | (lengths <= capacity - bases)).all()
    if input_ids.dtype == torch.int64:
        rows = torch.arange(input_ids.numel(), device=input_ids.device)
        fits = (input_ids >= -(1 << 31)) & (input_ids < (1 << 31))
        valid = valid & ((rows >= status[1]) | fits).all()
    status = checked_status(
        status, valid, "ROSA history exceeds capacity or an active token ID does not fit in int32", live=live,
    )
    max_chunk = min(capacity, max_seqlen or input_ids.numel())
    output = rosa_matches(
        input_ids, cu_seqlens, status, lengths, capacity, max_chunk, history=state.tokens, sources=sources, bases=bases,
    )
    copy_prefix = plan is not None and plan.verify
    write_positions = capacity if copy_prefix else max_chunk
    _rosa_write(_id_dtype(input_ids), destinations.shape[1], commit, copy_prefix)(
        input_ids, state.tokens, state.lengths, cu_seqlens, sources, destinations, bases, lengths, status,
        (write_positions + 255) // 256,
    )
    return output


@torch.no_grad()
def pretrain_cmix_rosa_forward(input_ids: torch.Tensor, *, cu_seqlens: torch.Tensor | None = None) -> torch.Tensor:
    """Return exact ROSA successor IDs for dense or packed CUDA input IDs."""
    from .tilelang import rosa_matches

    _check_rosa_ids(input_ids)
    if cu_seqlens is None:
        if input_ids.ndim != 2:
            raise ValueError("input_ids without cu_seqlens must have shape [B,T]")
        batch, max_positions = input_ids.shape
        cu_seqlens = torch.arange(batch + 1, device=input_ids.device, dtype=torch.int32) * max_positions
    else:
        if input_ids.ndim != 1 and (input_ids.ndim != 2 or input_ids.shape[0] != 1):
            raise ValueError("packed input_ids must have shape [N] or [1,N]")
        max_positions = input_ids.numel()
    ids = input_ids.view(-1)
    status, lengths = _rosa_static_metadata(cu_seqlens, ids)
    if not ids.numel():
        return torch.empty_like(input_ids, dtype=torch.int64)
    return rosa_matches(ids, cu_seqlens, status, lengths, max_positions, max_positions).view_as(input_ids)


__all__ = [
    "cmix_grouped_lora_down",
    "cmix_grouped_nvfp4_layout",
    "cmix_grouped_nvfp4_mm",
    "cmix_routed_lora_expand",
    "cmix_routed_lora_h",
    "infer_cmix_deepembed_rosa_forward_varlen",
    "infer_cmix_forward_varlen",
    "infer_cmix_postnorm_tokenshift_forward_varlen",
    "infer_cmix_rosa_forward_varlen",
    "infer_cmix_routed_lora_bf16",
    "infer_cmix_routed_lora_nvfp4",
    "prepare_cmix_rosa_state",
    "pretrain_cmix_bf16",
    "pretrain_cmix_deepembed_rosa_bf16",
    "pretrain_cmix_rosa_forward",
    "pretrain_cmix_router_bf16",
    "pretrain_cmix_shared_experts_bf16",
    "pretrain_cmix_tokenshift_bf16",
]
