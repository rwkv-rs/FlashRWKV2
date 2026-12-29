# SPDX-License-Identifier: MIT
"""WKV preparation for BF16 training and BF16 or FP8 packed inference."""

from __future__ import annotations

import torch


def _original_weight(original: torch.Tensor | None, runtime: torch.Tensor | None, name: str) -> torch.Tensor:
    if original is not None:
        return original
    if runtime is None:
        raise ValueError(f"{name} requires an original or runtime weight")
    return runtime.t()


def _resolve_inference_lowrank(
    w1, a1, g1, v1, w2, a2, g2, v2,
    w1_runtime, a1_runtime, g1_runtime, v1_runtime,
    w2_runtime, a2_runtime, g2_runtime, v2_runtime,
    v_first,
):
    lowrank = tuple(
        _original_weight(original, runtime, name)
        for original, runtime, name in (
            (w1, w1_runtime, "w1"), (w2, w2_runtime, "w2"),
            (a1, a1_runtime, "a1"), (a2, a2_runtime, "a2"),
            (g1, g1_runtime, "g1"), (g2, g2_runtime, "g2"),
        )
    )
    resolved_v1 = None if v_first is None else _original_weight(v1, v1_runtime, "v1")
    resolved_v2 = None if v_first is None else _original_weight(v2, v2_runtime, "v2")
    return lowrank, resolved_v1, resolved_v2


def infer_tmix_wkv_prepare_forward_varlen(
    x_r: torch.Tensor, x_w: torch.Tensor, x_k: torch.Tensor, x_v: torch.Tensor, x_a: torch.Tensor, x_g: torch.Tensor,
    receptance_weight: torch.Tensor, key_weight: torch.Tensor, value_weight: torch.Tensor,
    w1: torch.Tensor | None, a1: torch.Tensor | None, g1: torch.Tensor | None, v1: torch.Tensor | None,
    w2: torch.Tensor | None, a2: torch.Tensor | None, g2: torch.Tensor | None, v2: torch.Tensor | None,
    v0: torch.Tensor | None, k_k: torch.Tensor, a0: torch.Tensor, k_a: torch.Tensor,
    *,
    v_first: torch.Tensor | None = None,
    w1_runtime: torch.Tensor | None = None, a1_runtime: torch.Tensor | None = None,
    g1_runtime: torch.Tensor | None = None, v1_runtime: torch.Tensor | None = None,
    w2_runtime: torch.Tensor | None = None, a2_runtime: torch.Tensor | None = None,
    g2_runtime: torch.Tensor | None = None, v2_runtime: torch.Tensor | None = None,
    receptance_lora_a: torch.Tensor | None = None, receptance_lora_b: torch.Tensor | None = None,
    receptance_lora_scale: float = 1.0,
    key_lora_a: torch.Tensor | None = None, key_lora_b: torch.Tensor | None = None, key_lora_scale: float = 1.0,
    value_lora_a: torch.Tensor | None = None, value_lora_b: torch.Tensor | None = None, value_lora_scale: float = 1.0,
    receptance_use_nora: bool = False, key_use_nora: bool = False, value_use_nora: bool = False,
    head_size: int = 64, batch_size: int = 1, max_seqlen: int | None = None,
) -> tuple[torch.Tensor, ...]:
    """Prepare packed WKV7 inputs -> ``(r, decay_logits, key, value, recurrent_a, recurrent_b, gate, v_first)``.

    Accepts original ``[out,in]`` or transposed ``*_runtime`` ``[in,out]`` low-rank weights without copying.
    Pass ``w0`` as ``decay_bias`` to the WKV7 inference kernel.
    """
    from .tilelang import prepare

    del batch_size, max_seqlen
    lowrank, resolved_v1, resolved_v2 = _resolve_inference_lowrank(
        w1, a1, g1, v1, w2, a2, g2, v2,
        w1_runtime, a1_runtime, g1_runtime, v1_runtime,
        w2_runtime, a2_runtime, g2_runtime, v2_runtime, v_first,
    )
    return prepare(
        x_r, x_w, x_k, x_v, x_a, x_g, receptance_weight, key_weight, value_weight, *lowrank,
        k_k=k_k, a0=a0, k_a=k_a, v_first=v_first, v0=v0, v1=resolved_v1, v2=resolved_v2,
        head_size=head_size,
        adapters=(
            (receptance_lora_a, receptance_lora_b, receptance_lora_scale, receptance_use_nora),
            (key_lora_a, key_lora_b, key_lora_scale, key_use_nora),
            (value_lora_a, value_lora_b, value_lora_scale, value_use_nora),
        ),
    )


def _infer_fp8_varlen(
    x_r, x_w, x_k, x_v, x_a, x_g,
    receptance_weight, key_weight, value_weight,
    w1, a1, g1, v1, w2, a2, g2, v2, v0, k_k, a0, k_a,
    *,
    receptance_weight_scale, key_weight_scale, value_weight_scale,
    v_first, w1_runtime, a1_runtime, g1_runtime, v1_runtime,
    w2_runtime, a2_runtime, g2_runtime, v2_runtime,
    receptance_lora_a, receptance_lora_b, receptance_lora_scale,
    key_lora_a, key_lora_b, key_lora_scale,
    value_lora_a, value_lora_b, value_lora_scale,
    receptance_use_nora, key_use_nora, value_use_nora,
    head_size, w8a16,
):
    from .tilelang import prepare_fp8

    lowrank, resolved_v1, resolved_v2 = _resolve_inference_lowrank(
        w1, a1, g1, v1, w2, a2, g2, v2,
        w1_runtime, a1_runtime, g1_runtime, v1_runtime,
        w2_runtime, a2_runtime, g2_runtime, v2_runtime, v_first,
    )
    return prepare_fp8(
        x_r, x_w, x_k, x_v, x_a, x_g,
        (receptance_weight, key_weight, value_weight),
        (receptance_weight_scale, key_weight_scale, value_weight_scale), *lowrank,
        k_k=k_k, a0=a0, k_a=k_a, v_first=v_first, v0=v0, v1=resolved_v1, v2=resolved_v2,
        head_size=head_size, w8a16=w8a16,
        adapters=(
            (receptance_lora_a, receptance_lora_b, receptance_lora_scale, receptance_use_nora),
            (key_lora_a, key_lora_b, key_lora_scale, key_use_nora),
            (value_lora_a, value_lora_b, value_lora_scale, value_use_nora),
        ),
    )


@torch.no_grad()
def infer_tmix_wkv_prepare_wfp8e4m3_abf16_forward_varlen(
    x_r: torch.Tensor, x_w: torch.Tensor, x_k: torch.Tensor, x_v: torch.Tensor, x_a: torch.Tensor, x_g: torch.Tensor,
    receptance_weight: torch.Tensor, key_weight: torch.Tensor, value_weight: torch.Tensor,
    w1: torch.Tensor | None, a1: torch.Tensor | None, g1: torch.Tensor | None, v1: torch.Tensor | None,
    w2: torch.Tensor | None, a2: torch.Tensor | None, g2: torch.Tensor | None, v2: torch.Tensor | None,
    v0: torch.Tensor | None, k_k: torch.Tensor, a0: torch.Tensor, k_a: torch.Tensor,
    *,
    receptance_weight_scale: torch.Tensor, key_weight_scale: torch.Tensor, value_weight_scale: torch.Tensor,
    v_first: torch.Tensor | None = None,
    w1_runtime: torch.Tensor | None = None, a1_runtime: torch.Tensor | None = None,
    g1_runtime: torch.Tensor | None = None, v1_runtime: torch.Tensor | None = None,
    w2_runtime: torch.Tensor | None = None, a2_runtime: torch.Tensor | None = None,
    g2_runtime: torch.Tensor | None = None, v2_runtime: torch.Tensor | None = None,
    receptance_lora_a: torch.Tensor | None = None, receptance_lora_b: torch.Tensor | None = None,
    receptance_lora_scale: float = 1.0,
    key_lora_a: torch.Tensor | None = None, key_lora_b: torch.Tensor | None = None, key_lora_scale: float = 1.0,
    value_lora_a: torch.Tensor | None = None, value_lora_b: torch.Tensor | None = None, value_lora_scale: float = 1.0,
    receptance_use_nora: bool = False, key_use_nora: bool = False, value_use_nora: bool = False,
    head_size: int = 64, batch_size: int = 1, max_seqlen: int | None = None,
) -> tuple[torch.Tensor, ...]:
    """Prepare packed WKV7 inputs with BF16 activations and on-chip dequantized FP8 E4M3 R/K/V weights."""
    del batch_size, max_seqlen
    return _infer_fp8_varlen(
        x_r, x_w, x_k, x_v, x_a, x_g,
        receptance_weight, key_weight, value_weight,
        w1, a1, g1, v1, w2, a2, g2, v2, v0, k_k, a0, k_a,
        receptance_weight_scale=receptance_weight_scale,
        key_weight_scale=key_weight_scale,
        value_weight_scale=value_weight_scale,
        v_first=v_first, w1_runtime=w1_runtime, a1_runtime=a1_runtime,
        g1_runtime=g1_runtime, v1_runtime=v1_runtime, w2_runtime=w2_runtime,
        a2_runtime=a2_runtime, g2_runtime=g2_runtime, v2_runtime=v2_runtime,
        receptance_lora_a=receptance_lora_a, receptance_lora_b=receptance_lora_b,
        receptance_lora_scale=receptance_lora_scale,
        key_lora_a=key_lora_a, key_lora_b=key_lora_b, key_lora_scale=key_lora_scale,
        value_lora_a=value_lora_a, value_lora_b=value_lora_b, value_lora_scale=value_lora_scale,
        receptance_use_nora=receptance_use_nora, key_use_nora=key_use_nora,
        value_use_nora=value_use_nora, head_size=head_size, w8a16=True,
    )


@torch.no_grad()
def infer_tmix_wkv_prepare_wfp8e4m3_afp8e4m3_forward_varlen(
    x_r: torch.Tensor, x_w: torch.Tensor, x_k: torch.Tensor, x_v: torch.Tensor, x_a: torch.Tensor, x_g: torch.Tensor,
    receptance_weight: torch.Tensor, key_weight: torch.Tensor, value_weight: torch.Tensor,
    w1: torch.Tensor | None, a1: torch.Tensor | None, g1: torch.Tensor | None, v1: torch.Tensor | None,
    w2: torch.Tensor | None, a2: torch.Tensor | None, g2: torch.Tensor | None, v2: torch.Tensor | None,
    v0: torch.Tensor | None, k_k: torch.Tensor, a0: torch.Tensor, k_a: torch.Tensor,
    *,
    receptance_weight_scale: torch.Tensor, key_weight_scale: torch.Tensor, value_weight_scale: torch.Tensor,
    v_first: torch.Tensor | None = None,
    w1_runtime: torch.Tensor | None = None, a1_runtime: torch.Tensor | None = None,
    g1_runtime: torch.Tensor | None = None, v1_runtime: torch.Tensor | None = None,
    w2_runtime: torch.Tensor | None = None, a2_runtime: torch.Tensor | None = None,
    g2_runtime: torch.Tensor | None = None, v2_runtime: torch.Tensor | None = None,
    receptance_lora_a: torch.Tensor | None = None, receptance_lora_b: torch.Tensor | None = None,
    receptance_lora_scale: float = 1.0,
    key_lora_a: torch.Tensor | None = None, key_lora_b: torch.Tensor | None = None, key_lora_scale: float = 1.0,
    value_lora_a: torch.Tensor | None = None, value_lora_b: torch.Tensor | None = None, value_lora_scale: float = 1.0,
    receptance_use_nora: bool = False, key_use_nora: bool = False, value_use_nora: bool = False,
    head_size: int = 64, batch_size: int = 1, max_seqlen: int | None = None,
) -> tuple[torch.Tensor, ...]:
    """Prepare packed WKV7 inputs with dynamic per-token FP8 E4M3 activations and FP8 E4M3 R/K/V weights."""
    del batch_size, max_seqlen
    return _infer_fp8_varlen(
        x_r, x_w, x_k, x_v, x_a, x_g,
        receptance_weight, key_weight, value_weight,
        w1, a1, g1, v1, w2, a2, g2, v2, v0, k_k, a0, k_a,
        receptance_weight_scale=receptance_weight_scale,
        key_weight_scale=key_weight_scale,
        value_weight_scale=value_weight_scale,
        v_first=v_first, w1_runtime=w1_runtime, a1_runtime=a1_runtime,
        g1_runtime=g1_runtime, v1_runtime=v1_runtime, w2_runtime=w2_runtime,
        a2_runtime=a2_runtime, g2_runtime=g2_runtime, v2_runtime=v2_runtime,
        receptance_lora_a=receptance_lora_a, receptance_lora_b=receptance_lora_b,
        receptance_lora_scale=receptance_lora_scale,
        key_lora_a=key_lora_a, key_lora_b=key_lora_b, key_lora_scale=key_lora_scale,
        value_lora_a=value_lora_a, value_lora_b=value_lora_b, value_lora_scale=value_lora_scale,
        receptance_use_nora=receptance_use_nora, key_use_nora=key_use_nora,
        value_use_nora=value_use_nora, head_size=head_size, w8a16=False,
    )


def pretrain_tmix_projection_bf16(inputs: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Project BF16 ``[...,C]`` inputs with an ``[O,C]`` weight for training and inference."""
    from ..._internal.linear import linear

    if inputs.ndim == 1:
        return linear(inputs.unsqueeze(0), weight).squeeze(0)
    return linear(inputs, weight)


def pretrain_tmix_wkv_prepare_bf16(
    x_r: torch.Tensor, x_w: torch.Tensor, x_k: torch.Tensor, x_v: torch.Tensor, x_a: torch.Tensor, x_g: torch.Tensor,
    receptance_weight: torch.Tensor, key_weight: torch.Tensor, value_weight: torch.Tensor,
    w0: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
    a0: torch.Tensor, a1: torch.Tensor, a2: torch.Tensor,
    g1: torch.Tensor, g2: torch.Tensor, k_k: torch.Tensor, k_a: torch.Tensor,
    *,
    v_first: torch.Tensor | None = None, v0: torch.Tensor | None = None,
    v1: torch.Tensor | None = None, v2: torch.Tensor | None = None,
    receptance_lora_a: torch.Tensor | None = None, receptance_lora_b: torch.Tensor | None = None,
    key_lora_a: torch.Tensor | None = None, key_lora_b: torch.Tensor | None = None,
    value_lora_a: torch.Tensor | None = None, value_lora_b: torch.Tensor | None = None,
    receptance_lora_scale: float = 1.0, key_lora_scale: float = 1.0, value_lora_scale: float = 1.0,
    receptance_use_nora: bool = False, key_use_nora: bool = False, value_use_nora: bool = False,
    head_size: int = 64,
) -> tuple[torch.Tensor, ...]:
    """Differentiable WKV7 preparation using training ``[in,out]`` low-rank weights and ``w0`` bias."""
    from .tilelang import prepare

    return prepare(
        x_r, x_w, x_k, x_v, x_a, x_g, receptance_weight, key_weight, value_weight,
        w1.t(), w2.t(), a1.t(), a2.t(), g1.t(), g2.t(),
        w0=w0, k_k=k_k, a0=a0, k_a=k_a, v_first=v_first, v0=v0,
        v1=None if v1 is None else v1.t(), v2=None if v2 is None else v2.t(),
        head_size=head_size,
        adapters=(
            (receptance_lora_a, receptance_lora_b, receptance_lora_scale, receptance_use_nora),
            (key_lora_a, key_lora_b, key_lora_scale, key_use_nora),
            (value_lora_a, value_lora_b, value_lora_scale, value_use_nora),
        ),
    )


def pretrain_tmix_wkv_prepare_from_kv_bf16(
    key: torch.Tensor,
    value: torch.Tensor,
    x_w: torch.Tensor,
    x_a: torch.Tensor,
    x_g: torch.Tensor,
    w0: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    a0: torch.Tensor,
    a1: torch.Tensor,
    a2: torch.Tensor,
    g1: torch.Tensor,
    g2: torch.Tensor,
    k_k: torch.Tensor,
    k_a: torch.Tensor,
    *,
    x_v: torch.Tensor | None = None,
    v_first: torch.Tensor | None = None,
    v0: torch.Tensor | None = None,
    v1: torch.Tensor | None = None,
    v2: torch.Tensor | None = None,
    head_size: int = 64,
) -> tuple[torch.Tensor, ...]:
    """Differentiable WKV7 preparation from preprojected ``key`` and ``value`` (no R/K/V dense projections).

    Computes WAG/WAGV low-rank branches, VRes, and KK/A preparation using training ``[in,out]`` weights.
    Returns ``(decay_logits, key, value, recurrent_a, recurrent_b, gate, v_first)``.
    Later layers pass the first-layer value with shifted ``x_v`` and all VRes weights.
    First layers omit ``v_first``, ``x_v``, and all VRes weights.
    """
    if v_first is None:
        if any(t is not None for t in (x_v, v0, v1, v2)):
            raise ValueError("x_v, v0, v1, and v2 require v_first")
    elif any(t is None for t in (x_v, v0, v1, v2)):
        raise ValueError("x_v, v0, v1, and v2 are required with v_first")

    activations = (key, value, x_w, x_a, x_g)
    activations += tuple(t for t in (x_v, v_first) if t is not None)
    if (
        key.ndim not in (2, 3)
        or key.numel() == 0
        or any(t.shape != key.shape for t in activations)
    ):
        raise ValueError("WKV controls require matching nonempty [B,T,C] or [N,C] activations")
    channels = key.shape[-1]
    if not isinstance(head_size, int) or head_size not in (64, 128, 256) or channels % head_size:
        raise ValueError("head_size must be 64, 128, or 256 and divide C")

    pairs = (("w", w1, w2), ("a", a1, a2), ("g", g1, g2))
    vectors = (w0, a0, k_k, k_a)
    if v_first is not None:
        pairs += (("v", v1, v2),)
        vectors += (v0,)
    for name, first, second in pairs:
        if (
            first.ndim != 2
            or first.shape[0] != channels
            or first.shape[1] == 0
            or second.shape != (first.shape[1], channels)
        ):
            raise ValueError(f"{name} lowrank weights must have shapes [C,R] and [R,C]")
    if any(t.shape != (channels,) for t in vectors):
        raise ValueError("WKV control biases and scales must have shape [C]")
    matrices = tuple(t for _, first, second in pairs for t in (first, second))
    if any(
        t.dtype != torch.bfloat16 or t.device != key.device or not t.is_cuda
        for t in (*activations, *vectors, *matrices)
    ):
        raise ValueError("WKV controls require CUDA bfloat16 tensors on one device")
    if any(not t.is_contiguous() for t in (*activations, *vectors)):
        raise ValueError("WKV control activations, biases, and scales must be contiguous")

    from .tilelang import prepare_from_kv

    return prepare_from_kv(
        key, value, x_w, x_a, x_g, w1.t(), w2.t(), a1.t(), a2.t(), g1.t(), g2.t(),
        w0=w0, a0=a0, k_k=k_k, k_a=k_a, x_v=x_v, v_first=v_first, v0=v0,
        v1=None if v1 is None else v1.t(), v2=None if v2 is None else v2.t(), head_size=head_size,
    )


__all__ = [
    "infer_tmix_wkv_prepare_forward_varlen",
    "infer_tmix_wkv_prepare_wfp8e4m3_abf16_forward_varlen",
    "infer_tmix_wkv_prepare_wfp8e4m3_afp8e4m3_forward_varlen",
    "pretrain_tmix_projection_bf16",
    "pretrain_tmix_wkv_prepare_bf16",
    "pretrain_tmix_wkv_prepare_from_kv_bf16",
]
