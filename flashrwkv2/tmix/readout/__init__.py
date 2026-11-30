# SPDX-License-Identifier: MIT
"""TMix readout: head LayerNorm, RKV residual, output gate, and projection."""

from __future__ import annotations

import torch


def infer_tmix_readout_forward_varlen(
    wkv_output: torch.Tensor,
    receptance: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    r_k: torch.Tensor,
    ln_weight: torch.Tensor,
    ln_bias: torch.Tensor,
    gate: torch.Tensor,
    output_weight: torch.Tensor,
    *,
    output_lora_a: torch.Tensor | None = None,
    output_lora_b: torch.Tensor | None = None,
    output_lora_scale: float = 1.0,
    head_size: int = 64,
    batch_size: int = 1,
    max_seqlen: int | None = None,
    output_use_nora: bool = False,
) -> torch.Tensor:
    """Packed BF16 head LN, RKV residual, gate, and output projection with FP32 accumulators."""
    from ..._internal.linear import adapter_linear
    from .tilelang import readout

    del batch_size, max_seqlen
    if wkv_output.ndim != 2:
        raise ValueError("wkv_output must have packed shape [total_tokens,C]")
    prelinear = readout(wkv_output, receptance, key, value, r_k, ln_weight, ln_bias, gate, head_size)
    return adapter_linear(
        prelinear, output_weight, output_lora_a, output_lora_b, output_lora_scale, output_use_nora,
    )


@torch.no_grad()
def infer_tmix_readout_wfp8e4m3_abf16_forward_varlen(
    wkv_output: torch.Tensor,
    receptance: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    r_k: torch.Tensor,
    ln_weight: torch.Tensor,
    ln_bias: torch.Tensor,
    gate: torch.Tensor,
    output_weight: torch.Tensor,
    output_weight_scale: torch.Tensor,
    *,
    output_lora_a: torch.Tensor | None = None,
    output_lora_b: torch.Tensor | None = None,
    output_lora_scale: float = 1.0,
    head_size: int = 64,
    batch_size: int = 1,
    max_seqlen: int | None = None,
    output_use_nora: bool = False,
) -> torch.Tensor:
    """Packed TMix readout with BF16 activation and on-chip dequantized FP8 E4M3 output weight."""
    from .tilelang import readout_fp8

    del batch_size, max_seqlen
    if wkv_output.ndim != 2:
        raise ValueError("wkv_output must have packed shape [total_tokens,C]")
    return readout_fp8(
        wkv_output, receptance, key, value, r_k, ln_weight, ln_bias, gate,
        output_weight, output_weight_scale, head_size, True,
        output_lora_a, output_lora_b, output_lora_scale, output_use_nora,
    )


@torch.no_grad()
def infer_tmix_readout_wfp8e4m3_afp8e4m3_forward_varlen(
    wkv_output: torch.Tensor,
    receptance: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    r_k: torch.Tensor,
    ln_weight: torch.Tensor,
    ln_bias: torch.Tensor,
    gate: torch.Tensor,
    output_weight: torch.Tensor,
    output_weight_scale: torch.Tensor,
    *,
    output_lora_a: torch.Tensor | None = None,
    output_lora_b: torch.Tensor | None = None,
    output_lora_scale: float = 1.0,
    head_size: int = 64,
    batch_size: int = 1,
    max_seqlen: int | None = None,
    output_use_nora: bool = False,
) -> torch.Tensor:
    """Packed TMix readout with fused per-token FP8 E4M3 activation quantization and FP8 E4M3 output projection."""
    from .tilelang import readout_fp8

    del batch_size, max_seqlen
    if wkv_output.ndim != 2:
        raise ValueError("wkv_output must have packed shape [total_tokens,C]")
    return readout_fp8(
        wkv_output, receptance, key, value, r_k, ln_weight, ln_bias, gate,
        output_weight, output_weight_scale, head_size, False,
        output_lora_a, output_lora_b, output_lora_scale, output_use_nora,
    )


from .pretrain import pretrain_tmix_readout_bf16

__all__ = [
    "infer_tmix_readout_forward_varlen",
    "infer_tmix_readout_wfp8e4m3_abf16_forward_varlen",
    "infer_tmix_readout_wfp8e4m3_afp8e4m3_forward_varlen",
    "pretrain_tmix_readout_bf16",
]
