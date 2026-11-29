# SPDX-License-Identifier: MIT
"""Per-token E4M3 quantization and FP8 projections for packed inference."""

from functools import cache

import tilelang
import tilelang.language as T
import torch

from .execution import device_class
from .linear import _aligned

_FP8_MAX = 448.0
_AMAX_MIN = 1.0e-12
_PASS_CONFIG = {"tl.enable_fast_math": False, "tl.disable_vectorize_256": True}
_MATMUL_PASS_CONFIG = {
    **_PASS_CONFIG,
    "tl.disable_wgmma": True,
    "tl.disable_warp_specialized": True,
}


def validate_weight(weight, weight_scale, reference, name):
    channels = reference.shape[-1]
    if (
        not isinstance(weight, torch.Tensor)
        or weight.shape != (channels, channels)
        or weight.dtype != torch.float8_e4m3fn
        or weight.device != reference.device
        or not weight.is_cuda
        or not weight.is_contiguous()
    ):
        raise ValueError(f"{name} must be contiguous CUDA float8_e4m3fn [{channels}, {channels}] on the input device")
    if (
        not isinstance(weight_scale, torch.Tensor)
        or weight_scale.shape not in ((channels,), (1,), ())
        or weight_scale.dtype != torch.float32
        or weight_scale.device != reference.device
        or not weight_scale.is_contiguous()
    ):
        raise ValueError(f"{name}_scale must be contiguous CUDA float32 [{channels}], [1], or scalar on the input device")


def use_w8a16(tokens, w8a16_max_tokens):
    if type(w8a16_max_tokens) is not int or w8a16_max_tokens < 0:
        raise ValueError("w8a16_max_tokens must be a nonnegative integer")
    return tokens <= w8a16_max_tokens


@T.macro
def quantize_row(values, out, scales, row, channels):
    """Quantize a row in registers and store its FP32 dequantization scale."""
    values_fp32 = T.alloc_fragment(values.shape, T.float32)
    absmax = T.alloc_fragment((1,), T.float32)
    for col in T.Parallel(values.shape[0]):
        values_fp32[col] = T.if_then_else(col < channels, T.cast(values[col], T.float32), 0)
    T.reduce_absmax(values_fp32, absmax, dim=0)
    for col in T.Parallel(values.shape[0]):
        if col < channels:
            scale = T.max(absmax[0], _AMAX_MIN) / _FP8_MAX
            out[row, col] = T.cast(
                T.min(T.max(values_fp32[col] / scale, -_FP8_MAX), _FP8_MAX),
                T.float8_e4m3fn,
            )
    for _ in T.Parallel(1):
        scales[row, 0] = T.max(absmax[0], _AMAX_MIN) / _FP8_MAX


@T.macro
def zero_quantized_row(out, scales, row, channels):
    for col in T.Parallel(channels):
        out[row, col] = T.cast(0, T.float8_e4m3fn)
    for _ in T.Parallel(1):
        scales[row, 0] = _AMAX_MIN / _FP8_MAX


def _quantize_program(channels, count, use_status=False):
    rows = T.dynamic("rows")
    padded_rows = T.dynamic("padded_rows")
    row_width = tilelang.next_power_of_2(channels)
    threads = min(256, max(32, row_width // 16))

    @T.macro
    def quantize(X, Q, Scale, row):
        values = T.alloc_fragment((row_width,), T.float32)
        for col in T.Parallel(row_width):
            values[col] = T.if_then_else(row < rows and col < channels, T.cast(X[row, col], T.float32), 0)
        quantize_row(values, Q, Scale, row, channels)

    if use_status:
        @T.prim_func
        def quantize_fp8_packed(
            X: T.Tensor((rows, channels), T.bfloat16),
            Status: T.Tensor((3,), T.int32),
            Q: T.Tensor((padded_rows, channels), T.float8_e4m3fn),
            Scale: T.Tensor((padded_rows, 1), T.float32),
        ):
            with T.Kernel(padded_rows, threads=threads) as row:
                if Status[0] == 0 and row < Status[1] and row < rows:
                    quantize(X, Q, Scale, row)
                else:
                    zero_quantized_row(Q, Scale, row, channels)

        return quantize_fp8_packed

    if count == 1:
        @T.prim_func
        def quantize_fp8(
            X: T.Tensor((rows, channels), T.bfloat16),
            Q: T.Tensor((padded_rows, channels), T.float8_e4m3fn),
            Scale: T.Tensor((padded_rows, 1), T.float32),
        ):
            with T.Kernel(padded_rows, threads=threads) as row:
                quantize(X, Q, Scale, row)

        return quantize_fp8

    @T.prim_func
    def quantize_fp8_grouped(
        XR: T.Tensor((rows, channels), T.bfloat16),
        XK: T.Tensor((rows, channels), T.bfloat16),
        XV: T.Tensor((rows, channels), T.bfloat16),
        QR: T.Tensor((padded_rows, channels), T.float8_e4m3fn),
        QK: T.Tensor((padded_rows, channels), T.float8_e4m3fn),
        QV: T.Tensor((padded_rows, channels), T.float8_e4m3fn),
        SR: T.Tensor((padded_rows, 1), T.float32),
        SK: T.Tensor((padded_rows, 1), T.float32),
        SV: T.Tensor((padded_rows, 1), T.float32),
    ):
        with T.Kernel(padded_rows, count, threads=threads) as (row, group):
            if group == 0:
                quantize(XR, QR, SR, row)
            elif group == 1:
                quantize(XK, QK, SK, row)
            else:
                quantize(XV, QV, SV, row)

    return quantize_fp8_grouped


def _target(device):
    _, major, minor, _ = device_class(device)
    return f"sm_{major}{minor}{'a' if major == 9 else ''}"


@cache
def _compile_quantize(channels, count, arch, use_status=False):
    return tilelang.compile(
        _quantize_program(channels, count, use_status),
        target={"kind": "cuda", "arch": arch},
        pass_configs=_PASS_CONFIG,
    )


def quantize_rows(*inputs, pad_rows=False, status=None):
    """Quantize one activation or all three R/K/V activations in one launch.

    A packed single input can pass live status to skip reads from inactive rows.
    """
    rows, channels = inputs[0].shape
    device = inputs[0].device
    padded_rows = (rows + 15) // 16 * 16 if pad_rows else rows
    quantized = tuple(
        torch.empty((padded_rows, channels), dtype=torch.float8_e4m3fn, device=device) for _ in inputs
    )
    scales = tuple(torch.empty((padded_rows, 1), dtype=torch.float32, device=device) for _ in inputs)
    if rows:
        args = tuple(map(_aligned, inputs)) if status is None else (*inputs, status)
        _compile_quantize(channels, len(inputs), _target(device), status is not None)(
            *args, *quantized, *scales,
        )
    return tuple(zip(quantized, scales, strict=True))


def w8a8_linear(input_fp8, input_scale, weight, weight_scale, tokens):
    channels = weight.shape[0]
    # The rowwise recipe requires one contiguous FP32 scale per output channel.
    scale_b = weight_scale.reshape(1, -1).expand(1, channels).contiguous()
    return torch._scaled_mm(
        input_fp8, _aligned(weight).t(), scale_a=input_scale, scale_b=scale_b,
        out_dtype=torch.bfloat16, use_fast_accum=False,
    )[:tokens]


def _w8a16_program(channels, scale_sizes, block_n, block_k, stages):
    rows = T.dynamic("rows")
    block_m = 16

    @T.macro
    def project(X, W, S, Y, xs, ws, acc, col_tile, row_tile, scale_size):
        T.clear(acc)
        # Finite E4M3 values widen to BF16 exactly. Scale the FP32 result once.
        # Staging tiles issue the same ordered sequence of 16-K MMA instructions.
        for k in T.Pipelined(T.ceildiv(channels, block_k), num_stages=stages):
            T.copy(X[row_tile * block_m, k * block_k], xs, disable_tma=True)
            for j, d in T.Parallel(block_n, block_k):
                col = col_tile * block_n + j
                reduction = k * block_k + d
                ws[j, d] = T.if_then_else(
                    col < channels and reduction < channels,
                    T.cast(W[col, reduction], T.bfloat16),
                    0,
                )
            T.gemm(xs, ws, acc, transpose_B=True, policy=T.GemmWarpPolicy.FullCol)
        for i, j in T.Parallel(block_m, block_n):
            row, col = row_tile * block_m + i, col_tile * block_n + j
            if row < rows and col < channels:
                Y[row, col] = acc[i, j] * S[0 if scale_size == 1 else col]

    if len(scale_sizes) == 1:
        @T.prim_func
        def w8a16(
            X: T.Tensor((rows, channels), T.bfloat16),
            W: T.Tensor((channels, channels), T.float8_e4m3fn),
            S: T.Tensor((scale_sizes[0],), T.float32),
            Y: T.Tensor((rows, channels), T.bfloat16),
        ):
            with T.Kernel(T.ceildiv(channels, block_n), T.ceildiv(rows, block_m), threads=128) as (col, row):
                xs = T.alloc_shared((block_m, block_k), T.bfloat16)
                ws = T.alloc_shared((block_n, block_k), T.bfloat16)
                acc = T.alloc_fragment((block_m, block_n), T.float32)
                project(X, W, S, Y, xs, ws, acc, col, row, scale_sizes[0])

        return w8a16

    @T.prim_func
    def w8a16_grouped(
        XR: T.Tensor((rows, channels), T.bfloat16),
        XK: T.Tensor((rows, channels), T.bfloat16),
        XV: T.Tensor((rows, channels), T.bfloat16),
        WR: T.Tensor((channels, channels), T.float8_e4m3fn),
        WK: T.Tensor((channels, channels), T.float8_e4m3fn),
        WV: T.Tensor((channels, channels), T.float8_e4m3fn),
        SR: T.Tensor((scale_sizes[0],), T.float32),
        SK: T.Tensor((scale_sizes[1],), T.float32),
        SV: T.Tensor((scale_sizes[2],), T.float32),
        YR: T.Tensor((rows, channels), T.bfloat16),
        YK: T.Tensor((rows, channels), T.bfloat16),
        YV: T.Tensor((rows, channels), T.bfloat16),
    ):
        with T.Kernel(T.ceildiv(channels, block_n), T.ceildiv(rows, block_m), 3, threads=128) as (col, row, group):
            xs = T.alloc_shared((block_m, block_k), T.bfloat16)
            ws = T.alloc_shared((block_n, block_k), T.bfloat16)
            acc = T.alloc_fragment((block_m, block_n), T.float32)
            if group == 0:
                project(XR, WR, SR, YR, xs, ws, acc, col, row, scale_sizes[0])
            elif group == 1:
                project(XK, WK, SK, YK, xs, ws, acc, col, row, scale_sizes[1])
            else:
                project(XV, WV, SV, YV, xs, ws, acc, col, row, scale_sizes[2])

    return w8a16_grouped


@cache
def _compile_w8a16(channels, scale_sizes, config, arch):
    # Packed E4M3-to-BF16 conversion on Blackwell needs an architecture-specific target.
    if arch in {"sm_100", "sm_103", "sm_110", "sm_120", "sm_121"}:
        arch += "a"
    return tilelang.compile(
        _w8a16_program(channels, scale_sizes, *config),
        target={"kind": "cuda", "arch": arch},
        pass_configs=_MATMUL_PASS_CONFIG,
    )


def _w8a16_linear(inputs, weights, weight_scales):
    rows, channels = inputs[0].shape
    outputs = tuple(torch.empty_like(x) for x in inputs)
    if rows:
        device = inputs[0].device
        scale_sizes = tuple(scale.numel() for scale in weight_scales)
        scales = tuple(scale.reshape(-1) for scale in weight_scales)
        single = len(inputs) == 1
        block_n = 32 if single else 64
        block_k, stages = (256, 2) if channels >= 256 else (64, 1)
        if channels == 4096 and rows <= 32 and device_class(device)[1:] == (12, 0, 188):
            block_k, stages = (512 if single else 256), 1
        _compile_w8a16(channels, scale_sizes, (block_n, block_k, stages), _target(device))(
            *map(_aligned, inputs), *map(_aligned, weights), *scales, *outputs,
        )
    return outputs


def w8a16_linear(activation, weight, weight_scale):
    return _w8a16_linear((activation,), (weight,), (weight_scale,))[0]


def w8a16_grouped_linear(inputs, weights, weight_scales):
    return _w8a16_linear(inputs, weights, weight_scales)
