# SPDX-License-Identifier: MIT
"""Head ln, RKV res and output gate with a shared BF16 forward."""

import math

import tilelang
import tilelang.language as T
import torch

from ..._internal.execution import (
    _AutogradContext,
    _fixed_strategy_device,
    device_class,
    workload_bucket,
)

_ROW_CONFIGS = {}


def _config_key(x, head_size):
    rows = workload_bucket(x.numel() // x.shape[-1])
    return (device_class(x.device), (rows, x.shape[-1]), x.dtype, head_size)


@T.macro
def _head_statistics(x, rkv, centered, square, mean, variance, scale, groups, head_size):
    T.reduce_sum(x, mean, dim=1)
    T.reduce_sum(rkv, scale, dim=1)
    for group, d in T.Parallel(groups, head_size):
        centered[group, d] = x[group, d] - mean[group] / head_size
        square[group, d] = centered[group, d] * centered[group, d]
    T.reduce_sum(square, variance, dim=1)


@tilelang.jit(pass_configs={"tl.enable_fast_math": False}, out_idx=[8, 9], compile_flags=["--fmad=false"])
def _forward(
    channels: int, head_size: int, eps: float, x_dtype: str,
    save_stats: bool = True, rows_per_block: int = 1,
):
    rows = T.dynamic("rows")
    heads = channels // head_size
    layout = T.Fragment(
        (rows_per_block, head_size),
        forward_thread_fn=lambda r, d: r * 32 + (d // 2) % 32,
        forward_index_fn=lambda r, d: d // 64 * 2 + d % 2,
    )

    @T.prim_func
    def kernel(
        X: T.Tensor((rows, channels), x_dtype),
        R: T.Tensor((rows, channels), "bfloat16"),
        K: T.Tensor((rows, channels), "bfloat16"),
        V: T.Tensor((rows, channels), "bfloat16"),
        RK: T.Tensor((channels,), "bfloat16"),
        Weight: T.Tensor((channels,), "bfloat16"),
        Bias: T.Tensor((channels,), "bfloat16"),
        Gate: T.Tensor((rows, channels), "bfloat16"),
        Y: T.Tensor((rows, channels), "bfloat16"),
        Stats: T.Tensor((rows if save_stats else 0, heads, 3), "float32"),
    ):
        with T.Kernel(T.ceildiv(rows * heads, rows_per_block), threads=32 * rows_per_block) as tile:
            x = T.alloc_fragment((rows_per_block, head_size), "float32")
            centered = T.alloc_fragment((rows_per_block, head_size), "float32")
            square = T.alloc_fragment((rows_per_block, head_size), "float32")
            rkv = T.alloc_fragment((rows_per_block, head_size), "float32")
            mean = T.alloc_fragment((rows_per_block,), "float32")
            variance = T.alloc_fragment((rows_per_block,), "float32")
            scale = T.alloc_fragment((rows_per_block,), "float32")
            T.annotate_layout({x: layout, centered: layout, square: layout, rkv: layout})
            for group, d in T.Parallel(rows_per_block, head_size):
                index = tile * rows_per_block + group
                row, c = index // heads, index % heads * head_size + d
                x[group, d], rkv[group, d] = 0, 0
                if index < rows * heads:
                    x[group, d] = X[row, c]
                    rkv[group, d] = (
                        T.cast(R[row, c], "float32") * T.cast(K[row, c], "float32")
                        * T.cast(RK[c], "float32")
                    )
            _head_statistics(x, rkv, centered, square, mean, variance, scale, rows_per_block, head_size)
            if save_stats:
                for group in T.Parallel(rows_per_block):
                    index = tile * rows_per_block + group
                    if index < rows * heads:
                        Stats[index // heads, index % heads, 0] = mean[group] / head_size
                        Stats[index // heads, index % heads, 1] = T.rsqrt(variance[group] / head_size + eps)
                        Stats[index // heads, index % heads, 2] = scale[group]
            for group, d in T.Parallel(rows_per_block, head_size):
                index = tile * rows_per_block + group
                row, c = index // heads, index % heads * head_size + d
                if index < rows * heads:
                    Y[row, c] = (
                        centered[group, d] * T.rsqrt(variance[group] / head_size + eps) * T.cast(Weight[c], "float32")
                        + T.cast(Bias[c], "float32") + scale[group] * T.cast(V[row, c], "float32")
                    ) * T.cast(Gate[row, c], "float32")

    return kernel


@tilelang.jit(
    pass_configs={"tl.enable_fast_math": False, "tl.disable_vectorize_256": True},
    compile_flags=["--fmad=false"],
)
def _fp8_forward(channels: int, head_size: int, eps: float, x_dtype: str, save_prelinear: bool):
    from ..._internal.fp8 import quantize_row

    rows = T.dynamic("rows")
    padded_rows = T.dynamic("padded_rows")
    heads = channels // head_size
    groups = min(8, tilelang.next_power_of_2(heads))
    row_width = tilelang.next_power_of_2(channels)
    layout = T.Fragment(
        (groups, head_size),
        forward_thread_fn=lambda h, d: h * 32 + (d // 2) % 32,
        forward_index_fn=lambda h, d: d // 64 * 2 + d % 2,
    )

    @T.prim_func
    def kernel(
        X: T.Tensor((rows, channels), x_dtype),
        R: T.Tensor((rows, channels), T.bfloat16),
        K: T.Tensor((rows, channels), T.bfloat16),
        V: T.Tensor((rows, channels), T.bfloat16),
        RK: T.Tensor((channels,), T.bfloat16),
        Weight: T.Tensor((channels,), T.bfloat16),
        Bias: T.Tensor((channels,), T.bfloat16),
        Gate: T.Tensor((rows, channels), T.bfloat16),
        Quantized: T.Tensor((padded_rows, channels), T.float8_e4m3fn),
        Scales: T.Tensor((padded_rows, 1), T.float32),
        Prelinear: T.Tensor((rows if save_prelinear else 0, channels), T.bfloat16),
    ):
        with T.Kernel(padded_rows, threads=groups * 32) as row:
            x = T.alloc_fragment((groups, head_size), T.float32)
            centered = T.alloc_fragment((groups, head_size), T.float32)
            square = T.alloc_fragment((groups, head_size), T.float32)
            rkv = T.alloc_fragment((groups, head_size), T.float32)
            mean = T.alloc_fragment((groups,), T.float32)
            variance = T.alloc_fragment((groups,), T.float32)
            bonus = T.alloc_fragment((groups,), T.float32)
            staged = T.alloc_shared((channels,), T.bfloat16)
            values = T.alloc_fragment((row_width,), T.bfloat16)
            T.annotate_layout({x: layout, centered: layout, square: layout, rkv: layout})

            if row < rows:
                for tile in T.serial(T.ceildiv(heads, groups)):
                    for group, d in T.Parallel(groups, head_size):
                        head = tile * groups + group
                        c = head * head_size + d
                        x[group, d], rkv[group, d] = 0, 0
                        if head < heads:
                            x[group, d] = X[row, c]
                            rkv[group, d] = (
                                T.cast(R[row, c], T.float32) * T.cast(K[row, c], T.float32)
                                * T.cast(RK[c], T.float32)
                            )
                    _head_statistics(x, rkv, centered, square, mean, variance, bonus, groups, head_size)
                    for group, d in T.Parallel(groups, head_size):
                        head = tile * groups + group
                        c = head * head_size + d
                        if head < heads:
                            staged[c] = (
                                centered[group, d] * T.rsqrt(variance[group] / head_size + eps)
                                * T.cast(Weight[c], T.float32) + T.cast(Bias[c], T.float32)
                                + bonus[group] * T.cast(V[row, c], T.float32)
                            ) * T.cast(Gate[row, c], T.float32)
                T.sync_threads()
                for c in T.Parallel(row_width):
                    values[c] = T.if_then_else(c < channels, staged[c], 0)
                    if save_prelinear and c < channels:
                        Prelinear[row, c] = values[c]
            else:
                T.clear(values)
            quantize_row(values, Quantized, Scales, row, channels)

    return kernel


@tilelang.jit(pass_configs={"tl.enable_fast_math": False}, out_idx=list(range(10, 18)), compile_flags=["--fmad=false"])
def _backward(
    channels: int, head_size: int, x_dtype: str, rows_per_block: int = 1,
    parameter_grads: tuple = (True, True, True),
):
    rows = T.dynamic("rows")
    heads = channels // head_size
    layout = T.Fragment(
        (head_size,), forward_thread_fn=lambda d: (d // 2) % 32,
        forward_index_fn=lambda d: d // 64 * 2 + d % 2,
    )

    @T.prim_func
    def kernel(
        DY: T.Tensor((rows, channels), "bfloat16"),
        X: T.Tensor((rows, channels), x_dtype),
        R: T.Tensor((rows, channels), "bfloat16"),
        K: T.Tensor((rows, channels), "bfloat16"),
        V: T.Tensor((rows, channels), "bfloat16"),
        RK: T.Tensor((channels,), "bfloat16"),
        Weight: T.Tensor((channels,), "bfloat16"),
        Bias: T.Tensor((channels,), "bfloat16"),
        Gate: T.Tensor((rows, channels), "bfloat16"),
        Stats: T.Tensor((rows, heads, 3), "float32"),
        DX: T.Tensor((rows, channels), x_dtype),
        DR: T.Tensor((rows, channels), "bfloat16"),
        DK: T.Tensor((rows, channels), "bfloat16"),
        DV: T.Tensor((rows, channels), "bfloat16"),
        DRK: T.Tensor((T.ceildiv(rows, rows_per_block) if parameter_grads[0] else 0, channels), "float32"),
        DW: T.Tensor((T.ceildiv(rows, rows_per_block) if parameter_grads[1] else 0, channels), "float32"),
        DB: T.Tensor((T.ceildiv(rows, rows_per_block) if parameter_grads[2] else 0, channels), "float32"),
        DGate: T.Tensor((rows, channels), "bfloat16"),
    ):
        with T.Kernel(heads, T.ceildiv(rows, rows_per_block), threads=32) as (head, tile):
            xhat = T.alloc_fragment((head_size,), "float32")
            dy = T.alloc_fragment((head_size,), "float32")
            weighted = T.alloc_fragment((head_size,), "float32")
            product = T.alloc_fragment((head_size,), "float32")
            res_product = T.alloc_fragment((head_size,), "float32")
            total = T.alloc_fragment((1,), "float32")
            dot = T.alloc_fragment((1,), "float32")
            dscale = T.alloc_fragment((1,), "float32")
            drk = T.alloc_fragment((head_size,), "float32")
            dw = T.alloc_fragment((head_size,), "float32")
            db = T.alloc_fragment((head_size,), "float32")
            T.annotate_layout({
                xhat: layout, dy: layout, weighted: layout, product: layout,
                res_product: layout, drk: layout, dw: layout, db: layout,
            })
            T.clear(drk)
            T.clear(dw)
            T.clear(db)
            for offset in T.serial(rows_per_block):
                row = tile * rows_per_block + offset
                if row < rows:
                    for d in T.Parallel(head_size):
                        c = head * head_size + d
                        xhat[d] = (T.cast(X[row, c], "float32") - Stats[row, head, 0]) * Stats[row, head, 1]
                        dy[d] = T.cast(DY[row, c], "float32") * T.cast(Gate[row, c], "float32")
                        weighted[d] = dy[d] * T.cast(Weight[c], "float32")
                        product[d] = weighted[d] * xhat[d]
                        res_product[d] = dy[d] * T.cast(V[row, c], "float32")
                    T.reduce_sum(weighted, total, dim=0)
                    T.reduce_sum(product, dot, dim=0)
                    T.reduce_sum(res_product, dscale, dim=0)
                    for d in T.Parallel(head_size):
                        c = head * head_size + d
                        DX[row, c] = (
                            weighted[d] - (total[0] + xhat[d] * dot[0]) / head_size
                        ) * Stats[row, head, 1]
                        DR[row, c] = dscale[0] * T.cast(K[row, c], "float32") * T.cast(RK[c], "float32")
                        DK[row, c] = dscale[0] * T.cast(R[row, c], "float32") * T.cast(RK[c], "float32")
                        DV[row, c] = dy[d] * Stats[row, head, 2]
                        if parameter_grads[0]:
                            drk[d] += dscale[0] * T.cast(R[row, c], "float32") * T.cast(K[row, c], "float32")
                        if parameter_grads[1]:
                            dw[d] += dy[d] * xhat[d]
                        if parameter_grads[2]:
                            db[d] += dy[d]
                        DGate[row, c] = T.cast(DY[row, c], "float32") * (
                            xhat[d] * T.cast(Weight[c], "float32") + T.cast(Bias[c], "float32")
                            + Stats[row, head, 2] * T.cast(V[row, c], "float32")
                        )
            for d in T.Parallel(head_size):
                c = head * head_size + d
                if parameter_grads[0]:
                    DRK[tile, c] = drk[d]
                if parameter_grads[1]:
                    DW[tile, c] = dw[d]
                if parameter_grads[2]:
                    DB[tile, c] = db[d]

    return kernel


def _readout_group(x, r, k, v, r_k, weight, bias, gate, head_size, eps):

    rows = x.numel() // x.shape[-1]
    fixed = (4 if rows == 1 else 8) if head_size == 64 and _fixed_strategy_device(device_class(x.device)) else None
    return _ROW_CONFIGS.get(_config_key(x, head_size), 1 if fixed is None else fixed)


def _prepared_forward(x, head_size, eps, save, group):
    options = (x.shape[-1], head_size, eps, str(x.dtype).split(".")[-1], save)
    return _forward(*options, group)


class _Readout(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, r, k, v, r_k, weight, bias, gate, head_size, eps):
        options = (x.shape[-1], head_size, str(x.dtype).split(".")[-1])
        group = _readout_group(x, r, k, v, r_k, weight, bias, gate, head_size, eps)
        y, stats = _prepared_forward(x, head_size, eps, True, group)(
            x, r, k, v, r_k, weight, bias, gate
        )
        ctx.save_for_backward(x, r, k, v, r_k, weight, bias, gate, stats)
        ctx.options = options
        return y

    @staticmethod
    def backward(ctx, dy):
        from ..._internal.elementwise import sum_partials

        group = min(32, tilelang.next_power_of_2(max(1, dy.shape[0] // 128)))
        needed = ctx.needs_input_grad[4:7]
        gradients = list(_backward(*ctx.options, group, needed)( dy.contiguous(), *ctx.saved_tensors))
        for i, need in zip((4, 5, 6), needed, strict=True):
            gradients[i] = sum_partials(gradients[i]) if need else None
        return (*gradients, None, None)


@torch.library.custom_op("flashrwkv2::tmix_readout_forward", mutates_args=())
def _compiled_readout(
    x: torch.Tensor, r: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    r_k: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, gate: torch.Tensor,
    head_size: int, eps: float, save: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.data_ptr() % (2 * x.element_size()) or any(t.data_ptr() % 4 for t in (r, k, v, r_k, weight, bias, gate)):
        raise ValueError("readout inputs must be aligned for two-element vector access")
    group = _readout_group(x, r, k, v, r_k, weight, bias, gate, head_size, eps)
    return tuple(_prepared_forward(x, head_size, eps, save, group)( x, r, k, v, r_k, weight, bias, gate))


@_compiled_readout.register_fake
def _compiled_readout_fake(x, r, k, v, r_k, weight, bias, gate, head_size, eps, save):
    return x.new_empty(x.shape, dtype=torch.bfloat16), x.new_empty((x.shape[0] if save else 0, x.shape[1] // head_size, 3), dtype=torch.float32)


def _compiled_readout_context(ctx, inputs, output):
    *args, head_size, _, _ = inputs
    ctx.save_for_backward(*args, output[1])
    ctx.options = (args[0].shape[-1], head_size, str(args[0].dtype).split(".")[-1])
    ctx.mark_non_differentiable(output[1])


@torch.library.custom_op(
    "flashrwkv2::tmix_readout_backward", mutates_args=(),
    schema="(Tensor dy, Tensor[] saved, int head_size, bool[] needed) -> Tensor?[]",
)
def _compiled_readout_vjp(dy, saved, head_size, needed):
    ctx = _AutogradContext(saved_tensors=saved, needs_input_grad=(*needed, False, False),
                           options=(saved[0].shape[-1], head_size, str(saved[0].dtype).split(".")[-1]))
    return list(_Readout.backward(ctx, dy)[:8])


@_compiled_readout_vjp.register_fake
def _compiled_readout_vjp_fake(dy, saved, head_size, needed):
    return [None if i in (4, 5, 6) and not needed[i] else torch.empty_like(t) for i, t in enumerate(saved[:8])]


def _compiled_readout_backward(ctx, dy, unused_stats):
    return (*_compiled_readout_vjp(dy, list(ctx.saved_tensors), ctx.options[1], list(ctx.needs_input_grad[:8])), None, None, None)


_compiled_readout.register_autograd(_compiled_readout_backward, setup_context=_compiled_readout_context)


def readout(
    x: torch.Tensor,
    r: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    r_k: torch.Tensor,
    ln_weight: torch.Tensor,
    ln_bias: torch.Tensor,
    gate: torch.Tensor,
    head_size: int = 64,
    eps: float = 64e-5,
) -> torch.Tensor:
    """Compute BF16 preprojection readout with FP32 head ln and RKV res."""
    args = _readout_args(x, r, k, v, r_k, ln_weight, ln_bias, gate, head_size, eps)
    return _run_readout(args, head_size, eps).view_as(x)


def _run_readout(args, head_size, eps):
    if torch.compiler.is_compiling():
        save = torch.is_grad_enabled() and any(t.requires_grad for t in args)
        output, _ = _compiled_readout(*args, head_size, float(eps), save)
    elif torch.is_grad_enabled() and any(t.requires_grad for t in args):
        output = _Readout.apply(*args, head_size, float(eps))
    else:
        group = _readout_group(*args, head_size, eps)
        output, _ = _prepared_forward(args[0], head_size, float(eps), False, group)(*args)
    return output


def _readout_args(x, r, k, v, r_k, ln_weight, ln_bias, gate, head_size, eps):
    if head_size not in (64, 128, 256) or x.ndim < 2 or x.numel() == 0 or x.shape[-1] % head_size:
        raise ValueError("readout expects nonempty [..., C] with head_size 64, 128, or 256")
    rows = (r, k, v, gate)
    affine = (r_k, ln_weight, ln_bias)
    if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("readout x must be CUDA bfloat16 or float32")
    if any(t.dtype != torch.bfloat16 or not t.is_cuda for t in (*rows, *affine)):
        raise ValueError("readout parameters must be CUDA bfloat16")
    if any(t.shape != x.shape for t in rows) or any(t.numel() != x.shape[-1] for t in affine):
        raise ValueError("readout rows must match x and affine parameters must have C elements")
    if any(not t.is_contiguous() or t.device != x.device for t in (x, *rows, *affine)):
        raise ValueError("readout inputs must be contiguous and share a device")
    if not torch.compiler.is_compiling() and (x.data_ptr() % (2 * x.element_size()) or any(t.data_ptr() % 4 for t in (*rows, *affine))):
        raise ValueError("readout inputs must be aligned for two-element vector access")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    c = x.shape[-1]
    return (
        x.view(-1, c), r.view(-1, c), k.view(-1, c), v.view(-1, c),
        r_k.view(c), ln_weight.view(c), ln_bias.view(c), gate.view(-1, c),
    )


def readout_fp8(
    x, r, k, v, r_k, ln_weight, ln_bias, gate, weight, weight_scale, head_size, w8a16_max_tokens,
    lora_a, lora_b, lora_scale, use_nora,
):
    from ..._internal.fp8 import use_w8a16, validate_weight, w8a8_linear, w8a16_linear
    from ..._internal.linear import adapter_linear, check_adapter_parameters

    eps = 64e-5
    args = _readout_args(x, r, k, v, r_k, ln_weight, ln_bias, gate, head_size, eps)
    rows, channels = x.shape
    validate_weight(weight, weight_scale, x, "output_weight")
    lora_scale = check_adapter_parameters(lora_a, lora_b, lora_scale, weight, x.device)
    if use_w8a16(rows, w8a16_max_tokens):
        prelinear = _run_readout(args, head_size, eps)
        base = w8a16_linear(prelinear, weight, weight_scale)
    else:
        padded_rows = (rows + 15) // 16 * 16
        quantized = x.new_empty((padded_rows, channels), dtype=torch.float8_e4m3fn)
        scales = x.new_empty((padded_rows, 1), dtype=torch.float32)
        save_prelinear = lora_a is not None
        prelinear = x.new_empty((rows if save_prelinear else 0, channels), dtype=torch.bfloat16)
        _fp8_forward(channels, head_size, eps, str(x.dtype).split(".")[-1], save_prelinear)(
            *args, quantized, scales, prelinear,
        )
        base = w8a8_linear(quantized, scales, weight, weight_scale, rows)

    if lora_a is None:
        return base
    return adapter_linear(
        prelinear, weight, lora_a, lora_b, lora_scale, use_nora, base_result=base, _validated=True,
    )
