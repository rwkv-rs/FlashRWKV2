# SPDX-License-Identifier: MIT
"""Shared BF16 projections for training, prefill, and decode.

Weights use PyTorch's [out_features, in_features] layout. Each output follows
the same increasing-K sequence of BF16 MMA instructions with FP32 accumulators.
Tuning changes output tiling and copy pipelining, never MMA K tiling or split-K.
"""

import ctypes as ct
import math
import sys
from functools import cache, lru_cache
from numbers import Real
from weakref import finalize

import torch
from torch.autograd.function import once_differentiable
from torch.utils.weak import WeakIdKeyDictionary

from .execution import _AutogradContext, _fixed_strategy_device, device_class, workload_bucket

_PASS_CONFIG = {"tl.disable_wgmma": True, "tl.enable_fast_math": False}
_DEFAULT_CONFIG = (16, 64, 2, 32)
_TUNED_CONFIGS = {}
_COMPILED_KERNELS = {}
# WeakKeyDictionary compares tensor keys elementwise. Use PyTorch's identity variant.
_FROZEN_WEIGHTS_FP32 = WeakIdKeyDictionary()


def _matmul_program(
    outputs,
    channels,
    output_dtype,
    bias_dtype,
    has_bias,
    config,
    weight_strides=None,
    input_major=False,
    no_set_max_nreg=False,
    dynamic_k=False,
    aligned_k=True,
):
    import tilelang.language as T

    rows = T.dynamic("rows")
    if dynamic_k:
        channels = T.dynamic("reduction")
    block_m, block_n, stages, copy_k = config
    block_k = 32
    weight_shape = (channels, outputs) if input_major else (outputs, channels)
    weight_strides = (weight_shape[1], 1) if weight_strides is None else weight_strides

    @T.prim_func
    def matmul(
        X: T.Tensor((rows, channels), T.bfloat16),
        W: T.StridedTensor(weight_shape, weight_strides, T.bfloat16),
        Bias: T.StridedTensor(
            (outputs,) if has_bias else weight_shape,
            (1,) if has_bias else weight_strides,
            bias_dtype,
        ),
        Y: T.Tensor((rows, outputs), output_dtype),
    ):
        if dynamic_k and aligned_k and copy_k == 32:
            # Preserve vectorized row loads when the reduction stride is dynamic.
            T.assume(channels % 32 == 0)
        with T.Kernel(
            T.ceildiv(outputs, block_n),
            T.ceildiv(rows, block_m),
            threads=min(256, max(128, block_m), block_n * 4),
        ) as (bn, bm):
            if no_set_max_nreg:
                T.no_set_max_nreg()
            xs = T.alloc_shared((block_m, copy_k), T.bfloat16)
            ws = T.alloc_shared(
                (copy_k, block_n) if input_major else (block_n, copy_k), T.bfloat16
            )
            acc = T.alloc_fragment((block_m, block_n), T.float32)
            T.clear(acc)
            for k in T.Pipelined(T.ceildiv(channels, copy_k), num_stages=stages):
                T.copy(X[bm * block_m, k * copy_k], xs)
                if input_major:
                    T.copy(W[k * copy_k, bn * block_n], ws)
                else:
                    T.copy(W[bn * block_n, k * copy_k], ws)
                # Each copy contains consecutive canonical 32-K MMA groups.
                for inner in T.unroll(copy_k // block_k):
                    if not dynamic_k or k * copy_k + inner * block_k < channels:
                        if input_major:
                            T.gemm(
                                xs[:, inner * block_k : (inner + 1) * block_k],
                                ws[inner * block_k : (inner + 1) * block_k, :],
                                acc,
                                policy=T.GemmWarpPolicy.FullCol,
                            )
                        else:
                            T.gemm(
                                xs[:, inner * block_k : (inner + 1) * block_k],
                                ws[:, inner * block_k : (inner + 1) * block_k],
                                acc,
                                transpose_B=True,
                                policy=T.GemmWarpPolicy.FullCol,
                            )
            for i, j in T.Parallel(block_m, block_n):
                if bm * block_m + i < rows and bn * block_n + j < outputs:
                    if has_bias:
                        Y[bm * block_m + i, bn * block_n + j] = acc[i, j] + T.cast(
                            Bias[bn * block_n + j], T.float32
                        )
                    else:
                        Y[bm * block_m + i, bn * block_n + j] = acc[i, j]

    return matmul


def _compile_spec(
    outputs,
    channels,
    output_dtype,
    bias_dtype,
    has_bias,
    config,
    weight_strides,
    input_major,
    arch,
    dynamic_k=False,
    aligned_k=True,
):
    pass_configs = _PASS_CONFIG
    if arch // 10 == 12:
        # Keep SM12x copies and MMA consumers in one CTA synchronization domain.
        pass_configs = {**pass_configs, "tl.disable_warp_specialized": True}
    weight_width = outputs if input_major else channels
    strides = weight_strides or (weight_width, 1)
    if not aligned_k or channels % 2 or weight_width % 2 or strides[0] % 2 or strides[1] != 1:
        # cp.async requires at least two adjacent BF16 elements. Scalar tails
        # and odd/noncontiguous strides use synchronous copies in the same
        # pipeline; disable both automatic injection and pipeline planning.
        pass_configs = {
            **pass_configs,
            "tl.enable_async_copy": False,
            "tirx.use_async_copy": False,
        }
    return (
        _matmul_program(
            outputs,
            channels,
            output_dtype,
            bias_dtype,
            has_bias,
            config,
            weight_strides,
            input_major,
            # SM12x supports TMA but not CTA register reconfiguration.
            no_set_max_nreg=arch // 10 == 12,
            dynamic_k=dynamic_k,
            aligned_k=aligned_k,
        ),
        {
            "out_idx": [3],
            "target": {"kind": "cuda", "arch": f"sm_{arch}a" if arch == 90 else f"sm_{arch}"},
            "pass_configs": pass_configs,
        },
    )


def _compiled(*key):
    import tilelang

    if key not in _COMPILED_KERNELS:
        program, options = _compile_spec(*key)
        _COMPILED_KERNELS[key] = tilelang.compile(program, **options)
    return _COMPILED_KERNELS[key]


def _dtype_name(dtype):
    return "bfloat16" if dtype == torch.bfloat16 else "float32"


def _key(x, weight, output_dtype, bias=None):
    return (
        device_class(x.device),
        workload_bucket(x.shape[0]),
        weight.shape[0],
        x.shape[1],
        weight.stride(),
        output_dtype,
        None if bias is None else bias.dtype,
    )


def _aligned(tensor):
    # Contiguous views can still start at an unaligned storage offset. Both
    # TMA and the vectorized cp.async copies require 16-byte global alignment.
    return tensor if tensor.data_ptr() % 16 == 0 else tensor.clone()


def _projection_tiles(outputs, num_sms, *, dynamic_k=False):
    columns = max((n + 127) // 128 for n in outputs)
    if columns <= 4:
        tiles = ((64, 64), (32, 32), (16, 32), (16, 16))
    elif columns >= num_sms and not dynamic_k:
        # Columns alone fill the device: reuse each weight across more rows.
        tiles = ((256, 64), (128, 64), (64, 64), (32, 64))
    else:
        tiles = ((128, 128), (64, 128), (64, 64), (32, 64))
    # Bound the accumulator footprint across grouped projection branches.
    return tuple((m, n) for m, n in tiles if len(outputs) == 1 or m * n <= 8192)


def _projection_config(rows, channels, outputs, device, *, aligned_k=True):
    """Choose output tiles by CTA coverage; K MMA groups remain canonical."""
    props = torch.cuda.get_device_properties(device)
    tiles = (
        ((16, n) for n in (128, 64, 32, 16))
        if rows <= 16
        else _projection_tiles(outputs, props.multi_processor_count, dynamic_k=channels is None)
    )
    limit = max(16, 1 << (max(1, rows) - 1).bit_length())
    legal = tuple((m, n) for m, n in tiles if m <= limit)
    m, n = next(
        (
            tile
            for tile in legal
            if math.ceil(rows / tile[0]) * sum(math.ceil(o / tile[1]) for o in outputs)
            >= props.multi_processor_count
        ),
        legal[-1],
    )
    dynamic = channels is None
    columns = max((o + 127) // 128 for o in outputs)
    if dynamic:
        # A copy covers one canonical MMA group, including the final group.
        cap = 32
    elif m == 16:
        cap = 512 if columns <= 4 else 256
    elif columns >= props.multi_processor_count and m <= 128:
        cap = 128
    else:
        cap = 64 if m * n >= 4096 else 128
    stages = 1 if dynamic and not aligned_k else 2
    span = next(
        k
        for k in (512, 256, 128, 64, 32)
        if k <= cap
        and (dynamic or k == 32 or all(c % k == 0 for c in channels))
        and (m + n) * stages * k * 2 <= props.shared_memory_per_block_optin
    )
    return m, n, stages, span


def _fixed_projection_config(x, weight):
    if _fixed_strategy_device(device_class(x.device)) and weight.stride() in (
        (x.shape[1], 1),
        (1, weight.shape[0]),
    ):
        return _projection_config(
            x.shape[0], (x.shape[1],), (weight.shape[0],), x.device
        )
    return None


def _large_dense(x, weight, shared_ffn=False):
    device = device_class(x.device)[1:]
    return (
        x.shape[0] <= 512
        and min(weight.shape) >= 2048
        and (
            (device == (12, 0, 188) and x.shape[0] >= 128)
            or (shared_ffn and device == (12, 1, 48) and x.shape[0] >= 64 and weight.is_contiguous())
        )
        and sys.platform == "linux"
        and torch.version.cuda.startswith("13.")
        and weight.stride() in ((weight.shape[1], 1), (1, weight.shape[0]))
        and weight.shape[0] % 64 == weight.shape[1] % 64 == 0
    )


class _LtHeuristicResult(ct.Structure):
    # cublasLtMatmulHeuristicResult_t in cublasLt.h.
    _fields_ = [
        ("algo", ct.c_uint64 * 8),
        ("workspaceSize", ct.c_size_t),
        ("state", ct.c_int),
        ("wavesCount", ct.c_float),
        ("reserved", ct.c_int * 4),
    ]


def _lt_check(status):
    if status:
        raise RuntimeError(f"cuBLASLt failed with status {status}")


def _lt_create(create, destroy, *args):
    handle = ct.c_void_p()
    _lt_check(create(ct.byref(handle), *args))
    finalize(handle, destroy, ct.c_void_p(handle.value))
    return handle


@cache
def _lt_context(device):
    lib = ct.CDLL(f"libcublasLt.so.{torch.version.cuda.split('.')[0]}")
    return lib, _lt_create(lib.cublasLtCreate, lib.cublasLtDestroy)


@lru_cache(maxsize=256)
def _lt_plan(device, rows, outputs, channels, input_major, dtype, transpose_x):
    # Keep precision and reduction policy local to this operation,
    # independent of concurrent PyTorch matmuls and autocast.
    lib, handle = _lt_context(device)
    op = _lt_create(
        lib.cublasLtMatmulDescCreate, lib.cublasLtMatmulDescDestroy, 68, 0
    )  # CUBLAS_COMPUTE_32F, CUDA_R_32F
    if not input_major:
        # CUBLASLT_MATMUL_DESC_TRANSA = CUBLAS_OP_T
        _lt_check(lib.cublasLtMatmulDescSetAttribute(op, 3, ct.byref(ct.c_int(1)), 4))
    if transpose_x:
        # CUBLASLT_MATMUL_DESC_TRANSB = CUBLAS_OP_T
        _lt_check(lib.cublasLtMatmulDescSetAttribute(op, 4, ct.byref(ct.c_int(1)), 4))

    def layout(m, n):
        return _lt_create(
            lib.cublasLtMatrixLayoutCreate,
            lib.cublasLtMatrixLayoutDestroy,
            0 if dtype == torch.float32 else 14,  # CUDA_R_32F or CUDA_R_16BF
            ct.c_uint64(m),
            ct.c_uint64(n),
            ct.c_int64(m),
        )

    # Column-major Y^T = W X^T. Both weight layouts are zero-copy.
    a = layout(outputs, channels) if input_major else layout(channels, outputs)
    b = layout(rows, channels) if transpose_x else layout(channels, rows)
    d = layout(outputs, rows)
    pref = _lt_create(lib.cublasLtMatmulPreferenceCreate, lib.cublasLtMatmulPreferenceDestroy)
    # REDUCTION_SCHEME_MASK = NONE (no split-K), zero workspace, and the
    # minimum A/B/C/D alignment guaranteed by _aligned and the allocator.
    for attr, value in ((3, 0), (5, 16), (6, 16), (7, 16), (8, 16)):
        _lt_check(lib.cublasLtMatmulPreferenceSetAttribute(pref, attr, ct.byref(ct.c_uint(value)), 4))
    result, count = _LtHeuristicResult(), ct.c_int()
    _lt_check(lib.cublasLtMatmulAlgoGetHeuristic(handle, op, a, b, d, d, pref, 1, ct.byref(result), ct.byref(count)))
    if not count.value:
        raise RuntimeError(f"cuBLASLt found no unsplit projection for {dtype}")
    _lt_check(result.state)
    return lib.cublasLtMatmul, handle, op, a, b, d, result.algo


def _lt_linear(x, weight):
    if x.dtype == torch.float32:
        x, weight = _aligned(x), _aligned(weight)
    with torch.cuda.device(x.device):
        rows, outputs = x.shape[0], weight.shape[0]
        run, handle, op, a, b, d, algo = _lt_plan(
            x.device, rows, outputs, x.shape[1], weight.stride(0) == 1, x.dtype, not x.is_contiguous()
        )
        y = x.new_empty((rows, outputs))
        out = ct.c_void_p(y.data_ptr())
        _lt_check(
            run(
                handle,
                op,
                ct.byref(ct.c_float(1)),
                ct.c_void_p(weight.data_ptr()),
                a,
                ct.c_void_p(x.data_ptr()),
                b,
                ct.byref(ct.c_float(0)),
                out,
                d,
                out,
                d,
                algo,
                None,
                ct.c_size_t(0),
                ct.c_void_p(torch.cuda.current_stream().cuda_stream),
            )
        )
        return y


def _forward(x, weight, bias, output_dtype, config=None, *, dynamic_k=False, shared_ffn=False):
    x, weight = _aligned(x), _aligned(weight)
    bias = None if bias is None else _aligned(bias)
    info = device_class(x.device)
    dynamic_k = dynamic_k and _fixed_strategy_device(info)
    aligned_k = x.shape[1] % 32 == 0
    automatic = config is None
    fixed = None
    if automatic:
        selection_key = _key(x, weight, output_dtype, bias)
        if (
            not dynamic_k
            and bias is None
            and output_dtype == torch.bfloat16
            and selection_key not in _TUNED_CONFIGS
        ):
            if (
                shared_ffn and info[1:] == (12, 0, 188) and 32 < x.shape[0] <= 128
                and x.is_contiguous() and weight.is_contiguous()
                and weight.shape in ((2048, 4096), (4096, 2048))
            ):
                # Smaller shared-expert tiles increase CTA coverage without splitting K.
                if weight.shape[0] == 2048:
                    fixed = (32, 32, 4, 128) if x.shape[0] <= 64 else (32, 64, 4, 64)
                else:
                    fixed = (32, 64, 4, 64) if x.shape[0] <= 64 else (64, 64, 3, 64)
            elif _large_dense(x, weight, shared_ffn):
                return _lt_linear(x, weight)
        fixed = fixed or (
            _projection_config(
                x.shape[0], None, (weight.shape[0],), x.device, aligned_k=aligned_k
            )
            if dynamic_k
            else _fixed_projection_config(x, weight)
        )

        if dynamic_k:
            selection_key = (
                *selection_key[:3],
                0,
                *selection_key[4:],
                "dynamic_k",
                aligned_k,
            )
        config = _TUNED_CONFIGS.get(selection_key, fixed)
        if config is None:
            config = _projection_config(
                x.shape[0], (x.shape[1],), (weight.shape[0],), x.device
            )
    input_major = weight.stride(0) == 1
    physical_weight = weight.t() if input_major else weight
    key = (
        weight.shape[0],
        0 if dynamic_k else x.shape[1],
        _dtype_name(output_dtype),
        _dtype_name(bias.dtype) if bias is not None else "bfloat16",
        bias is not None,
        config,
        None if dynamic_k else physical_weight.stride(),
        input_major,
        info[1] * 10 + info[2],
    ) + ((True, aligned_k) if dynamic_k else ())
    kernel = _compiled(*key)
    return kernel(x, physical_weight, physical_weight if bias is None else bias)


def linear_weight_vjp_fp32(dy, x, *, out=None):
    """Return unrounded [out,in] gradients for FP32 accumulation across chunks.

    BF16 upstream values keep the same MMA arithmetic as ``linear.backward``.
    FP32 logits gradients retain their full input precision. Passing ``out``
    accumulates into an FP32 buffer; FP32 GEMMs then avoid a full-size temporary.
    """
    if dy.dtype == torch.bfloat16:
        partial = _forward(dy.t().contiguous(), x.t(), None, torch.float32, dynamic_k=True)
        return partial if out is None else out.add_(partial)
    if out is None:
        return torch.mm(dy.t(), x.float())
    return out.addmm_(dy.t(), x.float())


def _cached_frozen_weight_fp32(weight: torch.Tensor) -> torch.Tensor:
    key = (weight._version, weight.device, weight.shape)
    entry = _FROZEN_WEIGHTS_FP32.get(weight)
    if entry is not None and entry[:3] == key:
        return entry[3]
    fp32 = weight.detach().float()
    _FROZEN_WEIGHTS_FP32[weight] = (*key, fp32)
    return fp32


def linear_input_vjp(dy, weight, *, weight_fp32: torch.Tensor | None = None):
    """Return the BF16 input VJP, preserving the individual linear cast edge."""
    dy = dy.contiguous()
    if dy.dtype == torch.bfloat16:
        return _forward(dy, weight.t(), None, torch.bfloat16)
    return torch.mm(dy, weight.float() if weight_fp32 is None else weight_fp32).to(torch.bfloat16)


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, output_dtype, shared_ffn):
        ctx.save_for_backward(x, weight)
        ctx.bias_dtype = None if bias is None else bias.dtype
        return _forward(x, weight, bias, output_dtype, shared_ffn=shared_ffn)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        x, weight = ctx.saved_tensors
        dy = grad_output.contiguous()
        dx = dw = db = None
        if ctx.needs_input_grad[0]:
            dx = linear_input_vjp(dy, weight)
        if ctx.needs_input_grad[1]:
            if dy.dtype == torch.bfloat16:
                # Preserve the fused BF16 store for an ordinary unchunked VJP.
                dw = _forward(dy.t().contiguous(), x.t(), None, weight.dtype, dynamic_k=True)
            else:
                dw = linear_weight_vjp_fp32(dy, x).to(weight.dtype)
        if ctx.needs_input_grad[2]:
            db = dy.float().sum(dim=0).to(ctx.bias_dtype)
        return dx, dw, db, None, None


@torch.library.custom_op("flashrwkv2::_linear_forward", mutates_args=())
def _compiled_linear(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None,
    output_dtype: torch.dtype, shared_ffn: bool,
) -> torch.Tensor:
    return _forward(x, weight, bias, output_dtype, shared_ffn=shared_ffn)


@_compiled_linear.register_fake
def _compiled_linear_fake(x, weight, bias, output_dtype, shared_ffn):
    return x.new_empty((x.shape[0], weight.shape[0]), dtype=output_dtype)


def _compiled_linear_context(ctx, inputs, output):
    x, weight, bias, _, _ = inputs
    ctx.save_for_backward(x, weight)
    ctx.bias_dtype = None if bias is None else bias.dtype


@torch.library.custom_op(
    "flashrwkv2::_linear_backward", mutates_args=(),
    schema="(Tensor dy, Tensor x, Tensor weight, ScalarType? bias_dtype, bool[] needed) -> (Tensor?, Tensor?, Tensor?)",
)
def _compiled_linear_vjp(
    dy: torch.Tensor, x: torch.Tensor, weight: torch.Tensor,
    bias_dtype: torch.dtype | None, needed: list[bool],
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    ctx = _AutogradContext(saved_tensors=(x, weight), bias_dtype=bias_dtype,
                          needs_input_grad=(*needed, False))
    return _Linear.backward(ctx, dy)[:3]


@_compiled_linear_vjp.register_fake
def _compiled_linear_vjp_fake(dy, x, weight, bias_dtype, needed):
    return (torch.empty_like(x) if needed[0] else None,
            weight.new_empty(weight.shape) if needed[1] else None,
            x.new_empty(weight.shape[0], dtype=bias_dtype) if needed[2] else None)


def _compiled_linear_backward(ctx, dy):
    return (*_compiled_linear_vjp(dy, *ctx.saved_tensors, ctx.bias_dtype,
                                 list(ctx.needs_input_grad[:3])), None, None)


_compiled_linear.register_autograd(_compiled_linear_backward, setup_context=_compiled_linear_context)


@cache
def _adapter_kernel(outputs, dtype, scale, arch):
    import tilelang
    import tilelang.language as T

    rows = T.dynamic("rows")

    @T.prim_func
    def epilogue(
        Base: T.Tensor((rows, outputs), dtype),
        Update: T.Tensor((rows, outputs), T.float32),
        Y: T.Tensor((rows, outputs), dtype),
    ):
        with T.Kernel(T.ceildiv(rows * outputs, 256), threads=128) as block:
            for i in T.Parallel(256):
                index = block * 256 + i
                if index < rows * outputs:
                    row, col = index // outputs, index % outputs
                    delta = T.ieee_mul(Update[row, col], T.float32(scale))
                    Y[row, col] = T.ieee_add(T.cast(Base[row, col], T.float32), delta)

    return tilelang.compile(
        epilogue,
        out_idx=[2],
        target={"kind": "cuda", "arch": f"sm_{arch}a" if arch == 90 else f"sm_{arch}"},
        pass_configs=_PASS_CONFIG,
    )


class _AdapterAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, base, update, scale):
        ctx.scale = scale
        rows = base.reshape(-1, base.shape[-1])
        major, minor = torch.cuda.get_device_capability(base.device)
        result = _adapter_kernel(
            rows.shape[1], _dtype_name(base.dtype), scale, major * 10 + minor
        )(rows, update.reshape_as(rows))
        return result.reshape_as(base)

    @staticmethod
    def backward(ctx, dy):
        return dy, dy.float() * ctx.scale, None


@cache
def _nora_kernel(rank, channels, dtype, strides, backward, arch):
    import tilelang
    import tilelang.language as T

    @T.prim_func
    def normalize(
        A: T.StridedTensor((rank, channels), strides, dtype),
        DY: T.Tensor((rank, channels), T.bfloat16),
        Inverse: T.Tensor((channels,), T.float32),
        Norm: T.Tensor((channels,), T.float32),
        Out: T.Tensor((rank, channels), dtype if backward else T.bfloat16),
    ):
        with T.Kernel(T.ceildiv(channels, 128), threads=128) as bc:
            total = T.alloc_fragment((128,), T.float32)
            T.clear(total)
            for r in T.serial(rank):
                for j in T.Parallel(128):
                    col = bc * 128 + j
                    if col < channels:
                        value = T.cast(A[r, col], T.float32)
                        if backward:
                            total[j] = T.ieee_fmaf(
                                T.cast(DY[r, col], T.float32), value, total[j]
                            )
                        else:
                            total[j] = T.ieee_fmaf(value, value, total[j])
            for j in T.Parallel(128):
                col = bc * 128 + j
                if col < channels:
                    if backward:
                        inv = Inverse[col]
                        total[j] = T.if_then_else(
                            Norm[col] > 0.0,
                            total[j] * inv * inv / Norm[col],
                            0.0,
                        )
                    else:
                        norm = T.sqrt(total[j])
                        inv = T.ieee_fdiv(1.0, T.ieee_add(norm, 1.0e-6))
                        Norm[col] = norm
                        Inverse[col] = inv
                        total[j] = inv
            for r in T.serial(rank):
                for j in T.Parallel(128):
                    col = bc * 128 + j
                    if col < channels:
                        value = T.cast(A[r, col], T.float32)
                        if backward:
                            Out[r, col] = (
                                T.cast(DY[r, col], T.float32) * Inverse[col]
                                - value * total[j]
                            )
                        else:
                            Out[r, col] = value * total[j]

    return tilelang.compile(
        normalize,
        target={"kind": "cuda", "arch": f"sm_{arch}a" if arch == 90 else f"sm_{arch}"},
        pass_configs=_PASS_CONFIG,
    )


def nora_forward(a):
    """Return the common normalized BF16 A and its FP32 inverse/norm for a VJP."""
    normalized = torch.empty(a.shape, device=a.device, dtype=torch.bfloat16)
    inverse = torch.empty(a.shape[1], device=a.device, dtype=torch.float32)
    norm = torch.empty_like(inverse)
    major, minor = torch.cuda.get_device_capability(a.device)
    _nora_kernel(*a.shape, _dtype_name(a.dtype), a.stride(), False, major * 10 + minor)(
        a, normalized, inverse, norm, normalized
    )
    return normalized, inverse, norm


def nora_backward(dy, a, inverse, norm):
    """Apply NoRA's VJP after one BF16 rounding of the complete normalized-A VJP.

    A chunked owner passes its FP32 accumulated ``dy`` here only after all token
    chunks have contributed. The result has the original master parameter dtype.
    """
    da = torch.empty(a.shape, device=a.device, dtype=a.dtype)
    major, minor = torch.cuda.get_device_capability(a.device)
    _nora_kernel(*a.shape, _dtype_name(a.dtype), a.stride(), True, major * 10 + minor)(
        a, dy.to(torch.bfloat16).contiguous(), inverse, norm, da
    )
    return da


class _NoRA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a):
        normalized, inverse, norm = nora_forward(a)
        ctx.save_for_backward(a, inverse, norm)
        return normalized

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        a, inverse, norm = ctx.saved_tensors
        return nora_backward(dy, a, inverse, norm)


@torch.library.custom_op("flashrwkv2::_adapter_add", mutates_args=())
def _compiled_adapter_add(base: torch.Tensor, update: torch.Tensor, scale: float) -> torch.Tensor:
    return _AdapterAdd.forward(_AutogradContext(), base, update, scale)


@_compiled_adapter_add.register_fake
def _compiled_adapter_add_fake(base, update, scale):
    return torch.empty_like(base)


def _compiled_adapter_context(ctx, inputs, output):
    ctx.scale = inputs[2]


_compiled_adapter_add.register_autograd(_AdapterAdd.backward, setup_context=_compiled_adapter_context)


@torch.library.custom_op("flashrwkv2::_nora_forward", mutates_args=())
def _compiled_nora(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return nora_forward(a)


@_compiled_nora.register_fake
def _compiled_nora_fake(a):
    return a.new_empty(a.shape, dtype=torch.bfloat16), a.new_empty(a.shape[1], dtype=torch.float32), a.new_empty(a.shape[1], dtype=torch.float32)


def _compiled_nora_context(ctx, inputs, output):
    ctx.save_for_backward(inputs[0], output[1], output[2])
    ctx.mark_non_differentiable(output[1], output[2])


@torch.library.custom_op("flashrwkv2::_nora_backward", mutates_args=())
def _compiled_nora_vjp(dy: torch.Tensor, a: torch.Tensor, inverse: torch.Tensor, norm: torch.Tensor) -> torch.Tensor:
    return nora_backward(dy, a, inverse, norm)


@_compiled_nora_vjp.register_fake
def _compiled_nora_vjp_fake(dy, a, inverse, norm):
    return a.new_empty(a.shape)


def _compiled_nora_backward(ctx, dy, unused_inverse, unused_norm):
    return _compiled_nora_vjp(dy, *ctx.saved_tensors)


_compiled_nora.register_autograd(_compiled_nora_backward, setup_context=_compiled_nora_context)


def linear(x, weight, bias=None, output_dtype=None):
    """Apply a common projection with BF16 operands and FP32 accumulation.

    ``output_dtype`` is BF16 by default; FP32 is available for logits and fused
    adapter epilogues. The first-order VJP uses the same rounded forward weights.
    Prepare nonfixed configurations before CUDA Graph capture.
    """
    if not x.is_cuda or not weight.is_cuda or weight.device != x.device:
        raise ValueError("linear operands must share a CUDA device")
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError("linear inputs and weights must be bfloat16")
    if (
        x.ndim < 2
        or weight.ndim != 2
        or x.shape[-1] != weight.shape[1]
        or x.numel() == 0
        or weight.numel() == 0
    ):
        raise ValueError(
            "linear expects x [...,in_features], weight [out_features,in_features]"
        )
    if output_dtype not in (None, torch.bfloat16, torch.float32):
        raise ValueError("linear output_dtype must be bfloat16 or float32")
    if bias is not None and (
        bias.shape != (weight.shape[0],)
        or bias.device != x.device
        or bias.dtype not in (torch.bfloat16, torch.float32)
    ):
        raise ValueError("linear bias must be [out_features], BF16/FP32, on x's device")
    return _linear(x, weight, bias, output_dtype)


def _linear(x, weight, bias=None, output_dtype=None, *, shared_ffn=False):
    output_dtype = torch.bfloat16 if output_dtype is None else output_dtype
    operation = _compiled_linear if torch.compiler.is_compiling() else _Linear.apply
    result = operation(
        x.reshape(-1, x.shape[-1]).contiguous(),
        weight,
        None if bias is None else bias.contiguous(),
        output_dtype,
        shared_ffn,
    )
    return result.reshape(*x.shape[:-1], weight.shape[0])


def check_adapter_scale(scale):
    """Validate a public adapter multiplier before any stateful launch."""
    if not isinstance(scale, Real):
        raise TypeError("adapter scale must be a real number")
    value = float(scale)
    if not math.isfinite(value) or abs(value) > torch.finfo(torch.float32).max:
        raise ValueError("adapter scale must be finite and within the float32 range")
    return value


def check_adapter_parameters(a, b, scale, weight, device):
    if (a is None) != (b is None):
        raise ValueError("adapter A and B must be provided together")
    if a is None:
        return scale
    if (
        a.ndim != 2
        or a.shape[0] == 0
        or a.shape[1] != weight.shape[1]
        or b.shape != (weight.shape[0], a.shape[0])
        or a.device != device
        or b.device != device
        or a.dtype not in (torch.bfloat16, torch.float32)
        or b.dtype not in (torch.bfloat16, torch.float32)
    ):
        raise ValueError("adapter expects A [rank,in], B [out,rank], CUDA BF16/FP32")
    return check_adapter_scale(scale)


def adapter_linear(
    x,
    weight,
    a=None,
    b=None,
    scale=1.0,
    use_nora=False,
    output_dtype=None,
    *,
    base_result=None,
    _validated=False,
):
    """Project through a base weight and differentiable LoRA/NoRA parameters.

    NoRA normalizes A columns in FP32, with ``norm + 1e-6`` as in the existing
    training contract. Both modes round A/B and the intermediate features to
    BF16. The adapter's second projection, scaling and addition use FP32.
    """
    project = _linear if _validated else linear
    if not _validated:
        scale = check_adapter_parameters(a, b, scale, weight, x.device)
    if a is None:
        return (
            project(x, weight, output_dtype=output_dtype)
            if base_result is None
            else base_result
        )
    result = (
        project(x, weight, output_dtype=output_dtype)
        if base_result is None
        else base_result
    )
    if use_nora:
        normalized = _compiled_nora(a)[0] if torch.compiler.is_compiling() else _NoRA.apply(a)
    else:
        normalized = a.to(torch.bfloat16)
    features = project(x, normalized)
    update = project(features, b.to(torch.bfloat16), output_dtype=torch.float32)
    operation = _compiled_adapter_add if torch.compiler.is_compiling() else _AdapterAdd.apply
    return operation(result, update, scale)


def validate_head_loss_inputs(
    hidden, weight, targets, chunk_rows: int, *, fixed_vocab: int | None = None, allow_ignore: bool = False,
) -> None:
    """Validate BF16 hidden/weight and int64 targets shared by chunked LM-head losses."""
    from .state import check_cuda_condition

    for name, tensor in (("hidden", hidden), ("weight", weight)):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if tensor.dtype != torch.bfloat16 or not tensor.is_cuda or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous CUDA bfloat16")
    if not isinstance(targets, torch.Tensor):
        raise TypeError("targets must be a torch.Tensor")
    if targets.dtype != torch.int64 or not targets.is_cuda or not targets.is_contiguous():
        raise ValueError("targets must be contiguous CUDA int64")
    if hidden.ndim != 3 or hidden.numel() == 0:
        raise ValueError("hidden must have shape [B,T,C]")
    if fixed_vocab is not None:
        if weight.shape != (fixed_vocab, hidden.shape[-1]):
            raise ValueError(f"weight must have shape [{fixed_vocab},C]")
    elif weight.ndim != 2 or weight.shape[0] == 0 or weight.shape[1] != hidden.shape[-1]:
        raise ValueError("weight must have shape [V,C]")
    if targets.numel() != hidden.shape[0] * hidden.shape[1]:
        raise ValueError("targets must contain one token per hidden row")
    if hidden.device != weight.device or hidden.device != targets.device:
        raise ValueError("head loss tensors must share a device")
    vocab = fixed_vocab if fixed_vocab is not None else weight.shape[0]
    in_range = (targets >= 0) & (targets < vocab)
    if allow_ignore:
        check_cuda_condition(((targets == -100) | in_range).all(), "targets must be -100 or in [0,V)")
    else:
        check_cuda_condition(in_range.all(), f"targets must be in [0,{vocab})")
    if not isinstance(chunk_rows, int) or isinstance(chunk_rows, bool) or chunk_rows <= 0:
        raise ValueError("chunk_rows must be a positive integer")


def _head_chunks(total_rows, chunk_rows, valid_idx):
    if valid_idx is None:
        for start in range(0, total_rows, chunk_rows):
            yield start, min(start + chunk_rows, total_rows), None, None
        return

    # Token rows are the K dimension of parameter VJPs. Preserve their positions
    # within each original chunk, including the zero contributions of ignored rows.
    ends = torch.arange(chunk_rows, total_rows + chunk_rows, chunk_rows, device=valid_idx.device)
    start = 0
    for chunk, stop in enumerate(torch.searchsorted(valid_idx, ends).tolist()):
        if stop > start:
            offset = chunk * chunk_rows
            size = min(chunk_rows, total_rows - offset)
            indices = valid_idx[start:stop] - offset if stop - start < size else None
            yield start, stop, indices, size
            start = stop


def _head_parameter_vjp(dy, x, out, indices, size):
    if indices is not None:
        dy = dy.new_zeros((size, dy.shape[1])).index_copy_(0, indices, dy)
        x = x.new_zeros((size, x.shape[1])).index_copy_(0, indices, x)
    linear_weight_vjp_fp32(dy, x, out=out)


def chunked_head_backward(
    hidden, weight, a, b, scale, use_nora, chunk_rows, needs_grad, compute_dy, *, valid_idx=None, total_rows=None,
):
    """Run chunked LM-head VJP over rows with FP32 parameter/adapter accumulation."""
    need_x, need_w, _, need_a, need_b = needs_grad[:5]
    rows = hidden.view(-1, hidden.shape[-1])
    dx = torch.empty_like(rows) if need_x else None
    dw = torch.zeros_like(weight, dtype=torch.float32) if need_w else None
    da = torch.zeros_like(a, dtype=torch.float32) if need_a else None
    db = torch.zeros_like(b, dtype=torch.float32) if need_b else None
    a_compute = b_compute = inverse = column_norm = None
    if a is not None:
        if use_nora:
            a_compute, inverse, column_norm = nora_forward(a)
        else:
            a_compute = a.to(torch.bfloat16)
        b_compute = b.to(torch.bfloat16)
    weight_fp32 = None
    if need_x and weight.dtype != torch.float32:
        # Capture the cast itself when replay cannot recheck the weight version.
        weight_fp32 = (
            weight.float() if need_w or torch.cuda.is_current_stream_capturing() else _cached_frozen_weight_fp32(weight)
        )
    if valid_idx is None or not (need_w or need_a or need_b):
        total_rows, valid_idx = rows.shape[0], None
    for start, stop, indices, size in _head_chunks(total_rows, chunk_rows, valid_idx):
        x = rows[start:stop]
        dy = compute_dy(x, start, stop, a_compute, b_compute)
        if need_x:
            dx[start:stop] = linear_input_vjp(dy, weight, weight_fp32=weight_fp32)
        if need_w:
            _head_parameter_vjp(dy, x, dw, indices, size)
        if a is not None and (need_x or need_a or need_b):
            dy.mul_(scale)
            if need_b:
                _head_parameter_vjp(dy, linear(x, a_compute), db, indices, size)
            if need_x or need_a:
                dfeatures = linear_input_vjp(dy, b_compute)
                if need_x:
                    # Base and adapter input gradients each cross a BF16 edge.
                    dx[start:stop].add_(linear_input_vjp(dfeatures, a_compute))
                if need_a:
                    _head_parameter_vjp(dfeatures, x, da, indices, size)
        del dy
    if need_a:
        da = nora_backward(da, a, inverse, column_norm) if use_nora else da.to(torch.bfloat16).to(a.dtype)
    return (
        None if dx is None else dx.view_as(hidden),
        None if dw is None else dw.to(weight.dtype),
        None,
        da,
        None if db is None else db.to(torch.bfloat16).to(b.dtype),
    )
