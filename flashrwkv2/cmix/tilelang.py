# SPDX-License-Identifier: MIT
"""TileLang kernels for RWKV-7S packed MoE ChannelMix (inference and training)."""

import tilelang
import tilelang.language as T
import torch
from torch.autograd.function import once_differentiable

from .._internal.elementwise import sum_partials
from .._internal.linear import _aligned, _lt_linear, linear_input_vjp, linear_weight_vjp_fp32
from .._internal.linear import _forward as _linear_forward
from ..post_norm.tilelang import _normalize, _row_layout

_PASSES = {
    "tl.disable_wgmma": True,
    "tl.disable_warp_specialized": True,
    "tl.enable_fast_math": False,
}


@tilelang.jit(out_idx=[1, 2, 3])
def _nvfp4_decode_layout(id_dtype: str, experts: int):
    rows, capacity, blocks = T.dynamic("rows, capacity, blocks")

    @T.prim_func
    def layout(
        Id: T.Tensor((rows,), id_dtype),
        Padded: T.Tensor((experts + 1,), T.int32),
        Row: T.Tensor((rows,), T.int32),
        Scale: T.Tensor((rows,), T.int32),
        Slots: T.Tensor((capacity,), T.int32),
        Expert: T.Tensor((blocks,), T.int32),
    ):
        with T.Kernel(1, threads=256):
            counts = T.alloc_shared((256,), T.int32)
            offsets = T.alloc_shared((256,), T.int32)
            local = T.alloc_shared((256,), T.int32)
            T.clear(counts)
            for i in T.Parallel(256):
                if i < rows:
                    e = T.cast(Id[i], T.int32)
                    local[i] = T.atomic_add(counts[e], 1, return_prev=True)
            T.sync_threads()
            for i in T.Parallel(256):
                counts[i] = T.ceildiv(counts[i], 16) * 16
            T.cumsum(counts, offsets)
            for i in T.Parallel(256):
                if i < experts:
                    Padded[i] = offsets[i] - counts[i]
                if i == 0:
                    Padded[experts] = offsets[experts - 1]
            for i in T.Parallel(capacity):
                Slots[i] = rows
            T.sync_threads()
            for i in T.Parallel(256):
                if i < rows:
                    e = T.cast(Id[i], T.int32)
                    start = offsets[e] - counts[e]
                    Row[i] = start + local[i]
                    Scale[i] = ((start + e * 127) // 128) * 128 + local[i]
                    Slots[start + local[i]] = i
                    if local[i] % 16 == 0:
                        Expert[(start + local[i]) // 16] = e

    return layout


@tilelang.jit(out_idx=[4, 5])
def _nvfp4_layout(id_dtype: str, permute: bool, block_size: int):
    rows, offsets, capacity, blocks = T.dynamic("rows, offsets, capacity, blocks")

    @T.prim_func
    def layout(
        Id: T.Tensor((rows,), id_dtype),
        Indptr: T.Tensor((offsets,), T.int32),
        Padded: T.Tensor((offsets,), T.int32),
        Order: T.Tensor((rows if permute else 0,), T.int64),
        Row: T.Tensor((rows,), T.int32),
        Scale: T.Tensor((rows,), T.int32),
        Slots: T.Tensor((capacity,), T.int32),
        Expert: T.Tensor((blocks,), T.int32),
    ):
        with T.Kernel(T.ceildiv(rows, 128), threads=128) as block:
            for j in T.Parallel(128):
                i = block * 128 + j
                if i < rows:
                    e = T.cast(Id[i], T.int32)
                    local = i - Indptr[e]
                    start = Padded[e]
                    slot = T.cast(Order[i], T.int32) if permute else i
                    Row[slot] = start + local
                    Scale[slot] = ((start + e * 127) // 128) * 128 + local
                    Slots[start + local] = slot
                    if local % block_size == 0:
                        Expert[(start + local) // block_size] = e

    return layout


@tilelang.jit
def _pack_nvfp4_rows(width: int, top_k: int):
    rows, capacity, scale_capacity, tokens = T.dynamic("rows, capacity, scale_capacity, tokens")

    @T.prim_func
    def pack(
        Codes: T.Tensor((tokens, width * 8), T.uint8),
        Scales: T.Tensor((tokens, width), T.uint8),
        Row: T.Tensor((rows,), T.int32),
        ScaleRow: T.Tensor((rows,), T.int32),
        A: T.Tensor((capacity, width * 8), T.uint8),
        SF: T.Tensor((scale_capacity * width,), T.uint8),
    ):
        with T.Kernel(rows, threads=128) as slot:
            # CUTLASS SM12x stores 128 rows x 4 scale bytes per tile.
            for col in T.Parallel(width):
                m = ScaleRow[slot]
                idx = (m // 128) * (128 * width) + (col // 4) * 512 + (m % 32) * 16 + (m % 128 // 32) * 4 + col % 4
                SF[idx] = Scales[slot // top_k, col]
            for k in T.Parallel(width * 8):
                A[Row[slot], k] = Codes[slot // top_k, k]

    return pack


@tilelang.jit(out_idx=[4], compile_flags=["--fmad=false"])
def _unpack_nvfp4_rows(channels: int, top_k: int, dtype: str, add: bool):
    rows, capacity, tokens = T.dynamic("rows, capacity, tokens")

    @T.prim_func
    def unpack(
        Y: T.Tensor((capacity, channels), T.bfloat16),
        Scale: T.Tensor((tokens,), T.float32),
        Row: T.Tensor((rows,), T.int32),
        Adapter: T.Tensor((rows if add else 0, channels), T.float32),
        Out: T.Tensor((rows, channels), dtype),
    ):
        with T.Kernel(rows, T.ceildiv(channels, 512), threads=128) as (row, tile):
            for j in T.Parallel(512):
                k = tile * 512 + j
                if k < channels:
                    base = T.ieee_mul(T.cast(Y[Row[row], k], T.float32), Scale[row // top_k])
                    # Keep both dX branches wide through cancellation.
                    Out[row, k] = T.cast(T.ieee_add(base, Adapter[row, k]) if add else base, dtype)

    return unpack


@T.macro
def _expand_lora(H, B, Slots, hi, start, n, e, bm, bn, rows, R):
    # The short rank reduction fits in registers. Fuse FP32 multiply-adds into
    # the epilogue so neither the bottleneck nor B crosses a BF16 boundary.
    T.clear(hi)
    hs = T.alloc_shared((bm, 16), T.float32)
    bs = T.alloc_shared((bn, 16), T.float32)
    T.annotate_layout({
        hs: T.Layout((bm, 16), lambda i, j: (i, j ^ (i % 8 * 2))),
        bs: T.Layout((bn, 16), lambda i, j: (i, j ^ (i % 8 * 2))),
    })
    for r in T.serial(T.ceildiv(R, 16)):
        for i, j in T.Parallel(bm, 16):
            row = Slots[start + i]
            hs[i, j] = T.if_then_else(row < rows and r * 16 + j < R, H[row, r * 16 + j], T.float32(0))
        T.copy(B[e, n : n + bn, r * 16 : r * 16 + 16], bs)
        for k in T.unroll(16):
            for i, j in T.Parallel(bm, bn):
                hi[i, j] = T.fma(hs[i, k], bs[j, k], hi[i, j])


# PTX ISA, Block Scaling and MMA fragments for m16n8k64 on SM12x.
# https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#block-scaling
# The native base and both FP16 components share the same packed tile.
_NVFP4_MMA = r"""
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
namespace rwkv_fp4 {
using U = unsigned;
__device__ __forceinline__ U ld32(const void *p) { return *reinterpret_cast<const U *>(p); }
__device__ __forceinline__ void nvmm(float *c, U a0, U a1, U a2, U a3, U b0, U b1, U sa, U sb) {
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%12,%12}, {%11}, {%12,%12};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb), "h"((unsigned short)0));
}

// Each quad supplies two 16-value-block scale vectors for A and one for B.
// One warp owns a 16-column strip, with four FP32 accumulators per m16n8k64.
template <int K, int BM, int TOP = 1, int STRIDE = 128>
__device__ __forceinline__ void accumulate_nvfp4(const unsigned char *Q, const unsigned char *SF, const void *Wp,
                                                 const void *SWp, const int *Slots, int rows, int chunk, int n,
                                                 float *C) {
    auto W = (const unsigned char *)Wp, SW = (const unsigned char *)SWp;
    int t = threadIdx.x, warp = t / 32, g = (t / 4) % 8, l = t % 4;
#pragma unroll
    for (int tile = 0; tile < BM / 16; ++tile) {
        int m0 = Slots[g + 16 * tile], m1 = Slots[g + 8 + 16 * tile];
        if (m0 >= rows)
            m0 = 0;
        if (m1 >= rows)
            m1 = 0;
        m0 /= TOP;
        m1 /= TOP;
#pragma unroll
        for (int a = 0; a < 2; ++a) {
            auto *p = Q + (long long)m0 * (K / 2) + chunk * 64 + a * 32 + l * 4;
            auto *q = Q + (long long)m1 * (K / 2) + chunk * 64 + a * 32 + l * 4;
            U sa = ld32(SF + (long long)((l & 1) ? m1 : m0) * (K / 16) + chunk * 8 + a * 4);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                int v = warp * 16 + j * 8 + g;
                auto *r = W + v * (STRIDE / 2) + a * 32 + l * 4;
                U sb = ld32(SW + a * 512 + ((n + v) % 32) * 16 + ((n + v) % 128 / 32) * 4);
                nvmm(C + 8 * tile + j * 4, ld32(p), ld32(q), ld32(p + 16), ld32(q + 16), ld32(r), ld32(r + 16), sa, sb);
            }
        }
    }
}

// Each lane owns four E2M1 values from the same 16-value scale group.
// An E2M1 value times its E4M3 scale is exactly representable in both FP16 and BF16.
__device__ __forceinline__ void unpack(const void *wp, const void *sp, int n, void *dp) {
    int t = threadIdx.x, warp = t / 32, g = (t / 4) % 8, lane = t % 4;
    auto *dst = reinterpret_cast<__half2 *>(dp);
    auto *scales = reinterpret_cast<const __nv_fp8_e4m3 *>(sp);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        int v = warp * 16 + j * 8 + g;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            auto *w = static_cast<const unsigned char *>(wp) + v * 64 + k * 8 + lane;
            int s = (k >> 2) * 512 + (v % 32) * 16 + ((n + v) % 128 / 32) * 4 + k % 4;
            auto scale = __half2half2(__half(scales[s]));
#pragma unroll
            for (int z = 0; z < 2; ++z) {
                __half2 value = __nv_cvt_fp4x2_to_halfraw2(w[z * 4], __NV_E2M1);
                dst[k * 4 + j * 2 + z] = __hmul2(value, scale);
            }
        }
    }
}
} // namespace rwkv_fp4
"""


def _nvfp4_acc_layout(bm, bn):
    return T.Fragment(
        (bm, bn),
        forward_thread_fn=lambda i, j: (j // 16) * 32 + (i % 8) * 4 + j % 8 // 2,
        forward_index_fn=lambda i, j: i // 16 * 8 + j % 16 // 8 * 4 + i % 16 // 8 * 2 + j % 2,
    )


@T.macro
def _relu_squared_change(base, update, y, act, frozen):
    # Difference of squares without cancellation. Across the ReLU boundary
    # exactly one square contributes.
    return T.if_then_else(
        base > 0 and y > 0,
        T.ieee_mul(update, T.ieee_add(T.ieee_add(base, base), update)),
        T.ieee_add(act, -frozen),
    )


@tilelang.jit(out_idx=[12, 13, 14], pass_configs=_PASSES, compile_flags=["--fmad=false"])
def _nvfp4_up(K, N, top_k, R):
    bm, bn = 16, 32 if R else 64
    stride = 512 if R else K
    mma = f"rwkv_fp4::accumulate_nvfp4<{K},{bm},{top_k},{stride}>"
    acc_layout = _nvfp4_acc_layout(bm, bn)
    rows, E, cap, blocks = T.dynamic("rows,E,cap,blocks")

    @T.prim_func
    def kernel(
        Q: T.Tensor((rows, K // 2), T.uint8),
        S: T.Tensor((rows, K // 16), T.uint8),
        TS: T.Tensor((rows,), T.float32),
        W: T.Tensor((E, N, K // 2), T.uint8),
        SW: T.Tensor((E, N // 128, K // 64, 32, 16), T.uint8),
        GS: T.Tensor((E,), T.float32),
        Slots: T.Tensor((cap,), T.int32),
        Expert: T.Tensor((blocks,), T.int32),
        Count: T.Tensor((1,), T.int32),
        H: T.Tensor((rows * top_k, R), T.float32),
        B: T.Tensor((E, N, R), T.float32),
        Scale: T.float32,
        Out: T.Tensor((rows * top_k, N), T.float32),
        Frozen: T.Tensor((rows * top_k if R else 0, N), T.bfloat16),
        Change: T.Tensor((rows * top_k if R else 0, N), T.float32),
    ):
        with T.Kernel(blocks * (N // bn), threads=bn * 2, prelude=_NVFP4_MMA) as tile:
            start, n = tile // (N // bn) * bm, tile % (N // bn) * bn
            if start < Count[0]:
                e = T.alloc_var(T.int32, init=Expert[start // bm])
                T.assume(e >= 0)
                T.assume(e < E)
                base = T.alloc_fragment((bm, bn), T.float32)
                T.annotate_layout({base: acc_layout})
                T.clear(base)
                if R:
                    # Fetch full sectors of neighboring K blocks once per CTA.
                    # The warp still accumulates the same four 128-wide slices in order.
                    W4 = T.view(W, (E, N, K), dtype=T.float4_e2m1fn)
                    packed = T.alloc_shared((bn, 512), T.float4_e2m1fn)
                    scales = T.alloc_shared((8, 32, 16), T.uint8)
                    for tile_k in T.Pipelined(K // 512, num_stages=2):
                        T.copy(W4[e, n : n + bn, tile_k * 512 : (tile_k + 1) * 512], packed)
                        T.copy(SW[e, n // 128, tile_k * 8 : tile_k * 8 + 8, :, :], scales)
                        for j in T.unroll(4):
                            T.evaluate(
                                T.call_extern(
                                    "void",
                                    mma,
                                    Q.access_ptr("r"),
                                    S.access_ptr("r"),
                                    packed.access_ptr("r", offset=j * 128),
                                    scales.access_ptr("r", offset=j * 1024),
                                    Slots.access_ptr("r", offset=start),
                                    rows * top_k,
                                    tile_k * 4 + j,
                                    n,
                                    base.access_ptr("rw"),
                                )
                            )
                else:
                    for k in T.unroll(K // 128):
                        T.evaluate(
                            T.call_extern(
                                "void",
                                mma,
                                Q.access_ptr("r"),
                                S.access_ptr("r"),
                                W.access_ptr("r", offset=(e * N + n) * (K // 2) + k * 64),
                                SW.access_ptr("r", offset=((e * (N // 128) + n // 128) * (K // 64) + k * 2) * 512),
                                Slots.access_ptr("r", offset=start),
                                rows * top_k,
                                k,
                                n,
                                base.access_ptr("rw"),
                            )
                        )
                hi = T.alloc_fragment((bm, bn), T.float32)
                if R:
                    T.annotate_layout({hi: acc_layout})
                    _expand_lora(H, B, Slots, hi, start, n, e, bm, bn, rows * top_k, R)
                for i, j in T.Parallel(bm, bn):
                    s = Slots[start + i]
                    if s < rows * top_k:
                        u = T.cast(T.cast(base[i, j] * GS[e], T.bfloat16), T.float32) * TS[s // top_k]
                        if R:
                            update = T.ieee_mul(hi[i, j], Scale)
                            y = T.ieee_add(u, update)
                            v = T.max(y, T.float32(0))
                            a = T.max(u, T.float32(0))
                            act = T.ieee_mul(v, v)
                            frozen = T.ieee_mul(a, a)
                            Out[s, n + j] = act
                            Frozen[s, n + j] = frozen
                            Change[s, n + j] = _relu_squared_change(u, update, y, act, frozen)
                        else:
                            Out[s, n + j] = u

    return kernel


@T.macro
def _store_lora_change(value, peak, Parts, Scale, row, col):
    # Share one power of two across a routed row. Normalizing the peak
    # into [16384, 32768) preserves small FP16 rounding remainders.
    exponent = T.max(T.reinterpret(peak, "int32") >> 23, 15)
    inv = T.reinterpret((268 - exponent) << 23, "float32")
    scaled = T.ieee_mul(value, inv)
    high = T.cast(scaled, T.float16)
    Parts[0, row, col] = high
    Parts[1, row, col] = T.ieee_add(scaled, -T.cast(high, T.float32))
    if col == 0:
        Scale[row] = T.reinterpret((exponent - 14) << 23, "float32")


@tilelang.jit(
    out_idx=[1, 2], pass_configs={"tl.enable_fast_math": False}, compile_flags=["--fmad=false"]
)
def _split_lora_change(K):
    rows = T.dynamic("rows")

    @T.prim_func
    def kernel(
        Change: T.Tensor((rows, K), T.float32),
        Parts: T.Tensor((2, rows, K), T.float16),
        Scale: T.Tensor((rows,), T.float32),
    ):
        with T.Kernel(rows, threads=128) as row:
            x = T.alloc_fragment((K,), T.float32)
            peak = T.alloc_fragment((1,), T.float32)
            T.copy(Change[row, :], x)
            T.reduce_absmax(x, peak, dim=0)
            for j in T.Parallel(K):
                _store_lora_change(x[j], peak[0], Parts, Scale, row, j)

    return kernel


@T.macro
def _accumulate_change(xs, weight, accum, bm, bn):
    # Bound the Tensor Core accumulation chain to one K tile. Fold each
    # partial into the running FP32 result with round-to-nearest addition.
    partial = T.alloc_fragment((bm, bn), T.float32)
    T.gemm(xs, weight, partial, transpose_B=True, policy=T.GemmWarpPolicy.FullCol, clear_accum=True)
    for i, j in T.Parallel(bm, bn):
        accum[i, j] = T.ieee_add(accum[i, j], partial[i, j])


@tilelang.jit(out_idx=[11], pass_configs=_PASSES, compile_flags=["--fmad=false"])
def _fp8_lora_down(K, N, R, block_size):
    bm, bn, bk = 16, 64, 128
    rows, E, cap, blocks = T.dynamic("rows,E,cap,blocks")

    @T.prim_func
    def kernel(
        Frozen: T.Tensor((rows, K), T.float32),
        Change: T.Tensor((2, rows, K), T.float16),
        Rescale: T.Tensor((rows,), T.float32),
        W: T.Tensor((E, N, K), T.float8_e4m3fn),
        GS: T.Tensor((E,), T.float32),
        Slots: T.Tensor((cap,), T.int32),
        Expert: T.Tensor((blocks,), T.int32),
        Count: T.Tensor((1,), T.int32),
        H: T.Tensor((rows, R), T.float32),
        B: T.Tensor((E, N, R), T.float32),
        Scale: T.float32,
        Out: T.Tensor((rows, N), T.float32),
    ):
        with T.Kernel(T.ceildiv(cap, bm) * (N // bn), threads=128) as tile:
            start, n = tile // (N // bn) * bm, tile % (N // bn) * bn
            if start < Count[0]:
                e = Expert[start // block_size]
                packed = T.alloc_shared((bn, bk), T.float8_e4m3fn)
                base = T.alloc_shared((bm, bk), T.bfloat16)
                rem = T.alloc_shared((bm, bk), T.bfloat16)
                xs = T.alloc_shared((bm, bk), T.float16)
                low = T.alloc_shared((bm, bk), T.float16)
                wb = T.alloc_fragment((bn, bk), T.bfloat16)
                wh = T.alloc_fragment((bn, bk), T.float16)
                a0 = T.alloc_fragment((bm, bn), T.float32)
                a1 = T.alloc_fragment((bm, bn), T.float32)
                d0 = T.alloc_fragment((bm, bn), T.float32)
                d1 = T.alloc_fragment((bm, bn), T.float32)
                T.clear(a0)
                T.clear(a1)
                T.clear(d0)
                T.clear(d1)
                # Share a single E4M3 tile across the frozen and change products.
                for k in T.Pipelined(K // bk, num_stages=2):
                    T.copy(W[e, n : n + bn, k * bk : (k + 1) * bk], packed)
                    for i, j in T.Parallel(bm, bk):
                        slot = Slots[start + i]
                        value = T.if_then_else(slot < rows, Frozen[slot, k * bk + j], T.float32(0))
                        high = T.cast(value, T.bfloat16)
                        base[i, j] = high
                        rem[i, j] = T.ieee_add(value, -T.cast(high, T.float32))
                        xs[i, j] = T.if_then_else(slot < rows, Change[0, slot, k * bk + j], T.float16(0))
                        low[i, j] = T.if_then_else(slot < rows, Change[1, slot, k * bk + j], T.float16(0))
                    for i, j in T.Parallel(bn, bk):
                        wb[i, j] = T.cast(packed[i, j], T.bfloat16)
                        wh[i, j] = T.cast(packed[i, j], T.float16)
                    T.gemm(base, wb, a0, transpose_B=True, policy=T.GemmWarpPolicy.FullCol)
                    T.gemm(rem, wb, a1, transpose_B=True, policy=T.GemmWarpPolicy.FullCol)
                    _accumulate_change(xs, wh, d0, bm, bn)
                    T.gemm(low, wh, d1, transpose_B=True, policy=T.GemmWarpPolicy.FullCol)
                hi = T.alloc_fragment((bm, bn), T.float32)
                if R:
                    _expand_lora(H, B, Slots, hi, start, n, e, bm, bn, rows, R)
                for i, j in T.Parallel(bm, bn):
                    s = Slots[start + i]
                    if s < rows:
                        frozen = T.ieee_add(T.ieee_mul(a0[i, j], GS[e]), T.ieee_mul(a1[i, j], GS[e]))
                        change = T.ieee_mul(T.ieee_mul(T.ieee_add(d0[i, j], d1[i, j]), Rescale[s]), GS[e])
                        if R:
                            Out[s, n + j] = T.ieee_add(frozen, T.ieee_add(change, T.ieee_mul(hi[i, j], Scale)))
                        else:
                            Out[s, n + j] = T.ieee_add(frozen, change)

    return kernel


@tilelang.jit(
    out_idx=[15],
    pass_configs=_PASSES,
    compile_flags=["--fmad=false"],
)
def _nvfp4_lora_down(K, N, R):
    bm, bn = 16, 64
    mma = f"rwkv_fp4::accumulate_nvfp4<{K},{bm}>"
    acc_layout = _nvfp4_acc_layout(bm, bn)
    rows, E, cap, blocks = T.dynamic("rows,E,cap,blocks")

    @T.prim_func
    def kernel(
        Q: T.Tensor((rows, K // 2), T.uint8),
        S: T.Tensor((rows, K // 16), T.uint8),
        TS: T.Tensor((rows,), T.float32),
        W: T.Tensor((E, N, K // 2), T.uint8),
        SW: T.Tensor((E, N // 128, K // 64, 32, 16), T.float8_e4m3fn),
        GS: T.Tensor((E,), T.float32),
        Slots: T.Tensor((cap,), T.int32),
        Expert: T.Tensor((blocks,), T.int32),
        Count: T.Tensor((1,), T.int32),
        X: T.Tensor((rows, K), T.float16),
        Low: T.Tensor((rows, K), T.float16),
        Rescale: T.Tensor((rows,), T.float32),
        H: T.Tensor((rows, R), T.float32),
        B: T.Tensor((E, N, R), T.float32),
        Scale: T.float32,
        Out: T.Tensor((rows, N), T.float32),
    ):
        # Nearby row tiles often belong to the same expert. Reuse its packed
        # weight and B columns in L2 without changing the reduction order.
        with T.Kernel(T.ceildiv(T.min(cap // bm, rows), 4) * 4 * (N // bn), threads=bn * 2, prelude=_NVFP4_MMA) as tile:
            start = (tile // (4 * (N // bn)) * 4 + tile % 4) * bm
            n = tile // 4 % (N // bn) * bn
            if start < Count[0]:
                e = T.alloc_var(T.int32, init=Expert[start // bm])
                T.assume(e >= 0)
                T.assume(e < E)
                W4 = T.view(W, (E, N, K), dtype=T.float4_e2m1fn)
                packed = T.alloc_shared((bn, 128), T.float4_e2m1fn)
                scales = T.alloc_shared((2, 32, 16), T.float8_e4m3fn)
                xs = T.alloc_shared((bm, 128), T.float16)
                low = T.alloc_shared((bm, 128), T.float16)
                weights = T.alloc_fragment((bn, 128), T.float16)
                base = T.alloc_fragment((bm, bn), T.float32)
                T.annotate_layout({base: acc_layout})
                dhi = T.alloc_fragment((bm, bn), T.float32)
                dlo = T.alloc_fragment((bm, bn), T.float32)
                T.clear(base)
                T.clear(dhi)
                T.clear(dlo)
                for k in T.Pipelined(K // 128, num_stages=2):
                    T.copy(W4[e, n : n + bn, k * 128 : (k + 1) * 128], packed)
                    T.copy(SW[e, n // 128, k * 2 : k * 2 + 2, :, :], scales)
                    for i, j in T.Parallel(bm, 128, annotations={"parallel_prefer_async": True}):
                        slot = Slots[start + i]
                        xs[i, j] = T.if_then_else(slot < rows, X[slot, k * 128 + j], T.float16(0))
                        low[i, j] = T.if_then_else(slot < rows, Low[slot, k * 128 + j], T.float16(0))
                    T.evaluate(
                        T.call_extern(
                            "void",
                            "rwkv_fp4::unpack",
                            packed.access_ptr("r"),
                            scales.access_ptr("r"),
                            n,
                            weights.access_ptr("w"),
                        )
                    )
                    T.evaluate(
                        T.call_extern(
                            "void",
                            mma,
                            Q.access_ptr("r"),
                            S.access_ptr("r"),
                            packed.access_ptr("r"),
                            scales.access_ptr("r"),
                            Slots.access_ptr("r", offset=start),
                            rows,
                            k,
                            n,
                            base.access_ptr("rw"),
                        )
                    )
                    _accumulate_change(xs, weights, dhi, bm, bn)
                    T.gemm(low, weights, dlo, transpose_B=True, policy=T.GemmWarpPolicy.FullCol)
                hi = T.alloc_fragment((bm, bn), T.float32)
                if R:
                    _expand_lora(H, B, Slots, hi, start, n, e, bm, bn, rows, R)
                for i, j in T.Parallel(bm, bn):
                    s = Slots[start + i]
                    if s < rows:
                        frozen = T.cast(T.cast(base[i, j] * GS[e], T.bfloat16), T.float32) * TS[s]
                        change = T.ieee_mul(T.ieee_add(dhi[i, j], dlo[i, j]), Rescale[s])
                        change = T.ieee_mul(change, GS[e])
                        if R:
                            adapter = T.ieee_mul(hi[i, j], Scale)
                            Out[s, n + j] = T.ieee_add(frozen, T.ieee_add(change, adapter))
                        else:
                            Out[s, n + j] = T.ieee_add(frozen, change)

    return kernel


@tilelang.jit(
    pass_configs={"tl.enable_fast_math": False, "tl.disable_vectorize_256": True},
    compile_flags=["--fmad=false"],
)
def _prep_rows(channels: int, eps: float, save: bool, fp8: bool, decode: bool, wide: bool = False):
    stream = T.float32 if wide else T.bfloat16
    if fp8:
        from .._internal.fp8 import quantize_row, zero_quantized_row

    rows, slots, batch = T.dynamic("rows, slots, batch")
    block, threads, row_layout = _row_layout(channels, 1)
    shift_layout = T.Fragment(
        (block,),
        forward_thread_fn=lambda c: (c // 2) % threads,
        forward_index_fn=lambda c: c // (2 * threads) * 2 + c % 2,
    )

    @T.prim_func
    def kernel(
        X: T.Tensor((rows, channels), stream),
        Res: T.Tensor((rows, channels), stream),
        Weight: T.Tensor((channels,), T.bfloat16),
        Bias: T.Tensor((channels,), T.bfloat16),
        Mix: T.Tensor((channels,), T.bfloat16),
        Pool: T.Tensor((slots, channels), T.bfloat16),
        Indices: T.Tensor((rows if decode else batch,), T.int32),
        Status: T.Tensor((3,), T.int32),
        Saved: T.Tensor((rows if save else 0, channels), T.bfloat16),
        ResOut: T.Tensor((rows, channels), stream),
        Normed: T.Tensor((rows, channels), T.bfloat16),
        Flat: T.Tensor((rows if decode else 0, channels), T.bfloat16),
        FP8: T.Tensor((rows if fp8 else 0, channels), T.float8_e4m3fn),
        Scale: T.Tensor((rows if fp8 else 0, 1), T.float32),
    ):
        with T.Kernel(rows, threads=threads) as row:
            values = T.alloc_fragment((1, block), T.float32)
            centered = T.alloc_fragment((1, block), T.float32)
            square = T.alloc_fragment((1, block), T.float32)
            mean = T.alloc_fragment((1,), T.float32)
            variance = T.alloc_fragment((1,), T.float32)
            normalized = T.alloc_fragment((1, block), T.bfloat16)
            mixed = T.alloc_fragment((block,), T.float32)
            T.annotate_layout({
                values: row_layout, centered: row_layout, square: row_layout,
                normalized: row_layout, mixed: shift_layout,
            })
            if Status[0] == 0 and row < Status[2 if decode else 1]:
                for r, c in T.Parallel(1, block):
                    values[r, c] = 0
                    if c < channels:
                        values[r, c] = T.cast(T.cast(X[row, c], T.float32) + T.cast(Res[row, c], T.float32), stream)
                        ResOut[row, c] = values[r, c]
                _normalize(values, centered, square, mean, variance, Weight, Bias, normalized, channels, eps)
                for c in T.Parallel(block):
                    mixed[c] = 0
                    if c < channels:
                        Normed[row, c] = normalized[0, c]
                        if save:
                            Saved[row, c] = normalized[0, c]
                        if decode:
                            current = T.cast(normalized[0, c], T.float32)
                            previous = T.cast(Pool[Indices[row], c], T.float32)
                            mixed[c] = T.cast(current + (previous - current) * T.cast(Mix[c], T.float32), T.bfloat16)
                            Flat[row, c] = mixed[c]
                            Pool[Indices[row], c] = normalized[0, c]
                if fp8:
                    quantize_row(mixed, FP8, Scale, row, channels)
            else:
                for c in T.Parallel(channels):
                    ResOut[row, c] = T.float32(float("nan"))
                    Normed[row, c] = T.float32(float("nan"))
                    if decode:
                        Flat[row, c] = T.float32(float("nan"))
                if fp8:
                    zero_quantized_row(FP8, Scale, row, channels)

    return kernel


def moe_prep_rows(x, res, weight, bias, mix, pool, indices, status, eps, saved, quantize_fp8, *, decode):
    rows, channels = x.shape
    res_out, normed = torch.empty_like(x), torch.empty_like(x, dtype=torch.bfloat16)
    flat = torch.empty_like(normed) if decode else normed.new_empty((0, channels))
    fp8_rows = rows if quantize_fp8 else 0
    fp8 = x.new_empty((fp8_rows, channels), dtype=torch.float8_e4m3fn)
    scale = x.new_empty((fp8_rows, 1), dtype=torch.float32)
    _prep_rows(channels, eps, saved is not None, quantize_fp8, decode, x.dtype == torch.float32)(
        x, res, weight, bias, mix, pool, indices, status, normed.new_empty((0, channels)) if saved is None else saved,
        res_out, normed, flat, fp8, scale,
    )
    return res_out, normed, flat, fp8 if quantize_fp8 else None, scale if quantize_fp8 else None


@tilelang.jit(pass_configs={"tl.enable_fast_math": False, "tl.disable_warp_specialized": True}, out_idx=[3])
def _router_logits(channels: int, experts: int, weight_dtype: str, tm: int, tn: int, wm: int, wn: int, use_status: bool):
    # Only single-token decode uses tm=1. Specializing its row removes the
    # dynamic row predicate from the unrolled channel loads.
    rows = 1 if tm == 1 else T.dynamic("rows")
    # Each warp computes tm x tn dots. Larger tiles reuse inputs in shared
    # memory, preserving the same 32 FP32 FMA chains and shuffle tree.
    block_m, block_n = tm * wm, tn * wn
    tiles_n = T.ceildiv(experts, block_n)
    staged = wn > 1
    span = 4096 if tm == 1 else 1024
    block_k = 128 if staged else min(span, max(32, tilelang.next_power_of_2(channels)))

    @T.prim_func
    def kernel(
        Flat: T.Tensor((rows, channels), T.bfloat16),
        Router: T.Tensor((experts, channels), weight_dtype),
        Status: T.Tensor((3 if use_status else 0,), T.int32),
        Logits: T.Tensor((rows, experts), T.float32),
    ):
        with T.Kernel(T.ceildiv(rows, block_m) * tiles_n, threads=32 * wm * wn) as tile:
            bm, bn = tile // tiles_n, tile % tiles_n
            lane = T.get_thread_binding() % 32
            i, j = T.get_thread_binding() // (32 * wn), T.get_thread_binding() // 32 % wn
            x = T.alloc_local((tm,), T.float32)
            w = T.alloc_local((tn,), T.float32)
            acc = T.alloc_local((tm, tn), T.float32)
            if staged:
                xs = T.alloc_shared((block_m, block_k), T.bfloat16)
                ws = T.alloc_shared((block_n, block_k), weight_dtype)
            if not use_status or (Status[0] == 0 and bm * block_m < Status[1]):
                T.clear(acc)
                for t in T.Pipelined(T.ceildiv(channels, block_k), num_stages=2 if staged else 0):
                    if staged:
                        T.copy(Flat[bm * block_m, t * block_k], xs)
                        T.copy(Router[bn * block_n, t * block_k], ws)
                    for k in T.unroll(block_k // 32):
                        c = k * 32 + lane
                        for m in T.unroll(tm):
                            if staged:
                                x[m] = T.cast(xs[m * wm + i, c], T.float32)
                            else:
                                row, col = bm * block_m + m * wm + i, t * block_k + c
                                x[m] = T.if_then_else(row < rows and col < channels, T.cast(Flat[row, col], T.float32), 0.0)
                        for n in T.unroll(tn):
                            if staged:
                                w[n] = T.cast(ws[n * wn + j, c], T.float32)
                            else:
                                e, col = bn * block_n + n * wn + j, t * block_k + c
                                w[n] = T.if_then_else(e < experts and col < channels, T.cast(Router[e, col], T.float32), 0.0)
                        for m in T.unroll(tm):
                            for n in T.unroll(tn):
                                acc[m, n] = T.ieee_fmaf(x[m], w[n], acc[m, n])
                for step in T.unroll(5):
                    for m in T.unroll(tm):
                        for n in T.unroll(tn):
                            acc[m, n] += T.shfl_xor(acc[m, n], 16 >> step)
                if lane == 0:
                    for m in T.unroll(tm):
                        for n in T.unroll(tn):
                            row, e = bm * block_m + m * wm + i, bn * block_n + n * wn + j
                            if row < rows and e < experts:
                                Logits[row, e] = acc[m, n]

    return kernel


@tilelang.jit(pass_configs={"tl.enable_fast_math": False}, out_idx=[4, 5, 6])
def _router_topk(experts: int, top_k: int, has_bias: bool, normalize: bool, use_status: bool):
    rows = T.dynamic("rows")
    block = max(32, tilelang.next_power_of_2(experts))

    @T.prim_func
    def kernel(
        Logits: T.Tensor((rows, experts), T.float32),
        Bias: T.Tensor((experts if has_bias else 0,), T.float32),
        Status: T.Tensor((3 if use_status else 0,), T.int32),
        RoutedScale: T.float32,
        TopWeights: T.Tensor((rows, top_k), T.float32),
        TopIndices: T.Tensor((rows, top_k), T.int64),
        Scores: T.Tensor((0 if use_status else rows, top_k + 1), T.float32),
    ):
        with T.Kernel(rows, threads=min(128, block)) as row:
            quality = T.alloc_fragment((block,), T.float32)
            scores = T.alloc_fragment((block,), T.float32)
            remaining = T.alloc_fragment((block,), T.int32)
            candidates = T.alloc_fragment((block,), T.int32)
            high = T.alloc_fragment((1,), T.float32)
            first = T.alloc_fragment((1,), T.int32)
            selected = T.alloc_shared((top_k,), T.float32)
            denominator = T.alloc_var(T.float32, init=0)
            if not use_status or (Status[0] == 0 and row < Status[1]):
                for e in T.Parallel(block):
                    quality[e] = -T.infinity(T.float32)
                    remaining[e] = 0
                    if e < experts:
                        score = T.sigmoid(Logits[row, e])
                        scores[e] = score
                        if has_bias:
                            score += Bias[e]
                        quality[e] = T.if_then_else(T.isnan(score), T.infinity(T.float32), score)
                        remaining[e] = 1
                for i in T.serial(top_k):
                    T.reduce_max(quality, high, dim=0)
                    for e in T.Parallel(block):
                        candidates[e] = T.if_then_else(remaining[e] != 0 and quality[e] == high[0], e, experts)
                    T.reduce_min(candidates, first, dim=0)
                    index = first[0]
                    for e in T.Parallel(block):
                        if e == index:
                            TopIndices[row, i] = T.cast(e, T.int64)
                            selected[i] = scores[e]
                            quality[e] = -T.infinity(T.float32)
                            remaining[e] = 0
                T.sync_threads()
                if normalize:
                    for i in T.serial(top_k):
                        denominator += selected[i]
                if not use_status and T.get_thread_binding() == 0:
                    Scores[row, top_k] = denominator + 1e-20
                for i in T.Parallel(top_k):
                    if not use_status:
                        Scores[row, i] = selected[i]
                    if normalize:
                        TopWeights[row, i] = selected[i] / (denominator + 1e-20) * RoutedScale
                    else:
                        TopWeights[row, i] = selected[i] * RoutedScale
            else:
                for i in T.Parallel(top_k):
                    TopIndices[row, i] = 0
                    TopWeights[row, i] = 0

    return kernel


def moe_router(flat, weight, bias, top_k, routed_scale, normalize, status=None):
    rows, channels = flat.shape
    experts = weight.shape[0]
    dtype = str(weight.dtype).removeprefix("torch.")
    if rows <= 16:
        config = (min(tilelang.next_power_of_2(rows), 4), 1, 1, 1)
    else:
        # With 224 experts, 20 columns per CTA give 12 tiles per row
        # group, avoiding a partial wave at graph capacities 128 and 256.
        config = (8, 10 if rows <= 1024 else 8, 2 if rows < 256 else 4, 2)
        flat, weight = _aligned(flat), _aligned(weight)
    use_status = status is not None
    if not use_status:
        status = flat.new_empty(0, dtype=torch.int32)
    logits = _router_logits(channels, experts, dtype, *config, use_status)(flat, weight, status)
    weights, indices, scores = _router_topk(experts, top_k, bias is not None, normalize, use_status)(
        logits, logits.new_empty(0) if bias is None else bias, status, routed_scale,
    )
    return logits, weights, indices, scores


@tilelang.jit(pass_configs={"tl.enable_fast_math": False}, out_idx=[5])
def _router_topk_vjp(experts: int, top_k: int, normalize: bool, has_dlogits: bool):
    rows = T.dynamic("rows")
    block = max(32, tilelang.next_power_of_2(top_k))

    @T.prim_func
    def kernel(
        DLogits: T.Tensor((rows if has_dlogits else 0, experts), T.float32),
        DWeights: T.Tensor((rows, top_k), T.float32),
        Scores: T.Tensor((rows, top_k + 1), T.float32),
        Indices: T.Tensor((rows, top_k), T.int64),
        Scale: T.float32,
        Out: T.Tensor((rows, experts), T.float32),
    ):
        with T.Kernel(rows, threads=min(128, block)) as row:
            for e in T.Parallel(experts):
                Out[row, e] = DLogits[row, e] if has_dlogits else 0.0
            if normalize:
                products = T.alloc_fragment((block,), T.float32)
                dot = T.alloc_fragment((1,), T.float32)
                for i in T.Parallel(block):
                    products[i] = 0.0
                    if i < top_k:
                        products[i] = DWeights[row, i] * (Scores[row, i] / Scores[row, top_k])
                T.reduce_sum(products, dot, dim=0)
            T.sync_threads()
            # Selection is discrete and each expert occurs at most once.
            for i in T.Parallel(top_k):
                e = Indices[row, i]
                s = Scores[row, i]
                ds = DWeights[row, i]
                if normalize:
                    ds = (ds - dot[0]) / Scores[row, top_k]
                Out[row, e] += ds * Scale * s * (1 - s)

    return kernel


def _router_vjp(dlogits, dweights, flat, weight, scores, indices, experts, scale, normalize):
    if dweights is not None:
        dlogits = _router_topk_vjp(experts, indices.shape[1], normalize, dlogits is not None)(
            scores.new_empty((0, experts)) if dlogits is None else _kernel_input(dlogits),
            _kernel_input(dweights), scores, indices, scale,
        )
    dlogits = dlogits.contiguous()
    dx = _lt_linear(dlogits, weight.t()).bfloat16() if weight is not None else None
    dw = None
    if flat is not None:
        # Narrow products can select a GEMV reduction with a different FP32 order.
        grad = dlogits.t()
        if min(experts, flat.shape[1]) <= 16:
            grad = grad.contiguous()
        dw = _lt_linear(grad, flat.float().t())
    return dx, dw


@torch.library.custom_op("flashrwkv2::cmix_router_forward", mutates_args=())
def _compiled_router(
    flat: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, top_k: int,
    routed_scale: float, normalize: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return moe_router(flat, weight, bias, top_k, routed_scale, normalize)


@_compiled_router.register_fake
def _compiled_router_fake(flat, weight, bias, top_k, routed_scale, normalize):
    rows = flat.shape[0]
    return (
        flat.new_empty((rows, weight.shape[0]), dtype=torch.float32),
        flat.new_empty((rows, top_k), dtype=torch.float32),
        flat.new_empty((rows, top_k), dtype=torch.int64),
        flat.new_empty((rows, top_k + 1), dtype=torch.float32),
    )


_compiled_router_vjp = torch.library.custom_op(
    "flashrwkv2::cmix_router_backward", _router_vjp, mutates_args=(),
    schema="(Tensor? dlogits, Tensor? dweights, Tensor? flat, Tensor? weight, Tensor scores, Tensor indices, "
           "int experts, float scale, bool normalize) -> (Tensor?, Tensor?)",
)


@_compiled_router_vjp.register_fake
def _compiled_router_vjp_fake(dlogits, dweights, flat, weight, scores, indices, experts, scale, normalize):
    dx = weight.new_empty((scores.shape[0], weight.shape[1]), dtype=torch.bfloat16) if weight is not None else None
    dw = flat.new_empty((experts, flat.shape[1]), dtype=torch.float32) if flat is not None else None
    return dx, dw


class _Router(torch.autograd.Function):
    @staticmethod
    def forward(ctx, flat, weight, bias, top_k, routed_scale, normalize):
        forward = _compiled_router if torch.compiler.is_compiling() else moe_router
        logits, weights, indices, scores = forward(flat, weight, bias, top_k, routed_scale, normalize)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(
            flat if ctx.needs_input_grad[1] else None, weight if ctx.needs_input_grad[0] else None, scores, indices,
        )
        ctx.experts, ctx.scale, ctx.normalize = weight.shape[0], routed_scale, normalize
        return logits, weights, indices

    @staticmethod
    @once_differentiable
    def backward(ctx, dlogits, dweights, unused_indices):
        vjp = _compiled_router_vjp if torch.compiler.is_compiling() else _router_vjp
        dx, dw = vjp(dlogits, dweights, *ctx.saved_tensors, ctx.experts, ctx.scale, ctx.normalize)
        return dx, dw, None, None, None, None


router = _Router.apply


_MMA_K = 32
_BIAS_ROWS = 64
_WEIGHT_COPY_ROWS = 256
_ROSA_WEIGHT_COPY_ROWS = 128


_RANK = r"""
#include <cuda_bf16.h>

// Each warp projects four routed rows onto four ranks. Lanes consume
// adjacent channels in the same order for prefill, decode and training.
template <int K, int R, int TOP, bool Wide>
__device__ __forceinline__ void project_rank(const void *input, const float *a, const int *slots,
                                             int rows, int col, float *out) {
    int lane = threadIdx.x % 32;
    slots += (threadIdx.x / 32) * 4;
    if (slots[0] >= rows && slots[1] >= rows && slots[2] >= rows && slots[3] >= rows)
        return;
    float sum[4][4] = {};
#pragma unroll 4
    for (int k = lane * 2; k < K; k += 64) {
        float w[4][2];
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int v = 0; v < 2; ++v)
                w[j][v] = col + j < R && (K % 2 == 0 || k + v < K) ? a[(col + j) * K + k + v] : 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            long long offset = (long long)(slots[i] < rows ? slots[i] / TOP : 0) * K + k;
#pragma unroll
            for (int v = 0; v < 2; ++v) {
                if (K % 2 && k + v >= K)
                    continue;
                float x = Wide ? static_cast<const float *>(input)[offset + v]
                               : float(static_cast<const __nv_bfloat16 *>(input)[offset + v]);
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    sum[i][j] = __fmaf_rn(w[j][v], x, sum[i][j]);
            }
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d /= 2)
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
                sum[i][j] += __shfl_xor_sync(0xffffffff, sum[i][j], d);
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (!lane && slots[i] < rows && col + j < R)
                out[(long long)slots[i] * R + col + j] = sum[i][j];
}
"""


@tilelang.jit(pass_configs=_PASSES)
def _routed_lora_h(channels, rank, block_size, top_k, wide):
    rows, experts, capacity, blocks = T.dynamic("rows, experts, capacity, blocks")
    project = f"project_rank<{channels},{rank},{top_k},{int(wide)}>"
    tiles = T.ceildiv(rank, 4)

    @T.prim_func
    def kernel(
        X: T.Tensor((rows, channels), T.float32 if wide else T.bfloat16),
        A: T.Tensor((experts, rank, channels), T.float32),
        Slots: T.Tensor((capacity,), T.int32),
        Expert: T.Tensor((blocks,), T.int32),
        Count: T.Tensor((1,), T.int32),
        H: T.Tensor((rows * top_k, rank), T.float32),
    ):
        with T.Kernel(T.ceildiv(capacity, 16) * tiles, threads=128, prelude=_RANK) as tile:
            start, col = tile // tiles * 16, tile % tiles * 4
            if start < Count[0]:
                e = Expert[start // block_size]
                T.evaluate(
                    T.call_extern(
                        "void",
                        project,
                        X.access_ptr("r"),
                        A.access_ptr("r", offset=e * rank * channels),
                        Slots.access_ptr("r", offset=start),
                        rows * top_k,
                        col,
                        H.access_ptr("w"),
                    )
                )

    return kernel


@tilelang.jit(pass_configs=_PASSES)
def _routed_lora_expand(outputs, rank, block_size, relu_squared, parts, top_k, fuse):
    slots, experts, capacity, blocks = T.dynamic("slots, experts, capacity, blocks")
    tokens = T.dynamic("tokens")
    bm, bn = (16, outputs) if fuse else (min(block_size, 32), 128 if top_k else 64)
    tiles = T.ceildiv(outputs, bn)

    @T.prim_func
    def kernel(
        H: T.Tensor((slots, rank), T.float32),
        B: T.Tensor((experts, outputs, rank), T.float32),
        Base: T.Tensor((capacity if top_k else slots, outputs), T.bfloat16 if top_k else T.float32),
        TS: T.Tensor((tokens,), T.float32),
        Slots: T.Tensor((capacity,), T.int32),
        Expert: T.Tensor((blocks,), T.int32),
        Count: T.Tensor((1,), T.int32),
        Scale: T.float32,
        Y: T.Tensor((slots, outputs), T.float32),
        Frozen: T.Tensor((slots if parts else 0, outputs), T.bfloat16 if fuse else T.float32),
        Change: T.Tensor((2 if fuse else 1, slots if parts else 0, outputs), T.float16 if fuse else T.float32),
        Scales: T.Tensor((slots if fuse else 0,), T.float32),
    ):
        with T.Kernel(T.ceildiv(capacity, bm) * tiles, threads=256 if fuse else (128 if top_k else 64)) as tile:
            start, n = tile // tiles * bm, tile % tiles * bn
            if start < Count[0]:
                e = Expert[start // block_size]
                hi = T.alloc_fragment((bm, bn), T.float32)
                _expand_lora(H, B, Slots, hi, start, n, e, bm, bn, slots, rank)
                change = T.alloc_fragment((bm, bn), T.float32)
                peak = T.alloc_fragment((bm,), T.float32)
                if fuse:
                    T.clear(change)
                for i, j in T.Parallel(bm, bn):
                    slot = Slots[start + i]
                    if slot < slots and n + j < outputs:
                        if top_k:
                            base = T.ieee_mul(T.cast(Base[start + i, n + j], T.float32), TS[slot // top_k])
                        else:
                            base = Base[slot, n + j]
                        update = T.ieee_mul(hi[i, j], Scale)
                        y = T.ieee_add(base, update)
                        v = T.max(y, T.float32(0))
                        act = T.ieee_mul(v, v) if relu_squared else y
                        Y[slot, n + j] = act
                        if parts:
                            u = T.max(base, T.float32(0))
                            frozen = T.ieee_mul(u, u)
                            delta = _relu_squared_change(base, update, y, act, frozen)
                            Frozen[slot, n + j] = frozen
                            if fuse:
                                change[i, j] = delta
                            else:
                                Change[0, slot, n + j] = delta
                if fuse:
                    T.reduce_absmax(change, peak, dim=1)
                    for i, j in T.Parallel(bm, bn):
                        slot = Slots[start + i]
                        if slot < slots:
                            _store_lora_change(change[i, j], peak[i], Change, Scales, slot, j)

    return kernel


@tilelang.jit(pass_configs=_PASSES)
def _routed_lora_a(channels, rank, block_size, top_k):
    rows, experts, capacity, blocks = T.dynamic("rows, experts, capacity, blocks")
    bm, br = min(block_size, 32), min(64, max(16, tilelang.next_power_of_2(rank)))
    bk = 128 if channels % 128 == 0 else _MMA_K
    tiles = T.ceildiv(rank, br)
    threads = 32 * min(4, (bm // 16) * (br // 16))

    @T.prim_func
    def kernel(
        X: T.Tensor((rows, channels), T.bfloat16),
        A: T.Tensor((experts, rank, channels), T.bfloat16),
        Slots: T.Tensor((capacity,), T.int32),
        Expert: T.Tensor((blocks,), T.int32),
        Count: T.Tensor((1,), T.int32),
        H: T.Tensor((capacity, rank), T.bfloat16),
    ):
        with T.Kernel(T.ceildiv(capacity, bm) * tiles, threads=threads) as tile:
            start, r = tile // tiles * bm, tile % tiles * br
            if start < Count[0]:
                e = Expert[start // block_size]
                xs = T.alloc_shared((bm, bk), T.bfloat16)
                acc = T.alloc_fragment((bm, br), T.float32)
                T.clear(acc)
                weights = T.alloc_shared((br, bk), T.bfloat16)
                for k in T.Pipelined(T.ceildiv(channels, bk), num_stages=2):
                    for i, j in T.Parallel(bm, bk):
                        m, col = start + i, k * bk + j
                        slot = T.if_then_else(m < Count[0], Slots[m], rows * top_k)
                        xs[i, j] = T.if_then_else(
                            slot < rows * top_k and col < channels, X[slot // top_k, col], T.bfloat16(0)
                        )
                    T.copy(A[e, r : r + br, k * bk : (k + 1) * bk], weights)
                    T.gemm(xs, weights, acc, transpose_B=True)
                T.copy(acc, H[start, r])

    return kernel


@T.macro
def _routed_lora_output(H, B, Base, Slots, Count, Scale, Y, start, n, e, bm, bn, rank, relu_squared, global_scale, tail):
    slots, outputs = Y.shape
    br = 16 if rank <= 16 else _MMA_K
    hs = T.alloc_shared((bm, br), T.bfloat16)
    weights = T.alloc_shared((bn, br), T.bfloat16)
    acc = T.alloc_fragment((bm, bn), T.float32)
    T.clear(acc)
    for r in T.serial(T.ceildiv(rank, br)):
        T.copy(H[start, r * br], hs)
        T.copy(B[e, n:n + bn, r * br:(r + 1) * br], weights)
        T.gemm(hs, weights, acc, transpose_B=True, policy=T.GemmWarpPolicy.FullCol)
    for i, j in T.Parallel(bm, bn):
        m, col = start + i, n + j
        slot = T.if_then_else(m < Count[0], Slots[m], slots)
        if slot < slots and col < outputs:
            delta = T.ieee_mul(acc[i, j], Scale)
            base = Base[slot, col] if global_scale is None else T.ieee_mul(Base[i, j], global_scale)
            y = T.cast(T.ieee_add(base, delta), T.float32 if tail is not None else Y.dtype)
            if relu_squared:
                value = T.cast(y, T.float32)
                positive = T.if_then_else(value < 0.0, 0.0, value)
                activated = positive * positive
                high = T.cast(activated, Y.dtype)
                Y[slot, col] = high
                if tail is not None:
                    tail[slot, col] = T.cast(T.ieee_add(activated, -T.cast(high, T.float32)), T.bfloat16)
            else:
                Y[slot, col] = y


@tilelang.jit(pass_configs=_PASSES)
def _routed_lora_b(outputs, rank, block_size, relu_squared, out_dtype):
    slots, experts, capacity, blocks = T.dynamic("slots, experts, capacity, blocks")
    bm, bn = min(block_size, 32), 64
    tiles = T.ceildiv(outputs, bn)

    @T.prim_func
    def kernel(
        H: T.Tensor((capacity, rank), T.bfloat16),
        B: T.Tensor((experts, outputs, rank), T.bfloat16),
        Base: T.Tensor((slots, outputs), T.float32),
        Slots: T.Tensor((capacity,), T.int32),
        Expert: T.Tensor((blocks,), T.int32),
        Count: T.Tensor((1,), T.int32),
        Scale: T.float32,
        Y: T.Tensor((slots, outputs), out_dtype),
    ):
        with T.Kernel(T.ceildiv(capacity, bm) * tiles, threads=128) as tile:
            start, n = tile // tiles * bm, tile % tiles * bn
            if start < Count[0]:
                e = Expert[start // block_size]
                _routed_lora_output(
                    H, B, Base, Slots, Count, Scale, Y, start, n, e, bm, bn, rank, relu_squared, None, None
                )

    return kernel


@tilelang.jit(pass_configs=_PASSES)
def _routed_lora_nvfp4(channels, outputs, rank, block_size, top_k, relu_squared, small, out_dtype, split, split_output):
    rows, slots, experts, capacity, blocks = T.dynamic("rows, slots, experts, capacity, blocks")
    bm = block_size
    bn = 32 if small else (64 if outputs % 128 else 128)
    bk = 256 if small and top_k > 1 and channels % 256 == 0 else (128 if channels % 128 == 0 else 64)
    threads = 128 if small else 256
    tiles = outputs // bn

    @T.prim_func
    def kernel(
        X: T.Tensor((rows, channels), T.bfloat16),
        Low: T.Tensor((rows, channels) if split else (0,), T.bfloat16),
        W: T.Tensor((experts, outputs, channels // 2), T.uint8),
        S: T.Tensor((experts, T.ceildiv(outputs, 128), channels // 64, 32, 16), T.float8_e4m3fn),
        Global: T.Tensor((experts,), T.float32),
        H: T.Tensor((capacity, rank), T.bfloat16),
        B: T.Tensor((experts, outputs, rank), T.bfloat16),
        Slots: T.Tensor((capacity,), T.int32),
        Expert: T.Tensor((blocks,), T.int32),
        Count: T.Tensor((1,), T.int32),
        Scale: T.float32,
        Y: T.Tensor((slots, outputs), out_dtype),
        Tail: T.Tensor((slots, outputs) if split_output else (0,), T.bfloat16),
    ):
        with T.Kernel(T.min(T.ceildiv(capacity, bm), slots) * tiles, threads=threads) as tile:
            start, n = tile // tiles * bm, tile % tiles * bn
            if start < Count[0]:
                e = T.alloc_var(T.int32, init=Expert[start // bm])
                T.assume(e >= 0)
                T.assume(e < experts)
                W4 = T.view(W, (experts, outputs, channels), dtype=T.float4_e2m1fn)
                packed = T.alloc_shared((bn, bk), T.float4_e2m1fn)
                scales = T.alloc_shared((bk // 64, 32, 16), T.float8_e4m3fn)
                xs = T.alloc_shared((bm, bk), T.bfloat16)
                weights = T.alloc_shared((bn, bk), T.bfloat16)
                base = T.alloc_fragment((bm, bn), T.float32)
                T.clear(base)
                if split:
                    low = T.alloc_shared((bm, bk), T.bfloat16)
                    correction = T.alloc_fragment((bm, bn), T.float32)
                    T.clear(correction)
                for k in T.Pipelined(channels // bk, num_stages=2):
                    T.copy(W4[e, n:n + bn, k * bk:(k + 1) * bk], packed)
                    T.copy(S[e, n // 128, k * bk // 64:(k + 1) * bk // 64, :, :], scales)
                    for i, j in T.Parallel(bm, bk, annotations={"parallel_prefer_async": True}):
                        slot = T.if_then_else(start + i < Count[0], Slots[start + i], slots)
                        xs[i, j] = T.if_then_else(slot < slots, X[slot // top_k, k * bk + j], T.bfloat16(0))
                        if split:
                            low[i, j] = T.if_then_else(slot < slots, Low[slot // top_k, k * bk + j], T.bfloat16(0))
                    # FlashInfer swizzles four consecutive K groups for each of four rows spaced 32 apart.
                    for i, j in T.Parallel(bn, bk):
                        sf = scales[j // 64, i % 32, (n + i) % 128 // 32 * 4 + j // 16 % 4]
                        weights[i, j] = T.cast(packed[i, j], T.bfloat16) * T.cast(sf, T.bfloat16)
                    T.gemm(xs, weights, base, transpose_B=True, policy=T.GemmWarpPolicy.FullCol)
                    if split:
                        T.gemm(low, weights, correction, transpose_B=True, policy=T.GemmWarpPolicy.FullCol)
                if split:
                    for i, j in T.Parallel(bm, bn):
                        base[i, j] = T.ieee_add(base[i, j], correction[i, j])
                _routed_lora_output(H, B, base, Slots, Count, Scale, Y, start, n, e, bm, bn, rank, relu_squared, Global[e], Tail if split_output else None)

    return kernel


def routed_lora(
    x, base, a, b, sorted_slots, block_expert, num_post_pad, block_size, top_k, scaling, relu_squared,
    weight_scale=None, weight_global_scale=None, *, fp32_output=False, x_low=None, split_output=False,
):
    rank, outputs = a.shape[1], b.shape[1]
    h = x.new_empty((sorted_slots.numel(), rank))
    out = x.new_empty((x.shape[0] * top_k, outputs), dtype=torch.float32 if fp32_output else x.dtype)
    out_dtype = "float32" if fp32_output else "bfloat16"
    metadata = sorted_slots, block_expert, num_post_pad
    x = _aligned(x)
    _routed_lora_a(x.shape[1], rank, block_size, top_k)(x, _aligned(a), *metadata, h)
    if weight_scale is None:
        _routed_lora_b(outputs, rank, block_size, relu_squared, out_dtype)(h, _aligned(b), _aligned(base), *metadata, scaling, out)
    else:
        small = x.shape[0] * top_k <= 128
        tail = torch.empty_like(out) if split_output else x.new_empty(0)
        _routed_lora_nvfp4(
            x.shape[1], outputs, rank, block_size, top_k, relu_squared, small, out_dtype, x_low is not None, split_output,
        )(
            x, x.new_empty(0) if x_low is None else _aligned(x_low), _aligned(base), _aligned(weight_scale),
            weight_global_scale, h, _aligned(b), *metadata, scaling, out, tail,
        )
        if split_output:
            return out, tail
    return out


def _scale_grad(routed, shared, dy, has_shared, row, col):
    base = T.cast(routed[row, col], T.float32)
    if has_shared:
        base = T.cast(T.cast(T.ieee_add(base, T.cast(shared[row, col], T.float32)), routed.dtype), T.float32)
    return T.cast(T.ieee_mul(T.cast(dy[row, col], T.float32), base), T.bfloat16)


@tilelang.jit(pass_configs=_PASSES)
def _deepembed_lookup(rank, vocab, id_dtype, backward=False, need_dp=False, need_emb=False):
    rows = T.dynamic("rows")
    block_rows = 16

    @T.prim_func
    def deepembed_lookup(
        P: T.Tensor((rows, rank), T.bfloat16),
        IDs: T.Tensor((rows,), id_dtype),
        Emb: T.Tensor((vocab, rank, rank) if not backward or need_dp else (0,), T.bfloat16),
        DSS: T.Tensor((rows, rank) if backward else (0,), T.bfloat16),
        Out: T.Tensor((rows, rank) if not backward or need_dp else (0,), T.bfloat16),
        DEmb: T.Tensor((vocab, rank, rank) if need_emb else (0,), T.float32),
    ):
        with T.Kernel(T.ceildiv(rows, block_rows), threads=128) as br:
            tokens = T.alloc_shared((block_rows,), id_dtype)
            for i in T.Parallel(block_rows):
                row = br * block_rows + i
                token = T.if_then_else(row < rows, IDs[row], T.cast(-1, id_dtype))
                T.device_assert(row >= rows or (token >= 0 and token < vocab), "input_ids must index s_emb")
                tokens[i] = token
            if not backward or need_dp:
                # Emb can be a contiguous view starting inside a vector.
                for i, j in T.Parallel(block_rows, rank, coalesced_width=T.int32(1)):
                    row, token = br * block_rows + i, tokens[i]
                    if row < rows:
                        acc = T.alloc_var(T.float32, init=0.0)
                        if token >= 0 and token < vocab:
                            for k in T.serial(rank):
                                if backward:
                                    a = T.cast(DSS[row, k], T.float32)
                                    b = T.cast(Emb[token, j, k], T.float32)
                                else:
                                    a = T.cast(P[row, k], T.float32)
                                    b = T.cast(Emb[token, k, j], T.float32)
                                acc = T.ieee_fmaf(a, b, acc)
                        Out[row, j] = T.cast(acc, T.bfloat16)
            if need_emb:
                thread = T.get_thread_binding()
                for step in T.serial(T.ceildiv(block_rows * rank * rank, 128)):
                    index = step * 128 + thread
                    if index < block_rows * rank * rank:
                        i, j, k = index // (rank * rank), index // rank % rank, index % rank
                        row, token = br * block_rows + i, tokens[i]
                        if row < rows and token >= 0 and token < vocab:
                            contribution = T.cast(
                                T.ieee_mul(T.cast(P[row, j], T.float32), T.cast(DSS[row, k], T.float32)), T.bfloat16
                            )
                            T.atomic_add(DEmb[token, j, k], T.cast(contribution, T.float32))

    return deepembed_lookup


@tilelang.jit(pass_configs=_PASSES)
def _epilogue(channels, rank, rosa_dim, vocab, id_dtype, has_shared, has_res, backward=False, small=False, scalar_rosa=False, wide_routes=False, wide_res=False):
    stream = T.float32 if wide_res else T.bfloat16
    rows = T.dynamic("rows")
    # Narrow the output tile for decode without changing the K sequence.
    wide = channels % 128 == 0 and not small
    block_m = 16 if small else (64 if backward and wide else 32)
    block_n, block_k = (32 if small else 128 if wide else 64), _MMA_K
    policy = T.GemmWarpPolicy.Square if wide else T.GemmWarpPolicy.FullCol
    row_shape = (rows, channels)
    route_type = T.float32 if wide_routes else T.bfloat16

    @T.prim_func
    def cmix_epilogue(
        Routed: T.Tensor(row_shape if not backward else (0,), route_type if not backward else T.bfloat16),
        Shared: T.Tensor(row_shape if has_shared else (0,), T.bfloat16),
        SS: T.Tensor((rows, rank) if rank else (0,), T.bfloat16),
        S2: T.Tensor((rank, channels) if rank else (0,), T.bfloat16),
        S0: T.Tensor((channels,) if rank else (0,), T.bfloat16),
        RosaIDs: T.Tensor((rows,) if rosa_dim else (0,), id_dtype),
        RosaEmb: T.Tensor((vocab, rosa_dim) if rosa_dim else (0,), T.bfloat16),
        RosaProj: T.Tensor((channels, rosa_dim) if rosa_dim else (0,), T.bfloat16),
        Res: T.Tensor(row_shape if has_res else (0,), stream if has_res else T.bfloat16),
        DY: T.Tensor(row_shape if backward else (0,), stream if backward else T.bfloat16),
        Y: T.Tensor(row_shape, route_type if backward else stream),
    ):
        with T.Kernel(T.ceildiv(rows, block_m) * T.ceildiv(channels, block_n), threads=128) as tile:
            bm, bn = tile // T.ceildiv(channels, block_n), tile % T.ceildiv(channels, block_n)
            if rank:
                features = T.alloc_shared((block_m, block_k), T.bfloat16)
                weights = T.alloc_shared((block_k, block_n), T.bfloat16)
                scale = T.alloc_fragment((block_m, block_n), T.float32)
                T.clear(scale)
                for k in T.serial(T.ceildiv(rank, block_k)):
                    if backward and wide and rank % 2 == 0:
                        T.copy(SS[bm * block_m, k * block_k], features)
                        T.copy(S2[k * block_k, bn * block_n], weights)
                    else:
                        for i, j in T.Parallel(block_m, block_k):
                            row, inner = bm * block_m + i, k * block_k + j
                            features[i, j] = T.if_then_else(row < rows and inner < rank, SS[row, inner], T.bfloat16(0))
                        for i, j in T.Parallel(block_k, block_n):
                            inner, col = k * block_k + i, bn * block_n + j
                            weights[i, j] = T.if_then_else(inner < rank and col < channels, S2[inner, col], T.bfloat16(0))
                    T.gemm(features, weights, scale, policy=policy)
            if rosa_dim:
                embedding = T.alloc_shared((block_m, block_k), T.bfloat16)
                projection = T.alloc_shared((block_n, block_k), T.bfloat16)
                rosa = T.alloc_fragment((block_m, block_n), T.float32)
                ids = T.alloc_shared((block_m,), id_dtype)
                T.clear(rosa)
                for i in T.Parallel(block_m):
                    row = bm * block_m + i
                    token = T.if_then_else(row < rows, RosaIDs[row], T.cast(-1, id_dtype))
                    T.device_assert(token < vocab, "nonnegative rosa_tokens must index rosa_emb")
                    ids[i] = token
                # A single-token miss contributes zero without loading the projection.
                if rows != 1 or ids[0] >= 0:
                    for k in T.Pipelined(T.ceildiv(rosa_dim, block_k), num_stages=2):
                        for i, j in T.Parallel(block_m, block_k, coalesced_width=T.int32(1) if scalar_rosa else None):
                            token, inner = ids[i], k * block_k + j
                            embedding[i, j] = T.if_then_else(
                                token >= 0 and token < vocab and inner < rosa_dim, RosaEmb[token, inner], T.bfloat16(0)
                            )
                        for i, j in T.Parallel(block_n, block_k):
                            col, inner = bn * block_n + i, k * block_k + j
                            projection[i, j] = T.if_then_else(
                                col < channels and inner < rosa_dim, RosaProj[col, inner], T.bfloat16(0)
                            )
                        T.gemm(embedding, projection, rosa, transpose_B=True, policy=policy)
            # Load and store contiguous tiles separately from the math so
            # TileLang can vectorize global memory accesses.
            output_values = T.alloc_fragment((block_m, block_n), route_type)
            if backward:
                T.copy(DY[bm * block_m, bn * block_n], output_values)
            else:
                T.copy(Routed[bm * block_m, bn * block_n], output_values)
            if has_shared:
                shared_values = T.alloc_fragment((block_m, block_n), T.bfloat16)
                T.copy(Shared[bm * block_m, bn * block_n], shared_values)
            if has_res:
                res_values = T.alloc_fragment((block_m, block_n), stream)
                T.copy(Res[bm * block_m, bn * block_n], res_values)
            for i, j in T.Parallel(block_m, block_n):
                col = bn * block_n + j
                value = T.cast(output_values[i, j], T.float32)
                if has_shared:
                    value = T.cast(T.cast(T.ieee_add(value, T.cast(shared_values[i, j], T.float32)), route_type), T.float32)
                if rank:
                    projected = T.cast(T.cast(scale[i, j], T.bfloat16), T.float32)
                    bias = T.if_then_else(col < channels, T.cast(S0[col], T.float32), 0.0)
                    biased = T.cast(T.ieee_add(projected, bias), T.bfloat16)
                    value = T.cast(T.cast(T.ieee_mul(value, T.cast(biased, T.float32)), route_type), T.float32)
                if rosa_dim:
                    token = ids[i]
                    delta = T.if_then_else(
                        token >= 0 and token < vocab, T.cast(T.cast(rosa[i, j], T.bfloat16), T.float32), 0.0
                    )
                    value = T.cast(T.cast(T.ieee_add(value, delta), route_type), T.float32)
                if has_res:
                    value = T.ieee_add(value, T.cast(res_values[i, j], T.float32))
                output_values[i, j] = T.cast(value, route_type)
            T.copy(output_values, Y[bm * block_m, bn * block_n])

    return cmix_epilogue


@tilelang.jit(pass_configs=_PASSES)
def _epilogue_weight_vjp(channels, features, vocab, id_dtype, has_shared, need_bias, aligned_rows, wide_routes=False, wide_dy=False):
    """Recompute elementwise operands as row-major tiles before the transposed MMA."""
    rows = T.dynamic("rows")
    rosa = vocab > 0
    block_m, block_n, threads = (64, 32, 128) if rosa else (16, 16, 64)
    copy_k = _ROSA_WEIGHT_COPY_ROWS if rosa else _WEIGHT_COPY_ROWS
    bias_groups = copy_k // _BIAS_ROWS
    out_shape = (channels, features) if rosa else (features, channels)
    if need_bias:
        # Each channel uses two lanes for its even and odd rows, as in the
        # standalone bias VJP. Lay out adjacent groups on separate warps.
        scale_layout = T.Fragment(
            (bias_groups, _BIAS_ROWS, block_n),
            forward_thread_fn=lambda g, i, j: (g % 2) * 32 + (i % 2) * block_n + j,
            forward_index_fn=lambda g, i, j: (g // 2) * (_BIAS_ROWS // 2) + i // 2,
        )

    @T.prim_func
    def cmix_weight_vjp(
        DY: T.Tensor((rows, channels), T.float32 if wide_dy else T.bfloat16),
        Routed: T.Tensor((0,) if rosa else (rows, channels), T.float32 if wide_routes else T.bfloat16),
        Shared: T.Tensor((rows, channels) if has_shared else (0,), T.bfloat16),
        IDs: T.Tensor((rows,) if rosa else (0,), id_dtype),
        Projected: T.Tensor((rows, features), T.bfloat16),
        Out: T.Tensor(out_shape, T.bfloat16),
        Partial: T.Tensor((T.ceildiv(rows, _BIAS_ROWS), channels) if need_bias else (0,), T.float32),
    ):
        with T.Kernel(T.ceildiv(channels, block_n), T.ceildiv(features, block_m), threads=threads) as (bn, bm):
            left = T.alloc_shared((copy_k, block_m), T.bfloat16)
            right = T.alloc_shared((copy_k, block_n), T.bfloat16)
            acc = T.alloc_fragment((block_m, block_n), T.float32)
            T.clear(acc)
            for k in T.Pipelined(T.ceildiv(rows, copy_k), num_stages=2):
                if rosa:
                    tokens = T.alloc_shared((copy_k,), id_dtype)
                    for i in T.Parallel(copy_k):
                        row = k * copy_k + i
                        tokens[i] = T.if_then_else(row < rows, IDs[row], T.cast(-1, id_dtype))
                if rosa and aligned_rows and features % block_m == 0:
                    T.copy(Projected[k * copy_k, bm * block_m], left)
                else:
                    for i, j in T.Parallel(copy_k, block_m):
                        row, feature = k * copy_k + i, bm * block_m + j
                        left[i, j] = T.if_then_else(
                            row < rows and feature < features, Projected[row, feature], T.bfloat16(0),
                        )

                if need_bias:
                    dscale = T.alloc_fragment((bias_groups, _BIAS_ROWS, block_n), T.float32)
                    column_sum = T.alloc_fragment((bias_groups, block_n), T.float32)
                    T.annotate_layout({dscale: scale_layout})
                    for g, i, j in T.Parallel(bias_groups, _BIAS_ROWS, block_n):
                        row, col = (k * bias_groups + g) * _BIAS_ROWS + i, bn * block_n + j
                        dscale[g, i, j] = 0.0
                        if row < rows and col < channels:
                            dscale[g, i, j] = T.cast(_scale_grad(Routed, Shared, DY, has_shared, row, col), T.float32)
                    for g, i, j in T.Parallel(bias_groups, _BIAS_ROWS, block_n):
                        right[g * _BIAS_ROWS + i, j] = T.cast(dscale[g, i, j], T.bfloat16)
                    if bm == 0:
                        T.reduce_sum(dscale, column_sum, dim=1)
                        for g, j in T.Parallel(bias_groups, block_n):
                            part = k * bias_groups + g
                            col = bn * block_n + j
                            if part * _BIAS_ROWS < rows and col < channels:
                                Partial[part, col] = column_sum[g, j]
                else:
                    for i, j in T.Parallel(copy_k, block_n):
                        row, col = k * copy_k + i, bn * block_n + j
                        if rosa:
                            token = tokens[i]
                            right[i, j] = T.if_then_else(
                                token >= 0 and token < vocab and col < channels, DY[row, col], T.bfloat16(0),
                            )
                        else:
                            right[i, j] = T.if_then_else(
                                row < rows and col < channels,
                                _scale_grad(Routed, Shared, DY, has_shared, row, col), T.bfloat16(0),
                            )

                for group in T.unroll(copy_k // _MMA_K):
                    if aligned_rows or k * copy_k + group * _MMA_K < rows:
                        T.gemm(
                            left[group * _MMA_K:(group + 1) * _MMA_K, :],
                            right[group * _MMA_K:(group + 1) * _MMA_K, :],
                            acc, transpose_A=True, policy=T.GemmWarpPolicy.FullCol,
                        )
            for i, j in T.Parallel(block_m, block_n):
                feature, col = bm * block_m + i, bn * block_n + j
                if feature < features and col < channels:
                    if rosa:
                        Out[col, feature] = T.cast(acc[i, j], T.bfloat16)
                    else:
                        Out[feature, col] = T.cast(acc[i, j], T.bfloat16)

    return cmix_weight_vjp


@tilelang.jit(pass_configs=_PASSES)
def _epilogue_input_vjp(channels, rank, has_shared, wide_routes, wide_dy):
    rows = T.dynamic("rows")
    block_m, block_n, copy_k = 64, 16, 64

    @T.prim_func
    def cmix_input_vjp(
        DY: T.Tensor((rows, channels), T.float32 if wide_dy else T.bfloat16),
        Routed: T.Tensor((rows, channels), T.float32 if wide_routes else T.bfloat16),
        Shared: T.Tensor((rows, channels) if has_shared else (0,), T.bfloat16),
        Weight: T.Tensor((rank, channels), T.bfloat16),
        Out: T.Tensor((rows, rank), T.bfloat16),
    ):
        with T.Kernel(T.ceildiv(rank, block_n), T.ceildiv(rows, block_m), threads=128) as (bn, bm):
            left = T.alloc_shared((block_m, copy_k), T.bfloat16)
            right = T.alloc_shared((block_n, copy_k), T.bfloat16)
            acc = T.alloc_fragment((block_m, block_n), T.float32)
            T.clear(acc)
            for k in T.Pipelined(T.ceildiv(channels, copy_k), num_stages=2):
                for i, j in T.Parallel(block_m, copy_k):
                    row, col = bm * block_m + i, k * copy_k + j
                    value = T.alloc_var(T.bfloat16, init=0.0)
                    if row < rows and col < channels:
                        value = _scale_grad(Routed, Shared, DY, has_shared, row, col)
                    left[i, j] = value
                if channels % copy_k == 0:
                    T.copy(Weight[bn * block_n, k * copy_k], right)
                else:
                    for i, j in T.Parallel(block_n, copy_k):
                        feature, col = bn * block_n + i, k * copy_k + j
                        right[i, j] = T.if_then_else(
                            feature < rank and col < channels, Weight[feature, col], T.bfloat16(0)
                        )
                for group in T.unroll(copy_k // _MMA_K):
                    if channels % copy_k == 0 or k * copy_k + group * _MMA_K < channels:
                        T.gemm(
                            left[:, group * _MMA_K:(group + 1) * _MMA_K],
                            right[:, group * _MMA_K:(group + 1) * _MMA_K],
                            acc, transpose_B=True, policy=T.GemmWarpPolicy.FullRow,
                        )
            for i, j in T.Parallel(block_m, block_n):
                row, feature = bm * block_m + i, bn * block_n + j
                if row < rows and feature < rank:
                    Out[row, feature] = T.cast(acc[i, j], T.bfloat16)

    return cmix_input_vjp


@tilelang.jit(pass_configs=_PASSES)
def _rosa_embedding_vjp(features, vocab, id_dtype):
    rows = T.dynamic("rows")
    block_rows = 16

    @T.prim_func
    def rosa_embedding_vjp(
        DHidden: T.Tensor((rows, features), T.bfloat16),
        IDs: T.Tensor((rows,), id_dtype),
        Out: T.Tensor((vocab, features), T.float32),
    ):
        with T.Kernel(T.ceildiv(rows, block_rows), threads=128) as br:
            tokens = T.alloc_shared((block_rows,), id_dtype)
            for i in T.Parallel(block_rows):
                row = br * block_rows + i
                tokens[i] = T.if_then_else(row < rows, IDs[row], T.cast(-1, id_dtype))
            thread = T.get_thread_binding()
            for step in T.serial(T.ceildiv(block_rows * features, 128)):
                index = step * 128 + thread
                if index < block_rows * features:
                    row = br * block_rows + index // features
                    token = tokens[index // features]
                    if token >= 0 and token < vocab:
                        feature = index % features
                        T.atomic_add(Out[token, feature], T.cast(DHidden[row, feature], T.float32))

    return rosa_embedding_vjp


@tilelang.jit(pass_configs=_PASSES)
def _epilogue_bias_vjp(channels, has_shared, wide_routes, wide_dy):
    rows = T.dynamic("rows")
    block_c = 64

    @T.prim_func
    def cmix_bias_vjp(
        Routed: T.Tensor((rows, channels), T.float32 if wide_routes else T.bfloat16),
        Shared: T.Tensor((rows, channels) if has_shared else (0,), T.bfloat16),
        DY: T.Tensor((rows, channels), T.float32 if wide_dy else T.bfloat16),
        Partial: T.Tensor((T.ceildiv(rows, _BIAS_ROWS), channels), T.float32),
    ):
        with T.Kernel(T.ceildiv(rows, _BIAS_ROWS), T.ceildiv(channels, block_c), threads=128) as (br, bc):
            dscale = T.alloc_fragment((_BIAS_ROWS, block_c), T.float32)
            column_sum = T.alloc_fragment((block_c,), T.float32)
            for i, j in T.Parallel(_BIAS_ROWS, block_c):
                row, col = br * _BIAS_ROWS + i, bc * block_c + j
                dscale[i, j] = 0.0
                if row < rows and col < channels:
                    dscale[i, j] = T.cast(_scale_grad(Routed, Shared, DY, has_shared, row, col), T.float32)
            T.reduce_sum(dscale, column_sum, dim=0)
            for j in T.Parallel(block_c):
                col = bc * block_c + j
                if col < channels:
                    Partial[br, col] = column_sum[j]

    return cmix_bias_vjp


def _id_dtype(ids):
    return "int64" if ids is not None and ids.dtype == torch.int64 else "int32"


def _kernel_input(tensor):
    return _aligned(tensor.contiguous())


def _rows(tensor):
    return _kernel_input(tensor.reshape(-1, tensor.shape[-1]))


def _deepembed_projection_config(rows, channels, rank):
    return (32, 16, 2, 128) if rows >= 1024 and channels % 128 == 0 and rank <= 16 else None


def _forward(routed, shared, normed, ids, s_emb, s1, s2, s0, rosa_ids, rosa_emb, rosa_proj, res):
    rows = _rows(routed)
    rank = 0 if s1 is None else s1.shape[1]
    empty = rows.new_empty(0, dtype=torch.bfloat16)
    p, ss = empty.new_empty(0), empty.new_empty(0)
    if rows.shape[0] == 0:
        if rank:
            p, ss = empty.new_empty((0, rank)), empty.new_empty((0, rank))
        return torch.empty_like(routed, dtype=res.dtype if res is not None else torch.bfloat16), p, ss
    if rank:
        normed_rows = _rows(normed)
        p = _linear_forward(
            normed_rows, s1.t(), None, torch.bfloat16,
            _deepembed_projection_config(*normed_rows.shape, rank),
        )
        ss = torch.empty_like(p)
        _deepembed_lookup(rank, s_emb.shape[0], _id_dtype(ids))(
            p, _kernel_input(ids.reshape(-1)), s_emb.contiguous().view(-1, rank, rank),
            empty, ss, rows.new_empty(0, dtype=torch.float32),
        )
    rosa_dim = 0 if rosa_emb is None else rosa_emb.shape[1]
    vocab = 0 if rosa_emb is None else rosa_emb.shape[0]
    y = torch.empty_like(rows, dtype=res.dtype if res is not None else torch.bfloat16)
    _epilogue(
        rows.shape[1], rank, rosa_dim, vocab, _id_dtype(rosa_ids), shared is not None, res is not None,
        wide_routes=rows.dtype == torch.float32, wide_res=y.dtype == torch.float32, small=rows.shape[0] <= 32, scalar_rosa=rosa_emb is not None and rosa_emb.data_ptr() % 16 != 0,
    )(
        rows, empty if shared is None else _rows(shared), ss,
        empty if s2 is None else _kernel_input(s2), empty if s0 is None else _kernel_input(s0),
        rows.new_empty(0, dtype=torch.int32) if rosa_ids is None else _kernel_input(rosa_ids.reshape(-1)),
        empty if rosa_emb is None else rosa_emb.contiguous(), empty if rosa_proj is None else _kernel_input(rosa_proj),
        empty if res is None else _rows(res), empty, y,
    )
    return y.view_as(routed), p, ss


def _gradient_sources(saved, needed):
    routed, _, normed, _, s_emb, s1, s2, s0, _, rosa_emb, rosa_proj, _, _ = saved
    return (
        routed if s1 is not None and (needed[0] or needed[1]) else None,
        normed if needed[2] else None,
        s_emb if needed[4] else None,
        s1 if needed[5] else None,
        s2 if needed[6] else None,
        s0 if needed[7] else None,
        rosa_emb if needed[9] else None,
        rosa_proj if needed[10] else None,
    )


def _vjp(dy, saved, needed):
    routed, shared, normed, ids, s_emb, s1, s2, s0, rosa_ids, rosa_emb, rosa_proj, p, ss = saved
    if dy.numel() == 0:
        return tuple(None if t is None else t.new_zeros(t.shape) for t in _gradient_sources(saved, needed))
    dy = _rows(dy)
    wide_dy = dy.dtype == torch.float32
    empty = dy.new_empty(0, dtype=torch.bfloat16)
    empty_ids = dy.new_empty(0, dtype=torch.int32)
    drouted = dnormed = d_s_emb = d_s1 = d_s2 = d_s0 = d_rosa_emb = d_rosa_proj = None
    channels = dy.shape[-1]
    if s1 is not None:
        rank = s1.shape[1]
        need_dp = needed[2] or needed[5]
        need_dss = need_dp or needed[4]
        need_dscale = need_dss or needed[6] or needed[7]
        need_drouted = needed[0] or needed[1]
        wide_routes = routed.dtype == torch.float32
        rows = _rows(routed) if need_dscale else empty
        has_shared = shared is not None
        shared_rows = _rows(shared) if has_shared and need_dscale else empty
        weight = _kernel_input(s2) if need_drouted or need_dss else empty
        if need_drouted:
            drouted = torch.empty_like(dy, dtype=routed.dtype)
            _epilogue(channels, rank, 0, 0, "int32", False, False, True, wide_routes=wide_routes, wide_res=wide_dy)(
                empty, empty, ss, weight, _kernel_input(s0), empty_ids, empty, empty, empty, dy, drouted,
            )
            drouted = drouted.view_as(routed)
        partial = dy.new_empty(
            (tilelang.cdiv(dy.shape[0], _BIAS_ROWS), channels) if needed[7] else (0,),
            dtype=torch.float32,
        )
        if needed[6]:
            d_s2 = s2.new_empty(s2.shape)
            _epilogue_weight_vjp(
                channels, rank, 0, "int32", has_shared, needed[7],
                dy.shape[0] % _WEIGHT_COPY_ROWS == 0, wide_routes, wide_dy,
            )(
                dy, rows, shared_rows, empty_ids, ss, d_s2, partial,
            )
        if needed[7]:
            if not needed[6]:
                _epilogue_bias_vjp(channels, has_shared, wide_routes, wide_dy)(rows, shared_rows, dy, partial)
            d_s0 = sum_partials(partial)
        if need_dss:
            dss = torch.empty_like(ss)
            _epilogue_input_vjp(channels, rank, has_shared, wide_routes, wide_dy)(dy, rows, shared_rows, weight, dss)
            dp = torch.empty_like(p) if need_dp else empty
            emb_shape = (s_emb.shape[0], rank, rank)
            emb = s_emb.contiguous().view(emb_shape) if need_dp else empty
            accum = s_emb.new_zeros(emb_shape, dtype=torch.float32) if needed[4] else s_emb.new_empty(0, dtype=torch.float32)
            _deepembed_lookup(rank, s_emb.shape[0], _id_dtype(ids), True, need_dp, needed[4])(
                p, _kernel_input(ids.reshape(-1)), emb, dss, dp, accum,
            )
            if needed[4]:
                d_s_emb = accum.to(s_emb.dtype).view_as(s_emb)
            del accum
            if needed[2]:
                dnormed = linear_input_vjp(dp, s1.t()).view_as(normed)
            if needed[5]:
                normed_rows = _rows(normed)
                if (
                    normed_rows.shape[0] >= 1024
                    and normed_rows.shape[0] % 128 == 0
                    and normed_rows.shape[1] % 64 == 0
                    and rank <= 16
                ):
                    d_s1 = _linear_forward(
                        dp.t().contiguous(), normed_rows.t(), None, s1.dtype, (16, 64, 2, 128),
                    ).t().contiguous()
                else:
                    d_s1 = linear_weight_vjp_fp32(dp, normed_rows).t().to(s1.dtype).contiguous()
    if needed[9] or needed[10]:
        # The ROSA projection itself produces BF16. Only its own gradient
        # crosses that cast. The residual and routed branch stay in FP32.
        dy = dy.bfloat16()
        ids = _kernel_input(rosa_ids.reshape(-1))
        vocab, dim = rosa_emb.shape
        if needed[9]:
            accum = rosa_emb.new_zeros(rosa_emb.shape, dtype=torch.float32)
            if 1024 <= dy.shape[0] <= 4096 and dy.shape[1] % 64 == 0 and dim == 128:
                hidden_grad = _linear_forward(dy, _kernel_input(rosa_proj).t(), None, dy.dtype, (16, 128, 2, 64))
            else:
                hidden_grad = linear_input_vjp(dy, rosa_proj)
            _rosa_embedding_vjp(dim, vocab, _id_dtype(ids))(hidden_grad, ids, accum)
            del hidden_grad
            d_rosa_emb = accum.to(rosa_emb.dtype)
            del accum
        if needed[10]:
            d_rosa_proj = rosa_proj.new_empty(rosa_proj.shape)
            valid = (ids >= 0) & (ids < vocab)
            gathered = torch.nn.functional.embedding(ids.clamp(0, vocab - 1), rosa_emb)
            gathered.masked_fill_(~valid[:, None], 0)
            _epilogue_weight_vjp(
                channels, dim, vocab, _id_dtype(ids), False, False,
                dy.shape[0] % _ROSA_WEIGHT_COPY_ROWS == 0,
            )(
                dy, empty, empty, ids, _kernel_input(gathered), d_rosa_proj, dy.new_empty(0, dtype=torch.float32),
            )
    return drouted, dnormed, d_s_emb, d_s1, d_s2, d_s0, d_rosa_emb, d_rosa_proj


def _backward(ctx, dy, vjp):
    saved = ctx.saved_tensors
    needed = ctx.needs_input_grad
    need_deep = saved[5] is not None and any(needed[i] for i in (0, 1, 2, 4, 5, 6, 7))
    if need_deep or needed[9] or needed[10]:
        dr, dnormed, demb, ds1, ds2, ds0, dremb, drproj = vjp(dy, list(saved), list(needed))
    else:
        dr = dnormed = demb = ds1 = ds2 = ds0 = dremb = drproj = None
    if saved[5] is None:
        dr = dy
    return (
        dr if needed[0] else None, dr if needed[1] else None, dnormed, None,
        demb, ds1, ds2, ds0, None, dremb, drproj, dy if needed[11] else None,
    )


def _save_epilogue_inputs(ctx, inputs, p, ss):
    saved = inputs[:-1]
    if saved[5] is None:
        saved = (None, None, *saved[2:])
    ctx.save_for_backward(*saved, p, ss)


class _Epilogue(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *inputs):
        y, p, ss = _forward(*inputs)
        _save_epilogue_inputs(ctx, inputs, p, ss)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        return _backward(ctx, dy, _vjp)


@torch.library.custom_op("flashrwkv2::cmix_deepembed_rosa_forward", mutates_args=())
def _compiled_epilogue(
    routed: torch.Tensor, shared: torch.Tensor | None, normed: torch.Tensor | None, ids: torch.Tensor | None,
    s_emb: torch.Tensor | None, s1: torch.Tensor | None, s2: torch.Tensor | None, s0: torch.Tensor | None,
    rosa_ids: torch.Tensor | None, rosa_emb: torch.Tensor | None, rosa_proj: torch.Tensor | None,
    res: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _forward(routed, shared, normed, ids, s_emb, s1, s2, s0, rosa_ids, rosa_emb, rosa_proj, res)


@_compiled_epilogue.register_fake
def _compiled_epilogue_fake(routed, shared, normed, ids, s_emb, s1, s2, s0, rosa_ids, rosa_emb, rosa_proj, res):
    features = (0,) if s1 is None else (routed.numel() // routed.shape[-1], s1.shape[1])
    y = torch.empty_like(routed, dtype=res.dtype if res is not None else torch.bfloat16)
    return y, y.new_empty(features, dtype=torch.bfloat16), y.new_empty(features, dtype=torch.bfloat16)


def _compiled_epilogue_context(ctx, inputs, output):
    p, ss = output[1:]
    _save_epilogue_inputs(ctx, inputs, p, ss)
    ctx.mark_non_differentiable(p, ss)


@torch.library.custom_op(
    "flashrwkv2::cmix_deepembed_rosa_backward", mutates_args=(),
    schema="(Tensor dy, Tensor?[] saved, bool[] needed) -> (Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?)",
)
def _compiled_epilogue_vjp(dy, saved, needed):
    return _vjp(dy, saved, needed)


@_compiled_epilogue_vjp.register_fake
def _compiled_epilogue_vjp_fake(dy, saved, needed):
    return tuple(None if t is None else t.new_empty(t.shape) for t in _gradient_sources(saved, needed))


def _compiled_epilogue_backward(ctx, dy, unused_p, unused_ss):
    return _backward(ctx, dy, _compiled_epilogue_vjp)


_compiled_epilogue.register_autograd(_compiled_epilogue_backward, setup_context=_compiled_epilogue_context)


def deepembed_rosa(*inputs):
    if torch.compiler.is_compiling():
        return _compiled_epilogue(*inputs)[0]
    if not torch.is_grad_enabled():
        return _forward(*inputs)[0]
    return _Epilogue.apply(*inputs)


_ROSA_SCAN = r"""
#include <stdint.h>
template <typename Id>
__device__ __forceinline__ int64_t rosa_token(
    const Id* input, const int* history, int base, int position) {
    return position < base ? history[position] : input[position - base];
}

template <typename Id>
__device__ void rosa_short(
    const Id* input, const int* history, int base, int p, int64_t* output) {
    __shared__ int nearest;
    __shared__ int first_mismatch;
    const int lane = threadIdx.x;
    const int64_t token = rosa_token(input, history, base, p);
    if (lane == 0) nearest = -1;
    __syncthreads();
    int recent = -1;
    for (int j = p - 1 - lane; j >= 0; j -= blockDim.x) {
        if (rosa_token(input, history, base, j) == token) {
            recent = j;
            break;
        }
    }
    for (int delta = 16; delta; delta /= 2)
        recent = max(recent, __shfl_xor_sync(0xffffffff, recent, delta));
    if ((lane & 31) == 0) atomicMax(&nearest, recent);
    __syncthreads();
    const int candidate = nearest;
    if (candidate < 0) return;

    // Establish a lower bound from the most recent occurrence. With repeated
    // tokens the bound can eliminate every older candidate.
    if (lane == 0) first_mismatch = candidate + 1;
    __syncthreads();
    int mismatch = candidate + 1;
    for (int d = lane; d <= candidate; d += blockDim.x) {
        if (rosa_token(input, history, base, candidate - d) !=
            rosa_token(input, history, base, p - d)) {
            mismatch = d;
            break;
        }
    }
    for (int delta = 16; delta; delta /= 2)
        mismatch = min(mismatch, __shfl_xor_sync(0xffffffff, mismatch, delta));
    if ((lane & 31) == 0) atomicMin(&first_mismatch, mismatch);
    __syncthreads();
    const int bound = first_mismatch;
    const int64_t bound_token = rosa_token(input, history, base, p - bound);
    unsigned long long best = lane == 0 ? (uint64_t(bound) << 32) | candidate : 0;
    for (int j = candidate - 1 - lane; j >= bound; j -= blockDim.x) {
        if (rosa_token(input, history, base, j) != token ||
            rosa_token(input, history, base, j - bound) != bound_token) continue;
        int length = 1;
        while (length <= j && rosa_token(input, history, base, j - length) ==
                              rosa_token(input, history, base, p - length)) ++length;
        if (length > bound) best = max(best, (static_cast<unsigned long long>(length) << 32) | uint32_t(j));
    }
    for (int delta = 16; delta; delta /= 2)
        best = max(best, __shfl_xor_sync(0xffffffff, best, delta));
    if ((lane & 31) == 0 && best)
        atomicMax(reinterpret_cast<unsigned long long*>(output), best);
}

template <typename Id>
__device__ void rosa_diagonals(
    const Id* input, const int* history, int base, int length, int tile, int64_t* output) {
    const int distance = tile * blockDim.x + threadIdx.x + 1;
    const int end = base + length;
    // Along one diagonal, equality extends the previous common suffix by one.
    // Seed at the boundary so chunked prefill also sees the committed history.
    int run = 0;
    for (int p = base - 1; p >= distance &&
         rosa_token(input, history, base, p) == rosa_token(input, history, base, p - distance); --p)
        ++run;
    const int first = max(base, tile * int(blockDim.x) + 1);
    for (int p = first; p < end; ++p) {
        run = p >= distance && rosa_token(input, history, base, p) ==
                               rosa_token(input, history, base, p - distance) ? run + 1 : 0;
        unsigned long long rank = run ? (uint64_t(run) << 32) | uint32_t(p - distance) : 0;
        for (int delta = 16; delta; delta /= 2)
            rank = max(rank, __shfl_xor_sync(0xffffffff, rank, delta));
        if ((threadIdx.x & 31) == 0 && rank)
            atomicMax(reinterpret_cast<unsigned long long*>(output + p - base), rank);
    }
}
"""


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True})
def _rosa_match(id_dtype, has_history):
    rows, batch, slots, capacity = T.dynamic("rows, batch, slots, capacity")

    @T.prim_func
    def kernel(
        Ids: T.Tensor((rows,), id_dtype),
        History: T.Tensor((slots, capacity), "int32"),
        CU: T.Tensor((batch + 1,), "int32"),
        Sources: T.Tensor((batch,), "int32"),
        Bases: T.Tensor((batch,), "int32"),
        Lengths: T.Tensor((batch,), "int32"),
        Status: T.Tensor((3,), "int32"),
        Matches: T.Tensor((rows,), "int64"),
        scan_tiles: T.int32,
    ):
        with T.Kernel(scan_tiles, batch, threads=128, prelude=_ROSA_SCAN) as (tile, seq):
            if Status[0] == 0 and seq < Status[2]:
                start, length = CU[seq], Lengths[seq]
                base = Bases[seq] if has_history else 0
                history = T.int64(Sources[seq]) * capacity if has_history else 0
                if length <= 8:
                    if tile < length:
                        T.evaluate(T.call_extern(
                            "void", "rosa_short", Ids.access_ptr("r", offset=start),
                            History.access_ptr("r", offset=history), base, base + tile,
                            Matches.access_ptr("rw", offset=start + tile),
                        ))
                elif tile * 128 + 1 < base + length:
                    T.evaluate(T.call_extern(
                        "void", "rosa_diagonals", Ids.access_ptr("r", offset=start),
                        History.access_ptr("r", offset=history), base, length, tile,
                        Matches.access_ptr("rw", offset=start),
                    ))

    return kernel


@tilelang.jit
def _rosa_finish(id_dtype, has_history):
    rows, batch, slots, capacity = T.dynamic("rows, batch, slots, capacity")

    @T.prim_func
    def kernel(
        Ids: T.Tensor((rows,), id_dtype),
        History: T.Tensor((slots, capacity), "int32"),
        CU: T.Tensor((batch + 1,), "int32"),
        Sources: T.Tensor((batch,), "int32"),
        Bases: T.Tensor((batch,), "int32"),
        Status: T.Tensor((3,), "int32"),
        Matches: T.Tensor((rows,), "int64"),
        Output: T.Tensor((rows,), "int64"),
    ):
        with T.Kernel(T.ceildiv(rows, 128), threads=128) as tile:
            for t in T.Parallel(128):
                row = tile * 128 + t
                if row < rows:
                    Output[row] = -1
                    if Status[0] == 0 and Matches[row] != 0:
                        lo = T.alloc_var("int32", init=0)
                        hi = T.alloc_var("int32", init=Status[2])
                        while lo < hi:
                            mid = (lo + hi) // 2
                            if CU[mid + 1] <= row:
                                lo = mid + 1
                            else:
                                hi = mid
                        successor = T.cast(Matches[row] & T.int64(0xffffffff), "int32") + 1
                        base = Bases[lo] if has_history else 0
                        if has_history and successor < base:
                            Output[row] = History[Sources[lo], successor]
                        else:
                            Output[row] = Ids[CU[lo] + successor - base]

    return kernel


@tilelang.jit
def _rosa_write(id_dtype, width, commit, copy_prefix):
    rows, batch, slots, capacity = T.dynamic("rows, batch, slots, capacity")

    @T.prim_func
    def kernel(
        Ids: T.Tensor((rows,), id_dtype),
        History: T.Tensor((slots, capacity), "int32"),
        PoolLengths: T.Tensor((slots,), "int32"),
        CU: T.Tensor((batch + 1,), "int32"),
        Sources: T.Tensor((batch,), "int32"),
        Destinations: T.Tensor((batch, width), "int32"),
        Bases: T.Tensor((batch,), "int32"),
        Lengths: T.Tensor((batch,), "int32"),
        Status: T.Tensor((3,), "int32"),
        write_tiles: T.int32,
    ):
        with T.Kernel(write_tiles, batch, width, threads=128) as (tile, seq, step):
            if Status[0] == 0 and seq < Status[2] and Lengths[seq] > 0:
                dst = Destinations[seq, step]
                if dst >= 0:
                    src, base, start = Sources[seq], Bases[seq], CU[seq]
                    per_token = T.if_then_else(width > 1, Destinations[seq, 1] >= 0, False)
                    total = base + T.if_then_else(per_token, step + 1, Lengths[seq])
                    for t in T.Parallel(256):
                        position = tile * 256 + t + (0 if copy_prefix else base)
                        if position < total:
                            if position >= base:
                                History[dst, position] = T.cast(Ids[start + position - base], "int32")
                            elif src != dst:
                                History[dst, position] = History[src, position]
                    if commit and tile == 0 and T.get_thread_binding() == 0:
                        PoolLengths[dst] = total

    return kernel


@tilelang.jit
def _rosa_copy():
    batch, source_slots, destination_slots, capacity = T.dynamic("batch, source_slots, destination_slots, capacity")

    @T.prim_func
    def kernel(
        Source: T.Tensor((source_slots, capacity), "int32"),
        Destination: T.Tensor((destination_slots, capacity), "int32"),
        PoolLengths: T.Tensor((destination_slots,), "int32"),
        Src: T.Tensor((batch,), "int32"),
        Dst: T.Tensor((batch,), "int32"),
        Lengths: T.Tensor((batch,), "int32"),
        Status: T.Tensor((3,), "int32"),
    ):
        with T.Kernel(T.ceildiv(capacity, 256), batch, threads=128) as (tile, seq):
            if Status[0] == 0 and seq < Status[2]:
                length = Lengths[seq]
                for t in T.Parallel(256):
                    position = tile * 256 + t
                    if position < length:
                        Destination[Dst[seq], position] = Source[Src[seq], position]
                if tile == 0 and T.get_thread_binding() == 0:
                    PoolLengths[Dst[seq]] = length

    return kernel


def rosa_matches(ids, cu, status, lengths, max_positions, max_chunk, *, history=None, sources=None, bases=None):
    has_history = history is not None
    if not has_history:
        history, sources, bases = cu[:0].view(0, 0), lengths, lengths
    matches = torch.zeros_like(ids, dtype=torch.int64)
    output = torch.empty_like(matches)
    scan_tiles = max_chunk if max_chunk <= 8 else max(8, (max_positions + 127) // 128)
    _rosa_match(_id_dtype(ids), has_history)(
        ids, history, cu, sources, bases, lengths, status, matches, scan_tiles,
    )
    _rosa_finish(_id_dtype(ids), has_history)(ids, history, cu, sources, bases, status, matches, output)
    return output
