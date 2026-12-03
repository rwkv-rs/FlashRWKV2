# SPDX-License-Identifier: MIT
"""TileLang kernels for RWKV-7S packed MoE ChannelMix (inference and training)."""

import tilelang
import tilelang.language as T
import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from .._internal.elementwise import sum_partials
from .._internal.linear import _aligned, linear_input_vjp, linear_weight_vjp_fp32
from .._internal.linear import _forward as _linear_forward
from ..post_norm.tilelang import _normalize, _row_layout


@tilelang.jit(
    pass_configs={"tl.enable_fast_math": False, "tl.disable_vectorize_256": True},
    compile_flags=["--fmad=false"],
)
def _prep_rows(channels: int, eps: float, save: bool, fp8: bool, decode: bool):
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
        X: T.Tensor((rows, channels), T.bfloat16),
        Res: T.Tensor((rows, channels), T.bfloat16),
        Weight: T.Tensor((channels,), T.bfloat16),
        Bias: T.Tensor((channels,), T.bfloat16),
        Mix: T.Tensor((channels,), T.bfloat16),
        Pool: T.Tensor((slots, channels), T.bfloat16),
        Indices: T.Tensor((rows if decode else batch,), T.int32),
        Status: T.Tensor((3,), T.int32),
        Saved: T.Tensor((rows if save else 0, channels), T.bfloat16),
        ResOut: T.Tensor((rows, channels), T.bfloat16),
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
                        values[r, c] = T.cast(T.cast(X[row, c], T.float32) + T.cast(Res[row, c], T.float32), T.bfloat16)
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
    res_out, normed = torch.empty_like(x), torch.empty_like(x)
    flat = torch.empty_like(x) if decode else x.new_empty((0, channels))
    fp8_rows = rows if quantize_fp8 else 0
    fp8 = x.new_empty((fp8_rows, channels), dtype=torch.float8_e4m3fn)
    scale = x.new_empty((fp8_rows, 1), dtype=torch.float32)
    _prep_rows(channels, eps, saved is not None, quantize_fp8, decode)(
        x, res, weight, bias, mix, pool, indices, status, x.new_empty((0, channels)) if saved is None else saved,
        res_out, normed, flat, fp8, scale,
    )
    return res_out, normed, flat, fp8 if quantize_fp8 else None, scale if quantize_fp8 else None


@tilelang.jit(pass_configs={"tl.enable_fast_math": False}, out_idx=[3])
def _router_logits(channels: int, experts: int, weight_dtype: str):
    rows = T.dynamic("rows")
    block = min(256, tilelang.next_power_of_2(channels))
    threads = max(32, min(block, 128))
    layout = T.Fragment(
        (block,), forward_thread_fn=lambda c: c % threads,
        forward_index_fn=lambda c: c // threads,
    )

    @T.prim_func
    def kernel(
        Flat: T.Tensor((rows, channels), T.bfloat16),
        Router: T.Tensor((experts, channels), weight_dtype),
        Status: T.Tensor((3,), T.int32),
        Logits: T.Tensor((rows, experts), T.float32),
    ):
        with T.Kernel(rows, experts, threads=threads) as (row, expert):
            partial = T.alloc_fragment((block,), T.float32)
            result = T.alloc_fragment((1,), T.float32)
            T.annotate_layout({partial: layout})
            if Status[0] == 0 and row < Status[1]:
                T.clear(partial)
                for k in T.serial(T.ceildiv(channels, block)):
                    for c in T.Parallel(block):
                        channel = k * block + c
                        if channel < channels:
                            partial[c] += (
                                T.cast(Flat[row, channel], T.float32)
                                * T.cast(Router[expert, channel], T.float32)
                            )
                T.reduce_sum(partial, result, dim=0)
                if T.get_thread_binding() == 0:
                    Logits[row, expert] = result[0]

    return kernel


@tilelang.jit(pass_configs={"tl.enable_fast_math": False}, out_idx=[3])
def _router_prefill_logits(
    channels: int, experts: int, weight_dtype: str,
    block_m: int, block_n: int,
):
    rows = T.dynamic("rows")
    block_k = 64
    row_threads, expert_threads = 8, 16
    thread_m, thread_n = block_m // row_threads, block_n // expert_threads
    # Pad each row by one shared-memory bank for the per-K register loads.
    weight_pad = 1 if weight_dtype == "float32" else 2

    @T.prim_func
    def kernel(
        Flat: T.Tensor((rows, channels), T.bfloat16),
        Router: T.Tensor((experts, channels), weight_dtype),
        Status: T.Tensor((3,), T.int32),
        Logits: T.Tensor((rows, experts), T.float32),
    ):
        with T.Kernel(T.ceildiv(rows, block_m), T.ceildiv(experts, block_n), threads=row_threads * expert_threads) as (bm, bn):
            x = T.alloc_shared((block_m, block_k + 2), T.bfloat16)
            w = T.alloc_shared((block_n, block_k + weight_pad), weight_dtype)
            x_values = T.alloc_local((thread_m,), T.float32)
            w_values = T.alloc_local((thread_n,), T.float32)
            result = T.alloc_local((thread_m, thread_n), T.float32)
            lane = T.get_thread_binding()
            row_lane = lane // expert_threads
            expert_lane = lane % expert_threads

            if Status[0] == 0 and bm * block_m < Status[1]:
                T.clear(result)
                for tile in T.serial(T.ceildiv(channels, block_k)):
                    for m, k in T.Parallel(block_m, block_k):
                        row = bm * block_m + m
                        channel = tile * block_k + k
                        x[m, k] = T.if_then_else(row < Status[1] and channel < channels, Flat[row, channel], 0)
                    for n, k in T.Parallel(block_n, block_k):
                        expert = bn * block_n + n
                        channel = tile * block_k + k
                        w[n, k] = T.if_then_else(expert < experts and channel < channels, Router[expert, channel], 0)
                    T.sync_threads()
                    for k in T.unroll(block_k):
                        for m in T.unroll(thread_m):
                            x_values[m] = T.cast(x[m * row_threads + row_lane, k], T.float32)
                        for n in T.unroll(thread_n):
                            w_values[n] = T.cast(w[n * expert_threads + expert_lane, k], T.float32)
                        for m in T.unroll(thread_m):
                            for n in T.unroll(thread_n):
                                result[m, n] = T.fma(x_values[m], w_values[n], result[m, n])
                    T.sync_threads()
                for m in T.unroll(thread_m):
                    for n in T.unroll(thread_n):
                        row = bm * block_m + m * row_threads + row_lane
                        expert = bn * block_n + n * expert_threads + expert_lane
                        if row < Status[1] and expert < experts:
                            Logits[row, expert] = result[m, n]

    return kernel


@tilelang.jit(pass_configs={"tl.enable_fast_math": False}, out_idx=[4, 5])
def _router_topk(experts: int, top_k: int, has_bias: bool, normalize: bool):
    rows = T.dynamic("rows")
    block = max(32, tilelang.next_power_of_2(experts))

    @T.prim_func
    def kernel(
        Logits: T.Tensor((rows, experts), T.float32),
        Bias: T.Tensor((experts if has_bias else 0,), T.float32),
        Status: T.Tensor((3,), T.int32),
        RoutedScale: T.float32,
        TopWeights: T.Tensor((rows, top_k), T.float32),
        TopIndices: T.Tensor((rows, top_k), T.int64),
    ):
        with T.Kernel(rows, threads=min(128, block)) as row:
            quality = T.alloc_fragment((block,), T.float32)
            remaining = T.alloc_fragment((block,), T.int32)
            candidates = T.alloc_fragment((block,), T.int32)
            high = T.alloc_fragment((1,), T.float32)
            first = T.alloc_fragment((1,), T.int32)
            selected = T.alloc_shared((top_k,), T.float32)
            denominator = T.alloc_var(T.float32, init=0)
            if Status[0] == 0 and row < Status[1]:
                for e in T.Parallel(block):
                    quality[e] = -T.infinity(T.float32)
                    remaining[e] = 0
                    if e < experts:
                        score = T.sigmoid(Logits[row, e])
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
                    value = T.sigmoid(Logits[row, index])
                    if normalize:
                        denominator += value
                    if T.get_thread_binding() == 0:
                        TopIndices[row, i] = T.cast(index, T.int64)
                        selected[i] = value
                    for e in T.Parallel(block):
                        if e == index:
                            quality[e] = -T.infinity(T.float32)
                            remaining[e] = 0
                T.sync_threads()
                for i in T.Parallel(top_k):
                    if normalize:
                        TopWeights[row, i] = selected[i] / (denominator + 1e-20) * RoutedScale
                    else:
                        TopWeights[row, i] = selected[i] * RoutedScale
            else:
                for i in T.Parallel(top_k):
                    TopIndices[row, i] = 0
                    TopWeights[row, i] = 0

    return kernel


def moe_router(flat, weight, bias, top_k, routed_scale, normalize, status):
    rows, channels = flat.shape
    experts = weight.shape[0]
    dtype = str(weight.dtype).removeprefix("torch.")
    if rows <= 32:
        logits = _router_logits(channels, experts, dtype)(flat, weight, status)
    else:
        matmul = torch.backends.cuda.matmul
        precision = getattr(matmul, "fp32_precision", None)
        reduced_precision = matmul.allow_tf32 if precision is None else precision not in ("none", "ieee")
        if reduced_precision:
            block_m, block_n = (8, 16) if rows < 512 else (64, 128)
            logits = _router_prefill_logits(channels, experts, dtype, block_m, block_n)(flat, weight, status)
        else:
            with torch.autocast(device_type="cuda", enabled=False):
                logits = F.linear(flat.float(), weight.float())
    return _router_topk(experts, top_k, bias is not None, normalize)(
        logits, logits.new_empty(0) if bias is None else bias, status, routed_scale,
    )


@tilelang.jit(pass_configs={"tl.enable_fast_math": False}, out_idx=[4])
def _deepembed_decode(channels: int, rank: int, id_dtype: str):
    rows, vocab = T.dynamic("rows, vocab")
    channel_tile = min(256, tilelang.next_power_of_2(channels))
    rank_tile = tilelang.next_power_of_2(rank)

    @T.prim_func
    def kernel(
        Normed: T.Tensor((rows, channels), T.bfloat16),
        Ids: T.Tensor((rows,), id_dtype),
        Emb: T.Tensor((vocab, rank, rank), T.bfloat16),
        S1: T.Tensor((channels, rank), T.bfloat16),
        SS: T.Tensor((rows, rank), T.bfloat16),
    ):
        with T.Kernel(rows, threads=256) as row:
            partial = T.alloc_fragment((channel_tile, rank_tile), T.float32)
            p = T.alloc_fragment((rank_tile,), T.float32)
            p_bf16 = T.alloc_shared((rank_tile,), T.bfloat16)
            products = T.alloc_fragment((rank_tile, rank_tile), T.float32)
            ss = T.alloc_fragment((rank_tile,), T.float32)
            token = Ids[row]
            T.device_assert(token >= 0 and token < vocab, "input_ids must index s_emb")
            if token >= 0 and token < vocab:
                T.clear(partial)
                for k in T.serial(T.ceildiv(channels, channel_tile)):
                    for c, r in T.Parallel(channel_tile, rank_tile):
                        channel = k * channel_tile + c
                        if channel < channels and r < rank:
                            partial[c, r] += T.cast(Normed[row, channel], T.float32) * T.cast(S1[channel, r], T.float32)
                T.reduce_sum(partial, p, dim=0)
                for r in T.Parallel(rank_tile):
                    p_bf16[r] = p[r]
                for j, r in T.Parallel(rank_tile, rank_tile):
                    products[j, r] = 0
                    if j < rank and r < rank:
                        products[j, r] = T.cast(p_bf16[j], T.float32) * T.cast(Emb[token, j, r], T.float32)
                T.reduce_sum(products, ss, dim=0)
                for r in T.Parallel(rank_tile):
                    if r < rank:
                        SS[row, r] = ss[r]

    return kernel


@tilelang.jit(pass_configs={"tl.enable_fast_math": False}, out_idx=[2])
def _rosa_gather(dim: int, id_dtype: str):
    rows, vocab = T.dynamic("rows, vocab")
    block = 128

    @T.prim_func
    def kernel(
        Tokens: T.Tensor((rows,), id_dtype),
        Emb: T.Tensor((vocab, dim), T.bfloat16),
        Gathered: T.Tensor((rows, dim), T.bfloat16),
    ):
        with T.Kernel(rows, T.ceildiv(dim, block), threads=128) as (row, tile):
            token = Tokens[row]
            T.device_assert(token < vocab, "nonnegative rosa_tokens must index rosa_emb")
            for i in T.Parallel(block):
                d = tile * block + i
                if d < dim:
                    Gathered[row, d] = 0
                    if token >= 0 and token < vocab:
                        Gathered[row, d] = Emb[token, d]

    return kernel


@tilelang.jit(pass_configs={"tl.enable_fast_math": False}, out_idx=[9], compile_flags=["--fmad=false"])
def _infer_epilogue(
    channels: int, has_shared: bool, has_res: bool, rank: int, rosa_dim: int,
    rosa_id_dtype: str, preprojected: bool,
):
    rows, rosa_vocab = T.dynamic("rows, rosa_vocab")
    block = 32 if rosa_dim and not preprojected else 128
    lanes = 128 // block
    rank_tile = max(lanes, tilelang.next_power_of_2(max(1, rank)))
    rosa_tile = max(lanes, min(32, tilelang.next_power_of_2(max(1, rosa_dim))))
    deep_layout = T.Fragment(
        (rank_tile, block),
        forward_thread_fn=lambda j, c: c * lanes + j % lanes,
        forward_index_fn=lambda j, c: j // lanes,
    )
    rosa_layout = T.Fragment(
        (block, rosa_tile),
        forward_thread_fn=lambda c, j: c * lanes + j % lanes,
        forward_index_fn=lambda c, j: j // lanes,
    )

    @T.prim_func
    def kernel(
        Routed: T.Tensor((rows, channels), T.bfloat16),
        Shared: T.Tensor((rows, channels), T.bfloat16),
        Res: T.Tensor((rows, channels), T.bfloat16),
        SS: T.Tensor((rows, channels if preprojected else rank), T.bfloat16),
        S2: T.Tensor((rank, channels), T.bfloat16),
        S0: T.Tensor((channels,), T.bfloat16),
        RosaTokens: T.Tensor((rows if rosa_dim else 0,), rosa_id_dtype),
        RosaEmb: T.Tensor((rosa_vocab, channels if preprojected else rosa_dim), T.bfloat16),
        RosaProj: T.Tensor((channels, rosa_dim), T.bfloat16),
        Out: T.Tensor((rows, channels), T.bfloat16),
    ):
        with T.Kernel(rows, T.ceildiv(channels, block), threads=128) as (row, tile):
            deep_scale = T.alloc_fragment((block,), T.float32)
            rosa_result = T.alloc_fragment((block,), T.float32)
            if rank and not preprojected:
                deep_products = T.alloc_fragment((rank_tile, block), T.float32)
                T.annotate_layout({deep_products: deep_layout})
                for j, c in T.Parallel(rank_tile, block):
                    channel = tile * block + c
                    deep_products[j, c] = 0
                    if j < rank and channel < channels:
                        deep_products[j, c] = T.cast(SS[row, j], T.float32) * T.cast(S2[j, channel], T.float32)
                T.reduce_sum(deep_products, deep_scale, dim=0)
            if rosa_dim and not preprojected:
                rosa_products = T.alloc_fragment((block, rosa_tile), T.float32)
                T.annotate_layout({rosa_products: rosa_layout})
                token = RosaTokens[row]
                T.device_assert(token < rosa_vocab, "nonnegative rosa_tokens must index rosa_emb")
                T.clear(rosa_products)
                if token >= 0 and token < rosa_vocab:
                    for k in T.serial(T.ceildiv(rosa_dim, rosa_tile)):
                        for c, j in T.Parallel(block, rosa_tile):
                            channel = tile * block + c
                            d = k * rosa_tile + j
                            if channel < channels and d < rosa_dim:
                                rosa_products[c, j] += T.cast(RosaProj[channel, d], T.float32) * T.cast(RosaEmb[token, d], T.float32)
                T.reduce_sum(rosa_products, rosa_result, dim=1)
            for c in T.Parallel(block):
                channel = tile * block + c
                if channel < channels:
                    value = T.cast(Routed[row, channel], T.float32)
                    if has_shared:
                        value = T.cast(value + T.cast(Shared[row, channel], T.float32), T.bfloat16)
                    if rank:
                        projected = T.cast(SS[row, channel] if preprojected else deep_scale[c], T.bfloat16)
                        scale = T.cast(T.cast(projected, T.float32) + T.cast(S0[channel], T.float32), T.bfloat16)
                        value = T.cast(value * T.cast(scale, T.float32), T.bfloat16)
                    if rosa_dim:
                        if preprojected:
                            rosa = T.if_then_else(RosaTokens[row] >= 0, RosaEmb[row, channel], T.cast(0, T.bfloat16))
                        else:
                            rosa = T.cast(rosa_result[c], T.bfloat16)
                        value = T.cast(value + T.cast(rosa, T.float32), T.bfloat16)
                    if has_res:
                        value = value + T.cast(Res[row, channel], T.float32)
                    Out[row, channel] = value

    return kernel


def moe_epilogue(out, shared, deepembed, rosa, residual):
    rows, channels = out.shape
    normed, ids, emb, s1, s2, s0 = deepembed
    rosa_tokens, rosa_emb, rosa_proj = rosa
    rank = s1.shape[1] if s1 is not None else 0
    rosa_dim = rosa_emb.shape[1] if rosa_emb is not None else 0
    rosa_id_dtype = str(rosa_tokens.dtype).removeprefix("torch.") if rosa_tokens is not None else "int32"
    preprojected = rows > 32
    if preprojected:
        ss = out
        with torch.autocast(device_type="cuda", enabled=False):
            if rank:
                ss = torch.bmm((normed @ s1).unsqueeze(1), emb.index_select(0, ids)).squeeze(1) @ s2
            if rosa_dim:
                rosa_emb = F.linear(_rosa_gather(rosa_dim, rosa_id_dtype)(rosa_tokens, rosa_emb), rosa_proj)
    else:
        ss = (_deepembed_decode(channels, rank, str(ids.dtype).removeprefix("torch."))(normed, ids, emb, s1)
              if rank else out.new_empty((rows, 0)))
    if not rosa_dim:
        rosa_tokens = out.new_empty(0, dtype=torch.int32)
    return _infer_epilogue(channels, shared is not None, residual is not None, rank, rosa_dim, rosa_id_dtype, preprojected)(
        out, out if shared is None else shared, out if residual is None else residual, ss,
        out.new_empty((0, channels)) if s2 is None else s2, out[0] if s0 is None else s0, rosa_tokens,
        (out if preprojected else out.new_empty((rows, 0))) if rosa_emb is None else rosa_emb,
        out.new_empty((channels, 0)) if rosa_proj is None else rosa_proj,
    )


_PASSES = {
    "tl.disable_wgmma": True,
    "tl.disable_warp_specialized": True,
    "tl.enable_fast_math": False,
}
_MMA_K = 32
_BIAS_ROWS = 64
_WEIGHT_COPY_ROWS = 256
_ROSA_WEIGHT_COPY_ROWS = 128


def _scale_grad(routed, shared, dy, has_shared, row, col):
    base = T.cast(routed[row, col], T.float32)
    if has_shared:
        base = T.cast(T.cast(T.ieee_add(base, T.cast(shared[row, col], T.float32)), T.bfloat16), T.float32)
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
                T.device_assert(row >= rows or (token >= 0 and token < vocab))
                tokens[i] = token
            if not backward or need_dp:
                for i, j in T.Parallel(block_rows, rank):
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
def _epilogue(channels, rank, rosa_dim, vocab, id_dtype, has_shared, has_res, backward=False):
    rows = T.dynamic("rows")
    wide = channels % 128 == 0
    block_m = 64 if backward and wide else 32
    block_n, block_k = (128 if wide else 64), _MMA_K
    policy = T.GemmWarpPolicy.Square if wide else T.GemmWarpPolicy.FullCol
    row_shape = (rows, channels)

    @T.prim_func
    def cmix_epilogue(
        Routed: T.Tensor(row_shape if not backward else (0,), T.bfloat16),
        Shared: T.Tensor(row_shape if has_shared else (0,), T.bfloat16),
        SS: T.Tensor((rows, rank) if rank else (0,), T.bfloat16),
        S2: T.Tensor((rank, channels) if rank else (0,), T.bfloat16),
        S0: T.Tensor((channels,) if rank else (0,), T.bfloat16),
        RosaIDs: T.Tensor((rows,) if rosa_dim else (0,), id_dtype),
        RosaEmb: T.Tensor((vocab, rosa_dim) if rosa_dim else (0,), T.bfloat16),
        RosaProj: T.Tensor((channels, rosa_dim) if rosa_dim else (0,), T.bfloat16),
        Res: T.Tensor(row_shape if has_res else (0,), T.bfloat16),
        DY: T.Tensor(row_shape if backward else (0,), T.bfloat16),
        Y: T.Tensor(row_shape, T.bfloat16),
    ):
        with T.Kernel(T.ceildiv(channels, block_n), T.ceildiv(rows, block_m), threads=128) as (bn, bm):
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
                    T.device_assert(token < vocab)
                    ids[i] = token
                for k in T.Pipelined(T.ceildiv(rosa_dim, block_k), num_stages=2):
                    for i, j in T.Parallel(block_m, block_k):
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
            output_values = T.alloc_fragment((block_m, block_n), T.bfloat16)
            if backward:
                T.copy(DY[bm * block_m, bn * block_n], output_values)
            else:
                T.copy(Routed[bm * block_m, bn * block_n], output_values)
            if has_shared:
                shared_values = T.alloc_fragment((block_m, block_n), T.bfloat16)
                T.copy(Shared[bm * block_m, bn * block_n], shared_values)
            if has_res:
                res_values = T.alloc_fragment((block_m, block_n), T.bfloat16)
                T.copy(Res[bm * block_m, bn * block_n], res_values)
            for i, j in T.Parallel(block_m, block_n):
                col = bn * block_n + j
                value = T.cast(output_values[i, j], T.float32)
                if has_shared:
                    value = T.cast(T.cast(T.ieee_add(value, T.cast(shared_values[i, j], T.float32)), T.bfloat16), T.float32)
                if rank:
                    projected = T.cast(T.cast(scale[i, j], T.bfloat16), T.float32)
                    bias = T.if_then_else(col < channels, T.cast(S0[col], T.float32), 0.0)
                    biased = T.cast(T.ieee_add(projected, bias), T.bfloat16)
                    value = T.cast(T.cast(T.ieee_mul(value, T.cast(biased, T.float32)), T.bfloat16), T.float32)
                if rosa_dim:
                    token = ids[i]
                    delta = T.if_then_else(
                        token >= 0 and token < vocab, T.cast(T.cast(rosa[i, j], T.bfloat16), T.float32), 0.0
                    )
                    value = T.cast(T.cast(T.ieee_add(value, delta), T.bfloat16), T.float32)
                if has_res:
                    value = T.ieee_add(value, T.cast(res_values[i, j], T.float32))
                output_values[i, j] = T.cast(value, T.bfloat16)
            T.copy(output_values, Y[bm * block_m, bn * block_n])

    return cmix_epilogue


@tilelang.jit(pass_configs=_PASSES)
def _epilogue_weight_vjp(channels, features, vocab, id_dtype, has_shared, need_bias, aligned_rows):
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
        DY: T.Tensor((rows, channels), T.bfloat16),
        Routed: T.Tensor((0,) if rosa else (rows, channels), T.bfloat16),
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
def _epilogue_input_vjp(channels, rank, has_shared):
    rows = T.dynamic("rows")
    block_m, block_n, copy_k = 64, 16, 64

    @T.prim_func
    def cmix_input_vjp(
        DY: T.Tensor((rows, channels), T.bfloat16),
        Routed: T.Tensor((rows, channels), T.bfloat16),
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
def _epilogue_bias_vjp(channels, has_shared):
    rows = T.dynamic("rows")
    block_c = 64

    @T.prim_func
    def cmix_bias_vjp(
        Routed: T.Tensor((rows, channels), T.bfloat16),
        Shared: T.Tensor((rows, channels) if has_shared else (0,), T.bfloat16),
        DY: T.Tensor((rows, channels), T.bfloat16),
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
    empty = rows.new_empty(0)
    p, ss = rows.new_empty(0), rows.new_empty(0)
    if rows.shape[0] == 0:
        if rank:
            p, ss = rows.new_empty((0, rank)), rows.new_empty((0, rank))
        return routed.clone(), p, ss
    if rank:
        normed_rows = _rows(normed)
        p = _linear_forward(
            normed_rows, s1.t(), None, torch.bfloat16,
            _deepembed_projection_config(*normed_rows.shape, rank),
        )
        ss = torch.empty_like(p)
        _deepembed_lookup(rank, s_emb.shape[0], _id_dtype(ids))(
            p, _kernel_input(ids.reshape(-1)), _kernel_input(s_emb).view(-1, rank, rank),
            empty, ss, rows.new_empty(0, dtype=torch.float32),
        )
    rosa_dim = 0 if rosa_emb is None else rosa_emb.shape[1]
    vocab = 0 if rosa_emb is None else rosa_emb.shape[0]
    y = torch.empty_like(rows)
    _epilogue(rows.shape[1], rank, rosa_dim, vocab, _id_dtype(rosa_ids), shared is not None, res is not None)(
        rows, empty if shared is None else _rows(shared), ss,
        empty if s2 is None else _kernel_input(s2), empty if s0 is None else _kernel_input(s0),
        rows.new_empty(0, dtype=torch.int32) if rosa_ids is None else _kernel_input(rosa_ids.reshape(-1)),
        empty if rosa_emb is None else _kernel_input(rosa_emb), empty if rosa_proj is None else _kernel_input(rosa_proj),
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
    empty = dy.new_empty(0)
    empty_ids = dy.new_empty(0, dtype=torch.int32)
    drouted = dnormed = d_s_emb = d_s1 = d_s2 = d_s0 = d_rosa_emb = d_rosa_proj = None
    channels = dy.shape[-1]
    if s1 is not None:
        rank = s1.shape[1]
        need_dp = needed[2] or needed[5]
        need_dss = need_dp or needed[4]
        need_dscale = need_dss or needed[6] or needed[7]
        need_drouted = needed[0] or needed[1]
        rows = _rows(routed) if need_dscale else empty
        has_shared = shared is not None
        shared_rows = _rows(shared) if has_shared and need_dscale else empty
        weight = _kernel_input(s2) if need_drouted or need_dss else empty
        if need_drouted:
            drouted = torch.empty_like(dy)
            _epilogue(channels, rank, 0, 0, "int32", False, False, True)(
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
                dy.shape[0] % _WEIGHT_COPY_ROWS == 0,
            )(
                dy, rows, shared_rows, empty_ids, ss, d_s2, partial,
            )
        if needed[7]:
            if not needed[6]:
                _epilogue_bias_vjp(channels, has_shared)(rows, shared_rows, dy, partial)
            d_s0 = sum_partials(partial)
        if need_dss:
            dss = torch.empty_like(ss)
            _epilogue_input_vjp(channels, rank, has_shared)(dy, rows, shared_rows, weight, dss)
            dp = torch.empty_like(p) if need_dp else empty
            emb_shape = (s_emb.shape[0], rank, rank)
            emb = _kernel_input(s_emb).view(emb_shape) if need_dp else empty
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
    return torch.empty_like(routed), routed.new_empty(features), routed.new_empty(features)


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
