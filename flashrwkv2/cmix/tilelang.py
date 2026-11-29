# SPDX-License-Identifier: MIT
"""TileLang inference glue for RWKV-7S packed MoE ChannelMix."""

import tilelang
import tilelang.language as T
import torch
import torch.nn.functional as F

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
    flat = torch.empty_like(x) if decode else x[:0]
    fp8_rows = rows if quantize_fp8 else 0
    fp8 = x.new_empty((fp8_rows, channels), dtype=torch.float8_e4m3fn)
    scale = x.new_empty((fp8_rows, 1), dtype=torch.float32)
    _prep_rows(channels, eps, saved is not None, quantize_fp8, decode)(
        x, res, weight, bias, mix, pool, indices, status, x[:0] if saved is None else saved,
        res_out, normed, flat, fp8, scale,
    )
    return res_out, normed, flat, fp8 if quantize_fp8 else None, scale if quantize_fp8 else None


@tilelang.jit(pass_configs={"tl.enable_fast_math": False}, out_idx=[3])
def _router_logits(channels: int, experts: int, weight_dtype: str, rows_per_block: int):
    rows = T.dynamic("rows")
    block = min(256, tilelang.next_power_of_2(channels))
    threads = max(32, min(block, 128))
    columns_per_thread = T.ceildiv(block, threads)
    weight_layout = T.Fragment(
        (block,), forward_thread_fn=lambda c: c % threads,
        forward_index_fn=lambda c: c // threads,
    )
    product_layout = T.Fragment(
        (rows_per_block, block), forward_thread_fn=lambda r, c: c % threads,
        forward_index_fn=lambda r, c: r * columns_per_thread + c // threads,
    )

    @T.prim_func
    def kernel(
        Flat: T.Tensor((rows, channels), T.bfloat16),
        Router: T.Tensor((experts, channels), weight_dtype),
        Status: T.Tensor((3,), T.int32),
        Logits: T.Tensor((rows, experts), T.float32),
    ):
        with T.Kernel(T.ceildiv(rows, rows_per_block), experts, threads=threads) as (tile, expert):
            weights = T.alloc_fragment((block,), T.float32)
            partial = T.alloc_fragment((rows_per_block, block), T.float32)
            result = T.alloc_fragment((rows_per_block,), T.float32)
            T.annotate_layout({weights: weight_layout, partial: product_layout})
            if Status[0] == 0 and tile * rows_per_block < Status[1]:
                T.clear(partial)
                for k in T.serial(T.ceildiv(channels, block)):
                    for c in T.Parallel(block):
                        channel = k * block + c
                        weights[c] = T.if_then_else(channel < channels, T.cast(Router[expert, channel], T.float32), 0)
                    for r, c in T.Parallel(rows_per_block, block):
                        row = tile * rows_per_block + r
                        channel = k * block + c
                        if channel < channels and row < Status[1]:
                            partial[r, c] += T.cast(Flat[row, channel], T.float32) * weights[c]
                T.reduce_sum(partial, result, dim=1)
                for r in T.Parallel(rows_per_block):
                    row = tile * rows_per_block + r
                    if row < Status[1]:
                        Logits[row, expert] = result[r]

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
        logits = _router_logits(channels, experts, dtype, 1)(flat, weight, status)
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
def _epilogue(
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
        ss = out[:, :0]
        if rank:
            ss = _deepembed_decode(channels, rank, str(ids.dtype).removeprefix("torch."))(normed, ids, emb, s1)
    if not rosa_dim:
        rosa_tokens = out.new_empty(0, dtype=torch.int32)
    return _epilogue(channels, shared is not None, residual is not None, rank, rosa_dim, rosa_id_dtype, preprojected)(
        out, out if shared is None else shared, out if residual is None else residual, ss,
        out[:0] if s2 is None else s2, out[0] if s0 is None else s0, rosa_tokens,
        (out if preprojected else out[:, :0]) if rosa_emb is None else rosa_emb,
        out.new_empty((channels, 0)) if rosa_proj is None else rosa_proj,
    )
