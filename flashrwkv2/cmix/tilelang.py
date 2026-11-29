# SPDX-License-Identifier: MIT
"""RWKV-7S DeepEmbed and ROSA training epilogue with recomputed VJPs."""

import tilelang
import tilelang.language as T
import torch
from torch.autograd.function import once_differentiable

from .._internal.elementwise import sum_partials
from .._internal.linear import _aligned, linear_input_vjp, linear_weight_vjp_fp32
from .._internal.linear import _forward as _linear_forward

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


@torch.library.custom_op("flashrwkv2::cmix_deepembed_rosa_epilogue_forward", mutates_args=())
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
    "flashrwkv2::cmix_deepembed_rosa_epilogue_backward", mutates_args=(),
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


def deepembed_rosa_epilogue(*inputs):
    if torch.compiler.is_compiling():
        return _compiled_epilogue(*inputs)[0]
    return _Epilogue.apply(*inputs)
