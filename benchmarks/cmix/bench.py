# SPDX-License-Identifier: MIT

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from _timing import measure_cuda, measure_training_cuda

import flashrwkv2
from flashrwkv2.cmix import (
    infer_cmix_forward_varlen,
    pretrain_cmix_bf16,
)
from flashrwkv2.tmix.wkv7 import prepare_tmix_wkv7_recurrent_metadata


def _torch_linear(x, weight, a=None, b=None):
    output = x @ weight.t()
    if a is not None:
        normalized = (
            a.float() / (a.float().norm(dim=0, keepdim=True) + 1.0e-6)
        ).bfloat16()
        features = x @ normalized.t()
        output = (
            output.float() + features.float() @ b.bfloat16().float().t()
        ).bfloat16()
    return output


def _torch_router(flat, weight, correction, top_k):
    scores = F.linear(flat.float(), weight).sigmoid()
    indices = (scores + correction).topk(top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    return weights / (weights.sum(-1, keepdim=True) + 1e-20), indices


def _set_matmul_precision(precision):
    matmul = torch.backends.cuda.matmul
    if hasattr(matmul, "fp32_precision"):
        matmul.fp32_precision = precision
    else:
        matmul.allow_tf32 = precision == "tf32"


def _check_router_vjp(actual, reference, inputs, expert_grad):
    weights, indices = actual
    ref_weights, ref_indices = reference
    ids, order = indices.sort(dim=1)
    ref_ids, ref_order = ref_indices.sort(dim=1)
    torch.testing.assert_close(ids, ref_ids)
    torch.testing.assert_close(weights.gather(1, order), ref_weights.gather(1, ref_order), atol=2e-6, rtol=2e-6)

    upstream = expert_grad.gather(1, indices)
    ref_upstream = expert_grad.gather(1, ref_indices)
    dx, dw = torch.autograd.grad(weights, inputs, upstream)
    ref_dx, ref_dw = torch.autograd.grad(ref_weights, inputs, ref_upstream)
    for grad, expected, tolerance in ((dx, ref_dx, 1e-3), (dw, ref_dw, 2e-5)):
        error = torch.linalg.vector_norm(grad.float() - expected.float())
        norm = torch.linalg.vector_norm(expected.float()).clamp_min(1e-8)
        assert error <= tolerance * norm, (error.item(), norm.item())
    return upstream, ref_upstream


def benchmark_rosa(args):
    from flashrwkv2.cmix import infer_cmix_rosa_forward_varlen, prepare_cmix_rosa_state, pretrain_cmix_rosa_forward

    batch, length = args.batch, args.seqlen
    period = 13
    positions = torch.arange(length + 1, device="cuda", dtype=torch.int32)
    ids = (positions[:-1] % period).repeat(batch, 1)
    expected = torch.where(positions[:-1] < period, -1, (positions[:-1] + 1) % period).long()
    slots = torch.arange(batch, device="cuda", dtype=torch.int32)
    bounds = torch.arange(batch + 1, device="cuda", dtype=torch.int32)
    state = prepare_cmix_rosa_state(batch, length + 1)
    next_ids = (positions[-1:] % period).expand(batch).contiguous()
    infer_cmix_rosa_forward_varlen(ids.flatten(), state=state, cu_seqlens=bounds * length, state_indices=slots)
    ticket = prepare_tmix_wkv7_recurrent_metadata(
        bounds, slots, total_tokens=batch, state_pool_size=batch, max_seqlen=1,
    )

    def pretrain():
        return pretrain_cmix_rosa_forward(ids)

    def decode():
        return infer_cmix_rosa_forward_varlen(
            next_ids, state=state, cu_seqlens=bounds, state_indices=slots, validated_metadata=ticket, commit=False,
        )

    expected_next = -1 if length < period else (length + 1) % period
    assert torch.equal(pretrain(), expected.expand_as(ids))
    assert torch.equal(decode(), next_ids.new_full((batch,), expected_next, dtype=torch.int64))
    timing = dict(warmup=5, batches=5, launches_per_batch=32, timing_mode=args.timing_mode)
    return {
        "operator": "rosa",
        "gpu": torch.cuda.get_device_name(),
        "batch": batch,
        "seqlen": length,
        "period": period,
        "pretrain": measure_cuda(pretrain, **timing),
        "decode": measure_cuda(decode, **timing),
    }


def benchmark_rwkv7s(args):
    from flashrwkv2.cmix import (
        pretrain_cmix_deepembed_rosa_bf16,
        pretrain_cmix_router_bf16,
        pretrain_cmix_tokenshift_bf16,
    )

    torch.manual_seed(args.seed)
    rows, channels = args.batch * args.seqlen, args.channels
    settings = {}
    metadata = ()

    def random(*shape):
        return (torch.randn(shape, device="cuda") * 0.02).bfloat16().requires_grad_()

    if args.operator == "pretrain-tokenshift":
        x = random(args.batch, args.seqlen, channels)
        mix, initial = random(channels), random(args.batch, channels)
        inputs = (x, mix, initial)
        upstream = ref_upstream = (torch.randn_like(x), torch.randn_like(initial))

        def fused():
            return pretrain_cmix_tokenshift_bf16(
                x, mix, initial_shift=initial, return_final_state=True,
            )

        def eager():
            previous = torch.cat((initial[:, None], x[:, :-1]), dim=1)
            mixed = (x.float() + (previous.float() - x.float()) * mix.float()).bfloat16()
            return mixed, x[:, -1].contiguous()

        name = "pretrain_cmix_tokenshift_bf16"
    elif args.operator == "pretrain-router":
        flat = torch.randn(rows, channels, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        weight = torch.randn(args.experts, channels, device="cuda").mul_(0.02).requires_grad_()
        correction = torch.randn(args.experts, device="cuda").mul_(0.1)
        inputs = (flat, weight)
        metadata = (correction,)
        expert_grad = torch.randn(rows, args.experts, device="cuda")
        routed_scale = 1.0

        def fused(with_ids=False):
            _, weights, indices = pretrain_cmix_router_bf16(flat, weight, correction, args.top_k, routed_scale, True)
            return (weights, indices) if with_ids else weights

        def eager(with_ids=False):
            weights, indices = _torch_router(flat, weight, correction, args.top_k)
            weights = weights * routed_scale
            return (weights, indices) if with_ids else weights

        _set_matmul_precision("ieee")
        try:
            actual = fused(with_ids=True)
            upstream, ref_upstream = _check_router_vjp(actual, eager(with_ids=True), inputs, expert_grad)
        finally:
            _set_matmul_precision(args.matmul_precision)

        # TF32 can change the selected set. Time the same per-token, per-expert
        # objective using each implementation's own IDs, outside the IEEE check.
        different_rows = 0
        if args.matmul_precision == "tf32":
            with torch.no_grad():
                _, timed_ids = eager(with_ids=True)
            ref_upstream = expert_grad.gather(1, timed_ids)
            different_rows = (actual[1].sort().values != timed_ids.sort().values).any(dim=1).sum().item()
        del actual, expert_grad
        name = "pretrain_cmix_router_bf16"
        settings = {
            "experts": args.experts,
            "top_k": args.top_k,
            "reference_matmul_precision": "ieee",
            "fp32_matmul_precision": args.matmul_precision,
            "timing_expert_set_mismatch_rows": different_rows,
            "forward": {
                label: measure_cuda(call, warmup=10, batches=5, launches_per_batch=10, timing_mode=args.timing_mode)
                for label, call in (("tilelang", fused), ("torch", eager))
            },
        }
    else:
        rank, rosa_dim, vocab = 16, 128, 65536
        settings = {"deep_embed_dim": rank, "rosa_dim": rosa_dim, "vocab_size": vocab}
        routed, shared, normed, res = [random(rows, channels) for _ in range(4)]
        s_emb, s1, s2, s0 = (
            random(vocab, rank * rank), random(channels, rank),
            random(rank, channels), random(channels),
        )
        rosa_emb, rosa_proj = random(vocab, rosa_dim), random(channels, rosa_dim)
        ids = torch.randint(vocab, (rows,), device="cuda")
        rosa_ids = torch.randint(vocab, (rows,), device="cuda")
        rosa_ids[::4] = -1
        metadata = (ids, rosa_ids)
        inputs = (routed, shared, normed, res, s_emb, s1, s2, s0, rosa_emb, rosa_proj)
        upstream = ref_upstream = torch.randn_like(routed)

        def fused():
            return pretrain_cmix_deepembed_rosa_bf16(
                routed, shared, normed=normed, input_ids=ids,
                s_emb=s_emb, s1=s1, s2=s2, s0=s0,
                rosa_tokens=rosa_ids, rosa_emb=rosa_emb, rosa_proj=rosa_proj,
                residual=res,
            )

        def eager():
            matrices = torch.nn.functional.embedding(ids, s_emb).view(rows, rank, rank)
            ss = torch.bmm((normed @ s1).unsqueeze(1), matrices).squeeze(1)
            out = (routed + shared) * (ss @ s2 + s0)
            rosa_hidden = torch.nn.functional.embedding(rosa_ids.clamp_min(0), rosa_emb)
            out = out + (rosa_hidden @ rosa_proj.t()) * (rosa_ids >= 0).unsqueeze(-1)
            return out + res

        name = "pretrain_cmix_deepembed_rosa_bf16"

    return {
        "operator": name,
        "gpu": torch.cuda.get_device_name(),
        "tokens": rows,
        "channels": channels,
        "seed": args.seed,
        **settings,
        "tilelang": measure_training_cuda(fused, inputs, upstream, timing_mode=args.timing_mode, metadata=metadata),
        "torch": measure_training_cuda(eager, inputs, ref_upstream, timing_mode=args.timing_mode, metadata=metadata),
    }


def benchmark_moe_glue(args):
    from flashrwkv2.cmix import (
        infer_cmix_deepembed_rosa_forward_varlen,
        infer_cmix_postnorm_tokenshift_forward_varlen,
    )

    if args.implementation != "tilelang" or args.backward or args.tune or args.adapter_rank:
        raise ValueError("MoE glue benchmarks require the TileLang inference package")
    torch.manual_seed(args.seed)
    batch, length, channels = args.batch, args.seqlen, args.channels
    rows = batch * length

    def bf16(*shape, scale=0.2):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16).mul_(scale)

    reset = None
    if args.operator == "postnorm-tokenshift":
        x, res = (bf16(rows, channels) for _ in range(2))
        weight, bias, mix = (bf16(channels) for _ in range(3))
        weight.add_(1)
        router = torch.randn(args.experts, channels, device="cuda").mul_(0.02)
        correction = torch.randn(args.experts, device="cuda").mul_(0.1)
        initial = bf16(batch, channels)
        state = initial.clone()
        cu = torch.arange(0, rows + 1, length, device="cuda", dtype=torch.int32)
        slots = torch.arange(batch, device="cuda", dtype=torch.int32)
        ticket = prepare_tmix_wkv7_recurrent_metadata(
            cu, slots, total_tokens=rows, state_pool_size=batch, max_seqlen=length,
        )

        def reset():
            state.copy_(initial)

        def run():
            return infer_cmix_postnorm_tokenshift_forward_varlen(
                x, res, weight, bias, mix, router, args.top_k,
                shift_state_pool=state, cu_seqlens=cu, state_indices=slots, validated_metadata=ticket,
                e_score_correction_bias=correction, quantize_fp8=args.quantize_fp8,
            )

        def eager():
            summed = x + res
            normed = F.layer_norm(summed, (channels,), weight, bias)
            normed_batch = normed.view(batch, length, channels)
            previous = state if length == 1 else torch.cat((state[:, None], normed_batch[:, :-1]), dim=1).view_as(x)
            h = normed.float()
            flat = (h + (previous.float() - h) * mix.float()).bfloat16()
            state.copy_(normed_batch[:, -1])
            weights, indices = _torch_router(flat, router, correction, args.top_k)
            quantized = scale = None
            if args.quantize_fp8:
                values = flat.float()
                scale = values.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 448.0
                quantized = (values / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
            return summed, normed, flat, weights, indices, quantized, scale
    else:
        vocab, rank, rosa_dim = 65536, args.deepembed_rank, args.rosa_dim
        routed, shared, res, normed = (bf16(rows, channels) for _ in range(4))
        input_ids = torch.randint(vocab, (rows,), device="cuda")
        rosa_tokens = torch.randint(vocab, (rows,), device="cuda")
        rosa_tokens[::4] = -1
        emb = bf16(vocab, rank * rank, scale=0.02)
        s1, s2, s0 = bf16(channels, rank, scale=0.02), bf16(rank, channels, scale=0.02), bf16(channels).add_(1)
        rosa_emb, rosa_proj = bf16(vocab, rosa_dim), bf16(channels, rosa_dim, scale=0.02)

        def run():
            return infer_cmix_deepembed_rosa_forward_varlen(
                routed, shared, normed=normed, input_ids=input_ids, s_emb=emb, s1=s1, s2=s2, s0=s0,
                rosa_tokens=rosa_tokens, rosa_emb=rosa_emb, rosa_proj=rosa_proj, residual=res,
            )

        def eager():
            ss = torch.bmm((normed @ s1).unsqueeze(1), emb[input_ids].view(rows, rank, rank)).squeeze(1)
            out = (routed + shared) * ((ss @ s2) + s0)
            rosa = F.linear(rosa_emb[rosa_tokens.clamp_min(0)], rosa_proj)
            return out + rosa.masked_fill(rosa_tokens[:, None] < 0, 0) + res

    return {
        "operator": args.operator,
        "profile": f"batch={batch}/seqlen={length}/channels={channels}",
        "experts": args.experts,
        "top_k": args.top_k,
        "deepembed_rank": args.deepembed_rank,
        "rosa_dim": args.rosa_dim,
        "quantize_fp8": args.quantize_fp8,
        "fp32_matmul_precision": args.matmul_precision,
        **{
            label: measure_cuda(
                call, timing_mode=args.timing_mode, before_batch=reset, launches_per_batch=100,
            )
            for label, call in (("tilelang", run), ("torch", eager))
        },
    }


def benchmark(args):
    package_path = Path(flashrwkv2.__file__).resolve()
    is_tilelang = (package_path.parent / "_internal" / "linear.py").is_file()
    if is_tilelang != (args.implementation == "tilelang"):
        raise ValueError(
            "--implementation does not match the package selected by PYTHONPATH"
        )
    if args.operator == "infer" and args.backward:
        raise ValueError("the inference benchmark does not support --backward")
    if args.operator == "torch" and args.tune:
        raise ValueError("--tune applies to TileLang operators")
    if args.implementation == "cuda-baseline":
        if args.tune or args.operator == "torch":
            raise ValueError("the CUDA baseline uses its own operators without tuning")
        if args.operator == "infer" and args.adapter_rank:
            raise ValueError(
                "the CUDA baseline inference API has no adapter parameters"
            )
    channels = args.channels
    features = 4 * channels if args.features is None else args.features
    if (
        args.implementation == "cuda-baseline"
        and args.operator != "infer"
        and features != 4 * channels
    ):
        raise ValueError("CUDA baseline training requires features=4*channels")
    rows = args.batch * args.seqlen
    torch.manual_seed(args.seed)
    dtype = (
        torch.float16
        if args.implementation == "cuda-baseline" and args.operator == "infer"
        else torch.bfloat16
    )

    def random(*shape):
        return (
            (torch.randn(shape, device="cuda") * 0.02).bfloat16().half().to(dtype)
        ).requires_grad_(args.backward)

    x, initial, mix = (
        random(args.batch, args.seqlen, channels),
        random(args.batch, channels),
        random(channels),
    )
    key, value = random(features, channels), random(channels, features)
    adapters, adapter_options = [], {}
    if args.adapter_rank:
        key.requires_grad_(False)
        value.requires_grad_(False)
        adapters = [
            (torch.randn(shape, device="cuda") * 0.01).requires_grad_(args.backward)
            for shape in (
                (args.adapter_rank, channels),
                (features, args.adapter_rank),
                (args.adapter_rank, features),
                (channels, args.adapter_rank),
            )
        ]
        adapter_options = dict(
            zip(
                ("key_lora_a", "key_lora_b", "value_lora_a", "value_lora_b"),
                adapters,
                strict=True,
            )
        )
        adapter_options.update(key_use_nora=True, value_use_nora=True)
    if args.operator == "infer":
        x = x.reshape(rows, channels)
        value = value.t().contiguous()
        res = random(rows, channels)
        weight = torch.ones(channels, device="cuda", dtype=dtype)
        bias = torch.zeros_like(weight)
        state = initial.clone()
        cu = (
            torch.arange(args.batch + 1, device="cuda", dtype=torch.int32) * args.seqlen
        )
        slots = torch.arange(args.batch, device="cuda", dtype=torch.int32)
        ticket = prepare_tmix_wkv7_recurrent_metadata(
            cu,
            slots,
            state_pool_size=args.batch,
            total_tokens=rows,
            max_seqlen=args.seqlen,
        )
    tuning = {}
    if args.tune:
        from _tuning import (
            tune_fused_tokenshift,
            tune_linear,
            tune_norm,
            tune_tokenshift,
        )

        from flashrwkv2._internal.elementwise import activation
        from flashrwkv2._internal.linear import _NoRA, adapter_linear, linear
        from flashrwkv2.post_norm.tilelang import norm
        from flashrwkv2.tmix.tokenshift.tilelang import (
            fused_post_norm_tokenshift,
            tokenshift,
        )

        with torch.no_grad():
            source = x.detach().reshape(rows, channels)
            if args.operator == "infer" and args.seqlen == 1:
                tuning["fused_tokenshift"] = tune_fused_tokenshift(
                    source,
                    res,
                    weight,
                    bias,
                    (mix,),
                    state,
                    ticket._state_indices_snapshot(),
                    ticket._status(),
                )
                _, mixed = fused_post_norm_tokenshift(
                    source,
                    res,
                    weight,
                    bias,
                    (mix,),
                    state.clone(),
                    ticket._state_indices_snapshot(),
                    ticket._status(),
                )
                source = mixed[0]
            else:
                status = None
                initial_shift = initial if args.operator != "pretrain" else None
                tune_cu = (
                    torch.arange(args.batch + 1, device="cuda", dtype=torch.int32)
                    * args.seqlen
                )
                if args.operator == "infer":
                    tuning["norm"] = tune_norm(source, weight, bias, res=res)
                    source = norm(source, weight, bias, res=res)
                    tune_cu, status = (
                        ticket._query_start_loc_snapshot(),
                        ticket._status(),
                    )
                tuning["tokenshift"] = tune_tokenshift(
                    source,
                    (mix,),
                    tune_cu,
                    initial_shift,
                    _status=status,
                )
                mixed, _ = tokenshift(
                    source, (mix,), tune_cu, initial_shift, _status=status
                )
                source = mixed[0]
            tuning["key"] = tune_linear(source, key)
            projected = (
                adapter_linear(
                    source,
                    key,
                    *adapters[:2],
                    use_nora=True,
                )
                if adapters
                else linear(source, key)
            )
            hidden = activation(projected, "relu2")
            tuning["value"] = tune_linear(
                hidden, value.t() if args.operator == "infer" else value
            )
            if adapters:
                for name, adapter_source, a, b in (
                    ("key", source, *adapters[:2]),
                    ("value", hidden, *adapters[2:]),
                ):
                    normalized = _NoRA.apply(a.detach())
                    tuning[f"{name}_adapter_a"] = tune_linear(
                        adapter_source, normalized
                    )
                    features_a = linear(adapter_source, normalized)
                    tuning[f"{name}_adapter_b"] = tune_linear(
                        features_a, b.detach().bfloat16(), torch.float32
                    )

    variables = (x, mix, key, value, *adapters)
    if args.operator in ("stateful", "torch"):
        variables += (initial,)
    gradient_inputs = tuple(t for t in variables if t.requires_grad)

    def run():
        if args.operator == "infer":
            output = infer_cmix_forward_varlen(
                x,
                res,
                weight,
                bias,
                mix,
                key,
                value,
                shift_state_pool=state,
                cu_seqlens=cu,
                state_indices=slots,
                max_seqlen=args.seqlen,
                validated_metadata=ticket,
                **adapter_options,
            )
        elif args.operator == "pretrain":
            output = (pretrain_cmix_bf16(x, mix, key, value, **adapter_options),)
        elif args.operator == "stateful":
            output = pretrain_cmix_bf16(
                x, mix, key, value,
                initial_shift=initial, return_final_state=True, **adapter_options,
            )
        else:
            previous = torch.cat((initial[:, None], x[:, :-1]), dim=1)
            mixed = (
                x.float() + (previous.float() - x.float()) * mix.float()
            ).bfloat16()
            hidden = (
                _torch_linear(mixed, key, *adapters[:2])
                .float()
                .relu()
                .square()
                .bfloat16()
            )
            output = (
                _torch_linear(hidden, value, *adapters[2:]),
                x[:, -1].contiguous(),
            )
        if args.backward:
            torch.autograd.grad(sum(t.float().sum() for t in output), gradient_inputs)
        return output

    sample = run()
    output_dtypes = [str(value.dtype).removeprefix("torch.") for value in sample]
    del sample
    if args.tune and not args.backward:
        tuning["key"] = tune_linear(source, key, benchmark=run)
        tuning["value"] = tune_linear(
            hidden, value.t() if args.operator == "infer" else value, benchmark=run
        )
    timing = measure_cuda(
        run,
        before_batch=(lambda: state.copy_(initial))
        if args.operator == "infer"
        else None,
        timing_mode=args.timing_mode,
    )
    return {
        "operator": args.operator,
        "implementation": args.implementation,
        "package_path": str(package_path),
        "seed": args.seed,
        "forward_backward": args.backward,
        "batch": args.batch,
        "seqlen": args.seqlen,
        "channels": channels,
        "features": features,
        "adapter_rank": args.adapter_rank,
        "input_dtype": str(x.dtype).removeprefix("torch."),
        "output_dtypes": output_dtypes,
        "key_weight_dtype": str(key.dtype).removeprefix("torch."),
        "value_weight_dtype": str(value.dtype).removeprefix("torch."),
        "shift_state_dtype": str(initial.dtype).removeprefix("torch."),
        "accumulation_dtype": "float32",
        "logical_inputs": "FP32 normal samples scaled by 0.02, rounded through BF16 and FP16; identical values in both formats",
        "metadata": {
            "total_tokens": rows,
            "sequences": args.batch,
            "state_pool_size": args.batch,
            "max_seqlen": args.seqlen,
            "preparation": "outside timing",
        }
        if args.operator == "infer"
        else None,
        "tuning": tuning,
        "profile": f"operator={args.operator}/backward={args.backward}/batch={args.batch}/seqlen={args.seqlen}/channels={channels}/features={features}/adapter_rank={args.adapter_rank}",
        "steady_state": "shift state is reset before each timing batch"
        if args.operator == "infer"
        else "autograd graphs are recreated each launch"
        if args.backward
        else "stateless inputs are reused",
        **timing,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seqlen", type=int, default=32)
    parser.add_argument("--channels", type=int, default=4096)
    parser.add_argument(
        "--features", type=int, help="intermediate width; defaults to 4*C"
    )
    parser.add_argument(
        "--operator",
        choices=(
            "infer", "pretrain", "stateful", "torch",
            "postnorm-tokenshift", "deepembed-rosa", "pretrain-tokenshift", "pretrain-router",
            "pretrain-deepembed-rosa", "rosa",
        ),
        default="infer",
    )
    parser.add_argument("--backward", action="store_true")
    parser.add_argument("--adapter-rank", type=int, default=0)
    parser.add_argument("--tune", action="store_true")
    parser.add_argument(
        "--implementation",
        choices=("tilelang", "cuda-baseline"),
        default="tilelang",
        help="select TileLang or the saved CUDA baseline package through PYTHONPATH",
    )
    parser.add_argument("--timing-mode", choices=("eager", "graph"), default="eager")
    parser.add_argument("--seed", type=int, default=113)
    parser.add_argument("--experts", type=int, default=224)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--deepembed-rank", type=int, default=16)
    parser.add_argument("--rosa-dim", type=int, default=128)
    parser.add_argument("--quantize-fp8", action="store_true")
    parser.add_argument(
        "--matmul-precision", choices=("ieee", "tf32"),
        help="set the PyTorch FP32 matmul mode for the benchmark process",
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="emit JSONL over model widths and decode/prefill batches",
    )
    args = parser.parse_args()
    rwkv7s = args.operator in ("pretrain-tokenshift", "pretrain-router", "pretrain-deepembed-rosa")
    if rwkv7s and (
        args.implementation != "tilelang" or args.tune or args.adapter_rank or args.sweep
    ):
        parser.error("the RWKV-7S operators benchmark training against eager PyTorch")
    if args.operator == "pretrain-router" and args.matmul_precision is None:
        args.matmul_precision = "ieee"
    if args.matmul_precision is not None:
        _set_matmul_precision(args.matmul_precision)
    if args.timing_mode == "graph":
        torch.cuda.set_stream(torch.cuda.Stream())
    if args.operator == "rosa":
        if args.implementation != "tilelang" or args.backward or args.tune or args.adapter_rank or args.sweep:
            parser.error("the ROSA token-ID benchmark requires TileLang forward")
        print(json.dumps(benchmark_rosa(args)))
        return
    if rwkv7s:
        print(json.dumps(benchmark_rwkv7s(args)))
        return
    cases = [(args.batch, args.seqlen, args.channels)]
    if args.sweep:
        cases = [
            (batch, length, channels)
            for channels in (768, 1024, 2048, 2560, 4096, 5120)
            for batch, length in ((1, 1), (1, 27), (4, 64))
        ]
    for batch, seqlen, channels in cases:
        case = argparse.Namespace(
            **{**vars(args), "batch": batch, "seqlen": seqlen, "channels": channels}
        )
        run = benchmark_moe_glue if args.operator in ("postnorm-tokenshift", "deepembed-rosa") else benchmark
        print(json.dumps(run(case)))


if __name__ == "__main__":
    main()
