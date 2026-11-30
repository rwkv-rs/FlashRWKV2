# SPDX-License-Identifier: MIT

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from _timing import measure_cuda, measure_training_cuda

import flashrwkv2
from flashrwkv2.tmix.wkv_prepare import (
    infer_tmix_wkv_prepare_forward_varlen,
    pretrain_tmix_wkv_prepare_bf16,
)


def benchmark_from_kv(args):
    from flashrwkv2.tmix.wkv_prepare import pretrain_tmix_wkv_prepare_from_kv_bf16

    torch.manual_seed(args.seed)
    channels = args.channels
    shape = (args.tokens, channels)
    ranks = args.ranks or (160, 160, 320, 96)

    def random(*dims):
        return (torch.randn(dims, device="cuda") * 0.03).bfloat16().requires_grad_()

    key, value, x_w, x_a, x_g, x_v, v_first = [random(*shape) for _ in range(7)]
    w0, a0, v0, kk, ka = [random(channels) for _ in range(5)]
    w1, a1, g1, v1 = [random(channels, rank) for rank in ranks]
    w2, a2, g2, v2 = [random(rank, channels) for rank in ranks]
    required = (key, value, x_w, x_a, x_g, w0, w1, w2, a0, a1, a2, g1, g2, kk, ka)
    later_layer = dict(x_v=x_v, v_first=v_first, v0=v0, v1=v1, v2=v2)
    inputs = (*required, *later_layer.values())
    upstream = tuple(torch.randn_like(key) for _ in range(7))

    def from_kv():
        return pretrain_tmix_wkv_prepare_from_kv_bf16(
            *required, **later_layer, head_size=args.head_size,
        )

    def eager():
        decay = (((x_w @ w1).tanh() @ w2).float() + w0.float()).bfloat16()
        rate = ((x_a @ a1 @ a2).float() + a0.float()).sigmoid().bfloat16()
        gate = (x_g @ g1).sigmoid() @ g2
        value_gate = ((x_v @ v1 @ v2).float() + v0.float()).sigmoid()
        blended = (value.float() + (v_first.float() - value.float()) * value_gate).bfloat16()
        direction = torch.nn.functional.normalize(
            (key.float() * kk.float()).unflatten(-1, (-1, args.head_size)), dim=-1
        ).flatten(-2)
        negative_direction = (-direction).bfloat16()
        scaled_direction = (direction * rate.float()).bfloat16()
        modulated_key = (key.float() * (1 + (rate.float() - 1) * ka.float())).bfloat16()
        return decay, modulated_key, blended, negative_direction, scaled_direction, gate, v_first

    return {
        "operator": "pretrain_tmix_wkv_prepare_from_kv_bf16",
        "gpu": torch.cuda.get_device_name(),
        "tokens": args.tokens,
        "channels": channels,
        "ranks": ranks,
        "head_size": args.head_size,
        "later_layer": True,
        "seed": args.seed,
        "tilelang": measure_training_cuda(from_kv, inputs, upstream, timing_mode=args.timing_mode),
        "torch": measure_training_cuda(eager, inputs, upstream, timing_mode=args.timing_mode),
    }


def benchmark(args):
    tilelang = args.implementation == "tilelang"
    package_path = Path(flashrwkv2.__file__).resolve()
    if (package_path.parent / "_internal" / "linear.py").is_file() != tilelang:
        raise ValueError("--implementation must match the imported flashrwkv2 package")
    if args.tune and not tilelang:
        raise ValueError("--tune requires the TileLang implementation")
    operator = args.operator or ("pretrain" if args.adapter_rank else "infer")
    backward = args.backward or (args.operator is None and bool(args.adapter_rank))
    if operator != "pretrain" and backward:
        raise ValueError("--backward requires the pretrain operator")
    if operator in ("infer-wfp8e4m3-abf16", "infer-wfp8e4m3-afp8e4m3") and (not tilelang or args.tune):
        raise ValueError(f"{operator} requires TileLang and uses fixed kernel configurations")
    if not tilelang and operator == "infer" and args.adapter_rank:
        raise ValueError("CUDA baseline inference has no NoRA parameters")
    torch.manual_seed(args.seed)
    channels, rank = args.channels, args.rank
    ranks = args.ranks or (rank,) * 4
    rank_profile = str(rank) if args.ranks is None else ",".join(map(str, ranks))
    full_training = backward and not args.adapter_rank
    dtype = torch.bfloat16 if tilelang or operator == "pretrain" else torch.float16

    def random(*shape, grad=False):
        return (
            (torch.randn(shape, device="cuda") * 0.03).bfloat16().half().to(dtype)
        ).requires_grad_(grad)

    shape = (
        (1, args.tokens, channels)
        if operator == "pretrain"
        else (args.tokens, channels)
    )
    shifted = [random(*shape, grad=backward) for _ in range(6)]
    dense = [random(channels, channels, grad=full_training) for _ in range(3)]
    if operator in ("infer-wfp8e4m3-abf16", "infer-wfp8e4m3-afp8e4m3"):
        from flashrwkv2.tmix.wkv_prepare import (
            infer_tmix_wkv_prepare_wfp8e4m3_abf16_forward_varlen,
            infer_tmix_wkv_prepare_wfp8e4m3_afp8e4m3_forward_varlen,
        )

        fp8_operator = (
            infer_tmix_wkv_prepare_wfp8e4m3_abf16_forward_varlen
            if operator == "infer-wfp8e4m3-abf16"
            else infer_tmix_wkv_prepare_wfp8e4m3_afp8e4m3_forward_varlen
        )
        dense_scales = [w.float().abs().amax(dim=1).clamp_min(1e-12) / 448.0 for w in dense]
        fp8_dense = [
            (w.float() / scale[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
            for w, scale in zip(dense, dense_scales, strict=True)
        ]
    rank_in = [random(size, channels) for size in ranks]
    rank_out = [random(channels, size) for size in ranks]
    runtime_in = [
        weight.t().contiguous().requires_grad_(full_training) for weight in rank_in
    ]
    runtime_out = [
        weight.t().contiguous().requires_grad_(full_training) for weight in rank_out
    ]
    vectors = [random(channels) for _ in range(4)]
    vectors[1].fill_(1.0)
    for vector in vectors:
        vector.requires_grad_(full_training)
    v0, kk, a0, ka = vectors
    w0 = random(channels, grad=full_training)
    first = random(*shape, grad=backward) if args.later_layer else None
    adapters, adapter_options = [], {}
    if args.adapter_rank:
        adapters = [
            (torch.randn(size, device="cuda") * 0.01).requires_grad_(backward)
            for size in ((args.adapter_rank, channels), (channels, args.adapter_rank))
            * 3
        ]
        for index, name in enumerate(("receptance", "key", "value")):
            adapter_options[f"{name}_lora_a"] = adapters[index * 2]
            adapter_options[f"{name}_lora_b"] = adapters[index * 2 + 1]
            adapter_options[f"{name}_use_nora"] = True
    tuning = {}
    if args.tune:
        from _tuning import _tune_grouped_linear, tune_linear

        from flashrwkv2._internal.linear import _NoRA, linear
        from flashrwkv2.tmix.wkv_prepare.tilelang import _grouped_linear

        source = shifted[0].detach().reshape(args.tokens, channels)

        dense_inputs = tuple(shifted[i].detach() for i in (0, 2, 3))
        dense_weights = tuple(weight.detach() for weight in dense)
        tuning["dense"] = _tune_grouped_linear(
            dense_inputs, dense_weights, (0, 0, 0), (None,) * 3
        )
        count = 4 if args.later_layer else 3
        lowrank_inputs = tuple(shifted[i].detach() for i in (1, 4, 5, 3)[:count])
        first_weights = tuple(
            (runtime_in[i].t() if operator == "pretrain" else rank_in[i]).detach()
            for i in range(count)
        )
        second_weights = tuple(
            (runtime_out[i].t() if operator == "pretrain" else rank_out[i]).detach()
            for i in range(count)
        )
        first_kinds = (1, 0, 2, 0)[:count]
        second_kinds = (0, 2, 0, 0)[:count]
        biases = (
            w0.detach() if operator == "pretrain" else None,
            a0.detach(),
            None,
            None,
        )[:count]
        tuning["lowrank_in"] = _tune_grouped_linear(
            lowrank_inputs, first_weights, first_kinds, (None,) * count
        )
        reduced = _grouped_linear(
            lowrank_inputs, first_weights, first_kinds, (None,) * count
        )
        tuning["lowrank_out"] = _tune_grouped_linear(
            reduced, second_weights, second_kinds, biases
        )
        if adapters:
            normalized = _NoRA.apply(adapters[0].detach())
            tuning["adapter_a"] = tune_linear(source, normalized)
            reduced = linear(source, normalized)
            tuning["adapter_b"] = tune_linear(
                reduced, adapters[1].detach().bfloat16(), torch.float32
            )
    variables = (
        *shifted,
        *dense,
        *runtime_in[:3],
        *runtime_out[:3],
        w0,
        kk,
        a0,
        ka,
        *adapters,
    )
    if first is not None:
        variables += (first, v0, runtime_in[3], runtime_out[3])
    gradient_inputs = tuple(t for t in variables if t.requires_grad)
    upstream = (
        [torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(8)]
        if backward
        else None
    )

    def run():
        if operator in ("infer-wfp8e4m3-abf16", "infer-wfp8e4m3-afp8e4m3"):
            outputs = fp8_operator(
                *shifted,
                *fp8_dense,
                *rank_in,
                *rank_out,
                *vectors,
                v_first=first,
                head_size=args.head_size,
                receptance_weight_scale=dense_scales[0],
                key_weight_scale=dense_scales[1],
                value_weight_scale=dense_scales[2],
                **adapter_options,
            )
        elif operator == "infer":
            outputs = infer_tmix_wkv_prepare_forward_varlen(
                *shifted,
                *dense,
                *rank_in,
                *rank_out,
                *vectors,
                v_first=first,
                head_size=args.head_size,
                **adapter_options,
            )
        else:
            outputs = pretrain_tmix_wkv_prepare_bf16(
                *shifted,
                *dense,
                w0,
                runtime_in[0],
                runtime_out[0],
                a0,
                runtime_in[1],
                runtime_out[1],
                runtime_in[2],
                runtime_out[2],
                kk,
                ka,
                v_first=first,
                v0=v0,
                v1=runtime_in[3],
                v2=runtime_out[3],
                head_size=args.head_size,
                **adapter_options,
            )
            if backward:
                torch.autograd.grad(outputs, gradient_inputs, upstream)
        return outputs

    sample = run()
    output_dtypes = [str(value.dtype).removeprefix("torch.") for value in sample]
    del sample
    if args.tune and not backward:
        # R/K/V together can exceed L2 even when one dense weight fits.
        tuning["dense"] = _tune_grouped_linear(
            dense_inputs, dense_weights, (0, 0, 0), (None,) * 3, benchmark=run
        )
    return {
        "operator": {
            "pretrain": "pretrain_tmix_wkv_prepare_bf16",
            "infer": "infer_tmix_wkv_prepare_forward_varlen",
            "infer-wfp8e4m3-abf16": "infer_tmix_wkv_prepare_wfp8e4m3_abf16_forward_varlen",
            "infer-wfp8e4m3-afp8e4m3": "infer_tmix_wkv_prepare_wfp8e4m3_afp8e4m3_forward_varlen",
        }[operator],
        "profile": f"tokens={args.tokens}/channels={channels}/rank={rank_profile}/adapter_rank={args.adapter_rank}",
        "tokens": args.tokens,
        "channels": channels,
        "rank": rank,
        "ranks": ranks,
        "head_size": args.head_size,
        "forward_backward": backward,
        "later_layer": args.later_layer,
        "implementation": args.implementation,
        "package_path": str(package_path),
        "seed": args.seed,
        "input_dtype": str(dtype).removeprefix("torch."),
        "output_dtypes": output_dtypes,
        "logical_inputs": "FP32 normal samples scaled by 0.03 and rounded through BF16 and FP16",
        "accumulation_dtype": "float32",
        "tuning": tuning,
        "steady_state": "stateless inputs and weights are reused",
        **measure_cuda(run, timing_mode=args.timing_mode),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=1)
    parser.add_argument("--channels", type=int, default=4096)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--ranks", type=lambda value: tuple(map(int, value.split(","))),
                        help="independent w,a,g,v ranks")
    parser.add_argument("--head-size", type=int, choices=(64, 128, 256), default=64)
    parser.add_argument("--adapter-rank", type=int, default=0)
    parser.add_argument(
        "--operator",
        choices=("infer", "infer-wfp8e4m3-abf16", "infer-wfp8e4m3-afp8e4m3", "pretrain", "from-kv"),
    )
    parser.add_argument("--backward", action="store_true")
    parser.add_argument("--later-layer", action="store_true")
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--seed", type=int, default=127)
    parser.add_argument(
        "--implementation", choices=("tilelang", "cuda-baseline"), default="tilelang"
    )
    parser.add_argument("--timing-mode", choices=("eager", "graph"), default="eager")
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="emit JSONL for model widths, M=1/27/256 and rank=32/64/128",
    )
    args = parser.parse_args()
    if args.ranks is not None and (len(args.ranks) != 4 or any(size <= 0 for size in args.ranks)):
        parser.error("--ranks requires four positive integers: w,a,g,v")
    if args.operator == "from-kv" and (
        args.implementation != "tilelang" or args.tune or args.adapter_rank or args.sweep
    ):
        parser.error("--operator from-kv benchmarks preprojected, later-layer training")
    if args.timing_mode == "graph":
        torch.cuda.set_stream(torch.cuda.Stream())
    if args.operator == "from-kv":
        print(json.dumps(benchmark_from_kv(args)))
        return
    cases = [(args.tokens, args.channels, args.rank)]
    if args.sweep:
        cases = [
            (rows, channels, rank)
            for channels in (768, 1024, 2048, 2560, 4096, 5120)
            for rows in (1, 27, 256)
            for rank in (32, 64, 128)
        ]
    for tokens, channels, rank in cases:
        case = argparse.Namespace(
            **{**vars(args), "tokens": tokens, "channels": channels, "rank": rank}
        )
        print(json.dumps(benchmark(case)))


if __name__ == "__main__":
    main()
