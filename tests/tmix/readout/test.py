# SPDX-License-Identifier: MIT

from __future__ import annotations

import inspect

import pytest
import torch
from utils import assert_relative_rmse

from flashrwkv2.tmix.readout import (
    infer_tmix_readout_forward_varlen,
    pretrain_tmix_readout_bf16,
)


def test_readout_public_contract() -> None:
    parameters = inspect.signature(infer_tmix_readout_forward_varlen).parameters
    assert list(parameters)[:9] == [
        "wkv_output",
        "receptance",
        "key",
        "value",
        "r_k",
        "ln_weight",
        "ln_bias",
        "gate",
        "output_weight",
    ]
    assert "output_lora_a" in parameters
    assert (
        inspect.signature(pretrain_tmix_readout_bf16).parameters["head_size"].default
        == 64
    )


@pytest.mark.parametrize(
    ("rows", "head_size", "error"),
    [(0, 64, "nonempty"), (1, 32, "head_size"), (37, 64, "readout x must be CUDA")],
)
def test_readout_fp8_validates_inputs_before_projection(rows, head_size, error):
    from flashrwkv2 import infer_tmix_readout_fp8_varlen

    x = torch.empty(rows, 64, dtype=torch.bfloat16)
    vector = torch.empty(64, dtype=torch.bfloat16)
    invalid_weight = torch.empty(0)
    with pytest.raises(ValueError, match=error):
        infer_tmix_readout_fp8_varlen(
            x, x, x, x, vector, vector, vector, x, invalid_weight, invalid_weight,
            head_size=head_size,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.cuda
@pytest.mark.memcheck
@pytest.mark.parametrize("head_size", [64, 128, 256])
@pytest.mark.parametrize("wkv_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("rows", [2, 64])
def test_readout_inference_matches_reference(head_size: int, wkv_dtype: torch.dtype, rows: int) -> None:
    torch.manual_seed(20260816 + head_size)
    channels = 4096
    device = torch.device("cuda")
    packed = [
        torch.randn(rows, channels, device=device, dtype=torch.bfloat16)
        for _ in range(5)
    ]
    packed[0] = packed[0].to(wkv_dtype)
    if wkv_dtype == torch.float32:
        packed[0].mul_(100_000)
    vectors = [
        torch.randn(channels, device=device, dtype=torch.bfloat16) for _ in range(3)
    ]
    output_weight = torch.randn(channels, channels, device=device, dtype=torch.bfloat16)
    inputs = (*packed[:4], *vectors, packed[4])
    options = dict(head_size=head_size, batch_size=1, max_seqlen=rows)
    output = infer_tmix_readout_forward_varlen(*inputs, output_weight, **options)
    assert output.dtype == torch.bfloat16
    assert torch.isfinite(output).all()
    heads = channels // head_size
    wkv = packed[0].float().view(rows, heads, head_size)
    receptance = packed[1].float().view(rows, heads, head_size)
    key = packed[2].float().view(rows, heads, head_size)
    value = packed[3].float().view(rows, heads, head_size)
    centered = wkv - wkv.mean(dim=-1, keepdim=True)
    normalized = centered * torch.rsqrt(
        centered.square().mean(dim=-1, keepdim=True) + 64.0e-5
    )
    residual = (receptance * key * vectors[0].float().view(1, heads, head_size)).sum(
        dim=-1, keepdim=True
    )
    gated = (
        normalized * vectors[1].float().view(1, heads, head_size)
        + vectors[2].float().view(1, heads, head_size)
        + residual * value
    ) * packed[4].float().view(rows, heads, head_size)
    # Identity projection exposes the BF16 prelinear boundary through the
    # public API, so ln/res/gate correctness is checked before dense GEMM.
    prelinear = infer_tmix_readout_forward_varlen(
        *inputs, torch.eye(channels, device=device, dtype=torch.bfloat16), **options,
    )
    expected_prelinear = gated.reshape(rows, channels).to(torch.bfloat16)
    torch.testing.assert_close(
        prelinear.float(), expected_prelinear.float(), atol=0.008, rtol=0.008,
    )
    expected = expected_prelinear.float() @ output_weight.float().t()
    # BF16 rounding and reduced-precision GEMM reductions are discontinuous
    # around cancellation. Bound end-to-end RMS and maximum error by the
    # output scale, instead of dividing by individual near-zero elements.
    error = output.float() - expected
    reference_rms = expected.square().mean().sqrt()
    eps = torch.finfo(torch.bfloat16).eps
    assert float(error.square().mean().sqrt() / reference_rms) <= eps
    assert float(error.abs().max() / reference_rms) <= 8 * eps


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.cuda
@pytest.mark.cuda_graph
@pytest.mark.parametrize(
    ("rows", "head_size", "wkv_dtype", "scale_shape", "adapter"),
    (
        (1, 64, torch.bfloat16, "channel", None),
        (16, 128, torch.float32, "scalar", "lora"),
        (32, 256, torch.bfloat16, "vector", "nora"),
        (37, 256, torch.float32, "channel", "nora"),
        (64, 64, torch.float32, "scalar", "lora"),
        (128, 128, torch.bfloat16, "vector", None),
    ),
)
def test_readout_fp8_reference_and_graph(rows, head_size, wkv_dtype, scale_shape, adapter):
    from flashrwkv2 import infer_tmix_readout_fp8_varlen

    torch.manual_seed(20261201 + rows)
    heads = 3
    channels = heads * head_size

    def bf16(*shape, scale=1.0):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16) * scale

    wkv = torch.randn(rows, channels, device="cuda", dtype=wkv_dtype)
    if wkv_dtype == torch.float32:
        wkv.mul_(100_000)
    r, k, v, gate = (bf16(rows, channels, scale=0.2) for _ in range(4))
    if rows > 32:
        gate[0].zero_()
    r_k = bf16(heads, head_size)
    ln_weight, ln_bias = (bf16(channels) for _ in range(2))
    shape = {"channel": (channels,), "scalar": (), "vector": (1,)}[scale_shape]
    scale = torch.rand(shape, device="cuda").mul_(0.002).add_(0.002)
    weight = (bf16(channels, channels, scale=0.04).float() / scale.reshape(-1, 1)).to(torch.float8_e4m3fn)
    if rows == 1:
        # Isolate the W8A16 projection with exactly representable prelinear values.
        wkv.zero_()
        r.zero_()
        gate.fill_(1)
        scale.fill_(1e-6)
    options = {}
    if adapter:
        a = torch.randn(8, channels, device="cuda") * 0.1
        b = torch.randn(channels, 8, device="cuda") * 0.1
        options.update(output_lora_a=a, output_lora_b=b, output_lora_scale=0.5, output_use_nora=adapter == "nora")

    def run():
        return infer_tmix_readout_fp8_varlen(
            wkv, r, k, v, r_k, ln_weight, ln_bias, gate, weight, scale,
            head_size=head_size, **options,
        )

    centered = wkv.float().view(rows, heads, head_size)
    centered = centered - centered.mean(dim=-1, keepdim=True)
    ln = centered * torch.rsqrt(centered.square().mean(dim=-1, keepdim=True) + 64.0e-5)
    bonus = ((r.float() * k.float()).view(rows, heads, head_size) * r_k.float()).sum(-1, keepdim=True)
    hidden = (
        (ln * ln_weight.float().view(heads, head_size) + ln_bias.float().view(heads, head_size)
         + bonus * v.float().view(rows, heads, head_size)).view(rows, channels) * gate.float()
    ).bfloat16()
    base_hidden = hidden.float()
    if rows <= 32:
        expected = ((base_hidden @ weight.float().t()) * scale).bfloat16()
    else:
        a_scale = base_hidden.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 448.0
        base_hidden = (base_hidden / a_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * a_scale
        dequantized = weight.float() * scale.reshape(-1, 1)
        expected = (base_hidden @ dequantized.t()).bfloat16()
    if adapter:
        if adapter == "nora":
            a = a / (a.norm(dim=0, keepdim=True) + 1.0e-6)
        features = (hidden.float() @ a.bfloat16().float().t()).bfloat16()
        expected = (expected.float() + 0.5 * (features.float() @ b.bfloat16().float().t())).bfloat16()

    actual = run()
    assert actual.shape == (rows, channels)
    assert actual.dtype == torch.bfloat16
    assert_relative_rmse(actual, expected, tolerance=0.012)
    if rows == 1:
        assert_relative_rmse(actual, expected, tolerance=0.0005)
    if rows in (1, 37):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run()
        graph.replay()
        assert torch.equal(actual, captured)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.cuda
@pytest.mark.memcheck
@pytest.mark.parametrize("head_size", [64, 128, 256])
def test_readout_pretrain_matches_forward_and_gradient_reference(
    head_size: int,
) -> None:
    torch.manual_seed(20260817 + head_size)
    b, t, heads = 1, 2, 2
    channels = heads * head_size
    device = torch.device("cuda")
    tokens = [
        (torch.randn(b, t, channels, device=device) * 0.03)
        .to(torch.bfloat16)
        .requires_grad_()
        for _ in range(4)
    ]
    residual_scale = (
        (torch.randn(heads, head_size, device=device) * 0.1)
        .to(torch.bfloat16)
        .requires_grad_()
    )
    weight = torch.randn(
        channels, device=device, dtype=torch.bfloat16, requires_grad=True
    )
    bias = torch.randn(
        channels, device=device, dtype=torch.bfloat16, requires_grad=True
    )
    gate = (
        (torch.randn(b, t, channels, device=device) * 0.1)
        .to(torch.bfloat16)
        .requires_grad_()
    )
    inputs = (*tokens, residual_scale, weight, bias, gate)
    output = pretrain_tmix_readout_bf16(*inputs, head_size=head_size)

    references = [tensor.detach().clone().requires_grad_() for tensor in inputs]
    x, r, k, v, scale, ln_weight, ln_bias, g = references
    x_heads = x.float().view(b, t, heads, head_size)
    centered = x_heads - x_heads.mean(dim=-1, keepdim=True)
    normalized = centered * torch.rsqrt(
        centered.square().mean(dim=-1, keepdim=True) + 64.0e-5
    )
    residual = (
        r.float().view(b, t, heads, head_size)
        * k.float().view(b, t, heads, head_size)
        * scale.float().view(1, 1, heads, head_size)
    ).sum(dim=-1, keepdim=True)
    expected = (
        normalized * ln_weight.float().view(1, 1, heads, head_size)
        + ln_bias.float().view(1, 1, heads, head_size)
        + residual * v.float().view(b, t, heads, head_size)
    ) * g.float().view(b, t, heads, head_size)
    expected = expected.reshape_as(x)
    torch.testing.assert_close(output.float(), expected, atol=0.04, rtol=0.04)
    upstream = torch.randn_like(output)
    actual_grads = torch.autograd.grad(output, inputs, grad_outputs=upstream)
    expected_grads = torch.autograd.grad(
        expected, references, grad_outputs=upstream.float()
    )
    for actual, reference in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(
            actual.float(), reference.float(), atol=0.08, rtol=0.08
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.cuda
def test_readout_nora_projection_gradients():
    from utils import nora_linear_reference, assert_relative_rmse

    torch.manual_seed(79)
    c = 128
    tokens = [
        (
            torch.randn(1, 3, c, device="cuda", dtype=torch.bfloat16) * 0.1
        ).requires_grad_()
        for _ in range(4)
    ]
    res_scale = torch.randn(2, 64, device="cuda", dtype=torch.bfloat16).requires_grad_()
    ln_weight = torch.ones(c, device="cuda", dtype=torch.bfloat16).requires_grad_()
    ln_bias = torch.zeros_like(ln_weight).requires_grad_()
    gate = torch.randn_like(tokens[0]).requires_grad_()
    inputs = [*tokens, res_scale, ln_weight, ln_bias, gate]
    weight = torch.randn(c, c, device="cuda", dtype=torch.bfloat16) * 0.03
    a = (torch.randn(256, c, device="cuda") * 0.03).requires_grad_()
    b = (torch.randn(c, 256, device="cuda") * 0.01).requires_grad_()
    refs = [tensor.detach().clone().requires_grad_() for tensor in (*inputs, a, b)]
    output = pretrain_tmix_readout_bf16(
        *inputs,
        output_weight=weight,
        output_lora_a=a,
        output_lora_b=b,
        output_use_nora=True,
    )
    with torch.no_grad():
        inferred = infer_tmix_readout_forward_varlen(
            *(t.view(-1, c) for t in tokens), res_scale.view(c), ln_weight, ln_bias,
            gate.view(-1, c), weight, output_lora_a=a, output_lora_b=b,
            output_use_nora=True,
        )
    assert torch.equal(output.view(-1, c), inferred)
    prelinear = pretrain_tmix_readout_bf16(*refs[:8])
    expected = nora_linear_reference(prelinear, weight, *refs[8:])
    upstream = torch.randn_like(output)
    grads = torch.autograd.grad(output, (*inputs, a, b), upstream)
    ref_grads = torch.autograd.grad(expected, refs, upstream)
    assert_relative_rmse(output, expected)
    for actual, reference in zip(grads, ref_grads, strict=True):
        assert_relative_rmse(actual, reference, 0.04)


def test_large_wkv_fp32_head_ln_reference_on_cpu() -> None:
    wkv = torch.linspace(-200_000, 200_000, 64, dtype=torch.float32).repeat(3, 2, 1)
    centered = wkv - wkv.mean(dim=-1, keepdim=True)
    normalized = centered * torch.rsqrt(centered.square().mean(dim=-1, keepdim=True) + 64e-5)
    expected = torch.nn.functional.layer_norm(wkv.double(), (64,), eps=64e-5)
    assert torch.isfinite(normalized.bfloat16()).all()
    torch.testing.assert_close(normalized.double(), expected, atol=2e-7, rtol=2e-7)
