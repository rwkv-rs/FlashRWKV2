# SPDX-License-Identifier: MIT

from __future__ import annotations

import weakref

import pytest
import torch
from torch.nn import functional

from flashrwkv2.head.ce import pretrain_head_ce_bf16, pretrain_head_logprob_stats


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("vocab", [16397, 65536])
def test_head_logprob_stats_match_streaming_ce_bitwise(vocab):
    from flashrwkv2 import pretrain_head_linear_bf16
    from flashrwkv2.head.ce import _compiled_head_loss

    torch.manual_seed(137)
    targets = torch.tensor([0, -100, 1023, 1024, 2048, 16383, 16384, vocab - 1], device="cuda")
    hidden = (torch.rand(1, targets.numel(), 32, device="cuda") + 0.25).bfloat16()
    weight = torch.randn(vocab, 32, device="cuda", dtype=torch.bfloat16) * 0.125
    # Positive inputs make this whole tile -inf, including a selected token.
    weight[2048:3072] = -torch.inf
    loss, ce_logsum, ce_maximum = _compiled_head_loss(hidden, weight, targets, None, None, 1.0, False, 3, 3)
    active = (targets != -100).nonzero().flatten()
    logits = pretrain_head_linear_bf16(hidden[0, active], weight)
    maximum, logsum = pretrain_head_logprob_stats(logits.requires_grad_())
    for actual, expected in ((maximum, ce_maximum[active]), (logsum, ce_logsum[active])):
        assert actual.shape == (active.numel(),) and actual.dtype == torch.float32
        assert actual.device == logits.device and actual.is_contiguous() and not actual.requires_grad
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    selected = logits.gather(1, targets[active, None]).squeeze(1)
    logprob = (selected - maximum) - logsum
    assert torch.isneginf(logprob[targets[active] == 2048]).all()
    assert torch.equal(logprob.view(torch.int32), (-loss[active]).view(torch.int32))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("vocab", [16397, 17410, 17412, 65536])
def test_head_logprob_stats_preserve_ce_slice_reduction(vocab):
    from flashrwkv2.head.ce import _VOCAB_TILE
    from flashrwkv2.head.ce.tilelang import finish_stats, partial_stats

    torch.manual_seed(20317)
    rows = 256 if vocab == 16397 else 32
    targets = torch.randint(vocab, (rows,), device="cuda")
    logits = torch.randn(rows, vocab, device="cuda")
    if vocab == 65536:
        logits = functional.pad(logits.flatten(), (1, 0))[1:].view_as(logits)
    logits[0, 1:] = -torch.inf
    targets[0] = 0
    partials = [
        partial_stats(band.shape[1])(band.contiguous(), targets, i * _VOCAB_TILE)
        for i, band in enumerate(logits.split(_VOCAB_TILE, dim=1))
    ]
    high, denominator, selected = (torch.cat(parts, dim=1) for parts in zip(*partials, strict=True))
    if vocab in (17410, 17412):
        # Rounding the final logsum can hide a different reduction order in the tail tile.
        slice_pack = 8 if torch.cuda.get_device_capability(logits.device)[0] >= 10 else 4
        _, stats_denominator, _ = partial_stats(vocab, with_targets=False, slice_pack=slice_pack)(
            logits, targets.new_empty(0), 0,
        )
        assert torch.equal(stats_denominator.view(torch.int32), denominator.view(torch.int32))
    loss, ce_logsum, ce_maximum = finish_stats(vocab)(selected, targets, high, denominator)
    maximum, logsum = pretrain_head_logprob_stats(logits)
    logprob = (logits.gather(1, targets[:, None]).squeeze(1) - maximum) - logsum
    for actual, expected in ((maximum, ce_maximum), (logsum, ce_logsum), (logprob, -loss)):
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))

    logits[0, 0] = -torch.inf
    maximum, logsum = pretrain_head_logprob_stats(logits[:1])
    assert torch.isneginf(maximum).all() and torch.isneginf(logsum).all()


@pytest.mark.cuda
@pytest.mark.cuda_graph
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_head_logprob_stats_replay_with_changed_masks():
    torch.manual_seed(138)
    logits = torch.randn(3, 65536, device="cuda")
    pretrain_head_logprob_stats(logits)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        maximum, logsum = pretrain_head_logprob_stats(logits)
    logits[0, :16384] = -torch.inf
    logits[1, 1::2] = -torch.inf
    logits[2, 16384:] = -torch.inf
    graph.replay()
    assert torch.equal(maximum, logits.amax(dim=1))
    expected = torch.logsumexp(logits.double() - maximum[:, None], dim=1)
    torch.testing.assert_close(logsum, expected.float(), rtol=1e-6, atol=1e-6)
    for captured, eager in zip((maximum, logsum), pretrain_head_logprob_stats(logits), strict=True):
        assert torch.equal(captured.view(torch.int32), eager.view(torch.int32))


def test_frozen_head_fp32_cache_tracks_mutation_and_weight_lifetime():
    from flashrwkv2._internal.linear import _cached_frozen_weight_fp32

    weight = torch.arange(24, dtype=torch.bfloat16).reshape(6, 4)
    cached = _cached_frozen_weight_fp32(weight)
    assert cached is _cached_frozen_weight_fp32(weight)
    assert cached.dtype == torch.float32 and torch.equal(cached, weight.float())
    weight.add_(1)
    updated = _cached_frozen_weight_fp32(weight)
    assert updated is not cached and torch.equal(updated, weight.float())
    assert updated is _cached_frozen_weight_fp32(weight)
    ref = weakref.ref(updated)
    del updated, weight
    assert ref() is None


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("mask", ["none", "partial", "all"])
@pytest.mark.parametrize("adapter", [None, "lora", "nora"])
@pytest.mark.parametrize("train_weight", [False, True])
def test_head_ce_compacts_only_active_rows(monkeypatch, mask, adapter, train_weight):
    from flashrwkv2.head import ce

    torch.manual_seed(303)
    hidden = (torch.randn(2, 19, 64, device="cuda") * 0.1).bfloat16().requires_grad_()
    weight = (torch.randn(4096, 64, device="cuda") * 0.02).bfloat16().requires_grad_(train_weight)
    a = b = None
    if adapter:
        a = (torch.randn(16, 64, device="cuda") * 0.02).requires_grad_()
        b = (torch.randn(4096, 16, device="cuda") * 0.01).requires_grad_()
    inputs = tuple(t for t in (hidden, weight, a, b) if t is not None and t.requires_grad)
    targets = torch.randint(4096, (2, 19), device="cuda")
    if mask == "partial":
        targets.view(-1)[::3] = -100
        targets.view(-1)[17:34] = -100  # An entire backward chunk.
    elif mask == "all":
        targets.fill_(-100)
    grad = torch.randn_like(targets, dtype=torch.float32)
    # Keep all rows in the reference projection and mask the resulting loss.
    ignored = targets == -100
    expected = pretrain_head_ce_bf16(
        hidden, weight, targets.masked_fill(ignored, 0), lora_a=a, lora_b=b, lora_scale=0.75,
        use_nora=adapter == "nora", chunk_rows=9, backward_chunk_rows=17,
    ).masked_fill(ignored, 0)
    expected_grads = torch.autograd.grad(expected, inputs, grad)

    counts = []
    project = ce._vocab_logits

    def record_rows(x, *args):
        counts.append(x.shape[0])
        return project(x, *args)

    monkeypatch.setattr(ce, "_vocab_logits", record_rows)
    active = (~ignored).sum().item()
    loss, logsum, maximum = ce._compiled_head_loss(hidden, weight, targets, a, b, 0.75, adapter == "nora", 9, 17)
    assert logsum.shape == maximum.shape == (targets.numel(),)
    assert sum(counts) == active
    counts.clear()
    actual_grads = torch.autograd.grad(loss, inputs, grad)
    assert sum(counts) == active
    torch.testing.assert_close((loss, actual_grads), (expected, expected_grads), atol=0, rtol=0)
    assert torch.count_nonzero(actual_grads[0][ignored]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.cuda
@pytest.mark.memcheck
@pytest.mark.parametrize(("chunk_rows", "backward_chunk_rows"), ((1, None), (2, 3)))
def test_head_ce_forward_backward(chunk_rows: int, backward_chunk_rows: int | None) -> None:
    torch.manual_seed(29)
    device = torch.device("cuda")
    hidden = torch.randn(
        1, 3, 8, device=device, dtype=torch.bfloat16, requires_grad=True
    )
    weight = (
        torch.randn(65536, 8, device=device, dtype=torch.bfloat16) * 0.01
    ).requires_grad_()
    targets = torch.tensor([3, -100, 65535], device=device, dtype=torch.int64)
    loss = pretrain_head_ce_bf16(
        hidden, weight, targets, chunk_rows=chunk_rows, backward_chunk_rows=backward_chunk_rows,
    )
    if backward_chunk_rows is not None:
        expected_loss = pretrain_head_ce_bf16(hidden, weight, targets, chunk_rows=chunk_rows)
        assert torch.equal(loss, expected_loss)
    hidden_ref = hidden.detach().clone().requires_grad_()
    weight_ref = weight.detach().clone().requires_grad_()
    logits = hidden_ref.float().reshape(-1, 8) @ weight_ref.float().t()
    reference_loss = functional.cross_entropy(logits, targets, reduction="none")
    dy = torch.tensor([0.2, 0.7, -1.5], device=device)
    actual_grads = torch.autograd.grad(loss, (hidden, weight), dy)
    expected_grads = torch.autograd.grad(
        reference_loss, (hidden_ref, weight_ref), dy
    )
    torch.testing.assert_close(loss, reference_loss, atol=3.0e-4, rtol=3.0e-4)
    for actual, reference in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(
            actual.float(), reference.float(), atol=0.004, rtol=0.02
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.cuda
def test_head_ce_rejects_invalid_target() -> None:
    device = torch.device("cuda")
    hidden = torch.zeros(1, 1, 8, device=device, dtype=torch.bfloat16)
    weight = torch.zeros(65536, 8, device=device, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="targets"):
        pretrain_head_ce_bf16(
            hidden, weight, torch.tensor([65536], device=device)
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.cuda
def test_chunked_head_nora_gradients():
    from flashrwkv2 import pretrain_head_linear_bf16
    from utils import assert_relative_rmse

    torch.manual_seed(83)
    hidden = (
        torch.randn(1, 3, 32, device="cuda", dtype=torch.bfloat16) * 0.1
    ).requires_grad_()
    weight = torch.randn(65536, 32, device="cuda", dtype=torch.bfloat16) * 0.03
    a = (torch.randn(256, 32, device="cuda") * 0.03).requires_grad_()
    b = (torch.randn(65536, 256, device="cuda") * 0.001).requires_grad_()
    targets = torch.tensor([7, 4096, 65535], device="cuda")
    refs = [tensor.detach().clone().requires_grad_() for tensor in (hidden, a, b)]
    loss = pretrain_head_ce_bf16(
        hidden, weight, targets, chunk_rows=2, lora_a=a, lora_b=b, use_nora=True
    )
    logits = pretrain_head_linear_bf16(
        refs[0], weight, lora_a=refs[1], lora_b=refs[2], use_nora=True
    )
    expected = functional.cross_entropy(logits.view(-1, logits.shape[-1]), targets, reduction="none")
    actual_grads = torch.autograd.grad(loss.sum() * 0.7, (hidden, a, b))
    expected_grads = torch.autograd.grad(expected.sum() * 0.7, refs)
    torch.testing.assert_close(loss, expected, atol=1e-5, rtol=1e-5)
    for actual, reference in zip(actual_grads, expected_grads, strict=True):
        assert_relative_rmse(actual, reference)
    assert weight.grad is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.cuda
@pytest.mark.parametrize("chunk_rows", (1, 7, 1024))
@pytest.mark.parametrize("parameter", ("weight", "adapter"))
def test_head_ce_accumulates_parameter_gradients_in_fp32(chunk_rows, parameter):
    """1024 identical rows expose BF16 accumulation saturation after 256 chunks."""
    rows, vocab = 1024, 65536
    hidden = torch.ones(1, rows, 1, device="cuda", dtype=torch.bfloat16)
    weight = torch.zeros(vocab, 1, device="cuda", dtype=torch.bfloat16)
    targets = torch.zeros(rows, device="cuda", dtype=torch.int64)
    options = {}
    if parameter == "weight":
        trainable = weight.requires_grad_()
    else:
        trainable = torch.zeros_like(weight, requires_grad=True)
        options = {
            "lora_a": torch.ones(1, 1, device="cuda", dtype=torch.bfloat16),
            "lora_b": trainable,
        }
    loss = pretrain_head_ce_bf16(
        hidden, weight, targets, chunk_rows=chunk_rows, **options,
    )
    actual = torch.autograd.grad(loss.mean(), trainable)[0]
    expected = torch.full_like(actual, 1.0 / vocab)
    expected[0] = 1.0 / vocab - 1.0
    assert torch.equal(actual, expected)
    torch.testing.assert_close(
        loss.mean(), torch.tensor(float(vocab), device="cuda").log(), atol=2e-6, rtol=2e-6,
    )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("use_nora", [False, True])
def test_fullgraph_head_loss_ten_steps_preserve_loss_and_grad_norm(use_nora):
    torch.manual_seed(740)
    hidden = (torch.randn(1, 6, 64, device="cuda") * .1).bfloat16()
    weight = (torch.randn(65536, 64, device="cuda") * .01).bfloat16()
    targets = torch.randint(65536, (1, 6), device="cuda")
    initial = [torch.randn(4, 64, device="cuda") * .02,
               torch.randn(65536, 4, device="cuda") * .01]
    eager_parameters = [value.clone().requires_grad_() for value in initial]
    compiled_parameters = [value.clone().requires_grad_() for value in initial]
    eager_optimizer = torch.optim.SGD(eager_parameters, lr=.02)
    compiled_optimizer = torch.optim.SGD(compiled_parameters, lr=.02)

    def loss_function(a, b):
        return pretrain_head_ce_bf16(
            hidden, weight, targets, chunk_rows=4, backward_chunk_rows=5, lora_a=a, lora_b=b,
            lora_scale=.75, use_nora=use_nora,
        )

    compiled = torch.compile(loss_function, fullgraph=True, options={"emulate_precision_casts": True})
    for _ in range(10):
        eager_optimizer.zero_grad(set_to_none=True)
        compiled_optimizer.zero_grad(set_to_none=True)
        expected = loss_function(*eager_parameters)
        actual = compiled(*compiled_parameters)
        expected.mean().backward()
        actual.mean().backward()
        assert actual.dtype == torch.float32
        assert torch.equal(actual, expected)
        expected_norm = torch.linalg.vector_norm(torch.stack([value.grad.norm() for value in eager_parameters]))
        actual_norm = torch.linalg.vector_norm(torch.stack([value.grad.norm() for value in compiled_parameters]))
        assert torch.equal(actual_norm, expected_norm)
        for eager, traced in zip(eager_parameters, compiled_parameters, strict=True):
            assert eager.grad.dtype == traced.grad.dtype == torch.float32
            assert torch.equal(eager.grad, traced.grad)
        eager_optimizer.step()
        compiled_optimizer.step()
        assert all(torch.equal(eager, traced) for eager, traced in zip(eager_parameters, compiled_parameters, strict=True))
