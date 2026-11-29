# SPDX-License-Identifier: MIT

from __future__ import annotations

from itertools import accumulate

import pytest
import torch
from utils import TorchOperationRecorder, assert_relative_rmse

from flashrwkv2.cmix import (
    infer_cmix_forward_varlen,
    pretrain_cmix_bf16,
)
from flashrwkv2.tmix.wkv7 import prepare_tmix_wkv7_recurrent_metadata

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required"),
    pytest.mark.cuda,
]


def _bf16(shape, scale=1):
    return torch.randn(shape, device="cuda", dtype=torch.bfloat16).mul_(scale)


def _leaf(shape, scale=1):
    return (torch.randn(shape, device="cuda") * scale).to(torch.bfloat16).requires_grad_()


def _clone_leaves(*tensors):
    return tuple(t.detach().clone().requires_grad_() for t in tensors)


def _cmix_leaves(b, t, c, *, zero_shift=False):
    return (
        _leaf((b, t, c), 0.05), _leaf((b, c), 0 if zero_shift else 0.05),
        _leaf((c,), 0.1), _leaf((4 * c, c), 0.05), _leaf((c, 4 * c), 0.05),
    )


def _norm_reference(x, res, weight, bias):
    summed = x + res
    values = summed.float()
    centered = values - values.mean(dim=-1, keepdim=True)
    rstd = torch.rsqrt(centered.square().mean(dim=-1, keepdim=True) + 1.0e-5)
    return summed, (centered * rstd * weight.float() + bias.float()).to(torch.bfloat16)


def _linear_reference(x, weight, a=None, b=None):
    output = (x.float() @ weight.float().t()).to(torch.bfloat16)
    if a is not None:
        normalized = (a.float() / (a.float().norm(dim=0, keepdim=True) + 1.0e-6)).to(
            torch.bfloat16
        )
        features = (x.float() @ normalized.float().t()).to(torch.bfloat16)
        update = features.float() @ b.to(torch.bfloat16).float().t()
        output = (output.float() + update).to(torch.bfloat16)
    return output


def _cmix_reference(x, initial, x_k, key, value, adapters=((), ())):
    previous = torch.cat((initial[:, None], x[:, :-1]), dim=1).float()
    x = x.float()
    mixed = (x + (previous - x) * x_k.float()).to(torch.bfloat16)
    features = _linear_reference(mixed, key, *adapters[0])
    activated = features.float().relu().square().to(torch.bfloat16)
    return _linear_reference(activated, value, *adapters[1])


@pytest.mark.parametrize(
    ("shape", "zero_shift"),
    [
        pytest.param((1, 3, 4), True, marks=(pytest.mark.memcheck, pytest.mark.racecheck)),
        ((1, 65536, 64), True),
        ((2, 7, 7), False),
        *[((b, t, 16), zero) for b in (1, 2) for t in (1, 7, 31) for zero in (False, True)],
    ],
)
def test_pretrain_cmix_matches_reference(shape, zero_shift) -> None:
    b, t, c = shape
    torch.manual_seed(2000 + b * 100 + t)
    x, initial, x_k, key, value = leaves = _cmix_leaves(b, t, c, zero_shift=zero_shift)
    ref_x, *ref_args = ref_leaves = _clone_leaves(*leaves)
    expected = (_cmix_reference(ref_x, *ref_args), ref_x[:, -1])
    actual = pretrain_cmix_bf16(x, x_k, key, value, initial_shift=initial, return_final_state=True)
    for output, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(output, reference, atol=0.03, rtol=0.03)
    upstream = tuple(torch.randn_like(output) for output in actual)
    actual_grads = torch.autograd.grad(actual, leaves, upstream)
    ref_grads = torch.autograd.grad(expected, ref_leaves, upstream)
    for actual_grad, ref_grad in zip(actual_grads, ref_grads, strict=True):
        torch.testing.assert_close(actual_grad, ref_grad, atol=0.06, rtol=0.06)
    if zero_shift:
        assert torch.equal(pretrain_cmix_bf16(x, x_k, key, value), actual[0])


@pytest.mark.memcheck
@pytest.mark.racecheck
def test_infer_cmix_highest_fusion_island_matches_reference() -> None:
    torch.manual_seed(20260820)
    device = torch.device("cuda")
    channels = 4096
    features = 4096
    x = _bf16((1, channels), 0.02)
    res = torch.randn_like(x) * 0.02
    weight = _bf16((channels,), 0.05) + 1
    bias = _bf16((channels,), 0.01)
    x_k = _bf16((channels,), 0.1)
    key = _bf16((features, channels), 0.01)
    value = _bf16((features, channels), 0.01)
    initial = _bf16((3, channels), 0.02)
    shift = initial.clone()
    saved = torch.full_like(x, 123)
    cu = torch.tensor([0, 1], device=device, dtype=torch.int32)
    slots = torch.tensor([2], device=device, dtype=torch.int32)

    with TorchOperationRecorder() as recorder:
        summed, output = infer_cmix_forward_varlen(
            x,
            res,
            weight,
            bias,
            x_k,
            key,
            value,
            shift_state_pool=shift,
            cu_seqlens=cu,
            state_indices=slots,
            save_normalized=saved,
        )
    assert "aten::max" not in recorder.operations
    summed_ref, normalized_bf16 = _norm_reference(x, res, weight, bias)
    expected_output = _cmix_reference(
        normalized_bf16[:, None], initial[[2]], x_k, key, value.t(),
    )[:, 0]
    torch.testing.assert_close(summed, summed_ref, atol=0.01, rtol=0.01)
    torch.testing.assert_close(output, expected_output, atol=0.10, rtol=0.06)
    torch.testing.assert_close(shift[2], normalized_bf16[0], atol=0.01, rtol=0.01)
    assert torch.equal(saved[0], shift[2])
    assert torch.equal(shift[:2], initial[:2])


@pytest.mark.parametrize("batch_size", (16, 64, 320, 960))
def test_infer_cmix_t1_fused_varlen_preserves_fragmented_slots(
    batch_size: int,
) -> None:
    torch.manual_seed(20260824 + batch_size)
    device = torch.device("cuda")
    channels, features = 4096, 128
    x = _bf16((batch_size, channels), 0.02)
    res = torch.randn_like(x).mul_(0.02)
    weight = (
        _bf16((channels,), 0.05).add_(1)
    )
    bias = _bf16((channels,), 0.01)
    x_k = _bf16((channels,), 0.1)
    key = _bf16((features, channels), 0.01)
    value = torch.randn_like(key).mul_(0.01)
    initial = torch.randn(
        batch_size + 3, channels, device=device, dtype=torch.bfloat16
    ).mul_(0.02)
    state = initial.clone()
    cu = torch.arange(batch_size + 1, device=device, dtype=torch.int32)
    slots = torch.arange(batch_size - 1, -1, -1, device=device, dtype=torch.int32)
    ticket = prepare_tmix_wkv7_recurrent_metadata(
        cu,
        slots,
        total_tokens=batch_size,
        state_pool_size=state.shape[0],
        max_seqlen=1,
    )
    summed, output = infer_cmix_forward_varlen(
        x,
        res,
        weight,
        bias,
        x_k,
        key,
        value,
        shift_state_pool=state,
        cu_seqlens=cu,
        state_indices=slots,
        validated_metadata=ticket,
    )

    summed_ref, normalized = _norm_reference(x, res, weight, bias)
    previous = initial.index_select(0, slots.long())
    expected_output = _cmix_reference(normalized[:, None], previous, x_k, key, value.t())[:, 0]
    torch.testing.assert_close(summed, summed_ref, atol=0.01, rtol=0.01)
    torch.testing.assert_close(output, expected_output, atol=0.12, rtol=0.07)
    torch.testing.assert_close(
        state.index_select(0, slots.to(torch.int64)).float(),
        normalized.float(),
        atol=0.01,
        rtol=0.01,
    )
    assert torch.equal(state[batch_size:], initial[batch_size:])


def test_infer_cmix_packed_ragged_matches_reference_and_slot_updates() -> None:
    torch.manual_seed(20260821)
    device = torch.device("cuda")
    rows, channels, features = 4, 4096, 4096
    x = _bf16((rows, channels), 0.02)
    res = torch.randn_like(x) * 0.02
    weight = _bf16((channels,), 0.05) + 1
    bias = _bf16((channels,), 0.01)
    x_k = _bf16((channels,), 0.1)
    key = _bf16((features, channels), 0.01)
    value = _bf16((features, channels), 0.01)
    initial = _bf16((5, channels), 0.02)
    state = initial.clone()
    saved = torch.full_like(x, 123)
    cu = torch.tensor([0, 1, 4], device=device, dtype=torch.int32)
    slots = torch.tensor([3, 1], device=device, dtype=torch.int32)
    ticket = prepare_tmix_wkv7_recurrent_metadata(
        cu,
        slots,
        total_tokens=rows,
        state_pool_size=state.shape[0],
        max_seqlen=3,
    )
    summed, output = infer_cmix_forward_varlen(
        x,
        res,
        weight,
        bias,
        x_k,
        key,
        value,
        shift_state_pool=state,
        cu_seqlens=cu,
        state_indices=slots,
        validated_metadata=ticket,
        save_normalized=saved,
    )
    summed_ref, normalized = _norm_reference(x, res, weight, bias)
    expected_output = torch.cat([
        _cmix_reference(normalized[:1][None], initial[[3]], x_k, key, value.t())[0],
        _cmix_reference(normalized[1:][None], initial[[1]], x_k, key, value.t())[0],
    ])
    torch.testing.assert_close(summed, summed_ref, atol=0.01, rtol=0.01)
    torch.testing.assert_close(output, expected_output, atol=0.12, rtol=0.07)
    torch.testing.assert_close(
        state[3].float(), normalized[0].float(), atol=0.01, rtol=0.01
    )
    torch.testing.assert_close(
        state[1].float(), normalized[3].float(), atol=0.01, rtol=0.01
    )
    assert torch.equal(state[[0, 2, 4]], initial[[0, 2, 4]])
    decode_state = initial.clone()
    one = cu.new_tensor([0, 1])
    for row, seq in enumerate((0, 1, 1, 1)):
        decode_sum, decode_output = infer_cmix_forward_varlen(
            x[row:row + 1], res[row:row + 1], weight, bias, x_k, key, value,
            shift_state_pool=decode_state, cu_seqlens=one, state_indices=slots[seq:seq + 1],
        )
        assert torch.equal(saved[row:row + 1], decode_state[slots[seq:seq + 1].long()])
        assert torch.equal(summed[row:row + 1], decode_sum)
        assert torch.equal(output[row:row + 1], decode_output)
    assert torch.equal(state, decode_state)


def test_infer_cmix_ticket_mutation_fails_without_state_write() -> None:
    device = torch.device("cuda")
    rows, channels, features = 2, 4096, 4096
    x = torch.zeros(rows, channels, device=device, dtype=torch.bfloat16)
    vector = torch.zeros(channels, device=device, dtype=torch.bfloat16)
    key = torch.zeros(features, channels, device=device, dtype=torch.bfloat16)
    state = _bf16((3, channels))
    before = state.clone()
    cu = torch.tensor([0, 1, 2], device=device, dtype=torch.int32)
    slots = torch.tensor([0, 2], device=device, dtype=torch.int32)
    ticket = prepare_tmix_wkv7_recurrent_metadata(
        cu, slots, total_tokens=rows, state_pool_size=3, max_seqlen=1
    )
    slots[0] = 1
    with pytest.raises(RuntimeError):
        infer_cmix_forward_varlen(
            x,
            x,
            torch.ones_like(vector),
            vector,
            vector,
            key,
            key,
            shift_state_pool=state,
            cu_seqlens=cu,
            state_indices=slots,
            validated_metadata=ticket,
        )
    assert torch.equal(state, before)


def test_pretrain_cmix_chunk_composition() -> None:
    torch.manual_seed(29)
    b, t, c, split = 2, 7, 16, 3
    # Use the activation range of the reference tests to limit BF16
    # gradient rounding when summing contributions from separate chunks.
    x, initial, x_k, key, value = _cmix_leaves(b, t, c)
    whole = pretrain_cmix_bf16(x, x_k, key, value, initial_shift=initial, return_final_state=True)
    upstream = [torch.randn_like(output) for output in whole]
    whole_grads = torch.autograd.grad(
        whole, (x, initial, x_k, key, value), grad_outputs=upstream
    )

    chunked_leaves = _clone_leaves(x, initial, x_k, key, value)
    x_chunked, initial_chunked, x_k_chunked, key_chunked, value_chunked = chunked_leaves
    first = pretrain_cmix_bf16(
        x_chunked[:, :split].contiguous(), x_k_chunked, key_chunked, value_chunked,
        initial_shift=initial_chunked, return_final_state=True,
    )
    second = pretrain_cmix_bf16(
        x_chunked[:, split:].contiguous(), x_k_chunked, key_chunked, value_chunked,
        initial_shift=first[1], return_final_state=True,
    )
    chunked = (torch.cat((first[0], second[0]), dim=1), second[1])
    chunked_grads = torch.autograd.grad(
        chunked,
        chunked_leaves,
        grad_outputs=upstream,
    )
    for expected, actual in zip(whole, chunked, strict=True):
        assert torch.equal(expected, actual)
    for expected, actual in zip(whole_grads, chunked_grads, strict=True):
        assert torch.allclose(expected, actual, atol=0.06, rtol=0.06)


@pytest.mark.parametrize("stateful", [False, True])
def test_cmix_nora_training(stateful):
    torch.manual_seed(73)
    c, rank = 64, 256
    x, mix, initial = _leaf((2, 17, c), 0.1), _leaf((c,), 0.1), _leaf((2, c), 0.1)
    key, value = _bf16((4 * c, c), 0.03), _bf16((c, 4 * c), 0.03)
    ka, kb, va, vb = [
        (torch.randn(shape, device="cuda") * 0.03).requires_grad_()
        for shape in ((rank, c), (4 * c, rank), (rank, 4 * c), (c, rank))
    ]
    tensors = [x, mix, ka, kb, va, vb] + ([initial] if stateful else [])
    refs = _clone_leaves(*tensors)
    options = {
        "key_lora_a": ka,
        "key_lora_b": kb,
        "value_lora_a": va,
        "value_lora_b": vb,
        "key_use_nora": True,
        "value_use_nora": True,
    }
    if stateful:
        output, next_shift = pretrain_cmix_bf16(
            x, mix, key, value,
            initial_shift=initial, return_final_state=True, **options,
        )
    else:
        output = pretrain_cmix_bf16(x, mix, key, value, **options)
    xr, mr, kar, kbr, var, vbr = refs[:6]
    ref_initial = refs[-1] if stateful else torch.zeros_like(initial)
    expected = _cmix_reference(xr, ref_initial, mr, key, value, ((kar, kbr), (var, vbr)))
    upstream = torch.randn_like(output)
    actual_loss, expected_loss = (output * upstream).sum(), (expected * upstream).sum()
    if stateful:
        boundary_grad = torch.randn_like(initial)
        actual_loss = actual_loss + (next_shift * boundary_grad).sum()
        expected_loss = expected_loss + (xr[:, -1] * boundary_grad).sum()
    grads = torch.autograd.grad(actual_loss, tensors)
    ref_grads = torch.autograd.grad(expected_loss, refs)
    assert_relative_rmse(output, expected, 0.04)
    for actual, reference in zip(grads, ref_grads, strict=True):
        assert_relative_rmse(actual, reference, 0.05)
    assert key.grad is None and value.grad is None


@pytest.mark.parametrize("channels", (768, 4096))
def test_cmix_training_packed_and_decode_are_bitwise_equal(channels):
    from flashrwkv2.post_norm.tilelang import norm

    torch.manual_seed(103)
    lengths, slot_ids = (1, 3, 7, 16), (4, 2, 0, 3)
    rows, features = sum(lengths), 128
    x = _bf16((rows, channels), 0.03)
    res = torch.randn_like(x) * 0.03
    weight = torch.ones_like(x[0])
    bias, mix = _bf16((channels,), 0.01), _bf16((channels,), 0.1)
    key = _bf16((features, channels), 0.02)
    value = _bf16((features, channels), 0.02)
    initial = _bf16((6, channels), 0.03)
    offsets = list(accumulate(lengths, initial=0))
    cu = torch.tensor(offsets, device=x.device, dtype=torch.int32)
    slots = torch.tensor(slot_ids, device=x.device, dtype=torch.int32)
    normalized, train_res = norm(x, weight, bias, res=res, return_res=True)
    train_x, train_initial, train_mix, train_key, train_value = _clone_leaves(
        normalized, initial[slots.long()], mix, key, value.t(),
    )
    leaves = (train_x, train_initial, train_mix, train_key, train_value)
    dense = [
        pretrain_cmix_bf16(
            sample[None], train_mix, train_key, train_value,
            initial_shift=train_initial[seq:seq + 1], return_final_state=True,
        )
        for seq, sample in enumerate(train_x.split(lengths))
    ]
    dense_output = torch.cat([output[0] for output, _ in dense])
    dense_final = torch.cat([final for _, final in dense])
    training = pretrain_cmix_bf16(
        train_x, train_mix, train_key, train_value, cu_seqlens=cu,
        initial_shift=train_initial, return_final_state=True,
    )
    assert torch.equal(training[0], dense_output)
    assert torch.equal(training[1], dense_final)
    upstream = tuple(torch.randn_like(output) for output in training)
    packed_grads = torch.autograd.grad(training, leaves, upstream)
    dense_grads = torch.autograd.grad((dense_output, dense_final), leaves, upstream)
    for actual, reference in zip(packed_grads, dense_grads, strict=True):
        assert_relative_rmse(actual, reference, 0.01)

    expected_state = initial.clone()
    expected_state[slots.long()] = dense_final.detach()
    state = initial.clone()
    with torch.no_grad():
        residual, packed = infer_cmix_forward_varlen(
            x.detach(),
            res,
            weight,
            bias,
            mix,
            key,
            value,
            shift_state_pool=state,
            cu_seqlens=cu,
            state_indices=slots,
            max_seqlen=max(lengths),
        )
    assert torch.equal(residual, train_res)
    assert torch.equal(packed, training[0])
    assert torch.equal(state, expected_state)

    decode_state = initial.clone()
    decoded = []
    one_cu = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    with torch.no_grad():
        for sequence, length in enumerate(lengths):
            for row in range(offsets[sequence], offsets[sequence] + length):
                _, output = infer_cmix_forward_varlen(
                    x[row : row + 1].detach(),
                    res[row : row + 1],
                    weight,
                    bias,
                    mix,
                    key,
                    value,
                    shift_state_pool=decode_state,
                    cu_seqlens=one_cu,
                    state_indices=slots[sequence : sequence + 1],
                    max_seqlen=1,
                )
                decoded.append(output)
    assert torch.equal(packed, torch.cat(decoded))
    assert torch.equal(state, decode_state)


def test_cmix_invalid_projection_preserves_t1_shift_state():
    channels, features = 64, 128
    x = torch.zeros(1, channels, device="cuda", dtype=torch.bfloat16)
    vector = torch.zeros_like(x[0])
    key = torch.zeros(features, channels - 1, device=x.device, dtype=x.dtype)
    value = torch.zeros(features, channels, device=x.device, dtype=x.dtype)
    state = _bf16((2, channels))
    before = state.clone()
    with pytest.raises(ValueError):
        infer_cmix_forward_varlen(
            x, x, torch.ones_like(vector), vector, vector, key, value,
            shift_state_pool=state,
            cu_seqlens=torch.tensor([0, 1], device=x.device, dtype=torch.int32),
            state_indices=torch.tensor([1], device=x.device, dtype=torch.int32),
            max_seqlen=1,
        )
    assert torch.equal(state, before)


@pytest.mark.cuda_graph
@pytest.mark.parametrize(
    ("experts", "top_k", "quantize", "normalize"),
    ((224, 4, True, True), (360, 6, False, False), (60, 6, True, False), (28, 4, False, True), (512, 1, False, True)),
)
def test_cmix_moe_prep_reference_and_packed_decode_parity(experts, top_k, quantize, normalize):
    from flashrwkv2 import infer_cmix_moe_prep_varlen

    torch.manual_seed(20261129 + experts)
    rows, channels = 6, 4096
    x, res = (_bf16((rows, channels), 0.2) for _ in range(2))
    weight, bias, x_k = (_bf16((channels,), 0.1) for _ in range(3))
    weight.add_(1)
    router = torch.randn(experts, channels, device="cuda") * 0.02
    if experts == 60:
        router = router.bfloat16()
    correction = torch.randn(experts, device="cuda") * 0.1 if experts != 360 else None
    initial = _bf16((5, channels), 0.5)
    slots = torch.tensor([3, 1, 4], device="cuda", dtype=torch.int32)
    cu = slots.new_tensor([0, 2, 3, 6])
    ticket = prepare_tmix_wkv7_recurrent_metadata(
        cu, slots, total_tokens=rows, state_pool_size=len(initial), max_seqlen=3,
    )
    scaling = 1.7
    state = initial.clone()
    saved = torch.full_like(x, 123)

    def run(metadata=ticket):
        return infer_cmix_moe_prep_varlen(
            x, res, weight, bias, x_k, router, top_k,
            shift_state_pool=state, cu_seqlens=cu, state_indices=slots, validated_metadata=metadata,
            e_score_correction_bias=correction, routed_scaling_factor=scaling, norm_topk_prob=normalize,
            save_normalized=saved, quantize_fp8=quantize,
        )

    summed, normed, flat, weights, indices, flat_fp8, flat_scale = run()
    residual_ref, norm_ref = _norm_reference(x, res, weight, bias)
    previous = torch.stack((initial[3], norm_ref[0], initial[1], initial[4], norm_ref[3], norm_ref[4])).float()
    flat_ref = (norm_ref.float() + (previous - norm_ref.float()) * x_k.float()).bfloat16()
    assert torch.equal(summed, residual_ref)
    torch.testing.assert_close(normed, norm_ref, atol=0.008, rtol=0.008)
    torch.testing.assert_close(flat, flat_ref, atol=0.008, rtol=0.008)
    assert torch.equal(saved, normed)

    scores = (flat.float() @ router.float().t()).sigmoid()
    corrected = scores if correction is None else scores + correction
    expected_indices = corrected.topk(top_k, dim=-1, sorted=False).indices
    expected_weights = scores.gather(1, expected_indices)
    if normalize:
        expected_weights = expected_weights / (expected_weights.sum(-1, keepdim=True) + 1e-20)
    expected_weights = expected_weights * scaling
    assert indices.dtype == torch.int64 and weights.dtype == torch.float32
    ordered, order = indices.sort(dim=-1)
    expected_ordered, expected_order = expected_indices.sort(dim=-1)
    assert torch.equal(ordered, expected_ordered)
    torch.testing.assert_close(
        weights.gather(1, order), expected_weights.gather(1, expected_order), atol=2e-6, rtol=2e-6,
    )

    if quantize:
        absmax = flat.float().abs().amax(-1, keepdim=True).clamp_min(1e-12)
        exact_scale = absmax / torch.full_like(absmax, 448.0)
        expected_fp8 = (flat.float() / exact_scale).clamp(-448, 448).to(torch.float8_e4m3fn)
        assert flat_fp8.dtype == torch.float8_e4m3fn
        assert flat_scale.dtype == torch.float32
        torch.testing.assert_close(flat_scale, exact_scale, atol=0, rtol=0)
        assert torch.equal(flat_fp8.view(torch.uint8), expected_fp8.view(torch.uint8))
    else:
        assert flat_fp8 is None and flat_scale is None

    decode = initial.clone()
    one = cu.new_tensor([0, 1])
    for row, sequence in enumerate((0, 0, 1, 2, 2, 2)):
        decoded = infer_cmix_moe_prep_varlen(
            x[row:row + 1], res[row:row + 1], weight, bias, x_k, router, top_k,
            shift_state_pool=decode, cu_seqlens=one, state_indices=slots[sequence:sequence + 1],
            max_seqlen=1, quantize_fp8=quantize,
        )
        for packed, step in zip((summed, normed, flat), decoded[:3], strict=True):
            assert torch.equal(packed[row:row + 1], step)
        if quantize:
            assert torch.equal(flat_fp8[row:row + 1].view(torch.uint8), decoded[5].view(torch.uint8))
            assert torch.equal(flat_scale[row:row + 1], decoded[6])
    assert torch.equal(decode, state)
    assert torch.equal(state[slots.long()], normed[[1, 2, 5]])
    assert torch.equal(state[[0, 2]], initial[[0, 2]])

    if experts == 224:
        final_state = state.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graph_ticket = prepare_tmix_wkv7_recurrent_metadata(
                cu, slots, total_tokens=rows, state_pool_size=len(initial), max_seqlen=3,
            )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = run(graph_ticket)
        state.copy_(initial)
        graph.replay()
        assert torch.equal(state, final_state)
        for actual, expected in zip(captured[:5], (summed, normed, flat, weights, indices), strict=True):
            assert torch.equal(actual, expected)
        assert torch.equal(captured[5].view(torch.uint8), flat_fp8.view(torch.uint8))
        assert torch.equal(captured[6], flat_scale)


def test_cmix_moe_prep_rejects_invalid_inputs_before_state_write():
    from flashrwkv2 import infer_cmix_moe_prep_varlen

    rows, channels, experts = 2, 64, 28
    x = _bf16((rows, channels))
    vector = _bf16((channels,))
    router = torch.randn(experts, channels, device="cuda")
    state = _bf16((4, channels))
    before = state.clone()
    cu = torch.arange(rows + 1, device="cuda", dtype=torch.int32)
    slots = cu.new_tensor([3, 1])
    ticket = prepare_tmix_wkv7_recurrent_metadata(
        cu, slots, total_tokens=rows, state_pool_size=len(state), max_seqlen=1,
    )

    def run(router_weight=router, top_k=4, **kwargs):
        return infer_cmix_moe_prep_varlen(
            x, x, vector, vector, vector, router_weight, top_k,
            shift_state_pool=state, cu_seqlens=cu, state_indices=slots, validated_metadata=ticket, **kwargs,
        )

    for invalid in (
        dict(top_k=0),
        dict(top_k=experts + 1),
        dict(router_weight=router[:, :-1]),
        dict(router_weight=router.half()),
        dict(e_score_correction_bias=vector[:experts]),
        dict(routed_scaling_factor=float("nan")),
        dict(save_normalized=x),
        dict(save_normalized=state[1:3]),
    ):
        with pytest.raises((ValueError, RuntimeError)):
            run(**invalid)
        assert torch.equal(state, before)
    slots[0] = 0
    with pytest.raises(RuntimeError):
        run()
    assert torch.equal(state, before)


@pytest.mark.cuda_graph
@pytest.mark.memcheck
@pytest.mark.racecheck
@pytest.mark.parametrize("length", (1, 10))
def test_cmix_moe_prep_live_graph_initializes_inactive_rows(length):
    from flashrwkv2 import infer_cmix_moe_prep_varlen

    torch.manual_seed(20261214)
    batch, channels, experts, top_k = 4, 128, 224, 4
    rows = batch * length
    x, res = (_bf16((rows, channels)) for _ in range(2))
    weight, bias, mix = (_bf16((channels,)) for _ in range(3))
    router = torch.randn(experts, channels, device="cuda") * 0.03
    initial = _bf16((5, channels))
    state = initial.clone()
    saved = torch.full_like(x, 123)
    slots = torch.tensor([3, 1, 4, 0], device="cuda", dtype=torch.int32)
    cu = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * length
    active_rows, active_seqs = cu.new_tensor([rows]), cu.new_tensor([batch])

    def launch():
        ticket = prepare_tmix_wkv7_recurrent_metadata(
            cu, slots, state_pool_size=state.shape[0], token_capacity=rows,
            sequence_capacity=batch, max_seqlen_capacity=length,
            num_active_tokens=active_rows, num_active_sequences=active_seqs,
        )
        result = infer_cmix_moe_prep_varlen(
            x, res, weight, bias, mix, router, top_k, shift_state_pool=state,
            cu_seqlens=cu, state_indices=slots, validated_metadata=ticket,
            save_normalized=saved, quantize_fp8=True,
        )
        return result, ticket

    current = torch.cuda.current_stream()
    stream = torch.cuda.Stream()
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        launch()
    current.wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result, ticket = launch()

    state.copy_(initial)
    graph.replay()
    expected = tuple(value.clone() for value in result)
    assert (expected[3] > 0).all()
    expected_state = state.clone()

    def check_padding(start):
        summed, normed, flat, weights, indices, fp8, scale = result
        for value in (summed, normed, flat):
            assert value[start:].isnan().all()
        assert (weights[start:] == 0).all()
        assert (indices[start:] == 0).all()
        assert (fp8[start:].view(torch.uint8) == 0).all()
        torch.testing.assert_close(scale[start:], torch.full_like(scale[start:], 1e-12 / 448), rtol=0, atol=0)

    half = rows // 2
    active_rows.fill_(half)
    active_seqs.fill_(batch // 2)
    cu[batch // 2 + 1:].fill_(-1)
    slots[batch // 2:].fill_(-1)
    state.copy_(initial)
    saved.fill_(123)
    graph.replay()
    assert ticket._status().tolist() == [0, half, batch // 2]
    for actual, reference in zip(result, expected, strict=True):
        if actual.dtype == torch.float8_e4m3fn:
            actual, reference = actual.view(torch.uint8), reference.view(torch.uint8)
        assert torch.equal(actual[:half], reference[:half])
    check_padding(half)
    assert torch.equal(state[[3, 1]], expected_state[[3, 1]])
    assert torch.equal(state[[0, 2, 4]], initial[[0, 2, 4]])
    assert torch.equal(saved[:half], expected[1][:half])
    assert (saved[half:] == 123).all()

    slots[0] = state.shape[0]
    state.copy_(initial)
    saved.fill_(123)
    graph.replay()
    assert ticket._status()[0].item() != 0
    check_padding(0)
    assert torch.equal(state, initial)
    assert (saved == 123).all()


def test_cmix_moe_prefill_keeps_router_fp32_under_tf32_and_autocast(monkeypatch):
    from flashrwkv2 import infer_cmix_moe_prep_varlen

    torch.manual_seed(20261206)
    rows, channels, experts, top_k = 37, 65, 28, 4
    x = _bf16((rows, channels))
    weight = torch.ones_like(x[0])
    bias, mix = torch.zeros_like(x[0]), _bf16((channels,), 0.1)
    router = torch.randn(experts, channels, device="cuda") * 0.03
    state = torch.zeros_like(x[:1])
    cu = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    slots = cu.new_zeros(1)
    ticket = prepare_tmix_wkv7_recurrent_metadata(cu, slots, total_tokens=rows, state_pool_size=1, max_seqlen=rows)

    def run():
        return infer_cmix_moe_prep_varlen(
            x, x, weight, bias, mix, router, top_k,
            shift_state_pool=state, cu_seqlens=cu, state_indices=slots, validated_metadata=ticket,
            quantize_fp8=True,
        )

    monkeypatch.setattr(torch.backends.cuda.matmul, "fp32_precision", "ieee")
    _, _, _, expected_weights, expected_indices, _, _ = run()
    state.zero_()
    monkeypatch.setattr(torch.backends.cuda.matmul, "fp32_precision", "tf32")
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        _, _, flat, weights, indices, quantized, scale = run()
    assert torch.equal(indices, expected_indices)
    torch.testing.assert_close(weights, expected_weights, atol=2e-6, rtol=2e-6)
    absmax = flat.float().abs().amax(-1, keepdim=True).clamp_min(1e-12)
    expected_scale = absmax / torch.full_like(absmax, 448.0)
    expected_fp8 = (flat.float() / expected_scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    assert torch.equal(scale, expected_scale)
    assert torch.equal(quantized.view(torch.uint8), expected_fp8.view(torch.uint8))


def test_cmix_moe_prefill_preserves_fp32_router_rank_with_legacy_tf32(monkeypatch):
    from types import SimpleNamespace

    from flashrwkv2 import infer_cmix_moe_prep_varlen

    rows, channels, experts = 577, 129, 130
    x = torch.linspace(-1, 1, channels, device="cuda", dtype=torch.bfloat16).repeat(rows, 1)
    zero = torch.zeros_like(x[0])
    router = torch.zeros((experts, channels), device="cuda", dtype=torch.float32)
    router[-2, -1] = 0.25
    router[-1, -1] = 0.25 + 2**-14
    state = torch.zeros_like(x[:1])
    cu = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    slots = cu.new_zeros(1)
    ticket = prepare_tmix_wkv7_recurrent_metadata(cu, slots, total_tokens=rows, state_pool_size=1, max_seqlen=rows)

    # Exercise legacy capability discovery while keeping the real CUDA matmul backend in TF32 mode.
    matmul = torch.backends.cuda.matmul
    if hasattr(matmul, "fp32_precision"):
        monkeypatch.setattr(matmul, "fp32_precision", "tf32")
    else:
        monkeypatch.setattr(matmul, "allow_tf32", True)
    monkeypatch.setattr(torch.backends.cuda, "matmul", SimpleNamespace(allow_tf32=True))
    _, _, flat, weights, indices, _, _ = infer_cmix_moe_prep_varlen(
        x, torch.zeros_like(x), torch.ones_like(zero), zero, zero, router, 1,
        shift_state_pool=state, cu_seqlens=cu, state_indices=slots, validated_metadata=ticket,
        norm_topk_prob=False,
    )
    assert torch.equal(indices, torch.full_like(indices, experts - 1))
    expected = (flat[:, -1:].float() * router[-1, -1]).sigmoid()
    torch.testing.assert_close(weights, expected, atol=1e-7, rtol=1e-7)


@pytest.mark.cuda_graph
@pytest.mark.parametrize(
    ("rows", "deepembed", "rosa", "shared", "residual"),
    ((1, False, False, True, False), (16, True, True, True, True),
     (37, True, False, False, True), (64, False, True, False, False)),
)
def test_cmix_deepembed_rosa_epilogue_reference_and_graph(rows, deepembed, rosa, shared, residual):
    from flashrwkv2 import infer_cmix_deepembed_rosa_epilogue_varlen

    torch.manual_seed(20261202 + rows)
    channels, rank, rosa_dim, vocab = 128, 16, 128, 13
    routed = _bf16((rows, channels), 0.2)
    shared_out = _bf16((rows, channels), 0.2) if shared else None
    res = _bf16((rows, channels), 0.2) if residual else None
    expected = routed if shared_out is None else (routed.float() + shared_out.float()).bfloat16()
    options = {}
    if deepembed:
        normed = _bf16((rows, channels))
        ids = torch.arange(rows, device="cuda", dtype=torch.int32 if rows <= 32 else torch.int64) % vocab
        emb = _bf16((vocab, rank, rank) if rows <= 32 else (vocab, rank * rank), 0.1)
        s1, s2 = _bf16((channels, rank), 0.1), _bf16((rank, channels), 0.1)
        s0 = _bf16((channels,), 0.1) + 1
        options.update(normed=normed, input_ids=ids, s_emb=emb, s1=s1, s2=s2, s0=s0)
        p = (normed.float() @ s1.float()).bfloat16()
        ss = torch.bmm(p[:, None, :].float(), emb[ids.long()].reshape(rows, rank, rank).float()).squeeze(1).bfloat16()
        scale = ((ss.float() @ s2.float()).bfloat16().float() + s0.float()).bfloat16()
        expected = (expected.float() * scale.float()).bfloat16()
    if rosa:
        tokens = torch.arange(rows, device="cuda", dtype=torch.int64 if rows <= 32 else torch.int32) % vocab
        tokens[::2] = -(2**31)
        if not deepembed:
            tokens.fill_(-1)
        rosa_emb = _bf16((vocab, rosa_dim), 0.2)
        rosa_proj = _bf16((channels, rosa_dim), 0.1)
        options.update(rosa_tokens=tokens, rosa_emb=rosa_emb, rosa_proj=rosa_proj)
        projected = (rosa_emb[tokens.clamp_min(0).long()].float() @ rosa_proj.float().t()).bfloat16()
        expected = (expected.float() + projected.masked_fill(tokens[:, None] < 0, 0).float()).bfloat16()
    if res is not None:
        expected = (expected.float() + res.float()).bfloat16()

    def run():
        return infer_cmix_deepembed_rosa_epilogue_varlen(routed, shared_out, residual=res, **options)

    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=rows > 32):
        actual = run()
    assert actual.dtype == torch.bfloat16 and actual.shape == routed.shape
    assert_relative_rmse(actual, expected, tolerance=0.005)
    if rows == 16:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run()
        graph.replay()
        assert torch.equal(actual, captured)
    if rosa and not deepembed:
        assert torch.equal(actual, routed)


def test_cmix_epilogue_without_optional_inputs_returns_independent_output():
    from flashrwkv2 import infer_cmix_deepembed_rosa_epilogue_varlen

    routed = _bf16((2, 128))
    output = infer_cmix_deepembed_rosa_epilogue_varlen(routed)
    assert torch.equal(output, routed)
    assert output.data_ptr() != routed.data_ptr()
