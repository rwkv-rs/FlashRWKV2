# SPDX-License-Identifier: MIT

from __future__ import annotations

from itertools import accumulate

import pytest
import torch
from utils import TorchOperationRecorder, assert_relative_rmse

from flashrwkv2.cmix import (
    infer_cmix_forward_varlen,
    pretrain_cmix_bf16,
    pretrain_cmix_deepembed_rosa_epilogue_bf16,
    pretrain_cmix_tokenshift_bf16,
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
    from flashrwkv2.cmix import _project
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
    mixed, final = pretrain_cmix_tokenshift_bf16(
        train_x, train_mix, cu_seqlens=cu, initial_shift=train_initial, return_final_state=True,
    )
    adapters = ((None, None, 1.0, False),) * 2
    separated = (_project(mixed, train_key, train_value, adapters), final)
    for actual, reference in zip(separated, training, strict=True):
        assert torch.equal(actual, reference)
    assert torch.equal(training[0], dense_output)
    assert torch.equal(training[1], dense_final)
    upstream = tuple(torch.randn_like(output) for output in training)
    packed_grads = torch.autograd.grad(training, leaves, upstream)
    separate_grads = torch.autograd.grad(separated, leaves, upstream)
    for actual, reference in zip(separate_grads, packed_grads, strict=True):
        assert torch.equal(actual, reference)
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


def _binary_grid(shape, step=1 / 16, *, grad=False):
    return torch.randint(-8, 9, shape, device="cuda").bfloat16().mul_(step).requires_grad_(grad)


def _shift_reference(x, initial, mix, lengths):
    outputs, finals = [], []
    for rows, shift in zip(x.flatten(0, -2).float().split(lengths), initial.float(), strict=True):
        if rows.shape[0]:
            previous = torch.cat((shift[None], rows[:-1]))
            outputs.append(rows + (previous - rows) * mix.float())
            finals.append(rows[-1])
        else:
            finals.append(shift)
    return torch.cat(outputs).to(x.dtype).view_as(x), torch.stack(finals).to(x.dtype)


@pytest.mark.parametrize(
    ("index_dtype", "use_initial", "return_final"),
    (
        (None, False, False),
        pytest.param(torch.int32, True, True, marks=(pytest.mark.memcheck, pytest.mark.racecheck)),
        (torch.int64, False, True),
    ),
)
def test_pretrain_cmix_tokenshift_matches_reference(index_dtype, use_initial, return_final):
    torch.manual_seed(705)
    channels = 64
    if index_dtype is None:
        lengths = (3, 3)
        x = _binary_grid((2, 3, channels), grad=True)
        cu = None
    else:
        lengths = (0, 2, 0, 4, 0)
        x = _binary_grid((sum(lengths), channels), grad=True)
        cu = torch.tensor([0, *accumulate(lengths)], device=x.device, dtype=index_dtype)
    initial = _binary_grid((len(lengths), channels), grad=True) if use_initial else None
    mix = _binary_grid((channels,), grad=index_dtype != torch.int64)
    leaves = tuple(t for t in (x, mix, initial) if t is not None and t.requires_grad)
    default = x.new_zeros((len(lengths), channels))
    expected = _shift_reference(x, default if initial is None else initial, mix, lengths)
    expected = expected if return_final else expected[:1]
    upstream = tuple(_binary_grid(t.shape, step=1 / 4) for t in expected)
    reference_grads = torch.autograd.grad(expected, leaves, upstream)

    def model(x, mix, initial, cu):
        output = pretrain_cmix_tokenshift_bf16(
            x, mix, initial_shift=initial, cu_seqlens=cu, return_final_state=return_final,
        )
        return output if return_final else (output,)

    calls = (model,)
    if index_dtype != torch.int32:
        calls += (torch.compile(model, fullgraph=True),)
    for call in calls:
        actual = call(x, mix, initial, cu)
        for got, want in zip(actual, expected, strict=True):
            assert torch.equal(got, want)
        for got, want in zip(torch.autograd.grad(actual, leaves, upstream), reference_grads, strict=True):
            assert torch.equal(got, want)


def test_pretrain_cmix_tokenshift_composes_dense_chunks():
    torch.manual_seed(706)
    x = _binary_grid((2, 5, 64), grad=True)
    mix = _binary_grid((64,), grad=True)
    initial = _binary_grid((2, 64), grad=True)
    leaves = (x, mix, initial)
    whole = pretrain_cmix_tokenshift_bf16(x, mix, initial_shift=initial, return_final_state=True)
    mixed_left, shift = pretrain_cmix_tokenshift_bf16(
        x[:, :2].contiguous(), mix, initial_shift=initial, return_final_state=True,
    )
    mixed_right, final = pretrain_cmix_tokenshift_bf16(
        x[:, 2:].contiguous(), mix, initial_shift=shift, return_final_state=True,
    )
    composed = (torch.cat((mixed_left, mixed_right), dim=1), final)
    upstream = tuple(_binary_grid(t.shape, step=1 / 4) for t in whole)
    for got, want in zip(composed, whole, strict=True):
        assert torch.equal(got, want)
    for got, want in zip(
        torch.autograd.grad(composed, leaves, upstream),
        torch.autograd.grad(whole, leaves, upstream),
        strict=True,
    ):
        assert torch.equal(got, want)


def test_pretrain_cmix_tokenshift_rejects_noncontiguous_dense_input():
    x = _binary_grid((2, 3, 64)).transpose(0, 1)
    mix = _binary_grid((64,))
    with pytest.raises(ValueError, match="^CMix TokenShift requires contiguous x$"):
        pretrain_cmix_tokenshift_bf16(x, mix)


def _epilogue_reference(routed, *, fp32=True, **inputs):
    def compute(tensor):
        return tensor.float() if fp32 else tensor

    out = routed.flatten(0, -2)
    if "shared_out" in inputs:
        out = (compute(out) + compute(inputs["shared_out"].flatten(0, -2))).bfloat16()
    if "s_emb" in inputs:
        normed, ids, embedding, s1, s2, s0 = (
            inputs[name] for name in ("normed", "input_ids", "s_emb", "s1", "s2", "s0")
        )
        rank = s1.shape[1]
        p = (compute(normed.flatten(0, -2)) @ compute(s1)).bfloat16()
        # Round each token's GEMM gradient to BF16 before the FP32 scatter sum.
        matrices = compute(embedding).view(-1, rank, rank)[ids.flatten().long()].bfloat16()
        ss = torch.bmm(compute(p[:, None]), compute(matrices)).squeeze(1).bfloat16()
        scale = ((compute(ss) @ compute(s2)).bfloat16() + s0).bfloat16()
        out = (compute(out) * compute(scale)).bfloat16()
    if "rosa_emb" in inputs:
        ids, embedding, proj = (inputs[name] for name in ("rosa_tokens", "rosa_emb", "rosa_proj"))
        ids = ids.flatten().long()
        features = compute(embedding)[ids.clamp_min(0)].bfloat16()
        rosa = (compute(features) @ compute(proj.t())).bfloat16()
        out = (compute(out) + compute(rosa.masked_fill(ids[:, None] < 0, 0))).bfloat16()
    if "residual" in inputs:
        out = (compute(out) + compute(inputs["residual"].flatten(0, -2))).bfloat16()
    return out.view_as(routed) if inputs else routed.clone()


def _epilogue_inputs(shape, mode, dtype, matrix):
    channels, rank, rosa_dim, vocab = shape[-1], 16, 128, 5
    leading = shape[:-1]
    options = {}
    if mode in ("all", "shared"):
        options["shared_out"] = _binary_grid(shape, grad=True)
    if mode in ("all", "deepembed"):
        emb_shape = (vocab, rank, rank) if matrix else (vocab, rank * rank)
        options.update(
            normed=_binary_grid(shape, grad=True),
            input_ids=torch.tensor((2, 2, 1, 4, 0, 2), dtype=dtype, device="cuda").view(leading),
            s_emb=_binary_grid(emb_shape, grad=True),
            s1=_binary_grid((channels, rank), grad=True),
            s2=_binary_grid((rank, channels), grad=True),
            s0=_binary_grid((channels,), grad=True),
        )
    if mode in ("all", "rosa", "negative"):
        ids = (-7, 3, 3, -1, 2, 1) if mode != "negative" else (-7, -2, -2, -1, -3, -4)
        options.update(
            rosa_emb=_binary_grid((vocab, rosa_dim), grad=True),
            rosa_proj=_binary_grid((channels, rosa_dim), grad=True),
        )
        options["rosa_tokens"] = torch.tensor(ids, dtype=dtype, device="cuda").view(leading)
    if mode == "all":
        options["residual"] = _binary_grid(shape, grad=True)
    return options


@pytest.mark.parametrize(
    ("shape", "mode", "dtype", "matrix", "partial"),
    (
        pytest.param((2, 3, 64), "all", torch.int64, False, False, marks=(pytest.mark.memcheck, pytest.mark.racecheck)),
        ((6, 64), "all", torch.int32, True, True),
        ((6, 64), "deepembed", torch.int32, True, False),
        ((2, 3, 64), "rosa", torch.int32, False, False),
        ((6, 64), "negative", torch.int64, False, False),
        ((6, 64), "shared", torch.int32, False, False),
        ((2, 3, 64), "identity", torch.int64, False, False),
    ),
)
def test_pretrain_cmix_deepembed_rosa_epilogue_matches_reference(shape, mode, dtype, matrix, partial):
    torch.manual_seed(707)
    routed = _binary_grid(shape, grad=True)
    inputs = _epilogue_inputs(shape, mode, dtype, matrix)
    if partial:
        def offset_view(tensor):
            storage = tensor.new_empty(tensor.numel() + 1)
            return storage[1:].view_as(tensor).copy_(tensor.detach()).requires_grad_(tensor.requires_grad)

        routed = offset_view(routed)
        inputs = {name: offset_view(tensor) for name, tensor in inputs.items()}
        for name in ("s2", "s_emb", "rosa_emb"):
            inputs[name].requires_grad_(False)
        routed.requires_grad_(False)
    leaves = tuple(t for t in (routed, *inputs.values()) if t.requires_grad)
    expected = _epilogue_reference(routed, **inputs)
    dy = _binary_grid(shape, step=1 / 4)
    expected_grads = torch.autograd.grad(expected, leaves, dy)
    calls = (pretrain_cmix_deepembed_rosa_epilogue_bf16,)
    if partial or mode == "rosa":
        calls += (torch.compile(pretrain_cmix_deepembed_rosa_epilogue_bf16, fullgraph=True),)
    for call in calls:
        actual = call(routed, **inputs)
        if mode == "identity":
            assert actual.data_ptr() != routed.data_ptr()
        assert torch.equal(actual, expected)
        for got, want in zip(torch.autograd.grad(actual, leaves, dy), expected_grads, strict=True):
            assert torch.equal(got, want)


def test_pretrain_cmix_deepembed_rosa_epilogue_checks_optional_groups_and_shapes():
    shape = (2, 3, 64)
    routed = _binary_grid(shape)
    inputs = _epilogue_inputs(shape, "all", torch.int32, False)
    for missing in ("input_ids", "s2", "rosa_proj"):
        with pytest.raises(ValueError):
            pretrain_cmix_deepembed_rosa_epilogue_bf16(
                routed, **{name: value for name, value in inputs.items() if name != missing},
            )
    for name in ("input_ids", "rosa_tokens"):
        with pytest.raises(ValueError):
            pretrain_cmix_deepembed_rosa_epilogue_bf16(routed, **{**inputs, name: inputs[name].flatten()})


def test_pretrain_cmix_rosa_epilogue_does_not_save_moe_outputs():
    torch.manual_seed(708)
    shape = (6, 64)
    routed, shared = (_binary_grid(shape, grad=True) for _ in range(2))
    inputs = _epilogue_inputs(shape, "rosa", torch.int32, False)
    inputs["shared_out"] = shared
    leaves = (routed, *(t for t in inputs.values() if t.requires_grad))
    dy = _binary_grid(shape, step=1 / 4)
    expected = _epilogue_reference(routed, **inputs)
    expected_grads = torch.autograd.grad(expected, leaves, dy)
    moe_storages = {t.untyped_storage().data_ptr() for t in (routed, shared)}
    eager = pretrain_cmix_deepembed_rosa_epilogue_bf16
    compiled = torch.compile(eager, fullgraph=True)
    compiled(routed, **inputs)

    for call in (eager, compiled):
        saved_storages = set()

        def pack(tensor):
            saved_storages.add(tensor.untyped_storage().data_ptr())
            return tensor.detach()

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            actual = call(routed, **inputs)
        assert saved_storages
        assert not saved_storages.intersection(moe_storages)
        assert torch.equal(actual, expected)
        for got, want in zip(torch.autograd.grad(actual, leaves, dy), expected_grads, strict=True):
            assert torch.equal(got, want)


def test_pretrain_cmix_deepembed_rosa_epilogue_saves_only_low_rank_activations():
    n, channels, rank, rosa_dim, vocab = 1024, 4096, 16, 128, 256
    shape = (n, channels)
    routed = _leaf(shape, 0.05)
    ids = torch.arange(n, device="cuda", dtype=torch.int32)
    inputs = dict(
        shared_out=_leaf(shape, 0.05), normed=_leaf(shape, 0.05),
        input_ids=ids % vocab, s_emb=_leaf((vocab, rank * rank), 0.05),
        s1=_leaf((channels, rank), 0.05), s2=_leaf((rank, channels), 0.05), s0=_leaf((channels,), 0.05),
        rosa_emb=_leaf((vocab, rosa_dim), 0.05), rosa_proj=_leaf((channels, rosa_dim), 0.05),
        residual=_leaf(shape, 0.05),
    )
    inputs["rosa_tokens"] = ids % vocab - 1
    caller_storages = {t.untyped_storage().data_ptr() for t in (routed, *inputs.values())}

    def measure(call):
        with torch.no_grad():
            call()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        saved = {}

        def pack(tensor):
            storage = tensor.untyped_storage()
            if storage.data_ptr() not in caller_storages:
                saved[storage.data_ptr()] = storage.nbytes()
            return tensor.detach()

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            output = call()
        torch.cuda.synchronize()
        assert output.requires_grad
        return sum(saved.values()), torch.cuda.max_memory_allocated() - baseline

    eager_saved, eager_peak = measure(lambda: _epilogue_reference(routed, fp32=False, **inputs))
    fused_saved, fused_peak = measure(lambda: pretrain_cmix_deepembed_rosa_epilogue_bf16(routed, **inputs))
    assert fused_saved <= 2 * n * rank * routed.element_size() < eager_saved
    assert fused_peak < eager_peak
