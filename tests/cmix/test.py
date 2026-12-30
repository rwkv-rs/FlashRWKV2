# SPDX-License-Identifier: MIT

from __future__ import annotations

from itertools import accumulate, chain

import pytest
import torch
from utils import TorchOperationRecorder, assert_relative_rmse

from flashrwkv2.cmix import (
    infer_cmix_forward_varlen,
    pretrain_cmix_bf16,
    pretrain_cmix_deepembed_rosa_bf16,
    pretrain_cmix_shared_experts_bf16,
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


def _fp8_quant_reference(values):
    x = values.float()
    absmax = x.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    scale = absmax / torch.full_like(absmax, 448.0)
    return (x / scale).clamp(-448, 448).to(torch.float8_e4m3fn), scale


@pytest.mark.parametrize(
    ("shape", "zero_shift"),
    [
        pytest.param((1, 3, 4), True, marks=(pytest.mark.memcheck, pytest.mark.racecheck)),
        ((1, 65536, 64), True),
        ((2, 7, 7), False),
        ((1, 1, 16), False),
        ((2, 1, 16), True),
        ((2, 7, 16), True),
        ((2, 31, 16), False),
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


def test_pretrain_cmix_shared_experts_batch_invariance_and_gradients():
    torch.manual_seed(1203)
    mixed = _leaf((130, 768))
    up, down = _leaf((128, 768), 0.03), _leaf((768, 128), 0.03)
    actual = pretrain_cmix_shared_experts_bf16(mixed, up, down)
    assert actual.shape == mixed.shape and actual.dtype == torch.bfloat16
    with torch.no_grad():
        parts = [pretrain_cmix_shared_experts_bf16(x, up, down) for x in mixed.split((1, 16, 113))]
        assert torch.equal(actual.view(torch.int16), torch.cat(parts).view(torch.int16))

    features = _linear_reference(mixed, up)
    expected = _linear_reference(features.float().relu().square().bfloat16(), down)
    leaves, dy = (mixed, up, down), torch.randn_like(actual)
    grads = torch.autograd.grad(actual, leaves, dy)
    ref_grads = torch.autograd.grad(expected, leaves, dy)
    assert_relative_rmse(actual, expected, 0.002)
    for grad, ref in zip(grads, ref_grads, strict=True):
        assert_relative_rmse(grad, ref, 0.002)

    compiled = torch.compile(pretrain_cmix_shared_experts_bf16, fullgraph=True)
    frozen = compiled(mixed, up.detach(), down.detach())
    assert torch.equal(frozen, actual)
    assert torch.equal(torch.autograd.grad(frozen, mixed, dy)[0], grads[0])


def test_pretrain_cmix_shared_experts_matches_dense_projection():
    from flashrwkv2.cmix import _project

    torch.manual_seed(1204)
    mixed = _leaf((513, 4096))
    up, down = _leaf((2048, 4096), 0.02), _leaf((4096, 2048), 0.02)
    with torch.no_grad():
        reference = pretrain_cmix_shared_experts_bf16(mixed, up, down)
        first = pretrain_cmix_shared_experts_bf16(mixed[:1], up, down)
        assert torch.equal(first.view(torch.int16), reference[:1].view(torch.int16))
    compiled = torch.compile(pretrain_cmix_shared_experts_bf16, fullgraph=True)
    # Cross the SM120 tile boundaries and both ends of the GB10 cuBLASLt range.
    for rows in (32, 33, 63, 64, 65, 128, 129, 449, 512, 513):
        leaves = (mixed[:rows], up, down)
        expected = _project(*leaves, ((None, None, 1.0, False),) * 2)
        dy = torch.randn_like(expected)
        ref_grads = torch.autograd.grad(expected, leaves, dy)
        for call in (pretrain_cmix_shared_experts_bf16, compiled):
            actual = call(*leaves)
            assert torch.equal(actual.view(torch.int16), reference[:rows].view(torch.int16))
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
            for grad, ref in zip(torch.autograd.grad(actual, leaves, dy), ref_grads, strict=True):
                assert torch.equal(grad.view(torch.int16), ref.view(torch.int16))


def _infer_cmix_inputs(rows, channels, features, num_slots):
    return (
        _bf16((rows, channels), 0.02),
        _bf16((rows, channels), 0.02),
        _bf16((channels,), 0.05) + 1,
        _bf16((channels,), 0.01),
        _bf16((channels,), 0.1),
        _bf16((features, channels), 0.01),
        _bf16((features, channels), 0.01),
        _bf16((num_slots, channels), 0.02),
    )


@pytest.mark.memcheck
@pytest.mark.racecheck
def test_infer_cmix_highest_fusion_island_matches_reference() -> None:
    torch.manual_seed(20260820)
    device = torch.device("cuda")
    x, res, weight, bias, x_k, key, value, initial = _infer_cmix_inputs(1, 4096, 4096, 3)
    shift = initial.clone()
    saved = torch.full_like(x, 123)
    cu = torch.tensor([0, 1], device=device, dtype=torch.int32)
    slots = torch.tensor([2], device=device, dtype=torch.int32)

    with TorchOperationRecorder() as recorder:
        summed, output = infer_cmix_forward_varlen(
            x, res, weight, bias, x_k, key, value,
            shift_state_pool=shift, cu_seqlens=cu, state_indices=slots, save_normalized=saved,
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


@pytest.mark.parametrize("batch_size", (16, 320))
def test_infer_cmix_t1_fused_varlen_preserves_fragmented_slots(
    batch_size: int,
) -> None:
    torch.manual_seed(20260824 + batch_size)
    device = torch.device("cuda")
    x, res, weight, bias, x_k, key, value, initial = _infer_cmix_inputs(batch_size, 4096, 128, batch_size + 3)
    state = initial.clone()
    cu = torch.arange(batch_size + 1, device=device, dtype=torch.int32)
    slots = torch.arange(batch_size - 1, -1, -1, device=device, dtype=torch.int32)
    ticket = prepare_tmix_wkv7_recurrent_metadata(
        cu, slots, total_tokens=batch_size, state_pool_size=state.shape[0], max_seqlen=1,
    )
    summed, output = infer_cmix_forward_varlen(
        x, res, weight, bias, x_k, key, value,
        shift_state_pool=state, cu_seqlens=cu, state_indices=slots, validated_metadata=ticket,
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
    x, res, weight, bias, x_k, key, value, initial = _infer_cmix_inputs(4, 4096, 4096, 5)
    state = initial.clone()
    saved = torch.full_like(x, 123)
    cu = torch.tensor([0, 1, 4], device=device, dtype=torch.int32)
    slots = torch.tensor([3, 1], device=device, dtype=torch.int32)
    ticket = prepare_tmix_wkv7_recurrent_metadata(
        cu, slots, total_tokens=4, state_pool_size=state.shape[0], max_seqlen=3,
    )
    summed, output = infer_cmix_forward_varlen(
        x, res, weight, bias, x_k, key, value,
        shift_state_pool=state, cu_seqlens=cu, state_indices=slots,
        validated_metadata=ticket, save_normalized=saved,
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


@pytest.mark.parametrize("channels,features,lengths", (
    (768, 128, (1, 3, 7, 16)),
    (4096, 128, (1, 3, 7, 16)),
    (2048, 8192, (1, 3, 7, 117)),
))
def test_cmix_training_packed_and_decode_are_bitwise_equal(channels, features, lengths):
    from flashrwkv2.post_norm.tilelang import norm

    torch.manual_seed(103)
    slot_ids = (4, 2, 0, 3)
    rows = sum(lengths)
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
    separated = (pretrain_cmix_shared_experts_bf16(mixed, train_key, train_value), final)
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
        out = (compute(out) + compute(inputs["shared_out"].flatten(0, -2))).to(routed.dtype)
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
        out = (compute(out) * compute(scale)).to(routed.dtype)
    if "rosa_emb" in inputs:
        ids, embedding, proj = (inputs[name] for name in ("rosa_tokens", "rosa_emb", "rosa_proj"))
        ids = ids.flatten().long()
        features = compute(embedding)[ids.clamp_min(0)].bfloat16()
        rosa = (compute(features) @ compute(proj.t())).bfloat16()
        out = (compute(out) + compute(rosa.masked_fill(ids[:, None] < 0, 0))).to(routed.dtype)
    if "residual" in inputs:
        out = (compute(out) + compute(inputs["residual"].flatten(0, -2))).to(inputs["residual"].dtype)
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
def test_pretrain_cmix_deepembed_rosa_matches_reference(shape, mode, dtype, matrix, partial):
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
    calls = (pretrain_cmix_deepembed_rosa_bf16,)
    if partial or mode == "rosa":
        calls += (torch.compile(pretrain_cmix_deepembed_rosa_bf16, fullgraph=True),)
    for call in calls:
        actual = call(routed, **inputs)
        if mode == "identity":
            assert actual.data_ptr() != routed.data_ptr()
        assert torch.equal(actual, expected)
        for got, want in zip(torch.autograd.grad(actual, leaves, dy), expected_grads, strict=True):
            assert torch.equal(got, want)


@pytest.mark.parametrize("stream", [torch.bfloat16, torch.float32])
def test_routed_lora_epilogue_preserves_sub_ulp_updates(stream):
    from flashrwkv2 import infer_cmix_deepembed_rosa_forward_varlen, pretrain_cmix_deepembed_rosa_bf16

    torch.manual_seed(11)
    shape = (6, 64)
    routed = (_binary_grid(shape).float() + 2**-13).requires_grad_()
    inputs = _epilogue_inputs(shape, "all", torch.int32, True)
    inputs["residual"] = inputs["residual"].to(stream).detach().requires_grad_()
    leaves = [routed, *(t for t in inputs.values() if t.requires_grad)]
    expected = _epilogue_reference(routed, **inputs)
    assert not torch.equal(expected, _epilogue_reference(routed.bfloat16(), **inputs))
    actual = pretrain_cmix_deepembed_rosa_bf16(routed, **inputs)
    assert torch.equal(actual, expected)
    assert torch.equal(infer_cmix_deepembed_rosa_forward_varlen(routed, **inputs), expected)
    dy = torch.randn(shape, device="cuda", dtype=stream)
    for got, want in zip(torch.autograd.grad(actual, leaves, dy), torch.autograd.grad(expected, leaves, dy), strict=True):
        assert torch.equal(got, want)


@pytest.mark.parametrize("experts, rows", [(224, 4), (8, 256), (224, 257), (257, 4)])
def test_cmix_grouped_nvfp4_decode_layout(experts, rows):
    from flashrwkv2 import cmix_grouped_nvfp4_layout

    ids = torch.randint(experts, (rows,), device="cuda", dtype=torch.int32)
    ids[: min(rows, 17)] = 0
    padded, indices, scales, slots, groups = cmix_grouped_nvfp4_layout(ids, experts)
    assert padded[0] == 0
    assert torch.equal(padded.diff(), (ids.bincount(minlength=experts) + 15) // 16 * 16)
    assert torch.equal(slots[indices.long()], torch.arange(rows, device="cuda"))
    assert torch.equal(groups[indices.long() // 16], ids)
    assert torch.equal(scales, (padded[ids] + 127 * ids) // 128 * 128 + indices - padded[ids])


def test_cmix_grouped_nvfp4_ragged_layout():
    from flashrwkv2 import cmix_grouped_nvfp4_layout
    from flashrwkv2 import cmix_routed_lora_expand
    from flashrwkv2.cmix.tilelang import _unpack_nvfp4_rows

    counts = [0, 1, 31, 0, 128, 5, 0, 127]
    ids = torch.tensor([i for i, n in enumerate(counts) for _ in range(n)], device="cuda")
    ptr = torch.tensor([0, *counts], device="cuda").cumsum(0, dtype=torch.int32)
    order = torch.randperm(ids.numel(), device="cuda")
    padded, rows, scales, slots, groups = cmix_grouped_nvfp4_layout(ids, ptr, order)
    block = 16
    assert torch.equal(slots[rows.long()].long(), torch.arange(ids.numel(), device="cuda"))
    offset = 0
    for i, n in enumerate(counts):
        assert padded[i] == offset
        selected = order[ids == i]
        local = torch.arange(n, device="cuda")
        assert torch.equal(rows[selected], offset + local)
        assert torch.equal(scales[selected], (offset + 127 * i) // 128 * 128 + local)
        assert (groups[rows[selected] // block] == i).all()
        offset += (n + block - 1) // block * block
    assert padded[-1] == offset

    up = torch.randn((ids.numel(), 128), device="cuda")
    h = torch.ones((ids.numel(), 1), device="cuda")
    # Include increases below an FP32 ULP and crossings in both directions.
    up[:, :3] = torch.tensor([1.0, -0.25, 0.25], device="cuda")
    b = torch.full((len(counts), 128, 1), 2**-15, device="cuda")
    b[:, :3, 0] = torch.tensor([2**-26, 0.5, -0.5], device="cuda")
    update = b[0, :, 0]
    base = up.relu().square()
    delta = ((up.double() + update).relu().square() - up.double().relu().square()).float()
    act, parts = cmix_routed_lora_expand(
        h, b, up, slots, groups, padded[-1:], block_size=16, scaling=1.0, relu_squared=True, split_output=True
    )
    assert torch.equal(act, (up + update).relu().square())
    frozen, split, rescale = parts
    assert torch.equal(frozen, base)
    scaled = delta / rescale[:, None]
    assert torch.equal(split[0], scaled.half())
    assert torch.equal(split[1], (scaled - scaled.half()).half())
    frozen = frozen.bfloat16()
    buf = torch.empty((slots.numel(), 128), device="cuda", dtype=torch.bfloat16)
    buf[rows.long()] = frozen
    scale = torch.randn(ids.numel(), device="cuda")
    actual = _unpack_nvfp4_rows(128, 1, "float32", False)(buf, scale, rows, up[:0])
    for dtype in (torch.float32, torch.bfloat16):
        adapter = torch.randn_like(up)
        unpack = _unpack_nvfp4_rows(128, 1, str(dtype).split(".")[-1], True)
        assert torch.equal(unpack(buf, scale, rows, adapter), (actual + adapter).to(dtype))
    assert torch.equal(actual, frozen.float() * scale[:, None])
    # Packed prefill normalizes the change before scatter. Direct decode
    # must produce the same payload in the original slot order.
    kwargs = dict(block_size=16, scaling=1.0, relu_squared=True, split_output=True)
    reference, (base, split, scales) = cmix_routed_lora_expand(
        h, b, actual, slots, groups, padded[-1:], **kwargs
    )
    value, packed = cmix_routed_lora_expand(
        h, b, buf, slots, groups, padded[-1:], token_scale=scale, **kwargs
    )
    assert torch.equal(value, reference)
    assert torch.equal(packed[0], base.bfloat16())
    assert torch.equal(packed[1], split)
    assert torch.equal(packed[2], scales)


@pytest.mark.parametrize("rank,k", [(0, 128), (8, 128), (17, 128), (16, 1024), (17, 1024)])
def test_cmix_grouped_lora_down(rank, k, monkeypatch):
    from flashrwkv2 import cmix_grouped_lora_down, cmix_grouped_nvfp4_layout, cmix_grouped_nvfp4_mm

    if torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("Requires SM12x block-scaled MMA")
    pytest.importorskip("flashinfer")
    monkeypatch.setattr(torch.backends.cuda.matmul, "fp32_precision", "ieee")
    torch.manual_seed(1229)
    e, n = 5, 256
    ids = torch.tensor([0, 1, 3, 4, 1, 0] + [3] * 17, device="cuda", dtype=torch.int32)
    codes = torch.randint(16, (e, n, k), device="cuda", dtype=torch.uint8)
    w = codes[..., ::2] | (codes[..., 1::2] << 4)
    scales = torch.rand(e, n, k // 16, device="cuda").to(torch.float8_e4m3fn)
    swizzled = scales.view(e, -1, 4, 32, k // 64, 4).permute(0, 1, 4, 3, 2, 5)
    alpha = torch.rand(e, device="cuda") / k**0.5
    packed = w, swizzled.contiguous().view(torch.uint8).view(e, n, -1), alpha
    layout = cmix_grouped_nvfp4_layout(ids, e)
    up = torch.randn(ids.numel(), k, device="cuda")
    base = up.relu().square()
    x = (up + 1e-5 * torch.randn_like(up)).relu().square()
    h = torch.randn(ids.numel(), rank, device="cuda") * 1e-5 if rank else None
    b = torch.randn(e, n, rank, device="cuda") * 0.1 if rank else None
    frozen = cmix_grouped_nvfp4_mm(base, packed, *layout)
    # A residual below a BF16 ULP must survive cancellation in the up-projection dX.
    adapter = 2**-12 - frozen
    dx = cmix_grouped_nvfp4_mm(base, packed, *layout, out_dtype=torch.bfloat16, adapter=adapter)
    assert torch.equal(dx, (frozen + adapter).bfloat16())
    assert not torch.equal(dx, frozen.bfloat16() + adapter.bfloat16())
    # Compare sparse batches and direct decode against the packed GEMM.
    dense_ids = ids.repeat(4)
    dense = cmix_grouped_nvfp4_mm(base.repeat(4, 1), packed, *cmix_grouped_nvfp4_layout(dense_ids, e))
    assert torch.equal(frozen, dense[: ids.numel()])
    if k == 1024:
        # Cross both dispatch thresholds with different experts and rank rows per token.
        def check_batches(fanout):
            batches = (16, 17, 16 * e, 16 * e + 1) if fanout == 1 else (4, 5, 4 * e, 4 * e + 1)
            inputs = torch.randn(batches[-1], k, device="cuda", dtype=torch.bfloat16)
            routed = torch.arange(len(inputs) * fanout, device="cuda", dtype=torch.int32) % e
            factors = torch.randn(len(routed), rank, device="cuda") * 1e-5

            def project(batch, weight=b, h=factors):
                size = batch * fanout
                return cmix_grouped_nvfp4_mm(
                    inputs[:batch], packed, *cmix_grouped_nvfp4_layout(routed[:size], e),
                    top_k=fanout, up_lora=(h[:size], weight, 0.37),
                )

            y_ref, parts_ref = project(batches[-1])
            for batch in batches[:-1]:
                y, parts = project(batch)
                size = batch * fanout
                assert torch.equal(y, y_ref[:size])
                assert torch.equal(parts[0].bfloat16(), parts_ref[0][:size])
                assert torch.equal(parts[1], parts_ref[1][:, :size])
                assert torch.equal(parts[2], parts_ref[2][:size])
            from flashrwkv2 import cmix_routed_lora_h

            batch = batches[1]
            padded, _, _, slots, groups = cmix_grouped_nvfp4_layout(routed[: batch * fanout], e)
            empty_h = cmix_routed_lora_h(
                inputs[:batch], factors.new_empty((e, 0, k)), slots, groups, padded[-1:], block_size=16, top_k=fanout
            )
            assert empty_h.shape == (batch * fanout, 0)
            empty, _ = project(batch, b[..., :0], empty_h)
            zeros, _ = project(batch, torch.zeros_like(b))
            assert torch.equal(empty, zeros)

        check_batches(1)
        check_batches(4)
    small = cmix_grouped_nvfp4_layout(ids[:4], e)
    direct = cmix_grouped_nvfp4_mm(base[:4], packed, *small)
    assert torch.equal(direct, frozen[:4])
    delta = x - base
    from flashrwkv2.cmix.tilelang import _split_lora_change

    parts = base, *_split_lora_change(k)(delta)
    routing = layout[3], layout[4], layout[0][-1:]
    actual = cmix_grouped_lora_down(parts, packed, *routing, 16, h, b, 0.37)
    parts[1].zero_()
    assert torch.equal(cmix_grouped_lora_down(parts, packed, *routing, 16, None, None, 1.0), frozen)
    values = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device="cuda")
    decoded = torch.cat((values, -values))[codes.long()] * scales.float().repeat_interleave(16, -1)
    expected = torch.empty_like(frozen)
    for i in range(e):
        rows = ids == i
        expected[rows] = (x[rows] - base[rows]) @ decoded[i].T * alpha[i]
        if rank:
            expected[rows] += h[rows] @ b[i].float().T * 0.37
    torch.testing.assert_close(actual, frozen + expected, rtol=2e-7, atol=5e-9)
    assert torch.nn.functional.cosine_similarity((actual - frozen).flatten(), expected.flatten(), dim=0) > 0.99999


def test_cmix_grouped_lora_down_fp8_change():
    from flashrwkv2 import cmix_grouped_lora_down, cmix_grouped_nvfp4_layout

    ids = torch.tensor([1, 0, 1, 3], device="cuda", dtype=torch.int32)
    padded, _, _, slots, groups = cmix_grouped_nvfp4_layout(ids, 4)
    weights = torch.eye(128, device="cuda").expand(4, -1, -1).contiguous().to(torch.float8_e4m3fn)
    packed = weights, None, torch.ones(4, device="cuda")
    scale = torch.tensor([0, 2**-70, 2**-10, 2**18], device="cuda")
    delta = torch.linspace(-1, 1, 128, device="cuda") * scale[:, None]
    from flashrwkv2.cmix.tilelang import _split_lora_change

    parts = torch.zeros_like(delta), *_split_lora_change(128)(delta)
    actual = cmix_grouped_lora_down(parts, packed, slots, groups, padded[-1:], 16, None, None, 1.0)
    torch.testing.assert_close(actual, delta, rtol=3e-7, atol=0)


@pytest.mark.parametrize("nvfp4", [False, True])
def test_cmix_grouped_lora_down_accumulates_sub_ulp_tiles(nvfp4):
    from flashrwkv2 import cmix_grouped_lora_down, cmix_grouped_nvfp4_layout
    from flashrwkv2.cmix.tilelang import _split_lora_change

    if nvfp4:
        if torch.cuda.get_device_capability()[0] != 12:
            pytest.skip("Requires SM12x block-scaled MMA")
        pytest.importorskip("flashinfer")
    k, n = 512, 128
    ids = torch.zeros(2, dtype=torch.int32, device="cuda")
    padded, _, _, slots, groups = cmix_grouped_nvfp4_layout(ids, 1)
    # Each K=128 tile after the first contributes exactly one FP32 ULP.
    # Adding the eight smaller products separately to 1 loses all of them.
    change = torch.zeros(2, k, device="cuda")
    change[:, 0] = 1
    change[:, 128::16] = 2**-26
    change[1].neg_()
    if nvfp4:
        weight = torch.full((1, n, k // 2), 0x22, device="cuda", dtype=torch.uint8)
        scales = torch.ones(1, n, k // 16, device="cuda").to(torch.float8_e4m3fn).view(torch.uint8)
    else:
        weight = torch.ones(1, n, k, device="cuda").to(torch.float8_e4m3fn)
        scales = None
    packed = weight, scales, torch.ones(1, device="cuda")
    parts = torch.zeros_like(change), *_split_lora_change(k)(change)
    actual = cmix_grouped_lora_down(parts, packed, slots, groups, padded[-1:], 16, None, None, 1.0)
    expected = change.double().sum(1, keepdim=True).float()
    assert torch.equal(actual, expected.expand_as(actual))


@pytest.mark.parametrize("channels", [127, 128])
def test_cmix_routed_lora_h_preserves_factor_tail(channels):
    from flashrwkv2 import cmix_grouped_nvfp4_layout, cmix_routed_lora_expand, cmix_routed_lora_h

    ids = torch.tensor([1, 3, 0, 2, 1, 0], device="cuda", dtype=torch.int32)
    padded, _, _, slots, groups = cmix_grouped_nvfp4_layout(ids, 4)
    routing = slots, groups, padded[-1:]
    x = torch.zeros((3, channels), device="cuda", dtype=torch.bfloat16)
    x[:, 0], x[:, -1] = 1, -1
    a = torch.ones((4, 5, channels), device="cuda")
    a[:, :, 0] += 2**-12
    h = cmix_routed_lora_h(x, a, *routing, block_size=16, top_k=2)
    assert torch.equal(h, torch.full_like(h, 2**-12))
    base = torch.randn_like(h)
    y = cmix_routed_lora_expand(None, None, base, *routing, block_size=16, scaling=1.0, relu_squared=False)
    assert torch.equal(y, base)


def test_routed_lora_fp32_stream_layer_norm():
    from flashrwkv2 import infer_embedding_ln0_forward_varlen, infer_post_norm_output_forward_varlen

    x = (_binary_grid((17, 128)).float() + torch.randn(17, 128, device="cuda") * 0.001).requires_grad_()
    weight, bias = _binary_grid((128,)), _binary_grid((128,))
    actual = infer_embedding_ln0_forward_varlen(x, weight, bias)
    expected = torch.nn.functional.layer_norm(x, (128,), weight.float(), bias.float())
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual, infer_post_norm_output_forward_varlen(x, torch.zeros_like(x), weight, bias))
    torch.testing.assert_close(actual.float(), expected, rtol=0.004, atol=1e-5)
    dy = _binary_grid(x.shape)
    dx = torch.autograd.grad(actual, x, dy)[0]
    torch.testing.assert_close(dx, torch.autograd.grad(expected, x, dy)[0], rtol=1e-4, atol=1e-5)


def test_pretrain_cmix_deepembed_rosa_checks_optional_groups_and_shapes():
    shape = (2, 3, 64)
    routed = _binary_grid(shape)
    inputs = _epilogue_inputs(shape, "all", torch.int32, False)
    for missing in ("input_ids", "s2", "rosa_proj"):
        with pytest.raises(ValueError):
            pretrain_cmix_deepembed_rosa_bf16(
                routed, **{name: value for name, value in inputs.items() if name != missing},
            )
    for name in ("input_ids", "rosa_tokens"):
        with pytest.raises(ValueError):
            pretrain_cmix_deepembed_rosa_bf16(routed, **{**inputs, name: inputs[name].flatten()})


def test_pretrain_cmix_rosa_does_not_save_moe_outputs():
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
    eager = pretrain_cmix_deepembed_rosa_bf16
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


def test_pretrain_cmix_deepembed_rosa_saves_only_low_rank_activations():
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
    fused_saved, fused_peak = measure(lambda: pretrain_cmix_deepembed_rosa_bf16(routed, **inputs))
    assert fused_saved <= 2 * n * rank * routed.element_size() < eager_saved
    assert fused_peak < eager_peak


@pytest.mark.cuda_graph
@pytest.mark.parametrize(
    ("channels", "experts", "top_k", "quantize", "normalize"),
    ((4096, 224, 4, True, True), (256, 360, 6, False, False), (256, 60, 6, True, False)),
)
def test_cmix_moe_prep_reference_and_packed_decode_parity(channels, experts, top_k, quantize, normalize):
    from flashrwkv2 import infer_cmix_postnorm_tokenshift_forward_varlen, pretrain_cmix_router_bf16

    torch.manual_seed(20261129 + experts)
    rows = 6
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
        return infer_cmix_postnorm_tokenshift_forward_varlen(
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
        expected_fp8, exact_scale = _fp8_quant_reference(flat)
        assert flat_fp8.dtype == torch.float8_e4m3fn
        assert flat_scale.dtype == torch.float32
        torch.testing.assert_close(flat_scale, exact_scale, atol=0, rtol=0)
        assert torch.equal(flat_fp8.view(torch.uint8), expected_fp8.view(torch.uint8))
    else:
        assert flat_fp8 is None and flat_scale is None

    decode = initial.clone()
    one = cu.new_tensor([0, 1])
    for row, sequence in enumerate((0, 0, 1, 2, 2, 2)):
        decoded = infer_cmix_postnorm_tokenshift_forward_varlen(
            x[row:row + 1], res[row:row + 1], weight, bias, x_k, router, top_k,
            shift_state_pool=decode, cu_seqlens=one, state_indices=slots[sequence:sequence + 1],
            e_score_correction_bias=correction, routed_scaling_factor=scaling, norm_topk_prob=normalize,
            max_seqlen=1, quantize_fp8=quantize,
        )
        for packed, step in zip((summed, normed, flat, weights, indices), decoded[:5], strict=True):
            assert torch.equal(packed[row:row + 1], step)
        if quantize:
            assert torch.equal(flat_fp8[row:row + 1].view(torch.uint8), decoded[5].view(torch.uint8))
            assert torch.equal(flat_scale[row:row + 1], decoded[6])
    assert torch.equal(decode, state)
    assert torch.equal(state[slots.long()], normed[[1, 2, 5]])
    assert torch.equal(state[[0, 2]], initial[[0, 2]])

    if experts == 224:
        packed = torch.cat((flat, _bf16((1025 - rows, channels))))
        routed = pretrain_cmix_router_bf16(packed, router, correction, top_k, scaling, normalize)
        assert torch.equal(routed[1][:rows], weights)
        assert torch.equal(routed[2][:rows], indices)
        for n in (1, 32, 33, 577, 1024):
            result = pretrain_cmix_router_bf16(packed[:n], router, correction, top_k, scaling, normalize)
            for short, long in zip(result, routed, strict=True):
                assert torch.equal(short, long[:n])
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
            captured_router = pretrain_cmix_router_bf16(packed, router, correction, top_k, scaling, normalize)
        state.copy_(initial)
        graph.replay()
        assert torch.equal(state, final_state)
        for actual, expected in zip(captured[:5], (summed, normed, flat, weights, indices), strict=True):
            assert torch.equal(actual, expected)
        assert torch.equal(captured[5].view(torch.uint8), flat_fp8.view(torch.uint8))
        assert torch.equal(captured[6], flat_scale)
        for actual, expected in zip(captured_router, routed, strict=True):
            assert torch.equal(actual, expected)


@pytest.mark.cuda_graph
@pytest.mark.parametrize(
    ("block_size", "top_k", "rank", "nvfp4_shape"),
    (
        (16, 8, 16, None), (32, 1, 16, None), (64, 8, 8, None), (128, 1, 32, None), (32, 8, 64, None),
        pytest.param(16, 4, 16, (53, 4096, 512), id="nvfp4-up"),
        pytest.param(32, 1, 16, (53, 512, 4096), id="nvfp4-down"),
        pytest.param(16, 4, 17, (4, 192, 192), id="nvfp4-offset", marks=pytest.mark.memcheck),
        pytest.param(16, 4, 17, (33, 192, 192), id="nvfp4-wide-offset"),
    ),
)
@pytest.mark.parametrize("fp32_output", [False, True])
def test_infer_cmix_routed_lora(block_size, top_k, rank, nvfp4_shape, fp32_output):
    from flashrwkv2 import infer_cmix_routed_lora_bf16, infer_cmix_routed_lora_nvfp4

    torch.manual_seed(20261229 + rank)
    experts, scaling = top_k + 2, 0.37
    up = top_k > 1
    rows, k, n = nvfp4_shape or ((53, 2560, 768) if up else (53, 768, 2560))
    x = _leaf((rows, k), 0.5)
    out_dtype = torch.float32 if fp32_output else torch.bfloat16
    x_low = _bf16((rows, k), 0.001) if nvfp4_shape and not up and fp32_output else None
    a, b = _bf16((experts, rank, k), 0.05), _bf16((experts, n, rank), 0.2)
    slots = rows * top_k
    if nvfp4_shape:
        codes = torch.randint(16, (experts, n, k), device="cuda", dtype=torch.uint8)
        weight = codes[..., ::2] | (codes[..., 1::2] << 4)
        scales = torch.rand(experts, n, k // 16, device="cuda").to(torch.float8_e4m3fn)
        padded = torch.nn.functional.pad(scales, (0, 0, 0, -n % 128))
        swizzled = padded.view(experts, -1, 4, 32, k // 64, 4).permute(0, 1, 4, 3, 2, 5)
        swizzled = swizzled.reshape(experts, -1, k // 64, 32, 16)
        global_scale = torch.rand(experts, device="cuda") / k**0.5
        values = torch.tensor([0., 0.5, 1., 1.5, 2., 3., 4., 6.], device="cuda")
        lut = torch.cat((values, -values))
    else:
        base = torch.randn(slots, n, device="cuda")
    if rank in (8, 17):
        # Contiguous views may start inside a vector load.
        x = torch.nn.functional.pad(x.flatten(), (1, 0))[1:].view_as(x)
        a = torch.nn.functional.pad(a.flatten(), (2, 0))[2:].view_as(a)
        b = torch.nn.functional.pad(b.flatten(), (4, 0))[4:].view_as(b)
        if nvfp4_shape:
            weight = torch.nn.functional.pad(weight.flatten(), (1, 0))[1:].view_as(weight)
        else:
            base[0, 0] = torch.nan
    capacity = slots + experts * (block_size - 1)
    sorted_slots = torch.full((capacity,), slots, device="cuda", dtype=torch.int32)
    block_expert = sorted_slots.new_full(((capacity + block_size - 1) // block_size,), -1)
    num_post_pad = sorted_slots.new_empty(1)

    def mma(inputs, weight):
        # Keep cuBLASLt on dense MMA tiles. Skinny GEMMs can reduce K
        # in parallel within a CTA even when split-K is disabled.
        m, k = inputs.shape
        n = weight.shape[0]
        left = torch.nn.functional.pad(inputs, (0, -k % 16, 0, -m % 512))
        right = torch.nn.functional.pad(weight, (0, -k % 16, 0, -n % 512))
        return torch.mm(left, right.t(), out_dtype=torch.float32)[:m, :n]

    @torch.no_grad()
    def route_and_reference(active):
        # Slot s selects expert s % active. Leave the unused capacity stale on replay.
        expected = x.new_empty((slots, n), dtype=out_dtype)
        offset = 0
        for expert in range(active):
            ids = torch.arange(expert, slots, active, device="cuda")
            end = offset + len(ids)
            padded = (end + block_size - 1) // block_size * block_size
            sorted_slots[offset:end] = ids
            sorted_slots[end:padded] = slots
            block_expert[offset // block_size:padded // block_size] = expert
            offset = padded
            h = mma(x[ids // top_k], a[expert]).bfloat16()
            delta = mma(h, b[expert]) * scaling
            if nvfp4_shape:
                decoded = lut[codes[expert].long()] * scales[expert].float().repeat_interleave(16, dim=1)
                projection = mma(x[ids // top_k], decoded.bfloat16())
                if x_low is not None:
                    projection += mma(x_low[ids // top_k], decoded.bfloat16())
                projection *= global_scale[expert]
            else:
                projection = base[ids]
            y = (projection + delta).to(out_dtype)
            expected[ids] = y.float().relu().square().to(out_dtype) if up else y
        num_post_pad.fill_(offset)
        return expected

    def run():
        args = a, b, sorted_slots, block_expert, num_post_pad
        kwargs = dict(block_size=block_size, top_k=top_k, scaling=scaling, relu_squared=up, fp32_output=fp32_output)
        if nvfp4_shape:
            return infer_cmix_routed_lora_nvfp4(x, weight, swizzled, global_scale, *args, x_low=x_low, **kwargs)
        return infer_cmix_routed_lora_bf16(x, base, *args, **kwargs)

    matmul = torch.backends.cuda.matmul
    backend = torch.backends.cuda.preferred_blas_library()
    previous = (
        matmul.allow_bf16_reduced_precision_reduction,
        matmul.allow_bf16_reduced_precision_reduction_split_k,
    )
    try:
        torch.backends.cuda.preferred_blas_library("cublaslt")
        matmul.allow_bf16_reduced_precision_reduction = (False, False)
        expected = route_and_reference(experts)
        actual = run()
        if up and nvfp4_shape and fp32_output:
            high, low = infer_cmix_routed_lora_nvfp4(
                x, weight, swizzled, global_scale, a, b, sorted_slots, block_expert, num_post_pad,
                block_size=block_size, top_k=top_k, scaling=scaling, relu_squared=True, split_output=True,
            )
            assert torch.equal(high, expected.bfloat16())
            assert torch.equal(low, (expected - high).bfloat16())
        assert actual.dtype == out_dtype and not actual.requires_grad
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run()
        expected = route_and_reference(top_k)
        graph.replay()
        assert torch.equal(captured.view(torch.int16), expected.view(torch.int16))
    finally:
        matmul.allow_bf16_reduced_precision_reduction = previous
        torch.backends.cuda.preferred_blas_library(backend)


@pytest.mark.parametrize(("normalize", "loss"), ((True, "weights"), (False, "both"), (True, "logits")))
def test_pretrain_cmix_router_fp32_and_vjp(monkeypatch, normalize, loss):
    from flashrwkv2.cmix import pretrain_cmix_router_bf16

    torch.manual_seed(20261229)
    rows, channels, experts, top_k = 37, 65, 28, 4
    flat = _bf16((rows, channels))
    flat[0].zero_()  # Ties at the cutoff must select the lowest expert IDs.
    flat.requires_grad_()
    weight = (torch.randn(experts, channels, device="cuda") * 0.03).requires_grad_()
    bias = torch.arange(experts, device="cuda").remainder(3) * 0.1 if normalize else None
    scale = 1.7
    monkeypatch.setattr(torch.backends.cuda.matmul, "fp32_precision", "ieee")
    ref_logits = flat.float() @ weight.t()
    scores = ref_logits.sigmoid()
    corrected = scores if bias is None else scores + bias
    ref_indices = corrected.argsort(dim=1, descending=True, stable=True)[:, :top_k]
    ref_weights = scores.gather(1, ref_indices)
    if normalize:
        ref_weights = ref_weights / (ref_weights.sum(dim=1, keepdim=True) + 1e-20)
    ref_weights = ref_weights * scale
    used = {"weights": slice(1, 2), "logits": slice(1), "both": slice(2)}[loss]
    outputs = (ref_logits, ref_weights)[used]
    upstream = tuple(torch.randn_like(output) for output in outputs)
    expected = torch.autograd.grad(outputs, (flat, weight), upstream)

    monkeypatch.setattr(torch.backends.cuda.matmul, "fp32_precision", "tf32")
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        logits, weights, indices = pretrain_cmix_router_bf16(flat, weight, bias, top_k, scale, normalize)
    assert logits.dtype == weights.dtype == torch.float32 and indices.dtype == torch.int64
    assert torch.equal(indices, ref_indices)
    torch.testing.assert_close(logits, ref_logits, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(weights, ref_weights, atol=2e-6, rtol=2e-6)
    dx, dw = torch.autograd.grad((logits, weights)[used], (flat, weight), upstream)
    assert_relative_rmse(dx, expected[0], tolerance=0.001)
    torch.testing.assert_close(dw, expected[1], atol=2e-6, rtol=2e-6)

    compiled = torch.compile(pretrain_cmix_router_bf16, fullgraph=True)
    x = flat.detach() if loss == "logits" else flat
    w = weight.detach() if loss == "weights" else weight
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        result = compiled(x, w, bias, top_k, scale, normalize)
    for got, want in zip(result, (logits, weights, indices), strict=True):
        assert torch.equal(got, want)
    leaves = tuple(t for t in (x, w) if t.requires_grad)
    eager_grads = tuple(g for t, g in ((x, dx), (w, dw)) if t.requires_grad)
    for got, want in zip(torch.autograd.grad(result[used], leaves, upstream), eager_grads, strict=True):
        assert torch.equal(got, want)


def test_cmix_moe_prep_rejects_invalid_inputs_before_state_write():
    from flashrwkv2 import infer_cmix_postnorm_tokenshift_forward_varlen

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
        return infer_cmix_postnorm_tokenshift_forward_varlen(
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
    from flashrwkv2 import infer_cmix_postnorm_tokenshift_forward_varlen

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
        result = infer_cmix_postnorm_tokenshift_forward_varlen(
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
    from flashrwkv2 import infer_cmix_postnorm_tokenshift_forward_varlen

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
        return infer_cmix_postnorm_tokenshift_forward_varlen(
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
    assert torch.equal(weights, expected_weights)
    expected_fp8, expected_scale = _fp8_quant_reference(flat)
    assert torch.equal(scale, expected_scale)
    assert torch.equal(quantized.view(torch.uint8), expected_fp8.view(torch.uint8))


def test_cmix_moe_prefill_preserves_fp32_router_rank_under_tf32(monkeypatch):
    from flashrwkv2 import infer_cmix_postnorm_tokenshift_forward_varlen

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

    monkeypatch.setattr(torch.backends.cuda.matmul, "fp32_precision", "tf32")
    _, _, flat, weights, indices, _, _ = infer_cmix_postnorm_tokenshift_forward_varlen(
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
    ((1, False, False, True, False), (577, True, True, True, True),
     (37, True, False, False, True), (64, False, True, False, False)),
)
def test_cmix_deepembed_rosa_epilogue_reference_and_graph(rows, deepembed, rosa, shared, residual):
    from flashrwkv2 import infer_cmix_deepembed_rosa_forward_varlen

    torch.manual_seed(20261202 + rows)
    channels = 4096 if deepembed and rosa else 128
    rank, rosa_dim, vocab = 16, 128, 257
    routed = _bf16((rows, channels), 0.2)
    shared_out = _bf16((rows, channels), 0.2) if shared else None
    res = _bf16((rows, channels), 0.2) if residual else None
    expected = routed if shared_out is None else (routed.float() + shared_out.float()).bfloat16()
    activations, parameters = {}, {}
    if deepembed:
        normed = _bf16((rows, channels))
        ids = torch.arange(rows, device="cuda", dtype=torch.int32 if rosa else torch.int64) % vocab
        emb = _bf16((vocab, rank, rank) if rosa else (vocab, rank * rank), 0.1)
        s1, s2 = _bf16((channels, rank), 0.1), _bf16((rank, channels), 0.1)
        s0 = _bf16((channels,), 0.1) + 1
        activations.update(normed=normed, input_ids=ids)
        parameters.update(s_emb=emb, s1=s1, s2=s2, s0=s0)
        p = (normed.float() @ s1.float()).bfloat16()
        ss = torch.bmm(p[:, None, :].float(), emb[ids.long()].reshape(rows, rank, rank).float()).squeeze(1).bfloat16()
        scale = ((ss.float() @ s2.float()).bfloat16().float() + s0.float()).bfloat16()
        expected = (expected.float() * scale.float()).bfloat16()
    if rosa:
        tokens = torch.arange(rows, device="cuda", dtype=torch.int64 if deepembed else torch.int32) % vocab
        tokens[1::2] = -(2**31)
        if not deepembed:
            tokens.fill_(-1)
        rosa_emb = _bf16((vocab, rosa_dim), 0.2)
        rosa_proj = _bf16((channels, rosa_dim), 0.1)
        activations.update(rosa_tokens=tokens)
        parameters.update(rosa_emb=rosa_emb, rosa_proj=rosa_proj)
        projected = (rosa_emb[tokens.clamp_min(0).long()].float() @ rosa_proj.float().t()).bfloat16()
        expected = (expected.float() + projected.masked_fill(tokens[:, None] < 0, 0).float()).bfloat16()
    if res is not None:
        expected = (expected.float() + res.float()).bfloat16()
        activations.update(residual=res)
    if shared_out is not None:
        activations.update(shared_out=shared_out)

    def run(start=0, stop=rows):
        return infer_cmix_deepembed_rosa_forward_varlen(
            routed[start:stop], **{name: tensor[start:stop] for name, tensor in activations.items()}, **parameters,
        )

    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=rows > 32):
        actual = run()
    assert actual.dtype == torch.bfloat16 and actual.shape == routed.shape
    assert_relative_rmse(actual, expected, tolerance=0.005)
    training = pretrain_cmix_deepembed_rosa_bf16(routed, **activations, **parameters)
    assert torch.equal(training, actual)
    if deepembed and rosa:
        decoded = torch.cat([run(i, i + 32) for i in range(0, rows, 32)])
        assert torch.equal(decoded, training)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run(0, 1)
        graph.replay()
        assert torch.equal(training[:1], captured)
        tokens[0] = -1
        graph.replay()
        assert torch.equal(pretrain_cmix_deepembed_rosa_bf16(routed, **activations, **parameters)[:1], captured)
    if rosa and not deepembed:
        assert torch.equal(actual, routed)
    if rows == 1:
        copy = infer_cmix_deepembed_rosa_forward_varlen(routed)
        assert torch.equal(copy, routed) and copy.data_ptr() != routed.data_ptr()


def test_cmix_decode_reads_offset_embeddings_without_copying_tables():
    from flashrwkv2 import infer_cmix_deepembed_rosa_forward_varlen

    torch.manual_seed(1205)
    channels, rank, dim, vocab = 4096, 16, 128, 65536
    routed = _bf16((1, channels))
    ids = torch.tensor([vocab - 1], device="cuda", dtype=torch.int64)
    inputs = dict(
        normed=_bf16(routed.shape), input_ids=ids, s1=_bf16((channels, rank), 0.02),
        s2=_bf16((rank, channels), 0.02), s0=_bf16((channels,)),
        rosa_tokens=ids, rosa_proj=_bf16((channels, dim), 0.02),
    )
    # A two-element BF16 offset satisfies the public four-byte alignment requirement.
    tables = {
        name: _bf16((vocab * width + 2,), 0.2)[2:].view(vocab, width)
        for name, width in (("s_emb", rank * rank), ("rosa_emb", dim))
    }
    aligned = {name: table.clone() for name, table in tables.items()}
    expected = infer_cmix_deepembed_rosa_forward_varlen(routed, **inputs, **aligned)
    infer_cmix_deepembed_rosa_forward_varlen(routed, **inputs, **tables)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    result = infer_cmix_deepembed_rosa_forward_varlen(routed, **inputs, **tables)
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() - baseline < min(table.nbytes for table in tables.values())
    assert torch.equal(result, expected)


def _rosa_suffix_automaton(ids):
    # Build the automaton offline, then replay prefix endpoints in time order.
    # Each suffix-link ancestor remembers its most recent earlier endpoint.
    edges, depth, links, prefixes = [{}], [0], [-1], []
    for token in ids:
        parent = prefixes[-1] if prefixes else 0
        node = len(edges)
        prefixes.append(node)
        edges.append({})
        depth.append(depth[parent] + 1)
        links.append(0)
        while parent >= 0 and token not in edges[parent]:
            edges[parent][token] = node
            parent = links[parent]
        if parent < 0:
            continue
        target = edges[parent][token]
        if depth[target] == depth[parent] + 1:
            links[node] = target
            continue
        split = len(edges)
        edges.append(dict(edges[target]))
        depth.append(depth[parent] + 1)
        links.append(links[target])
        links[target] = links[node] = split
        while parent >= 0 and edges[parent].get(token) == target:
            edges[parent][token] = split
            parent = links[parent]

    last = [-1] * len(edges)
    output = []
    for p, node in enumerate(prefixes):
        match = links[node]
        while match > 0 and last[match] < 0:
            match = links[match]
        output.append(ids[last[match] + 1] if match > 0 else -1)
        while node > 0:
            last[node] = p
            node = links[node]
    return output


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_cmix_rosa_pretrain_and_long_history_match_suffix_automaton(dtype):
    from flashrwkv2 import infer_cmix_rosa_forward_varlen, prepare_cmix_rosa_state, pretrain_cmix_rosa_forward

    period = [5, 1, 5, 1, 2, 5, 1, 5, 1, 3, 3, 5, 1]
    examples = [
        (period * 631)[:8193],
        [4] * 8193,
        [7, 9, 7, 9, 8, 7, 9, 7, 9, 6, 7, 9, 7, 9, 5],
        [],
        [1_234_567_890, -50, 1_234_567_890, 1_234_567_890, -50, 30],
    ]
    flat = torch.tensor(list(chain.from_iterable(examples)), device="cuda", dtype=dtype)
    cu = torch.tensor([0, *accumulate(map(len, examples))], device="cuda", dtype=torch.int32)
    expected = flat.new_tensor(list(chain.from_iterable(map(_rosa_suffix_automaton, examples))), dtype=torch.int64)
    for ids in (flat, flat.view(1, -1)):
        assert torch.equal(pretrain_cmix_rosa_forward(ids, cu_seqlens=cu), expected.view_as(ids))
    dense = flat[:2 * 8193].view(2, -1)
    assert torch.equal(pretrain_cmix_rosa_forward(dense), expected[:dense.numel()].view_as(dense))
    if dtype == torch.int64:
        big_ids = flat.new_tensor([[1 << 40, 5, 1 << 40, 5, 1 << 40]])
        assert torch.equal(pretrain_cmix_rosa_forward(big_ids), big_ids.new_tensor([[-1, -1, 5, 1 << 40, 5]]))

    state = prepare_cmix_rosa_state(2, 8193)
    slots = cu.new_tensor([1, 0])
    for start, end in ((0, 513), (513, 8190), (8190, 8193)):
        chunk = dense[:, start:end].contiguous()
        bounds = cu.new_tensor([0, end - start, chunk.numel()])
        output = infer_cmix_rosa_forward_varlen(chunk.flatten(), state=state, cu_seqlens=bounds, state_indices=slots)
        assert torch.equal(output.view_as(chunk), expected[:dense.numel()].view_as(dense)[:, start:end])
    assert torch.equal(state.tokens[slots.long()], dense)
    assert state.lengths.tolist() == [8193, 8193]


@pytest.mark.cuda_graph
@pytest.mark.parametrize("mode", ["verify", "prefix", "probe"])
def test_cmix_rosa_state_modes_and_live_graph(mode):
    from flashrwkv2 import infer_cmix_rosa_forward_varlen, prepare_cmix_rosa_state

    state = prepare_cmix_rosa_state(8, 64)
    indices = torch.tensor([0, 4, -1], device="cuda", dtype=torch.int32)
    histories = [[1, 2, 1, 1, 2, 3], [1, 1, 2, 2, 1], [2, 1, 1, 2, 1], [3, 3], [4, 4, 5], [5, 4, 4]]
    history_ids = indices.new_tensor(list(chain.from_iterable(histories)))
    history_cu = indices.new_tensor([0, *accumulate(map(len, histories))])
    history_slots = torch.arange(6, device="cuda", dtype=torch.int32)
    infer_cmix_rosa_forward_varlen(history_ids, state=state, cu_seqlens=history_cu, state_indices=history_slots)
    initial_tokens, initial_lengths = state.tokens.clone(), state.lengths.clone()
    assert state.memory_layout == dict(
        base_bytes_per_slot=65 * 4, private_bytes_per_slot=0, bytes_per_slot=65 * 4,
        fixed_workspace_nbytes=0, total_nbytes=8 * 65 * 4,
    )

    other = prepare_cmix_rosa_state(8, 64)
    other.copy_slots_(state, history_slots, history_slots)
    other.copy_slots_(other, indices.new_tensor([0, 4]), indices.new_tensor([4, 0]))
    assert other.lengths[[0, 4]].tolist() == [len(histories[4]), len(histories[0])]
    assert other.tokens[0, :len(histories[4])].tolist() == histories[4]
    assert other.tokens[4, :len(histories[0])].tolist() == histories[0]
    other.reset_slots_(history_slots)
    assert (other.lengths == 0).all()

    new = [[1, 2, 1], [4, 5, 4, 4, 5]]
    ids = indices.new_tensor(list(chain.from_iterable(new)) + [0, 0]).long()
    cu = indices.new_tensor([0, 3, 8, -99])
    spec = indices.new_tensor([[0, 1, 2], [4, -1, 5], [-99, -99, -99]])
    prev = indices.new_tensor([1, 2, -99])
    accepted = indices.new_tensor([0, 3, -99])
    active_rows, active_seqs = indices.new_tensor([8]), indices.new_tensor([2])
    options = {
        "verify": dict(spec_state_indices=spec, prev_accepted_idx=prev),
        "prefix": dict(seq_accepted_lens=accepted),
        "probe": dict(commit=False),
    }[mode]

    def launch():
        ticket = prepare_tmix_wkv7_recurrent_metadata(
            cu, indices, state_pool_size=8, token_capacity=10, sequence_capacity=3,
            max_seqlen_capacity=5, num_active_tokens=active_rows, num_active_sequences=active_seqs,
        )
        output = infer_cmix_rosa_forward_varlen(
            ids, state=state, cu_seqlens=cu, state_indices=indices, validated_metadata=ticket, **options,
        )
        if mode == "probe":
            state.advance_slots_(indices, accepted, num_active_sequences=active_seqs)
        other.copy_slots_(state, indices, indices, validated_metadata=ticket)
        return output, ticket

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        launch()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output, ticket = launch()

    if mode != "probe":
        state.tokens.copy_(initial_tokens)
        state.lengths.copy_(initial_lengths)
        other.reset_slots_(history_slots)
        if mode == "verify":
            spec[0, 2].fill_(0)  # Duplicate a destination within the first row.
        else:
            accepted[0].fill_(4)  # The first row has three tokens.
        graph.replay()
        assert ticket._status().tolist() == [1, 0, 0]
        assert (output == -1).all()
        assert torch.equal(state.tokens, initial_tokens)
        assert torch.equal(state.lengths, initial_lengths)
        assert (other.lengths == 0).all()
        spec[0, 2].fill_(2)

    for count, selectors, keep in ((2, (1, 2), (0, 3)), (1, (2, -99), (3, -99)),
                                    (2, (0, 0), (1, 5)), (0, (-99, -99), (-99, -99))):
        state.tokens.copy_(initial_tokens)
        state.lengths.copy_(initial_lengths)
        other.reset_slots_(history_slots)
        prev[:2].copy_(indices.new_tensor(selectors))
        accepted[:2].copy_(indices.new_tensor(keep))
        active_seqs.fill_(count)
        active_rows.fill_((0, 3, 8)[count])
        graph.replay()

        assert ticket._status().tolist() == [0, (0, 3, 8)[count], count]
        want = [-1] * ids.numel()
        stored = [*histories, [], []]
        for row in range(count):
            candidates = ([0, 1, 2], [4, -1, 5])[row]
            source = candidates[selectors[row] if mode == "verify" else 0]
            base = histories[source]
            length = keep[row] if mode == "prefix" else len(new[row])
            start = (0, 3)[row]
            want[start:start + length] = _rosa_suffix_automaton(base + new[row][:length])[len(base):]
            if mode == "verify" and row == 0:
                for step, dst in enumerate(candidates):
                    stored[dst] = base + new[row][:step + 1]
            else:
                stored[candidates[0]] = base + new[row][:len(new[row]) if mode == "verify" else keep[row]]
        assert output.tolist() == want
        assert state.lengths.tolist() == list(map(len, stored))
        for slot, seq in enumerate(stored):
            assert state.tokens[slot, :len(seq)].tolist() == seq
        for slot in (0, 4)[:count]:
            assert other.tokens[slot, :len(stored[slot])].tolist() == stored[slot]
            assert other.lengths[slot] == len(stored[slot])
        if mode == "probe":
            for row, slot in enumerate((0, 4)[:count]):
                history = histories[slot]
                assert state.tokens[slot, len(history):len(history) + len(new[row])].tolist() == new[row]


@pytest.mark.cuda_graph
def test_cmix_rosa_static_metadata_is_capture_safe():
    from flashrwkv2 import infer_cmix_rosa_forward_varlen, prepare_cmix_rosa_state, pretrain_cmix_rosa_forward

    ids = torch.tensor([2, 3, 2, 3, 2], device="cuda", dtype=torch.int32)
    cu, slot = ids.new_tensor([0, ids.numel()]), ids.new_zeros(1)
    state, replica = (prepare_cmix_rosa_state(1, ids.numel()) for _ in range(2))
    advance = ids.new_tensor([ids.numel()])

    def launch():
        state.reset_slots_(slot)
        result = infer_cmix_rosa_forward_varlen(ids, state=state, cu_seqlens=cu, state_indices=slot, commit=False)
        state.advance_slots_(slot, advance)
        replica.copy_slots_(state, slot, slot)
        return result, pretrain_cmix_rosa_forward(ids[None, :])

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        launch()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        inference, training = launch()

    for sequence in ((2, 3, 2, 3, 2), (1, 1, 2, 1, 1)):
        ids.copy_(ids.new_tensor(sequence))
        graph.replay()
        expected = ids.new_tensor(_rosa_suffix_automaton(sequence), dtype=torch.int64)
        assert torch.equal(inference, expected)
        assert torch.equal(training[0], expected)
        assert torch.equal(replica.tokens[0], ids)
        assert replica.lengths.tolist() == [ids.numel()]


@pytest.mark.parametrize("prepare_plan", [False, True])
@pytest.mark.parametrize("mode", ["verify", "prefix"])
def test_shared_ticket_resolves_speculation_once(monkeypatch, prepare_plan, mode):
    from flashrwkv2 import (
        infer_cmix_postnorm_tokenshift_forward_varlen,
        infer_cmix_rosa_forward_varlen,
        infer_tmix_postnorm_tokenshift_forward_varlen,
        infer_tmix_wkv7_recurrent_fp32io16_forward_varlen,
        prepare_cmix_rosa_state,
        prepare_tmix_wkv7_recurrent_fp32io16_state_from_tensor,
    )
    from flashrwkv2._internal import state as state_ops

    launches = []
    resolve = state_ops._resolve_speculative_plan

    def track(*config):
        launch = resolve(*config)

        def call(*args):
            launches.append(config)
            return launch(*args)

        return call

    monkeypatch.setattr(state_ops, "_resolve_speculative_plan", track)
    torch.manual_seed(732)
    cu = torch.tensor([0, 2], device="cuda", dtype=torch.int32)
    slots = cu.new_zeros(1)
    previous = slots.new_tensor([1])
    accepted = slots.new_tensor([1])
    kwargs = (
        dict(spec_state_indices=slots.new_tensor([[0, 1]]), prev_accepted_idx=previous)
        if mode == "verify" else dict(seq_accepted_lens=accepted)
    )
    ticket = prepare_tmix_wkv7_recurrent_metadata(
        cu, slots, total_tokens=2, state_pool_size=2, **(kwargs if prepare_plan else {}),
    )
    common = dict(cu_seqlens=cu, state_indices=slots, validated_metadata=ticket, **({} if prepare_plan else kwargs))
    x, res = (_bf16((2, 64), 0.05) for _ in range(2))
    weight, bias, mix = (_bf16((64,), 0.05) for _ in range(3))
    tmix_pool, cmix_pool = (_bf16((2, 64), 0.05) for _ in range(2))
    recurrent = prepare_tmix_wkv7_recurrent_fp32io16_state_from_tensor(
        torch.zeros((2, 1, 64, 64), dtype=torch.float32, device="cuda"),
    )
    router = _bf16((4, 64), 0.05)
    rosa = prepare_cmix_rosa_state(2, 8)

    def shift():
        return infer_tmix_postnorm_tokenshift_forward_varlen(
            x, res, weight, bias, *([mix] * 6), shift_state_pool=tmix_pool, **common,
        )

    shift()
    plan = ticket._cache[2]
    with TorchOperationRecorder() as recorder:
        infer_tmix_wkv7_recurrent_fp32io16_forward_varlen(*([x[:, None]] * 6), state=recurrent, **common)
        infer_cmix_postnorm_tokenshift_forward_varlen(
            x, res, weight, bias, mix, router, 2, shift_state_pool=cmix_pool, **common,
        )
        infer_cmix_rosa_forward_varlen(cu.new_tensor([5, 5]), state=rosa, **common)

    assert len(launches) == 1
    assert ticket._cache[2] is plan
    assert not {"aten::cat", "aten::sort", "aten::searchsorted"} & set(recorder.operations)
    if mode == "verify":
        assert plan.wkv_indices.tolist() == [[1, 2, 0, 1]]
        assert rosa.lengths.tolist() == [1, 2]
        previous.zero_()
    else:
        assert plan.wkv_indices.tolist() == [[0, 1, 0]]
        assert rosa.lengths.tolist() == [1, 0]
        accepted.fill_(2)

    shift()
    assert len(launches) == 2
    assert ticket._cache[2] is not plan
    assert ticket._cache[2].wkv_indices.tolist() == ([[0, 2, 0, 1]] if mode == "verify" else [[0, 2, 0]])


def test_cmix_rosa_eager_validation_preserves_state_and_cuda_context():
    from flashrwkv2 import infer_cmix_rosa_forward_varlen, prepare_cmix_rosa_state, pretrain_cmix_rosa_forward

    ids = torch.tensor([2, 2], device="cuda", dtype=torch.int64)
    cu = torch.tensor([0, 2], device="cuda", dtype=torch.int32)
    slot, bad_slot = cu.new_zeros(1), cu.new_tensor([2])
    state, replica = (prepare_cmix_rosa_state(1, 2) for _ in range(2))
    state.tokens.zero_()
    args = dict(state=state, cu_seqlens=cu, state_indices=slot)
    for mode in (
        dict(spec_state_indices=slot[:, None], prev_accepted_idx=slot),
        dict(prev_accepted_idx=slot),
        dict(seq_accepted_lens=slot),
    ):
        with pytest.raises(ValueError, match="commit=False cannot be combined"):
            infer_cmix_rosa_forward_varlen(ids, **args, commit=False, **mode)
    ticket = prepare_tmix_wkv7_recurrent_metadata(
        cu, slot, state_pool_size=1, total_tokens=2, seq_accepted_lens=slot,
    )
    with pytest.raises(ValueError, match="commit=False cannot be combined"):
        infer_cmix_rosa_forward_varlen(ids, **args, validated_metadata=ticket, commit=False)
    with pytest.raises(ValueError, match="packed ROSA"):
        pretrain_cmix_rosa_forward(ids, cu_seqlens=cu.new_tensor([1, 2]))
    with pytest.raises(ValueError, match="packed ROSA"):
        infer_cmix_rosa_forward_varlen(ids, **{**args, "state_indices": bad_slot})
    with pytest.raises(ValueError, match="state pool"):
        state.reset_slots_(bad_slot)
    with pytest.raises(ValueError, match="unique destinations"):
        replica.copy_slots_(state, slot, bad_slot)
    with pytest.raises(ValueError, match="updated lengths"):
        state.advance_slots_(slot, cu.new_tensor([3]))
    with pytest.raises(ValueError, match="active count"):
        state.advance_slots_(slot, slot, num_active_sequences=bad_slot)
    with pytest.raises(ValueError, match="int32"):
        infer_cmix_rosa_forward_varlen(ids.new_tensor([2, 1 << 40]), **args)
    assert (state.lengths == 0).all()
    assert (state.tokens == 0).all()
    assert infer_cmix_rosa_forward_varlen(ids, **args).tolist() == [-1, 2]


@pytest.mark.cuda_graph
def test_cmix_rosa_live_history_and_slot_validation_recovers():
    from flashrwkv2 import infer_cmix_rosa_forward_varlen, prepare_cmix_rosa_state

    ids = torch.tensor([2, 2], device="cuda", dtype=torch.int64)
    cu = torch.tensor([0, 2], device="cuda", dtype=torch.int32)
    slot = cu.new_zeros(1)
    active_rows, active_seqs = cu.new_tensor([2]), cu.new_tensor([1])
    destination = slot.clone()
    delta = cu.new_tensor([1])
    state, replica, advance = (prepare_cmix_rosa_state(1, 2) for _ in range(3))
    state.tokens.zero_()
    replica.tokens.zero_()

    def launch():
        ticket = prepare_tmix_wkv7_recurrent_metadata(
            cu, slot, state_pool_size=1, token_capacity=2, sequence_capacity=1,
            max_seqlen_capacity=2, num_active_tokens=active_rows, num_active_sequences=active_seqs,
        )
        replica.copy_slots_(state, slot, destination, validated_metadata=ticket)
        advance.advance_slots_(slot, delta, num_active_sequences=active_seqs)
        return infer_cmix_rosa_forward_varlen(
            ids, state=state, cu_seqlens=cu, state_indices=slot, validated_metadata=ticket,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        launch()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = launch()

    # First overflow the history, then pass an ID the int32 history cannot store.
    for base, token in ((1, 2), (0, 1 << 40)):
        state.lengths.fill_(base)
        state.tokens.zero_()
        advance.lengths.zero_()
        ids[1].fill_(token)
        destination.fill_(1)
        delta.fill_(3)
        graph.replay()
        assert (output == -1).all()
        assert state.lengths.tolist() == [base]
        assert (state.tokens == 0).all()
        assert (replica.lengths == 0).all()
        assert (replica.tokens == 0).all()
        assert (advance.lengths == 0).all()

    active_seqs.fill_(3)
    graph.replay()
    assert (output == -1).all() and (advance.lengths == 0).all()

    active_seqs.fill_(1)
    ids[1].fill_(2)
    destination.zero_()
    delta.fill_(1)
    graph.replay()
    assert output.tolist() == [-1, 2]
    assert state.lengths.tolist() == [2]
    assert advance.lengths.tolist() == [1]
    # The copy runs before inference and sees the preexisting committed state.
    state.lengths.fill_(1)
    graph.replay()
    assert replica.lengths.tolist() == [1]
    assert replica.tokens[0, 0] == 2
