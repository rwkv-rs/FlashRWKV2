# SPDX-License-Identifier: MIT

from __future__ import annotations

import math
import re
import shutil
import subprocess

import pytest
import torch
from utils import TorchOperationRecorder

import flashrwkv2
from flashrwkv2 import (
    infer_sampling_forward_varlen,
    setup_sampling_states,
)

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required"),
    pytest.mark.cuda,
]


def _slots(values: list[int]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int32, device="cuda")


def _fractional_probabilities(
    logits: torch.Tensor, top_k: int, top_p: float
) -> torch.Tensor:
    probabilities = logits.double().softmax(dim=0)
    filtered = torch.zeros_like(probabilities)
    remaining_k = probabilities.numel() if top_k <= 0 else top_k
    remaining_p = top_p
    for value in probabilities.unique().sort(descending=True).values:
        equal = probabilities == value
        count = int(equal.sum())
        fraction = min(1.0, remaining_k / count, remaining_p / (float(value) * count))
        if fraction <= 0.0:
            break
        filtered[equal] = value * fraction
        remaining_k -= count * fraction
        remaining_p -= float(value) * count * fraction
    return filtered / filtered.sum()


def test_reproducible_state_pool() -> None:
    first = setup_sampling_states(1234, 4)
    second = setup_sampling_states(1234, 4)
    assert first.dtype == torch.int8 and first.shape[0] == 4 and first.ndim == 2
    assert first.is_cuda and first.is_contiguous()
    assert torch.equal(first, second)


@pytest.mark.cuda_graph
@pytest.mark.memcheck
@pytest.mark.racecheck
@pytest.mark.parametrize("batch,vocab", [(1, 8), (3, 8), (1, 65536)])
def test_zero_temperature_is_deterministic_greedy(batch: int, vocab: int) -> None:
    logits = torch.full((batch, vocab), -8.0, device="cuda")
    # Exact ties select the first index; close maxima must never be sampled.
    logits[:, 2] = 3.016162157058716
    logits[:, 3] = 3.0155980587005615
    logits[:, vocab - 1] = logits[:, 2]
    slots = torch.arange(batch, 0, -1, device="cuda", dtype=torch.int32)
    states = setup_sampling_states(20261022, batch + 2)
    penalties = torch.zeros(batch + 2, vocab, device="cuda")
    controls = {
        "temperature": 0.0,
        "top_k": -1,
        "presence_penalty": 0.25,
        "frequency_penalty": 0.5,
        "penalty_decay": 0.5,
    }

    def sample() -> torch.Tensor:
        return infer_sampling_forward_varlen(
            logits, penalties, states, slots, **controls
        )

    sample()
    penalties.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = sample()
    penalties.zero_()
    initial_rng = states.clone()
    expected_penalties = penalties.clone()
    for _ in range(4):
        adjusted = logits - expected_penalties[slots.long()]
        expected = adjusted.argmax(dim=-1).to(torch.int32)
        for row, slot in enumerate(slots.tolist()):
            index = expected[row].item()
            row_penalties = expected_penalties[slot]
            seen = (row_penalties != 0) | row_penalties.signbit()
            row_penalties[seen] = 0.25 + (row_penalties[seen] - 0.25) * 0.5
            row_penalties[index] += 0.5 if seen[index] else 0.75
        graph.replay()
        assert torch.equal(output, expected)
        assert torch.equal(states, initial_rng)
        assert torch.equal(penalties, expected_penalties)


@pytest.mark.cuda_graph
@pytest.mark.memcheck
@pytest.mark.racecheck
def test_zero_temperature_live_controls_and_inactive_rows() -> None:
    logits = torch.tensor([[1.0, 1.0, 0.0, -1.0]] * 3, device="cuda")
    slots = _slots([4, 1, 3])
    active = _slots([2])
    temperatures = torch.tensor([0.0, 1.0, 0.0], device="cuda")
    states = setup_sampling_states(47, 6)
    penalties = torch.zeros(6, 4, device="cuda")

    def sample() -> torch.Tensor:
        return infer_sampling_forward_varlen(
            logits,
            penalties,
            states,
            slots,
            temperature=temperatures,
            top_k=1,
            frequency_penalty=0.25,
            sample_capacity=3,
            num_active_samples=active,
        )

    sample()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = sample()
    for count, values in ((2, [0.0, 1.0, 0.0]), (3, [1.0, 0.0, 0.0]), (0, [0.0] * 3)):
        active.fill_(count)
        temperatures.copy_(torch.tensor(values, device="cuda"))
        penalties.zero_()
        before = states.clone()
        graph.replay()
        assert torch.equal(output[count:], _slots([-1] * (3 - count)))
        for row, slot in enumerate(slots.tolist()):
            if row >= count or values[row] == 0.0:
                assert torch.equal(states[slot], before[slot])
            else:
                assert not torch.equal(states[slot], before[slot])
            if row < count:
                if values[row] == 0.0:
                    assert output[row].item() == 0
                assert penalties[slot].sum().item() == 0.25
            else:
                assert torch.count_nonzero(penalties[slot]).item() == 0


def test_sampling_penalty_semantics_and_slot_isolation() -> None:
    logits = torch.tensor(
        [
            [0.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 9.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
        device="cuda",
    )
    states = setup_sampling_states(19, 4)
    penalties = torch.zeros(4, 8, dtype=torch.float32, device="cuda")
    slots = _slots([3, 1])
    first = infer_sampling_forward_varlen(
        logits,
        penalties,
        states,
        slots,
        presence_penalty=0.2,
        frequency_penalty=0.3,
        penalty_decay=0.5,
        top_k=1,
    )
    assert torch.equal(first, _slots([1, 5]))
    assert penalties[3, 1].item() == pytest.approx(0.5)
    assert penalties[1, 5].item() == pytest.approx(0.5)
    assert torch.count_nonzero(penalties[[0, 2]]).item() == 0

    second = infer_sampling_forward_varlen(
        logits,
        penalties,
        states,
        slots,
        presence_penalty=torch.tensor([0.2, 0.4], device="cuda"),
        frequency_penalty=torch.tensor([0.3, 0.1], device="cuda"),
        penalty_decay=torch.tensor([0.5, 0.25], device="cuda"),
        temperature=torch.ones(2, device="cuda"),
        top_k=torch.ones(2, dtype=torch.int32, device="cuda"),
        top_p=torch.ones(2, device="cuda"),
    )
    assert torch.equal(second, first)
    assert penalties[3, 1].item() == pytest.approx(0.65)
    assert penalties[1, 5].item() == pytest.approx(0.525)


@pytest.mark.parametrize("decay", [0.0, 0.5, 1.0])
def test_presence_marker_survives_cancelled_penalties(decay: float) -> None:
    logits = torch.tensor([[0.0, 8.0, 0.0, 0.0]], device="cuda")
    penalties = torch.zeros_like(logits)
    states = setup_sampling_states(29, 1)
    slots = _slots([0])
    controls = {
        "presence_penalty": 0.25,
        "frequency_penalty": -0.25,
        "penalty_decay": decay,
        "top_k": 1,
    }
    first = infer_sampling_forward_varlen(logits, penalties, states, slots, **controls)
    assert first.item() == 1
    assert penalties[0, 1].item() == 0.0 and torch.signbit(penalties[0, 1]).item()
    second = infer_sampling_forward_varlen(logits, penalties, states, slots, **controls)
    assert second.item() == 1
    assert penalties[0, 1].item() == -0.25 * decay
    assert penalties[0, 1].signbit().item()
    assert penalties[0, 0].view(torch.int32).item() == 0


def test_rejects_invalid_inputs_before_launch() -> None:
    logits = torch.zeros(2, 8, device="cuda")
    states = setup_sampling_states(1, 2)
    penalties = torch.zeros(2, 8, device="cuda")
    slots = _slots([0, 1])
    cases = (
        (ValueError, "CUDA float32", (torch.zeros(2, 8), penalties, states, slots), {}),
        (ValueError, "divisible by 4", (torch.zeros(2, 10, device="cuda"), penalties, states, slots), {}),
        (ValueError, "shape", (logits, penalties, states, _slots([0])), {}),
        (ValueError, "penalties", (logits, torch.zeros(2, 4, device="cuda"), states, slots), {}),
        (ValueError, "dtype", (logits, penalties, states, slots), {"top_k": torch.ones(2, dtype=torch.int64, device="cuda")}),
        (ValueError, "must be on", (logits, penalties, states, slots), {"top_p": torch.ones(2)}),
        (ValueError, "shape", (logits, penalties, states, slots), {"temperature": torch.ones(3, device="cuda")}),
        (ValueError, "min_p must have dtype", (logits, penalties, states, slots), {"min_p": slots}),
        (TypeError, "return_processed_logprobs must be a bool", (logits, penalties, states, slots), {"return_processed_logprobs": 1}),
        (RuntimeError, "min_p must be finite", (logits, penalties, states, slots), {"min_p": math.nan}),
    )
    for exc_type, match, args, kwargs in cases:
        with pytest.raises(exc_type, match=match):
            infer_sampling_forward_varlen(*args, **kwargs)


@pytest.mark.resource
def test_sampling_resource_usage() -> None:
    if torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("resource gate requires the SM120 backend")
    tool = shutil.which("cuobjdump")
    if tool is None:
        pytest.fail("cuobjdump is required for the SM120 sampling resource gate")
    extension_path = flashrwkv2._extension().__file__
    output = subprocess.run(
        (tool, "--dump-resource-usage", extension_path),
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout
    blocks = re.findall(r"Function ([^:]+):\n((?:  .+\n)+)", output)
    hot = {name: body for name, body in blocks if "sampling_kernel" in name}
    assert len(hot) == 1, sorted(hot)
    for name, body in hot.items():
        fields = {
            key: int(value)
            for key, value in re.findall(r"(REG|STACK|LOCAL):(\d+)", body)
        }
        assert fields["REG"] <= 64, (name, fields)
        assert fields["STACK"] == 0, (name, fields)
        assert fields["LOCAL"] == 0, (name, fields)


def test_single_request_launches_only_the_sampling_kernel() -> None:
    logits = torch.full((1, 8), -80.0, device="cuda")
    logits[0, 1] = 8.0
    states = setup_sampling_states(31, 8192)
    penalties = torch.zeros(8192, 8, device="cuda")
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as profile:
        output = infer_sampling_forward_varlen(
            logits, penalties, states, _slots([8191]), top_k=1
        )
        torch.cuda.synchronize()
    assert output.item() == 1
    kernels = [
        event.name
        for event in profile.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
    ]
    assert not any("validate_sampling_metadata_kernel" in name for name in kernels), kernels
    assert sum("sampling_kernel" in name for name in kernels) == 1, kernels


@pytest.mark.memcheck
@pytest.mark.racecheck
@pytest.mark.parametrize("vector_mask", (42, 85))
def test_mixed_controls_match_vectors_without_materializing_scalars(
    vector_mask: int,
) -> None:
    torch.manual_seed(47)
    batch_size, vocab_size, num_slots = 3, 32, 8
    logits = torch.randn(batch_size, vocab_size, device="cuda")
    slots = _slots([7, 2, 5])
    states = setup_sampling_states(53, num_slots)
    vector_states = states.clone()
    penalties = torch.randn(num_slots, vocab_size, device="cuda").mul_(0.1)
    vector_penalties = penalties.clone()
    values = {
        "presence_penalty": 0.2,
        "frequency_penalty": 0.3,
        "penalty_decay": 0.9,
        "temperature": 0.8,
        "top_k": 9,
        "top_p": 0.7,
        "min_p": 0.1,
    }
    vectors = {
        name: torch.full(
            (batch_size,),
            value,
            device="cuda",
            dtype=torch.int32 if name == "top_k" else torch.float32,
        )
        for name, value in values.items()
    }
    controls = {
        name: vectors[name] if vector_mask & (1 << index) else value
        for index, (name, value) in enumerate(values.items())
    }
    expected = infer_sampling_forward_varlen(
        logits, vector_penalties, vector_states, slots, **vectors
    )
    with TorchOperationRecorder() as recorder:
        actual = infer_sampling_forward_varlen(
            logits, penalties, states, slots, **controls
        )
        torch.cuda.synchronize()
    assert torch.equal(actual, expected)
    assert torch.equal(states, vector_states)
    assert torch.equal(penalties.view(torch.int32), vector_penalties.view(torch.int32))
    assert "aten::full" not in recorder.operations


@pytest.mark.cuda_graph
@pytest.mark.memcheck
@pytest.mark.racecheck
def test_mixed_controls_graph_replay_reads_live_vectors() -> None:
    logits = torch.tensor([[0.0, -1.0, -2.0, -3.0]], device="cuda")
    slots = _slots([3])
    states = setup_sampling_states(59, 4)
    penalties = torch.zeros(4, 4, device="cuda")
    top_k = _slots([-1])
    min_p = torch.zeros(1, device="cuda")

    def sample() -> tuple[torch.Tensor, torch.Tensor]:
        return infer_sampling_forward_varlen(
            logits,
            penalties,
            states,
            slots,
            temperature=0.5,
            top_k=top_k,
            min_p=min_p,
            return_processed_logprobs=True,
        )

    sample()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sampled, processed = sample()
    for cutoff, k, kept in ((1.0, -1, 1), (0.1, -1, 2), (0.0, 3, 3), (math.nan, -1, 4)):
        min_p.fill_(cutoff)
        top_k.fill_(k)
        graph.replay()
        expected = (logits[0, :kept] / 0.5).log_softmax(dim=-1)
        torch.testing.assert_close(processed[0, :kept], expected)
        assert torch.isneginf(processed[0, kept:]).all()
        assert 0 <= sampled.item() < kept


@pytest.mark.cuda_graph
@pytest.mark.memcheck
@pytest.mark.racecheck
def test_single_request_dynamic_activity_preserves_rng_and_penalties() -> None:
    logits = torch.tensor([[0.0, 8.0, 0.0, 0.0]], device="cuda")
    states = setup_sampling_states(41, 16)
    initial = states.clone()
    penalties = torch.zeros(16, 4, device="cuda")
    slots, active = _slots([15]), _slots([1])

    def call() -> tuple[torch.Tensor, torch.Tensor]:
        return infer_sampling_forward_varlen(
            logits,
            penalties,
            states,
            slots,
            presence_penalty=0.5,
            frequency_penalty=0.25,
            top_k=1,
            sample_capacity=1,
            num_active_samples=active,
            return_processed_logprobs=True,
        )

    call()
    states.copy_(initial)
    penalties.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output, processed = call()
    graph.replay()
    torch.cuda.synchronize()
    assert output.item() == 1
    assert torch.equal(states[:15], initial[:15])
    assert not torch.equal(states[15], initial[15])
    assert penalties[15, 1].item() == pytest.approx(0.75)
    for count, slot in ((0, -1), (-1, 15), (2, 15), (1, -1), (1, 16)):
        active.fill_(count)
        slots.fill_(slot)
        before_states, before_penalties = states.clone(), penalties.clone()
        graph.replay()
        torch.cuda.synchronize()
        assert output.item() == -1
        assert torch.isneginf(processed).all()
        assert torch.equal(states, before_states)
        assert torch.equal(penalties, before_penalties)


@pytest.mark.cuda_graph
@pytest.mark.memcheck
@pytest.mark.racecheck
def test_sampling_hash_collisions_and_invalid_batches_preserve_state() -> None:
    capacity, pool_size, vocab_size = 4, 8192, 8
    # These slots collide in the initial bucket of the eight-entry Fibonacci hash table.
    colliding_slots = [
        slot
        for slot in range(pool_size)
        if ((slot * 2654435761) & 0xFFFFFFFF) >> 29 == 0
    ][:capacity]
    slots = _slots(colliding_slots)
    active = _slots([capacity])
    logits = torch.zeros(capacity, vocab_size, device="cuda")
    logits[
        torch.arange(capacity, device="cuda"),
        torch.arange(1, capacity + 1, device="cuda"),
    ] = 8.0
    states = setup_sampling_states(37, pool_size)
    penalties = torch.zeros(pool_size, vocab_size, device="cuda")
    infer_sampling_forward_varlen(logits, penalties, states, slots, top_k=1)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output, processed = infer_sampling_forward_varlen(
            logits,
            penalties,
            states,
            slots,
            top_k=1,
            frequency_penalty=0.25,
            sample_capacity=capacity,
            num_active_samples=active,
            return_processed_logprobs=True,
        )
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(output, _slots([1, 2, 3, 4]))
    assert torch.equal(
        penalties[slots.long(), torch.arange(1, 5, device="cuda")],
        torch.full((capacity,), 0.25, device="cuda"),
    )

    first, second, third, fourth = colliding_slots
    invalid_cases = (
        ([first, second, third, first], 4),
        ([first, second, pool_size, fourth], 4),
        ([first, second, -1, fourth], 4),
        (colliding_slots, -1),
        (colliding_slots, capacity + 1),
        ([pool_size] * capacity, 0),
    )
    for values, count in invalid_cases:
        slots.copy_(_slots(values))
        active.fill_(count)
        before_states, before_penalties = states.clone(), penalties.clone()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(output, _slots([-1] * capacity))
        assert torch.isneginf(processed).all()
        assert torch.equal(states, before_states)
        assert torch.equal(penalties, before_penalties)

    # Active prefixes of length 1 and 2 ignore invalid or duplicate inactive tails.
    for count, values, expected_out in (
        (1, [third, pool_size, pool_size, pool_size], [1, -1, -1, -1]),
        (2, [first, second, first, second], [1, 2, -1, -1]),
    ):
        slots.copy_(_slots(values))
        active.fill_(count)
        before_states, before_penalties = states.clone(), penalties.clone()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(output, _slots(expected_out))
        assert (processed[:count].gather(1, output[:count, None].long()) == 0).all()
        assert torch.isneginf(processed[count:]).all()
        unchanged = torch.ones(pool_size, dtype=torch.bool, device="cuda")
        unchanged[slots[:count].long()] = False
        assert torch.equal(states[unchanged], before_states[unchanged])
        assert torch.equal(penalties[unchanged], before_penalties[unchanged])


@pytest.mark.parametrize(
    "values,top_k,top_p",
    [
        ([0.0, 0.5, 1.0, -0.5, -1.0, 0.25, 0.75, -0.25], 3, 0.8),
        ([2.0, 2.0, 2.0, 2.0, 0.0, 0.0, 0.0, 0.0], 1, 1.0),
        (
            [0.0, -0.28768207, -0.69314718, -1.38629436, -80.0, -80.0, -80.0, -80.0],
            -1,
            0.55,
        ),
    ],
)
def test_fractional_filter_distribution(
    values: list[float], top_k: int, top_p: float
) -> None:
    batch_size = 8192
    row = torch.tensor(values, dtype=torch.float32)
    logits = row.cuda().expand(batch_size, -1).contiguous()
    slots = torch.arange(batch_size - 1, -1, -1, dtype=torch.int32, device="cuda")
    states = setup_sampling_states(31415, batch_size)
    samples, processed = infer_sampling_forward_varlen(
        logits,
        torch.zeros_like(logits),
        states,
        slots,
        top_k=top_k,
        top_p=top_p,
        return_processed_logprobs=True,
    )
    observed = torch.bincount(samples.long(), minlength=row.numel()).cpu().double()
    expected = _fractional_probabilities(row, top_k, top_p)
    assert observed[expected == 0].sum() == 0
    assert torch.max(torch.abs(observed / batch_size - expected)) < 0.025
    torch.testing.assert_close(
        processed.exp(),
        expected.to(device="cuda", dtype=torch.float32).expand_as(processed),
        atol=2e-7,
        rtol=2e-6,
    )


@pytest.mark.parametrize(
    "min_p,kept",
    [(0.0, 4), (-1.0, 4), (0.1, 2), (1.0, 1), (2.0, 1)],
)
def test_min_p_uses_temperature_and_renormalizes_before_top_p(
    min_p: float, kept: int
) -> None:
    logits = torch.tensor([[0.0, -1.0, -2.0, -3.0]], device="cuda")
    states = setup_sampling_states(13, 1)
    penalties = torch.zeros_like(logits)
    top_p = 0.95
    _, processed = infer_sampling_forward_varlen(
        logits,
        penalties,
        states,
        _slots([0]),
        temperature=0.5,
        top_p=top_p,
        min_p=min_p,
        return_processed_logprobs=True,
    )
    expected = _fractional_probabilities(logits[0, :kept].cpu() / 0.5, -1, top_p)
    torch.testing.assert_close(processed[0, :kept].exp(), expected.to(processed))
    assert torch.isneginf(processed[0, kept:]).all()


@pytest.mark.parametrize("min_p", [0.0, 1e-100])
def test_stochastic_underflow_and_masks(min_p: float) -> None:
    logits = torch.tensor([[0.0, -1000.0, -math.inf, 2.0]], device="cuda")
    penalties = torch.tensor([[0.0, 0.0, 0.0, math.inf]], device="cuda")
    sampled, processed = infer_sampling_forward_varlen(
        logits,
        penalties,
        setup_sampling_states(19, 1),
        _slots([0]),
        min_p=min_p,
        return_processed_logprobs=True,
    )
    assert sampled.item() == 0
    expected = torch.tensor(
        [[0.0, -math.inf if min_p else -1000.0, -math.inf, -math.inf]], device="cuda"
    )
    torch.testing.assert_close(processed, expected)


@pytest.mark.memcheck
@pytest.mark.racecheck
def test_processed_logprobs_preserve_sampling_and_use_pre_update_penalties() -> None:
    flt_max = torch.finfo(torch.float32).max
    logits = torch.tensor(
        [
            [2.0, 0.0, 2.0, -1.0],
            [2.0, 1.0, -math.inf, 3.0],
            [1.0, 0.0, -math.inf, -math.inf],
            [-math.inf, -flt_max, -math.inf, -math.inf],
        ],
        device="cuda",
    )
    penalties = torch.tensor(
        [
            [math.inf, math.inf, 0.0, 0.0],
            [1.0, 0.0, 0.0, math.inf],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        device="cuda",
    )
    states = setup_sampling_states(43, 4)
    slots = _slots([2, 1, 0, 3])
    controls = {
        "temperature": torch.tensor([1.0, 0.0, 0.0, 0.0], device="cuda"),
        "min_p": 1.0,
        "top_k": _slots([-1, 1, 1, 1]),
        "frequency_penalty": 0.5,
        "penalty_decay": 0.5,
    }
    other_states, other_penalties = states.clone(), penalties.clone()
    baseline = infer_sampling_forward_varlen(
        logits, other_penalties, other_states, slots, **controls
    )
    sampled, processed = infer_sampling_forward_varlen(
        logits,
        penalties,
        states,
        slots,
        return_processed_logprobs=True,
        **controls,
    )
    assert torch.equal(sampled, baseline)
    assert torch.equal(states, other_states)
    assert torch.equal(penalties.view(torch.int32), other_penalties.view(torch.int32))
    assert sampled[0].item() in (0, 2)
    assert torch.equal(sampled[1:], _slots([0, 0, 1]))
    assert processed.shape == logits.shape and processed.dtype == torch.float32
    assert processed.is_cuda and processed.is_contiguous()
    expected = torch.tensor(
        [
            [-math.log(2), -math.inf, -math.log(2), -math.inf],
            [-math.log(2), -math.log(2), -math.inf, -math.inf],
            [-math.log(4)] * 4,
            [-math.inf, 0.0, -math.inf, -math.inf],
        ],
        device="cuda",
    )
    torch.testing.assert_close(processed, expected)
