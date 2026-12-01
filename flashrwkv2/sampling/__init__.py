# SPDX-License-Identifier: MIT

from __future__ import annotations

from numbers import Real

import torch


def _extension():
    import flashrwkv2

    return flashrwkv2._extension()


def _parameter(
    value: float | torch.Tensor,
    *,
    name: str,
    batch_size: int,
    dtype: torch.dtype,
    device: torch.device,
) -> int | float | torch.Tensor:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be numeric, not bool")
    if isinstance(value, Real):
        return int(value) if dtype == torch.int32 else float(value)
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a scalar or torch.Tensor")
    if value.shape != (batch_size,):
        raise ValueError(f"{name} must have shape [{batch_size}]")
    if value.device != device or not value.is_cuda:
        raise ValueError(f"{name} must be on {device}")
    if value.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype}")
    if not value.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    return value


def _validate_hot_inputs(
    logits: torch.Tensor,
    states: torch.Tensor,
    slot_indices: torch.Tensor,
    penalties: torch.Tensor,
) -> None:
    if not isinstance(logits, torch.Tensor):
        raise TypeError("logits must be a torch.Tensor")
    if logits.dtype != torch.float32 or not logits.is_cuda or not logits.is_contiguous():
        raise ValueError("logits must be contiguous CUDA float32")
    if logits.ndim != 2 or logits.shape[0] <= 0:
        raise ValueError("logits must have compact request shape [B,V]")
    vocab_size = logits.shape[1]
    if vocab_size <= 0 or vocab_size > 1_048_576 or vocab_size % 4:
        raise ValueError(
            "vocabulary size must be positive, divisible by 4, and at most 1048576"
        )
    if not isinstance(states, torch.Tensor):
        raise TypeError("states must be a torch.Tensor")
    if states.dtype != torch.int8 or not states.is_cuda or not states.is_contiguous():
        raise ValueError("states must be contiguous CUDA int8")
    if states.ndim != 2 or states.shape[0] <= 0:
        raise ValueError("states must come from setup_sampling_states")
    if (
        not isinstance(slot_indices, torch.Tensor)
        or slot_indices.dtype != torch.int32
        or not slot_indices.is_cuda
        or not slot_indices.is_contiguous()
        or slot_indices.shape != (logits.shape[0],)
    ):
        raise ValueError("slot_indices must be contiguous CUDA int32 with shape [B]")
    if states.device != logits.device or slot_indices.device != logits.device:
        raise ValueError("states and slot_indices must share logits' CUDA device")
    if (
        not isinstance(penalties, torch.Tensor)
        or penalties.dtype != torch.float32
        or not penalties.is_cuda
        or not penalties.is_contiguous()
        or penalties.shape != (states.shape[0], vocab_size)
        or penalties.device != logits.device
    ):
        raise ValueError("penalties must be contiguous CUDA float32 [num_slots,V]")


def _validate_activity(
    logits: torch.Tensor,
    sample_capacity: int | None,
    num_active_samples: torch.Tensor | None,
) -> tuple[int, torch.Tensor | None]:
    if sample_capacity is None and num_active_samples is None:
        return -1, None
    if sample_capacity is None or num_active_samples is None:
        raise ValueError(
            "sample_capacity and num_active_samples must be provided together"
        )
    if (
        not isinstance(sample_capacity, int)
        or isinstance(sample_capacity, bool)
        or sample_capacity <= 0
        or sample_capacity != logits.shape[0]
    ):
        raise ValueError("sample_capacity must equal the positive logits row capacity")
    if (
        not isinstance(num_active_samples, torch.Tensor)
        or num_active_samples.dtype != torch.int32
        or not num_active_samples.is_cuda
        or not num_active_samples.is_contiguous()
        or num_active_samples.numel() != 1
        or num_active_samples.device != logits.device
    ):
        raise ValueError(
            "num_active_samples must be a one-element contiguous CUDA int32 tensor"
        )
    return sample_capacity, num_active_samples


def setup_sampling_states(seed: int, num_slots: int) -> torch.Tensor:
    """Create an explicit persistent Philox state pool for request slots."""

    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an int")
    if not isinstance(num_slots, int) or isinstance(num_slots, bool) or num_slots <= 0:
        raise ValueError("num_slots must be a positive int")
    return _extension().setup_sampling_states(seed, num_slots)


def infer_sampling_forward_varlen(
    logits: torch.Tensor,
    penalties: torch.Tensor,
    states: torch.Tensor,
    slot_indices: torch.Tensor,
    *,
    presence_penalty: float | torch.Tensor = 0.0,
    frequency_penalty: float | torch.Tensor = 0.0,
    penalty_decay: float | torch.Tensor = 0.996,
    temperature: float | torch.Tensor = 1.0,
    top_k: int | torch.Tensor = -1,
    top_p: float | torch.Tensor = 1.0,
    min_p: float | torch.Tensor = 0.0,
    return_processed_logprobs: bool = False,
    sample_capacity: int | None = None,
    num_active_samples: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Sample tokens and update per-slot additive penalties.

    ``frequency_penalty`` is the additive increment called
    ``repetition_penalty`` by Rapid-Sampling; it is not a multiplicative
    repetition penalty. ``slot_indices`` must contain unique in-range slots.
    ``min_p`` discards probabilities below a fraction of the row maximum
    before top-k and top-p. Requesting processed log-probabilities returns
    them alongside the sampled tokens, using penalties before the update.
    """

    if not isinstance(return_processed_logprobs, bool):
        raise TypeError("return_processed_logprobs must be a bool")
    _validate_hot_inputs(logits, states, slot_indices, penalties)
    launch_capacity, active_samples = _validate_activity(
        logits, sample_capacity, num_active_samples
    )
    batch_size = logits.shape[0]
    control_specs = (
        ("presence_penalty", presence_penalty, torch.float32),
        ("frequency_penalty", frequency_penalty, torch.float32),
        ("penalty_decay", penalty_decay, torch.float32),
        ("temperature", temperature, torch.float32),
        ("top_k", top_k, torch.int32),
        ("top_p", top_p, torch.float32),
        ("min_p", min_p, torch.float32),
    )
    controls = tuple(
        _parameter(
            value,
            name=name,
            batch_size=batch_size,
            dtype=dtype,
            device=logits.device,
        )
        for name, value, dtype in control_specs
    )
    return _extension().sampling_forward_varlen(
        logits,
        penalties,
        states,
        slot_indices,
        *controls,
        launch_capacity,
        active_samples,
        return_processed_logprobs,
    )


__all__ = [
    "infer_sampling_forward_varlen",
    "setup_sampling_states",
]
