"""Private, uniform CUDA benchmark timing helpers."""

from __future__ import annotations

from collections.abc import Callable
from time import perf_counter
from typing import Any

import torch

DEFAULT_WARMUP = 100
DEFAULT_BATCHES = 10
DEFAULT_LAUNCHES_PER_BATCH = 1000


def measure_cuda(
    call: Callable[[], Any],
    *,
    warmup: int = DEFAULT_WARMUP,
    batches: int = DEFAULT_BATCHES,
    launches_per_batch: int = DEFAULT_LAUNCHES_PER_BATCH,
    before_batch: Callable[[], Any] | None = None,
    timing_mode: str = "eager",
) -> dict[str, Any]:
    """Measure eager dispatch wall time or one captured batch's device time.

    Eager includes Python dispatch, allocation and synchronization. Graph mode
    captures the whole launch batch, so the timed replay has no Python loop
    between its operators. Warmup, capture and ``before_batch`` are untimed.
    Graph callers prepare inputs and metadata on the current non-default stream.
    """
    if warmup < 0 or batches <= 0 or launches_per_batch <= 0:
        raise ValueError("timing counts must be positive and warmup non-negative")
    if timing_mode not in ("eager", "graph"):
        raise ValueError("timing_mode must be eager or graph")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if before_batch is not None:
        before_batch()
    for _ in range(warmup):
        call()
    torch.cuda.synchronize()

    graph = None
    if timing_mode == "graph":
        if before_batch is not None:
            before_batch()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            for _ in range(launches_per_batch):
                call()
        graph.replay()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        end_event.record()
        end_event.synchronize()

    batch_means_us: list[float] = []
    for _ in range(batches):
        if before_batch is not None:
            before_batch()
        torch.cuda.synchronize()
        if graph is None:
            start = perf_counter()
            for _ in range(launches_per_batch):
                call()
            torch.cuda.synchronize()
            elapsed_us = (perf_counter() - start) * 1.0e6
        else:
            start_event.record()
            graph.replay()
            end_event.record()
            end_event.synchronize()
            elapsed_us = float(start_event.elapsed_time(end_event) * 1000.0)
        batch_means_us.append(elapsed_us / launches_per_batch)
    total_launches = batches * launches_per_batch
    return {
        "warmup_launches": warmup,
        "graph_warmup_launches": launches_per_batch if graph is not None else 0,
        "batches": batches,
        "launches_per_batch": launches_per_batch,
        "total_launches": total_launches,
        "raw_batch_mean_us": batch_means_us,
        "mean_us": sum(batch_means_us) / len(batch_means_us),
        "timing_mode": timing_mode,
        "timing_scope": (
            "wall time including eager Python dispatch and final synchronization"
            if graph is None
            else "CUDA event time for one graph replay containing a full launch batch"
        ),
    }


def measure_training_cuda(forward, inputs, upstream, *, timing_mode, metadata=()):
    """Measure forward and backward, and count extra forward-saved CUDA storage."""
    input_storage = {tensor.untyped_storage().data_ptr() for tensor in (*inputs, *metadata)}
    saved_storage = {}

    def save(tensor):
        storage = tensor.untyped_storage()
        address = storage.data_ptr()
        if tensor.is_cuda and address not in input_storage:
            saved_storage[address] = storage.nbytes()
        return tensor.detach()

    def run():
        return torch.autograd.grad(forward(), inputs, upstream)

    run()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with torch.autograd.graph.saved_tensors_hooks(save, lambda tensor: tensor):
        outputs = forward()
    torch.cuda.synchronize()
    forward_peak = torch.cuda.max_memory_allocated() - baseline
    torch.autograd.grad(outputs, inputs, upstream)
    torch.cuda.synchronize()
    training_peak = torch.cuda.max_memory_allocated() - baseline
    del outputs

    return {
        "forward_peak_bytes": forward_peak,
        "forward_backward_peak_bytes": training_peak,
        "saved_activation_bytes": sum(saved_storage.values()),
        **measure_cuda(
            run, warmup=10, batches=5, launches_per_batch=10, timing_mode=timing_mode
        ),
    }
