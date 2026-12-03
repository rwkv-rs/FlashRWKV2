# SPDX-License-Identifier: MIT
"""State-pool transfer shared by packed TMix, CMix and recurrence."""

from typing import NamedTuple

import tilelang
import tilelang.language as T
import torch


def check_cuda_condition(condition, message):
    """Validate device metadata without host reads in compiled/captured calls."""
    if torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
        torch._assert_async(condition, message)
    elif not bool(condition.item()):
        raise ValueError(message)


def check_state_index_tensor(name, tensor, shape, device):
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.shape != shape
        or tensor.dtype != torch.int32
        or tensor.device != device
        or not tensor.is_contiguous()
    ):
        raise ValueError(f"{name} must be contiguous CUDA int32 with shape {shape} on {device}")


def checked_status(status, valid, message, *, live):
    """Keep native status on success and publish [1, 0, 0] on validation failure."""
    if not live:
        check_cuda_condition(valid, message)
        return status
    result = torch.where(valid, status, 0)
    result[0].bitwise_or_(~valid)
    return result


class _SpeculativeStatePlan(NamedTuple):
    sources: torch.Tensor
    destinations: torch.Tensor
    lengths: torch.Tensor
    wkv_indices: torch.Tensor
    status: torch.Tensor
    verify: bool


_SPECULATIVE_PLAN = r"""
#include <stdint.h>

__device__ __forceinline__ unsigned int slot_bucket(int slot, unsigned int mask) {
    unsigned int key = static_cast<unsigned int>(slot);
    key ^= key >> 16;
    key *= 0x45d9f3bu;
    key ^= key >> 16;
    return key & mask;
}

__device__ __forceinline__ void resolve_speculative_plan(
    const int* cu, const int* indices, const int* status, const int* spec, const int* previous,
    const int* accepted, int* sources, int* destinations, int* lengths, int* wkv, int* result,
    bool* valid, int64_t* scratch, int capacity, int batch, int pool_size, int width, bool verify) {
    __shared__ int invalid;
    const int lane = threadIdx.x;
    auto* table = reinterpret_cast<unsigned long long*>(scratch);
    const unsigned int mask = capacity - 1;
    const int active = status[0] == 0 ? status[2] : 0;
    if (lane == 0) invalid = 0;
    if (verify) {
        for (int i = lane; i < capacity; i += blockDim.x)
            table[i] = 0;
    }
    __syncthreads();

    for (int row = lane; row < active; row += blockDim.x) {
        int length = cu[row + 1] - cu[row];
        int source = indices[row];
        const int base = row * width;
        int writes = 0;
        if (verify) {
            const int column = previous[row];
            source = column >= 0 && column < width ? spec[base + column] : -1;
            const bool per_token = width > 1 && spec[base + 1] >= 0;
            if (source < 0 || source >= pool_size || (per_token && (length < 1 || length > width))) {
                atomicExch(&invalid, 1);
                source = -1;
                length = 0;
            }
            writes = per_token ? length : (length > 0);
        } else {
            const int keep = accepted[row];
            if (keep < 0 || keep > length) atomicExch(&invalid, 1);
            length = keep;
        }
        sources[row] = wkv[row * (width + 2)] = source;
        lengths[row] = wkv[row * (width + 2) + 1] = length;
        for (int step = 0; step < width; ++step) {
            const int dst = verify ? (step < writes ? spec[base + step] : -1) : source;
            destinations[base + step] = wkv[row * (width + 2) + step + 2] = dst;
            if (verify && step < writes) {
                if (dst < 0 || dst >= pool_size) {
                    atomicExch(&invalid, 1);
                    continue;
                }
                const auto key = static_cast<unsigned long long>(dst + 1);
                const auto entry = (key << 32) | static_cast<unsigned int>(row + 1);
                unsigned int bucket = slot_bucket(dst, mask);
                for (;;) {
                    const auto prior = atomicCAS(table + bucket, 0ull, entry);
                    if (!prior) break;
                    if ((prior >> 32) == key) {
                        atomicExch(&invalid, 1);
                        break;
                    }
                    bucket = (bucket + 1) & mask;
                }
            }
        }
    }
    for (int row = active + lane; row < batch; row += blockDim.x) {
        sources[row] = wkv[row * (width + 2)] = 0;
        lengths[row] = wkv[row * (width + 2) + 1] = 0;
        for (int step = 0; step < width; ++step)
            destinations[row * width + step] = wkv[row * (width + 2) + step + 2] = -1;
    }
    if (verify) {
        __syncthreads();
        // Shared reads are allowed only when no other row writes the source.
        for (int row = lane; row < active; row += blockDim.x) {
            const int source = sources[row];
            if (source < 0) continue;
            const auto key = static_cast<unsigned long long>(source + 1);
            unsigned int bucket = slot_bucket(source, mask);
            for (;;) {
                const auto entry = table[bucket];
                if (!entry) break;
                if ((entry >> 32) == key) {
                    if (static_cast<unsigned int>(entry) != static_cast<unsigned int>(row + 1))
                        atomicExch(&invalid, 1);
                    break;
                }
                bucket = (bucket + 1) & mask;
            }
        }
    }
    __syncthreads();
    if (lane == 0) {
        result[0] = status[0] | invalid;
        result[1] = invalid ? 0 : status[1];
        result[2] = invalid ? 0 : status[2];
        *valid = !invalid;
    }
}
"""


@tilelang.jit
def _resolve_speculative_plan(width, verify):
    batch, table_size = T.dynamic("batch, table_size")

    @T.prim_func
    def kernel(
        CU: T.Tensor((batch + 1,), "int32"),
        Indices: T.Tensor((batch,), "int32"),
        Status: T.Tensor((3,), "int32"),
        Spec: T.Tensor((batch if verify else 0, width), "int32"),
        Previous: T.Tensor((batch if verify else 0,), "int32"),
        Accepted: T.Tensor((0 if verify else batch,), "int32"),
        Sources: T.Tensor((batch,), "int32"),
        Destinations: T.Tensor((batch, width), "int32"),
        Lengths: T.Tensor((batch,), "int32"),
        Wkv: T.Tensor((batch, width + 2), "int32"),
        Result: T.Tensor((3,), "int32"),
        Valid: T.Tensor((), "bool"),
        Scratch: T.Tensor((table_size,), "int64"),
        pool_size: T.int32,
    ):
        with T.Kernel(1, threads=256, prelude=_SPECULATIVE_PLAN):
            T.evaluate(T.call_extern(
                "void", "resolve_speculative_plan", CU.access_ptr("r"), Indices.access_ptr("r"),
                Status.access_ptr("r"), Spec.access_ptr("r"), Previous.access_ptr("r"), Accepted.access_ptr("r"),
                Sources.access_ptr("rw"), Destinations.access_ptr("w"), Lengths.access_ptr("w"),
                Wkv.access_ptr("w"), Result.access_ptr("w"), Valid.access_ptr("w"), Scratch.access_ptr("rw"),
                table_size, batch, pool_size, width, verify,
            ))

    return kernel


def speculative_state_plan(cu, indices, status, pool_size, spec, previous, accepted, *, live=False):
    """Resolve and validate a forward's speculative metadata in one launch."""
    if (spec is None) != (previous is None):
        raise ValueError("spec_state_indices and prev_accepted_idx must be passed together")
    if spec is None and accepted is None:
        return None
    if spec is not None and accepted is not None:
        raise ValueError("spec_state_indices and seq_accepted_lens are mutually exclusive")

    batch, device = indices.numel(), indices.device
    verify = spec is not None
    if verify:
        if not isinstance(spec, torch.Tensor) or spec.ndim != 2 or not 1 <= spec.shape[1] <= 8:
            raise ValueError("spec_state_indices must have shape [B,W] with 1 <= W <= 8")
        width = spec.shape[1]
        check_state_index_tensor("spec_state_indices", spec, (batch, width), device)
        check_state_index_tensor("prev_accepted_idx", previous, (batch,), device)
        accepted = indices.new_empty(0)
        message = "invalid speculative source, length, or destination slot ownership"
    else:
        width = 1
        check_state_index_tensor("seq_accepted_lens", accepted, (batch,), device)
        spec, previous = indices.new_empty((0, 1)), indices.new_empty(0)
        message = "active seq_accepted_lens must lie within the packed sequence lengths"

    plan = _SpeculativeStatePlan(
        indices.new_empty(batch), indices.new_empty((batch, width)), indices.new_empty(batch),
        indices.new_empty((batch, width + 2)), status.new_empty(3), verify,
    )
    valid = indices.new_empty((), dtype=torch.bool)
    table_size = tilelang.next_power_of_2(max(1, 2 * batch * width)) if verify else 0
    scratch = indices.new_empty(table_size, dtype=torch.int64)
    _resolve_speculative_plan(width, verify)(
        cu, indices, status, spec, previous, accepted, plan.sources, plan.destinations, plan.lengths,
        plan.wkv_indices, plan.status, valid, scratch, pool_size,
    )
    if not live:
        check_cuda_condition(valid, message)
    return plan


def check_cu_seqlens(cu_seqlens, total_tokens):
    """Assert packed boundaries on the device before launching a training kernel."""
    torch._assert_async(
        (cu_seqlens[0] == 0) & (cu_seqlens[-1] == total_tokens)
        & (cu_seqlens[1:] >= cu_seqlens[:-1]).all(),
        "cu_seqlens must be nondecreasing and span [0,N]",
    )


@tilelang.jit(pass_configs={"tl.enable_fast_math": False})
def _transfer(channels: int, dtype: str, write: bool):
    slots, batch = T.dynamic("slots, batch")

    @T.prim_func
    def kernel(
        Pool: T.Tensor((slots, channels), dtype),
        Packed: T.Tensor((batch, channels), dtype),
        Indices: T.Tensor((batch,), "int32"),
        Status: T.Tensor((3,), "int32"),
    ):
        with T.Kernel(T.ceildiv(channels, 256), batch, threads=128) as (block, sequence):
            for c in T.Parallel(256):
                channel = block * 256 + c
                if channel < channels:
                    if Status[0] == 0 and sequence < Status[2]:
                        if write:
                            Pool[Indices[sequence], channel] = Packed[sequence, channel]
                        else:
                            Packed[sequence, channel] = Pool[Indices[sequence], channel]
                    elif not write:
                        Packed[sequence, channel] = 0

    return kernel


def gather_state(pool: torch.Tensor, indices: torch.Tensor, status: torch.Tensor) -> torch.Tensor:
    """Gather active slots; inactive sequences receive zero without indexing."""
    packed = pool.new_empty((indices.numel(), *pool.shape[1:]))
    flat = pool.view(pool.shape[0], -1)
    _transfer(flat.shape[1], str(pool.dtype).split(".")[-1], False)(
        flat, packed.view(indices.numel(), -1), indices, status
    )
    return packed


def scatter_state(
    pool: torch.Tensor, packed: torch.Tensor, indices: torch.Tensor, status: torch.Tensor,
) -> None:
    """Update active slots, preserving the rest of the pool during graph replay."""
    flat = pool.view(pool.shape[0], -1)
    _transfer(flat.shape[1], str(pool.dtype).split(".")[-1], True)(
        flat, packed.view(indices.numel(), -1), indices, status
    )
