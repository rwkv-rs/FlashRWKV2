# FlashRWKV2 Kernel API Reference

Complete, source-verified API reference for every public operator exported by `flashrwkv2`.

All root-exported operators can be imported directly from `flashrwkv2` (e.g., `flashrwkv2.pretrain_tmix_wkv7_recurrent_bf16`) or from their owning submodule.

## Contents

- [Notation & Common Contracts](#notation--common-contracts)
- [Numerical Contract](#numerical-contract)
- [State and Packed Metadata](#state-and-packed-metadata)
  - [WKV7 State Handles](#wkv7-state-handles)
  - [Packed Metadata Tickets](#packed-metadata-tickets)
  - [Speculative State Modes](#speculative-state-modes)
- [Inference Operators](#inference)
  - [Embedding LN0](#infer_embedding_ln0_forward_varlen)
  - [TMix PostNorm + TokenShift](#infer_tmix_postnorm_tokenshift_forward_varlen)
  - [TMix WKV Prepare](#infer_tmix_wkv_prepare_forward_varlen)
  - [FP8 E4M3 TMix WKV Prepare](#infer_tmix_wkv_prepare_wfp8e4m3_abf16_forward_varlen--infer_tmix_wkv_prepare_wfp8e4m3_afp8e4m3_forward_varlen)
  - [TMix WKV7 Recurrence (FP16 & FP32)](#infer_tmix_wkv7_recurrent_fp16_forward_varlen--fp32io16)
  - [TMix Readout](#infer_tmix_readout_forward_varlen)
  - [FP8 E4M3 TMix Readout](#infer_tmix_readout_wfp8e4m3_abf16_forward_varlen--infer_tmix_readout_wfp8e4m3_afp8e4m3_forward_varlen)
  - [CMix (ChannelMix)](#infer_cmix_forward_varlen)
  - [CMix PostNorm + TokenShift + Router](#infer_cmix_postnorm_tokenshift_forward_varlen)
  - [CMix per-token NVFP4](#cmix_grouped_nvfp4_layout--cmix_grouped_nvfp4_mm)
  - [CMix routed expert LoRA](#infer_cmix_routed_lora_bf16)
  - [CMix fused NVFP4 expert projection and LoRA](#infer_cmix_routed_lora_nvfp4)
  - [CMix ROSA token IDs](#infer_cmix_rosa_forward_varlen)
  - [CMix DeepEmbed and ROSA](#infer_cmix_deepembed_rosa_forward_varlen)
  - [Final PostNorm](#infer_post_norm_output_forward_varlen)
  - [LM Head Linear](#infer_head_linear_all_forward_varlen)
  - [Sampling](#setup_sampling_states--infer_sampling_forward_varlen)
- [Training Operators](#training)
  - [TMix TokenShift](#pretrain_tmix_tokenshift_bf16)
  - [TMix Projection](#pretrain_tmix_projection_bf16)
  - [TMix WKV Prepare](#pretrain_tmix_wkv_prepare_bf16)
  - [TMix WKV Prepare from K/V](#pretrain_tmix_wkv_prepare_from_kv_bf16)
  - [TMix WKV7 Recurrence](#pretrain_tmix_wkv7_recurrent_bf16)
  - [RL / Infinite-Context WKV7 Recurrence](#rl_infctx_tmix_wkv7_recurrent_bf16)
  - [TMix Readout](#pretrain_tmix_readout_bf16)
  - [CMix (ChannelMix)](#pretrain_cmix_bf16)
  - [CMix Shared Experts](#pretrain_cmix_shared_experts_bf16)
  - [CMix TokenShift](#pretrain_cmix_tokenshift_bf16)
  - [CMix expert router](#pretrain_cmix_router_bf16)
  - [CMix ROSA token IDs](#pretrain_cmix_rosa_forward)
  - [CMix DeepEmbed and ROSA](#pretrain_cmix_deepembed_rosa_bf16)
  - [LM Head Linear](#pretrain_head_linear_bf16)
  - [LM Head Log-Probability Statistics](#pretrain_head_logprob_stats)
  - [Chunked LM Head Cross-Entropy](#pretrain_head_ce_bf16)
  - [L2Wrap Cross-Entropy](#pretrain_l2wrap_ce_bf16)
  - [Chunked LM Head L2Wrap Cross-Entropy](#pretrain_head_l2wrap_ce_bf16)
  - [`torch.compile(fullgraph=True)` & Packed `cu_seqlens`](#torchcompilefullgraphtrue--packed-cu_seqlens)
- [Execution Configuration](#execution-configuration)

---

## Notation & Common Contracts

### Shape Symbols

| Symbol | Meaning | Constraints |
| --- | --- | --- |
| `B` | Batch size / number of active sequences | `B >= 1` |
| `T` | Dense sequence length | `T >= 1` |
| `N` | Packed total token count (`sum_i len_i`) | `N >= 1` |
| `C` | Model hidden dimension (`H * D`) | Divisible by `D` |
| `H` | Number of attention heads | `H >= 1` (D64 FP16 DeltaLog triggers for `H ∈ {40, 64}`) |
| `D` | Head width (`head_size`) | `D ∈ {64, 128, 256}` |
| `F` | CMix FFN intermediate width | `F >= 1` |
| `R` | Low-rank projection or LoRA/NoRA rank | `R >= 1` |
| `V` | Vocabulary size | `V >= 1` (`V % 4 == 0` and `V <= 1_048_576` for sampling; `V == 65536` for `pretrain_head_l2wrap_ce_bf16`) |
| `slots` | Capacity of a state pool | `slots >= 1` |

Unless noted otherwise, all tensor arguments must be **contiguous CUDA tensors on the same device**.

### Shared LoRA / NoRA Adapter Contract

Several projection operators accept optional LoRA/NoRA keyword arguments prefixed by projection name (e.g., `key_lora_a`, `output_lora_a`, or unprefixed `lora_a` on head operators):

| Argument | Shape | Dtype | Description |
| --- | --- | --- | --- |
| `*_lora_a` | `[R, in_features]` | `bfloat16` or `float32` | Down-projection matrix `A`. Must be paired with `*_lora_b`. |
| `*_lora_b` | `[out_features, R]` | `bfloat16` or `float32` | Up-projection matrix `B`. Must be paired with `*_lora_a`. |
| `*_lora_scale` | `float` (default `1.0`) | — | Finite scalar multiplier for the adapter branch. |
| `*_use_nora` | `bool` (default `False`) | — | If `True`, normalizes columns of `A` as `A / (norm(A, dim=0) + 1e-6)` in FP32 (forward and backward) before BF16 projection. |

- When the base weight has `requires_grad=False`, base weight gradients (`dW`) are skipped automatically while input and adapter gradients remain exact.

---

## Numerical Contract

- **Forward precision**: BF16 token activations and weights with FP32 accumulation and reductions across training, prefill, and decode.
- **RWKV-7S FP8 projections** use E4M3 weights with FP32 scales. Decode widens each E4M3 weight to BF16 on chip and applies its FP32 scale to the accumulated dot product. Prefill quantizes activations per token and uses FP8 matrix multiplication. Both accumulate in FP32 and return BF16.
- **Deterministic reductions**: Linear projections execute BF16 MMA in strictly increasing `K` order (no split-K). LayerNorm, head LayerNorm, and vocabulary reductions use fixed reduction trees.
- **Rounding boundaries** follow the residual dtype before ln. The normalized output, TokenShift and WKV activations use BF16. With native NVFP4 expert LoRA, the residual stream and its gradient use FP32 across blocks.
- **State precision**:
  - Training, RL rollout, evaluation, and sampling search use **FP32** WKV state (`[slots, H, D, D]` or `[B, H, D, D]`) with no narrowing between tokens.
  - General serving on SM89 (RTX 4090) and SM120 (PRO 6000) prefers **FP16** WKV state: BF16 token I/O, FP32 recurrence arithmetic, and per-token FP16 state rounding.
  - TokenShift state is BF16 `[slots, C]` (inference) or `[B, C]` (training).
  - LM head logits, selected token logprobs, and cross-entropy losses are **FP32**.

### WKV-7 Recurrence Equations

WKV takes raw decay logits `w` (if `decay_bias` is supplied, `w = bf16(fp32(w) + fp32(decay_bias))`). Retention is:

```text
retention = exp(-0.6065306597126334 * sigmoid(w))
```

With state layout `[K, V]` (`[D, D]` per head), each token updates:

```text
sa[v]       = sum_k a[k] * state[k, v]
state[k, v] = retention[k] * state[k, v] + b[k] * sa[v] + k[k] * v[v]
y[v]        = scale * sum_k r[k] * state[k, v]
```

### Backward Checkpointing

When gradients are enabled, WKV forward saves one FP32 state checkpoint every 16 tokens:

- **Direct D64 path** (`D == 64`, no live status, `N >= max(4096, 16 * B)`): replays per-token `sa`, optionally splits long sequences (`N > 4096` and `B * H < 128`) into 4096-token segments with a boundary adjoint pre-pass, and writes key/value gradients directly without atomics.
- **General path** (`D ∈ {64, 128, 256}`): replays a bounded 16-token shared-memory state history and accumulates key gradients via FP32 atomics.

---

## State and Packed Metadata

### WKV7 State Handles

```python
prepare_tmix_wkv7_recurrent_fp32io16_state_from_tensor(
    state: torch.Tensor,
) -> _TmixWkv7RecurrentState

prepare_tmix_wkv7_recurrent_fp16_state_from_tensor(
    state: torch.Tensor,
) -> _TmixWkv7RecurrentState
```

Bind an existing contiguous CUDA `[slots, H, D, D]` tensor (`float32` for `fp32io16`, `float16` for `fp16`, `D ∈ {64, 128, 256}`) into a managed state handle.

| Handle Member | Signature / Type | Semantics |
| --- | --- | --- |
| `memory_layout` | `property -> dict[str, int]` | Returns `base_bytes_per_slot`, `private_bytes_per_slot`, `bytes_per_slot`, `fixed_workspace_nbytes` (`0`), and `total_nbytes`. Use `bytes_per_slot` for concurrency budgeting. |
| `materialize_slots_(state_indices)` | `(int32 [B]) -> self` | Flushes pending DeltaLog updates for `state_indices` into the bound tensor. **Must be called before reading, copying, exporting, or rebinding the raw tensor directly.** |
| `clone()` | `() -> handle` | Materializes all slots and returns a deep copy of the entire pool. |
| `clone_slots(state_indices)` | `(int32 [B]) -> handle` | Materializes and clones only `state_indices` into a new handle of size `B`. |
| `copy_(source)` | `(handle) -> self` | Materializes `source` and copies the entire pool in place (shapes, dtype, device must match). |
| `copy_slots_(source, source_indices, destination_indices, *, validated_metadata=None)` | `(handle, int32 [B], int32 [B], *, object or None) -> self` | Copies selected slots, including overlapping same-pool copies. Active destination slots must be unique. A live ticket limits DeltaLog materialization and copying to the active sequence prefix. |
| `reset_slots_(state_indices)` | `(int32 [B]) -> self` | Zeros selected slots and clears their DeltaLog phase. |
| `zero_()` | `() -> self` | Zeros the entire pool and clears all DeltaLog phases. |

> **DeltaLog private memory (`fp16` handles on `D=64`)**:
> - SM89 RTX 4090 (128 SMs), `H=64`: up to 2 compact records/head/slot (**1,540 B/head**; 3.008 MiB per 32-layer sequence on top of 16 MiB base state).
> - Other `H ∈ {40, 64}` configs: 1 standard 5-vector record/head/slot (**1,284 B/head**; 2.508 MiB per 32-layer H64 sequence).
> - All other geometries and all `fp32io16` handles: **0 B** private memory.

For graph capture, prepare the live ticket on the same stream as the copy. Both index vectors have length `sequence_capacity` and describe the source and destination slots independently of the slots bound to the ticket. Only rows in `[0, num_active_sequences)` are validated and used to address the pools. Padding may repeat slot `0`. A valid live ticket supplies the active count on the GPU, so replay can change that count without a host synchronization.

### Packed Metadata Tickets

```python
prepare_tmix_wkv7_recurrent_metadata(
    cu_seqlens: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    state_pool_size: int,
    total_tokens: int | None = None,
    max_seqlen: int | None = None,
    token_capacity: int | None = None,
    sequence_capacity: int | None = None,
    max_seqlen_capacity: int | None = None,
    num_active_tokens: torch.Tensor | None = None,
    num_active_sequences: torch.Tensor | None = None,
    spec_state_indices: torch.Tensor | None = None,
    prev_accepted_idx: torch.Tensor | None = None,
    seq_accepted_lens: torch.Tensor | None = None,
) -> object
```

Creates a validated metadata ticket shared across all stateful operators in a forward step (`tokenshift`, `wkv7`, `cmix`). Supports two mutually exclusive modes:

| Mode | Required Keyword Arguments | Behavior |
| --- | --- | --- |
| **Static eager** | `state_pool_size`, `total_tokens` (optional `max_seqlen`) | Validates bounds (`cu_seqlens` contiguous CUDA `int32 [B+1]` spanning `[0, total_tokens]`, `state_indices` unique in `[0, state_pool_size)`), snapshots buffers, and verifies identity/version/shape/stream on reuse. |
| **Live CUDA Graph** | `state_pool_size`, `token_capacity`, `sequence_capacity`, `max_seqlen_capacity`, `num_active_tokens` (1-element CUDA `int32`), `num_active_sequences` (1-element CUDA `int32`) | Keeps metadata and active counts live on device. Validates the active prefix and sorts active rows by descending length on every replay (outputs remain in input order). |

- **Speculative plans.** Pass the optional [speculative state arguments](#speculative-state-modes) to prepare one plan for all layers in the forward. Pass only `validated_metadata=ticket` to the layer operators. If you pass the speculative arguments directly to the layers with a shared ticket, the first layer prepares the plan and the following layers reuse it. Prepare a new ticket for each eager forward. During CUDA Graph capture, prepare the ticket inside the graph so replay reads the current metadata buffers and validates them once per forward.
- **Live safety.** Zero-active warmup and invalid metadata leave all state pools untouched. Invalid runtime metadata produces a nonzero error status with zero active tokens and sequences. Inactive rows receive the operator's padding values, including NaNs for WKV7 and TokenShift, zero routing weights and indices, and `-1` for ROSA. Correcting the metadata allows a valid replay on the same CUDA context.

---

### Speculative State Modes

WKV7 FP16 and FP32, TMix PostNorm + TokenShift, both CMix inference paths with TokenShift, and CMix ROSA accept these optional arguments. They work with static or live metadata. Use contiguous CUDA int32 tensors on the state device, with `B = state_indices.numel()`.

| Argument | Shape | Meaning |
| --- | --- | --- |
| `spec_state_indices` | `[B, W]`, `1 <= W <= 8` | Candidate slots in token order. |
| `prev_accepted_idx` | `[B]` | Column in each candidate row containing the starting state. Pass these two arguments together. |
| `seq_accepted_lens` | `[B]` | Number of tokens to commit from the beginning of each packed sequence. |

**Multi-slot verify.** Row `b` starts at the slot `spec_state_indices[b, prev_accepted_idx[b]]`. When `W > 1` and column 1 is nonnegative, its length must be in `[1, W]` and the post-token state goes to the corresponding candidate slot. Otherwise the row can have any length allowed by the packed metadata ticket and its final state goes to column 0. A row may overwrite its own source slot. Each written slot must be unique across active rows, and other rows may share a source slot when that slot is read-only. The original `state_indices` still participates in the packed metadata contract.

**Accepted-prefix commit.** Row `b` uses `state_indices[b]` and advances it by `seq_accepted_lens[b]` tokens. A zero count leaves the slot unchanged. Outputs beyond the accepted prefix are zero for WKV7 and carry `-1` for ROSA. TokenShift can emit the entire row. Accepted lengths and multi-slot verify are mutually exclusive, and both require `save=False` for WKV7.

WKV7 replays any pending FP16 DeltaLog records before processing a row and clears the log phase for each written slot. TokenShift stores the normalized BF16 row at each committed position. Validation masks inactive rows and checks the active speculative values once per forward when layers share a ticket. Invalid static eager speculative values raise `ValueError`.

## Inference

The public TMix inference pipeline is fixed as `tokenshift → wkv_prepare → wkv7 → readout`, followed by `cmix`, `post_norm`, `head`, and `sampling`.

### `infer_embedding_ln0_forward_varlen`

```python
infer_embedding_ln0_forward_varlen(
    embedding: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    eps: float = 1e-05,
) -> torch.Tensor
```

Applies initial LayerNorm (`ln0`) to embeddings using FP32 statistics.

| Parameter | Shape | Dtype | Notes |
| --- | --- | --- | --- |
| `embedding` | `[..., C]` | `bfloat16` | Input token embeddings. |
| `weight`, `bias` | `[C]` | `bfloat16` | LayerNorm affine parameters. |
| `eps` | `float` | — | Variance epsilon (default `1e-5`). |

- **Returns**: `bfloat16` tensor with the same shape as `embedding`.

---

### `infer_tmix_postnorm_tokenshift_forward_varlen`

```python
infer_tmix_postnorm_tokenshift_forward_varlen(
    x: torch.Tensor,
    res: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    x_r: torch.Tensor,
    x_w: torch.Tensor,
    x_k: torch.Tensor,
    x_v: torch.Tensor,
    x_a: torch.Tensor,
    x_g: torch.Tensor,
    *,
    shift_state_pool: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state_indices: torch.Tensor,
    max_seqlen: int | None = None,
    eps: float = 1e-05,
    validated_metadata: object | None = None,
    save_normalized: torch.Tensor | None = None,
    spec_state_indices: torch.Tensor | None = None,
    prev_accepted_idx: torch.Tensor | None = None,
    seq_accepted_lens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]
```

Fuses `res_out = bf16(x + res)`, FP32-statistics LayerNorm, and six-way TokenShift on packed rows.

| Parameter | Shape | Dtype | Notes |
| --- | --- | --- | --- |
| `x`, `res` | `[N, C]` | `bfloat16` | Packed hidden and residual inputs. |
| `weight`, `bias` | `[C]` | `bfloat16` | LayerNorm affine parameters. |
| `x_r`, `x_w`, `x_k`, `x_v`, `x_a`, `x_g` | `[C]` | `bfloat16` | Six TokenShift interpolation vectors. |
| `shift_state_pool` | `[slots, C]` | `bfloat16` | **Mutated in place** for active slots with each sequence's final normalized row. |
| `cu_seqlens` | `[B + 1]` | `int32` | Packed sequence offsets. |
| `state_indices` | `[B]` | `int32` | Unique slot indices into `shift_state_pool`. |
| `max_seqlen` | `int \| None` | — | Optional upper bound on sequence length. |
| `validated_metadata` | `object \| None` | — | Optional ticket from `prepare_tmix_wkv7_recurrent_metadata`. |
| `save_normalized` | `[N, C]` or `None` | `bfloat16` | Optional non-aliasing buffer receiving each active token's post-LN shift state. |

- **Returns** (7-tuple of `bfloat16 [N, C]`): `(res_out, r, w, k, v, a, g)`.

---

### `infer_tmix_wkv_prepare_forward_varlen`

```python
infer_tmix_wkv_prepare_forward_varlen(
    x_r: torch.Tensor,
    x_w: torch.Tensor,
    x_k: torch.Tensor,
    x_v: torch.Tensor,
    x_a: torch.Tensor,
    x_g: torch.Tensor,
    receptance_weight: torch.Tensor,
    key_weight: torch.Tensor,
    value_weight: torch.Tensor,
    w1: torch.Tensor | None,
    a1: torch.Tensor | None,
    g1: torch.Tensor | None,
    v1: torch.Tensor | None,
    w2: torch.Tensor | None,
    a2: torch.Tensor | None,
    g2: torch.Tensor | None,
    v2: torch.Tensor | None,
    v0: torch.Tensor | None,
    k_k: torch.Tensor,
    a0: torch.Tensor,
    k_a: torch.Tensor,
    *,
    v_first: torch.Tensor | None = None,
    w1_runtime: torch.Tensor | None = None,
    a1_runtime: torch.Tensor | None = None,
    g1_runtime: torch.Tensor | None = None,
    v1_runtime: torch.Tensor | None = None,
    w2_runtime: torch.Tensor | None = None,
    a2_runtime: torch.Tensor | None = None,
    g2_runtime: torch.Tensor | None = None,
    v2_runtime: torch.Tensor | None = None,
    receptance_lora_a: torch.Tensor | None = None,
    receptance_lora_b: torch.Tensor | None = None,
    receptance_lora_scale: float = 1.0,
    key_lora_a: torch.Tensor | None = None,
    key_lora_b: torch.Tensor | None = None,
    key_lora_scale: float = 1.0,
    value_lora_a: torch.Tensor | None = None,
    value_lora_b: torch.Tensor | None = None,
    value_lora_scale: float = 1.0,
    receptance_use_nora: bool = False,
    key_use_nora: bool = False,
    value_use_nora: bool = False,
    head_size: int = 64,
    batch_size: int = 1,
    max_seqlen: int | None = None,
) -> tuple[torch.Tensor, ...]
```

Computes R/K/V dense projections (with optional LoRA/NoRA), low-rank W/A/G/V branches, Value Residual (`vres`), and normalized key / `recurrent_a` / `recurrent_b` preparation.

| Parameter Group | Shape | Dtype | Notes |
| --- | --- | --- | --- |
| `x_r, x_w, x_k, x_v, x_a, x_g` | `[N, C]` (or `[..., C]`) | `bfloat16` | Output from `tokenshift`. |
| `receptance_weight, key_weight, value_weight` | `[C, C]` | `bfloat16` | `[out, in]` layout. |
| `w1, a1, g1, v1` / `w2, a2, g2, v2` | `[R, C]` / `[C, R]` | `bfloat16` | Original `[out, in]` weights. May be `None` if corresponding `*_runtime` is provided. |
| `*_runtime` | `[C, R]` / `[R, C]` | `bfloat16` | Transposed `[in, out]` runtime views; enter the exact same MMA arithmetic without copying. |
| `v_first`, `v0`, `v1`/`v2` | `[N, C]`, `[C]` | `bfloat16` | Pass `v_first=None` on layer 0 (VRes skipped; returns `value` as `v_first`). On layers `> 0`, `v0`, `v1`, `v2` are required. |
| `k_k`, `a0`, `k_a` | `[C]` | `bfloat16` | Per-channel key normalization, in-context rate bias, and key scaling vectors. |
| `head_size` | `int` (`64/128/256`) | — | Head width `D`. (`batch_size` and `max_seqlen` are reserved compatibility kwargs.) |

> **Important (`w0` decay bias)**: Unlike `pretrain_tmix_wkv_prepare_bf16`, `infer_tmix_wkv_prepare_forward_varlen` does **not** add `w0`. Pass `decay_bias=w0` to `infer_tmix_wkv7_recurrent_*` to keep the exact BF16 rounding boundary.

- **Returns** (8-tuple of `bfloat16 [N, C]`): `(r, decay_logits, key, value, recurrent_a, recurrent_b, gate, v_first)`. Reshape the first 6 tensors to `[N, H, D]` before calling WKV7.

### `infer_tmix_wkv_prepare_wfp8e4m3_abf16_forward_varlen` & `infer_tmix_wkv_prepare_wfp8e4m3_afp8e4m3_forward_varlen`

Both operators take the same positional arguments as [BF16 WKV Prepare](#infer_tmix_wkv_prepare_forward_varlen), with packed BF16 activations `[N, C]` and `torch.float8_e4m3fn [C, C]` weights for `receptance_weight`, `key_weight`, and `value_weight`. The required keyword arguments `receptance_weight_scale`, `key_weight_scale`, and `value_weight_scale` are FP32 tensors with shape `[C]` for per-output-channel scaling or `[1]` / `()` for per-tensor scaling. In both cases the scale multiplies the stored E4M3 weight.

- **`infer_tmix_wkv_prepare_wfp8e4m3_abf16_forward_varlen`**: keeps BF16 activations; a grouped kernel widens R/K/V FP8 E4M3 weight tiles to BF16 on chip, accumulates in FP32, and applies the weight scales once in FP32 before rounding to BF16. Recommended for small-batch decode.
- **`infer_tmix_wkv_prepare_wfp8e4m3_afp8e4m3_forward_varlen`**: dynamically quantizes the three activations per token in one TileLang kernel (`scale = max(absmax(row), 1e-12) / 448`, `clamp(row / scale, -448, 448)` to FP8 E4M3), then executes FP8 E4M3 matrix multiplication with FP32 accumulation. Arbitrary packed row counts are supported. Recommended for prefill and large-batch decode.
- The low-rank branches, runtime weight layouts, LoRA/NoRA inputs, `v_first` handling, decay-bias contract, and eight BF16 outputs follow [BF16 WKV Prepare](#infer_tmix_wkv_prepare_forward_varlen).

---

### `infer_tmix_wkv7_recurrent_fp16_forward_varlen` & `fp32io16`

```python
infer_tmix_wkv7_recurrent_fp16_forward_varlen(
    r: torch.Tensor | None,
    decay_logits: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    state: _TmixWkv7RecurrentState,
    cu_seqlens: torch.Tensor,
    state_indices: torch.Tensor,
    scale: float = 1.0,
    decay_bias: torch.Tensor | None = None,
    max_seqlen: int | None = None,
    validated_metadata: object | None = None,
    save: bool = False,
    boundaries: torch.Tensor | None = None,
    checkpoint_interval: int = 16,
    spec_state_indices: torch.Tensor | None = None,
    prev_accepted_idx: torch.Tensor | None = None,
    seq_accepted_lens: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor | None, torch.Tensor] | None

infer_tmix_wkv7_recurrent_fp32io16_forward_varlen(
    r: torch.Tensor | None,
    decay_logits: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    state: _TmixWkv7RecurrentState,
    cu_seqlens: torch.Tensor,
    state_indices: torch.Tensor,
    scale: float = 1.0,
    decay_bias: torch.Tensor | None = None,
    max_seqlen: int | None = None,
    validated_metadata: object | None = None,
    save: bool = False,
    boundaries: torch.Tensor | None = None,
    checkpoint_interval: int = 16,
    spec_state_indices: torch.Tensor | None = None,
    prev_accepted_idx: torch.Tensor | None = None,
    seq_accepted_lens: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor | None, torch.Tensor] | None
```

- Use **`fp16`** for general online serving on SM89/SM120 (per-token FP16 state rounding + automatic DeltaLog on D64 H40/H64 with balanced 4×16 key reduction `(s0 + s1) + (s2 + s3)`).
- Use **`fp32io16`** for RL rollout, evaluation, and sampling search (bitwise identical to training).

| Parameter | Shape | Dtype | Notes |
| --- | --- | --- | --- |
| `r` | `[N, H, D]` or `None` | `bfloat16` | Pass `None` for a state-only update. The kernel skips the readout reduction and output allocation. |
| `decay_logits, k, v, a, b` | `[N, H, D]` | `bfloat16` | Packed recurrence inputs (`D ∈ {64, 128, 256}`). |
| `state` | Handle (`[slots, H, D, D]`) | `float16` or `float32` | **Mutated in place** for active slots. Must match function precision. |
| `cu_seqlens` | `[B + 1]` | `int32` | Packed sequence offsets. |
| `state_indices` | `[B]` | `int32` | Unique slot indices into `state`. |
| `scale` | `float` (default `1.0`) | — | Finite output multiplier. |
| `decay_bias` | `[H, D]` or `[H * D]` or `None` | `bfloat16` or `float32` | Optional `w0` added in FP32 and rounded to BF16 before retention. |
| `validated_metadata` | `object \| None` | — | Optional ticket from `prepare_tmix_wkv7_recurrent_metadata`. |
| `save` | `bool` (default `False`) | — | If `True`, exports pre-token WKV state checkpoints every `checkpoint_interval` tokens. |
| `boundaries` | `[N // S + B, H, D, D]` or `None` | Matches `state` | Optional preallocated non-overlapping checkpoint buffer (allocated automatically if `None`). |
| `checkpoint_interval` | `int` (default `16`) | — | Positive token stride `S` for state export. |

- **Returns**:
  - `save=False` returns the BF16 output `[N, H, D]`, or `None` when `r=None`.
  - `save=True` returns `(output, boundaries)`. The first item is `None` when `r=None`. For sequence `i` with `start = cu_seqlens[i]`, token offset `j` divisible by `S` stores the **pre-token** state at `boundaries[start // S + i + j // S]`. Live graph replays only write active checkpoints.

Both precisions support the [speculative state modes](#speculative-state-modes), including state-only updates with `r=None`.

---

### `infer_tmix_readout_forward_varlen`

```python
infer_tmix_readout_forward_varlen(
    wkv_output: torch.Tensor,
    receptance: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    r_k: torch.Tensor,
    ln_weight: torch.Tensor,
    ln_bias: torch.Tensor,
    gate: torch.Tensor,
    output_weight: torch.Tensor,
    *,
    output_lora_a: torch.Tensor | None = None,
    output_lora_b: torch.Tensor | None = None,
    output_lora_scale: float = 1.0,
    head_size: int = 64,
    batch_size: int = 1,
    max_seqlen: int | None = None,
    output_use_nora: bool = False,
) -> torch.Tensor
```

Fuses per-head LayerNorm (GroupNorm), RKV residual `((r * k * r_k).sum(-1, keepdim=True) * v)`, output gating (`* gate`), and output linear projection (with optional LoRA/NoRA).

| Parameter | Shape | Dtype | Notes |
| --- | --- | --- | --- |
| `wkv_output` | `[N, C]` | `bfloat16` or `float32` | Output of WKV7 reshaped to 2D. |
| `receptance, key, value, gate` | `[N, C]` | `bfloat16` | Packed tensors from `wkv_prepare`. |
| `r_k` | `[H, D]` or `[C]` | `bfloat16` | Per-head residual scale. |
| `ln_weight, ln_bias` | `[C]` | `bfloat16` | Head LayerNorm affine parameters. |
| `output_weight` | `[C, C]` | `bfloat16` | `[out, in]` output projection weight. |
| `output_lora_*`, `output_use_nora` | — | — | See [LoRA / NoRA Contract](#shared-lora--nora-adapter-contract). |
| `head_size` | `int` (`64/128/256`) | — | Head width `D`. |

- **Returns**: `bfloat16` tensor `[N, C]`.

### `infer_tmix_readout_wfp8e4m3_abf16_forward_varlen` & `infer_tmix_readout_wfp8e4m3_afp8e4m3_forward_varlen`

Both operators take the same arguments as [BF16 Readout](#infer_tmix_readout_forward_varlen), with `output_weight` in `torch.float8_e4m3fn [C, C]` and an additional `output_weight_scale` argument immediately after it. The scale is FP32 and has shape `[C]`, `[1]`, or `()` under the same convention as [FP8 E4M3 WKV Prepare](#infer_tmix_wkv_prepare_wfp8e4m3_abf16_forward_varlen--infer_tmix_wkv_prepare_wfp8e4m3_afp8e4m3_forward_varlen). Both operators accept BF16 or FP32 `wkv_output` and head sizes of 64, 128, or 256.

- **`infer_tmix_readout_wfp8e4m3_abf16_forward_varlen`**: computes the BF16 prelinear activation and runs the fused-dequant FP8 E4M3 weight × BF16 activation output projection with FP32 accumulation and epilogue scaling. Recommended for small-batch decode.
- **`infer_tmix_readout_wfp8e4m3_afp8e4m3_forward_varlen`**: fuses head LN, RKV residual, gating, and per-token FP8 E4M3 quantization across all `C` channels in one TileLang kernel (saving the BF16 activation only when a LoRA/NoRA adapter is provided), then executes FP8 E4M3 matrix multiplication with FP32 accumulation. Recommended for prefill and large-batch decode.
- **Returns** a BF16 tensor of shape `[N, C]`, including the optional adapter update.

---

### `infer_cmix_forward_varlen`

```python
infer_cmix_forward_varlen(
    x: torch.Tensor,
    res: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    x_k: torch.Tensor,
    key_weight: torch.Tensor,
    value_weight: torch.Tensor,
    *,
    shift_state_pool: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state_indices: torch.Tensor,
    max_seqlen: int | None = None,
    eps: float = 1e-05,
    validated_metadata: object | None = None,
    deterministic: bool = False,
    key_lora_a: torch.Tensor | None = None,
    key_lora_b: torch.Tensor | None = None,
    value_lora_a: torch.Tensor | None = None,
    value_lora_b: torch.Tensor | None = None,
    key_lora_scale: float = 1.0,
    value_lora_scale: float = 1.0,
    key_use_nora: bool = False,
    value_use_nora: bool = False,
    save_normalized: torch.Tensor | None = None,
    spec_state_indices: torch.Tensor | None = None,
    prev_accepted_idx: torch.Tensor | None = None,
    seq_accepted_lens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]
```

Full ChannelMix island: `res/ln` → 1-way TokenShift → key projection → ReLU² → value projection.

| Parameter | Shape | Dtype | Notes |
| --- | --- | --- | --- |
| `x, res` | `[N, C]` | `bfloat16` | Packed hidden and residual inputs. |
| `weight, bias, x_k` | `[C]` | `bfloat16` | LayerNorm parameters and TokenShift mix vector. |
| `key_weight` | `[F, C]` | `bfloat16` | Key projection weight. |
| `value_weight` | **`[F, C]`** | `bfloat16` | **Runtime layout** (transposed relative to training's `[C, F]`). |
| `shift_state_pool` | `[slots, C]` | `bfloat16` | **Mutated in place** for active slots. Must not alias projection weights/adapters. |
| `cu_seqlens`, `state_indices`, `validated_metadata`, `save_normalized` | — | — | Same contract as `infer_tmix_postnorm_tokenshift_forward_varlen`. |
| `key_lora_*`, `value_lora_*` | — | — | See [LoRA / NoRA Contract](#shared-lora--nora-adapter-contract) (`value_lora_a: [R, F]`, `value_lora_b: [C, R]`). |

- **Returns** (2-tuple of `bfloat16 [N, C]`): `(res_out, cmix_out)`.

### `infer_cmix_postnorm_tokenshift_forward_varlen`

```python
infer_cmix_postnorm_tokenshift_forward_varlen(
    x, res, weight, bias, x_k, router_weight, top_k,
    *, shift_state_pool, cu_seqlens, state_indices,
    e_score_correction_bias=None, routed_scaling_factor=1.0, norm_topk_prob=True,
    max_seqlen=None, eps=1e-5, validated_metadata=None, save_normalized=None,
    quantize_fp8=False,
    spec_state_indices=None, prev_accepted_idx=None, seq_accepted_lens=None,
)
```

Applies `res` addition, post-attention LN, and one-way TokenShift to packed RWKV-7S tokens. Each active slot receives its sequence's final normalized BF16 row. The res sum, normalized rows, and TokenShift rows round to BF16 at the same points during single-token decode and packed prefill.

| Argument | Shape and dtype | Details |
| --- | --- | --- |
| `x, res` | BF16 `[N, C]` | Packed hidden and residual inputs. |
| `weight, bias, x_k` | BF16 `[C]` | LN affine parameters and TokenShift mix. |
| `router_weight` | FP32 or BF16 `[E, C]` | Dense router in `[out, in]` layout. Router logits use FP32 arithmetic even when the caller enables TF32 matmul. |
| `top_k`, `e_score_correction_bias` | Integer in `[1, E]`, optional FP32 `[E]` | Rank experts by sigmoid score plus correction bias. The returned weights use the sigmoid scores. |
| `norm_topk_prob`, `routed_scaling_factor` | Boolean, float | Optionally divide selected scores by their sum plus `1e-20`, then multiply by the scaling factor. |
| `shift_state_pool`, `cu_seqlens`, `state_indices`, `validated_metadata` | BF16 `[slots, C]`, int32 `[B+1]`, int32 `[B]`, optional ticket | See [Packed Metadata Tickets](#packed-metadata-tickets). The pool must have separate storage from the inputs. |
| `save_normalized` | Optional BF16 `[N, C]` | Receives the normalized rows. Its storage must be separate from other arguments. |
| `quantize_fp8` | Boolean | Also emit E4M3 TokenShift rows and their dynamic scales. |

Returns `(res_out, normed, flat, topk_weights, topk_indices, flat_fp8, flat_scale)`. The first three tensors are BF16 `[N, C]`. Routing weights are FP32 `[N, top_k]` and expert indices are int64 `[N, top_k]` in descending corrected-score order. Ties prefer lower expert indices. With `quantize_fp8=True`, the last two tensors are E4M3 `[N, C]` and FP32 `[N, 1]`. Both are `None` by default.

With a live ticket, inactive rows carry NaNs in the BF16 outputs, zero routing weights, and expert index `0`. When FP8 output is enabled, inactive rows carry zero E4M3 values and a finite positive scale of `1e-12 / 448`. An invalid live ticket applies the same padding to all rows. Only valid active rows update the state pool and the optional `save_normalized` buffer.

### cmix_grouped_nvfp4_layout / cmix_grouped_nvfp4_mm / cmix_grouped_lora_down

Compute the layout once per routing decision from sorted expert IDs and int32 group offsets.
For inference pass the unsorted token-major IDs and the number of experts.
Up to 256 assignments and 256 experts fit in a single block for the histogram and prefix sum.
Each expert block contains 16 slots.
The layout contains padded group offsets, row and scale-row indices, the reverse slot mapping
and the expert for each block. The scales use the SM12x swizzled 128-row layout.

The frozen projection uses FlashInfer per-token NVFP4 quantization and a packed E2M1 weight bank,
E4M3 block scales and FP32 per-expert scales. Set top_k for the up projection to reuse a token's
codes across its slots. The learner uses a transposed bank for the input gradient.

Pass the up epilogue's `(frozen, split, rescale)` tuple to `cmix_grouped_lora_down`.
The epilogue computes the change in squared ReLU before rounding the frozen activation.
It scales the change by a power of two per routed row and splits it into two FP16 components.
The down kernel reuses each packed weight tile for the frozen projection and both components.
The frozen projection uses W4A4 for NVFP4 or W8A16 for FP8. The LoRA factors and rank
projection stay in FP32. The kernel accumulates the activation change and LoRA expansion
in FP32 before adding them to the frozen output.

### `infer_cmix_routed_lora_bf16`

```python
infer_cmix_routed_lora_bf16(
    x, base, a, b, sorted_slots, block_expert, num_post_pad,
    *, block_size: int, top_k: int, scaling: float, relu_squared: bool,
    fp32_output: bool = False,
) -> torch.Tensor
```

Adds each routed expert's LoRA update to a precomputed FP32 projection, including projections from BF16 or FP8 weights. By default this inference operator returns BF16 `[T * top_k, N]` in original slot order and has no autograd support. Here `T` counts input rows and `N` is the output width.

| Argument | Shape and dtype | Details |
| --- | --- | --- |
| `x` | BF16 `[T, K]` | Input to the adapter. |
| `base` | FP32 `[T * top_k, N]` | Base projection in slot order with weight scales already applied. |
| `a`, `b` | BF16 `[E, R, K]`, `[E, N, R]` | Separate rank-`R` adapter for each expert. |
| `sorted_slots` | int32 `[capacity]` | Original slot IDs grouped by expert. |
| `block_expert` | int32 `[ceil(capacity / block_size)]` | Expert ID per block of 16, 32, 64 or 128 rows. |
| `num_post_pad` | int32 `[1]` | Number of sorted rows including expert padding. |

All tensors must be contiguous on the same CUDA device. Pass the routing tensors from FlashInfer 0.7.2.post1 `flashinfer.fused_moe.cutile.moe._permute`. For each `m < num_post_pad[0]`, let `s = sorted_slots[m]` and `e = block_expert[m // block_size]`. Each slot in `[0, T * top_k)` occurs once. Larger IDs mark padding.

Both projections use BF16 MMA with FP32 accumulation in reduction order, without split-K. Compute `h = bf16(x[s // top_k] @ a[e].T)`, then `y = bf16(base[s] + fp32(h @ b[e].T) * scaling)` with a floating-point LoRA scale.

- For the up projection, pass the router's `top_k` and `relu_squared=True` to write `bf16(relu(fp32(y)) ** 2)` to `out[s]`.
- For the down projection, reuse the routing tensors with one input row per slot, `top_k=1` and `relu_squared=False` to write `y` to `out[s]`.

Warm up the operator before CUDA Graph capture. Routing metadata stays on the GPU and can change in place between replays at fixed capacity.

With `fp32_output=True` the addition, optional ReLU² and output stay in FP32. The intermediate `h` remains BF16.

### `infer_cmix_routed_lora_nvfp4`

```python
infer_cmix_routed_lora_nvfp4(
    x, weight, weight_scale, weight_global_scale, a, b, sorted_slots, block_expert, num_post_pad,
    *, block_size: int, top_k: int, scaling: float, relu_squared: bool,
    fp32_output: bool = False, x_low: torch.Tensor | None = None, split_output: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]
```

Computes the base projection directly from packed NVFP4 weights. Use the same inputs, routing, BF16 output order, activation and graph capture conventions as [routed expert LoRA](#infer_cmix_routed_lora_bf16), with `block_size` 16 or 32 and both `N` and `K` divisible by 64. The optional contiguous BF16 `x_low` has the same shape and device as `x`. The kernel projects both parts with the same decoded weight, adds the two FP32 accumulators before global scaling, and uses only `x` for LoRA. For the down projection pass `x = activated.bfloat16()` and `x_low = (activated - x).bfloat16()`.

With `relu_squared=True`, `split_output=True` returns the BF16 pair directly from the activation epilogue. It is mutually exclusive with `fp32_output=True`.

Three contiguous CUDA tensors on the same device as `x` replace `base`.

| Argument | Shape and dtype | Details |
| --- | --- | --- |
| `weight` | uint8 `[E, N, K // 2]` | Two E2M1 codes per byte, even K in the low nibble. |
| `weight_scale` | FP8 E4M3FN `[E, ceil(N / 128), K // 64, 32, 16]` | One scale per 16 weights. Pad the scale rows to a multiple of 128 before the FlashInfer 128×4 swizzle. Keep `weight` and `b` at exactly `N` rows. |
| `weight_global_scale` | FP32 `[E]` | Per-expert multiplier applied after the K reduction. |

For expert `e`, row `n` and column `k`, the BF16 MMA weight is `bf16(E2M1(code) * weight_scale[e, n // 128, k // 64, n % 32, (n % 128 // 32) * 4 + k // 16 % 4])`. The first kernel computes the same BF16 `h` as above. The second decodes one weight tile at a time, accumulates the base and LoRA B projections in FP32 registers without split-K, and rounds `base_acc * weight_global_scale[e] + delta_acc * scaling` to BF16 before optional ReLU². It needs no FP32 base output buffer.

### `infer_cmix_rosa_forward_varlen`

```python
prepare_cmix_rosa_state(max_slots, max_seqlen, *, device="cuda")
infer_cmix_rosa_forward_varlen(
    input_ids, *, state, cu_seqlens, state_indices, max_seqlen=None,
    validated_metadata=None, spec_state_indices=None, prev_accepted_idx=None,
    seq_accepted_lens=None, commit=True,
) -> torch.Tensor
```

Returns CUDA int64 `[N]` successor IDs from contiguous CUDA int32 or int64 `input_ids[N]`. At each token, ROSA finds the longest suffix that ends at an earlier position in the same sequence. Ties favor the most recent endpoint. It returns the token after that endpoint, or `-1` when no earlier suffix matches.

The state handle owns CUDA int32 `tokens[slots, capacity]` and `lengths[slots]`. Inference IDs stored in the history must fit in int32. The capacity passed to `prepare_cmix_rosa_state` includes committed history plus the new tokens processed by inference. The optional `max_seqlen` passed to inference describes the packed input chunk as in the metadata ticket.

Standard inference appends the input tokens and commits their lengths. With `commit=False`, it stages the tokens without changing lengths. The two [speculative state modes](#speculative-state-modes) require `commit=True` and commit their selected state directly. Inactive graph padding returns `-1`.

- `state.memory_layout` reports the per-slot token and length storage, private and fixed workspace bytes, and total allocation.
- `state.reset_slots_(indices)` clears the selected lengths.
- `state.copy_slots_(source, source_indices, destination_indices, *, validated_metadata=None)` copies committed prefixes between pools with the same sequence capacity. A live ticket limits the copy to active rows. In-place copies support overlapping source and destination sets.
- `state.advance_slots_(indices, delta_lengths, *, num_active_sequences=None)` adjusts committed lengths in place. A positive delta commits staged tokens, and a negative delta rewinds to an earlier prefix. The resulting lengths must be within `[0, capacity]`.

### `infer_cmix_deepembed_rosa_forward_varlen`

```python
infer_cmix_deepembed_rosa_forward_varlen(
    routed_out, shared_out=None,
    *, normed=None, input_ids=None, s_emb=None, s1=None, s2=None, s0=None,
    rosa_tokens=None, rosa_emb=None, rosa_proj=None, residual=None,
)
```

Starts from BF16 or FP32 `routed_out [N, C]` and adds optional BF16 `shared_out [N, C]`. It applies the DeepEmbed multiplier, adds the ROSA projection, then adds an optional residual of shape [N, C] in BF16 or the routed dtype. BF16 routes preserve per-stage rounding. FP32 routes use FP32 arithmetic through the residual addition. The output follows the residual dtype and defaults to BF16 when the residual is absent.

| Optional group | Inputs |
| --- | --- |
| DeepEmbed | BF16 `normed [N, C]`, int32 or int64 `input_ids [N]`, BF16 `s_emb [V, R*R]` or `[V, R, R]`, `s1 [C, R]`, `s2 [R, C]`, and `s0 [C]`. The multiplier is `bmm((normed @ s1)[:, None], s_emb[input_ids].view(N, R, R)).squeeze(1) @ s2 + s0`. |
| ROSA | int32 or int64 `rosa_tokens [N]`, BF16 `rosa_emb [V_rosa, D_rosa]`, and BF16 `rosa_proj [C, D_rosa]`. Negative token IDs contribute zero. In-range IDs select an embedding row for projection. |

Provide all tensors in a group to enable that group. DeepEmbed IDs are in `[0, V)`, and nonnegative ROSA IDs are in `[0, V_rosa)`.

---

### `infer_post_norm_output_forward_varlen`

```python
infer_post_norm_output_forward_varlen(
    x: torch.Tensor,
    res: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    eps: float = 1e-05,
) -> torch.Tensor
```

Computes ln of the residual sum with FP32 statistics. Both inputs use the same dtype, BF16 or FP32. The normalized output uses BF16.

- **Inputs**: `x, res: bfloat16 [..., C]`; `weight, bias: bfloat16 [C]`.
- **Returns**: `bfloat16 [..., C]`.

---

### `infer_head_linear_all_forward_varlen`

```python
infer_head_linear_all_forward_varlen(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    lora_a: torch.Tensor | None = None,
    lora_b: torch.Tensor | None = None,
    lora_scale: float = 1.0,
    use_nora: bool = False,
) -> torch.Tensor
```

Projects packed BF16 hidden states to FP32 vocabulary logits using the exact training forward.

- **Inputs**: `x: bfloat16 [N, C]`; `weight: bfloat16 [V, C]`; optional `lora_a [R, C]`, `lora_b [V, R]`.
- **Returns**: `float32 [N, V]`.

---

### `setup_sampling_states` & `infer_sampling_forward_varlen`

```python
setup_sampling_states(seed: int, num_slots: int) -> torch.Tensor

infer_sampling_forward_varlen(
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
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]
```

Persistent Philox RNG initialization and fused sampling with additive per-slot penalties.

| Parameter | Shape | Dtype | Notes |
| --- | --- | --- | --- |
| `logits` | `[B, V]` | `float32` | `V` must satisfy `0 < V <= 1_048_576` and `V % 4 == 0`. |
| `penalties` | `[num_slots, V]` | `float32` | **Mutated in place** for active slots. Initialize to positive zero. Negative zero marks a seen token. Only the accumulated frequency penalty decays toward zero. |
| `states` | `[num_slots, ...]` | `int8` | **Mutated in place**; allocated by `setup_sampling_states(seed, num_slots)`. |
| `slot_indices` | `[B]` | `int32` | Unique in-range slot indices. |
| `presence_penalty`, `frequency_penalty`, `penalty_decay`, `temperature`, `top_p` | scalar `float` or `[B]` | `float32` | Per-request or broadcast controls. **`frequency_penalty` is an additive increment** (not a multiplicative repetition penalty). |
| `top_k` | scalar `int` or `[B]` | `int32` | `<= 0` disables top-k filtering. |
| `min_p` | scalar `float` or `[B]` | `float32` | Clamped to `[0, 1]`. Drops probabilities below `min_p` times the row maximum, then renormalizes before top-k and top-p. |
| `return_processed_logprobs` | scalar | `bool` | Returns the full processed distribution in natural log space. |
| `sample_capacity`, `num_active_samples` | `int`, 1-element `[1]` | `int32` | Optional pair for live CUDA Graph capture (`sample_capacity == B`). Must be provided together. |

By default, returns sampled token IDs as CUDA `int32 [B]`. With
`return_processed_logprobs=True`, returns `(sampled, processed_logprobs)`
with contiguous CUDA `float32 [B, V]` log-probabilities computed before the
penalty update. Stochastic rows include temperature and all filters, including
fractional top-k or top-p boundary mass. At zero temperature, sampling takes
the lowest-index argmax and the returned distribution is the unscaled,
penalty-adjusted log-softmax. Caller-masked entries in greedy rows have
`-inf` log-probability, with a uniform distribution if all entries are masked.
Inactive rows and batches with invalid metadata return token ID `-1` and
`-inf` throughout the corresponding log-probability rows.

---

## Training

Differentiable training operators support autograd, frozen base weights, and `torch.compile(fullgraph=True)`.

### `pretrain_tmix_tokenshift_bf16`

```python
pretrain_tmix_tokenshift_bf16(
    x: torch.Tensor,
    x_r: torch.Tensor,
    x_w: torch.Tensor,
    x_k: torch.Tensor,
    x_v: torch.Tensor,
    x_a: torch.Tensor,
    x_g: torch.Tensor,
    *,
    initial_shift: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    return_final_state: bool = False,
) -> tuple[torch.Tensor, ...]
```

Differentiable six-way TokenShift supporting dense (`[B, T, C]`, `cu_seqlens=None`) or packed (`[N, C]`, `cu_seqlens: int32 [B + 1]`) inputs.

- **`initial_shift`**: Optional differentiable BF16 `[B, C]` (defaults to zeros).
- **Returns**: `(r, w, k, v, a, g)` matching `x.shape`; appends `final_shift: bfloat16 [B, C]` when `return_final_state=True`.

---

### `pretrain_tmix_projection_bf16`

```python
pretrain_tmix_projection_bf16(inputs: torch.Tensor, weight: torch.Tensor) -> torch.Tensor
```

Projects BF16 `inputs [..., C]` with BF16 `weight [O, C]` and returns BF16 `[..., O]`. The projection preserves all leading dimensions and supports gradients for both operands. Use the same call in training, prefill and decode to preserve each row's FP32 accumulation order across batch sizes.

For separate K/V projections, pass the projected key and value to [TMix WKV Prepare from K/V](#pretrain_tmix_wkv_prepare_from_kv_bf16).

---

### `pretrain_tmix_wkv_prepare_bf16`

```python
pretrain_tmix_wkv_prepare_bf16(
    x_r: torch.Tensor,
    x_w: torch.Tensor,
    x_k: torch.Tensor,
    x_v: torch.Tensor,
    x_a: torch.Tensor,
    x_g: torch.Tensor,
    receptance_weight: torch.Tensor,
    key_weight: torch.Tensor,
    value_weight: torch.Tensor,
    w0: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    a0: torch.Tensor,
    a1: torch.Tensor,
    a2: torch.Tensor,
    g1: torch.Tensor,
    g2: torch.Tensor,
    k_k: torch.Tensor,
    k_a: torch.Tensor,
    *,
    v_first: torch.Tensor | None = None,
    v0: torch.Tensor | None = None,
    v1: torch.Tensor | None = None,
    v2: torch.Tensor | None = None,
    receptance_lora_a: torch.Tensor | None = None,
    receptance_lora_b: torch.Tensor | None = None,
    key_lora_a: torch.Tensor | None = None,
    key_lora_b: torch.Tensor | None = None,
    value_lora_a: torch.Tensor | None = None,
    value_lora_b: torch.Tensor | None = None,
    receptance_lora_scale: float = 1.0,
    key_lora_scale: float = 1.0,
    value_lora_scale: float = 1.0,
    receptance_use_nora: bool = False,
    key_use_nora: bool = False,
    value_use_nora: bool = False,
    head_size: int = 64,
) -> tuple[torch.Tensor, ...]
```

Differentiable WKV preparation matching inference bitwise at every BF16 edge.

- **Inputs**: `x_*` have shape `[B, T, C]` or `[N, C]` (`bfloat16`); dense R/K/V weights are `[C, C]`; **low-rank weights use training `[in, out]` layout** (`w1, a1, g1, v1: [C, R]`; `w2, a2, g2, v2: [R, C]`); `w0, a0, v0, k_k, k_a: [C]`.
- **Returns** (8-tuple matching `x_r.shape`): `(r, decay_logits, key, value, recurrent_a, recurrent_b, gate, v_first)` with `w0` already added into `decay_logits`.

---

### `pretrain_tmix_wkv_prepare_from_kv_bf16`

```python
pretrain_tmix_wkv_prepare_from_kv_bf16(
    key, value, x_w, x_a, x_g, w0, w1, w2, a0, a1, a2, g1, g2, k_k, k_a,
    *, x_v=None, v_first=None, v0=None, v1=None, v2=None, head_size=64,
) -> tuple[torch.Tensor, ...]
```

Runs WKV7 preparation (WAG/WAGV low-rank branches, VRes, and KK/A preparation) from preprojected `key` and `value`, omitting the dense R/K/V projections so callers can supply their own projections (such as TransformerEngine quantized linears) and pass receptance directly to the recurrence.

- `key`, `value`, `x_w`, `x_a`, and `x_g` are contiguous CUDA BF16 tensors of the same shape `[B, T, C]` or `[N, C]`. The low-rank matrices use training layout `[C, R]` and `[R, C]`, with independent ranks for each control. Bias and key-control vectors have shape `[C]`. `head_size` is `64`, `128`, or `256` and must divide `C`.
- For later layers supply `v_first` and the complete group `x_v`, `v0`, `v1`, `v2`. `x_v` is the shifted input to the value-control projection and has the same shape as `value`. For the first layer omit all five arguments.
- Returns `(decay_logits, key, value, recurrent_a, recurrent_b, gate, v_first)`, corresponding to outputs `[1:]` of `pretrain_tmix_wkv_prepare_bf16`. On the first layer the last output is the input `value`. Decay logits already include `w0`.

---

### `pretrain_tmix_wkv7_recurrent_bf16`

```python
pretrain_tmix_wkv7_recurrent_bf16(
    r: torch.Tensor,
    w: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    head_size: int = 64,
    initial_state: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    return_final_state: bool = False,
    scale: float = 1.0,
    decay_bias: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]
```

Differentiable RWKV-7 recurrence with functional (non-mutated) FP32 state.

| Mode | Input Shapes (`r, w, k, v, a, b`) | `cu_seqlens` | `initial_state` |
| --- | --- | --- | --- |
| **Dense** | `bfloat16 [B, T, C]` | `None` | Optional `float32 [B, H, D, D]` (`H = C // head_size`) |
| **Packed** | `bfloat16 [N, H, D]` | `int32 [B + 1]` | Optional `float32 [B, H, D, D]` |

- **Returns**: `bfloat16` output matching `r.shape`, or `(output, final_state)` (`float32 [B, H, D, D]`) when `return_final_state=True`.

---

### `rl_infctx_tmix_wkv7_recurrent_bf16`

```python
rl_infctx_tmix_wkv7_recurrent_bf16(
    r: torch.Tensor,
    decay_logits: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    state_pool: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state_indices: torch.Tensor | None = None,
    scale: float = 1.0,
    decay_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]
```

Differentiable packed recurrence over a slot-indexed FP32 state pool for RL and infinite-context training.

- **Inputs**: `r, decay_logits, k, v, a, b: bfloat16 [N, H, D]`; `state_pool: float32 [slots, H, D, D]`; `cu_seqlens: int32 [B + 1]`; optional unique `state_indices: int32 [B]`.
- **Returns**: `(output, final_state_pool)` (`bfloat16 [N, H, D]`, `float32 [slots, H, D, D]`). Unselected slots remain unchanged; gradients flow through inputs and state pool.

---

### `pretrain_tmix_readout_bf16`

```python
pretrain_tmix_readout_bf16(
    x: torch.Tensor,
    r: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    residual_scale: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    g: torch.Tensor,
    *,
    head_size: int = 64,
    output_weight: torch.Tensor | None = None,
    output_lora_a: torch.Tensor | None = None,
    output_lora_b: torch.Tensor | None = None,
    output_lora_scale: float = 1.0,
    output_use_nora: bool = False,
) -> torch.Tensor
```

Differentiable head LayerNorm, RKV residual, output gate, and optional output projection.

- **Inputs**: `x: bfloat16/float32 [B, T, C]`; `r, k, v, g: bfloat16 [B, T, C]`; `residual_scale: bfloat16 [H, D]` or `[C]`; `weight, bias: bfloat16 [C]`; optional `output_weight: bfloat16 [C, C]` (required if `output_lora_*` is passed).
- **Returns**: `bfloat16 [B, T, C]`.

---

### `pretrain_cmix_bf16`

```python
pretrain_cmix_bf16(
    x: torch.Tensor,
    x_k: torch.Tensor,
    key_weight: torch.Tensor,
    value_weight: torch.Tensor,
    *,
    initial_shift: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    return_final_state: bool = False,
    key_lora_a: torch.Tensor | None = None,
    key_lora_b: torch.Tensor | None = None,
    value_lora_a: torch.Tensor | None = None,
    value_lora_b: torch.Tensor | None = None,
    key_lora_scale: float = 1.0,
    value_lora_scale: float = 1.0,
    key_use_nora: bool = False,
    value_use_nora: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]
```

Differentiable ChannelMix on dense (`[B, T, C]`) or packed (`[N, C]` with `cu_seqlens`) inputs.

- **Weights**: `key_weight: bfloat16 [F, C]`; **`value_weight: bfloat16 [C, F]`** (training layout, transposed relative to inference).
- **Returns**: `bfloat16` matching `x.shape`, or `(output, final_shift)` (`bfloat16 [B, C]`) when `return_final_state=True`.

---

### `pretrain_cmix_shared_experts_bf16`

```python
pretrain_cmix_shared_experts_bf16(
    mixed: torch.Tensor, up_weight: torch.Tensor, down_weight: torch.Tensor,
) -> torch.Tensor
```

Pass already shifted BF16 rows `mixed [N, C]` to the shared experts. Training, prefill and decode use the same BF16 weights `up_weight [F, C]` and `down_weight [C, F]`. The operator applies the up projection, ReLU² and the down projection, rounding to BF16 after each step. It returns BF16 `[N, C]` and supports gradients for all three inputs.

For dense [CMix TokenShift](#pretrain_cmix_tokenshift_bf16) output, flatten the batch and time dimensions before this call. The shared experts leave the shift state untouched.

---

### `pretrain_cmix_tokenshift_bf16`

```python
pretrain_cmix_tokenshift_bf16(
    x, x_k, *, initial_shift=None, cu_seqlens=None, return_final_state=False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]
```

Produces the mixed input to routed and shared experts. The shift computes `bf16(x + (previous - x) * x_k)` with FP32 arithmetic. `x` is contiguous CUDA BF16 and `x_k` has `C` BF16 elements on the same device.

- Dense `x` of shape `[B, T, C]` uses implicit sequence boundaries. Packed `x` of shape `[N, C]` requires contiguous CUDA `int32` or `int64` `cu_seqlens` of shape `[B + 1]`. The operator checks boundaries on the device. Repeated offsets represent empty sequences.
- `initial_shift` is optional contiguous CUDA BF16 `[B, C]` and defaults to zero. The result has the shape of `x`. With `return_final_state=True` the operator returns `(mixed, final_shift)`, where `final_shift` contains the last input of each sequence and carries the initial state through empty sequences.

---

### `pretrain_cmix_router_bf16`

```python
logits, weights, indices = pretrain_cmix_router_bf16(
    flat, weight, bias, top_k, routed_scale, normalize,
)
```

Pass contiguous CUDA tensors on one device. The mixed rows `flat` are BF16
`[N, C]`, the router `weight` is FP32 `[E, C]`, and the correction `bias` is
FP32 `[E]` or `None`. Training, packed prefill and decode use the same FP32
dot-product order regardless of batch size, autocast or TF32 settings.

The router returns raw FP32 `logits [N, E]`, FP32 `weights [N, top_k]` and
int64 `indices [N, top_k]`. It selects `1 <= top_k <= E` experts in descending
order of `sigmoid(logits) + bias`, breaking ties by lower expert ID. With
`normalize=True`, each selected sigmoid score is divided by the sum of the
selected scores plus `1e-20`. Both modes then multiply by `routed_scale`.
Gradients from logits and weights flow to `flat` and `weight`. The correction
bias participates only in discrete selection.

### `pretrain_cmix_rosa_forward`

```python
pretrain_cmix_rosa_forward(input_ids, *, cu_seqlens=None) -> torch.Tensor
```

Computes exact ROSA successor IDs for CUDA int32 or int64 input. Pass dense `[B, T]` input for independent sequences, or packed `[N]` or `[1, N]` input with CUDA int32 `cu_seqlens[B + 1]`. The CUDA int64 result has the same shape as the input.

### `pretrain_cmix_deepembed_rosa_bf16`

```python
pretrain_cmix_deepembed_rosa_bf16(
    routed_out, shared_out=None, *, normed=None, input_ids=None,
    s_emb=None, s1=None, s2=None, s0=None,
    rosa_tokens=None, rosa_emb=None, rosa_proj=None, residual=None,
) -> torch.Tensor
```

Applies the RWKV-7S ChannelMix epilogue to routed expert output and optionally shared expert output. Activations and weights are CUDA BF16 on the same device except that `routed_out` also accepts FP32. `routed_out`, `shared_out`, `normed`, and `residual` are contiguous and use the same `[B, T, C]` or `[N, C]` shape. Supply each optional group in full.

| Group | Inputs |
| --- | --- |
| DeepEmbed | `normed`, `input_ids`, `s_emb` of shape `[V, R*R]` or `[V, R, R]`, `s1: [C, R]`, `s2: [R, C]`, `s0: [C]` |
| ROSA | `rosa_tokens`, `rosa_emb: [V_rosa, D_rosa]`, `rosa_proj: [C, D_rosa]` |

Both ID tensors are CUDA `int32` or `int64` with shape `[B, T]` or `[N]`. DeepEmbed requires IDs in `[0, V)`. Negative ROSA IDs contribute zero and nonnegative IDs must be less than `V_rosa`. Backward accumulates contributions from repeated IDs into the same embedding row.

Training, packed prefill and decode share the epilogue. It adds shared output, multiplies by the DeepEmbed scale, adds ROSA, then adds the optional residual. The DeepEmbed and ROSA projections use BF16. The routed path keeps the dtype of `routed_out` until the final store. FP32 routes accept an FP32 residual and preserve it through the following ln. The normalized activations use BF16. DeepEmbed separately rounds the `ss @ s2` projection and the subsequent addition of `s0`. The output is contiguous in the residual dtype (default BF16) matching `routed_out.shape`. With every optional input omitted it returns a differentiable copy. Backward recomputes the base and scale from caller inputs, retaining only the two `[N, R]` DeepEmbed intermediates as extra saved activations.

---

### `pretrain_head_linear_bf16`

```python
pretrain_head_linear_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    lora_a: torch.Tensor | None = None,
    lora_b: torch.Tensor | None = None,
    lora_scale: float = 1.0,
    use_nora: bool = False,
) -> torch.Tensor
```

Differentiable projection from `x: bfloat16 [..., C]` and `weight: bfloat16 [V, C]` to `float32 [..., V]` logits.

---

### `pretrain_head_logprob_stats`

```python
pretrain_head_logprob_stats(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]
```

For contiguous CUDA FP32 logits of shape `[N, V]`, returns `(maximum, logsum)` as two contiguous FP32 tensors of shape `[N]` on the same device. Each row's `logsum` is the log of the sum of exponentials **after subtracting the row maximum**. Masked entries set to `-inf` contribute zero.

A fully masked row returns `(-inf, -inf)`. Each row must contain at least one finite logit to compute normalized log-probabilities.

```python
maximum, logsum = flashrwkv2.pretrain_head_logprob_stats(logits)
selected = logits.gather(1, targets[:, None]).squeeze(1)
logprob = (selected - maximum) - logsum
```

Use this subtraction order to match the negative per-token loss from [chunked head CE](#pretrain_head_ce_bf16) for the same logits and valid targets. Both paths use the same 1024-column reduction tiles, including the final partial tile. The statistics call reads existing logits directly and needs only per-tile intermediate statistics. Chunked CE continues to project the vocabulary in slices of up to 16384 columns.

This forward-only operator supports CUDA Graph capture after warmup. Callers that need gradients through normalization supply the corresponding backward pass.

---

### `pretrain_head_ce_bf16`

```python
pretrain_head_ce_bf16(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    chunk_rows: int = 128,
    backward_chunk_rows: int | None = None,
    lora_a: torch.Tensor | None = None,
    lora_b: torch.Tensor | None = None,
    lora_scale: float = 1.0,
    use_nora: bool = False,
) -> torch.Tensor
```

Memory-bounded chunked LM head projection + per-token FP32 cross-entropy loss.

| Parameter | Shape | Dtype | Notes |
| --- | --- | --- | --- |
| `hidden` | `[B, T, C]` | `bfloat16` | Final normalized hidden states. |
| `weight` | `[V, C]` | `bfloat16` | LM head weight (arbitrary `V >= 1`). |
| `targets` | `B * T` elements | `int64` | Values in `[0, V)` or `-100` (ignored: zero loss and zero gradient). |
| `chunk_rows` | `int > 0` (default `128`) | — | Max rows materialized per forward chunk. |
| `backward_chunk_rows` | `int > 0 \| None` | — | Max rows per backward chunk (defaults to `chunk_rows`). |

- **Returns**: `float32` per-token cross-entropy matching `targets.shape`.

---

### `pretrain_l2wrap_ce_bf16`

```python
pretrain_l2wrap_ce_bf16(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor
```

Computes scalar FP32 mean cross-entropy with the `train_temp` L2Wrap logit regularization term in backward.

- **Inputs**: `logits: bfloat16/float32 [..., V]`; `targets: int64` with one entry in `[0, V)` per row.
- **Returns**: Scalar `float32` mean cross-entropy loss.

---

### `pretrain_head_l2wrap_ce_bf16`

```python
pretrain_head_l2wrap_ce_bf16(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    chunk_rows: int = 4096,
    lora_a: torch.Tensor | None = None,
    lora_b: torch.Tensor | None = None,
    lora_scale: float = 1.0,
    use_nora: bool = False,
) -> torch.Tensor
```

Memory-bounded chunked LM head projection + `train_temp` L2Wrap cross-entropy for RWKV's 65,536-token vocabulary.

- **Inputs**: `hidden: bfloat16 [B, T, C]`; `weight: bfloat16 [65536, C]`; `targets: int64` in `[0, 65536)` with `B * T` elements; `chunk_rows: int > 0`.
- **Returns**: Scalar `float32` mean cross-entropy loss.

---

### `torch.compile(fullgraph=True)` & Packed `cu_seqlens`

- Differentiable training operators use `torch.library.custom_op` to call the same TileLang forward and backward kernels in compiled graphs. Use `emulate_precision_casts` to preserve BF16 rounding in surrounding Inductor operations.

  ```python
  compiled_model = torch.compile(
      model, fullgraph=True, options={"emulate_precision_casts": True},
  )
  ```

- Packed `cu_seqlens` in training must be contiguous CUDA `int32 [B + 1]`, starting at `0`, non-decreasing, and ending at total tokens `N`. CMix TokenShift also accepts `int64 [B + 1]`. Violations fail via asynchronous device assertion (`torch._assert_async`), which invalidates the CUDA context and requires restarting the process.

---

## Execution Configuration

- **Deterministic Hardware Tiles**: SM89 (RTX 4090, 128 SMs) and SM120 (PRO 6000, 188 SMs) select projection tiles and D64 WKV prefetch settings deterministically from geometry, SM count, and shared memory capacity.
- **Bitwise-Guarded Tuning**: Every benchmark under `benchmarks/` supports `--tune`, verifying candidate outputs and states bitwise against the canonical kernel before measuring CUDA Graph replay latency.
- **Caches & Prewarming**:
  - `FLASHRWKV2_CACHE_DIR`: Native extension cache root (default `~/.cache/flashrwkv2`).
  - `TILELANG_CACHE_DIR`: TileLang compiled binary cache root.
  - `python -m flashrwkv2.compile`: Prewarms the metadata/sampling native extension and emits JSON `{"status": "compiled" | "cached", "target": "smXX", "cache_key": "...", "library": "..."}`.

See [Quickstart & Recipes](usr/quickstart.md) for end-to-end recipes, the [Serving & State Management Guide](usr/serving.md) for CUDA Graph patterns, and [Release Acceptance](dev/release.md) for release validation and publication.
