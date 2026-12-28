# Sampling: FP32 packed varlen inference

`infer_fp32_forward_varlen.cpp` registers
`setup_sampling_states` and
`sampling_forward_varlen`. Python inputs remain compact FP32
`[B,V]` logits, an explicit Philox slot pool, and unique int32 slot indices.
Scalar, per-request, and mixed controls share the same filtering algorithm.
The binding accepts each control as a variant of a host scalar or an
existing request tensor and passes the scalar or device pointer to the kernel.
Tensor controls stay live across CUDA Graph replays.

The CUDA implementation is adapted from [Rapid-Sampling revision
7da725adbb5afc5b92f6c53383c3999f6809860f](https://github.com/Triang-jyed-driung/Rapid-Sampling/blob/7da725adbb5afc5b92f6c53383c3999f6809860f/sampling.cu).
The imported algorithm uses three histogram passes over the 31 non-sign bits
of nonnegative FP32 probabilities, partitioned as `[10,10,11]`. Padded, sharded
histograms accumulate integer mass and token counts. In the probability pass,
`min_p` compares scaled logits against the maximum plus `log2(min_p)`.
Probabilities below that cutoff are zeroed before normalization and histogram
filtering. The cutoff treats equal
probabilities symmetrically by sharing a fractional boundary weight. `top_p=1`
disables the mass cutoff. Filtered probabilities are normalized and converted
to uint32 weights with a total near `4.26e9`; integer prefix scans and rejection
sampling avoid floating CDF rounding and modulo bias. Probabilities below one
quantization unit can become zero. Device arithmetic uses FP32 and integers.

Each active row uses one block. Probability and uint32 weight workspaces have shape `[B,V]`.
The optional processed log-probability output reuses the probability workspace.
Stochastic rows overwrite probabilities during the weight loop with normalized
log-probabilities that include fractional boundary compensation. Unfiltered
rows recover finite log-probabilities for finite logits that underflow in
probability space. Greedy rows write the unscaled, penalty-adjusted log-softmax
before updating penalties. Inactive rows and invalid batches fill the optional
output with `-inf`.
Slot validation runs on device.
Invalid metadata and inactive rows return `-1` before reading logits or
advancing RNG. Slot mapping selects both RNG and penalty storage. After a draw,
the penalty update follows [Rapid-Sampling 578f10e](https://github.com/Triang-jyed-driung/Rapid-Sampling/blob/578f10eea41763ed3441ee01569026fcbe1f506b/sampling.cu).
For presence `P`, frequency `F`, and decay `d`, the first draw stores `P + F`.
Every seen token updates to `fmaf(old, d, (1 - d) * P)` before adding `F`
if selected. FlashRWKV2 stores a zero result as `-0.f` so that `signbit`
preserves membership. Unseen, unselected tokens retain `+0.f`.

Zero temperature selects
the largest penalty-adjusted logit, breaking ties by the lowest token index,
without advancing RNG. Both scalar and live per-request controls use this rule. Other temperatures and top-p keep the existing
clamping behavior. CUDA Graph replay can change
active count, slots, logits, and per-request controls without recapture.

Single-row calls check the active count and slot range inside the sampling
kernel. They allocate no metadata status or
deduplication workspace and launch no separate validation kernel. Multi-row
calls validate the entire active batch before any state writes, using an
open-addressed Fibonacci hash table sized to the next power of two at least
twice the row capacity. The workspace and its initialization depend on row
capacity, not RNG pool size. Zero- or one-active-row validation skips table
initialization. Hash collisions use linear probing; duplicate active slots
reject the whole batch, while inactive tails are ignored.

The RNG storage layout and seeded reproducibility within a launch path remain
supported. Integer sampling changes the token sequence relative to the old
floating CDF implementation. Correctness tests cover fractional distributions,
ties, slot isolation, penalty updates, and graph
replay. Performance must be measured on the target GPU after correctness;
the upstream speedup is not a measured FlashRWKV2 speedup.

License provenance: the existing FlashRWKV2 adaptation carries MIT notices.
The referenced upstream revision contains no `LICENSE` file or SPDX license
declaration; its license is not supplied by the GitHub repository metadata.
The retained local notice does not establish an upstream license grant.
