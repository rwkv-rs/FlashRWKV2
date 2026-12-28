// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright contributors to Rapid-Sampling
// Adapted from Rapid-Sampling revision 7da725adbb5afc5b92f6c53383c3999f6809860f.
// Penalty decay follows 578f10eea41763ed3441ee01569026fcbe1f506b with a signed-zero seen marker.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <curand_kernel.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

namespace {

using RAND = curandStatePhilox4_32_10_t;
constexpr int RAND_SETUP_THREADS = 256;
struct HistogramLayout {
  int passes, max_bins;
  int widths[3], shifts[3];
  int shards = 2;
};

__device__ __forceinline__ float safe_float(float x) {
  return isnan(x) ? 0.f : (isinf(x) ? copysignf(FLT_MAX, x) : x);
}

template <typename T, bool Maximum>
__device__ __forceinline__ T warp_reduce(T value) {
  if constexpr (Maximum && std::is_same<T, float>::value) {
    unsigned bits = __float_as_uint(value);
    unsigned ordered = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    ordered = __reduce_max_sync(0xffffffff, ordered);
    return __uint_as_float((ordered & 0x80000000u) ? (ordered ^ 0x80000000u) : ~ordered);
  } else if constexpr (!Maximum && std::is_same<T, unsigned>::value) {
    return __reduce_add_sync(0xffffffff, value);
  } else {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1) {
      T other = __shfl_down_sync(0xffffffff, value, offset);
      if constexpr (Maximum)
        value = value > other ? value : other;
      else
        value += other;
    }
    return value;
  }
}

template <typename T, bool Maximum = false>
__device__ T block_reduce(T value, T* scratch) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  value = warp_reduce<T, Maximum>(value);
  if (lane == 0) scratch[warp] = value;
  __syncthreads();
  if (warp == 0) {
    T total = lane < blockDim.x / 32 ? scratch[lane] : T(0);
    if constexpr (Maximum) {
      if (lane >= blockDim.x / 32) {
        if constexpr (std::is_floating_point_v<T>)
          total = T(-INFINITY);
        else
          total = T(-FLT_MAX);
      }
    }
    total = warp_reduce<T, Maximum>(total);
    if (lane == 0) scratch[0] = total;
  }
  __syncthreads();
  T total = scratch[0];
  __syncthreads();  // Prevent a subsequent reduction from overwriting readers' data.
  return total;
}

template <typename T>
__device__ T block_scan(T value, T* scratch) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    T other = __shfl_up_sync(0xffffffff, value, offset);
    if (lane >= offset) value += other;
  }
  if (lane == 31) scratch[warp] = value;
  __syncthreads();
  if (warp == 0) {
    T total = lane < blockDim.x / 32 ? scratch[lane] : T(0);
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      T other = __shfl_up_sync(0xffffffff, total, offset);
      if (lane >= offset) total += other;
    }
    if (lane < blockDim.x / 32) scratch[lane] = total;
  }
  __syncthreads();
  if (warp) value += scratch[warp - 1];
  __syncthreads();
  return value;
}

__global__ void create_rng_kernel(RAND* states, unsigned long long seed, int64_t count) {
  int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) curand_init(seed, i, 0, states + i);
}

__device__ unsigned random_below32(RAND* state, unsigned total) {
  unsigned value = curand(state);
  unsigned high = __umulhi(value, total), low = value * total;
  if (low < total) {
    const unsigned cutoff = (0u - total) % total;
    while (low < cutoff) {
      value = curand(state);
      high = __umulhi(value, total);
      low = value * total;
    }
  }
  return high;
}

struct SamplingControls {
  float presence = 0.f, frequency = 0.f, decay = 1.f;
  float temperature = 1.f, top_p = 1.f, min_p = 0.f;
  int top_k = -1;
  const float *presences = nullptr, *frequencies = nullptr, *decays = nullptr;
  const float *temperatures = nullptr, *top_ps = nullptr, *min_ps = nullptr;
  const int* top_ks = nullptr;
};

__device__ __forceinline__ SamplingControls sampling_row_controls(SamplingControls controls,
                                                                  int row, int vocab_size) {
  controls.presence = controls.presences ? controls.presences[row] : controls.presence;
  controls.frequency = controls.frequencies ? controls.frequencies[row] : controls.frequency;
  controls.decay = controls.decays ? controls.decays[row] : controls.decay;
  const float temperature =
      controls.temperatures ? controls.temperatures[row] : controls.temperature;
  controls.temperature = temperature == 0.f ? 0.f : fminf(fmaxf(temperature, .001f), 1000.f);
  controls.top_k = controls.top_ks ? controls.top_ks[row] : controls.top_k;
  controls.top_p = fminf(fmaxf(controls.top_ps ? controls.top_ps[row] : controls.top_p, 0.f), 1.f);
  const float mp = controls.min_ps ? controls.min_ps[row] : controls.min_p;
  controls.min_p = isnan(mp) ? 0.f : fminf(fmaxf(mp, 0.f), 1.f);
  if (controls.top_k <= 0 || controls.top_k > vocab_size) controls.top_k = vocab_size;
  if (controls.top_p == 0.f) {
    controls.top_k = 1;
    controls.top_p = 1.f;
  }
  return controls;
}

__device__ __forceinline__ void update_sampling_penalties(int V, float* penalties, int selected,
                                                         float presence, float frequency,
                                                         float decay) {
  const float offset = (1.f - decay) * presence;
  for (int i = threadIdx.x; i < V; i += blockDim.x) {
    float p = penalties[i];
    const bool seen = p != 0.f || signbit(p);
    const bool sampled = i == selected;
    if (!seen && !sampled) continue;
    p = seen ? fmaf(p, decay, offset) : presence;
    if (sampled) p += frequency;
    penalties[i] = p == 0.f ? -0.f : p;
  }
}

__device__ __forceinline__ bool sampling_logit_is_masked(float raw, float penalty) {
  return (isinf(raw) && raw < 0.f) || (isinf(penalty) && penalty > 0.f);
}

__device__ __forceinline__ void sampling_greedy(int V, const float* logits, float* penalties,
                                              int* outputs, const int* slot_indices,
                                              SamplingControls controls, float* probs,
                                              bool return_processed_logprobs) {
  const int row = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  logits += int64_t(row) * V;
  probs += int64_t(row) * V;
  penalties += int64_t(slot_indices[row]) * V;
  __shared__ float maxima[32];
  __shared__ unsigned indices[32];
  float maximum = -INFINITY;
  unsigned selected = static_cast<unsigned>(V);
  for (int i = threadIdx.x; i < V; i += blockDim.x) {
    const float raw = logits[i], penalty = penalties[i];
    const float value = sampling_logit_is_masked(raw, penalty)
                            ? -INFINITY
                            : safe_float(safe_float(raw) - penalty);
    if (return_processed_logprobs) probs[i] = value;
    if (value > maximum || (value == maximum && unsigned(i) < selected)) {
      maximum = value;
      selected = i;
    }
  }
  const float global_maximum = block_reduce<float, true>(maximum, maxima);
  selected = maximum == global_maximum ? selected : static_cast<unsigned>(V);
  selected = __reduce_min_sync(0xffffffff, selected);
  if (lane == 0) indices[warp] = selected;
  __syncthreads();
  if (warp == 0) {
    selected = lane < blockDim.x / 32 ? indices[lane] : static_cast<unsigned>(V);
    selected = __reduce_min_sync(0xffffffff, selected);
    if (lane == 0) indices[0] = selected;
  }
  __syncthreads();
  selected = indices[0];
  if (threadIdx.x == 0) outputs[row] = selected;
  if (return_processed_logprobs) {
    if (!isfinite(global_maximum)) {
      const float uniform = -logf(float(V));
      for (int i = threadIdx.x; i < V; i += blockDim.x) probs[i] = uniform;
    } else {
      float sum = 0.f;
      for (int i = threadIdx.x; i < V; i += blockDim.x) sum += expf(probs[i] - global_maximum);
      const float log_sum = logf(block_reduce(sum, maxima));
      for (int i = threadIdx.x; i < V; i += blockDim.x) {
        probs[i] = (probs[i] - global_maximum) - log_sum;
      }
    }
  }
  update_sampling_penalties(V, penalties, selected, controls.presence, controls.frequency,
                              controls.decay);
}

__device__ __forceinline__ void sampling_body(int V, const float* logits, float* penalties,
                                              int* outputs, RAND* states, float* probs,
                                              unsigned* weights, float inv_temperature, int top_k,
                                              float top_p, float min_p, float presence, float repetition,
                                              float decay, HistogramLayout layout,
                                              const int* slot_indices, bool return_processed_logprobs) {
  const int t = threadIdx.x, b = blockIdx.x;
  const int slot = slot_indices[b];
  states += slot;
  logits += int64_t(b) * V;
  probs += int64_t(b) * V;
  weights += int64_t(b) * V;
  penalties += int64_t(slot) * V;
  __shared__ float fscratch[1024 / 32];
  __shared__ unsigned iscratch[1024 / 32];
  const int histogram_stride = layout.max_bins + 1;
  constexpr float mass_scale = 0x1p31f;
  extern __shared__ __align__(8) unsigned char histogram_storage[];
  unsigned* mass = reinterpret_cast<unsigned*>(histogram_storage);
  unsigned* counts = reinterpret_cast<unsigned*>(mass + layout.shards * histogram_stride);
  __shared__ unsigned prefix, above_count;
  __shared__ unsigned histogram_scan[32];
  __shared__ unsigned count_scan[32];
  __shared__ unsigned above_mass;
  __shared__ float compensation;
  __shared__ unsigned total_weight;
  __shared__ unsigned random_weight;
  __shared__ int selected, owner;
  __shared__ unsigned residual;

  float maximum = -FLT_MAX;

  for (int i = t; i < V / 4; i += blockDim.x) {
    float4 x = reinterpret_cast<const float4*>(logits)[i];
    float4 penalty = reinterpret_cast<const float4*>(penalties)[i];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float v = safe_float(reinterpret_cast<float*>(&x)[j]);
      v -= reinterpret_cast<float*>(&penalty)[j];
      v = safe_float(v * inv_temperature);
      reinterpret_cast<float*>(&x)[j] = v;
      maximum = fmaxf(maximum, v);
    }
    reinterpret_cast<float4*>(probs)[i] = x;
  }

  maximum = block_reduce<float, true>(maximum, fscratch);
  const float min_p_threshold = min_p > 0.f ? maximum + log2f(min_p) : -INFINITY;
  float denominator = 0.f;

  for (int i = t; i < V / 4; i += blockDim.x) {
    float4 x = reinterpret_cast<const float4*>(probs)[i];
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float v = reinterpret_cast<float*>(&x)[j];
      const float p = v < min_p_threshold ? 0.f : exp2f(v - maximum);
      reinterpret_cast<float*>(&x)[j] = p;
      sum += p;
    }
    reinterpret_cast<float4*>(probs)[i] = x;
    denominator += sum;
  }

  denominator = block_reduce(denominator, fscratch);
  const float inv_denominator = 1.f / denominator;
  __shared__ float logprob_maximum, log_denominator;
  if (return_processed_logprobs && t == 0) {
    logprob_maximum = maximum;
    log_denominator = logf(denominator);
  }

  for (int i = t; i < V / 4; i += blockDim.x) {
    float4 x = reinterpret_cast<const float4*>(probs)[i];
#pragma unroll
    for (int j = 0; j < 4; ++j) reinterpret_cast<float*>(&x)[j] *= inv_denominator;
    reinterpret_cast<float4*>(probs)[i] = x;
  }
  if (t == 0) {
    prefix = 0;
    above_mass = 0;
    above_count = 0;
    compensation = 1.f;
  }
  __syncthreads();

  // Nonnegative IEEE float bits are ordered like their values. Refine only
  // the boundary bucket with the requested bit partition.
  if (top_k < V || top_p < 1.f) {
    for (int level = 0; level < layout.passes; ++level) {
      const int shift = layout.shifts[level], bins = 1 << layout.widths[level];
      for (int bin = t; bin < bins; bin += blockDim.x) {
        for (int shard = 0; shard < layout.shards; ++shard) {
          const int index = shard * histogram_stride + bin;
          mass[index] = 0;
          counts[index] = 0;
        }
      }
      __syncthreads();
      const unsigned boundary = prefix;
      const int shard = (t >> 5) % layout.shards;
      auto insert = [&](float p) {
        unsigned bits = __float_as_uint(p);
        if (level == 0 || (bits >> (shift + layout.widths[level])) ==
                              (boundary >> (shift + layout.widths[level]))) {
          int bin = shard * histogram_stride + ((bits >> shift) & (bins - 1));
          const unsigned q = __float2uint_rn(p * mass_scale);
          atomicAdd(mass + bin, q);
          atomicAdd(counts + bin, 1u);
        }
      };
      for (int i = t; i < V / 4; i += blockDim.x) {
        float4 x = reinterpret_cast<const float4*>(probs)[i];
        insert(x.x);
        insert(x.y);
        insert(x.z);
        insert(x.w);
      }
      __syncthreads();
      // Scan contiguous descending bin chunks in parallel. Only the
      // winning chunk (at most ceil(bins/blockDim.x) bins) is searched
      // serially; no thread walks the entire histogram.
      const unsigned previous_mass = above_mass;
      const unsigned previous_count = above_count;
      const int bin_chunk = (bins + int(blockDim.x) - 1) / int(blockDim.x);
      const int begin_bin = t * bin_chunk;
      const int end_bin = min(begin_bin + bin_chunk, bins);
      unsigned chunk_mass = 0;
      unsigned chunk_count = 0;
      for (int position = begin_bin; position < end_bin; ++position) {
        const int bin = bins - 1 - position;
        for (int shard = 0; shard < layout.shards; ++shard) {
          const unsigned value = mass[shard * histogram_stride + bin];
          chunk_mass += value;
          chunk_count += counts[shard * histogram_stride + bin];
        }
      }
      const unsigned cumulative_mass = block_scan(chunk_mass, histogram_scan);
      const unsigned cumulative_count = block_scan(chunk_count, count_scan);
      // top_p=1 disables the mass bound, even when rounded softmax
      // probabilities sum slightly above one. Preserve rare top-k weights.
      const unsigned raw_target =
          top_p >= 1.f ? ~unsigned(0) : static_cast<unsigned>(top_p * mass_scale);
      const unsigned target = raw_target > 0 ? raw_target : unsigned(1);
      unsigned before_mass = previous_mass + cumulative_mass - chunk_mass;
      unsigned before_count = previous_count + cumulative_count - chunk_count;
      if (chunk_count && before_count < unsigned(top_k) && before_mass < target &&
          (previous_count + cumulative_count >= unsigned(top_k) ||
           previous_mass + cumulative_mass >= target)) {
        for (int position = begin_bin; position < end_bin; ++position) {
          const int bin = bins - 1 - position;
          unsigned m = 0;
          unsigned c = 0;
          for (int shard = 0; shard < layout.shards; ++shard) {
            const unsigned value = mass[shard * histogram_stride + bin];
            m += value;
            c += counts[shard * histogram_stride + bin];
          }
          if (c && (before_count + c >= unsigned(top_k) || before_mass + m >= target)) {
            prefix |= unsigned(bin) << shift;
            above_mass = before_mass;
            above_count = before_count;
            if (level == layout.passes - 1) {
              const float by_k = float(top_k - int(before_count)) / float(c);
              const unsigned remaining = raw_target > before_mass ? raw_target - before_mass : 0;
              const float by_p = m > 0 ? float(remaining) / float(m) : 1.f;
              compensation = fmaxf(0.f, fminf(1.f, fminf(by_k, by_p)));
              if (before_mass == 0 && compensation == 0.f && top_p > 0.f) compensation = FLT_MIN;
            }
            break;
          }
          before_mass += m;
          before_count += c;
        }
      }
      __syncthreads();
    }
  }
  const float threshold = __uint_as_float(prefix);
  float retained = 0.f;

  for (int i = t; i < V / 4; i += blockDim.x) {
    float4 x = reinterpret_cast<const float4*>(probs)[i];
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float p = reinterpret_cast<float*>(&x)[j];
      sum += p > threshold ? p : (p == threshold ? p * compensation : 0.f);
    }
    retained += sum;
  }

  retained = block_reduce(retained, fscratch);
  // Normalize with headroom below UINT32_MAX before the integer CDF scan.
  const float factor = retained > 0.f ? 4.26e9f / retained : 0.f;
  unsigned local = 0;
  const bool unfiltered = top_k == V && top_p == 1.f && min_p == 0.f;
  const float log_retained = return_processed_logprobs ? logf(retained) : 0.f;
  const float log_compensation = return_processed_logprobs ? logf(compensation) : 0.f;

  for (int i = t; i < V / 4; i += blockDim.x) {
    float4 x = reinterpret_cast<const float4*>(probs)[i];
    unsigned values[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float p = reinterpret_cast<float*>(&x)[j];
      const float filtered = p > threshold ? p : (p == threshold ? p * compensation : 0.f);
      const unsigned weight =
          unsigned(isfinite(factor) ? filtered * factor : (filtered / retained) * 4.26e9f);

      values[j] = weight;
      local += weight;
    }

    reinterpret_cast<uint4*>(weights)[i] = make_uint4(values[0], values[1], values[2], values[3]);
    if (return_processed_logprobs) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float p = reinterpret_cast<float*>(&x)[j];
        float logprob = -INFINITY;
        if (p > threshold) {
          logprob = fminf(logf(p) - log_retained, 0.f);
        } else if (p == threshold && p > 0.f && compensation > 0.f) {
          logprob = fminf(logf(p) + log_compensation - log_retained, 0.f);
        } else if (p == 0.f && unfiltered) {
          const int idx = 4 * i + j;
          const float raw = logits[idx], penalty = penalties[idx];
          if (!sampling_logit_is_masked(raw, penalty)) {
            const float v = safe_float((safe_float(raw) - penalty) * inv_temperature);
            constexpr float ln2 = 0.6931471805599453f;
            const float delta = v - logprob_maximum;
            const float centered = isinf(delta)
                                       ? v * ln2 - logprob_maximum * ln2
                                       : delta * ln2;
            logprob = fminf(fmaxf(centered - log_denominator - log_retained, -FLT_MAX), 0.f);
          }
        }
        reinterpret_cast<float*>(&x)[j] = logprob;
      }
      reinterpret_cast<float4*>(probs)[i] = x;
    }
  }

  unsigned cumulative = block_scan(local, iscratch);
  if (t == blockDim.x - 1) total_weight = cumulative;
  __syncthreads();
  if (t == 0) {
    selected = 0;
    owner = 0;
    residual = 0;

    random_weight = total_weight > 0 ? random_below32(states, total_weight) : 0;
  }
  __syncthreads();
  // First select the thread's strided token group using an exact integer interval.
  if (total_weight > 0 && random_weight >= cumulative - local && random_weight < cumulative) {
    owner = t;
    residual = random_weight - (cumulative - local);
  }
  __syncthreads();
  // Distribute the winning group's tokens over the block instead of making
  // one thread serially read V/blockDim.x weights. Integer chunk scans preserve
  // the same categorical interval and skip zero-weight tokens.
  const int group_size = 4 * ((V / 4 - owner + int(blockDim.x) - 1) / int(blockDim.x));
  const int chunk_size = (group_size + int(blockDim.x) - 1) / int(blockDim.x);
  const int begin = t * chunk_size, end = min(begin + chunk_size, group_size);
  unsigned chunk_weight = 0;
  for (int j = begin; j < end; ++j)
    chunk_weight += weights[4 * (owner + (j / 4) * blockDim.x) + j % 4];
  unsigned chunk_prefix = block_scan(chunk_weight, iscratch);
  if (total_weight > 0 && residual >= chunk_prefix - chunk_weight && residual < chunk_prefix) {
    unsigned r = residual - (chunk_prefix - chunk_weight);
    for (int j = begin; j < end; ++j) {
      const int i = 4 * (owner + (j / 4) * blockDim.x) + j % 4;
      if (r < weights[i]) {
        selected = i;
        break;
      }
      r -= weights[i];
    }
  }
  __syncthreads();
  if (t == 0) outputs[b] = selected;
  update_sampling_penalties(V, penalties, selected, presence, repetition, decay);
}

__device__ __forceinline__ bool sampling_row_is_active(int row, const int* slot_indices,
                                                       int64_t num_slots,
                                                       const int* num_active_samples,
                                                       const int* status) {
  if (status != nullptr) return status[0] == 0 && row < status[1];
  // A single-row call cannot contain duplicate slots. Check it at the consumer.
  const int active = num_active_samples == nullptr ? 1 : num_active_samples[0];
  return active == 1 && slot_indices[0] >= 0 && slot_indices[0] < num_slots;
}

__global__ void __launch_bounds__(1024, 1)
    sampling_kernel(int V, const float* logits, float* penalties, int* outputs, RAND* states,
                    float* probs, unsigned* weights, SamplingControls controls,
                    HistogramLayout layout, const int* slot_indices, int64_t num_slots,
                    const int* num_active_samples, const int* status,
                    bool return_processed_logprobs) {
  const int row = blockIdx.x;
  if (!sampling_row_is_active(row, slot_indices, num_slots, num_active_samples, status)) {
    if (threadIdx.x == 0) outputs[row] = -1;
    if (return_processed_logprobs) {
      probs += int64_t(row) * V;
      for (int i = threadIdx.x; i < V; i += blockDim.x) probs[i] = -INFINITY;
    }
    return;
  }
  controls = sampling_row_controls(controls, row, V);
  if (controls.temperature == 0.f) {
    sampling_greedy(V, logits, penalties, outputs, slot_indices, controls, probs,
                    return_processed_logprobs);
    return;
  }
  sampling_body(V, logits, penalties, outputs, states, probs, weights,
                           1.4426950408889634f / controls.temperature, controls.top_k,
                           controls.top_p, controls.min_p, controls.presence, controls.frequency, controls.decay,
                           layout, slot_indices, return_processed_logprobs);
}

}  // namespace

int64_t sampling_state_size_cuda() { return static_cast<int64_t>(sizeof(RAND)); }

at::Tensor setup_sampling_states_cuda(int64_t seed, int64_t num_slots) {
  auto states = at::empty({num_slots, sampling_state_size_cuda()},
                          at::TensorOptions().dtype(at::kChar).device(at::kCUDA));
  create_rng_kernel<<<(num_slots + RAND_SETUP_THREADS - 1) / RAND_SETUP_THREADS, RAND_SETUP_THREADS,
                      0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<RAND*>(states.data_ptr()), static_cast<unsigned long long>(seed), num_slots);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return states;
}

namespace {

__global__ void validate_sampling_metadata_kernel(const int* __restrict__ slot_indices,
                                                  const int* __restrict__ num_active_samples,
                                                  int sample_capacity, int64_t num_slots,
                                                  int64_t table_capacity, int* __restrict__ status,
                                                  int* __restrict__ seen_slots) {
  __shared__ int active_samples;
  __shared__ int error;
  if (threadIdx.x == 0) {
    active_samples = num_active_samples == nullptr ? sample_capacity : num_active_samples[0];
    error = active_samples < 0 || active_samples > sample_capacity ? 1 : 0;
    if (error != 0) {
      active_samples = 0;
    }
  }
  __syncthreads();
  if (active_samples <= 1) {
    if (threadIdx.x == 0) {
      if (active_samples == 1 && (slot_indices[0] < 0 || slot_indices[0] >= num_slots)) error = 1;
      status[0] = error;
      status[1] = error == 0 ? active_samples : 0;
    }
    return;
  }
  for (int64_t index = threadIdx.x; index < table_capacity; index += blockDim.x) {
    seen_slots[index] = -1;
  }
  __syncthreads();
  for (int row = static_cast<int>(threadIdx.x); row < active_samples;
       row += static_cast<int>(blockDim.x)) {
    const int slot = slot_indices[row];
    if (slot < 0 || slot >= num_slots) {
      atomicExch(&error, 1);
      continue;
    }
    const unsigned mask = static_cast<unsigned>(table_capacity - 1);
    unsigned index = (static_cast<unsigned>(slot) * 2654435761u) >> __clz(mask);
    while (true) {
      const int previous = atomicCAS(seen_slots + index, -1, slot);
      if (previous == -1) break;
      if (previous == slot) {
        atomicExch(&error, 1);
        break;
      }
      index = (index + 1) & mask;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    status[0] = error;
    status[1] = error == 0 ? active_samples : 0;
  }
}

struct SamplingMetadata {
  at::Tensor status;
  at::Tensor workspace;
};

SamplingMetadata prepare_sampling_metadata(const at::Tensor& logits, const at::Tensor& states,
                                           const at::Tensor& slot_indices,
                                           const at::Tensor& num_active_samples) {
  auto status = at::empty({2}, slot_indices.options());
  int64_t table_capacity = 1;
  while (table_capacity < 2 * logits.size(0)) table_capacity <<= 1;
  auto workspace = at::empty({table_capacity}, slot_indices.options());
  validate_sampling_metadata_kernel<<<1, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      slot_indices.data_ptr<int>(),
      num_active_samples.defined() ? num_active_samples.data_ptr<int>() : nullptr,
      static_cast<int>(logits.size(0)), states.size(0), table_capacity, status.data_ptr<int>(),
      workspace.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return SamplingMetadata{std::move(status), std::move(workspace)};
}

constexpr int SAMPLING_THREADS = 1024;
constexpr size_t HISTOGRAM_BYTES = 2 * 2049 * 2 * sizeof(unsigned);
std::tuple<at::Tensor, at::Tensor> sampling_forward(
    const at::Tensor& logits, const at::Tensor& penalties, const at::Tensor& states,
    const at::Tensor& slot_indices, const at::Tensor& num_active_samples,
    SamplingControls controls, bool return_processed_logprobs) {
  const int B = static_cast<int>(logits.size(0));
  int V = static_cast<int>(logits.size(1));
  HistogramLayout layout{3, 2048, {10, 10, 11}, {21, 11, 0}, 2};
  auto probs = at::empty(logits.sizes(), logits.options());
  auto weights = at::empty(logits.sizes(), logits.options().dtype(at::kInt));
  auto output = at::empty({B}, logits.options().dtype(at::kInt));
  SamplingMetadata metadata;
  if (B > 1) metadata = prepare_sampling_metadata(logits, states, slot_indices, num_active_samples);
  auto stream = at::cuda::getCurrentCUDAStream();
  const float* l = logits.data_ptr<float>();
  float* prob = probs.data_ptr<float>();
  unsigned* w = reinterpret_cast<unsigned*>(weights.data_ptr<int>());
  RAND* rng = reinterpret_cast<RAND*>(states.data_ptr());
  int* out = output.data_ptr<int>();
  int64_t num_slots = states.size(0);
  const int* slots = slot_indices.data_ptr<int>();
  const int* status = metadata.status.defined() ? metadata.status.data_ptr<int>() : nullptr;
  const int* active = num_active_samples.defined() ? num_active_samples.data_ptr<int>() : nullptr;
  static thread_local int configured_device = -1;
  if (configured_device != logits.get_device()) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        sampling_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, HISTOGRAM_BYTES));
    configured_device = logits.get_device();
  }
  sampling_kernel<<<B, SAMPLING_THREADS, HISTOGRAM_BYTES, stream>>>(
      V, l, penalties.data_ptr<float>(), out, rng, prob, w, controls, layout,
      slots, num_slots, active, status, return_processed_logprobs);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {std::move(output), return_processed_logprobs ? std::move(probs) : at::Tensor()};
}

template <typename T, typename Scalar>
const T* sampling_control_data(const std::variant<at::Tensor, Scalar>& control, Scalar& scalar) {
  if (const at::Tensor* vector = std::get_if<at::Tensor>(&control)) return vector->data_ptr<T>();
  scalar = std::get<Scalar>(control);
  return nullptr;
}

}  // namespace

using FloatSamplingParameter = std::variant<at::Tensor, double>;
using IntSamplingParameter = std::variant<at::Tensor, int64_t>;

std::tuple<at::Tensor, at::Tensor> sampling_forward_varlen_cuda(
    const at::Tensor& logits, const at::Tensor& penalties, const at::Tensor& states,
    const at::Tensor& slot_indices, const FloatSamplingParameter& presence_penalty,
    const FloatSamplingParameter& frequency_penalty, const FloatSamplingParameter& penalty_decay,
    const FloatSamplingParameter& temperature, const IntSamplingParameter& top_k,
    const FloatSamplingParameter& top_p, const FloatSamplingParameter& min_p,
    const at::Tensor& num_active_samples, bool return_processed_logprobs) {
  SamplingControls controls;
  double presence = 0., frequency = 0., decay = 1., temp = 1., p = 1., mp = 0.;
  int64_t k = -1;
  controls.presences = sampling_control_data<float>(presence_penalty, presence);
  controls.frequencies = sampling_control_data<float>(frequency_penalty, frequency);
  controls.decays = sampling_control_data<float>(penalty_decay, decay);
  controls.temperatures = sampling_control_data<float>(temperature, temp);
  controls.top_ks = sampling_control_data<int>(top_k, k);
  controls.top_ps = sampling_control_data<float>(top_p, p);
  controls.min_ps = sampling_control_data<float>(min_p, mp);
  controls.presence = static_cast<float>(presence);
  controls.frequency = static_cast<float>(frequency);
  controls.decay = static_cast<float>(decay);
  controls.temperature = temp == 0. ? 0.f : static_cast<float>(fmin(fmax(temp, .001), 1000.));
  const int V = static_cast<int>(logits.size(1));
  controls.top_k = k <= 0 || k > V ? V : static_cast<int>(k);
  controls.top_p = static_cast<float>(fmin(fmax(p, 0.), 1.));
  controls.min_p = static_cast<float>(fmin(fmax(mp, 0.), 1.));
  // Preserve positive cutoffs that underflow during host double-to-float conversion.
  if (p > 0. && controls.top_p == 0.f) controls.top_p = FLT_MIN;
  if (mp > 0. && controls.min_p == 0.f) controls.min_p = FLT_MIN;
  return sampling_forward(logits, penalties, states, slot_indices, num_active_samples,
                          controls, return_processed_logprobs);
}
