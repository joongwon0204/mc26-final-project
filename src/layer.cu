#include "layer.h"
#include <math_constants.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace {

constexpr unsigned int THREADS = 256;

unsigned int blocks_for(std::size_t count) {
    return static_cast<unsigned int>(std::min<std::size_t>((count - 1) / THREADS + 1, 65535));
}

__device__ float accurate_exp(float value) {
    return static_cast<float>(exp(static_cast<double>(value)));
}

__global__ void attention_kernel(const float* q, const float* k, const float* v,
                                  float* out, std::size_t sequence,
                                  std::size_t q_heads, std::size_t kv_heads,
                                  std::size_t dim, std::size_t window,
                                  std::size_t sequence_length, std::size_t capacity,
                                  const int* positions) {
    extern __shared__ float scores[];
    __shared__ float reduction[THREADS];
    __shared__ float maximum;
    __shared__ float denominator;
    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid % 32, warp = tid / 32;
    const std::size_t q_width = q_heads * dim, kv_width = kv_heads * dim;
    const float scale = sqrtf(static_cast<float>(dim));
    for (std::size_t item = blockIdx.x; item < sequence * q_heads; item += gridDim.x) {
        const std::size_t query = item / q_heads;
        const std::size_t batch = query / sequence_length;
        const std::size_t position = query % sequence_length +
            (positions ? static_cast<std::size_t>(positions[batch]) : 0);
        const std::size_t key_base = batch * capacity;
        const std::size_t q_head = item % q_heads;
        const std::size_t kv_head = q_head / (q_heads / kv_heads);
        const std::size_t begin = position >= window ? position - window + 1 : 0;
        float local_maximum = -CUDART_INF_F;
        for (std::size_t key = begin + warp; key <= position; key += blockDim.x / 32) {
            float score = 0.0f;
            for (std::size_t d = lane; d < dim; d += 32)
                score = __fmaf_rn(q[query * q_width + q_head * dim + d],
                                 k[(key_base + key) * kv_width + kv_head * dim + d], score);
            for (int offset = 16; offset > 0; offset /= 2)
                score += __shfl_down_sync(0xffffffff, score, offset);
            if (lane == 0) {
                scores[key] = __fdiv_rn(score, scale);
                local_maximum = fmaxf(local_maximum, scores[key]);
            }
        }
        if (lane == 0) reduction[warp] = local_maximum;
        __syncthreads();
        if (tid == 0) {
            maximum = reduction[0];
            for (unsigned int i = 1; i < blockDim.x / 32; ++i) maximum = fmaxf(maximum, reduction[i]);
        }
        __syncthreads();
        for (std::size_t key = begin + tid; key <= position; key += blockDim.x) {
            scores[key] = accurate_exp(scores[key] - maximum);
        }
        __syncthreads();
        if (tid == 0) {
            float sum = 0.0f;
            for (std::size_t key = begin; key <= position; ++key)
                sum = __fadd_rn(sum, scores[key]);
            denominator = sum;
        }
        __syncthreads();
        for (std::size_t d = tid; d < dim; d += blockDim.x) {
            float value = 0.0f;
            for (std::size_t key = begin; key <= position; ++key)
                value = __fadd_rn(value, __fmul_rn(__fdiv_rn(scores[key], denominator),
                                                  v[(key_base + key) * kv_width + kv_head * dim + d]));
            out[query * q_width + q_head * dim + d] = value;
        }
        __syncthreads();
    }
}

__global__ void cache_kv_kernel(const float* k, const float* v, float* cached_k,
                                float* cached_v, std::size_t elements,
                                std::size_t width, std::size_t sequence_length,
                                std::size_t capacity, const int* positions) {
    const std::size_t start = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = start; i < elements; i += stride) {
        const std::size_t row = i / width, batch = row / sequence_length;
        const std::size_t position = static_cast<std::size_t>(positions[batch]) + row % sequence_length;
        const std::size_t target = (batch * capacity + position) * width + i % width;
        cached_k[target] = k[i];
        cached_v[target] = v[i];
    }
}

__global__ void qkv_rope_cache_kernel(const float* packed, float* q, float* cached_k,
                                      float* cached_v, const float* rope, const int* positions,
                                      std::size_t rows, std::size_t length, std::size_t capacity) {
    constexpr auto q_width = mc26::NUM_ATTENTION_HEADS * mc26::HEAD_DIM;
    constexpr auto kv_width = mc26::NUM_KV_HEADS * mc26::HEAD_DIM;
    constexpr auto half = mc26::HEAD_DIM / 2, packed_width = q_width + 2 * kv_width;
    const auto q_pairs = rows * q_width / 2, pairs = q_pairs + rows * kv_width / 2;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < pairs; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const bool query = i < q_pairs;
        const auto pair = query ? i : i - q_pairs;
        const auto heads = query ? mc26::NUM_ATTENTION_HEADS : mc26::NUM_KV_HEADS;
        const auto row = pair / (heads * half), column = (pair / half % heads) * mc26::HEAD_DIM + pair % half;
        const auto batch = row / length, position = static_cast<std::size_t>(positions[batch]) + row % length;
        const auto source = row * packed_width + (query ? 0 : q_width) + column;
        const float cosine = rope[position * mc26::HEAD_DIM + pair % half];
        const float sine = rope[position * mc26::HEAD_DIM + half + pair % half];
        const float first = packed[source], second = packed[source + half];
        float* target = query ? q : cached_k;
        const auto destination = query ? row * q_width + column : (batch * capacity + position) * kv_width + column;
        target[destination] = __fsub_rn(__fmul_rn(first, cosine), __fmul_rn(second, sine));
        target[destination + half] = __fadd_rn(__fmul_rn(second, cosine), __fmul_rn(first, sine));
        if (!query) {
            cached_v[destination] = packed[source + kv_width];
            cached_v[destination + half] = packed[source + kv_width + half];
        }
    }
}

__global__ void router_scores_kernel(const float* x, const float* weight, float* scores,
                                     std::size_t rows, std::size_t width) {
    const auto lane = threadIdx.x % 32;
    const auto warp = static_cast<std::size_t>(blockIdx.x) * 4 + threadIdx.x / 32;
    for (std::size_t item = warp; item < rows * mc26::NUM_EXPERTS;
         item += static_cast<std::size_t>(gridDim.x) * 4) {
        const auto row = item / mc26::NUM_EXPERTS, expert = item % mc26::NUM_EXPERTS;
        float sum = 0.0f;
        for (std::size_t p = 0; p < width; p += 32) {
            const float product = p + lane < width
                ? __fmul_rn(x[row * width + p + lane], weight[expert * width + p + lane]) : 0.0f;
            #pragma unroll
            for (int j = 0; j < 32; ++j) sum = __fadd_rn(sum, __shfl_sync(0xffffffff, product, j));
        }
        if (lane == 0) scores[item] = sum;
    }
}

__global__ void route_kernel(const float* logits, std::size_t rows,
                              int* counts, int* assignments, int* slots) {
    const std::size_t start = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t token = start; token < rows; token += stride) {
        float scores[mc26::NUM_EXPERTS];
        for (std::size_t e = 0; e < mc26::NUM_EXPERTS; ++e) {
            const float value = logits[token * mc26::NUM_EXPERTS + e];
            const float rounded = __fmul_rn(
                floorf(__fadd_rn(__fdiv_rn(fabsf(value), mc26::ROUTER_SCORE_QUANTUM), 0.5f)),
                mc26::ROUTER_SCORE_QUANTUM);
            scores[e] = value < 0.0f ? -rounded : rounded;
        }
        int first = -1;
        for (int selection = 0; selection < 2; ++selection) {
            int best = -1;
            float best_value = -CUDART_INF_F;
            for (std::size_t e = 0; e < mc26::NUM_EXPERTS; ++e) {
                if (static_cast<int>(e) == first) continue;
                if (best < 0 || scores[e] > __fadd_rn(best_value, mc26::ROUTER_TIE_EPS)) {
                    best = static_cast<int>(e);
                    best_value = scores[e];
                }
            }
            const int slot = atomicAdd(counts + best, 1);
            assignments[static_cast<std::size_t>(best) * rows + slot] = static_cast<int>(token);
            if (slots) slots[token * 2 + selection] = best * static_cast<int>(rows) + slot;
            first = best;
        }
    }
}

__global__ void expert_offsets_kernel(const int* counts, int* offsets, int* slots,
                                      std::size_t rows) {
    if (threadIdx.x == 0) {
        offsets[0] = 0;
        for (std::size_t e = 0; e < mc26::NUM_EXPERTS; ++e) offsets[e + 1] = offsets[e] + counts[e];
    }
    __syncthreads();
    for (std::size_t row = threadIdx.x; row < rows; row += blockDim.x) {
        int first = slots[row * 2], second = slots[row * 2 + 1];
        if (first / rows > second / rows) { const int temporary = first; first = second; second = temporary; }
        slots[row * 2] = offsets[first / rows] + first % rows;
        slots[row * 2 + 1] = offsets[second / rows] + second % rows;
    }
}

__global__ void gather_grouped_kernel(const float* x, const int* assignments,
                                      const int* counts, const int* offsets, float* packed,
                                      std::size_t rows, std::size_t width) {
    const auto expert = blockIdx.y;
    const auto count = static_cast<std::size_t>(counts[expert]);
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count * width; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const auto token = static_cast<std::size_t>(assignments[expert * rows + i / width]);
        packed[static_cast<std::size_t>(offsets[expert]) * width + i] = x[token * width + i % width];
    }
}

__global__ void combine_grouped_kernel(const float* packed, const int* slots, float* y,
                                       std::size_t elements, std::size_t width) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < elements; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const auto row = i / width, column = i % width;
        const float first = packed[static_cast<std::size_t>(slots[row * 2]) * width + column];
        const float second = packed[static_cast<std::size_t>(slots[row * 2 + 1]) * width + column];
        y[i] = __fadd_rn(__fadd_rn(0.0f, __fmul_rn(0.5f, first)), __fmul_rn(0.5f, second));
    }
}

DeviceTensor load_expert_weights(const ModelLoader& loader, const std::string& base,
                                 const char* matrix, std::size_t out, std::size_t in) {
    DeviceTensor weights({mc26::NUM_EXPERTS, out, in}, false);
    for (std::size_t e = 0; e < mc26::NUM_EXPERTS; ++e) {
        const Tensor host = loader.load(base + ".experts." + std::to_string(e) + "." + matrix + ".weight");
        if (host.shape() != std::vector<std::size_t>{out, in})
            throw std::invalid_argument("expert weight shape mismatch");
        check_cuda_error(cudaMemcpy(weights.data() + e * out * in, host.data(), host.size() * sizeof(float),
                                     cudaMemcpyHostToDevice), "upload packed expert weights");
    }
    return tensor_ops::transpose(weights);
}

DeviceTensor load_qkv(const ModelLoader& loader, const std::string& base, const std::string& kind) {
    constexpr auto q_width = mc26::NUM_ATTENTION_HEADS * mc26::HEAD_DIM;
    constexpr auto kv_width = mc26::NUM_KV_HEADS * mc26::HEAD_DIM;
    const bool bias = kind == "bias";
    Tensor packed(bias ? std::vector<std::size_t>{q_width + 2 * kv_width}
                       : std::vector<std::size_t>{q_width + 2 * kv_width, mc26::HIDDEN_SIZE});
    std::size_t offset = 0;
    const std::array<const char*,3> names{"q_proj", "k_proj", "v_proj"};
    const std::array<std::size_t,3> widths{q_width, kv_width, kv_width};
    for (std::size_t i = 0; i < names.size(); ++i) {
        const auto name = base + "." + names[i] + "." + kind;
        const auto elements = widths[i] * (bias ? 1 : mc26::HIDDEN_SIZE);
        if (!bias || loader.has(name)) {
            const Tensor host = loader.load(name);
            const auto shape = bias ? std::vector<std::size_t>{widths[i]}
                                    : std::vector<std::size_t>{widths[i], mc26::HIDDEN_SIZE};
            if (host.shape() != shape) throw std::invalid_argument("QKV weight shape mismatch");
            std::copy_n(host.data(), host.size(), packed.data() + offset);
        }
        offset += elements;
    }
    DeviceTensor result(packed.shape(), false);
    result.copy_from_host(packed);
    if (!bias) return tensor_ops::transpose(result);
    return result;
}

__global__ void gather_kernel(const float* x, const int* tokens, float* packed,
                               std::size_t count, std::size_t width) {
    const std::size_t start = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = start; i < count * width; i += stride)
        packed[i] = x[static_cast<std::size_t>(tokens[i / width]) * width + i % width];
}

__global__ void combine_kernel(const float* packed, const int* tokens, float* y,
                                std::size_t count, std::size_t width) {
    const std::size_t start = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = start; i < count * width; i += stride) {
        const auto index = static_cast<std::size_t>(tokens[i / width]) * width + i % width;
        y[index] = __fadd_rn(y[index], __fmul_rn(0.5f, packed[i]));
    }
}

} // namespace

namespace layer_ops {

void router_scores(const DeviceTensor& x, const DeviceTensor& weight, DeviceTensor& scores) {
    if (x.ndim() != 2 || weight.ndim() != 2 || scores.ndim() != 2 ||
        weight.size(0) != mc26::NUM_EXPERTS || weight.size(1) != x.size(1) ||
        scores.size(0) != x.size(0) || scores.size(1) != mc26::NUM_EXPERTS ||
        x.device() != weight.device() || x.device() != scores.device())
        throw std::invalid_argument("GPU router projection shape or device mismatch");
    if (x.size(0) == 0) return;
    const auto blocks = static_cast<unsigned int>(std::min<std::size_t>((scores.size() + 3) / 4, 1024));
    router_scores_kernel<<<blocks,128>>>(x.data(), weight.data(), scores.data(), x.size(0), x.size(1));
    check_cuda_error(cudaGetLastError(), "GPU router projection kernel");
}

void grouped_query_attention(const DeviceTensor& q, const DeviceTensor& k,
                             const DeviceTensor& v, DeviceTensor& out,
                             std::size_t q_heads, std::size_t kv_heads,
                             std::size_t head_dim, std::size_t sliding_window,
                             std::size_t sequence_length, std::size_t cache_capacity,
                             const int* positions) {
    if (q_heads == 0 || kv_heads == 0 || head_dim == 0 || sliding_window == 0 ||
        q_heads % kv_heads != 0 ||
        q_heads > std::numeric_limits<std::size_t>::max() / head_dim ||
        kv_heads > std::numeric_limits<std::size_t>::max() / head_dim ||
        q.ndim() != 2 || k.ndim() != 2 || v.ndim() != 2 || out.ndim() != 2 ||
        k.shape() != v.shape() || q.shape() != out.shape() ||
        q.size(1) != q_heads * head_dim || k.size(1) != kv_heads * head_dim)
        throw std::invalid_argument("GPU attention shape or head configuration mismatch");
    if (q.size() == 0) return;
    if (sequence_length == 0) sequence_length = q.size(0);
    if (cache_capacity == 0) cache_capacity = sequence_length;
    if (sequence_length > cache_capacity || cache_capacity > mc26::MAX_POSITION_EMBEDDINGS ||
        q.size(0) % sequence_length != 0 ||
        k.size(0) != q.size(0) / sequence_length * cache_capacity)
        throw std::invalid_argument("GPU attention invalid sequence length or cache capacity");
    if (q.device() != k.device() || q.device() != v.device() || q.device() != out.device())
        throw std::invalid_argument("GPU attention requires operands on the same device");
    if (out.data() == q.data() || out.data() == k.data() || out.data() == v.data())
        throw std::invalid_argument("GPU attention output must not alias an input");
    const auto items = q.size(0) * q_heads;
    const auto blocks = static_cast<unsigned int>(std::min<std::size_t>(items, 65535));
    attention_kernel<<<blocks, THREADS, cache_capacity * sizeof(float)>>>(
        q.data(), k.data(), v.data(), out.data(), q.size(0), q_heads, kv_heads,
        head_dim, sliding_window, sequence_length, cache_capacity, positions);
    check_cuda_error(cudaGetLastError(), "GPU attention kernel");
}

void cache_kv(const DeviceTensor& k, const DeviceTensor& v, KVCache& cache,
              std::size_t sequence_length, const int* positions) {
    if (k.ndim() != 2 || k.shape() != v.shape() || cache.key.ndim() != 2 ||
        cache.key.shape() != cache.value.shape() || k.size(1) != cache.key.size(1) ||
        sequence_length == 0 || k.size(0) % sequence_length != 0 || !positions)
        throw std::invalid_argument("GPU KV cache shape or positions mismatch");
    if (k.size() == 0) return;
    const auto batch = k.size(0) / sequence_length;
    if (cache.key.size(0) % batch != 0 || cache.key.size(0) / batch < sequence_length ||
        cache.key.size(0) / batch > mc26::MAX_POSITION_EMBEDDINGS ||
        k.device() != v.device() || k.device() != cache.key.device() ||
        k.device() != cache.value.device() || k.data() == cache.key.data() ||
        k.data() == cache.value.data() || v.data() == cache.key.data() ||
        v.data() == cache.value.data())
        throw std::invalid_argument("GPU KV cache capacity, device or alias mismatch");
    cache_kv_kernel<<<blocks_for(k.size()), THREADS>>>(
        k.data(), v.data(), cache.key.data(), cache.value.data(), k.size(), k.size(1),
        sequence_length, cache.key.size(0) / batch, positions);
    check_cuda_error(cudaGetLastError(), "GPU KV cache append kernel");
}

void route_tokens(const DeviceTensor& scores, int* counts, int* assignments, int* slots) {
    if (scores.ndim() != 2 || scores.size(1) != mc26::NUM_EXPERTS || counts == nullptr ||
        scores.size(0) > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        (scores.size(0) != 0 && assignments == nullptr))
        throw std::invalid_argument("GPU MoE routing shape or buffers mismatch");
    if (scores.size() == 0) {
        check_cuda_error(cudaMemset(counts, 0, mc26::NUM_EXPERTS * sizeof(int)), "zero expert counts");
        return;
    }
    check_cuda_error(cudaMemset(counts, 0, mc26::NUM_EXPERTS * sizeof(int)), "zero expert counts");
    route_kernel<<<blocks_for(scores.size(0)), THREADS>>>(scores.data(), scores.size(0), counts, assignments, slots);
    check_cuda_error(cudaGetLastError(), "GPU MoE routing kernel");
}

void gather_expert(const DeviceTensor& x, const int* tokens, DeviceTensor& packed) {
    if (x.ndim() != 2 || packed.ndim() != 2 || x.size(1) != packed.size(1) ||
        packed.size(0) > x.size(0))
        throw std::invalid_argument("GPU expert gather shape mismatch");
    if (packed.size() == 0) return;
    if (!tokens || x.device() != packed.device() || x.data() == packed.data())
        throw std::invalid_argument("GPU expert gather device, token buffer or alias mismatch");
    gather_kernel<<<blocks_for(packed.size()), THREADS>>>(
        x.data(), tokens, packed.data(), packed.size(0), packed.size(1));
    check_cuda_error(cudaGetLastError(), "GPU expert gather kernel");
}

void combine_expert(const DeviceTensor& packed, const int* tokens, DeviceTensor& y) {
    if (packed.ndim() != 2 || y.ndim() != 2 || packed.size(1) != y.size(1) ||
        packed.size(0) > y.size(0))
        throw std::invalid_argument("GPU expert combine shape mismatch");
    if (packed.size() == 0) return;
    if (!tokens || packed.device() != y.device() || packed.data() == y.data())
        throw std::invalid_argument("GPU expert combine device, token buffer or alias mismatch");
    combine_kernel<<<blocks_for(packed.size()), THREADS>>>(
        packed.data(), tokens, y.data(), packed.size(0), packed.size(1));
    check_cuda_error(cudaGetLastError(), "GPU expert combine kernel");
}

} // namespace layer_ops

Linear::Linear(const ModelLoader& loader, const std::string& weight, const std::string& bias)
    : weight_(tensor_ops::transpose(loader.load_device(weight))) {
    if (!bias.empty() && loader.has(bias)) bias_ = loader.load_device(bias);
}

void Linear::forward(const DeviceTensor& x, DeviceTensor& y) const {
    if (x.ndim() != 2 || weight_.ndim() != 2 || x.size(1) != weight_.size(0))
        throw std::invalid_argument("GPU Linear expects [rows,input_size]");
    DeviceTensor result({x.size(0), weight_.size(1)}, false);
    tensor_ops::matmul(x, weight_, result, bias_.size() ? &bias_ : nullptr);
    y = std::move(result);
}

PhiMoE::PhiMoE(const ModelLoader& loader, std::size_t layer_idx) {
    const std::string base = "model.layers." + std::to_string(layer_idx) + ".block_sparse_moe";
    gate_ = loader.load_device(base + ".gate.weight");
    w1_ = load_expert_weights(loader, base, "w1", mc26::EXPERT_INTERMEDIATE_SIZE, mc26::HIDDEN_SIZE);
    w2_ = load_expert_weights(loader, base, "w2", mc26::HIDDEN_SIZE, mc26::EXPERT_INTERMEDIATE_SIZE);
    w3_ = load_expert_weights(loader, base, "w3", mc26::EXPERT_INTERMEDIATE_SIZE, mc26::HIDDEN_SIZE);
}

void PhiMoE::forward(const DeviceTensor& x, DeviceTensor& y) const {
    if (x.ndim() != 2 || x.size(1) != mc26::HIDDEN_SIZE)
        throw std::invalid_argument("GPU PhiMoE expects [rows,hidden_size]");
    const auto rows = x.size(0), width = x.size(1);
    DeviceTensor result({rows, width}, false);
    if (rows == 0) { y = std::move(result); return; }
    DeviceTensor router({rows, mc26::NUM_EXPERTS}, false);
    layer_ops::router_scores(x, gate_, router);
    DeviceIntBuffer counts(mc26::NUM_EXPERTS);
    DeviceIntBuffer assignments(mc26::NUM_EXPERTS * rows);
    DeviceIntBuffer offsets(mc26::NUM_EXPERTS + 1), slots(rows * 2);
    layer_ops::route_tokens(router, counts.data(), assignments.data(), slots.data());
    expert_offsets_kernel<<<1,32>>>(counts.data(), offsets.data(), slots.data(), rows);
    check_cuda_error(cudaGetLastError(), "GPU expert offsets kernel");
    DeviceTensor input({rows * 2, width}, false);
    const dim3 grid(static_cast<unsigned int>(std::min<std::size_t>((rows * width + 255) / 256, 128)),
                    mc26::NUM_EXPERTS);
    gather_grouped_kernel<<<grid,256>>>(x.data(), assignments.data(), counts.data(), offsets.data(),
                                       input.data(), rows, width);
    check_cuda_error(cudaGetLastError(), "GPU grouped expert gather kernel");
    DeviceTensor gate({rows * 2, mc26::EXPERT_INTERMEDIATE_SIZE}, false), up(gate.shape(), false);
    tensor_ops::grouped_matmul(input, w1_, gate, offsets.data());
    tensor_ops::grouped_matmul(input, w3_, up, offsets.data());
    tensor_ops::silu_mul_inplace(gate, up);
    DeviceTensor output({rows * 2, width}, false);
    tensor_ops::grouped_matmul(gate, w2_, output, offsets.data());
    combine_grouped_kernel<<<blocks_for(result.size()),256>>>(output.data(), slots.data(),
                                                              result.data(), result.size(), width);
    check_cuda_error(cudaGetLastError(), "GPU grouped expert combine kernel");
    y = std::move(result);
}

PhiAttention::PhiAttention(const ModelLoader& loader, std::size_t layer_idx)
    : qkv_weight_(load_qkv(loader, "model.layers." + std::to_string(layer_idx) + ".self_attn", "weight")),
      qkv_bias_(load_qkv(loader, "model.layers." + std::to_string(layer_idx) + ".self_attn", "bias")),
      o_proj_(loader, "model.layers." + std::to_string(layer_idx) + ".self_attn.o_proj.weight", "model.layers." + std::to_string(layer_idx) + ".self_attn.o_proj.bias") {}

void PhiAttention::forward(const DeviceTensor& x, DeviceTensor& y,
                           std::size_t sequence_length, KVCache& cache,
                           const int* positions) const {
    if (x.ndim() != 2 || x.size(1) != mc26::HIDDEN_SIZE)
        throw std::invalid_argument("GPU PhiAttention expects [rows,hidden_size]");
    const auto s = x.size(0);
    if (s == 0) { y = DeviceTensor({0, mc26::HIDDEN_SIZE}); return; }
    if (sequence_length == 0 || s % sequence_length != 0 || !positions || !cache.rope ||
        cache.key.ndim() != 2 || cache.key.shape() != cache.value.shape() ||
        cache.key.size(1) != mc26::NUM_KV_HEADS * mc26::HEAD_DIM ||
        cache.key.size(0) % (s / sequence_length) != 0 ||
        cache.key.size(0) / (s / sequence_length) < sequence_length ||
        cache.key.device() != x.device() || cache.value.device() != x.device())
        throw std::invalid_argument("invalid attention KV cache or positions");
    const auto capacity = cache.key.size(0) / (s / sequence_length);
    DeviceTensor packed({s, qkv_weight_.size(1)}, false);
    tensor_ops::matmul(x, qkv_weight_, packed, &qkv_bias_);
    DeviceTensor q({s, mc26::NUM_ATTENTION_HEADS * mc26::HEAD_DIM}, false);
    const auto pairs = s * (mc26::NUM_ATTENTION_HEADS + mc26::NUM_KV_HEADS) * mc26::HEAD_DIM / 2;
    qkv_rope_cache_kernel<<<blocks_for(pairs),256>>>(packed.data(), q.data(), cache.key.data(),
        cache.value.data(), cache.rope, positions, s, sequence_length, capacity);
    check_cuda_error(cudaGetLastError(), "GPU QKV RoPE cache kernel");
    DeviceTensor out({s, mc26::NUM_ATTENTION_HEADS * mc26::HEAD_DIM}, false);
    layer_ops::grouped_query_attention(q, cache.key, cache.value, out, mc26::NUM_ATTENTION_HEADS,
        mc26::NUM_KV_HEADS, mc26::HEAD_DIM, mc26::SLIDING_WINDOW, sequence_length,
        capacity, positions);
    o_proj_.forward(out, y);
}

PhiDecoderLayer::PhiDecoderLayer(const ModelLoader& loader, std::size_t layer_idx)
    : input_norm_weight_(loader.load_device("model.layers." + std::to_string(layer_idx) + ".input_layernorm.weight")),
      input_norm_bias_(loader.load_device("model.layers." + std::to_string(layer_idx) + ".input_layernorm.bias")),
      post_norm_weight_(loader.load_device("model.layers." + std::to_string(layer_idx) + ".post_attention_layernorm.weight")),
      post_norm_bias_(loader.load_device("model.layers." + std::to_string(layer_idx) + ".post_attention_layernorm.bias")),
      attention_(loader, layer_idx), moe_(loader, layer_idx) {}

void PhiDecoderLayer::forward(const DeviceTensor& x, DeviceTensor& y,
                              std::size_t sequence_length, KVCache& cache,
                              const int* positions) const {
    DeviceTensor normed(x.shape(), false), attn;
    tensor_ops::layer_norm(x, input_norm_weight_, input_norm_bias_, mc26::NORM_EPS,
                           normed);
    attention_.forward(normed, attn, sequence_length, cache, positions);
    tensor_ops::add_inplace(attn, x);
    DeviceTensor post(attn.shape(), false), ff;
    tensor_ops::layer_norm(attn, post_norm_weight_, post_norm_bias_, mc26::NORM_EPS,
                           post);
    moe_.forward(post, ff);
    tensor_ops::add_inplace(ff, attn);
    y = std::move(ff);
}
