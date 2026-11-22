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
        for (std::size_t key = begin + tid; key <= position; key += blockDim.x) {
            float score = 0.0f;
            for (std::size_t d = 0; d < dim; ++d)
                score = __fadd_rn(score, __fmul_rn(q[query * q_width + q_head * dim + d],
                                                  k[(key_base + key) * kv_width + kv_head * dim + d]));
            scores[key] = __fdiv_rn(score, scale);
            local_maximum = fmaxf(local_maximum, scores[key]);
        }
        reduction[tid] = local_maximum;
        __syncthreads();
        for (unsigned int stride = THREADS / 2; stride > 0; stride /= 2) {
            if (tid < stride) reduction[tid] = fmaxf(reduction[tid], reduction[tid + stride]);
            __syncthreads();
        }
        if (tid == 0) maximum = reduction[0];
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

__global__ void route_kernel(const float* logits, std::size_t rows,
                              int* counts, int* assignments) {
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
            first = best;
        }
    }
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

void route_tokens(const DeviceTensor& scores, int* counts, int* assignments) {
    if (scores.ndim() != 2 || scores.size(1) != mc26::NUM_EXPERTS || counts == nullptr ||
        scores.size(0) > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        (scores.size(0) != 0 && assignments == nullptr))
        throw std::invalid_argument("GPU MoE routing shape or buffers mismatch");
    if (scores.size() == 0) {
        check_cuda_error(cudaMemset(counts, 0, mc26::NUM_EXPERTS * sizeof(int)), "zero expert counts");
        return;
    }
    check_cuda_error(cudaMemset(counts, 0, mc26::NUM_EXPERTS * sizeof(int)), "zero expert counts");
    route_kernel<<<blocks_for(scores.size(0)), THREADS>>>(scores.data(), scores.size(0), counts, assignments);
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
    : weight_(loader.load_device(weight)) {
    if (!bias.empty() && loader.has(bias)) bias_ = loader.load_device(bias);
}

void Linear::forward(const DeviceTensor& x, DeviceTensor& y) const {
    if (x.ndim() != 2 || weight_.ndim() != 2 || x.size(1) != weight_.size(1))
        throw std::invalid_argument("GPU Linear expects [rows,input_size]");
    DeviceTensor result({x.size(0), weight_.size(0)});
    tensor_ops::matmul_transposed(x, weight_, result);
    if (bias_.size()) tensor_ops::add_bias_inplace(result, bias_);
    y = std::move(result);
}

PhiMLP::PhiMLP(const ModelLoader& loader, const std::string& prefix)
    : w1_(loader.load_device(prefix + ".w1.weight")),
      w2_(loader.load_device(prefix + ".w2.weight")),
      w3_(loader.load_device(prefix + ".w3.weight")) {}

void PhiMLP::forward(const DeviceTensor& x, DeviceTensor& y) const {
    if (x.ndim() != 2 || x.size(1) != w1_.size(1))
        throw std::invalid_argument("GPU PhiMLP expects [rows,hidden_size]");
    DeviceTensor gate({x.size(0), w1_.size(0)}), up({x.size(0), w3_.size(0)});
    tensor_ops::matmul_transposed(x, w1_, gate);
    tensor_ops::silu(gate, gate);
    tensor_ops::matmul_transposed(x, w3_, up);
    tensor_ops::mul(gate, up, gate);
    DeviceTensor result({x.size(0), w2_.size(0)});
    tensor_ops::matmul_transposed(gate, w2_, result);
    y = std::move(result);
}

PhiMoE::PhiMoE(const ModelLoader& loader, std::size_t layer_idx) {
    const std::string base = "model.layers." + std::to_string(layer_idx) + ".block_sparse_moe";
    gate_ = loader.load_device(base + ".gate.weight");
    experts_.reserve(mc26::NUM_EXPERTS);
    for (std::size_t e = 0; e < mc26::NUM_EXPERTS; ++e)
        experts_.emplace_back(loader, base + ".experts." + std::to_string(e));
}

void PhiMoE::forward(const DeviceTensor& x, DeviceTensor& y) const {
    if (x.ndim() != 2 || x.size(1) != mc26::HIDDEN_SIZE)
        throw std::invalid_argument("GPU PhiMoE expects [rows,hidden_size]");
    const auto rows = x.size(0), width = x.size(1);
    DeviceTensor result({rows, width});
    if (rows == 0) { y = std::move(result); return; }
    DeviceTensor router({rows, mc26::NUM_EXPERTS});
    tensor_ops::matmul_transposed(x, gate_, router);
    DeviceIntBuffer counts(mc26::NUM_EXPERTS);
    DeviceIntBuffer assignments(mc26::NUM_EXPERTS * rows);
    layer_ops::route_tokens(router, counts.data(), assignments.data());
    // Only control metadata returns to the CPU; activations stay on the GPU.
    std::array<int, mc26::NUM_EXPERTS> host_counts{};
    check_cuda_error(cudaMemcpy(host_counts.data(), counts.data(), sizeof(host_counts),
                                 cudaMemcpyDeviceToHost), "copy expert counts");
    for (std::size_t e = 0; e < mc26::NUM_EXPERTS; ++e) {
        const auto count = static_cast<std::size_t>(host_counts[e]);
        if (count == 0) continue;
        DeviceTensor input({count, width}), output;
        const auto* tokens = assignments.data() + e * rows;
        layer_ops::gather_expert(x, tokens, input);
        experts_[e].forward(input, output);
        // One stream and ascending expert order preserve CPU accumulation order.
        layer_ops::combine_expert(output, tokens, result);
    }
    y = std::move(result);
}

PhiAttention::PhiAttention(const ModelLoader& loader, std::size_t layer_idx)
    : q_proj_(loader, "model.layers." + std::to_string(layer_idx) + ".self_attn.q_proj.weight", "model.layers." + std::to_string(layer_idx) + ".self_attn.q_proj.bias"),
      k_proj_(loader, "model.layers." + std::to_string(layer_idx) + ".self_attn.k_proj.weight", "model.layers." + std::to_string(layer_idx) + ".self_attn.k_proj.bias"),
      v_proj_(loader, "model.layers." + std::to_string(layer_idx) + ".self_attn.v_proj.weight", "model.layers." + std::to_string(layer_idx) + ".self_attn.v_proj.bias"),
      o_proj_(loader, "model.layers." + std::to_string(layer_idx) + ".self_attn.o_proj.weight", "model.layers." + std::to_string(layer_idx) + ".self_attn.o_proj.bias") {}

void PhiAttention::forward(const DeviceTensor& x, DeviceTensor& y,
                           std::size_t sequence_length, KVCache& cache,
                           const int* positions) const {
    if (x.ndim() != 2 || x.size(1) != mc26::HIDDEN_SIZE)
        throw std::invalid_argument("GPU PhiAttention expects [rows,hidden_size]");
    const auto s = x.size(0);
    DeviceTensor q, k, v; q_proj_.forward(x, q); k_proj_.forward(x, k); v_proj_.forward(x, v);
    tensor_ops::apply_rope(q, k, s, mc26::NUM_ATTENTION_HEADS, mc26::NUM_KV_HEADS,
        mc26::HEAD_DIM, mc26::ROPE_THETA, 0, sequence_length, positions);
    if (s == 0) { y = DeviceTensor({0, mc26::HIDDEN_SIZE}); return; }
    layer_ops::cache_kv(k, v, cache, sequence_length, positions);
    DeviceTensor out({s, mc26::NUM_ATTENTION_HEADS * mc26::HEAD_DIM});
    layer_ops::grouped_query_attention(q, cache.key, cache.value, out, mc26::NUM_ATTENTION_HEADS,
        mc26::NUM_KV_HEADS, mc26::HEAD_DIM, mc26::SLIDING_WINDOW, sequence_length,
        cache.key.size(0) / (s / sequence_length), positions);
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
    DeviceTensor normed(x.shape()), attn;
    tensor_ops::layer_norm(x, input_norm_weight_, input_norm_bias_, mc26::NORM_EPS,
                           normed);
    attention_.forward(normed, attn, sequence_length, cache, positions);
    tensor_ops::add_inplace(attn, x);
    DeviceTensor post(attn.shape()), ff;
    tensor_ops::layer_norm(attn, post_norm_weight_, post_norm_bias_, mc26::NORM_EPS,
                           post);
    moe_.forward(post, ff);
    tensor_ops::add_inplace(ff, attn);
    y = std::move(ff);
}
