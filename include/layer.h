#pragma once

#include "config.h"
#include "model_loader.h"
#include "tensor.h"
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

class Linear {
public:
    Linear() = default;
    Linear(const ModelLoader& loader, const std::string& weight, const std::string& bias = "");
    void forward(const DeviceTensor& x, DeviceTensor& y) const;
private:
    DeviceTensor weight_;
    DeviceTensor bias_;
};

class PhiMoE {
public:
    PhiMoE(const ModelLoader& loader, std::size_t layer_idx);
    void forward(const DeviceTensor& x, DeviceTensor& y) const;
private:
    DeviceTensor gate_, w1_, w2_, w3_;
};

// Per-layer FP32 K/V, each [batch * capacity, kv_heads * head_dim].
struct KVCache {
    DeviceTensor key, value;
    const float* rope = nullptr;
};

class PhiAttention {
public:
    PhiAttention(const ModelLoader& loader, std::size_t layer_idx);
    void forward(const DeviceTensor& x, DeviceTensor& y,
                 std::size_t sequence_length, KVCache& cache,
                 const int* positions) const;
private:
    DeviceTensor qkv_weight_, qkv_bias_;
    Linear o_proj_;
};

class PhiDecoderLayer {
public:
    PhiDecoderLayer(const ModelLoader& loader, std::size_t layer_idx);
    void forward(const DeviceTensor& x, DeviceTensor& y,
                 std::size_t sequence_length, KVCache& cache,
                 const int* positions) const;
private:
    DeviceTensor input_norm_weight_, input_norm_bias_;
    DeviceTensor post_norm_weight_, post_norm_bias_;
    PhiAttention attention_;
    PhiMoE moe_;
};

namespace layer_ops {
// Router projection preserves the reference's FP32 accumulation order.
void router_scores(const DeviceTensor& x, const DeviceTensor& weight, DeviceTensor& scores);
// Q rows: batch * sequence_length; K/V rows: batch * cache_capacity.
// Zero lengths use the query length. Optional GPU positions[batch] are offsets;
// each must be nonnegative and position + sequence_length <= cache_capacity.
void grouped_query_attention(const DeviceTensor& q, const DeviceTensor& k,
                             const DeviceTensor& v, DeviceTensor& out,
                             std::size_t q_heads, std::size_t kv_heads,
                             std::size_t head_dim, std::size_t sliding_window,
                             std::size_t sequence_length = 0,
                             std::size_t cache_capacity = 0,
                             const int* positions = nullptr);
// Append K/V at GPU positions[batch]; same bounds as attention above.
void cache_kv(const DeviceTensor& k, const DeviceTensor& v, KVCache& cache,
              std::size_t sequence_length, const int* positions);
// Buffers: counts[NUM_EXPERTS], assignments[NUM_EXPERTS*S], on the current GPU.
void route_tokens(const DeviceTensor& scores, int* counts, int* assignments,
                  int* slots = nullptr);
// Token indices must be distinct within one expert and in range.
void gather_expert(const DeviceTensor& x, const int* tokens, DeviceTensor& packed);
void combine_expert(const DeviceTensor& packed, const int* tokens, DeviceTensor& y);
}
