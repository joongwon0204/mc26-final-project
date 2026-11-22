#pragma once

#include "layer.h"
#include <string>
#include <vector>

class PhiTinyMoEModel {
public:
    explicit PhiTinyMoEModel(const std::string& model_file);

    // Called on every MPI rank. Join student threads before returning.
    void generate_decode(std::size_t max_new_tokens) const;

    // Run a ready batch on this rank's GPU, including prefill and token decoding.
    void decode_batch(const std::vector<std::vector<int>>& input_ids,
                      std::size_t max_new_tokens,
                      Tensor& logits,
                      std::vector<std::vector<int>>& generated_ids) const;

    struct PrefixCacheStats {
        std::size_t entries, requests, hits, reused_tokens;
    };
    PrefixCacheStats prefix_cache_stats() const {
        return {prefix_cache_.empty() ? 0u : 1u, prefix_requests_, prefix_hits_, prefix_hits_};
    }

private:
    void forward(const std::vector<std::vector<int>>& input_ids,
                 const std::vector<int>& positions, std::vector<KVCache>& cache,
                 Tensor& logits) const;

    int device_;
    ModelLoader loader_;
    DeviceTensor embeddings_;
    DeviceTensor rope_;
    DeviceTensor final_norm_weight_, final_norm_bias_;
    Linear lm_head_;
    std::vector<PhiDecoderLayer> layers_;
    mutable std::vector<KVCache> prefix_cache_;
    mutable int prefix_token_ = -1;
    mutable std::size_t prefix_requests_ = 0, prefix_hits_ = 0;
};
