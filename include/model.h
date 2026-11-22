#pragma once

#include "layer.h"
#include <string>
#include <vector>

class PhiTinyMoEModel {
public:
    explicit PhiTinyMoEModel(const std::string& model_file);

    // Called on every MPI rank. Join student threads before returning.
    void generate_decode(std::size_t max_new_tokens) const;

private:
    void forward(const std::vector<std::vector<int>>& input_ids,
                 const std::vector<int>& positions, std::vector<KVCache>& cache,
                 Tensor& logits) const;

    void decode_batch(const std::vector<std::vector<int>>& input_ids,
                      std::size_t max_new_tokens,
                      Tensor& logits,
                      std::vector<std::vector<int>>& generated_ids) const;

    int device_;
    ModelLoader loader_;
    DeviceTensor embeddings_;
    DeviceTensor final_norm_weight_, final_norm_bias_;
    Linear lm_head_;
    std::vector<PhiDecoderLayer> layers_;
};
