#include "model.h"
#include "config.h"
#include "online_env.h"
#include <mpi.h>
#include <algorithm>
#include <stdexcept>
#include <utility>

namespace {

int select_model_device() {
    int count = 0;
    check_cuda_error(cudaGetDeviceCount(&count), "model cudaGetDeviceCount");
    if (count == 0) throw std::runtime_error("GPU inference requires a CUDA device");
    MPI_Comm local = MPI_COMM_NULL;
    if (MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local)
        != MPI_SUCCESS) throw std::runtime_error("cannot determine MPI local rank");
    int rank = 0;
    const int status = MPI_Comm_rank(local, &rank);
    MPI_Comm_free(&local);
    if (status != MPI_SUCCESS) throw std::runtime_error("cannot read MPI local rank");
    const int device = rank % count;
    check_cuda_error(cudaSetDevice(device), "model cudaSetDevice");
    return device;
}

__global__ void embedding_kernel(const int* ids, const float* embeddings, float* hidden,
                                  std::size_t rows, std::size_t width) {
    const std::size_t start = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = start; i < rows * width; i += stride)
        hidden[i] = embeddings[static_cast<std::size_t>(ids[i / width]) * width + i % width];
}

} // namespace

PhiTinyMoEModel::PhiTinyMoEModel(const std::string& model_file)
    : device_(select_model_device()),
      loader_(model_file),
      embeddings_(loader_.load_device("model.embed_tokens.weight")),
      final_norm_weight_(loader_.load_device("model.norm.weight")),
      final_norm_bias_(loader_.load_device("model.norm.bias")),
      lm_head_(loader_, "lm_head.weight", "lm_head.bias") {
    layers_.reserve(mc26::NUM_LAYERS);
    for (std::size_t i = 0; i < mc26::NUM_LAYERS; ++i) layers_.emplace_back(loader_, i);
}

void PhiTinyMoEModel::forward(const std::vector<int>& input_ids, Tensor& logits) const {
    if (input_ids.empty()) throw std::invalid_argument("empty input");
    const std::size_t s = input_ids.size();
    if (s > mc26::MAX_POSITION_EMBEDDINGS) throw std::invalid_argument("sequence is too long");
    for (const int token : input_ids) {
        if (token < 0 || static_cast<std::size_t>(token) >= mc26::VOCAB_SIZE) throw std::invalid_argument("token out of vocabulary");
    }
    check_cuda_error(cudaSetDevice(device_), "select model GPU");
    DeviceIntBuffer ids(s);
    check_cuda_error(cudaMemcpy(ids.data(), input_ids.data(), s * sizeof(int),
                                 cudaMemcpyHostToDevice), "upload token IDs");
    DeviceTensor hidden({s, mc26::HIDDEN_SIZE});
    const auto blocks = static_cast<unsigned int>(
        std::min<std::size_t>((hidden.size() - 1) / 256 + 1, 65535));
    embedding_kernel<<<blocks, 256>>>(ids.data(), embeddings_.data(), hidden.data(), s,
                                      mc26::HIDDEN_SIZE);
    check_cuda_error(cudaGetLastError(), "GPU embedding kernel");
    for (const auto& layer : layers_) {
        DeviceTensor next;
        layer.forward(hidden, next);
        hidden = std::move(next);
    }
    DeviceTensor normed(hidden.shape());
    tensor_ops::layer_norm(hidden, final_norm_weight_, final_norm_bias_, mc26::NORM_EPS,
                           normed);
    DeviceTensor last({1, mc26::HIDDEN_SIZE}), device_logits;
    check_cuda_error(cudaMemcpy(last.data(), normed.data() + (s - 1) * mc26::HIDDEN_SIZE,
                                 mc26::HIDDEN_SIZE * sizeof(float), cudaMemcpyDeviceToDevice),
                      "select last hidden state");
    lm_head_.forward(last, device_logits);
    device_logits.copy_to_host(logits);
}

void PhiTinyMoEModel::generate_decode(std::size_t max_new_tokens) const {
    int mpi_rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    // Only rank 0 owns the online queue. Add MPI worker/distribution code here.
    if (mpi_rank != 0) return;

    if (max_new_tokens == 0) {
        throw std::invalid_argument("max_new_tokens must be positive");
    }

    std::vector<std::vector<int>> input_ids;
    std::vector<std::size_t> request_ids;
    std::vector<int> priorities;

    while (online_dequeue_requests(input_ids, request_ids, priorities, 1)) {

        Tensor logits;
        std::vector<std::vector<int>> generated_ids;
        decode_batch(input_ids, max_new_tokens, logits, generated_ids);

        online_submit_output(request_ids, std::move(logits), std::move(generated_ids));
    }
}

void PhiTinyMoEModel::decode_batch(
    const std::vector<std::vector<int>>& input_ids,
    std::size_t max_new_tokens,
    Tensor& logits,
    std::vector<std::vector<int>>& generated_ids) const {
    const std::size_t batch = input_ids.size();
    logits = Tensor({batch, max_new_tokens, mc26::VOCAB_SIZE});
    generated_ids.assign(batch, {});

    for (std::size_t b = 0; b < batch; ++b) {
        std::vector<int> prefix = input_ids[b];
        generated_ids[b].reserve(max_new_tokens);

        for (std::size_t step = 0; step < max_new_tokens; ++step) {
            Tensor one_logits;
            forward(prefix, one_logits);

            int next_token = 0;
            float best_logit = one_logits.at(0, 0);
            for (std::size_t v = 1; v < mc26::VOCAB_SIZE; ++v) {
                const float value = one_logits.at(0, v);
                if (value > best_logit) {
                    best_logit = value;
                    next_token = static_cast<int>(v);
                }
            }

            for (std::size_t v = 0; v < mc26::VOCAB_SIZE; ++v) {
                logits.at(b, step, v) = one_logits.at(0, v);
            }
            generated_ids[b].push_back(next_token);

            if (next_token == mc26::EOS_TOKEN_ID) break;
            prefix.push_back(next_token);
        }
    }
}
