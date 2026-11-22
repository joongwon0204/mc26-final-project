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

__global__ void last_rows_kernel(const float* hidden, const int* last_rows, float* last,
                                  std::size_t batch, std::size_t width) {
    const std::size_t start = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = start; i < batch * width; i += stride)
        last[i] = hidden[static_cast<std::size_t>(last_rows[i / width]) * width + i % width];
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

void PhiTinyMoEModel::forward(const std::vector<std::vector<int>>& input_ids,
                             Tensor& logits) const {
    if (input_ids.empty()) throw std::invalid_argument("empty input");
    const auto batch = input_ids.size();
    std::size_t sequence_length = 0;
    for (const auto& row : input_ids) {
        if (row.empty() || row.size() > mc26::MAX_POSITION_EMBEDDINGS)
            throw std::invalid_argument("invalid sequence length");
        sequence_length = std::max(sequence_length, row.size());
        for (const int token : row)
            if (token < 0 || static_cast<std::size_t>(token) >= mc26::VOCAB_SIZE)
                throw std::invalid_argument("token out of vocabulary");
    }
    const auto rows = batch * sequence_length;
    // Right padding cannot affect valid tokens because attention is causal.
    std::vector<int> padded_ids(rows, 0), last_rows(batch);
    for (std::size_t b = 0; b < batch; ++b) {
        std::copy(input_ids[b].begin(), input_ids[b].end(), padded_ids.begin() + b * sequence_length);
        last_rows[b] = static_cast<int>(b * sequence_length + input_ids[b].size() - 1);
    }
    check_cuda_error(cudaSetDevice(device_), "select model GPU");
    DeviceIntBuffer ids(rows), device_last_rows(batch);
    check_cuda_error(cudaMemcpy(ids.data(), padded_ids.data(), rows * sizeof(int),
                                 cudaMemcpyHostToDevice), "upload token IDs");
    check_cuda_error(cudaMemcpy(device_last_rows.data(), last_rows.data(), batch * sizeof(int),
                                 cudaMemcpyHostToDevice), "upload last token positions");
    DeviceTensor hidden({rows, mc26::HIDDEN_SIZE});
    const auto blocks = static_cast<unsigned int>(
        std::min<std::size_t>((hidden.size() - 1) / 256 + 1, 65535));
    embedding_kernel<<<blocks, 256>>>(ids.data(), embeddings_.data(), hidden.data(), rows,
                                      mc26::HIDDEN_SIZE);
    check_cuda_error(cudaGetLastError(), "GPU embedding kernel");
    for (const auto& layer : layers_) {
        DeviceTensor next;
        layer.forward(hidden, next, sequence_length);
        hidden = std::move(next);
    }
    DeviceTensor normed(hidden.shape());
    tensor_ops::layer_norm(hidden, final_norm_weight_, final_norm_bias_, mc26::NORM_EPS,
                           normed);
    DeviceTensor last({batch, mc26::HIDDEN_SIZE}), device_logits;
    const auto last_blocks = static_cast<unsigned int>((last.size() - 1) / 256 + 1);
    last_rows_kernel<<<last_blocks, 256>>>(normed.data(), device_last_rows.data(), last.data(),
                                          batch, mc26::HIDDEN_SIZE);
    check_cuda_error(cudaGetLastError(), "select last hidden states");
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

    while (online_dequeue_requests(input_ids, request_ids, priorities, 8)) {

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

    auto prefixes = input_ids;
    for (std::size_t step = 0; step < max_new_tokens; ++step) {
        std::vector<std::size_t> active;
        std::vector<std::vector<int>> inputs;
        for (std::size_t b = 0; b < batch; ++b) {
            if (!generated_ids[b].empty() && generated_ids[b].back() == mc26::EOS_TOKEN_ID)
                continue;
            active.push_back(b);
            inputs.push_back(prefixes[b]);
        }
        if (active.empty()) break;
        Tensor step_logits;
        forward(inputs, step_logits);
        for (std::size_t row = 0; row < active.size(); ++row) {
            const auto b = active[row];
            const float* scores = step_logits.data() + row * mc26::VOCAB_SIZE;
            const int next_token = static_cast<int>(
                std::max_element(scores, scores + mc26::VOCAB_SIZE) - scores);
            std::copy_n(scores, mc26::VOCAB_SIZE,
                        logits.data() + (b * max_new_tokens + step) * mc26::VOCAB_SIZE);
            generated_ids[b].push_back(next_token);
            if (next_token != mc26::EOS_TOKEN_ID) prefixes[b].push_back(next_token);
        }
    }
}
