#include "model.h"
#include "config.h"
#include "online_env.h"
#include <mpi.h>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace {

constexpr int input_tag = 100, tokens_tag = 101, logits_tag = 102;

// Host-buffer messages: row count, then each row's length and token IDs.
void send_rows(const std::vector<std::vector<int>>& rows, int destination, int tag) {
    std::vector<int> packed{static_cast<int>(rows.size())};
    for (const auto& row : rows) {
        packed.push_back(static_cast<int>(row.size()));
        packed.insert(packed.end(), row.begin(), row.end());
    }
    MPI_Send(packed.data(), static_cast<int>(packed.size()), MPI_INT, destination, tag, MPI_COMM_WORLD);
}

std::vector<std::vector<int>> receive_rows(int source, int tag) {
    MPI_Status status;
    MPI_Probe(source, tag, MPI_COMM_WORLD, &status);
    int count = 0;
    MPI_Get_count(&status, MPI_INT, &count);
    if (count <= 0) throw std::runtime_error("empty DP message");
    std::vector<int> packed(count);
    MPI_Recv(packed.data(), count, MPI_INT, source, tag, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    if (packed[0] < 0 || packed[0] > count - 1) throw std::runtime_error("invalid DP batch size");
    std::vector<std::vector<int>> rows(packed[0]);
    std::size_t offset = 1;
    for (auto& row : rows) {
        if (offset >= packed.size() || packed[offset] < 0 ||
            static_cast<std::size_t>(packed[offset]) > packed.size() - offset - 1)
            throw std::runtime_error("invalid DP token row");
        const auto length = static_cast<std::size_t>(packed[offset++]);
        row.assign(packed.begin() + offset, packed.begin() + offset + length);
        offset += length;
    }
    if (offset != packed.size()) throw std::runtime_error("invalid DP message length");
    return rows;
}

// Broadcast one immutable first-token K/V to the matching requests in this batch.
__global__ void restore_prefix_kernel(const float* source_key, const float* source_value,
                                      float* key, float* value, const int* positions,
                                      std::size_t batch, std::size_t capacity) {
    constexpr auto width = mc26::NUM_KV_HEADS * mc26::HEAD_DIM;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < batch * width;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const auto row = i / width, column = i % width;
        if (positions[row] == 0) continue;
        const auto target = row * capacity * width + column;
        key[target] = source_key[column];
        value[target] = source_value[column];
    }
}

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
      rope_({mc26::MAX_POSITION_EMBEDDINGS, mc26::HEAD_DIM}, false),
      final_norm_weight_(loader_.load_device("model.norm.weight")),
      final_norm_bias_(loader_.load_device("model.norm.bias")),
      lm_head_(loader_, "lm_head.weight", "lm_head.bias") {
    tensor_ops::build_rope_table(rope_, mc26::ROPE_THETA);
    layers_.reserve(mc26::NUM_LAYERS);
    for (std::size_t i = 0; i < mc26::NUM_LAYERS; ++i) layers_.emplace_back(loader_, i);
}

void PhiTinyMoEModel::forward(const std::vector<std::vector<int>>& input_ids,
                             const std::vector<int>& positions, std::vector<KVCache>& cache,
                             Tensor& logits) const {
    if (input_ids.empty() || positions.size() != input_ids.size() ||
        cache.size() != layers_.size() || cache.front().key.ndim() != 2)
        throw std::invalid_argument("invalid input or KV cache");
    const auto batch = input_ids.size();
    if (cache.front().key.size(0) % batch != 0)
        throw std::invalid_argument("KV cache batch mismatch");
    const auto capacity = cache.front().key.size(0) / batch;
    std::size_t sequence_length = 0;
    for (const auto& row : input_ids) {
        if (row.empty() || row.size() > mc26::MAX_POSITION_EMBEDDINGS)
            throw std::invalid_argument("invalid sequence length");
        sequence_length = std::max(sequence_length, row.size());
        for (const int token : row)
            if (token < 0 || static_cast<std::size_t>(token) >= mc26::VOCAB_SIZE)
                throw std::invalid_argument("token out of vocabulary");
    }
    for (const int position : positions)
        if (position < 0 || sequence_length > capacity ||
            static_cast<std::size_t>(position) > capacity - sequence_length)
            throw std::invalid_argument("sequence exceeds KV cache capacity");
    const auto rows = batch * sequence_length;
    // Right padding cannot affect valid tokens because attention is causal.
    std::vector<int> padded_ids(rows, 0), last_rows(batch);
    for (std::size_t b = 0; b < batch; ++b) {
        std::copy(input_ids[b].begin(), input_ids[b].end(), padded_ids.begin() + b * sequence_length);
        last_rows[b] = static_cast<int>(b * sequence_length + input_ids[b].size() - 1);
    }
    check_cuda_error(cudaSetDevice(device_), "select model GPU");
    DeviceIntBuffer ids(rows), device_last_rows(batch), device_positions(batch);
    check_cuda_error(cudaMemcpy(ids.data(), padded_ids.data(), rows * sizeof(int),
                                 cudaMemcpyHostToDevice), "upload token IDs");
    check_cuda_error(cudaMemcpy(device_last_rows.data(), last_rows.data(), batch * sizeof(int),
                                 cudaMemcpyHostToDevice), "upload last token positions");
    check_cuda_error(cudaMemcpy(device_positions.data(), positions.data(), batch * sizeof(int),
                                 cudaMemcpyHostToDevice), "upload KV cache positions");
    DeviceTensor hidden({rows, mc26::HIDDEN_SIZE}, false);
    const auto blocks = static_cast<unsigned int>(
        std::min<std::size_t>((hidden.size() - 1) / 256 + 1, 65535));
    embedding_kernel<<<blocks, 256>>>(ids.data(), embeddings_.data(), hidden.data(), rows,
                                      mc26::HIDDEN_SIZE);
    check_cuda_error(cudaGetLastError(), "GPU embedding kernel");
    for (std::size_t i = 0; i < layers_.size(); ++i) {
        DeviceTensor next;
        layers_[i].forward(hidden, next, sequence_length, cache[i], device_positions.data());
        hidden = std::move(next);
    }
    DeviceTensor normed(hidden.shape(), false);
    tensor_ops::layer_norm(hidden, final_norm_weight_, final_norm_bias_, mc26::NORM_EPS,
                           normed);
    DeviceTensor last({batch, mc26::HIDDEN_SIZE}, false), device_logits;
    const auto last_blocks = static_cast<unsigned int>((last.size() - 1) / 256 + 1);
    last_rows_kernel<<<last_blocks, 256>>>(normed.data(), device_last_rows.data(), last.data(),
                                          batch, mc26::HIDDEN_SIZE);
    check_cuda_error(cudaGetLastError(), "select last hidden states");
    lm_head_.forward(last, device_logits);
    device_logits.copy_to_host(logits);
}

void PhiTinyMoEModel::generate_decode(std::size_t max_new_tokens) const {
    int mpi_rank = 0, ranks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);

    if (max_new_tokens == 0) {
        throw std::invalid_argument("max_new_tokens must be positive");
    }

    if (mpi_rank != 0) {
        for (;;) {
            auto inputs = receive_rows(0, input_tag);
            if (inputs.empty()) return; // End of this inference run, including warm-up.
            Tensor logits;
            std::vector<std::vector<int>> generated;
            decode_batch(inputs, max_new_tokens, logits, generated);
            send_rows(generated, 0, tokens_tag);
            MPI_Send(logits.data(), static_cast<int>(logits.size()), MPI_FLOAT,
                     0, logits_tag, MPI_COMM_WORLD);
        }
    }

    struct Batch {
        std::vector<std::vector<int>> inputs;
        std::vector<std::size_t> ids;
    };
    std::vector<Batch> jobs(ranks);
    std::vector<bool> busy(ranks, false);
    std::mutex mutex;
    std::condition_variable changed;
    bool stopping = false;

    // One outstanding batch per GPU; only the dispatcher dequeues requests.
    auto serve = [&](int worker) {
        try {
            for (;;) {
                Batch batch;
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    changed.wait(lock, [&] { return stopping || !jobs[worker].inputs.empty(); });
                    if (jobs[worker].inputs.empty()) break;
                    batch = std::move(jobs[worker]);
                    jobs[worker] = {};
                }
                Tensor logits;
                std::vector<std::vector<int>> generated;
                if (worker == 0) {
                    decode_batch(batch.inputs, max_new_tokens, logits, generated);
                } else {
                    send_rows(batch.inputs, worker, input_tag);
                    generated = receive_rows(worker, tokens_tag);
                    logits = Tensor({batch.inputs.size(), max_new_tokens, mc26::VOCAB_SIZE});
                    MPI_Recv(logits.data(), static_cast<int>(logits.size()), MPI_FLOAT,
                             worker, logits_tag, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                }
                online_submit_output(batch.ids, std::move(logits), std::move(generated));
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    busy[worker] = false;
                }
                changed.notify_all();
            }
            if (worker != 0) send_rows({}, worker, input_tag);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "DP worker %d: %s\n", worker, error.what());
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    };
    std::vector<std::thread> workers;
    workers.reserve(ranks);
    for (int worker = 0; worker < ranks; ++worker) workers.emplace_back(serve, worker);

    int next = 0;
    std::size_t batches = 0, requests = 0, max_batch = 0, busy_skips = 0;
    for (;;) {
        int worker = next;
        {
            std::unique_lock<std::mutex> lock(mutex);
            changed.wait(lock, [&] { return std::find(busy.begin(), busy.end(), false) != busy.end(); });
            while (busy[worker]) {
                worker = (worker + 1) % ranks;
                ++busy_skips;
            }
        }
        Batch batch;
        std::vector<int> priorities;
        if (!online_dequeue_requests(batch.inputs, batch.ids, priorities,
                                      std::max<std::size_t>(1, online_pending_requests()))) break;

        // Nobody else dequeues: everything arriving during this turn belongs here.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(10);
        std::this_thread::sleep_until(deadline);
        const auto pending = online_pending_requests();
        if (pending != 0) {
            Batch extra;
            online_dequeue_requests(extra.inputs, extra.ids, priorities, pending);
            batch.inputs.insert(batch.inputs.end(), std::make_move_iterator(extra.inputs.begin()),
                                 std::make_move_iterator(extra.inputs.end()));
            batch.ids.insert(batch.ids.end(), extra.ids.begin(), extra.ids.end());
        }
        ++batches;
        requests += batch.inputs.size();
        max_batch = std::max(max_batch, batch.inputs.size());
        {
            std::lock_guard<std::mutex> lock(mutex);
            jobs[worker] = std::move(batch);
            busy[worker] = true;
        }
        changed.notify_all();
        next = (worker + 1) % ranks;
    }
    {
        std::lock_guard<std::mutex> lock(mutex);
        stopping = true;
    }
    changed.notify_all();
    for (auto& worker : workers) worker.join();
    std::printf("DP batches: window_ms=10 batches=%zu requests=%zu max_batch=%zu busy_skips=%zu\n",
                batches, requests, max_batch, busy_skips);
}

void PhiTinyMoEModel::decode_batch(
    const std::vector<std::vector<int>>& input_ids,
    std::size_t max_new_tokens,
    Tensor& logits,
    std::vector<std::vector<int>>& generated_ids) const {
    const std::size_t batch = input_ids.size();
    if (batch == 0 || max_new_tokens == 0)
        throw std::invalid_argument("empty batch or zero decode length");
    std::size_t prompt_length = 0;
    for (const auto& row : input_ids) {
        if (row.empty() || row.size() > mc26::MAX_POSITION_EMBEDDINGS)
            throw std::invalid_argument("invalid prompt length");
        prompt_length = std::max(prompt_length, row.size());
        for (const int token : row)
            if (token < 0 || static_cast<std::size_t>(token) >= mc26::VOCAB_SIZE)
                throw std::invalid_argument("token out of vocabulary");
    }
    if (max_new_tokens - 1 > mc26::MAX_POSITION_EMBEDDINGS - prompt_length)
        throw std::invalid_argument("decode exceeds model context length");
    // Prefill predicts the first token, so only the next max_new_tokens-1 enter K/V.
    auto capacity = prompt_length + max_new_tokens - 1;
    check_cuda_error(cudaSetDevice(device_), "select model GPU");
    auto inputs = input_ids;
    std::vector<int> positions(batch, 0);
    std::size_t suffix_length = 0;
    bool reuse = false;
    for (std::size_t b = 0; b < batch; ++b) {
        // A one-token prompt still needs its query to produce the first logits.
        if (!prefix_cache_.empty() && input_ids[b].size() > 1 && input_ids[b][0] == prefix_token_) {
            positions[b] = 1;
            inputs[b].erase(inputs[b].begin());
            reuse = true;
        }
        suffix_length = std::max(suffix_length, inputs[b].size());
    }
    if (suffix_length + (reuse ? 1 : 0) > mc26::MAX_POSITION_EMBEDDINGS) {
        // Mixed offsets near the context limit cannot share the padded query shape.
        inputs = input_ids;
        std::fill(positions.begin(), positions.end(), 0);
        reuse = false;
    } else {
        capacity = std::max(capacity, suffix_length + (reuse ? 1 : 0));
    }
    prefix_requests_ += batch;
    for (const int length : positions) {
        if (length > 0) ++prefix_hits_;
    }
    std::vector<KVCache> cache;
    cache.reserve(layers_.size());
    for (std::size_t i = 0; i < layers_.size(); ++i)
        cache.push_back({DeviceTensor({batch * capacity, mc26::NUM_KV_HEADS * mc26::HEAD_DIM}, false),
                         DeviceTensor({batch * capacity, mc26::NUM_KV_HEADS * mc26::HEAD_DIM}, false),
                         rope_.data()});
    if (reuse) {
        DeviceIntBuffer device_positions(batch);
        check_cuda_error(cudaMemcpy(device_positions.data(), positions.data(), batch * sizeof(int),
                                     cudaMemcpyHostToDevice), "upload prefix reuse mask");
        constexpr auto width = mc26::NUM_KV_HEADS * mc26::HEAD_DIM;
        const auto blocks = static_cast<unsigned int>(std::min<std::size_t>((batch * width + 255) / 256, 65535));
        for (std::size_t layer = 0; layer < layers_.size(); ++layer) {
            restore_prefix_kernel<<<blocks,256>>>(prefix_cache_[layer].key.data(), prefix_cache_[layer].value.data(),
                cache[layer].key.data(), cache[layer].value.data(), device_positions.data(), batch, capacity);
            check_cuda_error(cudaGetLastError(), "restore shared prefix KV");
        }
    }
    logits = Tensor({batch, max_new_tokens, mc26::VOCAB_SIZE});
    generated_ids.assign(batch, {});

    for (std::size_t step = 0; step < max_new_tokens; ++step) {
        Tensor step_logits;
        forward(inputs, positions, cache, step_logits);
        if (step == 0 && prefix_cache_.empty()) {
            std::vector<KVCache> saved;
            saved.reserve(layers_.size());
            constexpr auto width = mc26::NUM_KV_HEADS * mc26::HEAD_DIM;
            for (const auto& layer : cache) {
                saved.push_back({DeviceTensor({1, width}, false), DeviceTensor({1, width}, false), rope_.data()});
                check_cuda_error(cudaMemcpyAsync(saved.back().key.data(), layer.key.data(),
                    width * sizeof(float), cudaMemcpyDeviceToDevice, 0), "save first-token K");
                check_cuda_error(cudaMemcpyAsync(saved.back().value.data(), layer.value.data(),
                    width * sizeof(float), cudaMemcpyDeviceToDevice, 0), "save first-token V");
            }
            prefix_cache_ = std::move(saved);
            prefix_token_ = input_ids[0][0];
        }
        // Keep fixed cache slots for this batch, including requests that reached EOS.
        inputs.assign(batch, std::vector<int>(1, mc26::EOS_TOKEN_ID));
        bool any_active = false;
        for (std::size_t b = 0; b < batch; ++b) {
            positions[b] = static_cast<int>(input_ids[b].size() + step);
            if (!generated_ids[b].empty() && generated_ids[b].back() == mc26::EOS_TOKEN_ID)
                continue;
            const float* scores = step_logits.data() + b * mc26::VOCAB_SIZE;
            const int next_token = static_cast<int>(
                std::max_element(scores, scores + mc26::VOCAB_SIZE) - scores);
            std::copy_n(scores, mc26::VOCAB_SIZE,
                        logits.data() + (b * max_new_tokens + step) * mc26::VOCAB_SIZE);
            generated_ids[b].push_back(next_token);
            if (next_token != mc26::EOS_TOKEN_ID) {
                inputs[b][0] = next_token;
                any_active = true;
            }
        }
        if (!any_active) break;
    }
}
