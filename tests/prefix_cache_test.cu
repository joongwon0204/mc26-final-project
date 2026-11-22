#include "model.h"
#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
template <typename T> T read(std::ifstream& file) {
    T value{};
    file.read(reinterpret_cast<char*>(&value), sizeof(value));
    require(bool(file), "truncated prefix test data");
    return value;
}
struct Sample { std::vector<int> input, expected; };
std::vector<Sample> load_samples() {
    std::ifstream file("/mc/project-data/inputs.bin", std::ios::binary);
    const auto count = read<std::uint32_t>(file);
    read<std::uint32_t>(file);
    std::vector<Sample> samples(count);
    for (auto& sample : samples) {
        sample.input.resize(read<std::uint32_t>(file));
        for (auto& token : sample.input) token = read<std::int32_t>(file);
    }
    std::ifstream answer("/mc/project-data/decode_answers.bin", std::ios::binary);
    require(read<std::uint32_t>(answer) == count && read<std::uint32_t>(answer) == 8 &&
            read<std::uint32_t>(answer) == mc26::VOCAB_SIZE, "answer shape mismatch");
    std::vector<std::uint32_t> lengths(count);
    for (auto& length : lengths) length = read<std::uint32_t>(answer);
    for (std::size_t i = 0; i < count; ++i) {
        for (std::size_t step = 0; step < 8; ++step) {
            const auto token = read<std::int32_t>(answer);
            if (step < lengths[i]) samples[i].expected.push_back(token);
        }
    }
    return samples;
}
bool same_prefix(const Sample& a, const Sample& b, std::size_t length) {
    return a.input.size() >= length && b.input.size() >= length &&
        std::equal(a.input.begin(), a.input.begin() + length, b.input.begin());
}
void compare(const Tensor& a, const Tensor& b) {
    require(a.shape() == b.shape(), "cached logits shape mismatch");
    for (std::size_t i = 0; i < a.size(); ++i)
        require(std::isfinite(a[i]) && std::isfinite(b[i]) &&
                std::fabs(a[i] - b[i]) <= 1.0e-5f * (1.0f + std::fabs(a[i])),
                "cached logits differ from cold request");
}
void run(PhiTinyMoEModel& model, const Sample& sample, std::size_t reused,
         Tensor& logits, std::vector<std::vector<int>>& generated) {
    const auto before = model.prefix_cache_stats();
    model.decode_batch({sample.input}, 8, logits, generated);
    const auto after = model.prefix_cache_stats();
    require(after.requests == before.requests + 1 &&
            after.hits == before.hits + (reused > 0) &&
            after.reused_tokens == before.reused_tokens + reused,
            "unexpected prefix lookup statistics");
    require(generated[0] == sample.expected, "prefix request generated incorrect tokens");
}

void smoke(PhiTinyMoEModel& model, const Sample& sample) {
    std::vector<int> prompt(sample.input.begin(), sample.input.begin() + 4);
    Tensor cold, warm, other;
    std::vector<std::vector<int>> cold_ids, warm_ids, other_ids;
    model.decode_batch({prompt}, 1, cold, cold_ids);
    model.decode_batch({prompt}, 1, warm, warm_ids);
    compare(cold, warm);
    require(cold_ids == warm_ids, "smoke warm output changed");
    prompt.back() = (prompt.back() + 1) % mc26::VOCAB_SIZE;
    auto miss = prompt;
    miss[0] = (miss[0] + 1) % mc26::VOCAB_SIZE;
    model.decode_batch({prompt, miss}, 1, other, other_ids);
    for (std::size_t i = 0; i < other.size(); ++i)
        require(std::isfinite(other[i]), "smoke output is not finite");
    const auto stats = model.prefix_cache_stats();
    require(stats.entries == 1 && stats.requests == 4 && stats.hits == 2 && stats.reused_tokens == 2,
            "smoke prefix was not shared between requests");
    check_cuda_error(cudaDeviceSynchronize(), "finish prefix smoke");
    std::printf("Prefix cache smoke passed: entries=%zu requests=%zu hits=%zu reused_tokens=%zu\n",
                stats.entries, stats.requests, stats.hits, stats.reused_tokens);
}
} // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int status = 0;
    try {
        const bool small = argc == 2 && std::string(argv[1]) == "--smoke";
        if (argc > 1 && !small) throw std::invalid_argument("usage: prefix_cache_test [--smoke]");
        const auto samples = load_samples();
        const Sample *a = nullptr, *b = nullptr;
        for (const auto& first : samples) {
            if (first.input.size() != 32) continue;
            for (const auto& second : samples) {
                if (second.input.size() > 1 && same_prefix(first, second, 1) && first.input[1] != second.input[1]) {
                    a = &first; b = &second; break;
                }
            }
            if (a) break;
        }
        require(a && b, "no different requests share the first token");
        PhiTinyMoEModel model("/mc/project-data/model.bin");
        if (small) {
            smoke(model, *a);
        } else {
            Tensor cold, warm, result;
            std::vector<std::vector<int>> cold_ids, warm_ids, generated;
            run(model, *a, 0, cold, cold_ids);
            require(model.prefix_cache_stats().entries == 1, "cold prefill did not cache the first token");
            run(model, *a, 1, warm, warm_ids);
            require(cold_ids == warm_ids, "warm request changed generated tokens");
            compare(cold, warm);
            run(model, *b, 1, result, generated);

            auto before = model.prefix_cache_stats();
            model.decode_batch({{a->input[0]}}, 1, result, generated);
            require(generated[0].size() == 1 && model.prefix_cache_stats().hits == before.hits,
                    "a fully cached short prompt must retain a query token");
            const auto short_ids = generated[0];
            auto changed = a->input;
            changed[0] = (changed[0] + 1) % mc26::VOCAB_SIZE;
            before = model.prefix_cache_stats();
            model.decode_batch({changed}, 8, cold, cold_ids);
            require(model.prefix_cache_stats().hits == before.hits, "mismatched first token reused a prefix");
            model.decode_batch({changed}, 8, warm, warm_ids);
            require(model.prefix_cache_stats().hits == before.hits && cold_ids == warm_ids &&
                    model.prefix_cache_stats().entries == 1, "a different token replaced the shared prefix");
            compare(cold, warm);

            // Mix matching requests, a different first token and a one-token prompt.
            auto missing = a->input;
            missing[0] = (missing[0] + 2) % mc26::VOCAB_SIZE;
            std::vector<std::vector<int>> mixed(38, a->input);
            mixed.push_back(missing); mixed.push_back({a->input[0]});
            before = model.prefix_cache_stats();
            model.decode_batch(mixed, 1, result, generated);
            const auto after = model.prefix_cache_stats();
            require(after.hits == before.hits + 38 && after.reused_tokens == before.reused_tokens + 38,
                    "mixed batch reused an incorrect prefix length");
            for (std::size_t i = 0; i < 38; ++i)
                require(generated[i] == std::vector<int>{a->expected[0]}, "mixed batch generated incorrect tokens");
            require(generated.back() == short_ids && after.entries == 1, "short prompt or single-entry cache failed");
            check_cuda_error(cudaDeviceSynchronize(), "finish prefix tests");
            std::printf("Prefix cache tests passed: entries=%zu requests=%zu hits=%zu reused_tokens=%zu\n",
                        after.entries, after.requests, after.hits, after.reused_tokens);
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Prefix cache test failed: %s\n", error.what());
        status = 1;
    }
    MPI_Finalize();
    return status;
}
