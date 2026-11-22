#include "model.h"
#include "online_env.h"
#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
std::vector<int> load_prompt() {
    std::ifstream file("/mc/project-data/inputs.bin", std::ios::binary);
    auto read = [&] {
        std::uint32_t value = 0;
        file.read(reinterpret_cast<char*>(&value), sizeof(value));
        require(bool(file), "cannot read DP test prompt");
        return value;
    };
    const auto count = read();
    read();
    for (std::uint32_t i = 0; i < count; ++i) {
        std::vector<int> prompt(read());
        for (auto& token : prompt) token = static_cast<int>(read());
        if (prompt.size() == 32) return prompt;
    }
    throw std::runtime_error("no 32-token DP test prompt");
}
} // namespace

int main(int argc, char** argv) {
    int provided = 0, rank = 0, ranks = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    try {
        require(provided >= MPI_THREAD_MULTIPLE, "MPI_THREAD_MULTIPLE is required");
        PhiTinyMoEModel model("/mc/project-data/model.bin");
        char host[MPI_MAX_PROCESSOR_NAME]{}, bus[32]{}, location[MPI_MAX_PROCESSOR_NAME + 32]{};
        int host_length = 0, device = 0;
        MPI_Get_processor_name(host, &host_length);
        check_cuda_error(cudaGetDevice(&device), "DP test device");
        check_cuda_error(cudaDeviceGetPCIBusId(bus, sizeof(bus), device), "DP test PCI bus");
        std::snprintf(location, sizeof(location), "%s/%s", host, bus);
        std::vector<char> locations(ranks * sizeof(location));
        MPI_Gather(location, sizeof(location), MPI_CHAR, locations.data(), sizeof(location),
                   MPI_CHAR, 0, MPI_COMM_WORLD);
        if (rank == 0) {
            std::set<std::string> unique;
            for (int i = 0; i < ranks; ++i) {
                const char* gpu = locations.data() + i * sizeof(location);
                require(unique.insert(gpu).second, "multiple DP ranks share a physical GPU");
                std::printf("rank=%d GPU=%s\n", i, gpu);
            }
        }

        std::vector<int> prompt;
        Tensor reference;
        std::vector<std::vector<int>> reference_ids;
        if (rank == 0) {
            prompt = load_prompt();
            model.decode_batch({prompt}, mc26::MAX_DECODE_TOKENS, reference, reference_ids);
        }
        // Fewer requests than workers, then uneven batches on a second invocation.
        for (const std::size_t count : {1u, 97u}) {
            online_env::Options options;
            options.count = count;
            options.seed = 42;
            online_env::Environment online(options);
            if (rank == 0) online.prepare_inputs(std::vector<std::vector<int>>(count, prompt));
            const auto before = model.prefix_cache_stats().requests;
            online.run([&] { model.generate_decode(mc26::MAX_DECODE_TOKENS); });
            const std::uint64_t processed = model.prefix_cache_stats().requests - before;
            std::vector<std::uint64_t> counts(ranks);
            MPI_Gather(&processed, 1, MPI_UINT64_T, counts.data(), 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
            if (rank != 0) continue;
            require(online.completed(), "DP test did not complete every request");
            Tensor logits;
            std::vector<std::vector<int>> generated;
            const auto ids = online.copy_outputs(logits, generated);
            require(ids.size() == count && generated.size() == count, "DP output count changed");
            for (const auto& row : generated)
                require(row == reference_ids[0], "DP generated tokens changed");
            float max_diff = 0;
            for (std::size_t i = 0; i < logits.size(); ++i) {
                const float expected = reference[i % reference.size()];
                const float diff = std::fabs(logits[i] - expected);
                require(std::isfinite(logits[i]) && diff <= 1.0e-4f * (1.0f + std::fabs(expected)),
                        "DP logits differ from single-GPU reference");
                max_diff = std::max(max_diff, diff);
            }
            require(std::accumulate(counts.begin(), counts.end(), std::uint64_t{0}) == count,
                    "DP processed a request more than once or lost a request");
            if (count == 97)
                for (const auto n : counts) require(n > 0, "an available GPU did not receive work");
            std::printf("DP lifecycle passed: requests=%zu max_logit_diff=%g per_rank=", count, max_diff);
            for (const auto n : counts) std::printf(" %llu", static_cast<unsigned long long>(n));
            std::printf("\n");
        }
        MPI_Barrier(MPI_COMM_WORLD);
        if (rank == 0) std::printf("Data parallel tests passed on %d GPUs\n", ranks);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "DP test rank %d: %s\n", rank, error.what());
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Finalize();
}
