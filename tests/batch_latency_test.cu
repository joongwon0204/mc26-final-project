#include "model.h"
#include <cuda_profiler_api.h>
#include <mpi.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

template <typename T> T read(std::ifstream& file) {
    T value{};
    file.read(reinterpret_cast<char*>(&value), sizeof(value));
    if (!file) throw std::runtime_error("truncated benchmark input");
    return value;
}

struct Sample {
    std::size_t index;
    std::vector<int> input, expected;
};

std::vector<Sample> load_samples() {
    std::ifstream input("/mc/project-data/inputs.bin", std::ios::binary);
    if (!input) throw std::runtime_error("cannot open inputs.bin");
    const auto count = read<std::uint32_t>(input);
    read<std::uint32_t>(input);
    std::vector<Sample> samples;
    for (std::size_t i = 0; i < count; ++i) {
        const auto length = read<std::uint32_t>(input);
        std::vector<int> tokens(length);
        for (auto& token : tokens) token = read<std::int32_t>(input);
        if (length == 32) samples.push_back({i, std::move(tokens), {}});
    }
    if (samples.empty()) throw std::runtime_error("no 32-token samples");

    std::ifstream answer("/mc/project-data/decode_answers.bin", std::ios::binary);
    if (!answer || read<std::uint32_t>(answer) != count ||
        read<std::uint32_t>(answer) != 8 || read<std::uint32_t>(answer) != mc26::VOCAB_SIZE)
        throw std::runtime_error("invalid decode answer header");
    std::vector<std::uint32_t> lengths(count);
    for (auto& length : lengths) length = read<std::uint32_t>(answer);
    std::vector<int> generated(count * 8);
    for (auto& token : generated) token = read<std::int32_t>(answer);
    for (auto& sample : samples) {
        if (lengths[sample.index] != 8) throw std::runtime_error("sample does not generate 8 tokens");
        sample.expected.assign(generated.begin() + sample.index * 8,
                               generated.begin() + (sample.index + 1) * 8);
    }
    return samples;
}

double run(const PhiTinyMoEModel& model, const std::vector<Sample>& samples,
           const std::vector<std::vector<int>>& inputs) {
    Tensor logits;
    std::vector<std::vector<int>> generated;
    check_cuda_error(cudaDeviceSynchronize(), "synchronize before measurement");
    const auto start = Clock::now();
    model.decode_batch(inputs, 8, logits, generated);
    check_cuda_error(cudaDeviceSynchronize(), "synchronize after measurement");
    const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
    for (std::size_t i = 0; i < inputs.size(); ++i)
        if (generated[i] != samples[i % samples.size()].expected)
            throw std::runtime_error("benchmark generated tokens differ from answer");
    return elapsed;
}
} // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int status = 0;
    try {
        const char* path = argc > 1 ? argv[1] : "obj/batch_latency_32_8.csv";
        const std::size_t selected_batch = argc > 2 ? std::stoull(argv[2]) : 0;
        const int repeats = argc > 3 ? std::stoi(argv[3]) : 3;
        const bool profile = argc > 4 && std::string(argv[4]) == "profile";
        if (repeats <= 0 || selected_batch > 128) throw std::runtime_error("invalid repeats or batch size");
        const auto samples = load_samples();
        PhiTinyMoEModel model("/mc/project-data/model.bin");
        cudaDeviceProp properties{};
        check_cuda_error(cudaGetDeviceProperties(&properties, 0), "GPU properties");
        std::printf("GPU=%s; input=32; output=8; samples=%zu; warmups=1 per shape; repeats=%d\n",
                    properties.name, samples.size(), repeats);
        std::printf("E2E includes cache allocation/free, prefill, 7 decode forwards, CPU argmax and D2H logits.\n");
        std::ofstream csv(path);
        if (!csv) throw std::runtime_error("cannot create benchmark CSV");
        csv << "batch,repeat,e2e_seconds\n";
        csv.precision(9);
        const auto batches = selected_batch ? std::vector<std::size_t>{selected_batch}
            : std::vector<std::size_t>{1, 2, 4, 8, 16, 32, 64, 128};
        for (const std::size_t batch : batches) {
            std::vector<std::vector<int>> inputs;
            for (std::size_t i = 0; i < batch; ++i) inputs.push_back(samples[i % samples.size()].input);
            std::printf("batch=%zu warmup\n", batch);
            std::fflush(stdout);
            run(model, samples, inputs);
            std::vector<double> times;
            if (profile) check_cuda_error(cudaProfilerStart(), "start profiler");
            for (int repeat = 1; repeat <= repeats; ++repeat) {
                const double elapsed = run(model, samples, inputs);
                times.push_back(elapsed);
                csv << batch << ',' << repeat << ',' << elapsed << '\n';
                csv.flush();
                std::printf("batch=%zu repeat=%d e2e=%.6f s validation=PASS\n", batch, repeat, elapsed);
                std::fflush(stdout);
            }
            if (profile) check_cuda_error(cudaProfilerStop(), "stop profiler");
            std::sort(times.begin(), times.end());
            const double mean = std::accumulate(times.begin(), times.end(), 0.0) / times.size();
            std::printf("RESULT batch=%zu mean=%.6f median=%.6f min=%.6f max=%.6f req_per_sec=%.6f\n",
                        batch, mean, times[times.size() / 2], times.front(), times.back(), batch / mean);
            std::fflush(stdout);
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Batch latency benchmark failed: %s\n", error.what());
        status = 1;
    }
    MPI_Finalize();
    return status;
}
