#include "model.h"
#include "config.h"
#include "online_env.h"
#include <cuda_runtime.h>
#include <mpi.h>
#include <getopt.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static std::string input_fname = "/mc/project-data/inputs.bin";
static std::string model_fname = "/mc/project-data/model.bin";
static std::string output_fname = "./outputs.bin";
static std::string answer_fname = "/mc/project-data/decode_answers.bin";
static std::size_t num_sequences = 1024;
static bool run_validation = false;
static bool run_warmup = false;
static online_env::Options online_options;
static int mpi_rank = 0;

static double get_time() {
    struct timespec tv{};
    clock_gettime(CLOCK_MONOTONIC, &tv);
    return static_cast<double>(tv.tv_sec) +
           static_cast<double>(tv.tv_nsec) * 1.0e-9;
}

static void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(status));
    }
}

static int get_visible_device_count() {
    int device_count = 0;
    const cudaError_t status = cudaGetDeviceCount(&device_count);
    if (status == cudaErrorNoDevice ||
        status == cudaErrorInsufficientDriver) {
        cudaGetLastError();
        return 0;
    }
    check_cuda(status, "cudaGetDeviceCount");
    return device_count;
}

static void synchronize_devices() {
    const int device_count = get_visible_device_count();
    if (device_count == 0) return;

    int current_device = 0;
    check_cuda(cudaGetDevice(&current_device), "cudaGetDevice");

    for (int device = 0; device < device_count; ++device) {
        check_cuda(cudaSetDevice(device), "cudaSetDevice");
        check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    }

    check_cuda(cudaSetDevice(current_device), "cudaSetDevice(restore)");
}

static void print_help(const char* prog) {
    if (mpi_rank != 0) return;
    std::fprintf(stdout,
                 " Usage: %s [-i path] [-p path] [-a path] [-o path] [-n count] [-v] [-w] [-h]\n",
                 prog);
    std::fprintf(stdout, " Options:\n");
    std::fprintf(stdout, "  -i, --input: Input binary path\n");
    std::fprintf(stdout, "  -p, --model: Model binary path\n");
    std::fprintf(stdout, "  -a, --answer: Decode answer binary path\n");
    std::fprintf(stdout,
                 "  -o: Output binary path (default: ./outputs.bin)\n");
    std::fprintf(stdout,
                 "  -n: Number of distinct requests to run (default: 1024)\n");
    std::fprintf(stdout,
                 "  -v: Validate output against the answer binary (default: OFF)\n");
    std::fprintf(stdout,
                 "  -w: Enable three 1024-request warm-ups with different random seeds (default: OFF)\n");
    std::fprintf(stdout, "  -h: Print this help message\n");
    online_env::print_options();
}

static void parse_args(int argc, char** argv) {
    online_options = online_env::parse_options(argc, argv, print_help);
    input_fname = online_options.input;
    model_fname = online_options.model;
    output_fname = online_options.output;
    answer_fname = online_options.answer;
    num_sequences = online_options.count;
    run_warmup = online_options.warmup;
    run_validation = online_options.validate;
    if (mpi_rank != 0) return;

    std::fprintf(stdout, "\n=============================================\n");
    std::fprintf(stdout, " Model\n");
    std::fprintf(stdout, "---------------------------------------------\n");
    std::fprintf(stdout, " Validation: %s\n", run_validation ? "ON" : "OFF");
    std::fprintf(stdout, " Warm-up: %s\n", run_warmup ? "ON" : "OFF");
    std::fprintf(stdout, " Max decode tokens: %zu\n",
                 mc26::MAX_DECODE_TOKENS);
    std::fprintf(stdout, " Number of sequences: %zu\n", num_sequences);
    std::fprintf(stdout, " Output binary path: %s\n", output_fname.c_str());
    std::fprintf(stdout, "=============================================\n\n");
}

static std::vector<std::vector<int>> read_inputs(
    const std::string& path, std::size_t& max_seq_len) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open input: " + path);
    std::uint32_t batch = 0, max_seq = 0;
    f.read(reinterpret_cast<char*>(&batch), sizeof(batch));
    f.read(reinterpret_cast<char*>(&max_seq), sizeof(max_seq));
    if (!f || batch == 0 || max_seq == 0 ||
        max_seq > mc26::MAX_POSITION_EMBEDDINGS) {
        throw std::runtime_error("invalid input header");
    }

    max_seq_len = max_seq;
    std::vector<std::vector<int>> ids(batch);
    for (auto& row : ids) {
        std::uint32_t actual_seq = 0;
        f.read(reinterpret_cast<char*>(&actual_seq), sizeof(actual_seq));
        if (!f || actual_seq == 0 || actual_seq > max_seq) {
            throw std::runtime_error("invalid sequence length in input");
        }
        row.resize(actual_seq);
        for (int& token : row) {
            std::int32_t value = 0;
            f.read(reinterpret_cast<char*>(&value), sizeof(value));
            if (!f) throw std::runtime_error("truncated input");
            token = value;
        }
    }
    return ids;
}

static void write_decode_outputs(
    const std::string& path,
    const Tensor& logits,
    const std::vector<std::vector<int>>& generated_ids,
    const std::vector<std::size_t>& input_ids) {
    if (logits.ndim() != 3 || logits.size(0) != generated_ids.size() ||
        logits.size(0) != input_ids.size()) {
        throw std::runtime_error("invalid decode output shape");
    }

    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open output: " + path);
    const std::uint32_t batch = static_cast<std::uint32_t>(logits.size(0));
    const std::uint32_t max_steps = static_cast<std::uint32_t>(logits.size(1));
    const std::uint32_t vocab = static_cast<std::uint32_t>(logits.size(2));
    f.write(reinterpret_cast<const char*>(&batch), sizeof(batch));
    f.write(reinterpret_cast<const char*>(&max_steps), sizeof(max_steps));
    f.write(reinterpret_cast<const char*>(&vocab), sizeof(vocab));

    for (const auto& row : generated_ids) {
        if (row.size() > max_steps) {
            throw std::runtime_error("generated sequence exceeds decode limit");
        }
        const std::uint32_t length = static_cast<std::uint32_t>(row.size());
        f.write(reinterpret_cast<const char*>(&length), sizeof(length));
    }
    for (const auto& row : generated_ids) {
        for (std::size_t step = 0; step < max_steps; ++step) {
            const std::int32_t token =
                step < row.size() ? static_cast<std::int32_t>(row[step]) : -1;
            f.write(reinterpret_cast<const char*>(&token), sizeof(token));
        }
    }
    f.write(reinterpret_cast<const char*>(logits.data()),
            static_cast<std::streamsize>(logits.size() * sizeof(float)));
    f.write("MC26IDX1", 8);
    for (const auto input_id : input_ids) {
        const std::uint64_t index = input_id;
        f.write(reinterpret_cast<const char*>(&index), sizeof(index));
    }
    if (!f) throw std::runtime_error("failed while writing output: " + path);
}

struct DecodeAnswers {
    std::vector<std::uint32_t> lengths;
    std::vector<std::int32_t> generated_ids;
    Tensor logits;
};

static DecodeAnswers read_decode_answers(
    const std::string& path,
    std::size_t batch,
    std::size_t max_steps,
    std::size_t vocab,
    const std::vector<std::size_t>& input_ids = {}) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open decode answer: " + path);
    const std::streamsize file_bytes = f.tellg();
    constexpr std::streamsize header_bytes = 3 * sizeof(std::uint32_t);
    if (file_bytes < header_bytes) {
        throw std::runtime_error("decode answer is too small");
    }

    f.seekg(0, std::ios::beg);
    std::uint32_t file_batch = 0, file_steps = 0, file_vocab = 0;
    f.read(reinterpret_cast<char*>(&file_batch), sizeof(file_batch));
    f.read(reinterpret_cast<char*>(&file_steps), sizeof(file_steps));
    f.read(reinterpret_cast<char*>(&file_vocab), sizeof(file_vocab));
    if (!f || file_batch < batch || file_steps != max_steps ||
        file_vocab != vocab) {
        throw std::runtime_error(
            "decode answer header mismatch: " + path +
            "; expected at least " + std::to_string(batch) + " rows, " +
            std::to_string(max_steps) + " decode steps, " + std::to_string(vocab) +
            " vocabulary entries. Use decode_answers.bin for decode validation "
            "(answers.bin contains prefill-only logits).");
    }

    if (!input_ids.empty()) {
        if (input_ids.size() != batch ||
            *std::max_element(input_ids.begin(), input_ids.end()) >= file_batch) {
            throw std::runtime_error("decode answer input mapping mismatch");
        }
    }

    const std::streamoff lengths_offset = header_bytes;
    const std::streamoff ids_offset =
        lengths_offset + static_cast<std::streamoff>(file_batch) * sizeof(std::uint32_t);
    const std::streamoff logits_offset =
        ids_offset + static_cast<std::streamoff>(file_batch) * file_steps * sizeof(std::int32_t);
    const std::streamoff expected_file_bytes =
        logits_offset + static_cast<std::streamoff>(file_batch) * file_steps * file_vocab * sizeof(float);
    if (file_bytes < expected_file_bytes) {
        throw std::runtime_error("decode answer is truncated");
    }

    DecodeAnswers answer;
    answer.lengths.resize(batch);
    answer.generated_ids.resize(batch * max_steps);
    answer.logits = Tensor({batch, max_steps, vocab});

    online_env::read_reference_rows(f, lengths_offset, sizeof(std::uint32_t),
                                   batch, input_ids, answer.lengths.data());
    online_env::read_reference_rows(f, ids_offset, max_steps * sizeof(std::int32_t),
                                   batch, input_ids, answer.generated_ids.data());
    online_env::read_reference_rows(f, logits_offset, max_steps * vocab * sizeof(float),
                                   batch, input_ids, answer.logits.data());
    if (!f) throw std::runtime_error("failed while reading decode answer");
    return answer;
}

static bool validate_decode(
    const Tensor& output,
    const std::vector<std::vector<int>>& generated_ids,
    const DecodeAnswers& answer,
    online_env::ValidationResult* result = nullptr,
    std::size_t allowed_mismatches = 0) {
    if (output.shape() != answer.logits.shape() ||
        generated_ids.size() != answer.lengths.size()) {
        throw std::runtime_error("decode output/answer shape mismatch");
    }

    constexpr double step0_normalized_mae_threshold = 2.0e-2;
    constexpr double step0_huber_mean_threshold = 1.0e-4;
    constexpr double normalized_mae_threshold = 7.5e-2;
    constexpr double huber_delta = 1.0e-2;
    constexpr double huber_mean_threshold = 7.5e-4;

    double max_abs_error = 0.0;
    double mean_abs_error = 0.0;
    std::size_t compared = 0;

    const auto validate_sequence = [&](std::size_t b, bool report) {
        if (generated_ids[b].size() != answer.lengths[b]) {
            if (report) std::fprintf(stdout,
                         "Validation mismatch: Generated length mismatch at "
                         "sequence %zu (output=%zu, answer=%u)\n",
                         b, generated_ids[b].size(), answer.lengths[b]);
            return false;
        }

        for (std::size_t step = 0; step < generated_ids[b].size(); ++step) {
            const std::size_t flat_id = b * answer.logits.size(1) + step;
            const std::int32_t expected_token =
                answer.generated_ids[flat_id];
            if (generated_ids[b][step] != expected_token) {
                if (report) std::fprintf(stdout,
                             "Validation mismatch: Token mismatch at [%zu, %zu] "
                             "(output=%d, answer=%d)\n",
                             b, step, generated_ids[b][step], expected_token);
                return false;
            }

            double normalized_abs_sum = 0.0;
            double huber_sum = 0.0;

            for (std::size_t v = 0; v < output.size(2); ++v) {
                const double actual = output.at(b, step, v);
                const double expected = answer.logits.at(b, step, v);
                if (!std::isfinite(actual) || !std::isfinite(expected)) {
                    if (report) std::fprintf(stdout,
                                 "Validation mismatch: Non-finite decode logit "
                                 "at [%zu, %zu, %zu]\n", b, step, v);
                    return false;
                }

                const double abs_error = std::fabs(actual - expected);
                max_abs_error = std::max(max_abs_error, abs_error);
                mean_abs_error += abs_error;
                ++compared;

                if (step == 0) {
                    const double normalized =
                        abs_error / (1.0 + std::fabs(expected));
                    normalized_abs_sum += normalized;
                    huber_sum += normalized <= huber_delta
                        ? 0.5 * normalized * normalized
                        : huber_delta *
                              (normalized - 0.5 * huber_delta);
                }

                if (step > 0) {
                    const double normalized =
                        abs_error / (1.0 + std::fabs(expected));
                    normalized_abs_sum += normalized;
                    huber_sum += normalized <= huber_delta
                        ? 0.5 * normalized * normalized
                        : huber_delta *
                              (normalized - 0.5 * huber_delta);
                }
            }

            if (step > 0) {
                const double vocab = static_cast<double>(output.size(2));
                const double normalized_mae =
                    normalized_abs_sum / vocab;
                const double huber_mean = huber_sum / vocab;
                if (normalized_mae > normalized_mae_threshold ||
                    huber_mean > huber_mean_threshold) {
                    if (report) std::fprintf(stdout,
                                 "Validation max abs diff: %g\n"
                                 "Validation mean abs diff: %g\n"
                                 "Validation mismatch: Decode vector mismatch "
                                 "at [%zu, %zu] (normalized MAE=%g, Huber=%g)\n",
                                 max_abs_error,
                                 mean_abs_error /
                                     static_cast<double>(compared),
                                 b, step, normalized_mae, huber_mean);
                    return false;
                }
            }

            if (step == 0) {
                const double vocab = static_cast<double>(output.size(2));
                const double normalized_mae = normalized_abs_sum / vocab;
                const double huber_mean = huber_sum / vocab;
                if (normalized_mae > step0_normalized_mae_threshold ||
                    huber_mean > step0_huber_mean_threshold) {
                    if (report) std::fprintf(stdout,
                                 "Validation max abs diff: %g\n"
                                 "Validation mean abs diff: %g\n"
                                 "Validation mismatch: Prefill vector mismatch "
                                 "at [%zu, %zu] (normalized MAE=%g, "
                                 "Huber=%g)\n",
                                 max_abs_error,
                                 mean_abs_error /
                                     static_cast<double>(compared),
                                 b, step, normalized_mae,
                                 huber_mean);
                    return false;
                }
            }
        }
        return true;
    };

    std::vector<std::size_t> mismatches;
    for (std::size_t b = 0; b < generated_ids.size(); ++b) {
        if (!validate_sequence(b, mismatches.size() < 5)) {
            mismatches.push_back(b);
        }
    }

    std::fprintf(stdout, "Validation max abs diff: %g\n", max_abs_error);
    std::fprintf(stdout, "Validation mean abs diff: %g\n",
                 compared == 0
                     ? 0.0
                     : mean_abs_error / static_cast<double>(compared));
    if (result) {
        result->mismatches = mismatches;
        result->max_abs = max_abs_error;
        result->sum_abs = mean_abs_error;
        result->compared = compared;
    }
    if (!mismatches.empty()) {
        if (mismatches.size() > allowed_mismatches) {
            std::fprintf(stdout, "Validation: FAILED! %zu/%zu requests mismatched\n",
                         mismatches.size(), generated_ids.size());
            return false;
        }
        std::fprintf(stdout, "Validation: PASSED! (%zu/%zu requests mismatched; allowed %zu)\n",
                     mismatches.size(), generated_ids.size(), allowed_mismatches);
        return true;
    }
    std::fprintf(stdout, "Validation: PASSED!\n");
    return true;
}
static int finalize_mpi(int status) {
    MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return status;
}

int main(int argc, char** argv) {
    int provided = MPI_THREAD_SINGLE;
    if (MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided) != MPI_SUCCESS)
        return 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    if (provided < MPI_THREAD_MULTIPLE) {
        if (mpi_rank == 0) std::fprintf(stderr, "MPI_THREAD_MULTIPLE is required\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }

    try {
        parse_args(argc, argv);

        if (mpi_rank == 0) std::fprintf(stdout, "Initializing inputs and parameters...");
        if (mpi_rank == 0) std::fflush(stdout);

        online_env::Environment online(online_options);
        if (mpi_rank == 0) {
            std::size_t max_seq_len = 0;
            auto ids = read_inputs(input_fname, max_seq_len);
            online.prepare_inputs(std::move(ids));
        }
        const std::size_t batch = num_sequences;

        const double load_start = get_time();
        auto model_ref = std::make_unique<PhiTinyMoEModel>(model_fname);
        const double load_end = get_time();

        Tensor logits;
        std::vector<std::vector<int>> generated_ids;
        if (mpi_rank == 0) std::fprintf(stdout, "Done!\n");
        if (mpi_rank == 0) std::fflush(stdout);

        if (run_warmup) {
            if (mpi_rank == 0) std::fprintf(stdout, "Warm-up...");
            if (mpi_rank == 0) std::fflush(stdout);
            for (std::size_t i = 0; i < 3; ++i) {
                online.warmup([&] {
                    model_ref->generate_decode(mc26::MAX_DECODE_TOKENS);
                });
            }
            if (mpi_rank == 0) std::fprintf(stdout, "Done!\n");
            if (mpi_rank == 0) std::fflush(stdout);
        }

        if (mpi_rank == 0) std::fprintf(stdout, "Generating sequences (prefill + decode)...");
        if (mpi_rank == 0) std::fflush(stdout);

        synchronize_devices();
        online.run([&] {
            model_ref->generate_decode(mc26::MAX_DECODE_TOKENS);
        });
        synchronize_devices();

        if (mpi_rank == 0) std::fprintf(stdout, "Done!\n");
        if (mpi_rank == 0) std::fflush(stdout);
        const double elapsed = online.elapsed_seconds();
        if (mpi_rank == 0) {
            std::fprintf(stdout, "Elapsed time: %lf (sec)\n", elapsed);
            std::fprintf(stdout, "Throughput: %lf (sequences/sec)\n",
                         elapsed > 0 ? static_cast<double>(batch) / elapsed : 0.0);
        }

        if (mpi_rank == 0) std::fprintf(stdout, "Finalizing...");
        if (mpi_rank == 0) std::fflush(stdout);
        model_ref.reset();
        if (mpi_rank == 0) std::fprintf(stdout, "Done!\n");
        if (mpi_rank == 0) std::fflush(stdout);

        if (mpi_rank != 0) return finalize_mpi(0);

        if (!online.completed()) {
            online.print_metrics();
            online.finish();
            return finalize_mpi(1);
        }
        int grading_status = 0;
        const auto input_ids = online.copy_outputs(logits, generated_ids);
        std::fprintf(stdout, "Saving outputs to %s...", output_fname.c_str());
        std::fflush(stdout);
        write_decode_outputs(output_fname, logits, generated_ids, input_ids);
        std::fprintf(stdout, "Done!\n");
        std::fflush(stdout);

        if (run_validation) {
            std::fprintf(stdout, "Validating...\n");
            const double validation_start = get_time();
            const DecodeAnswers answers = read_decode_answers(
                answer_fname, logits.size(0), logits.size(1), logits.size(2),
                input_ids);
            online_env::ValidationResult validation;
            const auto allowed = batch / 200;
            if (!validate_decode(logits, generated_ids, answers, &validation, allowed))
                grading_status = 1;
            if (!online.record_validation(validation, get_time() - validation_start))
                grading_status = 1;
        }
        online.print_metrics();
        if (online.finish() != 0) grading_status = 1;

        std::fprintf(stdout, "Model load time: %lf (sec)\n",
                     load_end - load_start);
        return finalize_mpi(grading_status);
    } catch (const std::exception& e) {
        std::cerr << "error (rank " << mpi_rank << "): " << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    return 0;
}
