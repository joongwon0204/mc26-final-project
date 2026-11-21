#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <memory>
#include <string>
#include <vector>

class Tensor;

std::size_t online_pending_requests();

// Rank 0 only. Returns up to max_count; waits only if empty. Returns 0 after input ends.
// inputs[i], request_ids[i], priorities[i] describe the same request.
std::size_t online_dequeue_requests(std::vector<std::vector<int>>& inputs,
                                   std::vector<std::size_t>& request_ids,
                                   std::vector<int>& priorities,
                                   std::size_t max_count);

// Rank 0 only. Finish D2H/MPI/CPU writes first; submit records the completion time.
// Ownership transfers here. Do not access the moved buffers afterwards.
void online_submit_output(const std::vector<std::size_t>& request_ids,
                          Tensor&& logits,
                          std::vector<std::vector<int>>&& generated);

namespace online_env {

using Inputs = std::vector<std::vector<int>>;
using Inference = std::function<void()>;

struct Options {
    std::string input = "/mc/project-data/inputs.bin";
    std::string model = "/mc/project-data/model.bin";
    std::string answer = "/mc/project-data/decode_answers.bin";
    std::string output = "./outputs.bin";
    std::uint64_t seed=42;
    std::size_t count=1024;
    bool validate=false,warmup=false;
};

struct ValidationResult {
    std::vector<std::size_t> mismatches;
    double max_abs=0,sum_abs=0;
    std::size_t compared=0;
};

void print_options();
Options parse_options(int argc, char** argv,
                      void (*print_help)(const char*) = nullptr);

void read_reference_rows(std::istream& file, std::streamoff offset,
                         std::size_t row_bytes, std::size_t count,
                         const std::vector<std::size_t>& input_ids, void* destination);

class Environment {
public:
    explicit Environment(const Options& options);
    ~Environment();
    Environment(const Environment&) = delete;
    Environment& operator=(const Environment&) = delete;

    void prepare_inputs(Inputs inputs);

    void warmup(const Inference& inference);

    void run(const Inference& inference);
    double elapsed_seconds() const;
    bool completed() const;
    std::vector<std::size_t> copy_outputs(Tensor& logits,
                                          Inputs& generated);
    bool record_validation(const ValidationResult& result,
                           double duration_seconds);
    void print_metrics() const;
    int finish();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
