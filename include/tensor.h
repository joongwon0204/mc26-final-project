#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <string>
#include <vector>

class Tensor {
public:
    Tensor() = default;
    explicit Tensor(std::vector<std::size_t> shape);

    std::size_t ndim() const { return shape_.size(); }
    std::size_t size() const { return data_.size(); }
    std::size_t size(std::size_t dim) const;
    const std::vector<std::size_t>& shape() const { return shape_; }

    float* data() { return data_.data(); }
    const float* data() const { return data_.data(); }
    float& operator[](std::size_t i) { return data_[i]; }
    const float& operator[](std::size_t i) const { return data_[i]; }

    float& at(std::size_t i);
    float& at(std::size_t i, std::size_t j);
    float& at(std::size_t i, std::size_t j, std::size_t k);
    float& at(std::size_t i, std::size_t j, std::size_t k, std::size_t l);
    const float& at(std::size_t i) const;
    const float& at(std::size_t i, std::size_t j) const;
    const float& at(std::size_t i, std::size_t j, std::size_t k) const;
    const float& at(std::size_t i, std::size_t j, std::size_t k, std::size_t l) const;

    void reshape(std::vector<std::size_t> shape);
    void fill(float value);
    void zero() { fill(0.0f); }

private:
    std::vector<std::size_t> shape_;
    std::vector<float> data_;
    std::size_t offset(std::initializer_list<std::size_t> indices) const;
};

namespace tensor_ops {
void matmul_transposed(const Tensor& a, const Tensor& b, Tensor& c);
void add_inplace(Tensor& a, const Tensor& b);
void add_bias_inplace(Tensor& a, const Tensor& bias);
void mul(const Tensor& a, const Tensor& b, Tensor& c);
void silu(const Tensor& x, Tensor& y);
void layer_norm(const Tensor& x, const Tensor& weight, const Tensor& bias,
                float eps, Tensor& y);
void apply_rope(Tensor& q, Tensor& k, std::size_t seq_len,
                std::size_t q_heads, std::size_t kv_heads, std::size_t head_dim,
                float theta);
}

void check_cuda_error(cudaError_t status, const char* operation);

// Temporary integer data (token IDs and expert assignments) on the current GPU.
class DeviceIntBuffer {
public:
    explicit DeviceIntBuffer(std::size_t count);
    ~DeviceIntBuffer() noexcept;
    DeviceIntBuffer(const DeviceIntBuffer&) = delete;
    DeviceIntBuffer& operator=(const DeviceIntBuffer&) = delete;
    int* data() { return data_; }
    const int* data() const { return data_; }
private:
    int* data_ = nullptr;
};

// Owns contiguous FP32 memory on the CUDA device selected at construction.
// data() is a device pointer: access elements in kernels or copy them to Tensor.
class DeviceTensor {
public:
    DeviceTensor() noexcept = default;
    explicit DeviceTensor(std::vector<std::size_t> shape, bool zero_initialize = true);
    ~DeviceTensor() noexcept;

    DeviceTensor(const DeviceTensor&) = delete;
    DeviceTensor& operator=(const DeviceTensor&) = delete;
    DeviceTensor(DeviceTensor&& other) noexcept;
    DeviceTensor& operator=(DeviceTensor&& other) noexcept;

    std::size_t ndim() const { return shape_.size(); }
    std::size_t size() const { return numel_; }
    std::size_t size(std::size_t dim) const;
    const std::vector<std::size_t>& shape() const { return shape_; }
    int device() const { return device_; } // -1 when no GPU memory is owned.

    float* data() { return data_; }
    const float* data() const { return data_; }

    void reshape(std::vector<std::size_t> shape);

    // Copies use the default CUDA stream and require matching shapes.
    void copy_from_host(const Tensor& source);
    void copy_from_device(const DeviceTensor& source); // Same device only.
    // Allocates/replaces the CPU destination when its shape or size differs.
    void copy_to_host(Tensor& destination) const;
    Tensor to_host() const;

    // Default-stream operations; synchronize before using data in another stream.
    void fill(float value);
    void zero();

private:
    void release() noexcept;

    std::vector<std::size_t> shape_;
    std::size_t numel_ = 0;
    float* data_ = nullptr;
    int device_ = -1;
};

namespace tensor_ops {
// GPU overloads: preallocate outputs and keep all nonempty operands on one GPU.
// Work is queued on that GPU's default stream; the caller's device is restored.
// mul/silu/layer_norm allow output to alias input. Matmul does not.
// Transpose the last two dimensions, used once at weight loading.
DeviceTensor transpose(const DeviceTensor& x);
// A[M,K] * B[K,N] -> C[M,N].
void matmul(const DeviceTensor& a, const DeviceTensor& b, DeviceTensor& c,
            const DeviceTensor* bias = nullptr);
// Expert weights [experts,K,N]; packed A/C rows are partitioned by GPU offsets.
void grouped_matmul(const DeviceTensor& a, const DeviceTensor& weights, DeviceTensor& c,
                    const int* offsets);
void silu_mul_inplace(DeviceTensor& gate, const DeviceTensor& up);
void add_inplace(DeviceTensor& a, const DeviceTensor& b);
void add_bias_inplace(DeviceTensor& a, const DeviceTensor& bias);
void mul(const DeviceTensor& a, const DeviceTensor& b, DeviceTensor& c);
void silu(const DeviceTensor& x, DeviceTensor& y);
void layer_norm(const DeviceTensor& x, const DeviceTensor& weight, const DeviceTensor& bias,
                float eps, DeviceTensor& y);
// q/k: [seq_len, heads * head_dim]. Positions restart every sequence_length rows.
// Optional GPU positions[batch] add a per-sequence nonnegative offset.
void apply_rope(DeviceTensor& q, DeviceTensor& k, std::size_t seq_len,
                std::size_t q_heads, std::size_t kv_heads, std::size_t head_dim,
                float theta, std::size_t position_offset = 0,
                std::size_t sequence_length = 0, const int* positions = nullptr,
                const float* table = nullptr);
// table[position, 0:head_dim/2] = cos; remaining columns = sin.
void build_rope_table(DeviceTensor& table, float theta);
}
