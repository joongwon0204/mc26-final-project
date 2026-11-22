#include "tensor.h"
#include "config.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <utility>

Tensor::Tensor(std::vector<std::size_t> shape) : shape_(std::move(shape)) {
    std::size_t n = 1;
    for (std::size_t d : shape_) n *= d;
    data_.assign(n, 0.0f);
}

std::size_t Tensor::size(std::size_t dim) const {
    if (dim >= shape_.size()) throw std::out_of_range("Tensor dimension");
    return shape_[dim];
}

std::size_t Tensor::offset(std::initializer_list<std::size_t> indices) const {
    if (indices.size() != shape_.size()) throw std::invalid_argument("Tensor rank mismatch");
    std::size_t out = 0, stride = 1;
    auto it = indices.end();
    for (std::size_t d = shape_.size(); d-- > 0;) {
        --it;
        if (*it >= shape_[d]) throw std::out_of_range("Tensor index");
        out += *it * stride;
        stride *= shape_[d];
    }
    return out;
}

float& Tensor::at(std::size_t i) { return data_[offset({i})]; }
float& Tensor::at(std::size_t i, std::size_t j) { return data_[offset({i, j})]; }
float& Tensor::at(std::size_t i, std::size_t j, std::size_t k) { return data_[offset({i, j, k})]; }
float& Tensor::at(std::size_t i, std::size_t j, std::size_t k, std::size_t l) { return data_[offset({i, j, k, l})]; }
const float& Tensor::at(std::size_t i) const { return data_[offset({i})]; }
const float& Tensor::at(std::size_t i, std::size_t j) const { return data_[offset({i, j})]; }
const float& Tensor::at(std::size_t i, std::size_t j, std::size_t k) const { return data_[offset({i, j, k})]; }
const float& Tensor::at(std::size_t i, std::size_t j, std::size_t k, std::size_t l) const { return data_[offset({i, j, k, l})]; }

void Tensor::reshape(std::vector<std::size_t> shape) {
    std::size_t n = 1;
    for (std::size_t d : shape) n *= d;
    if (n != data_.size()) throw std::invalid_argument("reshape changes tensor size");
    shape_ = std::move(shape);
}

void Tensor::fill(float value) { std::fill(data_.begin(), data_.end(), value); }

namespace {

void check_tensor_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(status));
    }
}

std::size_t device_numel(const std::vector<std::size_t>& shape) {
    if (std::find(shape.begin(), shape.end(), std::size_t{0}) != shape.end())
        return 0;
    std::size_t n = 1;
    for (const auto dim : shape) {
        if (n > std::numeric_limits<std::size_t>::max() / dim)
            throw std::overflow_error("DeviceTensor shape overflows element count");
        n *= dim;
    }
    if (n > std::numeric_limits<std::size_t>::max() / sizeof(float))
        throw std::overflow_error("DeviceTensor shape overflows byte count");
    return n;
}

class TensorDeviceGuard {
public:
    explicit TensorDeviceGuard(int device) {
        check_tensor_cuda(cudaGetDevice(&previous_), "cudaGetDevice");
        if (previous_ != device) {
            check_tensor_cuda(cudaSetDevice(device), "cudaSetDevice");
            restore_ = true;
        }
    }
    ~TensorDeviceGuard() noexcept {
        if (restore_) (void)cudaSetDevice(previous_);
    }
    TensorDeviceGuard(const TensorDeviceGuard&) = delete;
    TensorDeviceGuard& operator=(const TensorDeviceGuard&) = delete;
private:
    int previous_ = -1;
    bool restore_ = false;
};

__global__ void fill_device_tensor(float* data, std::size_t count, float value) {
    const std::size_t start = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = start; i < count; i += stride) data[i] = value;
}

} // namespace

DeviceTensor::DeviceTensor(std::vector<std::size_t> shape)
    : shape_(std::move(shape)), numel_(device_numel(shape_)) {
    if (numel_ == 0) return;
    check_tensor_cuda(cudaGetDevice(&device_), "DeviceTensor cudaGetDevice");
    check_tensor_cuda(cudaMalloc(reinterpret_cast<void**>(&data_), numel_ * sizeof(float)),
                      "DeviceTensor cudaMalloc");
    try {
        zero();
    } catch (...) {
        release();
        throw;
    }
}

DeviceTensor::~DeviceTensor() noexcept { release(); }

DeviceTensor::DeviceTensor(DeviceTensor&& other) noexcept
    : shape_(std::move(other.shape_)),
      numel_(std::exchange(other.numel_, 0)),
      data_(std::exchange(other.data_, nullptr)),
      device_(std::exchange(other.device_, -1)) {
    other.shape_.clear();
}

DeviceTensor& DeviceTensor::operator=(DeviceTensor&& other) noexcept {
    if (this != &other) {
        release();
        shape_ = std::move(other.shape_);
        numel_ = std::exchange(other.numel_, 0);
        data_ = std::exchange(other.data_, nullptr);
        device_ = std::exchange(other.device_, -1);
        other.shape_.clear();
    }
    return *this;
}

void DeviceTensor::release() noexcept {
    if (data_) {
        int previous = -1;
        if (cudaGetDevice(&previous) == cudaSuccess) {
            if (previous == device_ || cudaSetDevice(device_) == cudaSuccess) {
                (void)cudaFree(data_);
                if (previous != device_) (void)cudaSetDevice(previous);
            }
        }
    }
    data_ = nullptr;
    numel_ = 0;
    device_ = -1;
    shape_.clear();
}

std::size_t DeviceTensor::size(std::size_t dim) const {
    if (dim >= shape_.size()) throw std::out_of_range("DeviceTensor dimension");
    return shape_[dim];
}

void DeviceTensor::reshape(std::vector<std::size_t> shape) {
    if (device_numel(shape) != numel_)
        throw std::invalid_argument("DeviceTensor reshape changes tensor size");
    shape_ = std::move(shape);
}

void DeviceTensor::copy_from_host(const Tensor& source) {
    if (source.shape() != shape_ || source.size() != numel_)
        throw std::invalid_argument("DeviceTensor host copy shape mismatch");
    if (numel_ == 0) return;
    TensorDeviceGuard guard(device_);
    check_tensor_cuda(cudaMemcpy(data_, source.data(), numel_ * sizeof(float),
                                  cudaMemcpyHostToDevice),
                      "DeviceTensor copy_from_host");
}

void DeviceTensor::copy_from_device(const DeviceTensor& source) {
    if (source.shape_ != shape_ || source.numel_ != numel_)
        throw std::invalid_argument("DeviceTensor device copy shape mismatch");
    if (numel_ == 0) return;
    if (source.device_ != device_)
        throw std::invalid_argument("DeviceTensor copy requires the same CUDA device");
    if (this == &source) return;
    TensorDeviceGuard guard(device_);
    check_tensor_cuda(cudaMemcpy(data_, source.data_, numel_ * sizeof(float),
                                  cudaMemcpyDeviceToDevice),
                      "DeviceTensor copy_from_device");
}

void DeviceTensor::copy_to_host(Tensor& destination) const {
    if (destination.shape() != shape_ || destination.size() != numel_) {
        destination = shape_.empty() && numel_ == 0 ? Tensor() : Tensor(shape_);
    }
    if (numel_ == 0) return;
    TensorDeviceGuard guard(device_);
    check_tensor_cuda(cudaMemcpy(destination.data(), data_, numel_ * sizeof(float),
                                  cudaMemcpyDeviceToHost),
                      "DeviceTensor copy_to_host");
}

Tensor DeviceTensor::to_host() const {
    Tensor result;
    copy_to_host(result);
    return result;
}

void DeviceTensor::fill(float value) {
    if (numel_ == 0) return;
    TensorDeviceGuard guard(device_);
    constexpr unsigned int threads = 256;
    const auto blocks = static_cast<unsigned int>(
        std::min<std::size_t>((numel_ - 1) / threads + 1, 65535));
    fill_device_tensor<<<blocks, threads>>>(data_, numel_, value);
    check_tensor_cuda(cudaGetLastError(), "DeviceTensor fill kernel");
}

void DeviceTensor::zero() {
    if (numel_ == 0) return;
    TensorDeviceGuard guard(device_);
    check_tensor_cuda(cudaMemset(data_, 0, numel_ * sizeof(float)), "DeviceTensor zero");
}

namespace tensor_ops {

static inline float accurate_exp(float x) {
    return static_cast<float>(std::exp(static_cast<double>(x)));
}

void matmul_transposed(const Tensor& a, const Tensor& b, Tensor& c) {
    const std::size_t m = a.size(0), k = a.size(1), n = b.size(0);
    if (b.size(1) != k || c.size(0) != m || c.size(1) != n) throw std::invalid_argument("matmul_transposed shape");
    c.zero();
#pragma omp parallel for
    for (long long i = 0; i < static_cast<long long>(m); ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (std::size_t p = 0; p < k; ++p) sum += a.at(i, p) * b.at(j, p);
            c.at(i, j) = sum;
        }
    }
}

void add_inplace(Tensor& a, const Tensor& b) {
    if (a.size() != b.size()) throw std::invalid_argument("add shape");
#pragma omp parallel for
    for (long long i = 0; i < static_cast<long long>(a.size()); ++i) a[i] += b[i];
}

void add_bias_inplace(Tensor& a, const Tensor& bias) {
    if (bias.ndim() != 1 || a.size(a.ndim() - 1) != bias.size(0)) throw std::invalid_argument("bias shape");
    const std::size_t h = bias.size(0);
#pragma omp parallel for
    for (long long i = 0; i < static_cast<long long>(a.size()); ++i) a[i] += bias[i % h];
}

void mul(const Tensor& a, const Tensor& b, Tensor& c) {
    if (a.size() != b.size() || c.size() != a.size()) throw std::invalid_argument("mul shape");
#pragma omp parallel for
    for (long long i = 0; i < static_cast<long long>(a.size()); ++i) c[i] = a[i] * b[i];
}

void silu(const Tensor& x, Tensor& y) {
    if (x.size() != y.size()) throw std::invalid_argument("silu shape");
#pragma omp parallel for
    for (long long i = 0; i < static_cast<long long>(x.size()); ++i) y[i] = x[i] / (1.0f + accurate_exp(-x[i]));
}

void layer_norm(const Tensor& x, const Tensor& weight, const Tensor& bias, float eps, Tensor& y) {
    const std::size_t h = x.size(x.ndim() - 1), rows = x.size() / h;
    if (weight.size() != h || bias.size() != h || y.size() != x.size()) throw std::invalid_argument("layer norm shape");
#pragma omp parallel for
    for (long long r = 0; r < static_cast<long long>(rows); ++r) {
        const std::size_t base = static_cast<std::size_t>(r) * h;
        float mean = 0.0f;
        for (std::size_t j = 0; j < h; ++j) mean += x[base + j];
        mean /= static_cast<float>(h);
        float var = 0.0f;
        for (std::size_t j = 0; j < h; ++j) { const float d = x[base + j] - mean; var += d * d; }
        const float inv = 1.0f / std::sqrt(var / static_cast<float>(h) + eps);
        for (std::size_t j = 0; j < h; ++j) y[base + j] = (x[base + j] - mean) * inv * weight[j] + bias[j];
    }
}

void apply_rope(Tensor& q, Tensor& k, std::size_t seq_len,
                std::size_t q_heads, std::size_t kv_heads, std::size_t head_dim, float theta) {
    const std::size_t half = head_dim / 2;
    for (std::size_t s = 0; s < seq_len; ++s) {
        for (std::size_t h = 0; h < q_heads; ++h) for (std::size_t j = 0; j < half; ++j) {
            const float inv = std::pow(theta, -2.0f * static_cast<float>(j) / static_cast<float>(head_dim));
            const float c = std::cos(static_cast<float>(s) * inv), sn = std::sin(static_cast<float>(s) * inv);
            const float x0 = q.at(s, h * head_dim + j), x1 = q.at(s, h * head_dim + j + half);
            q.at(s, h * head_dim + j) = x0 * c - x1 * sn;
            q.at(s, h * head_dim + j + half) = x1 * c + x0 * sn;
        }
        for (std::size_t h = 0; h < kv_heads; ++h) for (std::size_t j = 0; j < half; ++j) {
            const float inv = std::pow(theta, -2.0f * static_cast<float>(j) / static_cast<float>(head_dim));
            const float c = std::cos(static_cast<float>(s) * inv), sn = std::sin(static_cast<float>(s) * inv);
            const float x0 = k.at(s, h * head_dim + j), x1 = k.at(s, h * head_dim + j + half);
            k.at(s, h * head_dim + j) = x0 * c - x1 * sn;
            k.at(s, h * head_dim + j + half) = x1 * c + x0 * sn;
        }
    }
}
}

namespace {

constexpr unsigned int OPS_THREADS = 256;
constexpr unsigned int MATMUL_TILE = 16;

unsigned int ops_blocks(std::size_t count) {
    return static_cast<unsigned int>(
        std::min<std::size_t>((count - 1) / OPS_THREADS + 1, 65535));
}

int ops_device(std::initializer_list<const DeviceTensor*> tensors) {
    int device = -1;
    for (const auto* tensor : tensors) {
        if (tensor->size() == 0) continue;
        if (device >= 0 && tensor->device() != device)
            throw std::invalid_argument("GPU tensor_ops require operands on the same device");
        device = tensor->device();
    }
    return device;
}

// One warp computes one output of the single-row (decode/GEMV) case.
__global__ void matvec_transposed_kernel(const float* a, const float* b, float* c,
                                         std::size_t n, std::size_t k) {
    const unsigned int lane = threadIdx.x % 32;
    const unsigned int warp = threadIdx.x / 32;
    constexpr unsigned int warps = OPS_THREADS / 32;
    const std::size_t start = static_cast<std::size_t>(blockIdx.x) * warps + warp;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * warps;
    for (std::size_t col = start; col < n; col += stride) {
        float sum = 0.0f;
        for (std::size_t p = lane; p < k; p += 32)
            sum = fmaf(a[p], b[col * k + p], sum);
        for (int delta = 16; delta > 0; delta /= 2)
            sum += __shfl_down_sync(0xffffffffu, sum, delta);
        if (lane == 0) c[col] = sum;
    }
}

__global__ void matmul_transposed_kernel(const float* a, const float* b, float* c,
                                         std::size_t m, std::size_t n, std::size_t k,
                                         std::size_t column_tiles, std::size_t tiles) {
    __shared__ float a_tile[MATMUL_TILE][MATMUL_TILE];
    // Padding avoids bank conflicts when reading B's transposed tile.
    __shared__ float b_tile[MATMUL_TILE][MATMUL_TILE + 1];
    const unsigned int tx = threadIdx.x;
    const unsigned int ty = threadIdx.y;
    for (std::size_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        const std::size_t row = (tile / column_tiles) * MATMUL_TILE + ty;
        const std::size_t column_base = (tile % column_tiles) * MATMUL_TILE;
        const std::size_t col = column_base + tx;
        float sum = 0.0f;
        for (std::size_t p = 0; p < k; p += MATMUL_TILE) {
            a_tile[ty][tx] = row < m && p + tx < k ? a[row * k + p + tx] : 0.0f;
            b_tile[ty][tx] = column_base + ty < n && p + tx < k
                                ? b[(column_base + ty) * k + p + tx] : 0.0f;
            __syncthreads();
            #pragma unroll
            for (unsigned int j = 0; j < MATMUL_TILE; ++j)
                sum = fmaf(a_tile[ty][j], b_tile[tx][j], sum);
            __syncthreads();
        }
        if (row < m && col < n) c[row * n + col] = sum;
    }
}

__global__ void add_kernel(float* a, const float* b, std::size_t count) {
    const std::size_t start = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = start; i < count; i += stride) a[i] += b[i];
}

__global__ void add_bias_kernel(float* a, const float* bias,
                                 std::size_t count, std::size_t width) {
    const std::size_t start = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = start; i < count; i += stride) a[i] += bias[i % width];
}

__global__ void mul_kernel(const float* a, const float* b, float* c, std::size_t count) {
    const std::size_t start = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = start; i < count; i += stride) c[i] = a[i] * b[i];
}

__global__ void silu_kernel(const float* x, float* y, std::size_t count) {
    const std::size_t start = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = start; i < count; i += stride) {
        const float value = x[i];
        // Match the CPU reference's double exp followed by a float conversion.
        const float exponential = static_cast<float>(exp(static_cast<double>(-value)));
        y[i] = value / (1.0f + exponential);
    }
}

__global__ void layer_norm_kernel(const float* x, const float* weight, const float* bias,
                                   float* y, std::size_t rows, std::size_t width, float eps) {
    __shared__ float reduction[OPS_THREADS];
    __shared__ float mean;
    __shared__ float inv_std;
    const unsigned int tid = threadIdx.x;
    for (std::size_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const std::size_t base = row * width;
        float sum = 0.0f;
        for (std::size_t j = tid; j < width; j += blockDim.x) sum += x[base + j];
        reduction[tid] = sum;
        __syncthreads();
        for (unsigned int stride = OPS_THREADS / 2; stride > 0; stride /= 2) {
            if (tid < stride) reduction[tid] += reduction[tid + stride];
            __syncthreads();
        }
        if (tid == 0) mean = reduction[0] / static_cast<float>(width);
        __syncthreads();

        float variance = 0.0f;
        for (std::size_t j = tid; j < width; j += blockDim.x) {
            const float diff = x[base + j] - mean;
            variance += diff * diff;
        }
        reduction[tid] = variance;
        __syncthreads();
        for (unsigned int stride = OPS_THREADS / 2; stride > 0; stride /= 2) {
            if (tid < stride) reduction[tid] += reduction[tid + stride];
            __syncthreads();
        }
        if (tid == 0)
            inv_std = 1.0f / sqrtf(reduction[0] / static_cast<float>(width) + eps);
        __syncthreads();
        // All reads for the reductions finish before any in-place output write.
        for (std::size_t j = tid; j < width; j += blockDim.x)
            y[base + j] = (x[base + j] - mean) * inv_std * weight[j] + bias[j];
        __syncthreads();
    }
}

__global__ void rope_kernel(float* q, float* k, std::size_t q_pairs,
                             std::size_t total_pairs, std::size_t q_heads,
                             std::size_t kv_heads, std::size_t head_dim,
                             float theta, std::size_t position_offset) {
    const std::size_t start = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const std::size_t half = head_dim / 2;
    for (std::size_t i = start; i < total_pairs; i += stride) {
        const bool query = i < q_pairs;
        float* values = query ? q : k;
        const std::size_t pair = query ? i : i - q_pairs;
        const std::size_t j = pair % half;
        const std::size_t head = pair / half;
        const std::size_t position = position_offset + head / (query ? q_heads : kv_heads);
        const std::size_t index = head * head_dim + j;
        const float inv = powf(theta, -2.0f * static_cast<float>(j) /
                                         static_cast<float>(head_dim));
        const float angle = static_cast<float>(position) * inv;
        float sine, cosine;
        sincosf(angle, &sine, &cosine);
        const float x0 = values[index];
        const float x1 = values[index + half];
        values[index] = x0 * cosine - x1 * sine;
        values[index + half] = x1 * cosine + x0 * sine;
    }
}

} // namespace

namespace tensor_ops {

void matmul_transposed(const DeviceTensor& a, const DeviceTensor& b, DeviceTensor& c) {
    if (a.ndim() != 2 || b.ndim() != 2 || c.ndim() != 2 ||
        a.size(1) != b.size(1) || c.size(0) != a.size(0) || c.size(1) != b.size(0))
        throw std::invalid_argument("GPU matmul_transposed shape mismatch");
    const int device = ops_device({&a, &b, &c});
    if (c.size() == 0) return;
    if (c.data() == a.data() || c.data() == b.data())
        throw std::invalid_argument("GPU matmul_transposed output must not alias an input");
    const auto m = a.size(0), n = b.size(0), k = a.size(1);
    if (k == 0) {
        c.zero();
        return;
    }
    TensorDeviceGuard guard(device);
    if (m == 1) {
        constexpr unsigned int warps = OPS_THREADS / 32;
        const auto blocks = static_cast<unsigned int>(
            std::min<std::size_t>((n - 1) / warps + 1, 65535));
        matvec_transposed_kernel<<<blocks, OPS_THREADS>>>(a.data(), b.data(), c.data(), n, k);
    } else {
        const auto column_tiles = (n - 1) / MATMUL_TILE + 1;
        const auto tiles = ((m - 1) / MATMUL_TILE + 1) * column_tiles;
        const auto blocks = static_cast<unsigned int>(std::min<std::size_t>(tiles, 65535));
        matmul_transposed_kernel<<<blocks, dim3(MATMUL_TILE, MATMUL_TILE)>>>(
            a.data(), b.data(), c.data(), m, n, k, column_tiles, tiles);
    }
    check_tensor_cuda(cudaGetLastError(), "GPU matmul_transposed kernel");
}

void add_inplace(DeviceTensor& a, const DeviceTensor& b) {
    if (a.size() != b.size()) throw std::invalid_argument("GPU add shape mismatch");
    const int device = ops_device({&a, &b});
    if (a.size() == 0) return;
    TensorDeviceGuard guard(device);
    add_kernel<<<ops_blocks(a.size()), OPS_THREADS>>>(a.data(), b.data(), a.size());
    check_tensor_cuda(cudaGetLastError(), "GPU add kernel");
}

void add_bias_inplace(DeviceTensor& a, const DeviceTensor& bias) {
    if (a.ndim() == 0 || bias.ndim() != 1 || a.size(a.ndim() - 1) != bias.size())
        throw std::invalid_argument("GPU add_bias shape mismatch");
    const int device = ops_device({&a, &bias});
    if (a.size() == 0) return;
    TensorDeviceGuard guard(device);
    add_bias_kernel<<<ops_blocks(a.size()), OPS_THREADS>>>(
        a.data(), bias.data(), a.size(), bias.size());
    check_tensor_cuda(cudaGetLastError(), "GPU add_bias kernel");
}

void mul(const DeviceTensor& a, const DeviceTensor& b, DeviceTensor& c) {
    if (a.size() != b.size() || a.size() != c.size())
        throw std::invalid_argument("GPU mul shape mismatch");
    const int device = ops_device({&a, &b, &c});
    if (c.size() == 0) return;
    TensorDeviceGuard guard(device);
    mul_kernel<<<ops_blocks(c.size()), OPS_THREADS>>>(a.data(), b.data(), c.data(), c.size());
    check_tensor_cuda(cudaGetLastError(), "GPU mul kernel");
}

void silu(const DeviceTensor& x, DeviceTensor& y) {
    if (x.size() != y.size()) throw std::invalid_argument("GPU silu shape mismatch");
    const int device = ops_device({&x, &y});
    if (y.size() == 0) return;
    TensorDeviceGuard guard(device);
    silu_kernel<<<ops_blocks(y.size()), OPS_THREADS>>>(x.data(), y.data(), y.size());
    check_tensor_cuda(cudaGetLastError(), "GPU silu kernel");
}

void layer_norm(const DeviceTensor& x, const DeviceTensor& weight, const DeviceTensor& bias,
                float eps, DeviceTensor& y) {
    if (x.ndim() == 0 || weight.ndim() != 1 || bias.ndim() != 1 ||
        weight.size() != x.size(x.ndim() - 1) || bias.size() != weight.size() ||
        y.size() != x.size() || !std::isfinite(eps) || eps <= 0.0f)
        throw std::invalid_argument("GPU layer_norm shape or epsilon mismatch");
    const int device = ops_device({&x, &weight, &bias, &y});
    if (x.size() == 0) return;
    TensorDeviceGuard guard(device);
    const auto width = weight.size();
    const auto rows = x.size() / width;
    const auto blocks = static_cast<unsigned int>(std::min<std::size_t>(rows, 65535));
    layer_norm_kernel<<<blocks, OPS_THREADS>>>(
        x.data(), weight.data(), bias.data(), y.data(), rows, width, eps);
    check_tensor_cuda(cudaGetLastError(), "GPU layer_norm kernel");
}

void apply_rope(DeviceTensor& q, DeviceTensor& k, std::size_t seq_len,
                std::size_t q_heads, std::size_t kv_heads, std::size_t head_dim,
                float theta, std::size_t position_offset) {
    const auto maximum = std::numeric_limits<std::size_t>::max();
    if (head_dim == 0 || head_dim % 2 != 0 || q_heads == 0 || kv_heads == 0 ||
        q_heads > maximum / head_dim || kv_heads > maximum / head_dim ||
        !std::isfinite(theta) || theta <= 0.0f ||
        (seq_len > 0 && position_offset > maximum - (seq_len - 1)))
        throw std::invalid_argument("GPU apply_rope invalid dimensions, theta or position");
    if (q.ndim() != 2 || k.ndim() != 2 || q.size(0) != seq_len || k.size(0) != seq_len ||
        q.size(1) != q_heads * head_dim || k.size(1) != kv_heads * head_dim)
        throw std::invalid_argument("GPU apply_rope shape mismatch");
    const int device = ops_device({&q, &k});
    if (q.size() == 0) return;
    if (q.data() == k.data())
        throw std::invalid_argument("GPU apply_rope q and k must not alias");
    TensorDeviceGuard guard(device);
    const auto q_pairs = q.size() / 2;
    const auto pairs = q_pairs + k.size() / 2;
    rope_kernel<<<ops_blocks(pairs), OPS_THREADS>>>(q.data(), k.data(), q_pairs, pairs,
        q_heads, kv_heads, head_dim, theta, position_offset);
    check_tensor_cuda(cudaGetLastError(), "GPU apply_rope kernel");
}

} // namespace tensor_ops
