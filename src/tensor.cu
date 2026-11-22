#include "tensor.h"
#include "config.h"
#include <cuda_runtime.h>
#include <mma.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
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

void check_cuda_error(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(status));
    }
}

namespace {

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
        check_cuda_error(cudaGetDevice(&previous_), "cudaGetDevice");
        if (previous_ != device) {
            check_cuda_error(cudaSetDevice(device), "cudaSetDevice");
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

void configure_memory_pool(int device) {
    static thread_local std::vector<bool> configured;
    if (configured.size() <= static_cast<std::size_t>(device)) configured.resize(device + 1, false);
    if (configured[device]) return;
    cudaMemPool_t pool;
    check_cuda_error(cudaDeviceGetDefaultMemPool(&pool, device), "get CUDA memory pool");
    std::uint64_t threshold = std::numeric_limits<std::uint64_t>::max();
    check_cuda_error(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold),
                     "retain reusable GPU memory");
    configured[device] = true;
}

__global__ void fill_device_tensor(float* data, std::size_t count, float value) {
    const std::size_t start = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = start; i < count; i += stride) data[i] = value;
}

} // namespace

DeviceIntBuffer::DeviceIntBuffer(std::size_t count) {
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(int))
        throw std::overflow_error("GPU integer buffer size overflow");
    if (count != 0)
        check_cuda_error(cudaMallocAsync(reinterpret_cast<void**>(&data_), count * sizeof(int), 0),
                         "allocate GPU integer buffer");
}

DeviceIntBuffer::~DeviceIntBuffer() noexcept {
    if (data_) (void)cudaFreeAsync(data_, 0);
}

DeviceTensor::DeviceTensor(std::vector<std::size_t> shape, bool zero_initialize)
    : shape_(std::move(shape)), numel_(device_numel(shape_)) {
    if (numel_ == 0) return;
    check_cuda_error(cudaGetDevice(&device_), "DeviceTensor cudaGetDevice");
    configure_memory_pool(device_);
    check_cuda_error(cudaMallocAsync(reinterpret_cast<void**>(&data_), numel_ * sizeof(float), 0),
                      "DeviceTensor cudaMalloc");
    try {
        if (zero_initialize) zero();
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
                (void)cudaFreeAsync(data_, 0);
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
    check_cuda_error(cudaMemcpy(data_, source.data(), numel_ * sizeof(float),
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
    check_cuda_error(cudaMemcpy(data_, source.data_, numel_ * sizeof(float),
                                  cudaMemcpyDeviceToDevice),
                      "DeviceTensor copy_from_device");
}

void DeviceTensor::copy_to_host(Tensor& destination) const {
    if (destination.shape() != shape_ || destination.size() != numel_) {
        destination = shape_.empty() && numel_ == 0 ? Tensor() : Tensor(shape_);
    }
    if (numel_ == 0) return;
    TensorDeviceGuard guard(device_);
    check_cuda_error(cudaMemcpy(destination.data(), data_, numel_ * sizeof(float),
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
    check_cuda_error(cudaGetLastError(), "DeviceTensor fill kernel");
}

void DeviceTensor::zero() {
    if (numel_ == 0) return;
    TensorDeviceGuard guard(device_);
    check_cuda_error(cudaMemset(data_, 0, numel_ * sizeof(float)), "DeviceTensor zero");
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

unsigned int ops_blocks(std::size_t count) {
    return static_cast<unsigned int>(
        std::min<std::size_t>((count - 1) / OPS_THREADS + 1, 65535));
}

int ops_device(std::initializer_list<const DeviceTensor*> tensors) {
    int device = -1;
    for (const auto* tensor : tensors) {
        if (!tensor || tensor->size() == 0) continue;
        if (device >= 0 && tensor->device() != device)
            throw std::invalid_argument("GPU tensor_ops require operands on the same device");
        device = tensor->device();
    }
    return device;
}

__device__ float warp_dot(const float* a, const float* b, std::size_t k) {
    float sum = 0.0f;
    for (std::size_t p = threadIdx.x % 32; p < k; p += 32)
        sum = __fmaf_rn(a[p], b[p], sum);
    #pragma unroll
    for (unsigned int offset = 16; offset > 0; offset /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    return sum;
}

// A warp cooperatively evaluates one dot product with coalesced weight reads.
__device__ void matmul_small(const float* a, const float* b, float* c,
                            std::size_t m, std::size_t n, std::size_t k,
                            const float* bias = nullptr) {
    const unsigned int lane = threadIdx.x % 32;
    const auto warp = static_cast<std::size_t>(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    for (std::size_t item = warp; item < m * n; item += gridDim.x * (blockDim.x / 32)) {
        const std::size_t row = item % m, col = item / m;
        const float sum = warp_dot(a + row * k, b + col * k, k);
        if (lane == 0) c[row * n + col] = bias ? __fadd_rn(sum, bias[col]) : sum;
    }
}

__global__ void grouped_small_kernel(const float* a, const float* b, float* c,
                                      std::size_t m, std::size_t n, std::size_t k,
                                      std::size_t experts, const int* offsets) {
    const auto warp = static_cast<std::size_t>(blockIdx.x) * 4 + threadIdx.x / 32;
    for (std::size_t item = warp; item < m * n; item += static_cast<std::size_t>(gridDim.x) * 4) {
        const auto row = item % m, column = item / m;
        std::size_t expert = 0;
        while (expert + 1 < experts && row >= static_cast<std::size_t>(offsets[expert + 1])) ++expert;
        const float sum = warp_dot(a + row * k, b + (expert * n + column) * k, k);
        if (threadIdx.x % 32 == 0) c[row * n + column] = sum;
    }
}

__global__ void matmul_small_kernel(const float* a, const float* b, float* c,
                                    std::size_t m, std::size_t n, std::size_t k,
                                    const float* bias, const int* counts = nullptr,
                                    const int* offsets = nullptr) {
    if (counts) {
        const auto expert = blockIdx.y;
        m = static_cast<std::size_t>(counts[expert]);
        if (m == 0) return;
        a += static_cast<std::size_t>(offsets[expert]) * k;
        c += static_cast<std::size_t>(offsets[expert]) * n;
        b += static_cast<std::size_t>(expert) * n * k;
    }
    matmul_small(a, b, c, m, n, k, bias);
}

// Split FP32 into two TF32 components and accumulate all four cross products.
template <int TILE> __global__ __launch_bounds__((TILE / 16) * (TILE / 16) * 32, 2)
void matmul_tensor_kernel(const float* a, const float* b, float* c,
                                     std::size_t m, std::size_t n, std::size_t k,
                                     const int* counts, const int* offsets,
                                     const float* bias) {
    using namespace nvcuda;
    __shared__ __align__(32) float shared_a[TILE][32], shared_b[TILE][32];
    __shared__ __align__(32) float output[TILE][TILE];
    constexpr unsigned int THREADS = (TILE / 16) * (TILE / 16) * 32;
    if (counts) {
        const auto expert = blockIdx.y;
        m = static_cast<std::size_t>(counts[expert]);
        if (m == 0) return;
        a += static_cast<std::size_t>(offsets[expert]) * k;
        c += static_cast<std::size_t>(offsets[expert]) * n;
        b += static_cast<std::size_t>(expert) * n * k;
    }
    if (m <= 16) { matmul_small(a, b, c, m, n, k, bias); return; }
    const auto columns = (n + TILE - 1) / TILE, tiles = ((m + TILE - 1) / TILE) * columns;
    const unsigned int tid = threadIdx.x, warp = tid / 32;
    for (std::size_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        const auto row_base = (tile / columns) * TILE, col_base = (tile % columns) * TILE;
        wmma::fragment<wmma::accumulator,16,16,8,float> high, low;
        wmma::fill_fragment(high, 0.0f); wmma::fill_fragment(low, 0.0f);
        for (std::size_t p = 0; p < k; p += 32) {
            for (unsigned int i = tid; i < TILE * 32; i += THREADS) {
                const std::size_t row = i / 32, inner = p + i % 32;
                const float av = row_base + row < m && inner < k ? a[(row_base + row) * k + inner] : 0.0f;
                const float bv = col_base + row < n && inner < k ? b[(col_base + row) * k + inner] : 0.0f;
                shared_a[row][i % 32] = av;
                shared_b[row][i % 32] = bv;
            }
            __syncthreads();
            #pragma unroll
            for (unsigned int inner = 0; inner < 32; inner += 8) {
                wmma::fragment<wmma::matrix_a,16,16,8,wmma::precision::tf32,wmma::row_major> a_high, a_low;
                wmma::fragment<wmma::matrix_b,16,16,8,wmma::precision::tf32,wmma::col_major> b_high, b_low;
                wmma::load_matrix_sync(a_high, &shared_a[(warp / (TILE / 16)) * 16][inner], 32);
                wmma::load_matrix_sync(b_high, &shared_b[(warp % (TILE / 16)) * 16][inner], 32);
                #pragma unroll
                for (int i = 0; i < a_high.num_elements; ++i) {
                    const float value = a_high.x[i];
                    a_high.x[i] = wmma::__float_to_tf32(value);
                    const float residual = __fsub_rn(value, a_high.x[i]);
                    a_low.x[i] = wmma::__float_to_tf32(residual);
                }
                #pragma unroll
                for (int i = 0; i < b_high.num_elements; ++i) {
                    const float value = b_high.x[i];
                    b_high.x[i] = wmma::__float_to_tf32(value);
                    const float residual = __fsub_rn(value, b_high.x[i]);
                    b_low.x[i] = wmma::__float_to_tf32(residual);
                }
                wmma::mma_sync(high, a_high, b_high, high);
                wmma::mma_sync(low, a_high, b_low, low);
                wmma::mma_sync(low, a_low, b_high, low);
                wmma::mma_sync(low, a_low, b_low, low);
            }
            __syncthreads();
        }
        for (int i = 0; i < high.num_elements; ++i) high.x[i] += low.x[i];
        wmma::store_matrix_sync(&output[(warp / (TILE / 16)) * 16][(warp % (TILE / 16)) * 16], high, TILE, wmma::mem_row_major);
        __syncthreads();
        for (unsigned int i = tid; i < TILE * TILE; i += THREADS) {
            const auto row = row_base + i / TILE, col = col_base + i % TILE;
            if (row < m && col < n) {
                const float value = output[i / TILE][i % TILE];
                c[row * n + col] = bias ? __fadd_rn(value, bias[col]) : value;
            }
        }
        __syncthreads();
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

__global__ void silu_mul_kernel(float* gate, const float* up, std::size_t count) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const float exponential = static_cast<float>(exp(static_cast<double>(-gate[i])));
        gate[i] = __fmul_rn(__fdiv_rn(gate[i], __fadd_rn(1.0f, exponential)), up[i]);
    }
}

__global__ void layer_norm_kernel(const float* x, const float* weight,
                                            const float* bias, float* y,
                                            std::size_t rows, std::size_t width, float eps) {
    __shared__ float mean;
    __shared__ float inv_std;
    __shared__ float partial[OPS_THREADS / 32];
    extern __shared__ float values[];
    for (std::size_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const auto base = row * width;
        for (std::size_t j = threadIdx.x; j < width; j += blockDim.x) values[j] = x[base + j];
        __syncthreads();
        float sum = 0.0f;
        for (std::size_t j = threadIdx.x; j < width; j += blockDim.x) sum += values[j];
        for (int offset = 16; offset > 0; offset /= 2) sum += __shfl_down_sync(0xffffffff, sum, offset);
        if (threadIdx.x % 32 == 0) partial[threadIdx.x / 32] = sum;
        __syncthreads();
        if (threadIdx.x == 0) {
            sum = 0.0f;
            for (unsigned int j = 0; j < OPS_THREADS / 32; ++j) sum += partial[j];
            mean = __fdiv_rn(sum, static_cast<float>(width));
        }
        __syncthreads();
        float variance = 0.0f;
        for (std::size_t j = threadIdx.x; j < width; j += blockDim.x) {
            const float diff = values[j] - mean;
            variance = __fmaf_rn(diff, diff, variance);
        }
        for (int offset = 16; offset > 0; offset /= 2)
            variance += __shfl_down_sync(0xffffffff, variance, offset);
        if (threadIdx.x % 32 == 0) partial[threadIdx.x / 32] = variance;
        __syncthreads();
        if (threadIdx.x == 0) {
            variance = 0.0f;
            for (unsigned int j = 0; j < OPS_THREADS / 32; ++j) variance += partial[j];
            inv_std = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(
                __fdiv_rn(variance, static_cast<float>(width)), eps)));
        }
        __syncthreads();
        for (std::size_t j = threadIdx.x; j < width; j += blockDim.x)
            y[base + j] = __fadd_rn(__fmul_rn(
                __fmul_rn(__fsub_rn(values[j], mean), inv_std), weight[j]), bias[j]);
        __syncthreads();
    }
}

__global__ void rope_kernel(float* q, float* k, std::size_t q_pairs,
                             std::size_t total_pairs, std::size_t q_heads,
                             std::size_t kv_heads, std::size_t head_dim,
                             float theta, std::size_t position_offset,
                             std::size_t sequence_length, const int* positions,
                             const float* table) {
    const std::size_t start = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const std::size_t half = head_dim / 2;
    for (std::size_t i = start; i < total_pairs; i += stride) {
        const bool query = i < q_pairs;
        float* values = query ? q : k;
        const std::size_t pair = query ? i : i - q_pairs;
        const std::size_t j = pair % half;
        const std::size_t head = pair / half;
        const std::size_t row = head / (query ? q_heads : kv_heads);
        const std::size_t position = position_offset +
            (positions ? static_cast<std::size_t>(positions[row / sequence_length]) : 0) +
            row % sequence_length;
        const std::size_t index = head * head_dim + j;
        float sine, cosine;
        if (table) {
            cosine = table[position * head_dim + j];
            sine = table[position * head_dim + half + j];
        } else {
            const float exponent = __fdiv_rn(-2.0f * static_cast<float>(j), static_cast<float>(head_dim));
            const float inv = static_cast<float>(pow(static_cast<double>(theta), static_cast<double>(exponent)));
            const float angle = __fmul_rn(static_cast<float>(position), inv);
            sine = static_cast<float>(sin(static_cast<double>(angle)));
            cosine = static_cast<float>(cos(static_cast<double>(angle)));
        }
        const float x0 = values[index];
        const float x1 = values[index + half];
        values[index] = __fsub_rn(__fmul_rn(x0, cosine), __fmul_rn(x1, sine));
        values[index + half] = __fadd_rn(__fmul_rn(x1, cosine), __fmul_rn(x0, sine));
    }
}

__global__ void rope_table_kernel(float* table, std::size_t count, std::size_t dim, float theta) {
    const std::size_t half = dim / 2;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count * half; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const auto position = i / half, j = i % half;
        const float exponent = __fdiv_rn(-2.0f * static_cast<float>(j), static_cast<float>(dim));
        const float inv = static_cast<float>(pow(static_cast<double>(theta), static_cast<double>(exponent)));
        const float angle = __fmul_rn(static_cast<float>(position), inv);
        table[position * dim + j] = static_cast<float>(cos(static_cast<double>(angle)));
        table[position * dim + half + j] = static_cast<float>(sin(static_cast<double>(angle)));
    }
}

} // namespace

namespace tensor_ops {

void matmul_transposed(const DeviceTensor& a, const DeviceTensor& b, DeviceTensor& c,
                       const DeviceTensor* bias) {
    if (a.ndim() != 2 || b.ndim() != 2 || c.ndim() != 2 ||
        a.size(1) != b.size(1) || c.size(0) != a.size(0) || c.size(1) != b.size(0))
        throw std::invalid_argument("GPU matmul_transposed shape mismatch");
    if (bias && (bias->ndim() != 1 || bias->size() != b.size(0)))
        throw std::invalid_argument("GPU matmul bias shape mismatch");
    const int device = ops_device({&a, &b, &c, bias});
    if (c.size() == 0) return;
    if (c.data() == a.data() || c.data() == b.data())
        throw std::invalid_argument("GPU matmul_transposed output must not alias an input");
    const auto m = a.size(0), n = b.size(0), k = a.size(1);
    if (k == 0) {
        c.zero();
        if (bias) add_bias_inplace(c, *bias);
        return;
    }
    TensorDeviceGuard guard(device);
    if (m <= 16) {
        matmul_small_kernel<<<static_cast<unsigned int>((m * n + 3) / 4), 128>>>(
            a.data(), b.data(), c.data(), m, n, k, bias ? bias->data() : nullptr);
        check_cuda_error(cudaGetLastError(), "GPU small matmul kernel");
        return;
    }
    const auto tile = m >= 64 ? 64 : 32;
    const auto tiles = ((m + tile - 1) / tile) * ((n + tile - 1) / tile);
    const auto blocks = static_cast<unsigned int>(std::min<std::size_t>(tiles, 65535));
    if (tile == 64)
        matmul_tensor_kernel<64><<<blocks,512>>>(a.data(), b.data(), c.data(), m, n, k,
                                               nullptr, nullptr, bias ? bias->data() : nullptr);
    else
        matmul_tensor_kernel<32><<<blocks,128>>>(a.data(), b.data(), c.data(), m, n, k,
                                               nullptr, nullptr, bias ? bias->data() : nullptr);
    check_cuda_error(cudaGetLastError(), "GPU matmul_transposed kernel");
}

void grouped_matmul(const DeviceTensor& a, const DeviceTensor& weights, DeviceTensor& c,
                    const int* counts, const int* offsets) {
    if (a.ndim() != 2 || weights.ndim() != 3 || c.ndim() != 2 || !counts || !offsets ||
        a.size(1) != weights.size(2) || c.size(0) != a.size(0) || c.size(1) != weights.size(1))
        throw std::invalid_argument("GPU grouped matmul shape mismatch");
    const int device = ops_device({&a, &weights, &c});
    if (c.size() == 0) return;
    TensorDeviceGuard guard(device);
    const auto m = a.size(0), n = weights.size(1), k = weights.size(2);
    if (m <= weights.size(0) * 8) {
        const auto blocks = static_cast<unsigned int>(std::min<std::size_t>((m * n + 3) / 4, 1024));
        grouped_small_kernel<<<blocks,128>>>(a.data(), weights.data(), c.data(), m, n, k, weights.size(0), offsets);
        check_cuda_error(cudaGetLastError(), "GPU grouped warp matmul kernel");
        return;
    }
    const bool large = m >= weights.size(0) * 64;
    const auto columns = (n + (large ? 63 : 31)) / (large ? 64 : 32);
    const auto blocks = static_cast<unsigned int>(std::min<std::size_t>((n + 3) / 4,
                                                   std::max<std::size_t>(64, columns * 4)));
    const dim3 grid(blocks, static_cast<unsigned int>(weights.size(0)));
    if (large)
        matmul_tensor_kernel<64><<<grid,512>>>(a.data(), weights.data(), c.data(), m, n, k, counts, offsets, nullptr);
    else
        matmul_tensor_kernel<32><<<grid,128>>>(a.data(), weights.data(), c.data(), m, n, k, counts, offsets, nullptr);
    check_cuda_error(cudaGetLastError(), "GPU grouped matmul kernel");
}

void silu_mul_inplace(DeviceTensor& gate, const DeviceTensor& up) {
    if (gate.shape() != up.shape()) throw std::invalid_argument("GPU silu-mul shape mismatch");
    const int device = ops_device({&gate, &up});
    if (gate.size() == 0) return;
    TensorDeviceGuard guard(device);
    silu_mul_kernel<<<ops_blocks(gate.size()), OPS_THREADS>>>(gate.data(), up.data(), gate.size());
    check_cuda_error(cudaGetLastError(), "GPU fused silu-mul kernel");
}

void add_inplace(DeviceTensor& a, const DeviceTensor& b) {
    if (a.size() != b.size()) throw std::invalid_argument("GPU add shape mismatch");
    const int device = ops_device({&a, &b});
    if (a.size() == 0) return;
    TensorDeviceGuard guard(device);
    add_kernel<<<ops_blocks(a.size()), OPS_THREADS>>>(a.data(), b.data(), a.size());
    check_cuda_error(cudaGetLastError(), "GPU add kernel");
}

void add_bias_inplace(DeviceTensor& a, const DeviceTensor& bias) {
    if (a.ndim() == 0 || bias.ndim() != 1 || a.size(a.ndim() - 1) != bias.size())
        throw std::invalid_argument("GPU add_bias shape mismatch");
    const int device = ops_device({&a, &bias});
    if (a.size() == 0) return;
    TensorDeviceGuard guard(device);
    add_bias_kernel<<<ops_blocks(a.size()), OPS_THREADS>>>(
        a.data(), bias.data(), a.size(), bias.size());
    check_cuda_error(cudaGetLastError(), "GPU add_bias kernel");
}

void mul(const DeviceTensor& a, const DeviceTensor& b, DeviceTensor& c) {
    if (a.size() != b.size() || a.size() != c.size())
        throw std::invalid_argument("GPU mul shape mismatch");
    const int device = ops_device({&a, &b, &c});
    if (c.size() == 0) return;
    TensorDeviceGuard guard(device);
    mul_kernel<<<ops_blocks(c.size()), OPS_THREADS>>>(a.data(), b.data(), c.data(), c.size());
    check_cuda_error(cudaGetLastError(), "GPU mul kernel");
}

void silu(const DeviceTensor& x, DeviceTensor& y) {
    if (x.size() != y.size()) throw std::invalid_argument("GPU silu shape mismatch");
    const int device = ops_device({&x, &y});
    if (y.size() == 0) return;
    TensorDeviceGuard guard(device);
    silu_kernel<<<ops_blocks(y.size()), OPS_THREADS>>>(x.data(), y.data(), y.size());
    check_cuda_error(cudaGetLastError(), "GPU silu kernel");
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
    layer_norm_kernel<<<blocks, OPS_THREADS, width * sizeof(float)>>>(
        x.data(), weight.data(), bias.data(), y.data(), rows, width, eps);
    check_cuda_error(cudaGetLastError(), "GPU layer_norm kernel");
}

void apply_rope(DeviceTensor& q, DeviceTensor& k, std::size_t seq_len,
                std::size_t q_heads, std::size_t kv_heads, std::size_t head_dim,
                float theta, std::size_t position_offset, std::size_t sequence_length,
                const int* positions, const float* table) {
    const auto maximum = std::numeric_limits<std::size_t>::max();
    if (sequence_length == 0) sequence_length = seq_len;
    if (head_dim == 0 || head_dim % 2 != 0 || q_heads == 0 || kv_heads == 0 ||
        q_heads > maximum / head_dim || kv_heads > maximum / head_dim ||
        !std::isfinite(theta) || theta <= 0.0f ||
        (seq_len > 0 && (seq_len % sequence_length != 0 ||
                        position_offset > maximum - (sequence_length - 1))))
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
        q_heads, kv_heads, head_dim, theta, position_offset, sequence_length, positions, table);
    check_cuda_error(cudaGetLastError(), "GPU apply_rope kernel");
}

void build_rope_table(DeviceTensor& table, float theta) {
    if (table.ndim() != 2 || table.size(1) == 0 || table.size(1) % 2 != 0 ||
        !std::isfinite(theta) || theta <= 0)
        throw std::invalid_argument("invalid RoPE table shape or theta");
    if (table.size() == 0) return;
    TensorDeviceGuard guard(table.device());
    rope_table_kernel<<<ops_blocks(table.size() / 2),OPS_THREADS>>>(
        table.data(), table.size(0), table.size(1), theta);
    check_cuda_error(cudaGetLastError(), "GPU RoPE table kernel");
}

} // namespace tensor_ops
