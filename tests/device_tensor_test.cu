#include "tensor.h"
#include <cuda_runtime.h>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

static_assert(!std::is_copy_constructible<DeviceTensor>::value);
static_assert(!std::is_copy_assignable<DeviceTensor>::value);
static_assert(std::is_nothrow_move_constructible<DeviceTensor>::value);
static_assert(std::is_nothrow_move_assignable<DeviceTensor>::value);

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template <typename Error, typename Function>
void expect_error(Function function) {
    try {
        function();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("expected exception was not raised");
}

void expect_empty(const DeviceTensor& tensor) {
    require(tensor.size() == 0 && tensor.ndim() == 0 &&
            tensor.data() == nullptr && tensor.device() == -1,
            "empty/moved-from tensor still owns state");
}

void expect_values(const Tensor& tensor, float value) {
    for (std::size_t i = 0; i < tensor.size(); ++i)
        require(tensor[i] == value, "tensor value mismatch");
}

__global__ void add_one(float* values, std::size_t count) {
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) values[i] += 1.0f;
}

void test_empty_and_invalid_shapes() {
    DeviceTensor empty;
    expect_empty(empty);
    empty.fill(1.0f);
    empty.zero();
    empty.copy_from_host(Tensor());
    empty.copy_from_device(empty);
    Tensor host({2, 3});
    empty.copy_to_host(host);
    require(host.size() == 0 && host.shape().empty(), "empty download lost shape");

    DeviceTensor zero_sized({3, 0, 5});
    require(zero_sized.size() == 0 && zero_sized.data() == nullptr &&
            zero_sized.device() == -1, "zero-sized tensor allocated memory");
    require(zero_sized.to_host().shape() == zero_sized.shape(), "zero-sized shape lost");
    zero_sized.reshape({0, 15});
    require(zero_sized.size(1) == 15, "zero-sized reshape failed");
    expect_error<std::out_of_range>([&] { (void)zero_sized.size(2); });

    const auto maximum = std::numeric_limits<std::size_t>::max();
    expect_error<std::overflow_error>([&] { DeviceTensor bad({maximum, 2}); });
    expect_error<std::overflow_error>([&] {
        DeviceTensor bad({maximum / sizeof(float) + 1});
    });
}

void test_transfers_and_kernel_access() {
    Tensor source({2, 3});
    for (std::size_t i = 0; i < source.size(); ++i)
        source[i] = static_cast<float>(i) * 0.25f - 2.0f;

    DeviceTensor device(source.shape());
    require(device.size() == 6 && device.ndim() == 2 && device.size(1) == 3,
            "device tensor metadata mismatch");
    cudaPointerAttributes attributes{};
    check_cuda(cudaPointerGetAttributes(&attributes, device.data()));
    require(attributes.type == cudaMemoryTypeDevice && attributes.device == device.device(),
            "tensor does not own CUDA device memory");
    expect_values(device.to_host(), 0.0f);

    device.copy_from_host(source);
    add_one<<<1, 32>>>(device.data(), device.size());
    check_cuda(cudaGetLastError());
    Tensor downloaded({6});
    device.copy_to_host(downloaded);
    require(downloaded.shape() == source.shape(), "download did not resize destination");
    for (std::size_t i = 0; i < source.size(); ++i)
        require(downloaded[i] == source[i] + 1.0f, "upload/kernel/download round trip failed");
    auto* host_pointer = downloaded.data();
    device.copy_to_host(downloaded);
    require(downloaded.data() == host_pointer, "matching host destination was reallocated");

    DeviceTensor copy(device.shape());
    copy.copy_from_device(device);
    copy.copy_from_device(copy);
    device.zero();
    const Tensor copied = copy.to_host();
    for (std::size_t i = 0; i < source.size(); ++i)
        require(copied[i] == source[i] + 1.0f, "device copy aliases its source");
    expect_values(device.to_host(), 0.0f);

    Tensor wrong_host_shape({3, 2});
    DeviceTensor wrong_device_shape({3, 2});
    expect_error<std::invalid_argument>([&] { device.copy_from_host(wrong_host_shape); });
    expect_error<std::invalid_argument>([&] { device.copy_from_device(wrong_device_shape); });

    auto* pointer = copy.data();
    copy.reshape({3, 2});
    require(copy.data() == pointer, "reshape changed the allocation");
    expect_error<std::invalid_argument>([&] { copy.reshape({7}); });
    require(copy.shape() == std::vector<std::size_t>({3, 2}),
            "failed reshape changed the shape");
    const Tensor reshaped = copy.to_host();
    for (std::size_t i = 0; i < copied.size(); ++i)
        require(reshaped[i] == copied[i], "reshape changed the data");
}

void test_fill_and_moves() {
    DeviceTensor tensor({1000003}); // A non-multiple of the kernel block size.
    tensor.fill(-2.5f);
    expect_values(tensor.to_host(), -2.5f);
    tensor.zero();
    expect_values(tensor.to_host(), 0.0f);
    tensor.fill(-0.0f);
    const Tensor negative_zero = tensor.to_host();
    for (std::size_t i = 0; i < negative_zero.size(); ++i)
        require(std::signbit(negative_zero[i]), "fill lost the sign of zero");

    tensor.fill(7.0f);
    auto* pointer = tensor.data();
    DeviceTensor moved(std::move(tensor));
    expect_empty(tensor);
    require(moved.data() == pointer, "move construction copied the allocation");
    DeviceTensor assigned({8});
    assigned = std::move(moved);
    expect_empty(moved);
    require(assigned.data() == pointer, "move assignment lost the allocation");
    auto& alias = assigned;
    assigned = std::move(alias);
    expect_values(assigned.to_host(), 7.0f);

    DeviceTensor scalar(std::vector<std::size_t>{});
    scalar.fill(3.0f);
    const Tensor scalar_host = scalar.to_host();
    require(scalar_host.ndim() == 0 && scalar_host.size() == 1 && scalar_host[0] == 3.0f,
            "scalar shape did not survive download");
}

void test_device_restoration(int count) {
    if (count < 2) {
        std::cout << "Cross-device checks skipped: only one GPU is visible\n";
        return;
    }
    check_cuda(cudaSetDevice(0));
    DeviceTensor first({2, 3});
    check_cuda(cudaSetDevice(1));
    {
        DeviceTensor second({2, 3});
        first.fill(4.0f);
        expect_values(first.to_host(), 4.0f);
        Tensor host({2, 3});
        host.fill(8.0f);
        first.copy_from_host(host);
        first.zero();
        DeviceTensor same_device;
        check_cuda(cudaSetDevice(0));
        same_device = DeviceTensor(first.shape());
        check_cuda(cudaSetDevice(1));
        same_device.copy_from_device(first);
        int current = -1;
        check_cuda(cudaGetDevice(&current));
        require(current == 1, "operation changed the caller's CUDA device");
        expect_error<std::invalid_argument>([&] { second.copy_from_device(first); });
        second = std::move(first);
        expect_empty(first);
        require(second.device() == 0, "move assignment lost the owning device");
    } // Frees device-0 allocations while device 1 is selected.
    int current = -1;
    check_cuda(cudaGetDevice(&current));
    require(current == 1, "destruction changed the caller's CUDA device");
    check_cuda(cudaSetDevice(0));
}

} // namespace

int main() {
    try {
        test_empty_and_invalid_shapes();
        int count = 0;
        check_cuda(cudaGetDeviceCount(&count));
        require(count > 0, "a CUDA GPU is required for DeviceTensor tests");
        check_cuda(cudaSetDevice(0));
        test_transfers_and_kernel_access();
        test_fill_and_moves();
        test_device_restoration(count);
        check_cuda(cudaDeviceSynchronize());
        std::cout << "DeviceTensor tests passed (" << count << " visible GPUs)\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "DeviceTensor test failed: " << error.what() << '\n';
        return 1;
    }
}
