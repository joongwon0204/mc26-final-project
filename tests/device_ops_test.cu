#include "tensor.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

std::map<std::string, double> maximum_errors;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template <typename Function>
void expect_invalid(Function function) {
    try {
        function();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("expected invalid_argument was not raised");
}

Tensor values(std::vector<std::size_t> shape, std::uint32_t seed, float scale = 1.0f) {
    Tensor result(std::move(shape));
    for (std::size_t i = 0; i < result.size(); ++i) {
        seed = seed * 1664525u + 1013904223u;
        result[i] = static_cast<float>(static_cast<int>((seed >> 8) % 2001) - 1000)
                    * (scale / 1000.0f);
    }
    return result;
}

DeviceTensor upload(const Tensor& host) {
    DeviceTensor result(host.shape());
    result.copy_from_host(host);
    return result;
}

void compare(const std::string& name, const DeviceTensor& actual, const Tensor& expected,
             double absolute = 2.0e-5, double relative = 2.0e-5) {
    const Tensor host = actual.to_host();
    require(host.shape() == expected.shape(), "comparison shape mismatch");
    for (std::size_t i = 0; i < host.size(); ++i) {
        const double a = host[i], e = expected[i];
        if (std::isnan(a) && std::isnan(e)) continue;
        if (a == e) continue;
        const double error = std::fabs(a - e);
        if (!std::isfinite(a) || !std::isfinite(e) ||
            error > absolute + relative * std::fabs(e)) {
            throw std::runtime_error(name + " mismatch at " + std::to_string(i) +
                ": GPU=" + std::to_string(a) + " CPU=" + std::to_string(e));
        }
        maximum_errors[name] = std::max(maximum_errors[name], error);
    }
    (void)maximum_errors[name];
}

void test_matmul(bool small_only) {
    const std::array<std::array<std::size_t, 3>, 9> shapes{{
        {{1, 1, 1}}, {{1, 13, 37}}, {{17, 19, 23}}, {{3, 31, 16}},
        {{1, 448, 4096}}, {{6, 512, 4096}}, {{32, 448, 4096}},
        {{65, 67, 39}}, {{128, 512, 4096}}
    }};
    for (const auto& shape : shapes) {
        const auto m = shape[0], n = shape[1], k = shape[2];
        if (small_only && k > 128) continue;
        const Tensor a = values({m, k}, 17, 0.25f);
        const Tensor b = values({n, k}, 23, 0.25f);
        Tensor expected({m, n});
        tensor_ops::matmul_transposed(a, b, expected);
        auto da = upload(a), db = upload(b);
        DeviceTensor dc({m, n});
        dc.fill(123.0f); // Matmul must overwrite the entire output.
        tensor_ops::matmul_transposed(da, db, dc);
        // FMA and parallel dot reductions may differ from CPU accumulation order.
        compare("matmul", dc, expected, 1.0e-4, 1.0e-4);

        const Tensor bias = values({n}, 29, 0.25f);
        auto dbias = upload(bias);
        Tensor biased = expected;
        tensor_ops::add_bias_inplace(biased, bias);
        tensor_ops::matmul_transposed(da, db, dc, &dbias);
        compare("matmul-bias", dc, biased, 1.0e-4, 1.0e-4);
        tensor_ops::matmul_transposed(da, db, dc);

        // Check every output against double accumulation, independently of CPU FP32 order.
        const Tensor result = dc.to_host();
        for (std::size_t row = 0; row < m; ++row) {
            for (std::size_t col = 0; col < n; ++col) {
                double exact = 0;
                for (std::size_t p = 0; p < k; ++p)
                    exact += static_cast<double>(a[row * k + p]) * b[col * k + p];
                require(std::fabs(result[row * n + col] - exact) <
                        5.0e-5 + 5.0e-5 * std::fabs(exact), "matmul double-reference mismatch");
            }
        }
    }
    DeviceTensor a({3, 0}), b({5, 0}), c({3, 5});
    c.fill(9.0f);
    tensor_ops::matmul_transposed(a, b, c);
    compare("matmul-zero-k", c, Tensor({3, 5}));
}

void test_elementwise() {
    const Tensor a = values({100003}, 31), b = values(a.shape(), 37);
    auto da = upload(a), db = upload(b);
    DeviceTensor dc(a.shape());
    Tensor expected = a;
    tensor_ops::add_inplace(expected, b);
    tensor_ops::add_inplace(da, db);
    compare("add", da, expected, 0, 0);

    da.copy_from_host(a);
    expected = a;
    tensor_ops::add_inplace(expected, expected);
    tensor_ops::add_inplace(da, da);
    compare("add-self", da, expected, 0, 0);

    da.copy_from_host(a);
    expected = Tensor(a.shape());
    tensor_ops::mul(a, b, expected);
    tensor_ops::mul(da, db, dc);
    compare("mul", dc, expected, 0, 0);
    tensor_ops::mul(da, db, da);
    compare("mul-inplace-a", da, expected, 0, 0);
    da.copy_from_host(a);
    tensor_ops::mul(da, db, db);
    compare("mul-inplace-b", db, expected, 0, 0);

    Tensor x = values({1003}, 41, 20.0f);
    const float special[] = {-1000, -100, -0.0f, 0.0f, 100, 1000,
        std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN()};
    std::copy(std::begin(special), std::end(special), x.data());
    expected = Tensor(x.shape());
    tensor_ops::silu(x, expected);
    auto dx = upload(x);
    DeviceTensor dy(x.shape());
    tensor_ops::silu(dx, dy);
    compare("silu", dy, expected, 2.0e-6, 2.0e-6);
    tensor_ops::silu(dx, dx);
    compare("silu-inplace", dx, expected, 2.0e-6, 2.0e-6);

    const Tensor input = values({2, 3, 17}, 43), bias = values({17}, 47);
    expected = input;
    tensor_ops::add_bias_inplace(expected, bias);
    auto di = upload(input), dbias = upload(bias);
    tensor_ops::add_bias_inplace(di, dbias);
    compare("bias", di, expected, 0, 0);

    expected = bias;
    tensor_ops::add_bias_inplace(expected, expected);
    tensor_ops::add_bias_inplace(dbias, dbias);
    compare("bias-self", dbias, expected, 0, 0);
}

void test_layer_norm() {
    const std::vector<std::vector<std::size_t>> shapes{
        {1}, {1, 7}, {3, 257}, {2, 3, 128}, {6, 4096}
    };
    for (const auto& shape : shapes) {
        Tensor x = values(shape, 53);
        const auto width = shape.back();
        const Tensor weight = values({width}, 59), bias = values({width}, 61);
        Tensor expected(shape);
        auto dx = upload(x), dw = upload(weight), db = upload(bias);
        DeviceTensor dy(shape);
        tensor_ops::layer_norm(x, weight, bias, 1.0e-5f, expected);
        tensor_ops::layer_norm(dx, dw, db, 1.0e-5f, dy);
        compare("layer-norm", dy, expected);
        tensor_ops::layer_norm(dx, dw, db, 1.0e-5f, dx);
        compare("layer-norm-inplace", dx, expected);

        x.fill(1024.0f); // Zero variance: output must equal the affine bias.
        dx.copy_from_host(x);
        tensor_ops::layer_norm(x, weight, bias, 1.0e-5f, expected);
        tensor_ops::layer_norm(dx, dw, db, 1.0e-5f, dx);
        compare("layer-norm-constant", dx, expected, 0, 0);
    }
}

Tensor slice_rows(const Tensor& source, std::size_t start, std::size_t rows) {
    Tensor result({rows, source.size(1)});
    std::copy_n(source.data() + start * source.size(1), result.size(), result.data());
    return result;
}

void test_rope() {
    const std::array<std::array<std::size_t, 4>, 3> shapes{{
        {{1, 16, 4, 128}}, {{6, 16, 4, 128}}, {{3, 3, 2, 6}}
    }};
    for (const auto& shape : shapes) {
        const auto s = shape[0], qh = shape[1], kh = shape[2], d = shape[3];
        Tensor q = values({s, qh * d}, 67), k = values({s, kh * d}, 71);
        auto dq = upload(q), dk = upload(k);
        tensor_ops::apply_rope(q, k, s, qh, kh, d, 10000.0f);
        tensor_ops::apply_rope(dq, dk, s, qh, kh, d, 10000.0f);
        compare("rope-q", dq, q, 3.0e-6, 3.0e-6);
        compare("rope-k", dk, k, 3.0e-6, 3.0e-6);
    }
    // An incremental segment must match the same rows of a full-prefix rotation.
    constexpr std::size_t offset = 5, rows = 9, qh = 16, kh = 4, d = 128;
    Tensor q = values({offset + rows, qh * d}, 73), k = values({offset + rows, kh * d}, 79);
    auto dq = upload(slice_rows(q, offset, rows)), dk = upload(slice_rows(k, offset, rows));
    tensor_ops::apply_rope(q, k, offset + rows, qh, kh, d, 10000.0f);
    tensor_ops::apply_rope(dq, dk, rows, qh, kh, d, 10000.0f, offset);
    compare("rope-offset-q", dq, slice_rows(q, offset, rows), 3.0e-6, 3.0e-6);
    compare("rope-offset-k", dk, slice_rows(k, offset, rows), 3.0e-6, 3.0e-6);

    // Positions restart at zero for every sequence in a padded batch.
    constexpr std::size_t batch = 3, length = 6;
    Tensor packed_q = values({batch * length, qh * d}, 109);
    Tensor packed_k = values({batch * length, kh * d}, 113);
    auto dpq = upload(packed_q), dpk = upload(packed_k);
    for (std::size_t b = 0; b < batch; ++b) {
        Tensor sq = slice_rows(packed_q, b * length, length);
        Tensor sk = slice_rows(packed_k, b * length, length);
        tensor_ops::apply_rope(sq, sk, length, qh, kh, d, 10000.0f);
        std::copy_n(sq.data(), sq.size(), packed_q.data() + b * sq.size());
        std::copy_n(sk.data(), sk.size(), packed_k.data() + b * sk.size());
    }
    tensor_ops::apply_rope(dpq, dpk, batch * length, qh, kh, d, 10000.0f, 0, length);
    compare("rope-batch-q", dpq, packed_q, 3.0e-6, 3.0e-6);
    compare("rope-batch-k", dpk, packed_k, 3.0e-6, 3.0e-6);

    // Each cached request continues at its own absolute position.
    const std::array<int, batch> positions{3, 11, 27};
    DeviceIntBuffer device_positions(batch);
    check_cuda_error(cudaMemcpy(device_positions.data(), positions.data(), sizeof(positions),
                                 cudaMemcpyHostToDevice), "upload RoPE positions");
    packed_q = values({batch * length, qh * d}, 127);
    packed_k = values({batch * length, kh * d}, 131);
    dpq = upload(packed_q); dpk = upload(packed_k);
    for (std::size_t b = 0; b < batch; ++b) {
        const auto start = static_cast<std::size_t>(positions[b]);
        Tensor sq({start + length, qh * d}), sk({start + length, kh * d});
        std::copy_n(packed_q.data() + b * length * qh * d, length * qh * d, sq.data() + start * qh * d);
        std::copy_n(packed_k.data() + b * length * kh * d, length * kh * d, sk.data() + start * kh * d);
        tensor_ops::apply_rope(sq, sk, start + length, qh, kh, d, 10000.0f);
        std::copy_n(sq.data() + start * qh * d, length * qh * d, packed_q.data() + b * length * qh * d);
        std::copy_n(sk.data() + start * kh * d, length * kh * d, packed_k.data() + b * length * kh * d);
    }
    tensor_ops::apply_rope(dpq, dpk, batch * length, qh, kh, d, 10000.0f, 0, length, device_positions.data());
    compare("rope-cache-q", dpq, packed_q, 3.0e-6, 3.0e-6);
    compare("rope-cache-k", dpk, packed_k, 3.0e-6, 3.0e-6);
    DeviceTensor table({33, d}, false);
    tensor_ops::build_rope_table(table, 10000.0f);
    dpq = upload(values({batch * length, qh * d}, 127));
    dpk = upload(values({batch * length, kh * d}, 131));
    tensor_ops::apply_rope(dpq, dpk, batch * length, qh, kh, d, 10000.0f, 0, length,
                           device_positions.data(), table.data());
    compare("rope-table-q", dpq, packed_q, 3.0e-6, 3.0e-6);
    compare("rope-table-k", dpk, packed_k, 3.0e-6, 3.0e-6);
}

void test_composed_mlp() {
    constexpr std::size_t rows = 7, hidden = 64, intermediate = 32;
    const Tensor x = values({rows, hidden}, 83, 0.25f);
    const Tensor w1 = values({intermediate, hidden}, 89, 0.25f);
    const Tensor w3 = values(w1.shape(), 97, 0.25f);
    const Tensor w2 = values({hidden, intermediate}, 101, 0.25f);
    const Tensor weight = values({hidden}, 103), bias = values({hidden}, 107);
    Tensor gate({rows, intermediate}), up(gate.shape()), expected(x.shape());
    tensor_ops::matmul_transposed(x, w1, gate);
    tensor_ops::silu(gate, gate);
    tensor_ops::matmul_transposed(x, w3, up);
    tensor_ops::mul(gate, up, gate);
    tensor_ops::matmul_transposed(gate, w2, expected);
    tensor_ops::add_inplace(expected, x);
    tensor_ops::layer_norm(expected, weight, bias, 1.0e-5f, expected);

    auto dx = upload(x), dw1 = upload(w1), dw2 = upload(w2), dw3 = upload(w3);
    auto dw = upload(weight), db = upload(bias);
    DeviceTensor dg(gate.shape()), du(up.shape()), dy(x.shape());
    tensor_ops::matmul_transposed(dx, dw1, dg);
    tensor_ops::silu(dg, dg);
    tensor_ops::matmul_transposed(dx, dw3, du);
    tensor_ops::mul(dg, du, dg);
    tensor_ops::matmul_transposed(dg, dw2, dy);
    tensor_ops::add_inplace(dy, dx);
    tensor_ops::layer_norm(dy, dw, db, 1.0e-5f, dy);
    compare("composed-mlp-residual-norm", dy, expected);
}

void test_empty_and_invalid() {
    DeviceTensor empty;
    tensor_ops::add_inplace(empty, empty);
    tensor_ops::mul(empty, empty, empty);
    tensor_ops::silu(empty, empty);
    DeviceTensor x({0, 3}), w({3}), b({3}), y({0, 3});
    tensor_ops::add_bias_inplace(x, b);
    tensor_ops::layer_norm(x, w, b, 1.0e-5f, y);
    DeviceTensor matrix({2, 3}), output({0, 2});
    tensor_ops::matmul_transposed(x, matrix, output);
    DeviceTensor q({0, 8}), k({0, 4});
    tensor_ops::apply_rope(q, k, 0, 2, 1, 4, 10000.0f);

    DeviceTensor a({2, 2}), good({2, 2}), wrong({3}), vector({2});
    expect_invalid([&] { tensor_ops::matmul_transposed(a, good, a); });
    expect_invalid([&] { tensor_ops::matmul_transposed(a, wrong, good); });
    expect_invalid([&] { tensor_ops::add_inplace(a, wrong); });
    expect_invalid([&] { tensor_ops::add_bias_inplace(a, wrong); });
    expect_invalid([&] { tensor_ops::mul(a, good, wrong); });
    expect_invalid([&] { tensor_ops::silu(a, wrong); });
    expect_invalid([&] { tensor_ops::layer_norm(a, wrong, vector, 1.0e-5f, good); });
    for (const float eps : {0.0f, -1.0f, std::numeric_limits<float>::infinity(),
                            std::numeric_limits<float>::quiet_NaN()})
        expect_invalid([&] { tensor_ops::layer_norm(a, vector, vector, eps, good); });
    expect_invalid([&] { tensor_ops::apply_rope(a, a, 2, 1, 1, 2, 10000.0f); });
    expect_invalid([&] { tensor_ops::apply_rope(a, good, 2, 1, 1, 3, 10000.0f); });
    expect_invalid([&] { tensor_ops::apply_rope(a, good, 2, 1, 1, 2, 0.0f); });
    expect_invalid([&] { tensor_ops::apply_rope(a, good, 3, 1, 1, 2, 10000.0f); });
    expect_invalid([&] { tensor_ops::apply_rope(a, good, 2, 1, 1, 2, 10000.0f,
                                              std::numeric_limits<std::size_t>::max()); });
}

void test_grouped_matmul(int first_count = 0) {
    constexpr std::size_t experts = 16, n = 37, k = 35;
    std::array<int, experts> counts{0, 1, 2, 3, 4, 5, 7, 8, 9, 11, 13, 17, 1, 0, 0, 0};
    counts[0] = first_count;
    std::array<int, experts + 1> offsets{};
    for (std::size_t e = 0; e < experts; ++e) offsets[e + 1] = offsets[e] + counts[e];
    const auto rows = static_cast<std::size_t>(offsets.back());
    const Tensor a = values({rows, k}, 137), weights = values({experts, n, k}, 139);
    Tensor expected({rows, n});
    for (std::size_t e = 0; e < experts; ++e) {
        Tensor input({static_cast<std::size_t>(counts[e]), k}), weight({n, k});
        Tensor result({static_cast<std::size_t>(counts[e]), n});
        std::copy_n(a.data() + offsets[e] * k, input.size(), input.data());
        std::copy_n(weights.data() + e * n * k, weight.size(), weight.data());
        tensor_ops::matmul_transposed(input, weight, result);
        std::copy_n(result.data(), result.size(), expected.data() + offsets[e] * n);
    }
    auto da = upload(a), dw = upload(weights);
    DeviceTensor out(expected.shape(), false);
    DeviceIntBuffer dc(experts), dp(experts + 1);
    check_cuda(cudaMemcpy(dc.data(), counts.data(), sizeof(counts), cudaMemcpyHostToDevice));
    check_cuda(cudaMemcpy(dp.data(), offsets.data(), sizeof(offsets), cudaMemcpyHostToDevice));
    tensor_ops::grouped_matmul(da, dw, out, dc.data(), dp.data());
    compare("grouped-matmul", out, expected);
    Tensor gate = values({rows, n}, 149), up = values(gate.shape(), 151), fused(gate.shape());
    auto dg = upload(gate), du = upload(up);
    tensor_ops::silu(gate, fused);
    tensor_ops::mul(fused, up, fused);
    tensor_ops::silu_mul_inplace(dg, du);
    compare("silu-mul", dg, fused);
}

void test_devices(int count) {
    if (count < 2) {
        std::cout << "Cross-device checks skipped: only one GPU visible\n";
        return;
    }
    check_cuda(cudaSetDevice(0));
    auto a = upload(values({2, 2}, 109)), b = upload(values({2, 2}, 113));
    auto weight = upload(values({2}, 127)), bias = upload(values({2}, 131));
    DeviceTensor c({2, 2});
    check_cuda(cudaSetDevice(1));
    auto check_restored = [] {
        int current = -1;
        check_cuda(cudaGetDevice(&current));
        require(current == 1, "GPU ops changed the caller's selected device");
    };
    tensor_ops::matmul_transposed(a, b, c); check_restored();
    tensor_ops::add_inplace(c, a); check_restored();
    tensor_ops::add_bias_inplace(c, bias); check_restored();
    tensor_ops::mul(a, b, c); check_restored();
    tensor_ops::silu(c, c); check_restored();
    tensor_ops::layer_norm(c, weight, bias, 1.0e-5f, c); check_restored();
    tensor_ops::apply_rope(a, b, 2, 1, 1, 2, 10000.0f); check_restored();
    check_cuda(cudaSetDevice(0));
    check_cuda(cudaDeviceSynchronize());
    check_cuda(cudaSetDevice(1));
    DeviceTensor foreign({2, 2}), foreign_vector({2});
    expect_invalid([&] { tensor_ops::matmul_transposed(a, foreign, c); });
    expect_invalid([&] { tensor_ops::add_inplace(a, foreign); });
    expect_invalid([&] { tensor_ops::add_bias_inplace(a, foreign_vector); });
    expect_invalid([&] { tensor_ops::mul(a, foreign, c); });
    expect_invalid([&] { tensor_ops::silu(a, foreign); });
    expect_invalid([&] { tensor_ops::layer_norm(a, foreign_vector, bias, 1.0e-5f, c); });
    expect_invalid([&] { tensor_ops::apply_rope(a, foreign, 2, 1, 1, 2, 10000.0f); });
    check_restored();
    check_cuda(cudaSetDevice(0));
}

} // namespace

int main(int argc, char** argv) {
    try {
        const bool small_matmul = argc == 2 && std::string(argv[1]) == "--small-matmul";
        if (argc > 1 && !small_matmul)
            throw std::invalid_argument("usage: device_ops_test [--small-matmul]");
        int count = 0;
        check_cuda(cudaGetDeviceCount(&count));
        require(count > 0, "a CUDA GPU is required for GPU ops tests");
        check_cuda(cudaSetDevice(0));
        test_matmul(small_matmul);
        test_grouped_matmul();
        test_grouped_matmul(65);
        test_grouped_matmul(1025);
        test_elementwise();
        test_layer_norm();
        test_rope();
        test_composed_mlp();
        test_empty_and_invalid();
        test_devices(count);
        check_cuda(cudaDeviceSynchronize());
        for (const auto& item : maximum_errors)
            std::cout << item.first << ": max absolute CPU/GPU error = " << item.second << '\n';
        std::cout << "GPU tensor_ops tests passed (" << count << " visible GPUs)\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "GPU tensor_ops test failed: " << error.what() << '\n';
        return 1;
    }
}
