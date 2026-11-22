#include "layer.h"
#include "config.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

DeviceTensor upload(const Tensor& host) {
    DeviceTensor result(host.shape());
    result.copy_from_host(host);
    return result;
}

Tensor values(std::vector<std::size_t> shape, int seed) {
    Tensor result(std::move(shape));
    for (std::size_t i = 0; i < result.size(); ++i)
        result[i] = static_cast<float>(static_cast<int>((i * 37 + seed) % 101) - 50) / 50.0f;
    return result;
}

void compare(const Tensor& a, const Tensor& b, double tolerance = 2.0e-5) {
    require(a.shape() == b.shape(), "layer op output shape mismatch");
    for (std::size_t i = 0; i < a.size(); ++i)
        require(std::isfinite(a[i]) && std::fabs(a[i] - b[i]) <=
                tolerance * (1.0 + std::fabs(b[i])), "layer op numerical mismatch");
}

Tensor reference_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                           std::size_t qh, std::size_t kh, std::size_t dim,
                           std::size_t window) {
    Tensor out(q.shape());
    for (std::size_t qi = 0; qi < q.size(0); ++qi) {
        const auto begin = qi >= window ? qi - window + 1 : 0;
        for (std::size_t head = 0; head < qh; ++head) {
            std::vector<float> scores(qi - begin + 1);
            float maximum = -std::numeric_limits<float>::infinity();
            for (std::size_t ki = begin; ki <= qi; ++ki) {
                float dot = 0;
                for (std::size_t d = 0; d < dim; ++d)
                    dot += q.at(qi, head * dim + d) * k.at(ki, head / (qh / kh) * dim + d);
                scores[ki - begin] = dot / std::sqrt(static_cast<float>(dim));
                maximum = std::max(maximum, scores[ki - begin]);
            }
            float denominator = 0;
            for (auto& score : scores) {
                score = static_cast<float>(std::exp(static_cast<double>(score - maximum)));
                denominator += score;
            }
            for (std::size_t d = 0; d < dim; ++d) {
                float value = 0;
                for (std::size_t ki = begin; ki <= qi; ++ki)
                    value += scores[ki - begin] / denominator *
                             v.at(ki, head / (qh / kh) * dim + d);
                out.at(qi, head * dim + d) = value;
            }
        }
    }
    return out;
}

void test_attention() {
    const std::array<std::array<std::size_t, 5>, 6> shapes{{
        {{1, 16, 4, 128, 2047}}, {{39, 16, 4, 128, 2047}},
        {{9, 4, 2, 6, 3}}, {{300, 4, 2, 6, 2047}},
        {{2050, 1, 1, 2, 2047}}, {{4096, 1, 1, 2, 1}}
    }};
    for (const auto& shape : shapes) {
        const auto s = shape[0], qh = shape[1], kh = shape[2], dim = shape[3], window = shape[4];
        const Tensor q = values({s, qh * dim}, 13), k = values({s, kh * dim}, 29);
        const Tensor v = values(k.shape(), 41);
        const Tensor expected = reference_attention(q, k, v, qh, kh, dim, window);
        auto dq = upload(q), dk = upload(k), dv = upload(v);
        DeviceTensor out(q.shape());
        layer_ops::grouped_query_attention(dq, dk, dv, out, qh, kh, dim, window);
        compare(out.to_host(), expected);
    }

    // Each padded sequence must match an independent attention invocation.
    constexpr std::size_t batch = 3, length = 9, qh = 4, kh = 2, dim = 6;
    const Tensor q = values({batch * length, qh * dim}, 19);
    const Tensor k = values({batch * length, kh * dim}, 31), v = values(k.shape(), 43);
    Tensor expected(q.shape());
    for (std::size_t b = 0; b < batch; ++b) {
        Tensor sq({length, qh * dim}), sk({length, kh * dim}), sv(sk.shape());
        std::copy_n(q.data() + b * sq.size(), sq.size(), sq.data());
        std::copy_n(k.data() + b * sk.size(), sk.size(), sk.data());
        std::copy_n(v.data() + b * sv.size(), sv.size(), sv.data());
        const Tensor output = reference_attention(sq, sk, sv, qh, kh, dim, 3);
        std::copy_n(output.data(), output.size(), expected.data() + b * output.size());
    }
    auto dq = upload(q), dk = upload(k), dv = upload(v);
    DeviceTensor out(q.shape());
    layer_ops::grouped_query_attention(dq, dk, dv, out, qh, kh, dim, 3, length);
    compare(out.to_host(), expected);
}

void test_kv_cache() {
    constexpr std::size_t batch = 3, length = 7, capacity = 10, qh = 4, kh = 2, dim = 6;
    constexpr std::size_t qw = qh * dim, kw = kh * dim, window = 3;
    KVCache cache{DeviceTensor({batch * capacity, kw}), DeviceTensor({batch * capacity, kw})};
    DeviceIntBuffer device_positions(batch);
    std::array<int, batch> positions{};
    auto upload_positions = [&] {
        check_cuda_error(cudaMemcpy(device_positions.data(), positions.data(), sizeof(positions),
                                     cudaMemcpyHostToDevice), "upload test KV positions");
    };
    const Tensor q = values({batch * length, qw}, 47);
    const Tensor k = values({batch * length, kw}, 59), v = values(k.shape(), 61);
    Tensor expected_k(cache.key.shape()), expected_v(cache.value.shape());
    Tensor expected(q.shape());
    for (std::size_t b = 0; b < batch; ++b) {
        Tensor sq({length, qw}), sk({length, kw}), sv(sk.shape());
        std::copy_n(q.data() + b * sq.size(), sq.size(), sq.data());
        std::copy_n(k.data() + b * sk.size(), sk.size(), sk.data());
        std::copy_n(v.data() + b * sv.size(), sv.size(), sv.data());
        std::copy_n(sk.data(), sk.size(), expected_k.data() + b * capacity * kw);
        std::copy_n(sv.data(), sv.size(), expected_v.data() + b * capacity * kw);
        const auto output = reference_attention(sq, sk, sv, qh, kh, dim, window);
        std::copy_n(output.data(), output.size(), expected.data() + b * output.size());
    }
    upload_positions();
    auto dq = upload(q), dk = upload(k), dv = upload(v);
    layer_ops::cache_kv(dk, dv, cache, length, device_positions.data());
    DeviceTensor prefill(q.shape());
    layer_ops::grouped_query_attention(dq, cache.key, cache.value, prefill,
        qh, kh, dim, window, length, capacity, device_positions.data());
    compare(prefill.to_host(), expected);
    compare(cache.key.to_host(), expected_k, 0);
    compare(cache.value.to_host(), expected_v, 0);

    // Different prompt lengths: overwrite padding and append through the last slot.
    positions = {3, 5, 7};
    for (int step = 0; step < 3; ++step) {
        const Tensor next_q = values({batch, qw}, 67 + step);
        const Tensor next_k = values({batch, kw}, 71 + step), next_v = values(next_k.shape(), 73 + step);
        Tensor next_expected(next_q.shape());
        for (std::size_t b = 0; b < batch; ++b) {
            const auto position = static_cast<std::size_t>(positions[b]);
            std::copy_n(next_k.data() + b * kw, kw, expected_k.data() + (b * capacity + position) * kw);
            std::copy_n(next_v.data() + b * kw, kw, expected_v.data() + (b * capacity + position) * kw);
            Tensor sq({position + 1, qw}), sk({position + 1, kw}), sv(sk.shape());
            std::copy_n(next_q.data() + b * qw, qw, sq.data() + position * qw);
            std::copy_n(expected_k.data() + b * capacity * kw, sk.size(), sk.data());
            std::copy_n(expected_v.data() + b * capacity * kw, sv.size(), sv.data());
            const auto output = reference_attention(sq, sk, sv, qh, kh, dim, window);
            std::copy_n(output.data() + position * qw, qw, next_expected.data() + b * qw);
        }
        upload_positions();
        auto nq = upload(next_q), nk = upload(next_k), nv = upload(next_v);
        layer_ops::cache_kv(nk, nv, cache, 1, device_positions.data());
        DeviceTensor out(next_q.shape());
        layer_ops::grouped_query_attention(nq, cache.key, cache.value, out,
            qh, kh, dim, window, 1, capacity, device_positions.data());
        compare(out.to_host(), next_expected);
        compare(cache.key.to_host(), expected_k, 0);
        compare(cache.value.to_host(), expected_v, 0);
        for (auto& position : positions) ++position;
    }
}

std::array<int, 2> reference_route(const float* logits) {
    std::array<float, mc26::NUM_EXPERTS> scores{};
    for (std::size_t e = 0; e < mc26::NUM_EXPERTS; ++e) {
        const float rounded = std::floor(std::fabs(logits[e]) /
            mc26::ROUTER_SCORE_QUANTUM + 0.5f) * mc26::ROUTER_SCORE_QUANTUM;
        scores[e] = logits[e] < 0 ? -rounded : rounded;
    }
    auto select = [&](int excluded) {
        int best = -1;
        float value = -std::numeric_limits<float>::infinity();
        for (std::size_t e = 0; e < mc26::NUM_EXPERTS; ++e) {
            if (static_cast<int>(e) == excluded) continue;
            if (best < 0 || scores[e] > value + mc26::ROUTER_TIE_EPS) {
                best = static_cast<int>(e); value = scores[e];
            }
        }
        return best;
    };
    const int first = select(-1);
    return {first, select(first)};
}

void test_routing_and_expert_packing() {
    {
        const Tensor input = values({11, 35}, 7), weight = values({mc26::NUM_EXPERTS, 35}, 11);
        Tensor expected_scores({11, mc26::NUM_EXPERTS});
        tensor_ops::matmul_transposed(input, weight, expected_scores);
        auto di = upload(input), dw = upload(weight);
        DeviceTensor actual(expected_scores.shape(), false);
        layer_ops::router_scores(di, dw, actual);
        compare(actual.to_host(), expected_scores, 0);
    }
    constexpr std::size_t rows = 67, width = 13;
    Tensor scores = values({rows, mc26::NUM_EXPERTS}, 17);
    for (std::size_t i = 0; i < scores.size(); ++i) scores[i] *= 0.05f;
    for (std::size_t e = 0; e < mc26::NUM_EXPERTS; ++e) scores.at(0, e) = 0;
    // Exercise rounding boundaries and the non-strict 0.02 tie interval.
    for (std::size_t row = 1; row < 5; ++row) {
        for (std::size_t e = 0; e < mc26::NUM_EXPERTS; ++e) scores.at(row, e) = -1.0f;
        scores.at(row, 0) = row % 2 ? 0.0005f : -0.0005f;
        scores.at(row, 1) = scores.at(row, 0) + 0.0200f;
        scores.at(row, 2) = scores.at(row, 0) + 0.0206f;
    }
    std::array<std::vector<int>, mc26::NUM_EXPERTS> expected_tokens;
    for (std::size_t row = 0; row < rows; ++row)
        for (const auto expert : reference_route(scores.data() + row * mc26::NUM_EXPERTS))
            expected_tokens[expert].push_back(static_cast<int>(row));
    auto ds = upload(scores);
    DeviceIntBuffer counts(mc26::NUM_EXPERTS);
    DeviceIntBuffer assignments(mc26::NUM_EXPERTS * rows);
    check_cuda_error(cudaMemset(counts.data(), 0x7f, mc26::NUM_EXPERTS * sizeof(int)), "dirty counts");
    layer_ops::route_tokens(ds, counts.data(), assignments.data());
    std::array<int, mc26::NUM_EXPERTS> sizes{};
    std::vector<int> tokens(mc26::NUM_EXPERTS * rows);
    check_cuda_error(cudaMemcpy(sizes.data(), counts.data(), sizeof(sizes), cudaMemcpyDeviceToHost), "read counts");
    check_cuda_error(cudaMemcpy(tokens.data(), assignments.data(), tokens.size() * sizeof(int),
                                 cudaMemcpyDeviceToHost), "read assignments");
    const Tensor x = values({rows, width}, 53);
    Tensor expected(x.shape());
    auto dx = upload(x);
    DeviceTensor y(x.shape());
    int total = 0;
    for (std::size_t e = 0; e < mc26::NUM_EXPERTS; ++e) {
        require(sizes[e] >= 0 && static_cast<std::size_t>(sizes[e]) <= rows, "invalid expert count");
        total += sizes[e];
        std::vector<int> actual(tokens.begin() + e * rows, tokens.begin() + e * rows + sizes[e]);
        std::sort(actual.begin(), actual.end());
        require(actual == expected_tokens[e], "GPU routing differs from CPU selection");
        if (sizes[e] == 0) continue;
        DeviceTensor packed({static_cast<std::size_t>(sizes[e]), width});
        const auto* indices = assignments.data() + e * rows;
        layer_ops::gather_expert(dx, indices, packed);
        const Tensor gathered = packed.to_host();
        for (int i = 0; i < sizes[e]; ++i)
            for (std::size_t d = 0; d < width; ++d)
                require(gathered[static_cast<std::size_t>(i) * width + d] ==
                        x.at(tokens[e * rows + i], d), "GPU expert gather mismatch");
        DeviceTensor gain(packed.shape());
        gain.fill(static_cast<float>(e + 1));
        tensor_ops::mul(packed, gain, packed);
        layer_ops::combine_expert(packed, indices, y);
        for (const auto token : expected_tokens[e])
            for (std::size_t d = 0; d < width; ++d)
                expected.at(token, d) += 0.5f * (x.at(token, d) * static_cast<float>(e + 1));
    }
    require(total == 2 * rows, "routing did not choose two distinct experts per token");
    compare(y.to_host(), expected, 0);
}

} // namespace

int main() {
    try {
        check_cuda_error(cudaSetDevice(0), "select test GPU");
        test_attention();
        test_kv_cache();
        test_routing_and_expert_packing();
        check_cuda_error(cudaDeviceSynchronize(), "finish layer tests");
        std::cout << "GPU layer_ops tests passed (attention, KV cache, routing, gather, combine)\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "GPU layer_ops test failed: " << error.what() << '\n';
        return 1;
    }
}
