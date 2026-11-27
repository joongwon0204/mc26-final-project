#pragma once

#include <cstddef>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

// Host tensor. Storage is a raw float buffer so that the inference engine can
// hand pinned (page-locked) result buffers to the online environment without
// an extra copy. A custom release callback returns such buffers to their pool.
struct TensorRelease {
    void (*fn)(float*, void*) = nullptr;
    void* ctx = nullptr;
    void operator()(float* p) const noexcept {
        if (fn) fn(p, ctx);
        else delete[] p;
    }
};

class Tensor {
public:
    Tensor() = default;
    explicit Tensor(std::vector<std::size_t> shape);
    Tensor(const Tensor& other);
    Tensor& operator=(const Tensor& other);
    Tensor(Tensor&&) noexcept = default;
    Tensor& operator=(Tensor&&) noexcept = default;

    // Wraps an externally owned buffer; release(data) is invoked on destruction.
    static Tensor adopt(std::vector<std::size_t> shape, float* data, TensorRelease release);
    // Allocates without zero-filling.
    static Tensor uninitialized(std::vector<std::size_t> shape);

    std::size_t ndim() const { return shape_.size(); }
    std::size_t size() const { return size_; }
    std::size_t size(std::size_t dim) const;
    const std::vector<std::size_t>& shape() const { return shape_; }

    float* data() { return buf_.get(); }
    const float* data() const { return buf_.get(); }
    float& operator[](std::size_t i) { return buf_[i]; }
    const float& operator[](std::size_t i) const { return buf_[i]; }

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
    std::size_t size_ = 0;
    std::unique_ptr<float[], TensorRelease> buf_;
    std::size_t offset(std::initializer_list<std::size_t> indices) const;
};
