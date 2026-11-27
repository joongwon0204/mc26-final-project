#include "tensor.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

static std::size_t element_count(const std::vector<std::size_t>& shape) {
    std::size_t n = 1;
    for (std::size_t d : shape) n *= d;
    return n;
}

Tensor::Tensor(std::vector<std::size_t> shape) : shape_(std::move(shape)) {
    size_ = element_count(shape_);
    buf_.reset(new float[size_ ? size_ : 1]());
}

Tensor Tensor::uninitialized(std::vector<std::size_t> shape) {
    Tensor t;
    t.shape_ = std::move(shape);
    t.size_ = element_count(t.shape_);
    t.buf_.reset(new float[t.size_ ? t.size_ : 1]);
    return t;
}

Tensor Tensor::adopt(std::vector<std::size_t> shape, float* data, TensorRelease release) {
    Tensor t;
    t.shape_ = std::move(shape);
    t.size_ = element_count(t.shape_);
    t.buf_ = std::unique_ptr<float[], TensorRelease>(data, release);
    return t;
}

Tensor::Tensor(const Tensor& other) : shape_(other.shape_), size_(other.size_) {
    if (other.buf_) {
        buf_.reset(new float[size_ ? size_ : 1]);
        std::memcpy(buf_.get(), other.buf_.get(), size_ * sizeof(float));
    }
}

Tensor& Tensor::operator=(const Tensor& other) {
    if (this != &other) {
        Tensor tmp(other);
        *this = std::move(tmp);
    }
    return *this;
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

float& Tensor::at(std::size_t i) { return buf_[offset({i})]; }
float& Tensor::at(std::size_t i, std::size_t j) { return buf_[offset({i, j})]; }
float& Tensor::at(std::size_t i, std::size_t j, std::size_t k) { return buf_[offset({i, j, k})]; }
float& Tensor::at(std::size_t i, std::size_t j, std::size_t k, std::size_t l) { return buf_[offset({i, j, k, l})]; }
const float& Tensor::at(std::size_t i) const { return buf_[offset({i})]; }
const float& Tensor::at(std::size_t i, std::size_t j) const { return buf_[offset({i, j})]; }
const float& Tensor::at(std::size_t i, std::size_t j, std::size_t k) const { return buf_[offset({i, j, k})]; }
const float& Tensor::at(std::size_t i, std::size_t j, std::size_t k, std::size_t l) const { return buf_[offset({i, j, k, l})]; }

void Tensor::reshape(std::vector<std::size_t> shape) {
    if (element_count(shape) != size_) throw std::invalid_argument("reshape changes tensor size");
    shape_ = std::move(shape);
}

void Tensor::fill(float value) { std::fill(buf_.get(), buf_.get() + size_, value); }
