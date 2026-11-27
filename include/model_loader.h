#pragma once

#include "tensor.h"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

class ModelLoader {
public:
    explicit ModelLoader(const std::string& path);
    ~ModelLoader();
    ModelLoader(const ModelLoader&) = delete;
    ModelLoader& operator=(const ModelLoader&) = delete;

    Tensor load(const std::string& name) const;
    bool has(const std::string& name) const { return entries_.count(name) != 0; }
    const std::vector<std::size_t>& shape(const std::string& name) const;
    std::size_t elements(const std::string& name) const;
    // Thread-safe read of a float32 tensor into dst (elements(name) floats).
    void read_into(const std::string& name, float* dst) const;
    // Thread-safe read of elements [first, first + count) of a float32 tensor.
    void read_range(const std::string& name, std::size_t first, std::size_t count, float* dst) const;

private:
    struct Entry {
        std::vector<std::size_t> shape;
        std::uint64_t offset = 0;
        std::uint64_t bytes = 0;
    };
    const Entry& entry(const std::string& name) const;
    std::string path_;
    int fd_ = -1;
    std::unordered_map<std::string, Entry> entries_;
};
