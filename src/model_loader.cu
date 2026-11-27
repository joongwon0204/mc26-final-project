#include "model_loader.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace {
template <typename T> T read_value(std::ifstream& f) {
    T value{};
    f.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!f) throw std::runtime_error("truncated model.bin");
    return value;
}
}

ModelLoader::ModelLoader(const std::string& path) : path_(path) {
    std::ifstream f(path_, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open model: " + path_);
    const std::uint32_t count = read_value<std::uint32_t>(f);
    for (std::uint32_t i = 0; i < count; ++i) {
        const std::uint32_t name_len = read_value<std::uint32_t>(f);
        std::string name(name_len, '\0');
        f.read(name.data(), name_len);
        const std::uint32_t ndim = read_value<std::uint32_t>(f);
        Entry e;
        e.shape.resize(ndim);
        for (std::uint32_t d = 0; d < ndim; ++d) e.shape[d] = read_value<std::uint32_t>(f);
        e.offset = read_value<std::uint64_t>(f);
        e.bytes = read_value<std::uint64_t>(f);
        entries_.emplace(std::move(name), std::move(e));
    }
    fd_ = ::open(path_.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("cannot open model: " + path_);
}

ModelLoader::~ModelLoader() {
    if (fd_ >= 0) ::close(fd_);
}

const ModelLoader::Entry& ModelLoader::entry(const std::string& name) const {
    const auto it = entries_.find(name);
    if (it == entries_.end()) throw std::runtime_error("missing tensor: " + name);
    const Entry& e = it->second;
    std::size_t n = 1;
    for (std::size_t d : e.shape) n *= d;
    if (e.bytes != n * sizeof(float)) throw std::runtime_error("tensor is not float32: " + name);
    return e;
}

const std::vector<std::size_t>& ModelLoader::shape(const std::string& name) const {
    return entry(name).shape;
}

std::size_t ModelLoader::elements(const std::string& name) const {
    return entry(name).bytes / sizeof(float);
}

void ModelLoader::read_range(const std::string& name, std::size_t first,
                             std::size_t count, float* dst) const {
    const Entry& e = entry(name);
    if ((first + count) * sizeof(float) > e.bytes) throw std::runtime_error("tensor range: " + name);
    char* out = reinterpret_cast<char*>(dst);
    const std::uint64_t base = e.offset + first * sizeof(float);
    const std::uint64_t bytes = count * sizeof(float);
    std::uint64_t done = 0;
    while (done < bytes) {
        const std::size_t chunk = static_cast<std::size_t>(
            std::min<std::uint64_t>(bytes - done, 64ull << 20));
        const ssize_t got = ::pread(fd_, out + done, chunk,
                                    static_cast<off_t>(base + done));
        if (got <= 0) throw std::runtime_error("truncated tensor: " + name);
        done += static_cast<std::uint64_t>(got);
    }
}

void ModelLoader::read_into(const std::string& name, float* dst) const {
    read_range(name, 0, elements(name), dst);
}

Tensor ModelLoader::load(const std::string& name) const {
    Tensor out = Tensor::uninitialized(entry(name).shape);
    read_into(name, out.data());
    return out;
}
