#pragma once

#include "layer.h"

#include <memory>
#include <string>

namespace engine {
class Engine;
}

class PhiTinyMoEModel {
public:
    explicit PhiTinyMoEModel(const std::string& model_file);
    ~PhiTinyMoEModel();

    // Called on every MPI rank. Join student threads before returning.
    void generate_decode(std::size_t max_new_tokens) const;

private:
    std::unique_ptr<engine::Engine> engine_;
};
