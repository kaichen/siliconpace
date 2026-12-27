#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ming {
using Wave = std::vector<float>;
using Emit = std::function<void(const float *, size_t)>;

struct Request {
    std::string voice, instruct, language;
    int steps = 10;
    uint32_t seed = 42;
};

// Requests on one model run serially. Metal pipelines, mapped weights and
// scratch buffers stay resident. KV state and noise streams belong to a batch.
class Model {
public:
    Model(const std::string &directory, const std::string &precision, const std::string &weights);
    static void check(const std::string &directory, const std::string &precision, const std::string &weights);
    ~Model();
    std::string device() const;
    size_t peakBytes() const;
    double gpuSeconds() const;
    std::vector<Wave> generate(const std::vector<std::string> &fragments, const Request &request,
                               const std::function<void()> &checkpoint, const Emit &emit = {});
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace ming
