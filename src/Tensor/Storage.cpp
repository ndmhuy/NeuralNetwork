#include "nn/Tensor/Storage.hpp"

#include <cstring>

namespace nn {

// Zero-filled. resize() itself no longer writes (see DefaultInitAllocator), so
// the fill is explicit -- still exactly one pass over the buffer, as before.
Storage::Storage(int size) {
    data_.resize(static_cast<std::size_t>(size));
    if (size > 0) {
        std::memset(data_.data(), 0, static_cast<std::size_t>(size) * sizeof(float));
    }
}

// Uninitialised: one allocation, zero passes over the buffer.
Storage::Storage(int size, Uninit) {
    data_.resize(static_cast<std::size_t>(size));
}

float* Storage::data() { return data_.data(); }

const float* Storage::data() const { return data_.data(); }

int Storage::size() const { return data_.size(); }

}  // namespace nn
