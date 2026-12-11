#pragma once

#include "nn/Core/AlignedAllocator.hpp"
#include <cstddef>
#include <vector>

namespace nn {

// Flyweight: shared tensor data storage, 128-byte aligned for M1 cache lines.
//
// Allocation comes in two flavours. The default zero-fills, which is what every
// caller used to get unconditionally. But most tensors in a forward or backward
// pass are outputs that a backend kernel overwrites in full, so zero-filling
// them is a wasted pass over memory -- measured at 18.6 us for a
// 401,408-element tensor, and a training step allocates ~175 tensors.
//
// Storage::Uninit requests raw memory instead. Use it ONLY where every element
// is provably written before it is read. See docs/OPTIMIZATION_NOTES.md,
// "Lesson 6".
class Storage {
public:
    // Tag type selecting the uninitialised overload.
    struct Uninit {};

    // Zero-filled allocation (default, always safe).
    explicit Storage(int size);

    // Uninitialised allocation: contents are indeterminate until written.
    Storage(int size, Uninit);

    float* data();
    const float* data() const;

    int size() const;

private:
    // DefaultInitAllocator, not AlignedAllocator: resize() must be able to grow
    // the buffer WITHOUT writing to it, which std::vector only permits by
    // routing construction through the allocator.
    std::vector<float, DefaultInitAllocator<float>> data_;
};

} // namespace nn
