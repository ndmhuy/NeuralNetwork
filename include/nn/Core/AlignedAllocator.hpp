#pragma once

#include <cstddef>
#include <malloc/_malloc.h>
#include <new>
#include <memory>
#include <utility>

namespace nn {

// TODO: Implement cache-aligned allocator (128 bytes for M1)
template <typename T, std::size_t Alignment = 128>
class AlignedAllocator {
   public:
    using value_type = T;

    AlignedAllocator() noexcept = default;

    template <typename U>
    constexpr AlignedAllocator(const AlignedAllocator<U, Alignment>&) noexcept {}

    template <typename U>
    struct rebind {
        using other = AlignedAllocator<U, Alignment>;
    };

    T* allocate(std::size_t n) {
        if (n == 0) return nullptr;
        if (n > std::size_t(-1) / sizeof(T)) throw std::bad_alloc();

        void* ptr = nullptr;
        std::size_t bytes = n * sizeof(T);

        if (posix_memalign(&ptr, Alignment, bytes) != 0) throw std::bad_alloc();

        return static_cast<T*>(ptr);
    }

    void deallocate(T* p, std::size_t n) noexcept { std::free(p); }
};

// DefaultInitAllocator — an AlignedAllocator that DEFAULT-initialises instead of
// value-initialising.
//
// std::vector<T>::resize(n) value-initialises new elements, which for float
// means writing zeros. That is a full pass over the buffer, and for tensor
// outputs that a kernel immediately overwrites it is pure waste. There is no way
// to ask std::vector for raw storage -- but allocator_traits routes element
// construction through the allocator's construct(), so an allocator whose
// construct() performs `::new (p) T;` (no initialiser, hence default-init)
// leaves the bytes untouched.
//
// This is the standard idiom for uninitialised vector storage. It is only safe
// because Storage's uninitialised path is used exclusively for buffers that are
// fully written before being read.
template <typename T, std::size_t Alignment = 128>
class DefaultInitAllocator : public AlignedAllocator<T, Alignment> {
   public:
    using value_type = T;
    using Base = AlignedAllocator<T, Alignment>;

    DefaultInitAllocator() noexcept = default;

    template <typename U>
    constexpr DefaultInitAllocator(const DefaultInitAllocator<U, Alignment>&) noexcept {}

    template <typename U>
    struct rebind {
        using other = DefaultInitAllocator<U, Alignment>;
    };

    // Default-initialise: for float this leaves the memory as allocated.
    template <typename U>
    void construct(U* p) {
        ::new (static_cast<void*>(p)) U;
    }

    // Any explicit initialiser behaves normally.
    template <typename U, typename... Args>
    void construct(U* p, Args&&... args) {
        ::new (static_cast<void*>(p)) U(std::forward<Args>(args)...);
    }

    template <typename U>
    void destroy(U* p) {
        p->~U();
    }
};

template <typename T, typename U, std::size_t A>
bool operator==(const DefaultInitAllocator<T, A>&, const DefaultInitAllocator<U, A>&) {
    return true;
}

template <typename T, typename U, std::size_t A>
bool operator!=(const DefaultInitAllocator<T, A>&, const DefaultInitAllocator<U, A>&) {
    return false;
}

template <typename T, typename U, std::size_t Alignment>
bool operator==(const AlignedAllocator<T, Alignment>&, const AlignedAllocator<U, Alignment>&) {
    return true;
}

template <typename T, typename U, std::size_t Alignment>
bool operator!=(const AlignedAllocator<T, Alignment>&, const AlignedAllocator<U, Alignment>&) {
    return false;
}

}  // namespace nn
