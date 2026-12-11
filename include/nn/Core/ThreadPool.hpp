#pragma once

#include <vector>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <queue>
#include <atomic>
#include <algorithm>

namespace nn {

// ThreadPool — Singleton worker pool with a fork/join parallelFor.
//
// The cost of *entering* parallelism matters as much as the parallelism itself.
// An earlier version allocated a shared_ptr<promise> and a shared_ptr<atomic>
// per call, pushed a std::function per chunk (a heap allocation each), and took
// the queue mutex once PER CHUNK. That measured ~21 us of fixed cost, so
// crossing the old 4096-element threshold made an elementwise add 21.6x SLOWER
// (4096 elements: 1.04 us serial; 4097 elements: 22.46 us threaded).
//
// This version costs no heap allocations and one mutex acquisition per call:
//   * the join barrier lives on the caller's stack (safe: we do not return
//     until every chunk has completed),
//   * the work item is a POD with a type-erased function pointer, so the task
//     queue never allocates per task,
//   * all chunks are pushed under a single lock,
//   * the calling thread runs the first chunk itself instead of idling, so N
//     workers plus the caller share the work.
class ThreadPool {
   public:
    static ThreadPool& instance();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    // Minimum number of elements before parallelFor() will fork.
    //
    // Set from measurement, not intuition. Removing every heap allocation from
    // the fork/join path (see above) did NOT reduce its cost: it is ~30 us
    // either way, because the cost is the OPERATING SYSTEM waking sleeping
    // worker threads through a condition variable, not bookkeeping. Measured
    // serial vs forced-parallel elementwise add on M1:
    //
    //     elements     serial     parallel   speedup
    //        4,096      1.4 us     30.3 us     0.05x
    //       65,536     36.8 us     60.1 us     0.61x
    //    1,048,576    558.4 us    600.6 us     0.93x
    //    4,194,304   3407.1 us   1904.6 us     1.79x
    //
    // Parallelism does not pay for elementwise work until ~2M elements. The old
    // threshold of 4096 was roughly 500x too low, which made crossing it a
    // 21.6x slowdown. See docs/OPTIMIZATION_NOTES.md, "Lesson 5".
    static constexpr int kParallelThreshold = 1 << 21;  // 2,097,152

    // Element-count heuristic. Use for elementwise work where cost per index is
    // roughly constant and small.
    template <typename F>
    void parallelFor(int start, int end, F func) {
        const int total = end - start;
        if (total <= 0) return;
        if (total < kParallelThreshold || workers_.empty()) {
            func(start, end);
            return;
        }
        forkJoin(start, end, 1, func);
    }

    // Explicit fork: the CALLER has decided the work justifies parallelism,
    // typically because cost per index is high (a matmul row is O(N*K), not
    // O(1), so an element count says nothing useful about it).
    //
    // `grain` forces chunk boundaries to a multiple of it, so callers whose
    // kernels process rows in blocks of MR can rely on the alignment.
    template <typename F>
    void parallelForBlocked(int start, int end, int grain, F func) {
        const int total = end - start;
        if (total <= 0) return;
        if (workers_.empty()) {
            func(start, end);
            return;
        }
        forkJoin(start, end, std::max(1, grain), func);
    }

   private:
    struct Barrier {
        std::atomic<int> remaining{0};
        std::mutex mtx;
        std::condition_variable cv;
    };

    // POD work item: no std::function, so the queue never allocates per task.
    struct Task {
        void (*invoke)(void* ctx, int begin, int end);
        void* ctx;
        int begin;
        int end;
        Barrier* barrier;
    };

    template <typename F>
    void forkJoin(int start, int end, int grain, F& func) {
        const int total = end - start;
        const int nThreads = static_cast<int>(workers_.size());

        // One chunk per worker (plus the caller), rounded up to `grain`.
        long long ideal = (static_cast<long long>(total) + nThreads) / (nThreads + 1);
        int chunk = static_cast<int>(((ideal + grain - 1) / grain) * grain);
        if (chunk < grain) chunk = grain;

        const int nChunks = (total + chunk - 1) / chunk;
        if (nChunks <= 1) {
            func(start, end);
            return;
        }

        // Type erasure without allocation: `func` lives on this stack frame and
        // outlives every task, because we block below until all have finished.
        auto trampoline = [](void* ctx, int b, int e) {
            (*static_cast<F*>(ctx))(b, e);
        };

        Barrier barrier;
        const int queued = nChunks - 1;  // the caller runs the first chunk
        barrier.remaining.store(queued, std::memory_order_relaxed);

        {
            std::lock_guard<std::mutex> lock(queueMutex_);  // ONE acquisition
            for (int i = start + chunk; i < end; i += chunk) {
                tasks_.push(Task{trampoline, static_cast<void*>(&func), i,
                                 std::min(i + chunk, end), &barrier});
            }
        }
        condition_.notify_all();

        // Do a share of the work rather than blocking immediately.
        func(start, std::min(start + chunk, end));

        std::unique_lock<std::mutex> lk(barrier.mtx);
        barrier.cv.wait(lk, [&barrier] {
            return barrier.remaining.load(std::memory_order_acquire) == 0;
        });
    }

    ThreadPool();
    ~ThreadPool();

    std::vector<std::jthread> workers_;
    std::queue<Task> tasks_;
    std::mutex queueMutex_;
    std::condition_variable condition_;
};

}  // namespace nn
