#include "nn/Core/ThreadPool.hpp"

namespace nn {

ThreadPool& ThreadPool::instance() {
    static ThreadPool pool;
    return pool;
}

ThreadPool::ThreadPool() {
    unsigned int numThreads = std::thread::hardware_concurrency();
    if (numThreads == 0) numThreads = 8;  // Default for M1 if undefined

    // One worker fewer than the hardware allows: parallelForBlocked() runs a
    // chunk on the calling thread too, so workers_ + caller == hardware width.
    // Oversubscribing costs context switches for no extra throughput.
    if (numThreads > 1) numThreads -= 1;

    for (unsigned int i = 0; i < numThreads; ++i) {
        workers_.emplace_back([this](std::stop_token stoken) {
            while (!stoken.stop_requested()) {
                Task task;
                {
                    std::unique_lock<std::mutex> lock(queueMutex_);
                    condition_.wait(lock, [this, &stoken]() {
                        return !tasks_.empty() || stoken.stop_requested();
                    });
                    if (stoken.stop_requested() && tasks_.empty()) return;

                    task = tasks_.front();
                    tasks_.pop();
                }

                task.invoke(task.ctx, task.begin, task.end);

                // fetch_sub returns the value BEFORE the subtraction, so 1 means
                // this was the last outstanding chunk. Take the barrier mutex
                // before notifying so the waiter cannot miss the wakeup between
                // testing its predicate and sleeping.
                if (task.barrier->remaining.fetch_sub(1, std::memory_order_release) == 1) {
                    std::lock_guard<std::mutex> guard(task.barrier->mtx);
                    task.barrier->cv.notify_one();
                }
            }
        });
    }
}

ThreadPool::~ThreadPool() {
    // std::jthread requests stop and joins on destruction, but the workers are
    // asleep on the condition variable and must be woken to observe the token.
    for (auto& worker : workers_) {
        worker.request_stop();
    }
    condition_.notify_all();
}

}  // namespace nn
