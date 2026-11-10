// CountingAllocator.cpp
#include "CountingAllocator.hpp"

#include <cstdio>

cv::UMatData* CountingAllocator::allocate(int dims, const int* sizes, int type,
                               void* data, size_t* step,
                               cv::AccessFlag flags, cv::UMatUsageFlags usageFlags) const {
    // 多态
    cv::UMatData* result = base_->allocate(dims, sizes, type, data, step, flags, usageFlags);
    if(result != nullptr && data == nullptr) {
        bytes_.fetch_add(result->size, std::memory_order_relaxed);
        // 每帧里分配的次数
        calls_.fetch_add(1, std::memory_order_relaxed);

        std::lock_guard<std::mutex> lk(mu_);
        Key k{type, std::vector<int>(sizes, sizes + dims)};
        auto& h = hist_[k];
        h.bytes += result->size;
        h.count += 1;
    }

    return result;
}

bool CountingAllocator::allocate(cv::UMatData* data, cv::AccessFlag accessflags, cv::UMatUsageFlags usageFlags) const {
    return base_->allocate(data, accessflags, usageFlags);
}

void CountingAllocator::deallocate(cv::UMatData* data) const {
    base_->deallocate(data);
}

cv::BufferPoolController* CountingAllocator::getBufferPoolController(const char* id) const {
    return base_->getBufferPoolController(id);
}

void CountingAllocator::reset() {
    calls_.store(0, std::memory_order_relaxed);
    bytes_.store(0, std::memory_order_relaxed);

    std::lock_guard<std::mutex> lk(mu_);
    hist_.clear();
}

std::size_t CountingAllocator::calls() const {
    return calls_.load(std::memory_order_relaxed);
}

std::size_t CountingAllocator::bytes() const {
    return bytes_.load(std::memory_order_relaxed);
}

void CountingAllocator::dumpHist(const char* tag) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::fprintf(stderr, "[Alloc %s hist]\n", tag);
    for(const auto& h : hist_) {
        std::fprintf(stderr, "  type=%2d dims=", h.first.type);
        for(int s : h.first.sizes) {
            std::fprintf(stderr, "%dx", s);
        }
        std::fprintf(stderr, "  x%zu  %.2f MiB\n", h.second.count, h.second.bytes / 1048576.0);
    }
}