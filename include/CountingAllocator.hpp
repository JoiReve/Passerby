// CountingAllocator.hpp
#ifndef COUNTING_ALLOCATOR_HPP
#define COUNTING_ALLOCATOR_HPP

#include <opencv2/core.hpp>
#include <atomic>
#include <cstddef>
#include <cassert>
#include <cstdio>
#include <map>
#include <mutex>
#include <vector>

class CountingAllocator : public cv::MatAllocator {
private:
    // 直方图的一个桶
    struct Bucket {
        std::size_t count = 0;  // shape 出现的次数
        std::size_t bytes = 0;  // shape 累积的字节数
    };

    // 直方图的键
    struct Key {
        int type;               // 类型
        std::vector<int> sizes; // dims
        bool operator<(const Key& k) const {
            if(type != k.type) {
                return type < k.type;
            }
            return sizes < k.sizes;
        }
    };

    // 分配器
    cv::MatAllocator* base_;
    mutable std::atomic<std::size_t> bytes_{0};
    mutable std::atomic<std::size_t> calls_{0};

    // 互斥锁
    mutable std::mutex mu_;
    mutable std::map<Key, Bucket> hist_;

public:
    explicit CountingAllocator(cv::MatAllocator* base) : base_(base) {
        assert(base_ && "base allocator must not be null");
    }
    
    // 计数点
    cv::UMatData* allocate(int dims, const int* sizes, int type,
                               void* data, size_t* step,
                               cv::AccessFlag flags, cv::UMatUsageFlags usageFlags) const override;

    // 转发分配路径
    bool allocate(cv::UMatData* data, cv::AccessFlag accessflags, cv::UMatUsageFlags usageFlags) const override;

    // 转发释放路径
    void deallocate(cv::UMatData* data) const override;

    // 查询或者控制内存池
    cv::BufferPoolController* getBufferPoolController(const char* id = nullptr) const override;

    void reset();

    std::size_t calls() const;

    std::size_t bytes() const;

    void dumpHist(const char* tag) const;
};

#endif // COUNTING_ALLOCATOR_HPP