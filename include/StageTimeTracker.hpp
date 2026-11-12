// StageTimeTracker.hpp
#pragma once

#include <unordered_map>
#include <mutex>
#include <string>
#include <chrono>
#include <vector>
#include <utility>

struct Statistics {
    double total_ms = 0.0;
    std::size_t cnt = 0;
};

// StageTimeTracker Class ———— 收集 ScopedTimer 上报的耗时，最后汇总打印成报告
class StageTimeTracker{
private:
    StageTimeTracker() = default;

    std::unordered_map<std::string, Statistics> stats_;

    std::mutex mutex_; // 互斥锁

public:
    static StageTimeTracker& getInstance();

    void addTime(const std::string& name, double ms);

    void printReport();
};

// ScopedTimer Class ———— 自动计时
class ScopedTimer {
private:
    std::string name_;

    std::chrono::time_point<std::chrono::steady_clock> start_;
    
public:
    explicit ScopedTimer(const std::string& name);

    ~ScopedTimer();

    // 拷贝构造、移动构造全部禁止
    ScopedTimer(const ScopedTimer&) = delete;

    ScopedTimer& operator=(const ScopedTimer&) = delete;

    ScopedTimer(ScopedTimer&&) = delete;

    ScopedTimer& operator=(ScopedTimer&&) = delete;
};

// 创建一个用于计时的对象
#define STAGE_TIME_TRACKER_CONCAT_INNER(a, b) a##b
#define STAGE_TIME_TRACKER_CONCAT(a, b) STAGE_TIME_TRACKER_CONCAT_INNER(a, b)
#define STAGE_TIME_TRACKER_SCOPE(name) ScopedTimer STAGE_TIME_TRACKER_CONCAT(_timer_, __LINE__)(name)
