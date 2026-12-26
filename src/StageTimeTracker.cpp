// StageTimeTracker.cpp
#include "StageTimeTracker.hpp"

#include <cstdio>
#include <vector>

// StageTimeTracker Class
// 单例模式（懒汉式）
StageTimeTracker& StageTimeTracker::getInstance() {
    static StageTimeTracker instance;
    return instance;
}

void StageTimeTracker::addTime(const std::string& name, double ms) {
    // 未加锁区域
    std::lock_guard<std::mutex> lg(mutex_);
    // 受保护区域
    auto& s = stats_[name];
    s.cnt++;
    s.total_ms += ms;
}

void StageTimeTracker::printReport() {
    std::lock_guard<std::mutex> lg(mutex_);
    if(stats_.empty()) {
        return;
    }

    // 总时间
    double e2e_total_ms = 0.0;
    auto e2eIt = stats_.find("EndToEnd");
    if(e2eIt != stats_.end()) {
        e2e_total_ms = e2eIt->second.total_ms;
    }

    printf("\nPerformance Metrics Report\n");
    printf("%-20s%-12s%-12s%s\n", "Stage", "Total(ms)", "Avg(ms)", "Ratio(%)");

    std::vector<std::string> printOrder = {
        "EndToEnd", 
        "Read", 
        "InferChain", 
        "Preprocess", 
        "Reason", 
        "Postprocess",
        "Draw", 
        "DisplayNWait"
    };
    
    for (const auto& po : printOrder) {
        auto it = stats_.find(po);

        if (it == stats_.end()) {
            continue;
        }

        const auto& s = it->second;
        double avg_ms = s.total_ms / s.cnt;
        double percent = (e2e_total_ms > 0) ? (s.total_ms / e2e_total_ms * 100.0) : 0.0;
        std::string display_name = po;
        
        if(po == "Read" || po == "InferChain" || po == "Draw" || po == "DisplayNWait") {
            display_name = "  " + po;
        } else if(po == "Preprocess" || po == "Reason" || po == "Postprocess") {
            display_name = "    " + po;
        }
        printf("%-20s%-12.2f%-12.2f%.2f%%\n", display_name.c_str(), s.total_ms, avg_ms, percent);
    }
    
    printf("EndToEnd Total(ms): %.2f\n", e2e_total_ms);
    stats_.clear();
}

// ScopedTimer Class
ScopedTimer::ScopedTimer(const std::string& name)
    : name_(name), start_(std::chrono::steady_clock::now()) {  }

// 利用 RAII 机制，可以达到结束计时即上报的效果
ScopedTimer::~ScopedTimer() {
    auto end = std::chrono::steady_clock::now();
    // 时间差
    std::chrono::duration<double, std::milli> diff = end - start_;
    StageTimeTracker::getInstance().addTime(name_, diff.count());
}
