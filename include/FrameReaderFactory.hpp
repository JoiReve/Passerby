// FrameReaderFactory.hpp
#pragma once

#include "FrameReader.hpp"
#include "ProjConfig.hpp"

#include <memory>
#include <string>

enum class SourceType {
    Image,
    Video,
    Unknown
};

SourceType detectSourceType(const std::string &path);

// 用基类指针，运行时多态
std::unique_ptr<FrameReader> createFrameReader(const ProjConfig &cfg);
