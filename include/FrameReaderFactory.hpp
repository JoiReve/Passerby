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

std::unique_ptr<FrameReader> createFrameReader(const ProjConfig &cfg);
