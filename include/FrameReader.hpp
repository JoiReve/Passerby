// FrameReader.hpp
#pragma once

#include <opencv2/core.hpp>

class FrameReader {
public:
    virtual bool open() = 0;

    virtual bool read(cv::Mat &frame) = 0;

    virtual void release() = 0;

    virtual bool isOpened() const = 0;

    virtual ~FrameReader() = default;
};
