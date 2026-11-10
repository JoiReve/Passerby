// VideoFrameReader.hpp
#pragma once

#include "FrameReader.hpp"
#include "ProjConfig.hpp"

#include <opencv2/videoio.hpp>
#include <string>

class VideoFrameReader : public FrameReader {
private:
    cv::VideoCapture cap_;

    std::string video_path_;

    bool isOpened_ = false;

public:
    VideoFrameReader(const ProjConfig &cfg);

    bool open() override;

    bool read(cv::Mat &frame) override;

    void release() override;

    bool isOpened() const override;
};
