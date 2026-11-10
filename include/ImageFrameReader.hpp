// ImageFrameReader.hpp
#pragma once

#include "FrameReader.hpp"
#include "ProjConfig.hpp"

#include <string>

class ImageFrameReader final : public FrameReader {
private:
    std::string image_path_;

    bool isOpened_ = false;

    bool isUsed_ = false;
    
public:
    ImageFrameReader(const ProjConfig &cfg);

    bool open() override;

    bool read(cv::Mat &frame) override;

    void release() override;

    bool isOpened() const override;
};
