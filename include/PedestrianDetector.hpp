// PedestrianDetector.hpp
#ifndef PEDESTRIAN_DETECTOR_HPP
#define PEDESTRIAN_DETECTOR_HPP

#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <string>
#include <vector>
#include <stdexcept>
#include "ProjConfig.hpp"

// 推理链路中的“不可恢复”错误：输出形状/类型不符合预期、类别越界等。
class InferenceError : public std::runtime_error {
public:
    explicit InferenceError(const std::string &what)
        : std::runtime_error(what) {}
};

// 缩放的相关信息
struct LetterBoxInfo {
    float scale;
    int pad_w;
    int pad_h;
};

// 输出内容
struct Detection {
    cv::Rect box;
    float confidence;
    int class_id;
};

class PedestrianDetector {
private:
    cv::dnn::Net net_;

    const ProjConfig cfg_;

    cv::Mat blob_;
    std::vector<cv::Mat> outs_;
    std::vector<std::string> outNames_;

    cv::Mat resized_;
    cv::Mat letterbox_img_;

    // 缓存成员
    LetterBoxInfo lb_info_{};
    cv::Size lb_resized_size_{};
    cv::Size lb_source_size_{};
    bool lb_cached_ = false;

public:
    PedestrianDetector(const ProjConfig &cfg);

    std::vector<Detection> detect(const cv::Mat &image);

private:
    // 预处理
    cv::Mat preprocess(const cv::Mat &image, LetterBoxInfo &lb_info);

    // 经过预处理之后，会 return blob
    // blob 是图像经过预处理后，转成网络能使用的多维数组

    // 后处理
    std::vector<Detection> postprocess(const cv::Mat &output, const LetterBoxInfo &lb_info,
                                       const cv::Size &original_size) const;
};

#endif // PEDESTRIAN_DETECTOR_HPP
