// PedestrianDetector.cpp
#include "PedestrianDetector.hpp"
#include "StageTimeTracker.hpp"
#include "DnnEngine.hpp"

#include <opencv2/core/utils/logger.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <iostream>

namespace {

cv::dnn::EngineType toCVEngine(DnnEngine e) {
    switch (e) {
        case DnnEngine::Auto:
            return cv::dnn::ENGINE_AUTO;
        case DnnEngine::New:
            return cv::dnn::ENGINE_NEW;
        case DnnEngine::Classic:
            return cv::dnn::ENGINE_CLASSIC;
        case DnnEngine::Ort:
            return cv::dnn::ENGINE_ORT;
    }
    return cv::dnn::ENGINE_AUTO;
}

struct EngineSelection{
    DnnEngine requested;        // 原本想要调用的引擎
    DnnEngine effective;        // 最终真正调用的引擎
    bool env_forced = false;    // 是否是环境变量强制修改的
    bool conflict = false;      // 环境变量和调用方请求是否矛盾
    std::string env_value;      // 原始环境变量
};

EngineSelection resolveEngine(DnnEngine requested) {
    EngineSelection es{requested, requested};

    const char* raw = std::getenv("OPENCV_FORCE_DNN_ENGINE");
    if(raw == nullptr || *raw == '\0') {
        return es;
    }

    es.env_value = raw;

    if(raw[0] < '1' || raw[0] > '4' || raw[1] != '\0') {
        throw std::invalid_argument(
            std::string("OPENCV_FORCE_DNN_ENGINE must be 1..4, got: ") + raw
        );
    }

    int id = raw[0] - '0';

    if(id == 3) {
        return es;
    }

    es.env_forced = true;
    switch (id) {
        case 1:
            es.effective = DnnEngine::Classic;
            break;
        case 2:
            es.effective = DnnEngine::New;
            break;
        case 4:
            es.effective = DnnEngine::Ort;
            break;
    }

    es.conflict = (requested != DnnEngine::Auto && es.effective != requested);

    return es;
}

void printEngineFingerprint(const EngineSelection& es, const cv::dnn::Net& net) {
    const std::string info = cv::getBuildInformation();

    auto findLine = [&](const char* key) -> std::string {
        const size_t p = info.find(key);
        if(p == std::string::npos) {
            return "not listed";
        }
        const size_t e = info.find('\n', p);
        return info.substr(p, e == std::string::npos ? std::string::npos : e - p);
    };

  #ifdef NDEBUG
      const char* build = "Release";
  #else
      const char* build = "Debug";
  #endif

    /**打印引擎指纹
     * requested        命令行请求的引擎
     * evn              环境变量 OPECV_FORCE_DNN_ENGINE 的值
     * effective        程序认为最终使用的引擎
     * layers           网络层数，可以用来区分引擎（classic 181，new / auto 164）
     * ort / cuda       当前构建是否带有这些能力
     */
    std::cout << "[Engine]\n"
          << "  OpenCV    = " << cv::getVersionString() << '\n'
          << "  build     = " << build << '\n'
          << "  requested = " << toStr(es.requested) << '\n'
          << "  env       = " << (es.env_value.empty() ? "unset" : es.env_value) << '\n'
          << "  effective = " << toStr(es.effective)
                               << " (id=" << static_cast<int>(toCVEngine(es.effective)) << ")" << '\n'
          << "  layers    = " << net.getLayerNames().size() << '\n'
          << "  ort       = " << findLine("ONNX Runtime:") << '\n'
          << "  cuda      = " << findLine("CUDA") << '\n';
}

} // namespace

PedestrianDetector::PedestrianDetector(const ProjConfig &cfg)
    : cfg_(cfg) {
    const EngineSelection es = resolveEngine(cfg_.dnn_engine);
    if(es.conflict) {
        CV_LOG_WARNING(nullptr,
        "OPENCV_FORCE_DNN_ENGINE forces " << toStr(es.effective)
        << ", overriding --engine=" << toStr(es.requested));
    }
    // 选择 Classic 模型
    // 加载 ONNX 模型
    net_ = cv::dnn::readNetFromONNX(cfg_.model_path, toCVEngine(es.effective));

    printEngineFingerprint(es, net_);

    outNames_ = net_.getUnconnectedOutLayersNames();

    // Classic
    if (es.effective == DnnEngine::Classic) {
        // 设置推理后端
        net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        // 设置计算设备
        net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    }
}

// 预处理
cv::Mat PedestrianDetector::preprocess(const cv::Mat &image, LetterBoxInfo &lb_info) {
    if (image.empty()) {
        throw std::invalid_argument("The input image can't be empty!");
    }

    if (image.channels() != 3) {
        throw std::invalid_argument("PREPROCESS requires 3-channel input.");
    }

    if(!lb_cached_|| image.size() != lb_source_size_) {
        // 放缩预处理
        float scale_w = static_cast<float>(cfg_.input_width) / image.cols;
        float scale_h = static_cast<float>(cfg_.input_height) / image.rows;
        lb_info_.scale = std::min(scale_h, scale_w);
        int new_w = static_cast<int>(std::round(image.cols * lb_info_.scale));
        int new_h = static_cast<int>(std::round(image.rows * lb_info_.scale));
        new_w = std::max(new_w, 1);
        new_h = std::max(new_h, 1);
        lb_info_.pad_w = (cfg_.input_width - new_w) / 2;
        lb_info_.pad_h = (cfg_.input_height - new_h) / 2;

        lb_resized_size_ = cv::Size(new_w, new_h);
        lb_source_size_ = image.size();
        lb_cached_ = true;

        // 填充
        letterbox_img_.create(cfg_.input_height, cfg_.input_width, CV_8UC3);
        letterbox_img_.setTo(cv::Scalar(114, 114, 114));
    }

    // 放缩
    cv::resize(image, resized_, lb_resized_size_);

    cv::Mat roi = letterbox_img_(cv::Rect(lb_info_.pad_w, lb_info_.pad_h, lb_resized_size_.width, lb_resized_size_.height));
    resized_.copyTo(roi);

    lb_info = lb_info_;

    return letterbox_img_;
}

// 后处理
std::vector<Detection> PedestrianDetector::postprocess(const cv::Mat &output, const LetterBoxInfo &lb_info,
                                                       const cv::Size &original_size) const {
    if (output.empty()) {
        throw InferenceError("DNN output is empty");
    }
    if (output.dims != 3 || output.size[0] != 1) {
        throw InferenceError("Expected YOLOv8 output [1, 4+num_classes, num_candidates], got dims="
                             + std::to_string(output.dims));
    }
    if (output.type() != CV_32FC1) {
        throw InferenceError("Expected CV_32FC1 output, got type="
                             + std::to_string(output.type()));
    }
    if (!output.isContinuous()) {
        throw InferenceError("DNN output must be continuous");
    }
    if (output.size[1] < 5) {
        throw InferenceError("YOLOv8 output must have at least 5 channels, got "
                             + std::to_string(output.size[1]));
    }
    if (output.size[2] <= 0) {
        throw InferenceError("YOLOv8 output must have at least one candidate, got "
                             + std::to_string(output.size[2]));
    }

    const int kOutDim = output.size[1];
    const int kNumAnchors = output.size[2];
    const int num_classes = kOutDim - 4;
    if (cfg_.person_class_id < 0 || cfg_.person_class_id >= num_classes) {
        throw InferenceError("person_class_id=" + std::to_string(cfg_.person_class_id)
                             + " out of range [0, " + std::to_string(num_classes - 1) + "]");
    }
    const int person_row = 4 + cfg_.person_class_id;

    const float *data = output.ptr<float>(0);

    // 计算框的位置、类型、置信度
    std::vector<cv::Rect> boxes;
    std::vector<float> confidences;
    boxes.reserve(64);
    confidences.reserve(64);
    for (int i = 0; i < kNumAnchors; ++i) {
        const float person_score = data[person_row * kNumAnchors + i];
        if (person_score < cfg_.conf_threshold) {
            continue;
        }
        bool is_person_max = true;
        for (int c = 0; c < num_classes; ++c) {
            if (c == cfg_.person_class_id) {
                continue;
            }
            const float s = data[(4 + c) * kNumAnchors + i];
            if (s > person_score || (s == person_score && c < cfg_.person_class_id)) {
                is_person_max = false;
                break;
            }
        }
        if (!is_person_max) {
            continue;
        }
        const float cx = data[0 * kNumAnchors + i];
        const float cy = data[1 * kNumAnchors + i];
        const float w  = data[2 * kNumAnchors + i];
        const float h  = data[3 * kNumAnchors + i];

        // 等比例还原检测框
        const float orig_cx = (cx - lb_info.pad_w) / lb_info.scale;
        const float orig_cy = (cy - lb_info.pad_h) / lb_info.scale;
        const float orig_w  = w / lb_info.scale;
        const float orig_h  = h / lb_info.scale;
        const int left   = std::max(0, static_cast<int>(orig_cx - orig_w / 2.0f));
        const int top    = std::max(0, static_cast<int>(orig_cy - orig_h / 2.0f));
        const int right  = std::min(original_size.width,  static_cast<int>(orig_cx + orig_w / 2.0f));
        const int bottom = std::min(original_size.height, static_cast<int>(orig_cy + orig_h / 2.0f));

        if (right <= left || bottom <= top) {
            continue;
        }

        boxes.emplace_back(cv::Rect(left, top, right - left, bottom - top));
        confidences.emplace_back(person_score);
    }

    std::vector<Detection> detections;
    if (boxes.empty()) {
        return detections;
    }

    // NMS 去重
    std::vector<int> nms_indices;
    cv::dnn::NMSBoxes(boxes, confidences, cfg_.conf_threshold, cfg_.iou_threshold, nms_indices);
    for (int idx: nms_indices) {
        Detection det;
        det.box = boxes[idx];
        det.confidence = confidences[idx];
        det.class_id = cfg_.person_class_id;
        detections.emplace_back(det);
    }
    return detections;
}

// 接口
std::vector<Detection> PedestrianDetector::detect(const cv::Mat &image) {
    LetterBoxInfo lb_info;
    std::vector<Detection> result;

    {
        STAGE_TIME_TRACKER_SCOPE("Preprocess");
        // 预处理
        cv::Mat input_blob = preprocess(image, lb_info);

        // net_
        cv::dnn::blobFromImage(
            input_blob,
            blob_,
            1.0 / 255,
            cv::Size(),
            cv::Scalar(0, 0, 0),
            true,
            false
        );
    }

    {
        STAGE_TIME_TRACKER_SCOPE("Reason");
        // 前向推理
        net_.setInput(blob_);
        net_.forward(outs_, outNames_);
    }

    {
        STAGE_TIME_TRACKER_SCOPE("Postprocess");
        // 后处理
        result = postprocess(outs_[0], lb_info, image.size());
        return result;
    }
}
