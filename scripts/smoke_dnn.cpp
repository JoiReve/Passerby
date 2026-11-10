// smoke_dnn.cpp
#include <opencv2/opencv.hpp>
#include <cstdio>

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <model.onnx>\n", argv[0]);
        return 2;
    }

    std::printf("OpenCV %s\n", CV_VERSION);

    cv::dnn::Net net;
    try {
        net = cv::dnn::readNetFromONNX(argv[1]);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "readNetFromONNX throw exception: %s\n", e.what());
        return 1;
    }
    if (net.empty()) {
        std::fprintf(stderr, "the net is empty after the model loads: %s\n", argv[1]);
        return 1;
    }

    // 用一张纯灰图跑通链路，不需要真实画面
    const cv::Mat dummy(640, 640, CV_8UC3, cv::Scalar(114, 114, 114));
    const cv::Mat blob = cv::dnn::blobFromImage(dummy, 1.0 / 255, cv::Size(),
                                                cv::Scalar(), true, false);

    cv::Mat out;
    try {
        net.setInput(blob);
        out = net.forward();
    } catch (const std::exception &e) {
        std::fprintf(stderr, "forward reasoning threw an exception: %s\n", e.what());
        return 1;
    }

    std::printf("output: dims=%d shape=", out.dims);
    for (int i = 0; i < out.dims; ++i) {
        std::printf("%d%s", out.size[i], (i + 1 < out.dims) ? "x" : "\n");
    }

    if (out.dims != 3 || out.size[0] != 1 || out.size[1] != 84 || out.size[2] != 8400) {
        std::fprintf(stderr, "the output shape isn't what YOLOv8n expects: [1, 84, 8400]"
                             "—— the post-processing decoding might fail because of this\n");
        return 1;
    }

    std::printf("SMOKING PASS\n");
    return 0;
}
