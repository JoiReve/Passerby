cmake_minimum_required(VERSION 3.25)
project(Passerby VERSION 0.2.4 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 未显式指定构建类型时默认 Release，避免无意间产出无优化构建
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS
            Debug Release RelWithDebInfo MinSizeRel)
endif()

# 只支持 OpenCV 5.x
find_package(OpenCV 5 REQUIRED)

message(STATUS "OpenCV_VERSION: ${OpenCV_VERSION}")
message(STATUS "OpenCV_DIR: ${OpenCV_DIR}")
message(STATUS "OpenCV_INCLUDE_DIRS: ${OpenCV_INCLUDE_DIRS}")

# 定义一个可执行目标，名字是 passerby，由下列文件编译而成
add_executable(passerby
        src/main.cpp
        src/OpenCvDnnDetector.cpp
        src/ImageFrameReader.cpp
        src/VideoFrameReader.cpp
        src/FrameReaderFactory.cpp
        src/StageTimeTracker.cpp
        src/CountingAllocator.cpp
)

# 给指定 target 添加头文件搜索路径
target_include_directories(passerby PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${OpenCV_INCLUDE_DIRS}
)

# 把库链接进可执行文件
target_link_libraries(passerby PRIVATE
        ${OpenCV_LIBS}
)

# 兜底（仅在确认 OpenCV 未正确传递 FFmpeg 依赖时取消注释）：
# 共享版 OpenCV 的 libopencv_videoio.so 已声明 FFmpeg 依赖，正常构建不需要；
# 直接链接会降低可移植性，且系统缺少 FFmpeg 开发库时仍会失败。
# target_link_libraries(passerby PRIVATE ${OpenCV_LIBS} avcodec avformat avutil swscale)

target_compile_definitions(passerby PRIVATE
        PROJECT_VERSION="${PROJECT_VERSION}"
)

# 冒烟测试
# 用于验证：验证 OpenCV DNN 能加载 ONNX 并前向
add_executable(smoke_dnn scripts/smoke_dnn.cpp)

target_include_directories(smoke_dnn PRIVATE
        ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(smoke_dnn PRIVATE
        ${OpenCV_LIBS}
)

# golden 回归校验：重跑冻结输入并与 tests/golden/VideoSample_auto.csv 比对 sha256
include(CTest)
if(BUILD_TESTING)
    add_test(NAME golden_videosample
            COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_golden.sh"
                    $<TARGET_FILE:passerby>
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(golden_videosample PROPERTIES TIMEOUT 180)
endif()
