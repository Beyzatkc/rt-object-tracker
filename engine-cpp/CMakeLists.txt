cmake_minimum_required(VERSION 3.20)
project(engine_cpp)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)


find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})

add_executable(engine_cpp
        src/main.cpp
        include/types.hpp
        include/video_source.hpp
        src/video_source.cpp
        include/metrics_logger.hpp
        include/adaptive_preprocessor.hpp
        src/adaptive_preprocessor.cpp
        include/detector.hpp
        include/onnx_detector.hpp
        src/onnx_detector.cpp
        include/kalman_box_tracker.hpp
        src/kalman_box_tracker.cpp
        include/byte_tracker.hpp
        src/byte_tracker.cpp
        include/pid_controller.hpp
        src/pid_controller.cpp
        include/target_locker.hpp
        src/target_locker.cpp
)
target_include_directories(engine_cpp PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(engine_cpp ${OpenCV_LIBS})