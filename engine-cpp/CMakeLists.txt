cmake_minimum_required(VERSION 3.20)
project(engine_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)

# ONNX Runtime kurulu olduğu dizine göre gerekirse -DONNXRUNTIME_ROOT=/yol/onnxruntime ver
set(ONNXRUNTIME_ROOT "" CACHE PATH "ONNX Runtime kok dizini")

find_path(ONNXRUNTIME_INCLUDE_DIR
        NAMES onnxruntime_cxx_api.h
        HINTS ${ONNXRUNTIME_ROOT}/include
        PATHS /usr/local/include /opt/onnxruntime/include /usr/include
)

find_library(ONNXRUNTIME_LIB
        NAMES onnxruntime
        HINTS ${ONNXRUNTIME_ROOT}/lib
        PATHS /usr/local/lib /opt/onnxruntime/lib /usr/lib/x86_64-linux-gnu
)

if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIB)
    message(FATAL_ERROR "ONNX Runtime bulunamadi. -DONNXRUNTIME_ROOT=... parametresi ile yolunu belirtin.")
endif()

add_executable(engine_cpp
        src/main.cpp
        include/types.hpp
        include/video_source.hpp
        src/video_source.cpp
)
target_include_directories(engine_cpp PRIVATE
        include
        ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(engine_cpp PRIVATE ${OpenCV_LIBS})

add_executable(onnx_smoke_test
        src/onnx_smoke_test.cpp
)
target_include_directories(onnx_smoke_test PRIVATE
        include
        ${OpenCV_INCLUDE_DIRS}
        ${ONNXRUNTIME_INCLUDE_DIR}
)
target_link_libraries(onnx_smoke_test PRIVATE
        ${OpenCV_LIBS}
        ${ONNXRUNTIME_LIB}
)