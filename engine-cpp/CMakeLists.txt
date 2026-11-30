cmake_minimum_required(VERSION 3.20)
project(engine_cpp)

set(CMAKE_CXX_STANDARD 17)

find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})

add_executable(engine_cpp src/main.cpp
        include/types.hpp
        include/video_source.hpp
        src/video_source.cpp
)

target_link_libraries(engine_cpp ${OpenCV_LIBS})