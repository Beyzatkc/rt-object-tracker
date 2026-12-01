#pragma once
#include <string>
#include <opencv2/videoio.hpp>
#include <opencv2/core/mat.hpp>

namespace tracker {
    class VideoSource {
        public:
            explicit VideoSource(int camera_index);
            explicit VideoSource(const std::string& video_path);
            ~VideoSource();

            VideoSource(const VideoSource&) = delete;
            VideoSource& operator=(const VideoSource&) = delete;

            bool isOpened() const;
            bool readFrame(cv::Mat& frame);
            cv::Size getFrameSize() const;

    private:
        cv::VideoCapture cap_;
    };

 }
