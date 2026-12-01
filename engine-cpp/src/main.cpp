#include <iostream>
#include <chrono>
#include <opencv2/opencv.hpp>

#include "metrics_logger.hpp"
#include "video_source.hpp"

int main() {
    tracker::VideoSource source(0);
    if (!source.isOpened() ){
        std::cerr << "[HATA] Goruntu kaynagi acilamadi!" << std::endl;
        return -1;
    }
    tracker::MetricsLogger logger("baseline_metrics.csv");
    cv::Mat frame;
    int frame_id = 0;

    auto prev_time = std::chrono::steady_clock::now();

    while (source.readFrame(frame)) {
        auto frame_start = std::chrono::steady_clock::now();

        tracker::FrameMetrics metrics;
        metrics.frame_id = ++frame_id;

        //ilerde buraya eklenecekler
        //1.Adaptif Ön işleme metrics.preprocess_ms
        //2.TensorRT cıkarım metrics.inference_ms
        //3. Takip/Kalman/PID metrics.postprocess_ms

        auto now = std::chrono::steady_clock::now();
        metrics.total_ms = std::chrono::duration<double, std::milli>(now - prev_time).count();
        prev_time = now;
        metrics.fps = (metrics.total_ms > 0.0) ? (1000.0 / metrics.total_ms) : 0.0;
        logger.log(metrics);

        std::ostringstream oss;
        oss << std::fixed << std::setprecision(1)
            << "FPS: " << metrics.fps << " | Total: " << metrics.total_ms << " ms";

        cv::putText(frame, oss.str(), cv::Point(20, 35),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 0), 2);

        cv::imshow("RT Object Tracker [Baseline v0.1]", frame);

        if (cv::waitKey(1) == 'q') {
            break;
        }
    }
    cv::destroyAllWindows();
    std::cout << "Toplam " << frame_id << " kare islendi ve baseline_metrics.csv kaydedildi." << std::endl;
    return 0;
}
