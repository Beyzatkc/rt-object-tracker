#include <iostream>
#include <chrono>
#include <opencv2/opencv.hpp>

#include "adaptive_preprocessor.hpp"
#include "metrics_logger.hpp"
#include "video_source.hpp"

int main() {
    tracker::VideoSource source(0);
    if (!source.isOpened() ){
        std::cerr << "[HATA] Goruntu kaynagi acilamadi!" << std::endl;
        return -1;
    }
    tracker::AdaptivePreprocessor preprocessor;
    tracker::MetricsLogger logger("adaptive_preproc_metrics.csv");
    cv::Mat frame;
    int frame_id = 0;

    auto prev_time = std::chrono::steady_clock::now();

    while (source.readFrame(frame)) {
        auto frame_start = std::chrono::steady_clock::now();

        tracker::FrameMetrics metrics;
        metrics.frame_id = ++frame_id;

        //Adaptif ön işleme kapısı
        tracker::SceneStats stats;
        tracker::EnhancementFlags flags;

        auto pre_start = std::chrono::steady_clock::now();
        metrics.gating_triggered = preprocessor.process(frame, stats, flags);
        auto pre_end = std::chrono::steady_clock::now();
        metrics.preprocess_ms = std::chrono::duration<double, std::milli>(pre_end - pre_start).count();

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
            << "FPS: " << metrics.fps
            << " | Pre: " << metrics.preprocess_ms << " ms"
            << " | B:" << stats.brightness
            << " C:" << stats.contrast
            << " Blur:" << stats.blur_score;

        std::string active_modes = "GATING: OFF";
        cv::Scalar gate_color(0, 255, 0); // Yeşil

        if (metrics.gating_triggered) {
            active_modes = "GATING: ON [";
            if (flags.gamma_applied)   active_modes += " GAMMA ";
            if (flags.clahe_applied)   active_modes += " CLAHE ";
            if (flags.sharpen_applied) active_modes += " SHARP ";
            active_modes += "]";
            gate_color = cv::Scalar(0, 165, 255); // Turuncu
        }

        cv::putText(frame, oss.str(), cv::Point(15, 30),
                    cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 255, 0), 2);
        cv::putText(frame, active_modes, cv::Point(15, 60),
                    cv::FONT_HERSHEY_SIMPLEX, 0.60, gate_color, 2);

        cv::imshow("RT Object Tracker [Adaptive Gating v0.2]", frame);

        if (cv::waitKey(1) == 'q') {
            break;
        }
    }
    cv::destroyAllWindows();
    std::cout << "Toplam " << frame_id << " kare islendi ve baseline_metrics.csv kaydedildi." << std::endl;
    return 0;
}
