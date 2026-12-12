#include <iostream>
#include <memory>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <opencv2/opencv.hpp>

#include "types.hpp"
#include "video_source.hpp"
#include "metrics_logger.hpp"
#include "adaptive_preprocessor.hpp"
#include "detector.hpp"
#include "onnx_detector.hpp"

int main(int argc, char** argv) {
    std::string model_path = (argc > 1) ? argv[1] : "../models/yolo11n.onnx";

    tracker::VideoSource source("../models/test_video.mp4");
    if (!source.isOpened()) {
        std::cerr << "[HATA] Goruntu kaynagi acilamadi!" << std::endl;
        return -1;
    }

    std::unique_ptr<tracker::IDetector> detector;
    try {
        tracker::DetectorConfig det_cfg;
        det_cfg.input_size = cv::Size(640, 640);
        det_cfg.conf_threshold = 0.25f;
        det_cfg.nms_iou_threshold = 0.45f;

        detector = std::make_unique<tracker::OnnxDetector>(model_path, det_cfg);
        std::cout << "[BILGI] Model basariyla yuklendi: " << model_path << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "[HATA] " << e.what() << std::endl;
        return -1;
    }

    tracker::AdaptivePreprocessor preprocessor;
    tracker::MetricsLogger logger("onnx_cpu_metrics.csv");

    cv::Mat frame;
    int frame_id = 0;
    auto prev_time = std::chrono::steady_clock::now();

    while (source.readFrame(frame)) {
        tracker::FrameMetrics metrics;
        metrics.frame_id = ++frame_id;

        // --- 1. Adaptif Ön İşleme ---
        tracker::SceneStats stats;
        tracker::EnhancementFlags flags;
        auto pre_start = std::chrono::steady_clock::now();
        metrics.gating_triggered = preprocessor.process(frame, stats, flags);
        auto pre_end = std::chrono::steady_clock::now();
        metrics.preprocess_ms = std::chrono::duration<double, std::milli>(pre_end - pre_start).count();

        // --- 2. Nesne Tespiti (Inference + NMS) ---
        auto inf_start = std::chrono::steady_clock::now();
        std::vector<tracker::Detection> detections = detector->detect(frame);
        auto inf_end = std::chrono::steady_clock::now();
        metrics.inference_ms = std::chrono::duration<double, std::milli>(inf_end - inf_start).count();

        // --- 3. Tespit Kutularını Çiz ---
        for (const auto& det : detections) {
            cv::rectangle(frame, det.bbox, cv::Scalar(255, 180, 0), 2);

            std::ostringstream label;
            label << "ID:" << det.class_id << " " << std::fixed << std::setprecision(2) << det.confidence;
            cv::Point text_pos(static_cast<int>(det.bbox.x), std::max(15, static_cast<int>(det.bbox.y) - 6));
            cv::putText(frame, label.str(), text_pos, cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 180, 0), 2);
        }

        // --- Toplam Süre ve FPS ---
        auto now = std::chrono::steady_clock::now();
        metrics.total_ms = std::chrono::duration<double, std::milli>(now - prev_time).count();
        prev_time = now;
        metrics.fps = (metrics.total_ms > 0.0) ? (1000.0 / metrics.total_ms) : 0.0;

        logger.log(metrics);

        // --- HUD Göstergesi ---
        std::ostringstream hud;
        hud << std::fixed << std::setprecision(1)
            << "FPS: " << metrics.fps
            << " | Pre: " << metrics.preprocess_ms << "ms"
            << " | Inf: " << metrics.inference_ms << "ms"
            << " | Det: " << detections.size();

        cv::putText(frame, hud.str(), cv::Point(15, 30),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);

        cv::imshow("RT Object Tracker [ONNX CPU v0.3]", frame);

        if (cv::waitKey(1) == 'q') {
            break;
        }
    }

    cv::destroyAllWindows();
    std::cout << "Toplam " << frame_id << " kare islendi ve onnx_cpu_metrics.csv kaydedildi." << std::endl;
    return 0;
}