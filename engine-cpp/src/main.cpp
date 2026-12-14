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
#include "byte_tracker.hpp"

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
        det_cfg.conf_threshold = 0.15f; // <-- GÜNCELLENDİ (ByteTrack 2. aşama düşük güvenli kutular için)
        det_cfg.nms_iou_threshold = 0.45f;

        detector = std::make_unique<tracker::OnnxDetector>(model_path, det_cfg);
        std::cout << "[BILGI] Model basariyla yuklendi: " << model_path << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "[HATA] " << e.what() << std::endl;
        return -1;
    }

    tracker::AdaptivePreprocessor preprocessor;
    tracker::ByteTracker tracker; // <-- YENİ
    tracker::MetricsLogger logger("bytetrack_cpu_metrics.csv");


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

        // --- 3. Çoklu Nesne Takibi (ByteTrack + Kalman) --- <-- YENİ BLOK
        auto post_start = std::chrono::steady_clock::now();
        std::vector<tracker::Track> tracks = tracker.update(detections, frame.size());
        auto post_end = std::chrono::steady_clock::now();
        metrics.postprocess_ms = std::chrono::duration<double, std::milli>(post_end - post_start).count();

        // --- 4. Takip Kutularını ve Hız Vektörünü Çiz ---
        for (const auto& trk : tracks) {
            // Normal hedef yeşil, engelin arkasında (Kalman tahmini) turuncu
            cv::Scalar color = trk.is_occluded ? cv::Scalar(0, 165, 255) : cv::Scalar(0, 255, 0);
            cv::rectangle(frame, trk.bbox, color, 2);

            std::ostringstream label;
            label << "#" << trk.track_id << " C:" << trk.class_id;
            if (trk.is_occluded) label << " [PRED:" << trk.frames_since_update << "]";

            cv::Point text_pos(static_cast<int>(trk.bbox.x), std::max(15, static_cast<int>(trk.bbox.y) - 6));
            cv::putText(frame, label.str(), text_pos, cv::FONT_HERSHEY_SIMPLEX, 0.55, color, 2);

            // Hız vektörü oku (Kalman'ın tahmin ettiği gidiş yönü)
            cv::Point2f center(trk.bbox.x + trk.bbox.width * 0.5f, trk.bbox.y + trk.bbox.height * 0.5f);
            cv::Point2f tip = center + trk.velocity * 5.0f;
            cv::arrowedLine(frame, center, tip, cv::Scalar(255, 255, 0), 2);

        }

        // --- Toplam Süre ve FPS ---
        auto now = std::chrono::steady_clock::now();
        metrics.total_ms = std::chrono::duration<double, std::milli>(now - prev_time).count();
        prev_time = now;
        metrics.fps = (metrics.total_ms > 0.0) ? (1000.0 / metrics.total_ms) : 0.0;

        logger.log(metrics);

        // --- HUD Göstergesi --- <-- GÜNCELLENDİ (Post ve Trk eklendi)
        std::ostringstream hud;
        hud << std::fixed << std::setprecision(1)
            << "FPS: " << metrics.fps
            << " | Pre: " << metrics.preprocess_ms << "ms"
            << " | Inf: " << metrics.inference_ms << "ms"
            << " | Post: " << metrics.postprocess_ms << "ms"
            << " | Trk: " << tracks.size();

        cv::putText(frame, hud.str(), cv::Point(15, 30),
                    cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 255, 0), 2);

        cv::imshow("RT Object Tracker [ByteTrack + Kalman v0.4]", frame);

        if (cv::waitKey(1) == 'q') {
            break;
        }
    }

    cv::destroyAllWindows();
    std::cout << "Toplam " << frame_id << " kare islendi ve bytetrack_cpu_metrics.csv kaydedildi." << std::endl;
    return 0;
}