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
#include "target_locker.hpp"

struct MouseContext {
    tracker::TargetLocker* locker = nullptr;
    const std::vector<tracker::Track>* tracks = nullptr;
};

static void onMouse(int event, int x, int y, int, void* userdata) {
    auto* ctx = static_cast<MouseContext*>(userdata);
    if (!ctx || !ctx->locker || !ctx->tracks) return;

    if (event == cv::EVENT_LBUTTONDOWN) {
        ctx->locker->lockByPoint(cv::Point2f(static_cast<float>(x), static_cast<float>(y)), *ctx->tracks);
    } else if (event == cv::EVENT_RBUTTONDOWN) {
        ctx->locker->unlock();
    }
}

int main(int argc, char** argv) {
    std::string model_path = (argc > 1) ? argv[1] : "../models/yolo11n.onnx";
    const std::string window_name = "RT Object Tracker [Target Lock + PID v0.5]";

    tracker::VideoSource source("../models/test_video.mp4");
    if (!source.isOpened()) {
        std::cerr << "[HATA] Goruntu kaynagi acilamadi!" << std::endl;
        return -1;
    }

    std::unique_ptr<tracker::IDetector> detector;
    try {
        tracker::DetectorConfig det_cfg;
        det_cfg.input_size = cv::Size(640, 640);
        det_cfg.conf_threshold = 0.15f;
        det_cfg.nms_iou_threshold = 0.45f;

        detector = std::make_unique<tracker::OnnxDetector>(model_path, det_cfg);
        std::cout << "[BILGI] Model basariyla yuklendi: " << model_path << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "[HATA] " << e.what() << std::endl;
        return -1;
    }

    tracker::AdaptivePreprocessor preprocessor;
    tracker::ByteTracker tracker;
    tracker::TargetLocker locker;
    tracker::MetricsLogger logger("pid_lock_metrics.csv");

    std::ofstream pid_log("pid_debug.csv");
    pid_log << "frame_id,state,locked_id,err_x,err_y,yaw_cmd,pitch_cmd\n";


    std::vector<tracker::Track> tracks;
    MouseContext mouse_ctx{&locker, &tracks};

    cv::namedWindow(window_name, cv::WINDOW_NORMAL);
    cv::setMouseCallback(window_name, onMouse, &mouse_ctx);

    cv::Mat frame;
    int frame_id = 0;
    auto prev_time = std::chrono::steady_clock::now();

    while (source.readFrame(frame)) {
        tracker::FrameMetrics metrics;
        metrics.frame_id = ++frame_id;

        auto now_start = std::chrono::steady_clock::now();
        double dt_sec = std::chrono::duration<double>(now_start - prev_time).count();
        prev_time = now_start;
        if (dt_sec <= 0.0 || dt_sec > 0.5) dt_sec = 1.0 / 30.0;

        // --- 1. Adaptif Ön İşleme ---
        tracker::SceneStats stats;
        tracker::EnhancementFlags flags;
        auto pre_start = std::chrono::steady_clock::now();
        metrics.gating_triggered = preprocessor.process(frame, stats, flags);
        auto pre_end = std::chrono::steady_clock::now();
        metrics.preprocess_ms = std::chrono::duration<double, std::milli>(pre_end - pre_start).count();

        // --- 2. Nesne Tespiti ---
        auto inf_start = std::chrono::steady_clock::now();
        std::vector<tracker::Detection> detections = detector->detect(frame);
        auto inf_end = std::chrono::steady_clock::now();
        metrics.inference_ms = std::chrono::duration<double, std::milli>(inf_end - inf_start).count();

        // --- 3. Çoklu Nesne Takibi + Hedef Kilitleme + PID ---
        auto post_start = std::chrono::steady_clock::now();
        tracks = tracker.update(detections, frame.size());
        tracker::LockTelemetry lock_tel = locker.update(tracks, frame.size(), dt_sec);


        pid_log << frame_id << "," << static_cast<int>(lock_tel.state) << ","
        << lock_tel.locked_id << "," << lock_tel.error_norm.x << ","
        << lock_tel.error_norm.y << "," << lock_tel.yaw_cmd << ","
        << lock_tel.pitch_cmd << "\n";

        auto post_end = std::chrono::steady_clock::now();
        metrics.postprocess_ms = std::chrono::duration<double, std::milli>(post_end - post_start).count();

        // --- 4. Çizim: Merkez Nişangâhı (Crosshair) ---
        cv::Point center(frame.cols / 2, frame.rows / 2);
        cv::line(frame, cv::Point(center.x - 18, center.y), cv::Point(center.x + 18, center.y), cv::Scalar(200, 200, 200), 1);
        cv::line(frame, cv::Point(center.x, center.y - 18), cv::Point(center.x, center.y + 18), cv::Scalar(200, 200, 200), 1);
        cv::circle(frame, center, 24, cv::Scalar(200, 200, 200), 1);

        // --- 5. Çizim: Takip Kutuları ve Kilitli Hedef ---
        for (const auto& trk : tracks) {
            bool is_locked = (trk.track_id == lock_tel.locked_id);
            cv::Scalar color = is_locked ? cv::Scalar(0, 0, 255)
                                         : (trk.is_occluded ? cv::Scalar(0, 165, 255) : cv::Scalar(0, 255, 0));
            int thickness = is_locked ? 3 : 2;
            cv::rectangle(frame, trk.bbox, color, thickness);

            std::ostringstream label;
            label << (is_locked ? "[LOCK] #" : "#") << trk.track_id << " C:" << trk.class_id;
            if (trk.is_occluded) label << " [PRED]";

            cv::Point text_pos(static_cast<int>(trk.bbox.x), std::max(18, static_cast<int>(trk.bbox.y) - 6));
            cv::putText(frame, label.str(), text_pos, cv::FONT_HERSHEY_SIMPLEX, 0.55, color, 2);

            cv::Point2f trk_center(trk.bbox.x + trk.bbox.width * 0.5f, trk.bbox.y + trk.bbox.height * 0.5f);
            cv::arrowedLine(frame, trk_center, trk_center + trk.velocity * 4.0f, cv::Scalar(255, 255, 0), 2);

            // Kilitli hedefe hata vektörü çiz
            if (is_locked) {
                cv::arrowedLine(frame, center, trk_center, cv::Scalar(0, 0, 255), 2);
            }
        }

        // --- Toplam Süre ve FPS ---
        auto frame_end = std::chrono::steady_clock::now();
        metrics.total_ms = std::chrono::duration<double, std::milli>(frame_end - now_start).count();
        metrics.fps = (metrics.total_ms > 0.0) ? (1000.0 / metrics.total_ms) : 0.0;
        logger.log(metrics);

        // --- HUD Göstergesi ---
        std::ostringstream hud1;
        hud1 << std::fixed << std::setprecision(1)
             << "FPS: " << metrics.fps
             << " | Pre: " << metrics.preprocess_ms << "ms"
             << " | Inf: " << metrics.inference_ms << "ms"
             << " | Post: " << metrics.postprocess_ms << "ms";

        std::string state_str = (lock_tel.state == tracker::LockState::LOCKED) ? "LOCKED"
                              : (lock_tel.state == tracker::LockState::COASTING ? "COASTING" : "SEARCHING");
        std::ostringstream hud2;
        hud2 << std::fixed << std::setprecision(2)
             << "STATE: " << state_str
             << " | ID: #" << lock_tel.locked_id
             << " | YAW: " << std::showpos << lock_tel.yaw_cmd
             << " | PITCH: " << lock_tel.pitch_cmd;

        cv::putText(frame, hud1.str(), cv::Point(15, 30), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);
        cv::putText(frame, hud2.str(), cv::Point(15, 62), cv::FONT_HERSHEY_SIMPLEX, 0.65,
                    (lock_tel.state == tracker::LockState::LOCKED) ? cv::Scalar(0, 0, 255) : cv::Scalar(0, 200, 255), 2);

        cv::imshow(window_name, frame);

        int key = cv::waitKey(1);
        if (key == 'q') break;
        if (key == 'r') locker.unlock();
    }

    cv::destroyAllWindows();
    return 0;
}