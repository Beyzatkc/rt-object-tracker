#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>

namespace {

namespace fs = std::filesystem;

constexpr int INPUT_W = 640;
constexpr int INPUT_H = 640;
constexpr int NUM_ANCHORS = 8400;
constexpr int NUM_CLASSES = 2;

const char* CLASS_NAMES[NUM_CLASSES] = {"uav", "bird"};

struct LetterboxInfo {
    float scale = 1.0f;
    int pad_x = 0;
    int pad_y = 0;
};

struct Detection {
    int class_id;
    float confidence;
    cv::Rect box; // Orijinal kare koordinatlarında [x, y, w, h]
};

struct FrameLog {
    int frame_idx = 0;
    double decode_ms = 0.0;
    double preprocess_ms = 0.0;
    double inference_ms = 0.0;
    double postprocess_ms = 0.0;
    double total_ms = 0.0;
    int uav_count = 0;
    int bird_count = 0;
    float max_conf = 0.0f;
};

LetterboxInfo buildLetterboxTensor(const cv::Mat& bgr_input, std::vector<float>& nchw_out) {
    const int orig_w = bgr_input.cols;
    const int orig_h = bgr_input.rows;

    float scale = std::min(
        static_cast<float>(INPUT_W) / static_cast<float>(orig_w),
        static_cast<float>(INPUT_H) / static_cast<float>(orig_h)
    );
    int new_w = static_cast<int>(std::round(orig_w * scale));
    int new_h = static_cast<int>(std::round(orig_h * scale));

    int pad_w = INPUT_W - new_w;
    int pad_h = INPUT_H - new_h;
    int pad_left = pad_w / 2;
    int pad_top = pad_h / 2;
    int pad_right = pad_w - pad_left;
    int pad_bottom = pad_h - pad_top;

    cv::Mat resized, padded, rgb_u8, rgb_f32;
    cv::resize(bgr_input, resized, cv::Size(new_w, new_h), 0.0, 0.0, cv::INTER_LINEAR);
    cv::copyMakeBorder(
        resized, padded,
        pad_top, pad_bottom, pad_left, pad_right,
        cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114)
    );

    cv::cvtColor(padded, rgb_u8, cv::COLOR_BGR2RGB);
    rgb_u8.convertTo(rgb_f32, CV_32FC3, 1.0 / 255.0);

    std::vector<cv::Mat> channels(3);
    cv::split(rgb_f32, channels);

    const size_t plane_size = static_cast<size_t>(INPUT_W) * INPUT_H;
    nchw_out.resize(3 * plane_size);
    for (int c = 0; c < 3; ++c) {
        std::memcpy(
            nchw_out.data() + static_cast<size_t>(c) * plane_size,
            channels[c].ptr<float>(),
            plane_size * sizeof(float)
        );
    }

    return LetterboxInfo{scale, pad_left, pad_top};
}

std::vector<Detection> decodeAndNms(
    const float* out_data,
    const LetterboxInfo& lb,
    int orig_w,
    int orig_h,
    float conf_thresh,
    float nms_thresh
) {
    std::vector<cv::Rect2d> boxes;
    std::vector<float> scores;
    std::vector<int> class_ids;

    boxes.reserve(256);
    scores.reserve(256);
    class_ids.reserve(256);

    for (int i = 0; i < NUM_ANCHORS; ++i) {
        int best_cls = -1;
        float best_score = 0.0f;

        for (int c = 0; c < NUM_CLASSES; ++c) {
            float score = out_data[(4 + c) * NUM_ANCHORS + i];
            if (score > best_score) {
                best_score = score;
                best_cls = c;
            }
        }

        if (best_cls < 0 || best_score < conf_thresh) {
            continue;
        }

        float cx = out_data[0 * NUM_ANCHORS + i];
        float cy = out_data[1 * NUM_ANCHORS + i];
        float w  = out_data[2 * NUM_ANCHORS + i];
        float h  = out_data[3 * NUM_ANCHORS + i];

        double x1 = (static_cast<double>(cx - w * 0.5f) - lb.pad_x) / lb.scale;
        double y1 = (static_cast<double>(cy - h * 0.5f) - lb.pad_y) / lb.scale;
        double bw = static_cast<double>(w) / lb.scale;
        double bh = static_cast<double>(h) / lb.scale;

        x1 = std::clamp(x1, 0.0, static_cast<double>(orig_w - 1));
        y1 = std::clamp(y1, 0.0, static_cast<double>(orig_h - 1));
        bw = std::clamp(bw, 0.0, static_cast<double>(orig_w) - x1);
        bh = std::clamp(bh, 0.0, static_cast<double>(orig_h) - y1);

        boxes.emplace_back(x1, y1, bw, bh);
        scores.push_back(best_score);
        class_ids.push_back(best_cls);
    }

    std::vector<int> keep;
    cv::dnn::NMSBoxes(boxes, scores, conf_thresh, nms_thresh, keep);

    std::vector<Detection> results;
    results.reserve(keep.size());
    for (int idx : keep) {
        const auto& b = boxes[idx];
        results.push_back(Detection{
            class_ids[idx],
            scores[idx],
            cv::Rect(
                static_cast<int>(std::round(b.x)),
                static_cast<int>(std::round(b.y)),
                static_cast<int>(std::round(b.width)),
                static_cast<int>(std::round(b.height))
            )
        });
    }
    return results;
}

void drawOverlay(
    cv::Mat& frame,
    const std::vector<Detection>& dets,
    const FrameLog& log
) {
    for (const auto& d : dets) {
        // UAV: Yeşil, Bird: Turuncu
        cv::Scalar color = (d.class_id == 0) ? cv::Scalar(40, 220, 40) : cv::Scalar(0, 165, 255);
        cv::rectangle(frame, d.box, color, 2);

        std::string label = std::string(CLASS_NAMES[d.class_id]) + " " +
                            cv::format("%.2f", d.confidence);
        int base_line = 0;
        cv::Size txt_size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.55, 1, &base_line);
        int top = std::max(d.box.y, txt_size.height + 6);

        cv::rectangle(
            frame,
            cv::Point(d.box.x, top - txt_size.height - 6),
            cv::Point(d.box.x + txt_size.width + 4, top),
            color, cv::FILLED
        );
        cv::putText(
            frame, label,
            cv::Point(d.box.x + 2, top - 4),
            cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 0, 0), 1, cv::LINE_AA
        );
    }

    double fps = (log.total_ms > 0.0) ? (1000.0 / log.total_ms) : 0.0;
    std::string hud = cv::format(
        "Frame: %d | Inf: %.2f ms | Total: %.2f ms (%.1f FPS) | UAV: %d Bird: %d",
        log.frame_idx, log.inference_ms, log.total_ms, fps, log.uav_count, log.bird_count
    );
    cv::rectangle(frame, cv::Point(8, 8), cv::Point(760, 36), cv::Scalar(20, 20, 20), cv::FILLED);
    cv::putText(
        frame, hud,
        cv::Point(14, 28),
        cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(255, 255, 255), 1, cv::LINE_AA
    );
}

double percentile(std::vector<double> values, double p) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    size_t idx = static_cast<size_t>(std::ceil(p * static_cast<double>(values.size()))) - 1;
    idx = std::min(idx, values.size() - 1);
    return values[idx];
}

void saveLogs(
    const std::string& out_dir,
    const std::string& model_path,
    const std::string& source_desc,
    float conf_thresh,
    bool cuda_enabled,
    const std::vector<FrameLog>& logs
) {
    fs::create_directories(out_dir);

    std::string csv_path = out_dir + "/video_frames.csv";
    std::ofstream csv(csv_path);
    csv << "frame_idx,decode_ms,preprocess_ms,inference_ms,postprocess_ms,total_ms,uav_count,bird_count,max_conf\n";

    std::vector<double> inf_vals, tot_vals;
    inf_vals.reserve(logs.size());
    tot_vals.reserve(logs.size());

    double sum_dec = 0.0, sum_pre = 0.0, sum_inf = 0.0, sum_post = 0.0, sum_tot = 0.0;
    int total_uav = 0, total_bird = 0, frames_with_det = 0;

    for (const auto& l : logs) {
        csv << l.frame_idx << ","
            << std::fixed << std::setprecision(3)
            << l.decode_ms << "," << l.preprocess_ms << ","
            << l.inference_ms << "," << l.postprocess_ms << "," << l.total_ms << ","
            << l.uav_count << "," << l.bird_count << ","
            << std::setprecision(4) << l.max_conf << "\n";

        sum_dec += l.decode_ms;
        sum_pre += l.preprocess_ms;
        sum_inf += l.inference_ms;
        sum_post += l.postprocess_ms;
        sum_tot += l.total_ms;
        inf_vals.push_back(l.inference_ms);
        tot_vals.push_back(l.total_ms);
        total_uav += l.uav_count;
        total_bird += l.bird_count;
        if (l.uav_count > 0 || l.bird_count > 0) ++frames_with_det;
    }

    const double n = logs.empty() ? 1.0 : static_cast<double>(logs.size());
    double avg_dec = sum_dec / n;
    double avg_pre = sum_pre / n;
    double avg_inf = sum_inf / n;
    double avg_post = sum_post / n;
    double avg_tot = sum_tot / n;
    double avg_fps = (avg_tot > 0.0) ? (1000.0 / avg_tot) : 0.0;
    double p95_inf = percentile(inf_vals, 0.95);
    double p95_tot = percentile(tot_vals, 0.95);
    double max_tot = tot_vals.empty() ? 0.0 : *std::max_element(tot_vals.begin(), tot_vals.end());

    std::string json_path = out_dir + "/video_summary.json";
    std::ofstream js(json_path);
    js << "{\n"
       << "  \"model_path\": \"" << model_path << "\",\n"
       << "  \"source\": \"" << source_desc << "\",\n"
       << "  \"cuda_enabled\": " << (cuda_enabled ? "true" : "false") << ",\n"
       << "  \"conf_thresh\": " << std::fixed << std::setprecision(2) << conf_thresh << ",\n"
       << "  \"frames_processed\": " << logs.size() << ",\n"
       << "  \"frames_with_detection\": " << frames_with_det << ",\n"
       << "  \"total_uav_detections\": " << total_uav << ",\n"
       << "  \"total_bird_detections\": " << total_bird << ",\n"
       << std::setprecision(3)
       << "  \"avg_decode_ms\": " << avg_dec << ",\n"
       << "  \"avg_preprocess_ms\": " << avg_pre << ",\n"
       << "  \"avg_inference_ms\": " << avg_inf << ",\n"
       << "  \"p95_inference_ms\": " << p95_inf << ",\n"
       << "  \"avg_postprocess_ms\": " << avg_post << ",\n"
       << "  \"avg_total_ms\": " << avg_tot << ",\n"
       << "  \"p95_total_ms\": " << p95_tot << ",\n"
       << "  \"max_total_ms\": " << max_tot << ",\n"
       << std::setprecision(2)
       << "  \"avg_fps\": " << avg_fps << "\n"
       << "}\n";

    std::cout << "\n--- Video Benchmark Özeti (" << logs.size() << " kare) ---\n"
              << std::fixed << std::setprecision(2)
              << "Ort. inference : " << avg_inf << " ms (P95: " << p95_inf << " ms)\n"
              << "Ort. toplam    : " << avg_tot << " ms (P95: " << p95_tot << " ms | Max: " << max_tot << " ms)\n"
              << "Ort. FPS       : " << avg_fps << "\n"
              << "Tespitli kare  : " << frames_with_det << " / " << logs.size() << "\n"
              << "Toplam tespit  : UAV=" << total_uav << " | Bird=" << total_bird << "\n"
              << "Loglar         : " << csv_path << " , " << json_path << "\n";
}

} // namespace

int main(int argc, char** argv) {
    // Kullanım:
    // onnx_smoke_test [model_path] [video_veya_kamera_0] [conf_thresh=0.35] [--no-display]
    std::string model_path = "models/uav_bird_640_n_ep50_best.onnx";
    std::string source_arg = "";
    float conf_thresh = 0.35f;
    const float nms_thresh = 0.45f;
    bool show_display = true;

    std::vector<std::string> pos_args;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--no-display") {
            show_display = false;
        } else {
            pos_args.push_back(arg);
        }
    }
    if (pos_args.size() >= 1) model_path = pos_args[0];
    if (pos_args.size() >= 2) source_arg = pos_args[1];
    if (pos_args.size() >= 3) conf_thresh = std::stof(pos_args[2]);

    if (source_arg.empty()) {
        std::cerr << "Kullanım:\n"
                  << "  onnx_smoke_test <model.onnx> <video.mp4 | 0> [conf_thresh=0.35] [--no-display]\n";
        return -1;
    }

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "rt_object_tracker_video_test");
    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(4);
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    bool cuda_enabled = false;
    try {
        OrtCUDAProviderOptions cuda_options{};
        cuda_options.device_id = 0;
        session_options.AppendExecutionProvider_CUDA(cuda_options);
        cuda_enabled = true;
    } catch (const Ort::Exception& e) {
        std::cout << "CUDA provider aktif edilmedi, CPU ile devam ediliyor (" << e.what() << ")\n";
    }

    Ort::Session session(env, model_path.c_str(), session_options);
    Ort::AllocatorWithDefaultOptions allocator;

    auto input_name_alloc = session.GetInputNameAllocated(0, allocator);
    auto output_name_alloc = session.GetOutputNameAllocated(0, allocator);
    const char* input_name = input_name_alloc.get();
    const char* output_name = output_name_alloc.get();

    std::cout << "CUDA aktif  : " << (cuda_enabled ? "EVET" : "HAYIR (CPU)") << "\n"
              << "Model       : " << model_path << "\n"
              << "Kaynak      : " << source_arg << "\n"
              << "Conf Eşiği  : " << conf_thresh << "\n"
              << "Canlı Ekran : " << (show_display ? "EVET (Space: Duraklat, q/ESC: Çıkış)" : "HAYIR") << "\n";

    cv::VideoCapture cap;
    if (source_arg == "0" || source_arg == "1") {
        cap.open(std::stoi(source_arg));
    } else {
        cap.open(source_arg);
    }

    if (!cap.isOpened()) {
        std::cerr << "Video/kamera açılamadı: " << source_arg << "\n";
        return -1;
    }

    int frame_w = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int frame_h = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    double src_fps = cap.get(cv::CAP_PROP_FPS);
    if (src_fps <= 1.0 || src_fps > 240.0) src_fps = 30.0;

    fs::create_directories("benchmark_results");
    std::string out_video_path = "benchmark_results/video_annotated.mp4";
    cv::VideoWriter writer(
        out_video_path,
        cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
        src_fps,
        cv::Size(frame_w, frame_h)
    );

    std::vector<float> input_tensor_values;
    std::vector<int64_t> input_shape = {1, 3, INPUT_H, INPUT_W};
    auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    // GPU Warmup (5 sahte kare)
    cv::Mat dummy(INPUT_H, INPUT_W, CV_8UC3, cv::Scalar(114, 114, 114));
    for (int i = 0; i < 5; ++i) {
        buildLetterboxTensor(dummy, input_tensor_values);
        Ort::Value in_t = Ort::Value::CreateTensor<float>(
            memory_info, input_tensor_values.data(), input_tensor_values.size(),
            input_shape.data(), input_shape.size()
        );
        session.Run(Ort::RunOptions{nullptr}, &input_name, &in_t, 1, &output_name, 1);
    }

    std::vector<FrameLog> logs;
    cv::Mat frame;
    int frame_idx = 0;
    bool paused = false;

    while (true) {
        if (!paused) {
            auto t_dec0 = std::chrono::steady_clock::now();
            bool ok = cap.read(frame);
            auto t_dec1 = std::chrono::steady_clock::now();
            if (!ok || frame.empty()) break;

            auto t_pre0 = std::chrono::steady_clock::now();
            LetterboxInfo lb = buildLetterboxTensor(frame, input_tensor_values);
            auto t_pre1 = std::chrono::steady_clock::now();

            Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
                memory_info,
                input_tensor_values.data(),
                input_tensor_values.size(),
                input_shape.data(),
                input_shape.size()
            );

            auto t_inf0 = std::chrono::steady_clock::now();
            auto output_tensors = session.Run(
                Ort::RunOptions{nullptr},
                &input_name, &input_tensor, 1,
                &output_name, 1
            );
            auto t_inf1 = std::chrono::steady_clock::now();

            const float* raw_out = output_tensors[0].GetTensorData<float>();
            auto dets = decodeAndNms(raw_out, lb, frame.cols, frame.rows, conf_thresh, nms_thresh);
            auto t_post1 = std::chrono::steady_clock::now();

            FrameLog log;
            log.frame_idx = frame_idx++;
            log.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
            log.preprocess_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();
            log.inference_ms = std::chrono::duration<double, std::milli>(t_inf1 - t_inf0).count();
            log.postprocess_ms = std::chrono::duration<double, std::milli>(t_post1 - t_inf1).count();
            log.total_ms = log.decode_ms + log.preprocess_ms + log.inference_ms + log.postprocess_ms;

            for (const auto& d : dets) {
                if (d.class_id == 0) ++log.uav_count;
                else if (d.class_id == 1) ++log.bird_count;
                log.max_conf = std::max(log.max_conf, d.confidence);
            }
            logs.push_back(log);

            drawOverlay(frame, dets, log);
            if (writer.isOpened()) {
                writer.write(frame);
            }
        }

        if (show_display) {
            cv::imshow("UAV / Bird Detector (Space: Pause, q/ESC: Quit)", frame);
            int key = cv::waitKey(paused ? 30 : 1);
            if (key == 'q' || key == 'Q' || key == 27) {
                break;
            } else if (key == ' ') {
                paused = !paused;
            }
        }
    }

    cap.release();
    writer.release();
    if (show_display) {
        cv::destroyAllWindows();
    }

    saveLogs("benchmark_results", model_path, source_arg, conf_thresh, cuda_enabled, logs);
    std::cout << "Çıktı videosu  : " << out_video_path << "\n";
    return 0;
}