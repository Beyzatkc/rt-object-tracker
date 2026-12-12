#include "onnx_detector.hpp"
#include <algorithm>
#include <stdexcept>

namespace tracker {
    OnnxDetector::OnnxDetector(const std::string &model_path, const DetectorConfig &config) : config_(config){
        net_ = cv::dnn::readNetFromONNX(model_path);
        if (net_.empty()) {
            throw std::runtime_error("ONNX modeli yuklenemedi: " + model_path);
        }
        // Varsayılan olarak CPU backend; Faz 4'te TensorRTDetector ile GPU'ya geçilecek
        //Agı calıstıracak yazılım/kutuphane motorunu seçer, Opencvnin kendi yerleşik DNN motorudur
        net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        //Bu motorun hangi donanım hedefinde koşacağını seçer (DNN_TARGET_CPU, merkezi işlemcide / CPU'da çalıştır demektir)
        net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    }

    cv::Mat OnnxDetector::applyLetterBox(const cv::Mat& src, LetterBoxInfo& info) const {
        //src.cols ve src.rows: Giriş görüntüsünün genişliği (sütun sayısı) ve yüksekliği (satır sayısı).
        float r = std::min(static_cast<float>(config_.input_size.width) / src.cols,
            static_cast<float>(config_.input_size.height) / src.rows
            );
        int new_w = static_cast<int>(std::round(src.cols * r));
        int new_h = static_cast<int>(std::round(src.rows * r));

        cv::Mat resized;
        //giris goruntusunu new boyutlarına dönüstürür.
        //cv::INTER_LINEAR, hızlı ve gerçek zamanlı görüntü işlemede yaygın kullanılan çift doğrusal (bilinear) ara değerleme yöntemidir.
        cv::resize(src, resized, cv::Size(new_w, new_h),0,0,cv::INTER_LINEAR);

        int dw = config_.input_size.width - new_w;
        int dh = config_.input_size.height - new_h;

        int top = dh / 2;
        int bottom = dh - top;
        int left = dw / 2;
        int right = dw - left;

        cv::Mat padded;
        //Kenarlara sabit renkli dolgu ekler. (114, 114, 114) (orta-koyu gri), YOLO ve benzeri tespit modellerinde standart letterbox dolgu rengi olarak yaygın kullanılır.
        cv::copyMakeBorder(resized, padded, top, bottom, left, right, cv::BORDER_CONSTANT, cv::Scalar(114,114,114));

        //Modelin ürettiği kutu koordinatlarını tekrar orijinal kamera karesine çevirmek için
        info.scale = r;
        info.pad_x = left;
        info.pad_y = top;
        return padded;
    }

    std::vector<Detection> OnnxDetector::detect(const cv::Mat& frame) {
        if (frame.empty()) return {};

        LetterBoxInfo lb;
        cv::Mat input_img = applyLetterBox(frame, lb);

        cv::Mat blob;
        cv::dnn::blobFromImage(input_img, blob, 1.0 / 255.0, config_.input_size,
                           cv::Scalar(), true, false, CV_32F);
        net_.setInput(blob);

        std::vector<cv::Mat> outputs;
        //katmanları ileri yonde çalıstırır ve modelin tahmin cıktılarını outputs listesine doldurur
        //getUnconnectedOutLayersNames() ağın son/çıkış katman adlarını otomatik alır.
        net_.forward(outputs, net_.getUnconnectedOutLayersNames());
        if (outputs.empty()) return{};


        const cv::Mat& raw = outputs[0];
        static bool printed_shape = false;
        if (!printed_shape) {
            std::cout << "[DEBUG] Output dims: " << raw.dims
                      << " | Shape: [" << raw.size[0] << ", " << raw.size[1] << ", " << raw.size[2] << "]\n";
            printed_shape = true;
        }

        int rows = raw.size[1];
        int cols = raw.size[2];



        cv::Mat det_mat(rows, cols, CV_32F, const_cast<void*>(static_cast<const void*>(raw.ptr<float>())));
        cv::Mat transposed = det_mat.t();

        std::vector<cv::Rect2d> boxes;
        std::vector<float> scores;
        std::vector<int> class_ids;

        float max_score_in_frame = 0.0f;

        for (int i = 0; i < transposed.rows; ++i) {
            const float* data = transposed.ptr<float>(i);

            int best_class = -1;
            float best_score = 0.0f;
            for (int c = 4; c < transposed.cols; ++c) {
                if (data[c] > best_score) {
                    best_score = data[c];
                    best_class = c - 4;
                }
            }

            if (best_score > max_score_in_frame) {
                max_score_in_frame = best_score;
            }

            if (best_score < config_.conf_threshold) continue;

            float cx = (data[0] - lb.pad_x) / lb.scale;
            float cy = (data[1] - lb.pad_y) / lb.scale;
            float w  = data[2] / lb.scale;
            float h  = data[3] / lb.scale;

            float x = std::clamp(cx - w * 0.5f, 0.0f, static_cast<float>(frame.cols));
            float y = std::clamp(cy - h * 0.5f, 0.0f, static_cast<float>(frame.rows));

            boxes.emplace_back(x, y, w, h);
            scores.push_back(best_score);
            class_ids.push_back(best_class);
        }

        std::cout << "[DEBUG] Frame max score: " << max_score_in_frame << "\n";
        //Aynı nesne üzerinde birikmiş çok sayıda çakışan kutuyu ayıklar; nms_iou_threshold eşiğinin üzerinde çakışanlardan düşük skorlu olanları eleyip kalanların indekslerini keep_indices içine yazar.
        std::vector<int> keep_indices;
        cv::dnn::NMSBoxes(boxes, scores, config_.conf_threshold, config_.nms_iou_threshold, keep_indices);

        std::vector<Detection> results;
        //Kutu sayısı kadar belleği önceden ayırarak gereksiz yeniden bellek ayırmalarını önler.
        results.reserve(keep_indices.size());
        for (int idx : keep_indices) {
            Detection det;
            det.bbox = cv::Rect2f(static_cast<float>(boxes[idx].x),
                                  static_cast<float>(boxes[idx].y),
                                  static_cast<float>(boxes[idx].width),
                                  static_cast<float>(boxes[idx].height));
            det.confidence = scores[idx];
            det.class_id = class_ids[idx];
            results.push_back(det);
        }

        return results;
    }



}
