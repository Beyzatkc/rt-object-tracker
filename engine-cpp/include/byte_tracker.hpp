#pragma once

#include "types.hpp"
#include "kalman_box_tracker.hpp"
#include <vector>

namespace tracker {
    struct TrackerConfig {
        float high_conf_thresh   = 0.50f;  // 1. aşama yüksek güven eşiği
        float low_conf_thresh    = 0.15f;  // 2. aşama düşük güven eşiği
        float iou_threshold      = 0.30f;  // Kutu eşleştirme IoU eşiği
        float center_dist_factor = 1.8f;   // IoU=0 olan küçük hedefler için merkez mesafesi çarpanı
        int max_age              = 12;     // Hızlı hedeflerde hayalet kutuları önlemek için 12 kare
        int min_hits             = 2;      // Gürültüyü elemek için onay eşiği
    };

    class ByteTracker {
    public:
        explicit ByteTracker(TrackerConfig tracker_config = TrackerConfig{});

        // frame_size verilirse ekran dışına çıkan hayalet kutular anında temizlenir
        std::vector<Track> update(const std::vector<Detection>& detections,
                                  const cv::Size& frame_size = cv::Size());
    private:
        static float computeIoU(const cv::Rect2f& a, const cv::Rect2f& b);
        //IoU kesişim birlesim oranı
        void matchByIoU(const std::vector<int>& track_indices,
                    const std::vector<Detection>& dets,
                    float iou_thresh,
                    std::vector<std::pair<int, int>>& matched,
                    std::vector<int>& unmatched_tracks,
                    std::vector<int>& unmatched_dets) const;

        // Kesişme sonrası IoU=0 düşen küçük hedefleri merkez mesafesiyle geri bağlar
        void matchByCenterDistance(const std::vector<int>& track_indices,
                                   const std::vector<Detection>& dets,
                                   const std::vector<int>& det_indices,
                                   std::vector<std::pair<int, int>>& matched,
                                   std::vector<int>& unmatched_tracks,
                                   std::vector<int>& unmatched_dets) const;

        TrackerConfig config_;
        std::vector<KalmanBoxTracker> trackers_;
        int next_id_ = 1;
    };
}
/*
Bir Karede İçeride Nasıl Bir Akış Kurulacak?

Listedeki her KalmanBoxTracker için predict() çağrılır (mevcut hedeflerin bu karedeki tahmini kutuları elde edilir).

Tespitler yüksek güvenli (>= high_conf_thresh) ve düşük güvenli (low_conf_thresh .. high_conf_thresh) diye ayrılır.

1. aşama (matchByIoU): Yüksek güvenli tespitler mevcut track'lerle eşleştirilir.

2. aşama (matchByIoU): 1. aşamada eşleşemeyen unmatched_tracks, düşük güvenli tespitlerle eşleştirilmeye çalışılır (uzak/bulanık/kısmen kapanan hedefleri kurtarmak için).

Eşleşenlere tracker.update(...) uygulanır; eşleşmeyen yüksek güvenli tespitlerden next_id_++ ile yeni KalmanBoxTracker açılır; max_age sınırını aşan eski track'ler temizlenir; min_hits şartını sağlayanlar Track olarak döndürülür.
*/
