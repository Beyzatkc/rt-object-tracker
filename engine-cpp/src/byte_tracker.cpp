#include "byte_tracker.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>

namespace tracker {

ByteTracker::ByteTracker(const TrackerConfig config) : config_(config) {}

float ByteTracker::computeIoU(const cv::Rect2f& a, const cv::Rect2f& b) {
    float inter_area = (a & b).area();
    if (inter_area <= 0.0f) return 0.0f;
    float union_area = a.area() + b.area() - inter_area;
    return (union_area > 0.0f) ? (inter_area / union_area) : 0.0f;
}

void ByteTracker::matchByIoU(const std::vector<int>& track_indices,
                             const std::vector<Detection>& dets,
                             float iou_thresh,
                             std::vector<std::pair<int, int>>& matched,
                             std::vector<int>& unmatched_tracks,
                             std::vector<int>& unmatched_dets) const {
    struct Candidate {
        int t_idx;
        int d_idx;
        float iou;
    };

    std::vector<Candidate> candidates;
    for (int t_idx : track_indices) {
        cv::Rect2f pred_box = trackers_[t_idx].getBbox();
        for (int d_idx = 0; d_idx < static_cast<int>(dets.size()); ++d_idx) {
            float iou = computeIoU(pred_box, dets[d_idx].bbox);
            if (iou >= iou_thresh) {
                candidates.push_back({t_idx, d_idx, iou});
            }
        }
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate& a, const Candidate& b) { return a.iou > b.iou; });

    std::vector<bool> track_used(trackers_.size(), false);
    std::vector<bool> det_used(dets.size(), false);

    for (const auto& c : candidates) {
        if (!track_used[c.t_idx] && !det_used[c.d_idx]) {
            track_used[c.t_idx] = true;
            det_used[c.d_idx] = true;
            matched.emplace_back(c.t_idx, c.d_idx);
        }
    }

    for (int t_idx : track_indices) {
        if (!track_used[t_idx]) unmatched_tracks.push_back(t_idx);
    }
    for (int d_idx = 0; d_idx < static_cast<int>(dets.size()); ++d_idx) {
        if (!det_used[d_idx]) unmatched_dets.push_back(d_idx);
    }
}

void ByteTracker::matchByCenterDistance(const std::vector<int>& track_indices,
                                        const std::vector<Detection>& dets,
                                        const std::vector<int>& det_indices,
                                        std::vector<std::pair<int, int>>& matched,
                                        std::vector<int>& unmatched_tracks,
                                        std::vector<int>& unmatched_dets) const {
    struct DistCandidate {
        int t_idx;
        int d_idx;
        float dist;
    };

    std::vector<DistCandidate> candidates;
    for (int t_idx : track_indices) {
        cv::Rect2f pred = trackers_[t_idx].getBbox();
        cv::Point2f pred_c(pred.x + pred.width * 0.5f, pred.y + pred.height * 0.5f);
        float max_dist = config_.center_dist_factor * std::max(pred.width, pred.height);

        for (int d_idx : det_indices) {
            const cv::Rect2f& db = dets[d_idx].bbox;
            cv::Point2f det_c(db.x + db.width * 0.5f, db.y + db.height * 0.5f);

            float dx = pred_c.x - det_c.x;
            float dy = pred_c.y - det_c.y;
            float dist = std::sqrt(dx * dx + dy * dy);

            if (dist <= max_dist) {
                candidates.push_back({t_idx, d_idx, dist});
            }
        }
    }

    // En yakın merkez çiftinden başlayarak eşleştir
    std::sort(candidates.begin(), candidates.end(),
              [](const DistCandidate& a, const DistCandidate& b) { return a.dist < b.dist; });

    std::vector<bool> track_used(trackers_.size(), false);
    std::vector<bool> det_used(dets.size(), false);

    for (const auto& c : candidates) {
        if (!track_used[c.t_idx] && !det_used[c.d_idx]) {
            track_used[c.t_idx] = true;
            det_used[c.d_idx] = true;
            matched.emplace_back(c.t_idx, c.d_idx);
        }
    }

    for (int t_idx : track_indices) {
        if (!track_used[t_idx]) unmatched_tracks.push_back(t_idx);
    }
    for (int d_idx : det_indices) {
        if (!det_used[d_idx]) unmatched_dets.push_back(d_idx);
    }
}

std::vector<Track> ByteTracker::update(const std::vector<Detection>& detections,
                                       const cv::Size& frame_size) {
    // 1. Tüm mevcut hedefler için Kalman tahmini yap
    for (auto& trk : trackers_) {
        trk.predict();
    }

    // 2. Tespitleri yüksek ve düşük güvenli olarak ikiye ayır
    std::vector<Detection> high_dets;
    std::vector<Detection> low_dets;
    for (const auto& det : detections) {
        if (det.confidence >= config_.high_conf_thresh) {
            high_dets.push_back(det);
        } else if (det.confidence >= config_.low_conf_thresh) {
            low_dets.push_back(det);
        }
    }

    std::vector<int> all_track_indices(trackers_.size());
    std::iota(all_track_indices.begin(), all_track_indices.end(), 0);

    // 3. Aşama 1: Yüksek güvenli tespitlerle IoU eşleştirmesi
    std::vector<std::pair<int, int>> matched_high;
    std::vector<int> unmatched_tracks_1;
    std::vector<int> unmatched_high_dets;
    matchByIoU(all_track_indices, high_dets, config_.iou_threshold,
               matched_high, unmatched_tracks_1, unmatched_high_dets);

    for (const auto& [t_idx, d_idx] : matched_high) {
        trackers_[t_idx].update(high_dets[d_idx].bbox, high_dets[d_idx].confidence);
    }

    // 4. Aşama 2: Kalan hedefleri düşük güvenli tespitlerle IoU eşleştirmesi
    std::vector<std::pair<int, int>> matched_low;
    std::vector<int> unmatched_tracks_2;
    std::vector<int> unmatched_low_dets;
    matchByIoU(unmatched_tracks_1, low_dets, config_.iou_threshold,
               matched_low, unmatched_tracks_2, unmatched_low_dets);

    for (const auto& [t_idx, d_idx] : matched_low) {
        trackers_[t_idx].update(low_dets[d_idx].bbox, low_dets[d_idx].confidence);
    }

    // 5. Aşama 3 (Küçük Hedef Kurtarma): Hâlâ eşleşmeyen hedefleri merkez mesafesiyle eşleştir
    std::vector<std::pair<int, int>> matched_dist;
    std::vector<int> unmatched_tracks_3;
    std::vector<int> remaining_high_dets;
    matchByCenterDistance(unmatched_tracks_2, high_dets, unmatched_high_dets,
                          matched_dist, unmatched_tracks_3, remaining_high_dets);

    for (const auto& [t_idx, d_idx] : matched_dist) {
        trackers_[t_idx].update(high_dets[d_idx].bbox, high_dets[d_idx].confidence);
    }

    // 6. Hâlâ eşleşmeyen yüksek güvenli tespitlerden yeni takipçiler başlat
    for (int d_idx : remaining_high_dets) {
        const auto& det = high_dets[d_idx];
        trackers_.emplace_back(next_id_++, det.bbox, det.class_id, det.confidence);
    }

    // 7. max_age aşan veya ekran dışına taşan hayalet hedefleri temizle
    trackers_.erase(
        std::remove_if(trackers_.begin(), trackers_.end(),
                       [this, &frame_size](const KalmanBoxTracker& t) {
                           if (t.frameSinceUpdate() > config_.max_age) return true;

                           // Ekran dışına çıkmış ve güncellenmeyen hedefleri erken sil
                           if (t.frameSinceUpdate() > 0 && frame_size.width > 0 && frame_size.height > 0) {
                               cv::Rect2f b = t.getBbox();
                               float cx = b.x + b.width * 0.5f;
                               float cy = b.y + b.height * 0.5f;
                               if (cx < 0 || cy < 0 || cx > frame_size.width || cy > frame_size.height) {
                                   return true;
                               }
                           }
                           return false;
                       }),
        trackers_.end()
    );

    // 8. Çıktı listesini oluştur
    std::vector<Track> active_tracks;
    for (const auto& trk : trackers_) {
        if (trk.hits() >= config_.min_hits || trk.frameSinceUpdate() == 0) {
            Track t;
            t.track_id = trk.id();
            t.bbox = trk.getBbox();
            t.velocity = trk.getVelocity();
            t.class_id = trk.classId();
            t.frames_since_update = trk.frameSinceUpdate();
            t.is_occluded = (trk.frameSinceUpdate() > 0);
            active_tracks.push_back(t);
        }
    }

    return active_tracks;
}

} // namespace tracker
//ByteTrack coklu nesne takibi icin geliştirilmiş ve temel fikri neredeyse tüm tespit kutularını (sadece yuksek skorluları degil)
//degerlendırmek olan bir takip yaklasımıdır
//Klasik takipçilerde tek bir yüksek güven eşiği (örneğin 0.50) kullanılır; 0.50'nin altındaki kutular baştan çöpe atılır. ByteTrack ise şunu fark eder: bir nesne uzaktaysa, bulut/gölge/kısmen kapanma yüzünden görünümü bozulduysa veya hareket bulanıklığı varsa dedektör ona 0.20–0.45 gibi düşük bir güven skoru verebilir. Bu kutu doğrudan atılırsa o anki karede nesne "kaybolmuş" sanılır ve takip ID'si kopar.