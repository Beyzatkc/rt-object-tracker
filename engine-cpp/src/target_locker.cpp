#include "target_locker.hpp"
#include <cmath>
#include <limits>

namespace tracker {

TargetLocker::TargetLocker(const PIDConfig& yaw_cfg, const PIDConfig& pitch_cfg)
    : yaw_pid_(yaw_cfg), pitch_pid_(pitch_cfg) {}
//kilidi tamamen bırakır ve iki PID kontrolcünün hazfızasını reset( ile sıfırlar. Boylece eski birikmis hata yeni bir hedefe veya yeni bir kilitlenmeye sızmaz.
void TargetLocker::unlock() {
    locked_id_ = -1;
    yaw_pid_.reset();
    pitch_pid_.reset();
}

void TargetLocker::lockByPoint(const cv::Point2f& click_pt, const std::vector<Track>& tracks) {
    int best_id = -1;
    float min_dist = 100.0f;

    for (const auto& trk : tracks) {// tıklanan nokta dogrudan bir kutunun içindeyse vakit kaybetmeden o id secilir ve donguden cıkılır.
        if (trk.bbox.contains(click_pt)) {
            best_id = trk.track_id;
            break;
        }
        cv::Point2f c(trk.bbox.x + trk.bbox.width * 0.5f,
                      trk.bbox.y + trk.bbox.height * 0.5f);//tıklama kutunun hemen dışında ama yakınındaysa kutu merkezi c bulunur;
        float d = static_cast<float>(cv::norm(c - click_pt));// öklid mesafesi yani piksel uzaklıgı hesaplanır
        if (d < min_dist) {  //100.0f piksel yarıcapı icindeki en yakın hedef aday yapılır.
            min_dist = d;
            best_id = trk.track_id;
        }
    }

    if (best_id != -1 && best_id != locked_id_) {//gecerli bir best_id bulunduysa ve mevcut locked_id ile farklıysa locked_id_ = best_id yapılır ve PID hafızaları sıfırlanır.
        locked_id_ = best_id;
        yaw_pid_.reset();
        pitch_pid_.reset();
    }
}

int TargetLocker::findBestTarget(const std::vector<Track>& tracks,
                                 const cv::Point2f& center,
                                 int preferred_class_id) const {
    int best_id = -1;
    float min_dist = std::numeric_limits<float>::max();

    for (const auto& trk : tracks) {
        if (trk.is_occluded) continue;//O karede yeni tespitle doğrulanmamış, sadece Kalman tahminiyle yürüyen (is_occluded == true) bir track'e sıfırdan kilitlenmez; önce net görünen bir hedef aranır.

        if (preferred_class_id >= 0 && trk.class_id != preferred_class_id) continue;//0 veya üzeri verildiyse (örneğin belirli bir sınıfı önceliklendirmek için), yalnızca o sınıfa ait track'ler değerlendirilir; -1 ise sınıf kısıtı uygulanmaz.

        //her uygun hedefin merkezi c ile refreans noktaısnın uzaklıgı öklid ile ölçülür mesafesi en küçük olan hedefin track_id degeri dondurulur
        cv::Point2f c(trk.bbox.x + trk.bbox.width * 0.5f,
                      trk.bbox.y + trk.bbox.height * 0.5f);
        float d = static_cast<float>(cv::norm(c - center));
        if (d < min_dist) {
            min_dist = d;
            best_id = trk.track_id;
        }
    }
    return best_id;
}

LockTelemetry TargetLocker::update(const std::vector<Track>& tracks,
                                   const cv::Size& frame_size,
                                   double dt_sec,
                                   int preferred_class_id) {
    LockTelemetry tel;
    if (frame_size.width <= 0 || frame_size.height <= 0) return tel;

    // ekran cerceve merkezi bulunur.
    cv::Point2f frame_center(frame_size.width * 0.5f, frame_size.height * 0.5f);

    //zaten kilitli bir locked_id varsa , aktif tracks iicnde bu idye sahip track aranır bulunursa target işaretcisi onu gösterir
    const Track* target = nullptr;
    if (locked_id_ != -1) {
        for (const auto& trk : tracks) {
            if (trk.track_id == locked_id_) {
                target = &trk;
                break;
            }
        }
    }

    if (!target) {
        if (locked_id_ != -1) unlock(); // eski kilit ve PID hafızası temizlenir.

        int new_id = findBestTarget(tracks, frame_center, preferred_class_id);
        // Öncelikli sınıf bulunamazsa herhangi bir sınıfa kilitlen
        if (new_id == -1 && preferred_class_id >= 0) {
            new_id = findBestTarget(tracks, frame_center, -1);
        }

        if (new_id != -1) {
            locked_id_ = new_id;
            for (const auto& trk : tracks) {
                if (trk.track_id == locked_id_) {
                    target = &trk;
                    break;
                }
            }
        }
    }

    if (!target) {
        tel.state = LockState::SEARCHING;
        return tel;
    }

    tel.locked_id = target->track_id;
    tel.locked_track = *target;
    tel.state = target->is_occluded ? LockState::COASTING : LockState::LOCKED;

    cv::Point2f target_center(target->bbox.x + target->bbox.width * 0.5f,
                              target->bbox.y + target->bbox.height * 0.5f);

    tel.error_px = target_center - frame_center;


    tel.error_norm.x = tel.error_px.x / (frame_size.width * 0.5f);
    tel.error_norm.y = -tel.error_px.y / (frame_size.height * 0.5f);

    tel.yaw_cmd = yaw_pid_.compute(tel.error_norm.x, dt_sec);
    tel.pitch_cmd = pitch_pid_.compute(tel.error_norm.y, dt_sec);

    return tel;
}

}