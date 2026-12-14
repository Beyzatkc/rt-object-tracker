#include "kalman_box_tracker.hpp"
#include <algorithm>

namespace tracker {
    //takip edilecek nesne için 8 boyutlu bir Kalman filtresi kurar: nesnenin kutusunu (cx, cy, w, h) ve bu değerlerin her karedeki değişim hızlarını (vx, vy, vw, vh) takip edecek matrisleri ve başlangıç durumunu hazırlar.
    KalmanBoxTracker::KalmanBoxTracker(int id, const cv::Rect2f &init_bbox, int class_id, float conf): id_(id), class_id_(class_id), confidence_(conf), kf_(8,4,0,CV_32F)//8 (dynamParams): Takip edilen durum (state) vektörünün boyutu: [cx, cy, w, h, vx, vy, vw, vh] (merkez x, merkez y, genişlik, yükseklik ve bunların kare başına hızları).4 (measureParams): Dedektörden doğrudan ölçülen vektörün boyutu: [cx, cy, w, h] (hızları doğrudan ölçmüyoruz, konum değişiminden tahmin ediyoruz).0 (controlParams): Dış kontrol girdisi (control input) kullanılmadığını belirtir.CV_32F: Tüm matris ve vektörleri 32-bit float olarak tutar.
    //const cv::Rect2f& init_bbox: Nesnenin ilk görüldüğü kutu (x, y, genişlik, yükseklik — ondalıklı/hassas koordinatlar için Rect2f).
    {
        // durum gecis matrisi bir sonrakı karede naısl hareket edecegını ayarlar
        cv::setIdentity(kf_.transitionMatrix);
        kf_.transitionMatrix.at<float>(0, 4) = 1.0f;
        kf_.transitionMatrix.at<float>(1, 5) = 1.0f;
        kf_.transitionMatrix.at<float>(2, 6) = 1.0f;
        kf_.transitionMatrix.at<float>(3, 7) = 1.0f;

        //ölçüm matrisi. 8 durumdan hangisini ölçuyoruz
        kf_.measurementMatrix = cv::Mat::zeros(4, 8, CV_32F);
        kf_.measurementMatrix.at<float>(0, 0) = 1.0f;
        kf_.measurementMatrix.at<float>(1, 1) = 1.0f;
        kf_.measurementMatrix.at<float>(2, 2) = 1.0f;
        kf_.measurementMatrix.at<float>(3, 3) = 1.0f;

        //gurultu ve belirsizlik kovaryansları
        //processNoiseCov:surec gurultusu.hareket modelinin ne kadar esnek olabileceğini belirler
        //Genel olarak 0.01 (1e-2) verilmiş; ama özellikle vx (indeks 4) ve vy (indeks 5) için 0.1 (1e-1f) yapılmış. Neden? Dron veya hareketli nesne manevra yaparken hızı aniden değişebilir; hız gürültüsünü biraz daha yüksek tutmak filtrenin yeni hıza daha çabuk uyum sağlamasına yardımcı olur.
        cv::setIdentity(kf_.processNoiseCov, cv::Scalar::all(1e-2));
        kf_.processNoiseCov.at<float>(4, 4) = 1e-1f;
        kf_.processNoiseCov.at<float>(5, 5) = 1e-1f;

        //measurementNoiseCov:ölcü gürültüsü. dedektörün kutu koordinatlarındaki be kadar gürültü oalbilceğini gosteriri
        cv::setIdentity(kf_.measurementNoiseCov, cv::Scalar::all(1e-1));
        //errorCovPost:baslangıc duurm belirsizligi.İlk anda durum tahmininin ne kadar belirsiz olduğunu (1.0 birim matris) ayarlar; ilk birkaç güncellemeden sonra gerçek belirsizliğe oturur.
        cv::setIdentity(kf_.errorCovPost, cv::Scalar::all(1.0));

        //ilk kutuyu merkez ve boyuta cevirme
        //cv::Rect2f kutuyu sol-üst köşe (x, y) ve genişlik/yükseklik (width, height) olarak verir; bizim Kalman filtremiz ise merkez (cx, cy) ve genişlik/yükseklik (w, h) kullanır:
        kf_.statePost = cv::Mat::zeros(8, 1, CV_32F);
        kf_.statePost.at<float>(0) = init_bbox.x + init_bbox.width * 0.5f;
        kf_.statePost.at<float>(1) = init_bbox.y + init_bbox.height * 0.5f;
        kf_.statePost.at<float>(2) = init_bbox.width;
        kf_.statePost.at<float>(3) = init_bbox.height;
    }

    cv::Rect2f KalmanBoxTracker::predict() {
        // Hedef kayıpsa (tahmin modundaysa) kutu boyutunu dondur; şişmesini engelle
        if (frame_since_update_ > 0) {
            kf_.statePost.at<float>(6) = 0.0f; // vw = 0
            kf_.statePost.at<float>(7) = 0.0f; // vh = 0
        }

        // Genişlik ve yükseklik hızını kontrol ederek negatif kutu koruması
        if (kf_.statePost.at<float>(2) + kf_.statePost.at<float>(6) <= 1.0f) {
            kf_.statePost.at<float>(6) = 0.0f;
        }
        if (kf_.statePost.at<float>(3) + kf_.statePost.at<float>(7) <= 1.0f) {
            kf_.statePost.at<float>(7) = 0.0f;
        }

        kf_.predict();
        frame_since_update_++;
        return getBbox();
    }

    void KalmanBoxTracker::update(const cv::Rect2f &bbox, float conf) {
        //4 satır, 1 sütunluk (4x1) ve float tipinde bir ölçüm matrisi/vektörü oluşturur.
        cv::Mat measurement = (cv::Mat_<float>(4, 1) <<
        bbox.x + bbox.width * 0.5f,
        bbox.y + bbox.height * 0.5f,
        bbox.width,
        bbox.height
        );
        //Kalman kazancı (Kalman gain) üzerinden gürültü matrislerini (processNoiseCov, measurementNoiseCov, errorCovPost) dikkate alarak düzeltilmiş son durumu (statePost) hesaplar: konumlar (cx, cy), kutu boyutları (w, h) ve aradaki farktan türetilen hızlar (vx, vy, vw, vh) güncellenir.
        kf_.correct(measurement);
        confidence_ = conf;
        hits_++;
        frame_since_update_ = 0;
    }
    cv::Rect2f KalmanBoxTracker::getBbox() const {
        float cx = kf_.statePost.at<float>(0);
        float cy = kf_.statePost.at<float>(1);
        float w  = std::max(1.0f, kf_.statePost.at<float>(2));
        float h  = std::max(1.0f, kf_.statePost.at<float>(3));
        return cv::Rect2f(cx - w * 0.5f, cy - h * 0.5f, w, h);
    }
    cv::Point2f KalmanBoxTracker::getVelocity() const {
        return cv::Point2f(kf_.statePost.at<float>(4), kf_.statePost.at<float>(5));
    }
}















