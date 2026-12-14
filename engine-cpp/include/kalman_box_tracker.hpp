#pragma once

#include <opencv2/opencv.hpp>

namespace tracker {
    // bu sınıfın amaci Tespit modeli her karede nesneyi bulsa bile bazen bir kare kaçırabilir, kutu titreyebilir ya da nesne hareket ederken bir sonraki kareden önce nerede olacaği tahmin edilmek istenir
    //KalmanBoxTracker tek bir takip edilen nesnenin konumunu hızını takip eden nesne görünmezken bile hızından yola cıkarak bir sonrakı kareden nerede olacagını tahmın eden ve yenı tespıt geldıkce kendını guncelleyen sınıftır
    class KalmanBoxTracker {
    public:
        //REct2f = nesnenin ilk goruldugu kutu x, y, genıslık, yukseklık
        KalmanBoxTracker(int id, const cv::Rect2f& init_bbox, int class_id, float conf);

        cv::Rect2f predict();
        //bir sonraki karedeki konumu hız vektöründen tahmin eder.

        void update(const cv::Rect2f& bbox, float conf);
        // yeni tespit kutusu geldiğinde kalman durumunu günceller

        int id() const { return id_; }
        int classId() const { return class_id_; }
        float confidence() const { return confidence_; }
        int hits() const { return hits_; }// takibin toplam kac kez guncelleme aldııgnı gosteriri
        int frameSinceUpdate() const { return frame_since_update_; }
        //en son ne zamandır yeni bir tespitle guncellenmedııgnı tutar orn 15 veya 30 kare boyunca hic eslesmezse bu ensnenin kadrajdan cıkıtıgnı anlayıp takipciyi silmek icin kullanılır.

        cv::Rect2f getBbox() const;
        cv::Point2f getVelocity() const;// tahmin edilen hız vektörünü döndürür.

    private:
        int id_;
        int class_id_;
        float confidence_;
        int hits_ = 1;
        int frame_since_update_ = 0;

        cv::KalmanFilter kf_;
    };

}