#pragma once

#include "types.hpp"
#include "pid_controller.hpp"
#include <opencv2/opencv.hpp>
#include <vector>

// ByteTrackerdan gelen aktif Track listesini alıp hangi hedefe kitlenecegine karar veren o hedefin goruntu merkesıne olan uzaklıgını hesaplayan yatay dıkey icin ıkı ayrı PIDController calıstırarak kontrol komutları ureten TargetLocker modülünü tanımlar
//ByteTracker "şurada şu ID'li nesneler var" der; TargetLocker ise "bunların arasından şu hedefi seçtim/kilitledim, merkezden şu kadar sapmış, şu kadar düzeltme komutu üretmeliyim" der.
namespace tracker {

    enum class LockState {
        SEARCHING,//suan kilitli hedef yok aranıyor
        LOCKED,// bulununca lockeda gecer
        COASTING// kilitli hedef kısa surelıgıne tespiti kacırdı ve ksımen kapandı ancak ByteTracker hâlâ Kalman tahminiyle yörüngesini yaşatıyor. Hedef tamamen kaybolmadan önce tahmini konumla "süzülerek / tahmin üzerinden" takip sürdürülür
    };

    struct LockTelemetry {
        LockState state = LockState::SEARCHING;
        int locked_id = -1;
        Track locked_track{};// kilitlenilen hedefin guncel Track bilgisi

        cv::Point2f error_px{0.0f, 0.0f};// hedef merkezi ile ekran merkezi arasındaki piksel cinsinden hata.
        cv::Point2f error_norm{0.0f, 0.0f};// piksel hatasının ekran boyutuna bölünmüs normalize hali
        double yaw_cmd = 0.0; // yatay eksen için yaw_pid tarafındna üretilen kontrol çıkısı
        double pitch_cmd = 0.0;// dikey eksen için üretilen pitch_cmd tarafından üretilen kontrol çıkısı
    };

    class TargetLocker {
    public:
        TargetLocker(const PIDConfig& yaw_cfg = PIDConfig{},
                     const PIDConfig& pitch_cfg = PIDConfig{});

        LockTelemetry update(const std::vector<Track>& tracks,
                             const cv::Size& frame_size,
                             double dt_sec,
                             int preferred_class_id = -1);
        //Kilidi yönetir hataları hesaplar PID çıkışlarını üretir

        void lockByPoint(const cv::Point2f& click_pt, const std::vector<Track>& tracks);
        //EKranda bir noktaya tıklandıgında o noktaya en yakın tracki bulup locked_idyi ona kilitlemek icin kullanılır

        void unlock();
        // mevcur kilidi bırakır.hafızalarını sıfırlayarak searching durumuna döner

    private:
        int findBestTarget(const std::vector<Track>& tracks,
                           const cv::Point2f& center,
                           int preferred_class_id) const;
        // henuz kilitli hedef yokken veya kilitli hedef tamamen kaybolduğunda tracks içinden en uygun hedefi seçen iç yardımcı fonksiyon

        int locked_id_ = -1;//suan kilitli tutulan tracId -1 kilit yok demek
        PIDController yaw_pid_;// yatay ve dikey eksen hatalarını ayrı ayrı işleyen iki bagımsız PID kontrolcü
        PIDController pitch_pid_;
    };

}