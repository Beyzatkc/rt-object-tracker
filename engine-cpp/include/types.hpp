#pragma once //Bu header dosyasının aynı derleme biriminde birden fazla kez #include edilmesini önler
#include <opencv2/core/types.hpp>

namespace tracker{
    // Modelden çıkan ham tespit kutusu
    struct Detection {
        cv::Rect2f bbox; // nesnenin görüntüdeki konumunu ve boyutu tutan dikdörtgen(x,y,witdh,height) f deme sebebımız float olabılmesı
        float confidence = 0.0f;// model tespitten ne kadar emin
        int class_id = -1;// tespit edilen nesnenin sınıf numarası
    };
    //tek bir kutuyu degil, birden fazla kare boyunca takip edilen hedefin durumunu temsil eder
    struct Track {
        int track_id = -1; // nesneye verilen benzersiz takip kimliği
        cv::Rect2f bbox; //Hedefin şu anki tahmini veya ölçülmüş dikdörtgenidir
        cv::Point2f velocity{0.0f, 0.0f};//Hedefin kare başına pixel cinsinden yatay ve dikey hız bileşenleridir
        int class_id = -1;
        bool is_occluded = false;// hedefin bir direk agac vb arkasına girip girmedigini tutan bayrak
        int frames_since_update = 0;//"En son ne zaman gerçekten gördüm?" sayacıdırGörünce: 0 olur.Göremeyince: +1 artar.Çok uzun süre göremeyince (sınırı geçince): Track listeden silinir.
    };
    // Kare başına milisaniye kırılımı ve sahne metrikleri
    //FrameMetrics, tek bir video karesinin sistemden geçerken ne kadar zaman harcadığını ve adaptif ön işlemenin çalışıp çalışmadığını kaydeden bir ölçüm yapısıdır.
    struct FrameMetrics {
        int frame_id = 0;// ölçüm hangi kareye ait sıra numarası
        double preprocess_ms = 0.0;// görüntüyü modele hazırlarken clahe parlaklık duzeltme vb ne kadar süre geçtigidir
        double inference_ms = 0.0;// yalnızca modelin o kare için tespit çalıştırdığı süredir.Modelin donanım uzerındekı gercek malıyetını gosterır
        double postprocess_ms = 0.0;// model cıktısı geldıkten sonrakı işlerin orn kutu eleme PID hesapları vb toplam sure
        double total_ms = 0.0;// O karenin uçtan uca toplam işleme süresidir.
        double fps = 0.0; // o karedeki saniye basına kare hızıdır
        bool gating_triggered = false;//parlaklık kotrat vb eşigini aştıgı icin ön işlemenin bu karede devreye girip girmediginini tutan bayrak
    };
}
